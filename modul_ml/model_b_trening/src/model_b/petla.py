"""Pętla ucząca: epoki na kadrach wag, wybór epoki, potem próg i długość listy.

Optymalizator to Adam z krokiem z pliku konfiguracji i z zerowym
wygaszaniem wag. Procedura nie nazywa optymalizatora. Adam jest tu dlatego,
że wagi klas różnią się między głowami o rzędy wielkości: rzadka figura
ma dużą wagę dodatnią, częsta ma małą. Sufit 50 ucina najrzadsze głowy,
ale między głowami i tak zostaje rozrzut. Adam skaluje krok osobno na
parametr. Wygaszanie wag ściągałoby logity do zera, a same zera są właśnie
tą pomyłką, przed którą istnieje waga klas. Dlatego składnik wygaszania jest
zapisany jako zero, a nie pominięty jako domyślne ustawienie biblioteki.

Ziarno PyTorch dotyczy wyłącznie losowania wag początkowych. Kolejność
kadrów w epoce losuje biblioteka standardowa, ziarnem `ziarno + numer
epoki`. Dwa niezależne ciągi sprawiają, że dopisanie komunikatu albo
zmiana kolejności operacji na tensorach nie przestawia porządku kadrów,
a przestawienie porządku nie zmienia wag startowych.

Po każdej epoce zapisywany jest osobny plik wag oraz dwa procenty na
kadrach o reszcie 1. Epoka zostaje ta, którą wskaże reguła tych procentów.
Ostatnia epoka zostaje tylko wtedy, gdy rachunek ją wybierze. Dopiero na
tych zamrożonych wagach, na kadrach podzielnych przez 10, mierzona jest
długość listy każdej figury, a potem próg obecności.

Urządzenie domyślne to CPU. Sieć ma 27675 wag. Taka liczba nie wypełnia
karty graficznej, a przenoszenie małych kadrów między pamięciami tylko
dodaje kopiowanie. `cuda` w pliku jest możliwe, gdy instalacja PyTorcha
ją widzi. Brak CUDA przy `urzadzenie: cuda` jest błędem, nie cichym
zejściem na procesor: przebieg ma liczyć to, co jest napisane w pliku.

Przy dużym zestawie grafy nie stoją naraz w pamięci. Pierwsze przejście
zapisuje je obok wag, w katalogu `grafy`, po jednym pliku na kadr. Waga
klas jest jednym kolejnym przejściem po plikach uczących. Epoka czyta
wsad z dysku. Po epoce czytane są tylko kadry reszty 1, też po jednym.
Kadry podzielne przez 10 są wczytywane raz, po wyborze epoki, bo pomiar
długości i próg obecności oglądają je wielokrotnie. Wybrana epoka jest
wczytywana z pliku `epoki/epoka_XXX.pt`, a nie trzymana w kopiach stanu.
Podział numerów, wzór straty i reguła wyboru epoki zostają te same.

Pętla nie generuje kadrów, nie liczy solvera i nie ogłasza 80% ani 95%.
"""

from dataclasses import dataclass
from pathlib import Path
import json
import random

import torch

from model_b.konfiguracja import (
    TrainingConfig,
    TrainingInputs,
    load_training_config,
    require_training_set,
)
from model_b.loader import FrameSample, figure_ids_from_catalog
from model_b.podzial import is_weight_training
from model_b.strumien import load_graph, prepare_graphs
from model_b.pula import (
    EpochReport,
    LengthDecision,
    PresenceDecision,
    choose_epoch,
    choose_presence_threshold,
    epoch_rates_from_frames,
    measure_lengths,
    star_counts,
)
from model_b.siec import FIGURE_COUNT, ModelB
from model_b.strata import PositiveWeights, batch_loss, positive_weights


# Format pliku wag. Stoi tutaj, a nie w sieci, bo sam obiekt ModelB da się
# zbudować bez zapisu. Zapis jest zdarzeniem pętli. Wersja 3 niesie głowę
# obecności z szerokością szczytu zależną od liczby gwiazd, cztery progi
# klas 2, 3, 4 i 5 oraz listy krótkich figur. Wersja 2 tego nie ma i do
# tej sieci nie pasuje.
WEIGHT_FORMAT = "model_b_wagi 3"


@dataclass(frozen=True)
class FrameScores:
    """Sigmoidy jednego kadru, już bez gradientu.

    `figures` ma kształt [N, 88]. `presence` ma kształt [88]. Na odmowie
    grafu oba są zerami o tym kształcie, żeby lista była równoliczna
    z kadrami. Próg i pomiar długości te zera pomijają, bo czytają pole
    `refusal`.
    """

    figures: torch.Tensor
    presence: torch.Tensor


@dataclass(frozen=True)
class TrainResult:
    """Ścieżki zapisu, wybrana epoka i to, czy próg obecności się utrzymał.

    `threshold` puste przy `threshold_met` fałszywym znaczy, że wagi są
    zapisane, a żaden próg nie zmieścił się w jednym punkcie procentowym
    odzysku. Powód leży w `reason` i w pliku `wagi.json`.
    """

    checkpoint: Path
    sidecar: Path
    epochs: int
    chosen_epoch: int
    threshold: float | None
    threshold_met: bool
    reason: str
    thresholds: tuple = ()


def train(config_path: Path | str) -> TrainResult:
    """Uczy wagi, wybiera epokę i na zamrożonym stanie dobiera próg oraz długości.

    Start odpada, zanim powstanie pierwszy tensor, gdy zestaw jest zbiorem
    odbioru, pomiar nie dopuszcza trzech warstw albo katalogu kadrów nie
    ma. Generowanie kadrów jest osobnym uruchomieniem generatora. Ta funkcja
    go nie zastępuje.

    Po każdej epoce powstaje plik `epoki/epoka_XXX.pt` i opis z dwoma
    procentami. Plik końcowy `wagi.pt` jest kopią epoki, którą wskazała
    reguła, z dopisanym progiem obecności i długościami list. Przerwany
    przebieg zostawia ostatnią skończoną epokę w katalogu `epoki`, nie
    pół kroku.
    """

    config = load_training_config(config_path)
    _require_device(config)
    prepared = require_training_set(config)
    figure_ids = figure_ids_from_catalog(prepared.run.figures)
    counts = star_counts(prepared.run.figures, figure_ids)
    split = prepare_graphs(
        prepared.frames_dir,
        figure_ids,
        count=prepared.run.count,
        seed=prepared.run.seed,
        cache_dir=prepared.config.output_dir / "grafy",
    )
    if not split.learn:
        raise ValueError("Po podziale nie został żaden kadr uczący z grafem.")
    if not split.select:
        raise ValueError("Po podziale nie został żaden kadr wyboru epoki.")
    if not split.validate:
        raise ValueError("Po podziale nie został żaden kadr progu obecności.")
    weights = positive_weights(
        (load_graph(path, figure_ids) for path in split.learn),
        cap=config.positive_weight_cap,
        counts=counts,
    )
    if not weights.presence_ready:
        raise ValueError(
            "Etykieta obecności na kadrach uczących nie ma obu klas w którejś z grup "
            "2, 3, 4 albo 5 i więcej gwiazd. "
            "Bez obu klas wagi obecności tej grupy nie ma z czego policzyć."
        )
    device = torch.device(config.device)
    # Ziarno wag początkowych. Osobne od ziarna kolejności kadrów.
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    model = ModelB().to(device)
    model.assign_star_counts(counts)
    # weight_decay=0 jest celowe. Domyślne zero biblioteki wyglądałoby jak
    # brak decyzji. Wygaszanie ciągnie logity do zera, a waga klas istnieje
    # właśnie po to, żeby same zera nie były najtańszą stratą.
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=0.0
    )
    reports: list[EpochReport] = []
    for epoch in range(1, config.epochs + 1):
        last_loss = run_epoch_from_graphs(
            model,
            split.learn,
            figure_ids,
            weights,
            optimizer,
            config.batch_size,
            device,
            config.seed + epoch,
        )
        rates = epoch_rates_from_frames(
            _scored_selection(model, split.select, figure_ids, device),
            counts,
        )
        report = EpochReport(
            epoch=epoch,
            loss=last_loss,
            recall=rates.recall,
            recovered=rates.recovered,
            seedable=rates.seedable,
            absent_triple_rate=rates.absent_triple_rate,
            absent_with_triple=rates.absent_with_triple,
            absent=rates.absent,
            recall_pair=rates.recall_pair,
            recovered_pair=rates.recovered_pair,
            seedable_pair=rates.seedable_pair,
            recall_three_star=rates.recall_three_star,
            recovered_three_star=rates.recovered_three_star,
            seedable_three_star=rates.seedable_three_star,
            recall_four=rates.recall_four,
            recovered_four=rates.recovered_four,
            seedable_four=rates.seedable_four,
            false_pair_rate=rates.false_pair_rate,
            false_pairs=rates.false_pairs,
            pair_absent=rates.pair_absent,
        )
        reports.append(report)
        print(
            f"epoka {epoch}/{config.epochs} strata {last_loss:.6f} "
            f"odzysk {rates.recall:.4f} drugi {rates.absent_triple_rate:.4f} "
            f"para {rates.recall_pair:.4f} trzy {rates.recall_three_star:.4f} "
            f"cztery {rates.recall_four:.4f}",
            flush=True,
        )
        _write_epoch(model, weights, prepared, figure_ids, report, counts)
    choice = choose_epoch(reports)
    print(choice.reason, flush=True)
    epoch_path = prepared.config.output_dir / "epoki" / f"epoka_{choice.epoch:03d}.pt"
    model, _epoch_opis = load_checkpoint(epoch_path, device=config.device)
    model.assign_star_counts(counts)
    del optimizer
    total_validate = len(split.validate)
    print(f"próg: {total_validate} kadrów", flush=True)
    validate_frames = []
    figure_scores = []
    presence_scores = []
    for index, path in enumerate(split.validate, start=1):
        frame = load_graph(path, figure_ids)
        scores = score_one(model, frame, device)
        _release_graph(frame)
        validate_frames.append(frame)
        figure_scores.append(scores.figures)
        presence_scores.append(scores.presence)
        if index % 1000 == 0 or index == total_validate:
            print(f"próg {index}/{total_validate}", flush=True)
    length_decision = measure_lengths(
        validate_frames,
        figure_scores,
        figure_ids,
        counts,
    )
    decision = choose_presence_threshold(
        validate_frames,
        figure_scores,
        presence_scores,
        length_decision.lengths,
        counts,
    )
    chosen_report = next(report for report in reports if report.epoch == choice.epoch)
    checkpoint, sidecar = _write(
        model,
        weights,
        prepared,
        figure_ids,
        chosen_report,
        decision=decision,
        lengths=length_decision,
        choice_reason=choice.reason,
        budget_ten_met=choice.budget_ten_met,
        recall_budget_met=choice.recall_budget_met,
        short_budget_met=choice.short_budget_met,
        reports=tuple(reports),
        counts=counts,
    )
    return TrainResult(
        checkpoint=checkpoint,
        sidecar=sidecar,
        epochs=config.epochs,
        chosen_epoch=choice.epoch,
        threshold=decision.chosen,
        threshold_met=decision.met,
        reason=decision.reason,
        thresholds=decision.classes,
    )


def run_epoch(
    model: ModelB,
    frames: tuple[FrameSample, ...] | list[FrameSample],
    weights: PositiveWeights,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> float:
    """Jedno przejście po kadrach uczących. Zwraca stratę złożoną z obu redukcji.

    Kolejność jest losowana ziarnem `seed`, innym w każdej epoce. Wsad
    jest grupą całych kadrów, nie zlepkiem węzłów z różnych nieb. Zlepienie
    dodałoby krawędzie między zdjęciami albo wymusiło padding. Każdy kadr
    idzie własnym przekazem. Część węzłowa dzieli się przez liczbę węzłów
    epoki. Obecność i kara listy dzielą się przez liczbę kadrów epoki.
    Suma tych dwóch średnich jest liczbą wypisywaną po epoce.

    Kadr progu, kadr wyboru epoki albo kadr z odmową podnosi błąd. Ciche
    pominięcie w środku epoki zmieniłoby liczbę kroków bez śladu w wywołaniu.
    Wołający ma podać wynik `training_frames`.

    Część węzłowa nie jest średnią ze średnich wsadów. Każdy wsad dokłada
    sumę swoich składników węzłowych, a na końcu całość dzieli się przez
    wszystkie węzły epoki. Składnik kadrowy dokłada się raz na kadr.
    """

    if batch_size < 1:
        raise ValueError("Rozmiar wsadu musi być dodatni.")
    pending = list(frames)
    if not pending:
        raise ValueError("Epoka nie ma kadrów uczących.")
    for frame in pending:
        if frame.refusal or not is_weight_training(frame.number):
            raise ValueError(
                f"Kadr {frame.name} nie należy do epoki uczącej. "
                "Numer podzielny przez 10, numer o reszcie 1 i odmowa grafu "
                "zostają poza krokiem Adama."
            )
    order = list(range(len(pending)))
    random.Random(seed).shuffle(order)
    model.train()
    total_node_terms = 0.0
    total_nodes = 0
    total_extra = 0.0
    total_frames = 0
    for start in range(0, len(order), batch_size):
        batch = [pending[index] for index in order[start : start + batch_size]]
        optimizer.zero_grad(set_to_none=True)
        loss, nodes, extra = batch_loss(model, batch, weights, device)
        if not bool(torch.isfinite(loss).all()):
            raise ValueError("Strata wsadu nie jest skończona. Krok optymalizatora nie został wykonany.")
        loss.backward()
        optimizer.step()
        node_mean = float(loss.detach()) - float(extra.detach())
        total_node_terms += node_mean * nodes
        total_nodes += nodes
        total_extra += float(extra.detach()) * len(batch)
        total_frames += len(batch)
    if total_nodes < 1 or total_frames < 1:
        raise ValueError("Epoka nie policzyła żadnego węzła.")
    return total_node_terms / total_nodes + total_extra / total_frames


def run_epoch_from_graphs(
    model: ModelB,
    paths: tuple[Path, ...] | list[Path],
    figure_ids: tuple[str, ...],
    weights: PositiveWeights,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> float:
    """Jedno przejście po plikach grafów uczących. Wzór straty jest ten sam.

    Kolejność jest losowana ziarnem `seed`, innym w każdej epoce, po
    indeksach ścieżek ułożonych numerem kadru. Wsad jest grupą całych
    kadrów. Część węzłowa dzieli się przez liczbę węzłów epoki. Obecność
    i kara listy dzielą się przez liczbę kadrów epoki. Suma tych dwóch
    średnich jest liczbą wypisywaną po epoce.

    Kadr progu, kadr wyboru epoki albo kadr z odmową podnosi błąd przy
    swoim wsadzie. Ciche pominięcie zmieniłoby liczbę kroków. Wołający
    podaje ścieżki już odfiltrowane tak jak `training_frames`.
    """

    if batch_size < 1:
        raise ValueError("Rozmiar wsadu musi być dodatni.")
    pending = list(paths)
    if not pending:
        raise ValueError("Epoka nie ma kadrów uczących.")
    order = list(range(len(pending)))
    random.Random(seed).shuffle(order)
    model.train()
    total_node_terms = 0.0
    total_nodes = 0
    total_extra = 0.0
    total_frames = 0
    for start in range(0, len(order), batch_size):
        batch = [
            load_graph(pending[index], figure_ids)
            for index in order[start : start + batch_size]
        ]
        for frame in batch:
            if frame.refusal or not is_weight_training(frame.number):
                raise ValueError(
                    f"Kadr {frame.name} nie należy do epoki uczącej. "
                    "Numer podzielny przez 10, numer o reszcie 1 i odmowa grafu "
                    "zostają poza krokiem Adama."
                )
        optimizer.zero_grad(set_to_none=True)
        loss, nodes, extra = batch_loss(model, batch, weights, device)
        if not bool(torch.isfinite(loss).all()):
            raise ValueError("Strata wsadu nie jest skończona. Krok optymalizatora nie został wykonany.")
        loss.backward()
        optimizer.step()
        node_mean = float(loss.detach()) - float(extra.detach())
        total_node_terms += node_mean * nodes
        total_nodes += nodes
        total_extra += float(extra.detach()) * len(batch)
        total_frames += len(batch)
    if total_nodes < 1 or total_frames < 1:
        raise ValueError("Epoka nie policzyła żadnego węzła.")
    return total_node_terms / total_nodes + total_extra / total_frames


def _release_graph(frame: FrameSample) -> None:
    """Puszcza tensory grafu i zostawia etykietę figur.

    Długość listy i próg obecności czytają kolumny etykiety oraz odmowę.
    Cechy, krawędzie i kąty po sigmoidzie nie wracają do rachunku. Przy
    dwudziestu tysiącach kadrów progu te tensory byłyby drugim egzemplarzem
    grafu obok samych ocen.
    """

    frame.features = torch.empty((0, 2))
    frame.source = torch.empty(0, dtype=torch.long)
    frame.target = torch.empty(0, dtype=torch.long)
    frame.angles = torch.empty((0, 4))
    frame.noise = torch.empty(0)
    frame.field = torch.empty(0)


def _scored_selection(model: ModelB, paths, figure_ids: tuple[str, ...], device: torch.device):
    """Oddaje pary kadr–sigmoid figur po jednym kadrze reszty 1.

    Plik grafu jest puszczany po oddaniu pary. Odmowa zostaje w parze:
    rachunek procentów sam ją pomija i nie bierze zer za przewidziany brak.
    """

    for path in paths:
        frame = load_graph(path, figure_ids)
        scores = score_one(model, frame, device)
        yield frame, scores.figures


def score_one(model: ModelB, frame: FrameSample, device: torch.device) -> FrameScores:
    """Liczy sigmoid jednego kadru. Odmowa i pusty graf dostają zera.

    Sieć przechodzi w tryb ewaluacji. Głowy szumu i gwiazdy pola powstają
    w grafie, ale do puli nie wracają. Na odmowie nie ma przekazu, więc
    zera nie są przewidywaniem sieci. Wołający, który liczy procenty,
    te kadry pomija.
    """

    model.eval()
    nodes = int(frame.features.shape[0])
    if frame.refusal or nodes == 0:
        return FrameScores(
            figures=torch.zeros((nodes, FIGURE_COUNT), dtype=torch.float32),
            presence=torch.zeros(FIGURE_COUNT, dtype=torch.float32),
        )
    with torch.no_grad():
        logits = model(
            frame.features.to(device),
            frame.source.to(device),
            frame.target.to(device),
            frame.angles.to(device),
        )
    return FrameScores(
        figures=torch.sigmoid(logits.figures).detach().cpu(),
        presence=torch.sigmoid(logits.presence).detach().cpu(),
    )


def score_frames(
    model: ModelB, frames: tuple[FrameSample, ...] | list[FrameSample], device: torch.device
) -> list[FrameScores]:
    """Liczy sigmoid 88 figur i sigmoid obecności. Głowy pomocnicze wyrzuca.

    Sieć i tak ma te głowy w grafie, więc przejście w przód je wytwarza.
    Do puli wraca blok figur oraz 88 sigmoidów obecności. Na kadrze z odmową
    funkcja zwraca zera o właściwym kształcie, żeby lista była równoliczna
    z kadrami. Wybór progu te zera pomija, bo czyta pole `refusal`.
    """

    model.eval()
    return [score_one(model, frame, device) for frame in frames]



def load_checkpoint(path: Path | str, device: str = "cpu") -> tuple[ModelB, dict]:
    """Wczytuje wagi zapisane przez tę pętlę i zostawia sieć w trybie ewaluacji.

    `weights_only` jest wyłączone, bo plik niesie słownik z listami
    identyfikatorów i z opisem progu, nie sam tensor. Plik pochodzi
    z tego modułu. Cudzego pliku `.pt` tą funkcją się nie otwiera.
    Niezgodny format albo niezgodny kształt głowy jest błędem: archiwum
    wag sprzed głowy obecności ma format 1 i do tej sieci nie pasuje.
    """

    payload = torch.load(Path(path), map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != WEIGHT_FORMAT:
        raise ValueError(f"Plik wag nie jest w formacie {WEIGHT_FORMAT}.")
    model = ModelB()
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload["opis"]


def _require_device(config: TrainingConfig) -> None:
    """Odmawia CUDA, gdy ta instalacja PyTorcha jej nie widzi.

    Ciche przejście na CPU zapisałoby w pliku wag urządzenie inne niż to,
    które policzyło przebieg. Plik ma mówić prawdę o kroku, który poszedł.
    """

    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "Konfiguracja żąda cuda, a ta instalacja PyTorcha nie widzi karty. "
            "Przebieg nie schodzi cicho na CPU."
        )


def _require_frame_set(frames: tuple[FrameSample, ...], prepared: TrainingInputs) -> None:
    """Sprawdza, że wczytane pliki są dokładnie zestawem z manifestu.

    Brakujący numer albo numer spoza zakresu 1..liczba kadrów znaczy, że
    katalog nie jest tym zestawem, którego ziarno i liczebność właśnie
    przeszły zakaz zbioru odbioru. Ziarno zapisane w każdym pliku musi
    być ziarnem manifestu. Mieszanka dwóch przebiegów generatora w jednym
    katalogu uczyłaby wag na niebie, którego manifest nie opisuje.
    """

    expected = set(range(1, prepared.run.count + 1))
    got = {frame.number for frame in frames}
    if got != expected:
        missing = sorted(expected - got)[:5]
        extra = sorted(got - expected)[:5]
        raise ValueError(
            "Pliki kadrów nie pokrywają zakresu 1.."
            f"{prepared.run.count}. Brakujące przykłady: {missing}. "
            f"Numery spoza zakresu: {extra}."
        )
    for frame in frames:
        if frame.seed != prepared.run.seed:
            raise ValueError(
                f"Kadr {frame.name} ma ziarno {frame.seed}, "
                f"a manifest {prepared.run.seed}."
            )
        if frame.figure_ids != frames[0].figure_ids:
            raise ValueError(f"Kadr {frame.name} ma inną kolejność figur niż pierwszy kadr.")


def _write_epoch(
    model: ModelB,
    weights: PositiveWeights,
    prepared: TrainingInputs,
    figure_ids: tuple[str, ...],
    report: EpochReport,
    counts: tuple[int, ...],
) -> tuple[Path, Path]:
    """Zapisuje jedną epokę pod osobną nazwą, zanim wiadomo, która wygra.

    Katalog `epoki` leży w katalogu wyjścia przebiegu. Numer w nazwie ma
    trzy cyfry, więc pliki sortują się tak samo jak numery epok. Opis tej
    epoki nie ma jeszcze progu ani długości listy: oba liczy się dopiero
    na zamrożonych wagach.
    """

    folder = prepared.config.output_dir / "epoki"
    folder.mkdir(parents=True, exist_ok=True)
    stub = folder / f"epoka_{report.epoch:03d}"
    opis = _describe(
        weights,
        prepared,
        figure_ids,
        report,
        decision=None,
        lengths=None,
        choice_reason="Epoka zapisana przed wyborem. Próg i długości liczy się po zamrożeniu.",
        budget_ten_met=False,
        recall_budget_met=False,
        short_budget_met=False,
        reports=(report,),
        counts=counts,
    )
    return _dump(model, opis, stub.with_suffix(".pt"), stub.with_suffix(".json"))


def _write(
    model: ModelB,
    weights: PositiveWeights,
    prepared: TrainingInputs,
    figure_ids: tuple[str, ...],
    report: EpochReport,
    decision: PresenceDecision | None,
    lengths: LengthDecision | None = None,
    choice_reason: str = "",
    budget_ten_met: bool = False,
    recall_budget_met: bool = False,
    short_budget_met: bool = False,
    reports: tuple[EpochReport, ...] = (),
    counts: tuple[int, ...] = (),
) -> tuple[Path, Path]:
    """Zapisuje końcowe wagi i czytelny opis obok nich.

    `wagi.pt` niesie tensory. `wagi.json` niesie to, co da się przeczytać
    bez PyTorcha: liczebności, wagi klas, sufit, medianę pomiaru, epokę,
    dwa procenty, długości list i decyzję progu. Sam JSON nie wystarcza,
    żeby policzyć sigmoid. Jest po to, żeby odbiór sprawdził stosunek
    zer do jedynek i wybraną epokę bez wczytywania stanu sieci.

    Test zapisu woła tę funkcję z progiem jeszcze nieliczonym. Wtedy
    `report` jest epoką, którą właśnie zapisano, a pola progu zostają puste.
    """

    opis = _describe(
        weights,
        prepared,
        figure_ids,
        report,
        decision,
        lengths,
        choice_reason,
        budget_ten_met,
        recall_budget_met,
        short_budget_met,
        reports,
        counts,
    )
    folder = prepared.config.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    return _dump(model, opis, folder / "wagi.pt", folder / "wagi.json")


def _dump(model: ModelB, opis: dict, checkpoint: Path, sidecar: Path) -> tuple[Path, Path]:
    """Zapisuje ten sam opis do torch i do JSON.

    Tensory idą na CPU, żeby plik dało się czytać na maszynie bez karty,
    nawet gdy krok liczył się na CUDA. JSON dostaje polskie znaki i końcówkę
    linii LF, tak jak reszta plików tego katalogu.
    """

    torch.save(
        {
            "format": WEIGHT_FORMAT,
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "opis": opis,
        },
        checkpoint,
    )
    sidecar.write_text(
        json.dumps(opis, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return checkpoint, sidecar


def _attempt_rows(attempts) -> list[dict]:
    """Zamienia próby progu na słowniki, które da się zapisać w JSON.

    Udział nieobecnych nazywa się złożeniem, bo klasa dwóch gwiazd liczy
    parę, a pozostałe klasy trójkę. Pole niesie ten sam rachunek.
    """

    return [
        {
            "prog": attempt.threshold,
            "odzysk": attempt.recall,
            "odzysk_bez_progu": attempt.baseline,
            "spadek": attempt.drop,
            "udzial_nieobecnych_z_zlozeniem": attempt.absent_triple_rate,
            "seedowalne": attempt.seedable,
            "odzyskane": attempt.recovered,
            "nieobecne": attempt.absent,
            "nieobecne_z_zlozeniem": attempt.absent_with_triple,
            "spelniony": attempt.met,
        }
        for attempt in attempts
    ]


def _describe(
    weights: PositiveWeights,
    prepared: TrainingInputs,
    figure_ids: tuple[str, ...],
    report: EpochReport,
    decision: PresenceDecision | None,
    lengths: LengthDecision | None,
    choice_reason: str,
    budget_ten_met: bool,
    recall_budget_met: bool,
    short_budget_met: bool,
    reports: tuple[EpochReport, ...],
    counts: tuple[int, ...],
) -> dict:
    """Składa słownik opisu wag. Liczby biorą się z tensorów przez `.item()`.

    Bez `.item()` do JSON wszedłby opis tensora, a nie liczba. Liczebności
    są całkowite, bo etykieta jest zerem albo jedynką. Rzutowanie przez
    `int` obcina ewentualny pył float64, nie zaokrągla w górę połówek:
    suma zer i jedynek typu float z samych wartości 0 i 1 wypada na
    liczbach całkowitych.
    """

    if decision is None:
        gate = {
            "wybrany": None,
            "spelniony": False,
            "powod": "Próg obecności jest liczony po zamrożeniu wybranej epoki.",
            "proby": [],
            "klasy": [],
        }
    else:
        gate = {
            "wybrany": decision.chosen,
            "spelniony": decision.met,
            "powod": decision.reason,
            "proby": _attempt_rows(decision.attempts),
            "klasy": [
                {
                    "klasa": item.star_class,
                    "wybrany": item.chosen,
                    "spelniony": item.met,
                    "powod": item.reason,
                    "proby": _attempt_rows(item.attempts),
                }
                for item in decision.classes
            ],
        }
    if lengths is None:
        length_block = {
            "lista": [],
            "gwiazdy_katalogu": list(counts),
            "uwagi": [],
            "diagnostyka": [],
        }
    else:
        length_block = {
            "lista": list(lengths.lengths),
            "gwiazdy_katalogu": list(counts),
            "uwagi": list(lengths.notes),
            "diagnostyka": [
                {
                    "dlugosc": row.length,
                    "odzysk_trzech": row.recall_three,
                    "odzysk_wilk": row.wolf,
                    "odzysk_strzelec": row.sagittarius,
                    "odzysk_orion": row.orion,
                    "recall_wierzcholkow": row.vertex_recall,
                    "trojki_na_kadr": row.triples_per_frame,
                    "trojki_kombinatoryjne": row.combinatorial,
                }
                for row in lengths.rows
            ],
        }
    raw = weights.raw_figures if weights.raw_figures is not None else weights.figures
    presence = None if weights.presence_weight is None else [float(value) for value in weights.presence_weight.tolist()]
    return {
        "format": WEIGHT_FORMAT,
        "epoka": report.epoch,
        "strata_epoki": float(report.loss),
        "wybor_epoki": {
            "powod": choice_reason,
            "budzet_10": budget_ten_met,
            "budzet_odzysku_90": recall_budget_met,
            "budzet_krotkich_90": short_budget_met,
            "odzysk": report.recall,
            "odzyskane": report.recovered,
            "seedowalne": report.seedable,
            "drugi_procent": report.absent_triple_rate,
            "nieobecne_z_trojka": report.absent_with_triple,
            "nieobecne": report.absent,
            "odzysk_pary": report.recall_pair,
            "odzyskane_pary": report.recovered_pair,
            "seedowalne_pary": report.seedable_pair,
            "odzysk_trzech_gwiazd": report.recall_three_star,
            "odzyskane_trzy_gwiazdy": report.recovered_three_star,
            "seedowalne_trzy_gwiazdy": report.seedable_three_star,
            "odzysk_czterech_gwiazd": report.recall_four,
            "odzyskane_cztery_gwiazdy": report.recovered_four,
            "seedowalne_cztery_gwiazdy": report.seedable_four,
            "udzial_nieobecnych_z_para": report.false_pair_rate,
            "nieobecne_z_para": report.false_pairs,
            "nieobecne_pary": report.pair_absent,
            "epoki": [
                {
                    "epoka": item.epoch,
                    "strata": item.loss,
                    "odzysk": item.recall,
                    "drugi_procent": item.absent_triple_rate,
                    "odzysk_pary": item.recall_pair,
                    "odzysk_trzech_gwiazd": item.recall_three_star,
                    "odzysk_czterech_gwiazd": item.recall_four,
                    "udzial_nieobecnych_z_para": item.false_pair_rate,
                }
                for item in reports
            ],
        },
        "pomiar": {
            "plik": str(prepared.config.measurement),
            "mediana": prepared.measurement["wynik"]["mediana"],
            "warstwy": prepared.measurement["decyzja"]["warstwy"],
            "agregacja": prepared.measurement["decyzja"]["agregacja"],
        },
        "identyfikatory": list(figure_ids),
        "sufit_wagi_jedynki": weights.positive_weight_cap,
        "wagi_dodatnie": {
            "figury": [float(value) for value in weights.figures.tolist()],
            "figury_przed_sufitem": [float(value) for value in raw.tolist()],
            "szum": float(weights.noise),
            "gwiazda_pola": float(weights.field),
            "obecnosc": presence,
            "obecnosc_klasy": [
                {
                    "klasa": key,
                    "jedynki": ones,
                    "zera": zeros,
                    "waga": weight,
                }
                for key, ones, zeros, weight in weights.presence_classes
            ],
        },
        "liczebnosci": {
            "wezly": weights.nodes,
            "jedynki_figur": [int(value) for value in weights.one_figures.tolist()],
            "zera_figur": [int(value) for value in weights.zero_figures.tolist()],
            "jedynki_szumu": weights.one_noise,
            "zera_szumu": weights.zero_noise,
            "jedynki_gwiazdy_pola": weights.one_field,
            "zera_gwiazdy_pola": weights.zero_field,
            "jedynki_obecnosci": weights.presence_ones,
            "zera_obecnosci": weights.presence_zeros,
        },
        "generator": {
            "rola": prepared.run.role,
            "count": prepared.run.count,
            "seed": prepared.run.seed,
            "output": str(prepared.run.output),
        },
        "trening": {
            "epoki": prepared.config.epochs,
            "rozmiar_wsadu": prepared.config.batch_size,
            "krok_uczenia": prepared.config.learning_rate,
            "ziarno": prepared.config.seed,
            "urzadzenie": prepared.config.device,
            "wygaszanie_wag": 0.0,
            "sufit_wagi_jedynki": prepared.config.positive_weight_cap,
        },
        "dlugosci": length_block,
        "prog_obecnosci": gate,
    }
