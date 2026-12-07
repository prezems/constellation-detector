"""Pętla ucząca: epoki na kadrach z grafem, zapis ostatniej epoki.

Optymalizator to Adam z krokiem z pliku konfiguracji i z zerowym
wygaszaniem wag. Procedura nie nazywa optymalizatora. Wygaszanie wag
ściągałoby logity do zera, a same zera są właśnie tą pomyłką, przed którą
istnieje waga klas. Dlatego składnik wygaszania jest zapisany jako zero,
a nie pominięty jako domyślne ustawienie biblioteki.

Ziarno PyTorch dotyczy wyłącznie losowania wag początkowych. Kolejność
kadrów w epoce losuje biblioteka standardowa, ziarnem `ziarno + numer
epoki`. Dwa niezależne ciągi sprawiają, że dopisanie komunikatu albo
zmiana kolejności operacji na tensorach nie przestawia porządku kadrów,
a przestawienie porządku nie zmienia wag startowych.

Urządzenie domyślne to CPU. Sieć ma 27675 wag. Taka liczba nie wypełnia
karty graficznej, a przenoszenie małych kadrów między pamięciami tylko
dodaje kopiowanie. `cuda` w pliku jest możliwe, gdy instalacja PyTorcha
ją widzi. Brak CUDA przy `urzadzenie: cuda` jest błędem, nie cichym
zejściem na procesor: przebieg ma liczyć to, co jest napisane w pliku.

Pętla nie generuje kadrów, nie liczy solvera i nie ogłasza 80% ani 95%.
"""

from dataclasses import dataclass
from pathlib import Path
import json
import random

import torch

from model_b.konfiguracja import TrainingConfig, load_training_config
from model_b.loader import FrameSample, figure_ids_from_catalog, load_directory
from model_b.siec import ModelB
from model_b.strata import batch_loss


# Format pliku wag. Stoi tutaj, a nie w sieci, bo sam obiekt ModelB da się
# zbudować bez zapisu. Zapis jest zdarzeniem pętli. Wersja 3 niesie głowę
# obecności z szerokością szczytu zależną od liczby gwiazd, cztery progi
# klas 2, 3, 4 i 5 oraz listy krótkich figur. Wersja 2 tego nie ma i do
# tej sieci nie pasuje.
WEIGHT_FORMAT = "model_b_wagi 3"


@dataclass(frozen=True)
class TrainResult:
    """Ścieżki zapisu i numer ostatniej epoki.

    `checkpoint` jest plikiem `wagi.pt`. `sidecar` jest czytelnym opisem
    obok, w `wagi.json`.
    """

    checkpoint: Path
    sidecar: Path
    epochs: int
    chosen_epoch: int


def train(config_path: Path | str) -> TrainResult:
    """Uczy wagi i zapisuje ostatnią epokę.

    Start odpada, zanim powstanie pierwszy tensor, gdy katalogu kadrów nie
    ma. Generowanie kadrów jest osobnym uruchomieniem generatora. Ta funkcja
    go nie zastępuje.

    Plik końcowy `wagi.pt` jest kopią ostatniej epoki. Przerwany
    przebieg zostawia ostatnią skończoną epokę, nie pół kroku.
    """

    config = load_training_config(config_path)
    _require_device(config)
    if not config.frames_dir.is_dir():
        raise ValueError(
            f"Nie ma katalogu kadrów {config.frames_dir}. "
            "Zestaw uczący tworzy generator. Ten moduł kadrów nie generuje."
        )
    figure_ids = figure_ids_from_catalog(config.catalog)
    frames = load_directory(config.frames_dir, figure_ids)
    learn = tuple(frame for frame in frames if not frame.refusal)
    if not learn:
        raise ValueError("Nie został żaden kadr uczący z grafem.")
    device = torch.device(config.device)
    # Ziarno wag początkowych. Osobne od ziarna kolejności kadrów.
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    model = ModelB().to(device)
    # weight_decay=0 jest celowe. Domyślne zero biblioteki wyglądałoby jak
    # brak decyzji. Wygaszanie ciągnie logity do zera.
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=0.0
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = config.output_dir / "wagi.pt"
    sidecar = config.output_dir / "wagi.json"
    last_loss = 0.0
    for epoch in range(1, config.epochs + 1):
        last_loss = run_epoch(
            model,
            learn,
            optimizer,
            config.batch_size,
            device,
            config.seed + epoch,
        )
        print(
            f"epoka {epoch}/{config.epochs} strata {last_loss:.6f}",
            flush=True,
        )
        _dump(
            model,
            {"identyfikatory": list(figure_ids), "epoka": epoch},
            checkpoint,
            sidecar,
        )
    return TrainResult(
        checkpoint=checkpoint,
        sidecar=sidecar,
        epochs=config.epochs,
        chosen_epoch=config.epochs,
    )


def run_epoch(
    model: ModelB,
    frames: tuple[FrameSample, ...] | list[FrameSample],
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> float:
    """Jedno przejście po kadrach uczących. Zwraca stratę złożoną po węzłach.

    Kolejność jest losowana ziarnem `seed`, innym w każdej epoce. Wsad
    jest grupą całych kadrów, nie zlepkiem węzłów z różnych nieb. Zlepienie
    dodałoby krawędzie między zdjęciami albo wymusiło padding. Każdy kadr
    idzie własnym przekazem. Część węzłowa dzieli się przez liczbę węzłów
    epoki.

    Kadr z odmową podnosi błąd. Ciche pominięcie w środku epoki zmieniłoby
    liczbę kroków bez śladu w wywołaniu.

    Część węzłowa nie jest średnią ze średnich wsadów. Każdy wsad dokłada
    sumę swoich składników węzłowych, a na końcu całość dzieli się przez
    wszystkie węzły epoki.
    """

    if batch_size < 1:
        raise ValueError("Rozmiar wsadu musi być dodatni.")
    pending = list(frames)
    if not pending:
        raise ValueError("Epoka nie ma kadrów uczących.")
    for frame in pending:
        if frame.refusal:
            raise ValueError(
                f"Kadr {frame.name} nie należy do epoki uczącej. "
                "Odmowa grafu zostaje poza krokiem Adama."
            )
    order = list(range(len(pending)))
    random.Random(seed).shuffle(order)
    model.train()
    total_node_terms = 0.0
    total_nodes = 0
    for start in range(0, len(order), batch_size):
        batch = [pending[index] for index in order[start : start + batch_size]]
        optimizer.zero_grad(set_to_none=True)
        loss, nodes = batch_loss(model, batch, device)
        if not bool(torch.isfinite(loss).all()):
            raise ValueError("Strata wsadu nie jest skończona. Krok optymalizatora nie został wykonany.")
        loss.backward()
        optimizer.step()
        total_node_terms += float(loss.detach()) * nodes
        total_nodes += nodes
    if total_nodes < 1:
        raise ValueError("Epoka nie policzyła żadnego węzła.")
    return total_node_terms / total_nodes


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
