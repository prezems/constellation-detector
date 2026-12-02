"""Entropia binarna, kara składu dwunastki i entropia obecności figury.

Waga węzłowa jest osobna dla każdej z 88 głów i osobna dla szumu oraz dla
gwiazdy pola. Liczy się ją na węzłach, które wchodzą do straty: kadry
uczące, z grafem, bez numerów podzielnych przez 10 i bez numerów o reszcie 1.
Kadr progu albo kadr wyboru epoki przesunąłby stosunek, a potem ta sama
próbka ustawiałaby próg albo wybierała epokę.

Waga jedynki głowy figury jest obcinana z góry. Sufit startowy wynosi 50:
pominięty wierzchołek kosztuje tyle co pięćdziesiąt fałszywych jedynek,
a nie kilka tysięcy. Bez sufitu jeden Sekstant w wsadzie przesuwa wagi
mocniej niż cała reszta kadru. Szum i gwiazda pola zostają przy surowym
stosunku zer do jedynek. Sufit ich nie dotyczy, bo nie one dają wagę
rzędu tysięcy.

Obok entropii węzłowej stoi kara listy. Entropia nadal uczy, który punkt
jest wierzchołkiem. Kara uczy składu listy. Figura od pięciu gwiazd ma
mieć trzeci prawdziwy wierzchołek nad dwunastym logitem, z zapasem 1.
Figura o dwóch, trzech albo czterech gwiazdach patrzy na długość n+2:
cztery, pięć albo sześć miejsc. W epokach ta długość jest stała. Pomiar
dłuższej listy odbywa się na zamrożonych wagach i tej liczby w stracie
nie zmienia.

Trzeci składnik to entropia obecności: jedna liczba na figurę i kadr.
Jedynka zależy od klasy. Dwie gwiazdy: obie w pliku. Trzy gwiazdy:
wszystkie trzy. Cztery gwiazdy: co najmniej trzy. Od pięciu gwiazd:
co najmniej pięć. Waga jedynki jest liczona osobno w każdej klasie.
Nie jest wagą węzłową Sekstanta i sufit 50 jej nie ucina.

Redukcja entropii węzłowej idzie po węzłach, a potem głowy się dodaje.
Kara listy i entropia obecności są najpierw sprowadzane do jednej liczby
na kadr, a potem uśredniane po kadrach wsadu. Dzięki temu kadr z dwiema
figurami waży w karze listy tyle samo co kadr z dziesięcioma, a kadr
z tysiącem punktów nie zagłusza samej obecności tylko dlatego, że ma
więcej węzłów.
"""

from collections.abc import Iterable
from dataclasses import dataclass
import itertools

import torch
from torch import Tensor
import torch.nn.functional as F

from model_b.loader import FrameSample
from model_b.podzial import is_epoch_selection, is_threshold_frame
from model_b.pula import absent_logit_rank, epoch_list_rank, presence_class, presence_requirement
from model_b.siec import FIGURE_COUNT, HeadLogits, ModelB


# SPOZA: sufit wagi jedynki w entropii figur. Pominięty wierzchołek kosztuje
# co najwyżej tyle, co pięćdziesiąt fałszywych jedynek.
POSITIVE_WEIGHT_CAP = 50.0
# Dwunastka jest długością, której kara uczy w trakcie epok. Pomiar dłuższej
# listy odbywa się na zamrożonych wagach i tej liczby w stracie nie zmienia.
LIST_RANK = 12
# Zapas na logice: trzeci prawdziwy wierzchołek ma wystawać nad dwunasty
# logit o około 1, a nie tylko o epsilona.
LIST_MARGIN = 1.0
# Tyle wierzchołków w pliku punktów robi jedynkę obecności figury od pięciu gwiazd.
# Krótsze figury mają własne progi w `presence_requirement`.
PRESENCE_VERTICES = 5


@dataclass(frozen=True)
class PositiveWeights:
    """Wagi etykiety dodatniej i liczebności, z których te wagi wyszły.

    `figures` ma kształt [88] i jest wagą jedynki po obcięciu sufitem.
    `raw_figures` jest tym samym stosunkiem przed obcięciem, żeby odbiór
    zobaczył, że Sekstant miał kilka tysięcy i został ścięty do sufitu.
    `noise` i `field` są skalarami bez sufitu. Liczebności zostają obok
    wag, bo odbiór ma móc przeliczyć stosunek bez odtwarzania całego zbioru.
    Są w float64, żeby suma jedynek z kilku tysięcy kadrów nie oparła się
    o granicę dokładności float32. Same wagi idą do entropii jako float32,
    bo w tym typie liczy się sieć.

    `presence_weight` ma kształt [88], gdy choć jedna klasa ma obie strony
    etykiety. Każda figura dostaje wagę swojej klasy. Klasa bez jedynki albo
    bez zera zostaje przy wadze 1, a `presence_ready` jest wtedy fałszem.
    `None` znaczy, że żadna klasa nie ma obu stron. Mały kadr testowy tak
    wypada, bo pięciu wierzchołków jednej figury tam nie ma. Pętla ucząca
    na pełnym zestawie wymaga `presence_ready`.

    `presence_classes` to czwórki (klasa, jedynki, zera, waga albo None).
    Klasa 5 znaczy pięć i więcej gwiazd. `star_counts` jest liczebnością
    katalogu, której używa kara listy. Pusta krotka znaczy same piątki.
    """

    figures: Tensor
    noise: Tensor
    field: Tensor
    zero_figures: Tensor
    one_figures: Tensor
    zero_noise: int
    one_noise: int
    zero_field: int
    one_field: int
    nodes: int
    raw_figures: Tensor | None = None
    positive_weight_cap: float = POSITIVE_WEIGHT_CAP
    presence_weight: Tensor | None = None
    presence_zeros: int = 0
    presence_ones: int = 0
    presence_ready: bool = False
    presence_classes: tuple = ()
    star_counts: tuple = ()


def positive_weights(
    frames: Iterable[FrameSample],
    cap: float = POSITIVE_WEIGHT_CAP,
    counts: tuple[int, ...] | list[int] | None = None,
) -> PositiveWeights:
    """Liczy wagę każdej głowy na podanych kadrach uczących.

    Lista ma być już przecedzona przez `training_frames`. Kadr progu,
    kadr wyboru epoki albo kadr z odmową grafu jest błędem wołającego,
    nie okazją do cichego pominięcia. Ciche pominięcie zmieniłoby
    mianownik wagi w sposób, którego nie widać w wywołaniu.

    Wszystkie kadry muszą nieść tę samą oś `figure_ids`. Inaczej kolumna 3
    na jednym kadrze byłaby inną figurą niż kolumna 3 na drugim, a jedna
    waga stałaby przy dwóch nazwach.

    Wzór na głowę węzłową: (liczba węzłów − liczba jedynek) / liczba jedynek,
    a dla 88 figur jeszcze obcięcie do `cap`. Brak jedynki albo brak zera
    na głowie węzłowej podnosi błąd z nazwą głowy. Nie ma wartości zastępczej.
    Sufit nie zastępuje brakującej jedynki: głowy bez jedynki nadal nie ma.

    Etykieta obecności jest liczona z tej samej macierzy figur, osobno
    w klasach 2, 3, 4 oraz 5 i więcej gwiazd. Waga jedynki klasy jest
    stosunkiem zer do jedynek tej klasy. Gdy klasa nie ma obu stron,
    jej figury zostają przy wadze 1, a `presence_ready` jest fałszem.
    Gdy żadna klasa nie ma obu stron, `presence_weight` zostaje puste.
    Mały kadr testowy tak wypada. Pełny przebieg takiego braku nie puszcza.

    Brak ciągu `counts` traktuje każdą figurę jako mającą pięć gwiazd.
    Test stosunku węzłowego nie musi wtedy budować katalogu.

    Wołający może podać listę albo iterator. Iterator jest po to, żeby
    dwieście tysięcy kadrów przeszło jednym przejściem i nie zostało
    w pamięci. Pusta lista i pusty iterator kończą się tym samym błędem.
    """

    try:
        frame_count = len(frames)  # type: ignore[arg-type]
    except TypeError:
        frame_count = None
    if frame_count == 0:
        raise ValueError("Nie ma kadrów, z których liczy się wagę klas.")
    if not cap > 0:
        raise ValueError(f"Sufit wagi jedynki musi być dodatni, a jest {cap}.")
    frame_iter = iter(frames)
    try:
        first = next(frame_iter)
    except StopIteration:
        raise ValueError("Nie ma kadrów, z których liczy się wagę klas.") from None
    catalog = _as_counts(counts)
    ids = first.figure_ids
    ones_figures = torch.zeros(FIGURE_COUNT, dtype=torch.float64)
    ones_noise = 0.0
    ones_field = 0.0
    class_ones = {2: 0, 3: 0, 4: 0, 5: 0}
    class_pairs = {2: 0, 3: 0, 4: 0, 5: 0}
    nodes = 0
    for frame in itertools.chain((first,), frame_iter):
        if frame.figure_ids != ids:
            raise ValueError("Kadry uczące mają różne kolejności figur.")
        if frame.refusal:
            raise ValueError(
                f"Kadr {frame.name} ma odmowę grafu. Jego węzły nie wchodzą do straty, "
                "więc nie mogą wejść do wagi. Podaj listę z training_frames."
            )
        if is_threshold_frame(frame.number) or is_epoch_selection(frame.number):
            raise ValueError(
                f"Kadr {frame.name} nie uczy wag. Waga klas liczy się bez numerów "
                "podzielnych przez 10 i bez numerów o reszcie 1. Podaj listę z training_frames."
            )
        ones_figures += frame.figures.sum(dim=0).to(torch.float64)
        ones_noise += float(frame.noise.sum())
        ones_field += float(frame.field.sum())
        column_ones = frame.figures.sum(dim=0)
        for figure, stars in enumerate(catalog):
            key = presence_class(stars)
            class_pairs[key] += 1
            if float(column_ones[figure]) >= presence_requirement(stars):
                class_ones[key] += 1
        nodes += int(frame.figures.shape[0])
    if nodes < 1:
        raise ValueError("Kadry uczące nie mają węzłów.")
    zero_figures = torch.full((FIGURE_COUNT,), float(nodes), dtype=torch.float64) - ones_figures
    _require_both("szum", ones_noise, nodes - ones_noise)
    _require_both("gwiazda pola", ones_field, nodes - ones_field)
    for column, figure_id in enumerate(ids):
        _require_both(figure_id, float(ones_figures[column]), float(zero_figures[column]))
    raw = (zero_figures / ones_figures).to(torch.float32)
    capped = torch.clamp(raw, max=float(cap))
    seen = {presence_class(stars) for stars in catalog}
    vector = torch.ones(FIGURE_COUNT, dtype=torch.float32)
    classes = []
    any_defined = False
    ready = True
    for key in (2, 3, 4, 5):
        if key not in seen:
            continue
        class_one = class_ones[key]
        class_zero = class_pairs[key] - class_one
        weight = None
        if class_one > 0 and class_zero > 0:
            weight = class_zero / class_one
            any_defined = True
            for figure, stars in enumerate(catalog):
                if presence_class(stars) == key:
                    vector[figure] = float(weight)
        else:
            ready = False
        classes.append((key, class_one, class_zero, None if weight is None else float(weight)))
    presence_ones = sum(class_ones.values())
    presence_zeros = sum(class_pairs.values()) - presence_ones
    presence_weight = vector if any_defined else None
    if not any_defined:
        ready = False
    return PositiveWeights(
        figures=capped,
        noise=torch.tensor((nodes - ones_noise) / ones_noise, dtype=torch.float32),
        field=torch.tensor((nodes - ones_field) / ones_field, dtype=torch.float32),
        zero_figures=zero_figures,
        one_figures=ones_figures,
        zero_noise=int(nodes - ones_noise),
        one_noise=int(ones_noise),
        zero_field=int(nodes - ones_field),
        one_field=int(ones_field),
        nodes=nodes,
        raw_figures=raw,
        positive_weight_cap=float(cap),
        presence_weight=presence_weight,
        presence_zeros=int(presence_zeros),
        presence_ones=int(presence_ones),
        presence_ready=ready,
        presence_classes=tuple(classes),
        star_counts=tuple(catalog),
    )


def batch_loss(
    model: ModelB,
    frames: tuple[FrameSample, ...] | list[FrameSample],
    weights: PositiveWeights,
    device: torch.device,
) -> tuple[Tensor, int, Tensor]:
    """Zwraca stratę wsadu, liczbę węzłów i składnik liczony na kadrach.

    Trzeci element to entropia obecności plus kara listy, już uśrednione
    po kadrach wsadu. Epoka składa z niego średnią po kadrach, a z iloczynu
    straty węzłowej i liczby węzłów średnią po węzłach. Pomnożenie całego
    skalara przez liczbę węzłów dodałoby karze listy wagę kadru o tysiącu
    punktów.

    Strata jest skalarem z gradientem. Drugi element jest liczbą węzłów,
    żeby epoka mogła złożyć średnią węzłową po całym przejściu, a nie
    średnią ze średnich wsadów. Wsad pusty albo złożony z samych odmów nie
    powinien tu dojść. Funkcja i tak odmawia, gdy węzłów nie ma: dzielenie
    przez zero zamieniłoby brak danych w NaN i krok optymalizatora.

    Składnik głowy węzłowej jest binarną entropią z logitów. `pos_weight`
    mnoży tylko człon jedynki. Przy wadze n0/n1, już po suficie, suma
    członów jedynki i suma członów zera jednej głowy mają ten sam rząd,
    gdy model jest przy logitach zero i waga nie została obcięta. Po
    obcięciu rzadka głowa nie dominuje wsadu.

    Do tej średniej węzłowej dodawana jest średnia po kadrach wsadu z dwóch
    liczb: entropii obecności oraz kary listy. Obie są już jedną liczbą
    na kadr. Nie dzieli się ich drugi raz przez liczbę węzłów, bo wtedy
    kadr o tysiącu punktów zgasiłby karę, która ma ważyć tyle samo przy
    dwóch figurach i przy dziesięciu.

    Głowy figur wchodzą jako macierz [N, 88]. Szum i gwiazda pola są
    dokładane jako kolumny o kształcie [N, 1], bo waga dodatnia w tej
    funkcji PyTorcha ma długość osi klas, a nie długość listy węzłów.
    Spłaszczenie do wektora [N] wzięłoby N za liczbę klas. Obecność jest
    osobno: 88 etykiet kadru. Waga dodatnia ma długość 88 i jest wagą klasy,
    do której figura należy. Figura z klasy bez obu stron dostaje wagę 1.
    """

    if not frames:
        raise ValueError("Wsad nie ma kadrów.")
    totals = torch.zeros(FIGURE_COUNT + 2, dtype=torch.float32, device=device)
    nodes = 0
    frame_extra = torch.zeros((), dtype=torch.float32, device=device)
    figure_weight = weights.figures.to(device)
    noise_weight = weights.noise.to(device).view(1)
    field_weight = weights.field.to(device).view(1)
    if weights.presence_weight is None:
        presence_weight = torch.ones(FIGURE_COUNT, dtype=torch.float32, device=device)
    else:
        presence_weight = weights.presence_weight.to(device).reshape(FIGURE_COUNT)
    catalog = weights.star_counts if weights.star_counts else _as_counts(None)
    for frame in frames:
        if frame.refusal or is_threshold_frame(frame.number) or is_epoch_selection(frame.number):
            raise ValueError(
                f"Kadr {frame.name} nie należy do wsadu uczącego. "
                "Odmowa grafu, numer podzielny przez 10 i numer o reszcie 1 "
                "zostają poza entropią i poza krokiem Adama."
            )
        logits = model(
            frame.features.to(device),
            frame.source.to(device),
            frame.target.to(device),
            frame.angles.to(device),
        )
        totals = totals + _head_sums(logits, frame, figure_weight, noise_weight, field_weight, device)
        frame_extra = frame_extra + _presence_loss(
            logits, frame, presence_weight, catalog, device
        )
        frame_extra = frame_extra + list_penalty(
            logits.figures, frame.figures.to(device), catalog
        )
        nodes += int(frame.features.shape[0])
    if nodes < 1:
        raise ValueError("Wsad nie ma węzłów.")
    extra = frame_extra / len(frames)
    return totals.sum() / nodes + extra, nodes, extra


def list_penalty(
    logits: Tensor,
    labels: Tensor,
    counts: tuple[int, ...] | list[int] | None = None,
) -> Tensor:
    """Zwraca karę składu listy jednego kadru, już podzieloną w obrębie klas.

    `logits` i `labels` mają kształt [N, 88]. Etykieta jest zerem albo jedynką.
    Brak `counts` traktuje każdą figurę jako mającą pięć gwiazd, czyli karę
    dwunastki.

    Figura obecna dokłada softplus, gdy ostatni wymagany prawdziwy logit
    nie wystaje nad logit na pozycji długości epoki o zapas 1. Dla dwóch
    gwiazd wymagany jest drugi prawdziwy nad czwartym logitem. Dla trzech
    trzeci nad piątym. Dla czterech trzeci nad szóstym. Od pięciu gwiazd
    trzeci nad dwunastym. Gdy punktów jest mniej niż ta pozycja, składnik
    wynosi zero, a figura nadal wchodzi do średniej swojej klasy.

    Figura bez ani jednej jedynki dokłada softplus drugiego logitu, gdy ma
    dwie gwiazdy, albo trzeciego, gdy składa trójkę. Przy zbyt małej liczbie
    punktów składnik wynosi zero i figura i tak wchodzi do średniej.

    Figura z jedynkami, ale poniżej progu obecności swojej klasy, nie wchodzi
    do żadnej z tych średnich. Każda klasa jest uśredniana osobno, osobno
    dla figur obecnych i osobno dla nieobecnych, a te średnie się dodają.
    Jedna figura o dwóch gwiazdach nie rozpuszcza się w średniej z Oriona.
    """

    if logits.ndim != 2 or logits.shape[1] != FIGURE_COUNT:
        raise ValueError(
            f"Logity kary listy mają mieć kształt [N, 88], a mają {tuple(logits.shape)}."
        )
    if labels.shape != logits.shape:
        raise ValueError("Etykieta kary listy ma mieć ten sam kształt co logity figur.")
    catalog = _as_counts(counts)
    count = int(logits.shape[0])
    ones = labels.sum(dim=0)
    need = torch.tensor(
        [presence_requirement(stars) for stars in catalog],
        dtype=ones.dtype,
        device=logits.device,
    )
    rank = torch.tensor(
        [epoch_list_rank(stars) for stars in catalog],
        dtype=torch.long,
        device=logits.device,
    )
    true_rank = torch.tensor(
        [2 if presence_class(stars) == 2 else 3 for stars in catalog],
        dtype=torch.long,
        device=logits.device,
    )
    missing_rank = torch.tensor(
        [absent_logit_rank(stars) for stars in catalog],
        dtype=torch.long,
        device=logits.device,
    )
    present = ones >= need
    absent = ones == 0
    present_penalty = torch.zeros(FIGURE_COUNT, dtype=logits.dtype, device=logits.device)
    absent_penalty = torch.zeros(FIGURE_COUNT, dtype=logits.dtype, device=logits.device)
    if count >= 1 and bool(present.any()):
        active = present & (rank <= count) & (true_rank <= count)
        if bool(active.any()):
            rank_logit = _nth_highest(logits, torch.where(active, rank, torch.ones_like(rank)))
            masked = logits.masked_fill(labels <= 0, float("-inf"))
            true_logit = _nth_highest(masked, torch.where(active, true_rank, torch.ones_like(true_rank)))
            raw = F.softplus(rank_logit + LIST_MARGIN - true_logit)
            present_penalty = torch.where(active, raw, present_penalty)
    if count >= 1 and bool(absent.any()):
        active_absent = absent & (missing_rank <= count)
        if bool(active_absent.any()):
            missing_logit = _nth_highest(
                logits, torch.where(active_absent, missing_rank, torch.ones_like(missing_rank))
            )
            raw = F.softplus(missing_logit)
            absent_penalty = torch.where(active_absent, raw, absent_penalty)
    total = logits.new_zeros(())
    classes = torch.tensor(
        [presence_class(stars) for stars in catalog],
        dtype=torch.long,
        device=logits.device,
    )
    for key in (2, 3, 4, 5):
        mask = classes == key
        total = total + _group_mean(present_penalty, present & mask)
        total = total + _group_mean(absent_penalty, absent & mask)
    return total


def _nth_highest(logits: Tensor, rank: Tensor) -> Tensor:
    """Zwraca logit na pozycji `rank` od góry. `rank` jest liczony od 1.

    Wołający podaje pozycję nie większą niż liczba punktów tam, gdzie wynik
    będzie użyty. Na pozostałych kolumnach pozycja jest jedynką, żeby `topk`
    dostał legalny indeks.
    """

    depth = int(rank.max())
    top = torch.topk(logits, k=depth, dim=0).values
    index = rank.to(dtype=torch.long) - 1
    return top[index, torch.arange(logits.shape[1], device=logits.device)]


def _presence_loss(
    logits: HeadLogits,
    frame: FrameSample,
    presence_weight: Tensor,
    counts: tuple[int, ...],
    device: torch.device,
) -> Tensor:
    """Liczy entropię obecności jednego kadru, już uśrednioną po 88 figurach.

    Etykieta figury jest jedynką według klasy: obie gwiazdy, wszystkie trzy,
    co najmniej trzy z czterech albo co najmniej pięć. Waga jedynki mnoży
    tylko człon jedynki i jest wagą klasy tej figury, nie wagą węzłową.
    """

    column_ones = frame.figures.sum(dim=0)
    target = torch.tensor(
        [
            1.0 if float(column_ones[figure]) >= presence_requirement(counts[figure]) else 0.0
            for figure in range(FIGURE_COUNT)
        ],
        device=device,
        dtype=logits.presence.dtype,
    )
    return F.binary_cross_entropy_with_logits(
        logits.presence.unsqueeze(0),
        target.unsqueeze(0),
        pos_weight=presence_weight.reshape(FIGURE_COUNT),
        reduction="mean",
    )


def _as_counts(counts: tuple[int, ...] | list[int] | None) -> tuple[int, ...]:
    """Zwraca 88 liczebności. Brak ciągu znaczy, że każda figura ma pięć gwiazd."""

    if counts is None:
        return tuple(5 for _ in range(FIGURE_COUNT))
    if len(counts) != FIGURE_COUNT:
        raise ValueError(
            f"Liczebności gwiazd mają mieć {FIGURE_COUNT} pozycji, a mają {len(counts)}."
        )
    return tuple(int(count) for count in counts)


def _group_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Średnia po figurach, które weszły do danej kary. Pusta grupa daje zero.

    Zero, a nie brak liczby, pozwala dodać obie kary bez pytania, czy kadr
    w ogóle ma figurę z pięcioma gwiazdami. Kadr złożony z samych nieobecnych
    figur dokłada tylko drugą karę. Kadr, na którym każda figura ma choć
    jedną jedynkę, ale żadna nie ma pięciu, dokłada zero z obu.
    """

    if not bool(mask.any()):
        return values.new_zeros(())
    return values[mask].mean()


def _head_sums(
    logits: HeadLogits,
    frame: FrameSample,
    figure_weight: Tensor,
    noise_weight: Tensor,
    field_weight: Tensor,
    device: torch.device,
) -> Tensor:
    """Sumuje entropię po węzłach. Wynik ma 90 pozycji: 88 figur, szum, pole.

    To jeszcze nie jest średnia. Dzielenie przez liczbę węzłów robi
    `batch_loss`, jednym mianownikiem dla całego wsadu. Sumowanie najpierw
    po węzłach kadru, a uśrednianie osobno w każdym kadrze, wróciłoby do
    głosu „jeden kadr, jeden głos”, którego waga liczona na węzłach nie
    zakłada.
    """

    figure_terms = F.binary_cross_entropy_with_logits(
        logits.figures,
        frame.figures.to(device),
        pos_weight=figure_weight,
        reduction="none",
    )
    noise_terms = F.binary_cross_entropy_with_logits(
        logits.noise.unsqueeze(1),
        frame.noise.to(device).unsqueeze(1),
        pos_weight=noise_weight,
        reduction="none",
    )
    field_terms = F.binary_cross_entropy_with_logits(
        logits.field.unsqueeze(1),
        frame.field.to(device).unsqueeze(1),
        pos_weight=field_weight,
        reduction="none",
    )
    return torch.cat(
        (figure_terms.sum(dim=0), noise_terms.sum(dim=0), field_terms.sum(dim=0))
    )


def _require_both(name: str, ones: float, zeros: float) -> None:
    """Odmawia wagi, gdy któraś z dwóch klas głowy ma liczebność zero.

    Brak jedynki daje dzielenie przez zero. Brak zera daje wagę zero:
    pomyłka na jedynce nic nie kosztuje i głowa może zostać przy samych
    jedynkach. Oba przypadki są poza wzorem „koszt jedynki i koszt zera
    w tym samym rzędzie”. Komunikat wymienia głowę, żeby dało się zobaczyć,
    której figury brakuje na zbiorze uczącym. Sufit 50 tego braku nie
    zakleja.
    """

    if ones <= 0 or zeros <= 0:
        raise ValueError(
            f"Głowa {name} ma {int(ones)} jedynek i {int(zeros)} zer na kadrach uczących. "
            "Waga równa liczbie zer podzielonej przez liczbę jedynek wtedy nie istnieje. "
            "Stałej zastępczej się nie podstawia."
        )
