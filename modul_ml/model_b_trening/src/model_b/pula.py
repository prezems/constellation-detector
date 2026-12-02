"""Pula trójek: długość zależna od figury i próg obecności.

Każda figura dostaje listę. Figura o dwóch, trzech albo czterech gwiazdach
w katalogu startuje od n+2 i może urosnąć o kolejne dwa miejsca, dopóki
odzysk jej własnych gwiazd rośnie o co najmniej jeden punkt procentowy.
Nie dostaje z urzędu dwunastki. Figura od pięciu gwiazd zostaje przy
dotychczasowym marszu: n+2, n+4, n+6, n+8 oraz 12, 16, 20 i 24, z sufitem
24. Dwudziestka czwórka jest sufitem, bo z tylu punktów powstają 2024
trójki i tyle wskazano jako koszt, który solver ma udźwignąć.

Do listy wchodzą punkty o najwyższym sigmoidzie figury. Osobnej podłogi
na sigmoidzie punktu nie ma. Figurę wolno wpuścić do listy tylko wtedy,
gdy sigmoid obecności jest na progu jej klasy albo wyżej. Progi są cztery:
osobno dla dwóch, trzech i czterech gwiazd oraz jeden dla figur od pięciu
gwiazd. Szuka się ich na kadrach podzielnych przez 10, już po wyborze epoki.
Siatka schodzi od 0,99 do 0,01 co jedna setna. W każdej klasie zostaje
najwyższy próg, przy którym odzysk tej klasy spada o co najwyżej jeden
punkt procentowy wobec listy bez progu. Remis rozstrzyga niższy udział
figur tej klasy bez ani jednej jedynki, które mimo to złożyły parę albo
trójkę.

Sigmoid 0,5 nie jest tym progiem. Jest linijką, którą epoki porównuje
osobna funkcja, zanim progi obecności w ogóle powstaną. Długość używana
w tej linijce to dwunastka dla figur od pięciu gwiazd i n+2 dla krótszych.
Ta sama długość stoi w karze listy w trakcie epok.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import Tensor

from model_b.loader import FrameSample
from model_b.siec import FIGURE_COUNT


# Liczby poniżej biorą się z sekcji 4.3, 4.4 i 4.5 procedury. SPOZA: nie są
# polem pliku treningu, żeby przebieg nie mógł cicho podmienić dwunastki,
# sufitu 24, budżetu 10 ani siatki progu.
EPOCH_LIST_LENGTH = 12
# Linijka porównawcza epok. Nie jest progiem rysowania ani progiem obecności.
EPOCH_SIGMOID = 0.5
# Drugi procent epoki ma zejść do tej wartości albo niżej, zanim odzysk wybierze epokę.
ABSENT_TRIPLE_BUDGET = 0.10
# Gdy żadna epoka nie schodzi do budżetu 10, odzysk nie może być gorszy niż ta wartość.
RECALL_BUDGET = 0.90
# Wzrost odzysku, od którego dłuższa lista w ogóle jest brana. Jeden punkt procentowy.
GROWTH_STEP = 0.01
# Spadek odzysku, który próg obecności jeszcze może kosztować. Też jeden punkt.
RECALL_DROP_LIMIT = 0.01
# Pięć gwiazd w katalogu jest granicą dotychczasowej reguły odzysku trzech wierzchołków.
# Poniżej tej granicy figura i tak dostaje listę, ale z własnym odzyskiem i własnym progiem.
MIN_CATALOG_STARS = 5
# Pięć wierzchołków w pliku punktów jest progiem pary figury od pięciu gwiazd.
SEED_VERTICES = 5
# Trzy wierzchołki w puli to warunek odzysku figury, która ma co najmniej trzy gwiazdy.
RECALL_AT_LEAST = 3
# Klasy obecności. Piątka znaczy „pięć i więcej”, nie dokładnie pięć gwiazd.
PRESENCE_CLASSES = (2, 3, 4, 5)
# Sufit długości. Z 24 punktów jest 2024 trójek.
LIST_LENGTH_CAP = 24
DIAGNOSTIC_LENGTHS = (12, 16, 20, 24)
# Siatka progu, od najwyższego. 0,8 nie jest osobną pozycją: siatka idzie co 0,01
# i 0,80 na niej stoi jako zwykła setna, nie jako próg precyzji rysowania.
PRESENCE_GRID = tuple(step / 100 for step in range(99, 0, -1))
NAMED_FIGURES = (
    ("CON western Lup", "wilk"),
    ("CON western Sgr", "strzelec"),
    ("CON western Ori", "orion"),
)


def presence_class(star_count: int) -> int:
    """Zwraca klasę obecności: 2, 3, 4 albo 5. Piątka zbiera figury od pięciu gwiazd.

    Liczba gwiazd mniejsza niż dwa nie ma w katalogu western odpowiednika.
    Funkcja jej nie zamienia na najbliższą klasę, bo taka figura nie ma
    pary, z której dałoby się cokolwiek potwierdzić.
    """

    stars = int(star_count)
    if stars < 2:
        raise ValueError(
            "Klasa obecności wymaga co najmniej dwóch gwiazd w katalogu, "
            f"a dostała {stars}."
        )
    if stars >= MIN_CATALOG_STARS:
        return 5
    return stars


def presence_requirement(star_count: int) -> int:
    """Ile wierzchołków w pliku punktów robi z figury jedynkę obecności.

    Dwie gwiazdy: obie. Trzy gwiazdy: wszystkie trzy, bo tylko wtedy istnieje
    jedyny trójkąt tej figury. Cztery gwiazdy: co najmniej trzy, bo czwarta
    może zginąć w szumie, a trójkąt zostaje. Od pięciu gwiazd: pięć, jak
    dotychczas.
    """

    star_class = presence_class(star_count)
    if star_class == 2:
        return 2
    if star_class == 5:
        return SEED_VERTICES
    return RECALL_AT_LEAST


def recovery_hits(star_count: int) -> int:
    """Ile prawdziwych wierzchołków ma wejść do listy, żeby odzysk uznał parę.

    Dwie gwiazdy: obie. Trzy i cztery gwiazdy oraz figury od pięciu: trzy.
    Przy czterech gwiazdach trzy trafienia znaczą trójkąt, nie całą czwórkę.
    """

    if presence_class(star_count) == 2:
        return 2
    return RECALL_AT_LEAST


def epoch_list_rank(star_count: int) -> int:
    """Długość listy, której pilnuje kara w epokach i linijka wyboru epoki.

    Po zamrożeniu wag długość może urosnąć. Do Adama ta zmierzona długość
    nie wraca. Krótka figura patrzy na n+2. Figura od pięciu gwiazd patrzy
    na dwunastkę.
    """

    stars = int(star_count)
    if presence_class(stars) == 5:
        return EPOCH_LIST_LENGTH
    return stars + 2


def absent_logit_rank(star_count: int) -> int:
    """Który logit kolumny bez jedynki jest karany.

    Figura o dwóch gwiazdach składa parę, więc karany jest drugi logit.
    Pozostałe figury składają trójkę, więc karany jest trzeci.
    """

    if presence_class(star_count) == 2:
        return 2
    return 3


def composition_size(star_class: int) -> int:
    """Ile punktów na liście znaczy złożoną parę albo złożoną trójkę.

    Klasa dwóch gwiazd: dwa punkty. Klasy trzech, czterech i pięciu gwiazd:
    trzy punkty. Tej liczby używa udział figur nieobecnych, które mimo
    progu dostały listę dość długą, żeby solver miał z czego składać.
    """

    if int(star_class) == 2:
        return 2
    return RECALL_AT_LEAST


def star_counts(catalog_path: Path | str, figure_ids: tuple[str, ...]) -> tuple[int, ...]:
    """Zwraca długość listy `stars` każdej figury, w kolejności głów sieci.

    Kolejność jest kolejnością `figure_ids`, a ta jest kolejnością kluczy
    katalogu western. Liczy się długość listy, nie liczba unikalnych HIP
    po przecięciu z inną figurą. Sekstant ma dwa wpisy i dostaje długość 2.
    Wspólny HIP liczy się w każdej figurze, która go wymienia.
    """

    path = Path(catalog_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    by_id = {}
    for body in data["constellations"].values():
        by_id[str(body["source_id"])] = len(body["stars"])
    missing = [figure_id for figure_id in figure_ids if figure_id not in by_id]
    if missing:
        raise ValueError(f"Katalog kresek nie ma figury {missing[0]}.")
    if len(figure_ids) != FIGURE_COUNT:
        raise ValueError(f"Oś figur ma {len(figure_ids)} pozycji, a sieć ma {FIGURE_COUNT}.")
    return tuple(by_id[figure_id] for figure_id in figure_ids)


def candidate_lengths(star_count: int) -> tuple[int, ...]:
    """Kandydaci długości listy jednej figury, od najkrótszego.

    Figura o dwóch, trzech albo czterech gwiazdach ma kandydatów n+2, n+4,
    n+6 i n+8. Nie dostaje stałych długości 12, 16, 20 i 24, chyba że któraś
    z nich wypadnie z tego ciągu. Figura od pięciu gwiazd dokłada te cztery
    stałe długości. Zostają wartości od 3 do 24, bez powtórzeń. Erydan ma
    28 gwiazd, więc n+2 wypada poza sufitem i w kandydatach zostają tylko
    12, 16, 20 i 24.
    """

    stars = int(star_count)
    if stars < 2:
        raise ValueError(
            "Kandydaci długości wymagają co najmniej dwóch gwiazd w katalogu, "
            f"a dostali {stars}."
        )
    raw = [stars + 2, stars + 4, stars + 6, stars + 8]
    if stars >= MIN_CATALOG_STARS:
        raw.extend(DIAGNOSTIC_LENGTHS)
    return tuple(sorted({value for value in raw if 3 <= value <= LIST_LENGTH_CAP}))


def choose_length(recalls: dict[int, float]) -> int:
    """Wybiera najkrótszą długość, po której dalsze wydłużenie już nie podnosi odzysku.

    Marsz idzie od najmniejszego klucza. Kolejna długość wchodzi tylko wtedy,
    gdy jej odzysk jest wyższy o co najmniej jeden punkt procentowy. Pierwsza
    długość, która tego wzrostu nie daje, kończy marsz, nawet gdy jeszcze
    dalsza długość znów by podniosła odzysk. Taką regułę podaje przykład
    Wilka: przy 16 odzysk staje, więc sufitem jest 16, a nie 24.
    """

    if not recalls:
        raise ValueError("Wybór długości listy nie dostał żadnego odzysku.")
    ordered = sorted(recalls)
    chosen = ordered[0]
    for nxt in ordered[1:]:
        if recalls[nxt] >= recalls[chosen] + GROWTH_STEP:
            chosen = nxt
            continue
        break
    return chosen


def combinatorial_triples(length: int) -> int:
    """Liczba trójek z listy o podanej długości.

    Z dwunastu punktów jest 220. Z dwudziestu czterech jest 2024. Wzór to
    długość razy długość-1 razy długość-2, podzielone przez 6. Krótsza
    lista niż trzy punkty daje zero, bo trójkąta z niej nie ma.
    """

    if length < 3:
        return 0
    return length * (length - 1) * (length - 2) // 6


def _threshold_row(presence_threshold) -> Tensor:
    """Zamienia próg na wiersz 88 liczb, po jednej na figurę.

    Float jest wspólnym progiem. Tensor albo ciąg ma mieć dokładnie 88
    pozycji. Wartość spoza przedziału (0, 1] jest błędem wołającego, nie
    cichym obcięciem do siatki.
    """

    if isinstance(presence_threshold, (float, int)) and not isinstance(presence_threshold, bool):
        row = torch.full((FIGURE_COUNT,), float(presence_threshold))
    else:
        row = torch.as_tensor(presence_threshold, dtype=torch.float32).reshape(-1)
        if tuple(row.shape) != (FIGURE_COUNT,):
            raise ValueError(
                f"Próg obecności ma być jedną liczbą albo ciągiem {FIGURE_COUNT} liczb, "
                f"a ma kształt {tuple(row.shape)}."
            )
    if not bool(torch.isfinite(row).all()):
        raise ValueError("Próg obecności nie jest skończony.")
    if bool(((row <= 0) | (row > 1)).any()):
        raise ValueError("Każdy próg obecności ma leżeć w przedziale (0, 1].")
    return row


def triple_pool(
    probabilities: Tensor,
    lengths: tuple[int, ...] | list[int],
    presence: Tensor | None = None,
    presence_threshold: float | None = None,
) -> list[list[int]]:
    """Zwraca dla każdej figury listę indeksów węzłów, od najwyższego sigmoidu.

    `probabilities` ma kształt [N, 88] i jest sigmoidem figury, nie logitem.
    `lengths[k]` jest długością listy figury k. Zero albo liczba ujemna
    zostawia pustą listę. Lista urywa się też wcześniej, gdy punktów na
    kadrze jest mniej niż zamówiona długość.

    Gdy podany jest próg obecności, figura dostaje listę tylko wtedy, gdy
    jej sigmoid obecności jest na progu tej figury albo wyżej. Jeden float
    jest tym samym progiem dla wszystkich figur. Ciąg 88 liczb jest progiem
    osobnym na figurę, po klasach 2, 3, 4 i 5. `presence` ma wtedy kształt
    [88] i jest sigmoidem, nie logitem. Bez progu lista powstaje z samego
    rankingu. Tak liczy się linijkę epok i pomiar długości, zanim próg
    w ogóle zostanie wybrany.

    Przy równych sigmoidach wygrywa mniejszy indeks węzła. Kolejność pliku
    jest jedyną stabilną kolejnością, której nie ma w wartości sigmoidu.
    `argsort` ze `stable=True` tę kolejność zachowuje.

    Głowa szumu i głowa gwiazdy pola nie są argumentem. Jasna gwiazda potrafi
    dostać wysoki szum i wysoką figurę naraz. Wycięcie jej z listy skasowałoby
    wierzchołek, którego pula miała bronić.
    """

    if probabilities.ndim != 2 or probabilities.shape[1] != FIGURE_COUNT:
        raise ValueError(
            f"Sigmoidy figur mają mieć kształt [N, 88], a mają {tuple(probabilities.shape)}."
        )
    if len(lengths) != FIGURE_COUNT:
        raise ValueError(f"Długości listy mają mieć {FIGURE_COUNT} pozycji, a mają {len(lengths)}.")
    if not bool(torch.isfinite(probabilities).all()):
        raise ValueError("Sigmoid figury nie jest skończony.")
    if (presence is None) != (presence_threshold is None):
        raise ValueError("Próg obecności i sigmoid obecności podaje się razem albo wcale.")
    thresholds = None
    if presence_threshold is not None:
        if presence is None or tuple(presence.shape) != (FIGURE_COUNT,):
            raise ValueError("Sigmoid obecności ma mieć kształt [88].")
        if not bool(torch.isfinite(presence).all()):
            raise ValueError("Sigmoid obecności nie jest skończony.")
        thresholds = _threshold_row(presence_threshold)
    scores = probabilities.detach().cpu()
    order = torch.argsort(scores, dim=0, descending=True, stable=True)
    pools: list[list[int]] = []
    for figure, length in enumerate(lengths):
        if int(length) <= 0:
            pools.append([])
            continue
        if thresholds is not None and float(presence[figure]) < float(thresholds[figure]):
            pools.append([])
            continue
        take = min(int(length), int(scores.shape[0]))
        pools.append([int(index) for index in order[:take, figure].tolist()])
    return pools


@dataclass(frozen=True)
class EpochReport:
    """Procenty jednej epoki, liczone na kadrach o reszcie 1.

    `recall` jest udziałem par figur od pięciu gwiazd, które mają co najmniej
    pięć prawdziwych wierzchołków i z których co najmniej trzy weszły do
    dwunastki. `absent_triple_rate` jest udziałem par bez ani jednej jedynki,
    w których co najmniej trzy punkty mają sigmoid figury równy 0,5 albo
    wyższy. Do tego udziału nie wchodzi figura o dwóch gwiazdach, bo ona
    nie składa trójki. Jej fałszywa para jest osobno, w `false_pair_rate`.

    `recall_pair`, `recall_three_star` i `recall_four` są odzyskami klas
    dwóch, trzech i czterech gwiazd przy stałej długości n+2. Domyślne 1
    pozwala testowi dwóch procentów figur od pięciu gwiazd nie budować
    krótkich klas: budżet 90 na nich jest wtedy spełniony.
    """

    epoch: int
    loss: float
    recall: float
    recovered: int
    seedable: int
    absent_triple_rate: float
    absent_with_triple: int
    absent: int
    recall_pair: float = 1.0
    recovered_pair: int = 0
    seedable_pair: int = 0
    recall_three_star: float = 1.0
    recovered_three_star: int = 0
    seedable_three_star: int = 0
    recall_four: float = 1.0
    recovered_four: int = 0
    seedable_four: int = 0
    false_pair_rate: float = 0.0
    false_pairs: int = 0
    pair_absent: int = 0


def _counts_row(counts: tuple[int, ...] | list[int] | None) -> tuple[int, ...]:
    """Zwraca 88 liczebności katalogu. Brak ciągu znaczy same piątki.

    Testy puli, które nie rozróżniają klas, dostają wtedy dotychczasową
    regułę figur od pięciu gwiazd. Pełny przebieg podaje liczebności z katalogu.
    """

    if counts is None:
        return tuple(MIN_CATALOG_STARS for _ in range(FIGURE_COUNT))
    if len(counts) != FIGURE_COUNT:
        raise ValueError(
            f"Liczebności gwiazd mają mieć {FIGURE_COUNT} pozycji, a mają {len(counts)}."
        )
    return tuple(int(count) for count in counts)


def _rate(numerator: int, denominator: int, what: str) -> float:
    """Dzieli licznik przez mianownik. Pusty mianownik jest błędem, nie zerem.

    Zero udawałoby idealny odzysk albo idealny brak pomyłek na klasie,
    której na kadrach wyboru epoki w ogóle nie było.
    """

    if denominator < 1:
        raise ValueError(
            f"Kadry wyboru epoki nie mają pary, na której liczy się {what}."
        )
    return numerator / denominator


def _empty_epoch_tallies() -> dict:
    """Zeruje liczniki odzysku i fałszywych złożeń na kadrach wyboru epoki."""

    return {
        "five_seedable": 0,
        "five_recovered": 0,
        "triple_absent": 0,
        "triple_false": 0,
        "pair_seedable": 0,
        "pair_recovered": 0,
        "three_seedable": 0,
        "three_recovered": 0,
        "four_seedable": 0,
        "four_recovered": 0,
        "pair_absent": 0,
        "pair_false": 0,
    }


def _add_epoch_observation(tallies, frame, scores, catalog, lengths) -> None:
    """Dolicza jeden kadr bez odmowy do liczników wyboru epoki.

    `scores` jest sigmoidem figur o kształcie etykiety. Kadru z odmową
    tu się nie podaje: pusty sigmoid nie jest przewidzianym brakiem sygnału.
    Długości list i próg 0,5 są tu stałe, tak samo jak przy przejściu po
    liście trzymanej w pamięci.
    """

    pools = triple_pool(scores, lengths)
    for figure, stars in enumerate(catalog):
        present = _present_indices(frame, figure)
        present_count = len(present)
        hits = sum(1 for index in present if index in pools[figure])
        star_class = presence_class(stars)
        if star_class == 5 and present_count >= SEED_VERTICES:
            tallies["five_seedable"] += 1
            if hits >= RECALL_AT_LEAST:
                tallies["five_recovered"] += 1
        elif star_class == 2 and present_count >= presence_requirement(stars):
            tallies["pair_seedable"] += 1
            if hits >= recovery_hits(stars):
                tallies["pair_recovered"] += 1
        elif star_class == 3 and present_count >= presence_requirement(stars):
            tallies["three_seedable"] += 1
            if hits >= recovery_hits(stars):
                tallies["three_recovered"] += 1
        elif star_class == 4 and present_count >= presence_requirement(stars):
            tallies["four_seedable"] += 1
            if hits >= recovery_hits(stars):
                tallies["four_recovered"] += 1
        if present_count != 0:
            continue
        above = int((scores[:, figure] >= EPOCH_SIGMOID).sum())
        if star_class == 2:
            tallies["pair_absent"] += 1
            if above >= composition_size(2):
                tallies["pair_false"] += 1
            continue
        tallies["triple_absent"] += 1
        if above >= RECALL_AT_LEAST:
            tallies["triple_false"] += 1


def _report_from_tallies(tallies) -> EpochReport:
    """Dzieli liczniki i zwraca procenty z epoką 0 i stratą 0.

    Pętla wpisuje numer epoki i stratę kroku. Pusty mianownik odzysku
    albo drugiego procentu jest błędem, tak jak przy liście kadrów.
    Pusty mianownik par nieobecnych zostawia udział zera, bo ta wielkość
    nie wybiera epoki.
    """

    five_recall = _rate(
        tallies["five_recovered"],
        tallies["five_seedable"],
        "odzysk figur od pięciu gwiazd",
    )
    triple_rate = _rate(
        tallies["triple_false"],
        tallies["triple_absent"],
        "drugi procent",
    )
    pair_recall = _rate(
        tallies["pair_recovered"],
        tallies["pair_seedable"],
        "odzysk figur o dwóch gwiazdach",
    )
    three_recall = _rate(
        tallies["three_recovered"],
        tallies["three_seedable"],
        "odzysk figur o trzech gwiazdach",
    )
    four_recall = _rate(
        tallies["four_recovered"],
        tallies["four_seedable"],
        "odzysk figur o czterech gwiazdach",
    )
    if tallies["pair_absent"] < 1:
        false_pair_rate = 0.0
    else:
        false_pair_rate = tallies["pair_false"] / tallies["pair_absent"]
    return EpochReport(
        epoch=0,
        loss=0.0,
        recall=five_recall,
        recovered=tallies["five_recovered"],
        seedable=tallies["five_seedable"],
        absent_triple_rate=triple_rate,
        absent_with_triple=tallies["triple_false"],
        absent=tallies["triple_absent"],
        recall_pair=pair_recall,
        recovered_pair=tallies["pair_recovered"],
        seedable_pair=tallies["pair_seedable"],
        recall_three_star=three_recall,
        recovered_three_star=tallies["three_recovered"],
        seedable_three_star=tallies["three_seedable"],
        recall_four=four_recall,
        recovered_four=tallies["four_recovered"],
        seedable_four=tallies["four_seedable"],
        false_pair_rate=false_pair_rate,
        false_pairs=tallies["pair_false"],
        pair_absent=tallies["pair_absent"],
    )


def epoch_rates(
    frames,
    probabilities: list[Tensor],
    counts: tuple[int, ...] | list[int] | None = None,
) -> EpochReport:
    """Liczy procenty wyboru epoki. Długości epoki i sigmoid 0,5 są tu stałe.

    Kadry z odmową grafu są pomijane. Sigmoid na nich nie powstał z sieci.
    Figura od pięciu gwiazd jest mierzona na dwunastce. Krótka figura jest
    mierzona na n+2. Sigmoid 0,5 jest linijką figur nieobecnych: punkt
    wchodzi do rachunku, gdy jego sigmoid figury jest na 0,5 albo wyżej.
    Próg obecności w tym rachunku nie występuje, bo epoka jest wybierana
    wcześniej niż próg.

    Zwracany `EpochReport` ma epokę 0 i stratę 0. Pętla podmienia te dwa
    pola na numer epoki i stratę kroku. Procenty zostają.
    """

    scored = _paired(frames, probabilities)
    return epoch_rates_from_frames(scored, counts)


def epoch_rates_from_frames(pairs, counts=None) -> EpochReport:
    """Liczy te same procenty co `epoch_rates`, ze strumienia par kadr–sigmoid.

    Lista w pamięci nie jest wymagana. Wołający może oddać generator, który
    po kadrze puszcza tensory. Odmowa grafu jest pomijana tutaj, tak jak
    przy liście. Kształt sigmoidu musi zgadzać się z etykietą kadru.
    """

    catalog = _counts_row(counts)
    lengths = tuple(epoch_list_rank(stars) for stars in catalog)
    tallies = _empty_epoch_tallies()
    for frame, scores in pairs:
        if frame.refusal:
            continue
        scores = scores.detach().cpu()
        if scores.shape != frame.figures.shape:
            raise ValueError(
                f"Kadr {frame.name}: sigmoid ma kształt {tuple(scores.shape)}, "
                f"a etykieta {tuple(frame.figures.shape)}."
            )
        _add_epoch_observation(tallies, frame, scores, catalog, lengths)
    return _report_from_tallies(tallies)



@dataclass(frozen=True)
class EpochChoice:
    """Epoka wskazana przez regułę procentów oraz zdanie, dlaczego ona.

    `budget_ten_met` jest fałszem, gdy żadna epoka nie zeszła z drugim
    procentem do 10. `recall_budget_met` jest fałszem, gdy w tym wypadku
    nie było też epoki z odzyskiem co najmniej 90 i został najwyższy odzysk
    bez obu budżetów. `short_budget_met` jest fałszem, gdy żadna epoka nie
    trzyma naraz trzech odzysków krótkich klas na poziomie 90. Ostatnia
    epoka wychodzi stąd tylko wtedy, gdy rachunek naprawdę na nią wskazuje.
    """

    epoch: int
    recall: float
    absent_triple_rate: float
    budget_ten_met: bool
    recall_budget_met: bool
    reason: str
    short_budget_met: bool = True


def _short_recalls_met(report: EpochReport) -> bool:
    """Mówi, czy epoka trzyma odzysk 90 na wszystkich trzech krótkich klasach."""

    return (
        report.recall_pair >= RECALL_BUDGET
        and report.recall_three_star >= RECALL_BUDGET
        and report.recall_four >= RECALL_BUDGET
    )


def _missed_short_budgets(reports: tuple[EpochReport, ...] | list[EpochReport]) -> str:
    """Wymienia krótkie budżety, których nie trzyma żadna epoka albo nie trzyma jedna epoka.

    Gdy każda klasa ma jakąś epokę z odzyskiem od 90, ale nie ma epoki,
    która trzyma wszystkie trzy naraz, zdanie mówi o tym zbiegu.
    """

    names = (
        ("recall_pair", "pary"),
        ("recall_three_star", "trzech gwiazd"),
        ("recall_four", "czterech gwiazd"),
    )
    missed = [
        label
        for field, label in names
        if not any(getattr(report, field) >= RECALL_BUDGET for report in reports)
    ]
    if missed:
        return "brak epoki z odzyskiem od 90 dla " + ", ".join(missed)
    return "żadna epoka nie trzyma naraz odzysku pary, trzech gwiazd i czterech gwiazd"


def _choose_by_two_percents(reports: list[EpochReport]) -> EpochChoice:
    """Wybiera epokę regułą budżetu 10 i odzysku 90 figur od pięciu gwiazd.

    Najpierw zostają epoki, których udział figur nieobecnych ze złożoną
    trójką jest nie większy niż 10. Spośród nich bierze się najwyższy odzysk.
    Gdy żadna epoka nie schodzi do 10, bierze się najniższy drugi procent
    przy odzysku nie gorszym niż 90. Gdy i tego zbioru nie ma, zostaje epoka
    o najwyższym odzysku. Remis odzysku rozstrzyga mniejszy numer epoki.
    """

    eligible = [report for report in reports if report.absent_triple_rate <= ABSENT_TRIPLE_BUDGET]
    if eligible:
        chosen = min(eligible, key=lambda report: (-report.recall, report.epoch))
        return EpochChoice(
            chosen.epoch,
            chosen.recall,
            chosen.absent_triple_rate,
            True,
            True,
            (
                f"Epoka {chosen.epoch}: odzysk {chosen.recall:.4f}, "
                f"drugi procent {chosen.absent_triple_rate:.4f}, "
                "w budżecie 10."
            ),
        )
    high = [report for report in reports if report.recall >= RECALL_BUDGET]
    if high:
        chosen = min(high, key=lambda report: (report.absent_triple_rate, report.epoch))
        return EpochChoice(
            chosen.epoch,
            chosen.recall,
            chosen.absent_triple_rate,
            False,
            True,
            (
                f"Budżet 10 nie wyszedł. Epoka {chosen.epoch}: odzysk {chosen.recall:.4f} "
                f"jest nie gorszy niż 90, a drugi procent {chosen.absent_triple_rate:.4f} "
                "jest najniższy w tej grupie."
            ),
        )
    chosen = min(reports, key=lambda report: (-report.recall, report.absent_triple_rate, report.epoch))
    return EpochChoice(
        chosen.epoch,
        chosen.recall,
        chosen.absent_triple_rate,
        False,
        False,
        (
            f"Oba budżety zostały nietknięte. Zostaje epoka {chosen.epoch} "
            f"z najwyższym odzyskiem {chosen.recall:.4f} "
            f"i drugim procentem {chosen.absent_triple_rate:.4f}."
        ),
    )


def choose_epoch(reports: tuple[EpochReport, ...] | list[EpochReport]) -> EpochChoice:
    """Wybiera epokę. Krótkie odzyski filtrują zbiór, potem działa reguła dwóch procentów.

    Epoka musi mieć odzysk pary, trzech gwiazd i czterech gwiazd nie gorszy
    niż 90 oraz spełniać regułę budżetu 10 i odzysku figur od pięciu gwiazd.
    Gdy żadna epoka nie trzyma krótkich budżetów naraz, zostaje werdykt
    samej reguły dwóch procentów, a powód mówi, który krótki budżet nie wyszedł.
    Ostatnia epoka zostaje tylko wtedy, gdy ten rachunek na nią wskazuje.
    """

    if not reports:
        raise ValueError("Wybór epoki nie dostał żadnego procentu.")
    short_ok = [report for report in reports if _short_recalls_met(report)]
    if short_ok:
        return _choose_by_two_percents(short_ok)
    choice = _choose_by_two_percents(list(reports))
    return EpochChoice(
        choice.epoch,
        choice.recall,
        choice.absent_triple_rate,
        choice.budget_ten_met,
        choice.recall_budget_met,
        f"Budżet krótkich figur nie wyszedł ({_missed_short_budgets(reports)}). {choice.reason}",
        short_budget_met=False,
    )

@dataclass(frozen=True)
class LengthRow:
    """Cztery liczby diagnostyczne jednej stałej długości listy, plus koszt trójek.

    `recall_three` jest odzyskiem trzech wierzchołków na wszystkich parach
    z co najmniej pięcioma gwiazdami w pliku. Trzy pola nazwane są tym samym
    odzyskiem ograniczonym do Wilka, Strzelca i Oriona. `vertex_recall` jest
    udziałem wszystkich prawdziwych wierzchołków tych par, które weszły do
    listy. `triples_per_frame` jest średnią, po kadrach, z sumy trójek po
    figurach, które w katalogu mają co najmniej pięć gwiazd. `combinatorial`
    jest liczbą trójek z jednej pełnej listy tej długości: 220 albo 2024
    i wartości pośrednie dla 16 i 20.
    """

    length: int
    recall_three: float
    wolf: float | None
    sagittarius: float | None
    orion: float | None
    vertex_recall: float
    triples_per_frame: float
    combinatorial: int


@dataclass(frozen=True)
class LengthDecision:
    """Długość listy każdej z 88 figur oraz tabela długości 12, 16, 20 i 24.

    `lengths[k] == 0` znaczy pustą pulę. Inna liczba jest długością wybraną
    marszem po kandydatach. `notes` mówi, gdy figury nie było na czym zmierzyć
    i została najkrótsza kandydacka długość.
    """

    lengths: tuple[int, ...]
    rows: tuple[LengthRow, ...]
    notes: tuple[str, ...]


def measure_lengths(
    frames,
    probabilities: list[Tensor],
    figure_ids: tuple[str, ...],
    counts: tuple[int, ...],
) -> LengthDecision:
    """Mierzy odzysk na zamrożonych wagach i wybiera długość każdej figury.

    Kadry z odmową są pomijane. Próg obecności nie wchodzi: pomiar ma
    powiedzieć, co daje samo wydłużenie listy, zanim próg zacznie figury
    wycinać. Tabela 12, 16, 20 i 24 jest liczona dla każdej z tych długości
    tak, jakby dostała ją każda figura o co najmniej pięciu gwiazdach
    w katalogu. Potem każda figura idzie własnym marszem po swoich
    kandydatach. Odzysk krótkiej figury liczy jej własne gwiazdy: obie przy
    dwóch, wszystkie trzy przy trzech, co najmniej trzy przy czterech.
    Figura bez ani jednej takiej pary na tych kadrach dostaje najkrótszego
    kandydata. Nie ma wzrostu, który można by zobaczyć, więc listy się nie wydłuża.
    """

    prepared = _ranked(frames, probabilities)
    if not prepared:
        raise ValueError("Pomiar długości nie ma kadru z grafem.")
    rows = tuple(
        _diagnostic_row(prepared, figure_ids, counts, length) for length in DIAGNOSTIC_LENGTHS
    )
    lengths = []
    notes = []
    for figure, star_count in enumerate(counts):
        options = candidate_lengths(star_count)
        recalls = {}
        pairs = 0
        for length in options:
            recovered, seedable, _hits, _total = _figure_recovery(
                prepared, figure, length, star_count
            )
            pairs = seedable
            if seedable:
                recalls[length] = recovered / seedable
        if not recalls:
            need = presence_requirement(star_count)
            lengths.append(options[0])
            notes.append(
                f"brak par z co najmniej {need} wierzchołkami, zostaje najkrótszy kandydat "
                f"{options[0]}"
            )
            continue
        chosen = choose_length(recalls)
        lengths.append(chosen)
        notes.append(f"{pairs} par, wybrano {chosen}")
    return LengthDecision(tuple(lengths), rows, tuple(notes))


@dataclass(frozen=True)
class PresenceAttempt:
    """Jeden próg sprawdzony wobec listy bez progu.

    `recall` jest odzyskiem trzech wierzchołków przy tym progu. `baseline`
    jest tym samym odzyskiem bez progu, na tych samych długościach listy.
    `drop` to baseline minus recall, w punktach udziału, nie w punktach
    procentowych: 0,01 to jeden punkt procentowy. `met` jest prawdą, gdy
    spadek nie przekracza jednego punktu procentowego.
    """

    threshold: float
    recall: float
    baseline: float
    drop: float
    absent_triple_rate: float
    seedable: int
    recovered: int
    absent: int
    absent_with_triple: int
    met: bool


@dataclass(frozen=True)
class ClassPresence:
    """Próg jednej klasy liczebności oraz próby, z których został wybrany.

    `star_class` równe 5 zbiera figury od pięciu gwiazd wzwyż. `chosen`
    puste znaczy, że żaden próg tej klasy nie utrzymał jej odzysku.
    """

    star_class: int
    chosen: float | None
    met: bool
    reason: str
    attempts: tuple[PresenceAttempt, ...]


@dataclass(frozen=True)
class PresenceDecision:
    """Progi obecności czterech klas albo informacja, że którejś zabrakło.

    `chosen` i `attempts` są progiem klasy od pięciu gwiazd, gdy ta klasa
    weszła do rachunku. Test jednej klasy czyta te pola tak samo jak wtedy,
    gdy próg był jeden. `met` jest prawdą dopiero wtedy, gdy każda klasa
    z dodatnią długością listy dostała próg. `classes` niesie wszystkie.
    """

    chosen: float | None
    met: bool
    reason: str
    attempts: tuple[PresenceAttempt, ...]
    classes: tuple[ClassPresence, ...] = ()


def choose_presence_threshold(
    frames,
    probabilities: list[Tensor],
    presence: list[Tensor],
    lengths: tuple[int, ...] | list[int],
    counts: tuple[int, ...] | list[int] | None = None,
) -> PresenceDecision:
    """Szuka najwyższego progu każdej klasy, który traci co najwyżej jeden punkt odzysku.

    Odzysk bez progu jest liczony na tych samych kadrach i na tych samych
    długościach listy. Siatka idzie od 0,99 w dół. Do zbioru klasy wchodzi
    każdy próg, przy którym odzysk tej klasy spada o co najwyżej jeden punkt
    procentowy. Wygrywa najwyższy z tego zbioru. Przy remisie wygrywa niższy
    udział figur bez jedynki, które złożyły parę albo trójkę. Na siatce co
    0,01 wartości się nie powtarzają, więc w praktyce wygrywa sama wysokość.

    Figura o pustej długości nie wchodzi do żadnej klasy w tym rachunku.
    Brak ciągu liczebności traktuje każdą figurę jako mającą pięć gwiazd,
    czyli dotychczasową regułę odzysku trzech wierzchołków.
    """

    scored = _paired_presence(frames, probabilities, presence)
    catalog = _counts_row(counts)
    if not scored:
        return PresenceDecision(None, False, "Na kadrach progu nie ma kadru z grafem.", ())
    groups: dict[int, list[int]] = {star_class: [] for star_class in PRESENCE_CLASSES}
    for figure, stars in enumerate(catalog):
        if int(lengths[figure]) <= 0:
            continue
        groups[presence_class(stars)].append(figure)
    present_classes = [star_class for star_class in PRESENCE_CLASSES if groups[star_class]]
    if not present_classes:
        return PresenceDecision(
            None,
            False,
            "Na kadrach progu żadna figura nie ma dodatniej długości listy.",
            (),
        )
    class_results = tuple(
        _choose_class_threshold(scored, lengths, groups[star_class], star_class)
        for star_class in present_classes
    )
    anchor = next((item for item in class_results if item.star_class == 5), class_results[0])
    met = all(item.met for item in class_results)
    return PresenceDecision(
        anchor.chosen,
        met,
        " ".join(item.reason for item in class_results),
        anchor.attempts,
        class_results,
    )


def _choose_class_threshold(scored, lengths, figures: list[int], star_class: int) -> ClassPresence:
    """Wybiera próg jednej klasy. Pusta klasa tu nie wchodzi.

    Wzorcowa liczba gwiazd służy tylko do odczytania progu jedynki i liczby
    trafień. Wszystkie figury klasy mają tę samą regułę.
    """

    example = {2: 2, 3: 3, 4: 4, 5: MIN_CATALOG_STARS}[star_class]
    need = presence_requirement(example)
    wanted = recovery_hits(example)
    compose = composition_size(star_class)
    label = "pięciu i więcej" if star_class == 5 else str(star_class)
    baseline = _gate_counts(scored, lengths, None, figures, need, wanted, compose)
    if baseline.seedable < 1 or baseline.absent < 1:
        return ClassPresence(
            star_class,
            None,
            False,
            (
                f"Klasa {label} gwiazd nie ma na kadrach progu pary do odzysku "
                "albo pary bez jedynki."
            ),
            (),
        )
    attempts = []
    for threshold in PRESENCE_GRID:
        counts = _gate_counts(scored, lengths, threshold, figures, need, wanted, compose)
        drop = baseline.recall - counts.recall
        met = drop <= RECALL_DROP_LIMIT + 1e-12
        attempts.append(
            PresenceAttempt(
                threshold=threshold,
                recall=counts.recall,
                baseline=baseline.recall,
                drop=drop,
                absent_triple_rate=counts.absent_triple_rate,
                seedable=counts.seedable,
                recovered=counts.recovered,
                absent=counts.absent,
                absent_with_triple=counts.absent_with_triple,
                met=met,
            )
        )
    feasible = [attempt for attempt in attempts if attempt.met]
    if not feasible:
        return ClassPresence(
            star_class,
            None,
            False,
            (
                f"Klasa {label} gwiazd: żaden próg nie utrzymał odzysku "
                "w granicy jednego punktu procentowego."
            ),
            tuple(attempts),
        )
    chosen = min(feasible, key=lambda attempt: (-attempt.threshold, attempt.absent_triple_rate))
    return ClassPresence(
        star_class,
        chosen.threshold,
        True,
        (
            f"Klasa {label} gwiazd, próg {chosen.threshold:.2f}: odzysk {chosen.recall:.4f} "
            f"wobec {chosen.baseline:.4f} bez progu, spadek {chosen.drop:.4f}, "
            f"udział nieobecnych ze złożeniem {chosen.absent_triple_rate:.4f}."
        ),
        tuple(attempts),
    )

@dataclass(frozen=True)
class _GateCounts:
    recall: float
    absent_triple_rate: float
    seedable: int
    recovered: int
    absent: int
    absent_with_triple: int


def _gate_counts(
    scored,
    lengths,
    threshold: float | None,
    figures: list[int],
    need: int,
    wanted: int,
    compose: int,
) -> _GateCounts:
    """Liczy odzysk i udział nieobecnych jednej klasy przy jednym progu albo bez progu.

    `threshold` puste znaczy listę bez bramki obecności. Do mianownika
    wchodzą tylko figury podane w `figures`. Para jest odzyskiwalna, gdy
    w pliku jest co najmniej `need` wierzchołków, i odzyskana, gdy co najmniej
    `wanted` z nich weszło do listy. Figura bez jedynki dokłada się do udziału
    nieobecnych, gdy lista ma co najmniej `compose` punktów.
    """

    allowed = set(figures)
    seedable = 0
    recovered = 0
    absent = 0
    absent_with_triple = 0
    for frame, scores, presence in scored:
        pools = triple_pool(
            scores,
            lengths,
            presence if threshold is not None else None,
            threshold,
        )
        for figure in allowed:
            present = _present_indices(frame, figure)
            if len(present) >= need:
                seedable += 1
                hits = sum(1 for index in present if index in pools[figure])
                if hits >= wanted:
                    recovered += 1
            elif len(present) == 0:
                absent += 1
                if len(pools[figure]) >= compose:
                    absent_with_triple += 1
    recall = 0.0 if seedable < 1 else recovered / seedable
    rate = 0.0 if absent < 1 else absent_with_triple / absent
    return _GateCounts(recall, rate, seedable, recovered, absent, absent_with_triple)


def _diagnostic_row(prepared, figure_ids, counts, length: int) -> LengthRow:
    """Jedna długość na wszystkich figurach, które w katalogu mają co najmniej pięć gwiazd.

    Odzysk trzech i recall wierzchołków liczą pary z co najmniej pięcioma
    wierzchołkami w pliku. Taka para i tak dotyczy figury, która w katalogu
    ma co najmniej pięć gwiazd, bo mniej gwiazd nie da pięciu wierzchołków.
    Trójki na kadr liczą tylko figury z dodatnią długością katalogową, każdą
    z listą obciętą do liczby punktów kadru.
    """

    recovered = 0
    seedable = 0
    hits = 0
    total = 0
    named = {name: [0, 0] for _source, name in NAMED_FIGURES}
    named_index = {}
    for source, name in NAMED_FIGURES:
        if source in figure_ids:
            named_index[figure_ids.index(source)] = name
    triple_sum = 0.0
    for frame, rank, nodes in prepared:
        eligible = 0
        for figure, star_count in enumerate(counts):
            if star_count < MIN_CATALOG_STARS:
                continue
            eligible += 1
            got, present_count = _hits_at_rank(frame, rank, figure, length)
            if present_count >= SEED_VERTICES:
                seedable += 1
                total += present_count
                hits += got
                if got >= RECALL_AT_LEAST:
                    recovered += 1
                if figure in named_index:
                    named[named_index[figure]][1] += 1
                    if got >= RECALL_AT_LEAST:
                        named[named_index[figure]][0] += 1
        triple_sum += combinatorial_triples(min(length, nodes)) * eligible
    if seedable < 1:
        raise ValueError(f"Długość {length} nie ma pary z co najmniej pięcioma wierzchołkami.")

    def _named(name: str) -> float | None:
        """Zwraca odzysk nazwanej figury albo pustą wartość, gdy nie było pary.

        `name` jest kluczem zebranym wcześniej, na przykład `orion`. Dzieli
        liczbę par, w których odzyskano co najmniej trzy wierzchołki, przez
        liczbę par tej figury przy badanej długości listy.
        """

        good, pairs = named[name]
        if pairs < 1:
            return None
        return good / pairs

    return LengthRow(
        length=length,
        recall_three=recovered / seedable,
        wolf=_named("wilk"),
        sagittarius=_named("strzelec"),
        orion=_named("orion"),
        vertex_recall=0.0 if total < 1 else hits / total,
        triples_per_frame=triple_sum / len(prepared),
        combinatorial=combinatorial_triples(length),
    )


def _figure_recovery(
    prepared, figure: int, length: int, star_count: int
) -> tuple[int, int, int, int]:
    """Odzysk jednej figury przy jednej długości: pary, trafione pary, wierzchołki.

    Próg pary i liczba trafień zależą od liczby gwiazd w katalogu. Dwie
    gwiazdy chcą obie w liście. Trzy chcą wszystkie trzy. Cztery chcą
    co najmniej trzy. Od pięciu chce się trzech spośród co najmniej pięciu
    obecnych w pliku.
    """

    need = presence_requirement(star_count)
    wanted = recovery_hits(star_count)
    recovered = 0
    seedable = 0
    hits = 0
    total = 0
    for frame, rank, _nodes in prepared:
        got, present_count = _hits_at_rank(frame, rank, figure, length)
        if present_count < need:
            continue
        seedable += 1
        total += present_count
        hits += got
        if got >= wanted:
            recovered += 1
    return recovered, seedable, hits, total


def _hits_at_rank(frame: FrameSample, rank: Tensor, figure: int, length: int) -> tuple[int, int]:
    """Ile prawdziwych wierzchołków figury ma rangę mniejszą niż długość listy.

    Ranga 0 jest najwyższym sigmoidem. Wierzchołek wchodzi do listy, gdy
    jego ranga jest ostro mniejsza niż długość. Równa długość już jest
    za listą.
    """

    present = (frame.figures[:, figure] == 1).nonzero(as_tuple=False).flatten()
    if present.numel() == 0:
        return 0, 0
    inside = int((rank[present, figure] < length).sum())
    return inside, int(present.numel())


def _ranked(frames, probabilities: list[Tensor]):
    """Buduje rangę punktu na liście każdej figury, od zera przy najwyższym sigmoidzie.

    Ranga jest liczona raz na kadr. Potem każda długość listy jest porównaniem
    z tą rangą, bez ponownego sortowania. Stabilne sortowanie zostawia mniejszy
    indeks wcześniej przy równym sigmoidzie, tak samo jak pula.
    """

    paired = _paired(frames, probabilities)
    prepared = []
    for frame, scores in paired:
        nodes = int(scores.shape[0])
        if nodes < 1:
            continue
        order = torch.argsort(scores, dim=0, descending=True, stable=True)
        rank = torch.empty_like(order)
        positions = torch.arange(nodes).view(nodes, 1).expand(nodes, FIGURE_COUNT)
        rank.scatter_(0, order, positions)
        prepared.append((frame, rank, nodes))
    return prepared


def _paired(frames, probabilities: list[Tensor]):
    """Skleja kadr z sigmoidem i wyrzuca odmowę grafu."""

    if len(frames) != len(probabilities):
        raise ValueError("Lista kadrów i lista sigmoidów mają mieć tę samą długość.")
    scored = []
    for frame, scores in zip(frames, probabilities):
        if frame.refusal:
            continue
        if scores.shape != frame.figures.shape:
            raise ValueError(
                f"Kadr {frame.name}: sigmoid ma kształt {tuple(scores.shape)}, "
                f"a etykieta {tuple(frame.figures.shape)}."
            )
        scored.append((frame, scores.detach().cpu()))
    return scored


def _paired_presence(frames, probabilities: list[Tensor], presence: list[Tensor]):
    """Skleja kadr, sigmoid figur i sigmoid obecności. Odmowa wypada."""

    if not (len(frames) == len(probabilities) == len(presence)):
        raise ValueError("Kadry, sigmoidy figur i sigmoidy obecności mają mieć tę samą długość.")
    scored = []
    for frame, scores, gate in zip(frames, probabilities, presence):
        if frame.refusal:
            continue
        if scores.shape != frame.figures.shape:
            raise ValueError(
                f"Kadr {frame.name}: sigmoid ma kształt {tuple(scores.shape)}, "
                f"a etykieta {tuple(frame.figures.shape)}."
            )
        if tuple(gate.shape) != (FIGURE_COUNT,):
            raise ValueError(f"Kadr {frame.name}: sigmoid obecności ma mieć kształt [88].")
        scored.append((frame, scores.detach().cpu(), gate.detach().cpu()))
    return scored


def _present_indices(frame: FrameSample, figure: int) -> list[int]:
    """Indeksy węzłów, które w tej kolumnie mają jedynkę."""

    return (frame.figures[:, figure] == 1).nonzero(as_tuple=False).flatten().tolist()
