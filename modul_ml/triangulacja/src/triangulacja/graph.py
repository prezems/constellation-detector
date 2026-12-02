"""Cechy węzłów i zapis grafu `model_b_graf 1`.

Ten moduł spina odczyt pliku z geometrią i oddaje jeden obiekt grafu albo
jego odmowę. Do triangulacji wchodzi co najwyżej 80 najjaśniejszych
detekcji. Węzeł i po tym cięciu nie jest już wierszem i pliku: pole
`wiersze` trzyma pierwotny numer. Sieć czyta trzy tablice: cechy, krawędzie
i kąty, już na tym cięciu. Macierz K służy tylko do zbudowania promieni
i do pliku grafu nie wchodzi. HIP i nazwa figury też nie: model B ich nie dostaje.

Odmowa jest poprawnym wynikiem. Plik JSON wtedy powstaje, z pustymi
krawędziami, a model B na nim nie startuje. Wyjątek zostaje dla tekstu,
który nie jest kontraktem `model_a 1`.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from triangulacja.geometry import SENTINEL, DegenerateGraph, directed_edges, unit_rays
from triangulacja.jasne import POLE_MAX_DEG, POLE_MIN_DEG, PROBY_POLA, wybrane_wiersze
from triangulacja.read import FramePoints, read_model_a


GRAPH_FORMAT = "model_b_graf 1"
TOO_FEW = "za_malo_punktow"
NO_CAMERA = "brak_kamery"
BAD_FLUX = "zly_strumien"
DEGENERATE = "zdegenerowany"


@dataclass(frozen=True)
class ModelBGraph:
    """Graf jednego kadru albo odmowa, gdy triangulacji nie ma.

    `refusal` jest pustym napisem, gdy krawędzie powstały. Inaczej jest
    jedną ze stałych `TOO_FEW`, `NO_CAMERA`, `BAD_FLUX`, `DEGENERATE`.
    `m10` jest 10. percentylem wielkości instrumentalnych na tym kadrze.
    Zostaje None, gdy percentyla nie ma z czego policzyć: przy złym
    strumieniu i przy pustej liście punktów. `features` to pary
    (m − m10, bit saturacji), w kolejności punktów wejścia. `edges` to
    pary (źródło wiadomości, cel wiadomości). `angles` jest z nimi
    równoliczne i trzyma (A1, B1, A2, B2). Przy każdej odmowie obie
    ostatnie krotki są puste. `rows` to pierwotne numery wierszy detekcji,
    po jednym na węzeł, w kolejności węzłów. Krawędź wskazuje węzeł, nie
    ten numer.
    """

    refusal: str
    m10: float | None
    features: tuple[tuple[float, int], ...]
    edges: tuple[tuple[int, int], ...]
    angles: tuple[tuple[float, float, float, float], ...]
    rows: tuple[int, ...] = ()


def build_graph(text: str, camera=None) -> ModelBGraph:
    """Składa graf modelu B z tekstu `model_a 1`.

    Kolejność kontroli jest wiążąca, bo późniejszy krok zużywa wynik
    wcześniejszego:

    1. Strumień. Bez dodatniego, skończonego `flux` logarytm wielkości
       nie istnieje, więc cechy całego kadru odpadają.
    2. Liczba punktów. Mniej niż trzy i sekcji triangulacji się nie
       wykonuje, także gdy macierzy brakuje. Trójkąt i tak by nie powstał.
    3. Cięcie do 80 najjaśniejszych. Krótszy plik zostaje cały. Numery
       wierszy sprzed cięcia jadą w polu `rows`.
    4. Macierz. Bez niej i bez `camera` nie ma promienia, a cechy jasności
       już są. `camera` jest próbą ogniskowej z siatki pola, gdy plik
       macierzy nie ma.
    5. Qhull. Współliniowe albo pokrywające się kierunki dają odmowę
       `zdegenerowany`, z cechami zostawionymi w pliku.

    Uszkodzony plik nie dochodzi do tej listy. `read_model_a` rzuca
    `ValueError` wcześniej.
    """

    frame = read_model_a(text)
    if _bad_flux(frame):
        return _empty(BAD_FLUX)
    if len(frame.points) < 3:
        # Zero punktów nie ma percentyla. Jeden albo dwa już go mają,
        # a różnica wielkości da się policzyć bez rysowania krawędzi.
        if not frame.points:
            return _empty(TOO_FEW)
        rows = wybrane_wiersze([point.flux for point in frame.points])
        m10, features = _features(frame, rows)
        return _refused(TOO_FEW, m10, features, rows)
    rows = wybrane_wiersze([point.flux for point in frame.points])
    m10, features = _features(frame, rows)
    used = camera if camera is not None else frame.camera
    if used is None:
        return _refused(NO_CAMERA, m10, features, rows)
    fx, fy, cx, cy = used
    kept = [frame.points[index] for index in rows]
    rays = unit_rays(
        [point.x for point in kept],
        [point.y for point in kept],
        fx,
        fy,
        cx,
        cy,
    )
    try:
        records = directed_edges(rays)
    except DegenerateGraph:
        return _refused(DEGENERATE, m10, features, rows)
    return ModelBGraph(
        refusal="",
        m10=m10,
        features=features,
        edges=tuple((record.source, record.target) for record in records),
        angles=tuple(record.angles for record in records),
        rows=rows,
    )


def focal_trial_graphs(text: str) -> tuple[ModelBGraph, ...]:
    """Oddaje jedną triangulację albo krótką siatkę, gdy plik nie ma ogniskowej.

    Plik z macierzą dostaje jeden graf, z promieni tej macierzy. Pusty
    `kamera` nie kończy się jedną odmową `brak_kamery`: ta sama triangulacja
    jest liczona siedem razy, na logarytmie pola od 10° do 78°. Środek
    obrazu jest środkiem kadru. Którą próbę zostawić, mówi solver, nie
    ten moduł. Odmowa strumienia albo zbyt małej liczby punktów zostaje
    jedną próbą, bo siatka pola jej nie naprawi.
    """

    frame = read_model_a(text)
    if frame.camera is not None or _bad_flux(frame) or len(frame.points) < 3:
        return (build_graph(text),)
    if frame.width < 2 or frame.height < 2:
        raise ValueError("Brak rozmiaru kadru. Siatka pola nie ma środka obrazu.")
    graphs = []
    for field in np.geomspace(POLE_MIN_DEG, POLE_MAX_DEG, PROBY_POLA):
        graphs.append(build_graph(text, camera=_camera_for_field(frame.width, frame.height, float(field))))
    return tuple(graphs)


def choose_trial(graphs, accept):
    """Zwraca pierwszą próbę, dla której `accept` odda prawdę.

    `accept` dostaje graf i mówi, czy solver zamknął pozę. Próba z odmową
    triangulacji nie jest pytana. Kolejność jest kolejnością siatki, od
    węższego pola do szerszego. Pusty wynik znaczy, że żadna poza nie
    została przyjęta.
    """

    for graph in graphs:
        if graph.refusal:
            continue
        if accept(graph):
            return graph
    return None


def _camera_for_field(width: int, height: int, field_deg: float):
    """Buduje macierz z pola w poziomie i ze środka obrazu.

    Ogniskowa jest połową szerokości podzieloną przez tangens połowy pola,
    tak samo jak w generatorze. Obie ogniskowe są równe. Środek nie jedzie
    z pliku, bo tego pliku macierz właśnie jest pusta.
    """

    half = math.radians(field_deg) / 2.0
    fx = (float(width) / 2.0) / math.tan(half)
    return (fx, fx, float(width) / 2.0, float(height) / 2.0)


def render_json(graph: ModelBGraph) -> str:
    """Składa graf w JSON UTF-8 zakończony znakiem nowej linii.

    Kolejność kluczy jest częścią kontraktu i jest taka jak w przykładzie
    z dokumentacji. Kąty równe wartownikowi −1 są zapisywane jako liczba
    całkowita, tak jak bit saturacji. Pozostałe kąty i różnice wielkości
    zostają liczbami zmiennoprzecinkowymi. `allow_nan` jest wyłączone:
    NaN w pliku udawałby liczbę, a loader dostałby wartość spoza radianów.
    """

    if len(graph.edges) != len(graph.angles):
        raise ValueError("Liczba krawędzi nie zgadza się z liczbą wektorów kątów.")
    if len(graph.rows) != len(graph.features):
        raise ValueError("Liczba numerów wierszy nie zgadza się z liczbą węzłów.")
    payload = {
        "format": GRAPH_FORMAT,
        "odmowa": graph.refusal,
        "m10": graph.m10,
        "liczba_wezlow": len(graph.features),
        "wiersze": list(graph.rows),
        "cechy": [[gap, saturation] for gap, saturation in graph.features],
        "krawedzie": [[source, target] for source, target in graph.edges],
        "katy": [[_angle_token(value) for value in row] for row in graph.angles],
    }
    return json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False) + "\n"


def write_graph(source: Path | str, destination: Path | str) -> ModelBGraph:
    """Czyta plik Modelu A i zapisuje graf znakami nowej linii LF.

    Zwykły zapis tekstowy na Windowsie zamienia LF na CRLF. Plik Modelu A
    i ten JSON mają zostać przy samym LF, żeby porównanie bajtów i loader
    na innym systemie widziały ten sam kontrakt. Funkcja zwraca też graf
    w pamięci, gdy wołający chce obejrzeć odmowę bez ponownego czytania JSON-a.
    """

    graph = build_graph(Path(source).read_text(encoding="utf-8"))
    with Path(destination).open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_json(graph))
    return graph


def _bad_flux(frame: FramePoints) -> bool:
    """Mówi, czy którykolwiek strumień nie nadaje się do logarytmu.

    Pusta lista nie jest złym strumieniem. Jest osobno odmową
    `za_malo_punktow`. Niedodatni albo nieliczbowy `flux` psuje wielkość
    wszystkich węzłów, bo percentyl liczy się z całego kadru. Dlatego
    jeden taki punkt kasuje cechy, a nie tylko własny wiersz.
    """

    if not frame.points:
        return False
    flux = np.array([point.flux for point in frame.points], dtype=np.float64)
    return bool(not np.all(np.isfinite(flux)) or np.any(flux <= 0.0))


def _features(frame: FramePoints, rows: tuple[int, ...]) -> tuple[float, tuple[tuple[float, int], ...]]:
    """Liczy m10 i parę (m − m10, bit) dla zostawionych wierszy.

    `rows` jest numerami sprzed cięcia do 80 najjaśniejszych. Percentyl
    jest liczony tylko z nich, nie ze słabych punktów, które do grafu
    nie weszły. Kolejność par jest kolejnością `rows`.

    Wielkość instrumentalna ściąga z jasności czas naświetlania i ISO,
    bo ten sam czynnik stoi w każdym `flux` i w różnicy dwóch wielkości
    się skraca. Percentyl jest liniowy: pozycja 0,1 · (N − 1) w wielkości
    uporządkowanej rosnąco, z wagą między sąsiednimi próbkami. To jest
    `numpy.percentile(..., 10, method="linear")`. Dziesiąty percentyl
    wielkości jest jasną stroną rozkładu, bo wielkość rośnie ku słabym
    gwiazdom. Jest tym samym punktem co 90. percentyl strumienia.
    Bit saturacji przechodzi z pliku bez przeliczenia.
    """

    flux = np.array([frame.points[index].flux for index in rows], dtype=np.float64)
    # SPOZA: m = −2,5 log10(flux), cecha to m − m10 i bit saturacji.
    # m10 jest 10. percentylem wielkości, sekcja 3.1.
    magnitude = -2.5 * np.log10(flux)
    m10 = float(np.percentile(magnitude, 10, method="linear"))
    gap = magnitude - m10
    pairs = tuple(
        (float(value), int(frame.points[index].saturation))
        for value, index in zip(gap, rows)
    )
    return m10, pairs


def _empty(refusal: str) -> ModelBGraph:
    """Odmowa bez cech i bez krawędzi. `m10` zostaje None."""

    return ModelBGraph(refusal, None, (), (), (), ())


def _refused(
    refusal: str,
    m10: float,
    features: tuple[tuple[float, int], ...],
    rows: tuple[int, ...],
) -> ModelBGraph:
    """Odmowa, przy której cechy już są, a krawędzi jeszcze nie ma.

    Tak kończą się kadry z małą liczbą punktów, bez macierzy albo ze
    zdegenerowaną siatką. Loader widzi powód i może zatrzymać model B,
    a różnice jasności zostają do wglądu.
    """

    return ModelBGraph(refusal, m10, features, (), (), rows)


def _angle_token(value: float) -> float | int:
    """Zamienia wartownik kąta na całkowite −1. Prawdziwy kąt zostawia jako float.

    W JSON liczba −1.0 i liczba −1 wyglądają inaczej. Kontrakt używa
    całkowitej, tak jak bit saturacji, żeby loader odróżnił brak ściany
    od zmierzonego kąta bez zgadywania tolerancji.
    """

    if value == SENTINEL:
        return -1
    return value
