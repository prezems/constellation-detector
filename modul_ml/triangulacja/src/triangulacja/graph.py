"""Cechy węzłów i zapis grafu `model_b_graf 1`."""

import json
from dataclasses import dataclass

import numpy as np

from triangulacja.geometry import SENTINEL, DegenerateGraph, directed_edges, unit_rays
from triangulacja.jasne import wybrane_wiersze
from triangulacja.read import FramePoints, read_model_a


GRAPH_FORMAT = "model_b_graf 1"
TOO_FEW = "za_malo_punktow"
NO_CAMERA = "brak_kamery"
BAD_FLUX = "zly_strumien"
DEGENERATE = "zdegenerowany"


@dataclass(frozen=True)
class ModelBGraph:
    """Graf jednego kadru albo odmowa, gdy triangulacji nie ma."""

    refusal: str
    m10: float | None
    features: tuple[tuple[float, int], ...]
    edges: tuple[tuple[int, int], ...]
    angles: tuple[tuple[float, float, float, float], ...]
    rows: tuple[int, ...] = ()


def build_graph(text: str, camera=None) -> ModelBGraph:
    """Składa graf modelu B z tekstu `model_a 1`.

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
       `zdegenerowany`, z cechami zostawionymi w pliku."""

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


def render_json(graph: ModelBGraph) -> str:
    """Składa graf w JSON UTF-8 zakończony znakiem nowej linii."""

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


def _bad_flux(frame: FramePoints) -> bool:
    """Mówi, czy którykolwiek strumień nie nadaje się do logarytmu."""

    if not frame.points:
        return False
    flux = np.array([point.flux for point in frame.points], dtype=np.float64)
    return bool(not np.all(np.isfinite(flux)) or np.any(flux <= 0.0))


def _features(frame: FramePoints, rows: tuple[int, ...]) -> tuple[float, tuple[tuple[float, int], ...]]:
    """Liczy m10 i parę (m − m10, bit) dla zostawionych wierszy."""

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
    """Zamienia wartownik kąta na całkowite −1. Prawdziwy kąt zostawia jako float."""

    if value == SENTINEL:
        return -1
    return value
