"""Triangulacja Delaunaya na kierunkach i kąty krawędzi."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay, QhullError


# SPOZA: krawędź z jednym trójkątem dostaje −1, bo 0 jest legalnym kątem, sekcja 3.2.
SENTINEL = -1.0
# Kwadrat progu 1e-12 na płaszczyźnie rzutu. Poniżej tej odległości dwa
# kierunki są dla Qhulla jednym punktem i trójkąt ma bok z szumu float.
_COINCIDENT = 1e-24


class DegenerateGraph(Exception):
    """Kierunki nie rozpinają trójkąta o dodatnim polu."""


@dataclass(frozen=True)
class EdgeRecord:
    """Jedna skierowana krawędź grafu, gotowa jako wiadomość sieci."""

    source: int
    target: int
    angles: tuple[float, float, float, float]
    first_third: int
    second_third: int | None


def unit_rays(x, y, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Z pikseli robi wektory jednostkowe w układzie kamery."""

    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    # SPOZA: K^{-1} [u, v, 1] = ((u - cx) / fx, (v - cy) / fy, 1), sekcja 1.4.
    # Jedynka na trzeciej osi jest płaszczyzną z = 1, czyli rzutem środkowym.
    # Dalsze dzielenie przez długość zdejmuje z tego wektora skalę piksela.
    vx = (x_values - float(cx)) / float(fx)
    vy = (y_values - float(cy)) / float(fy)
    vz = np.ones_like(vx)
    rays = np.column_stack((vx, vy, vz))
    length = np.linalg.norm(rays, axis=1, keepdims=True)
    return rays / length


def corner_angle(rays: np.ndarray, vertex: int, left: int, right: int) -> float:
    """Kąt przy vertex w trójkącie trzech końców promieni, w radianach."""

    # Wektor boku od końca promienia `vertex` do końca promienia sąsiada.
    toward_left = rays[left] - rays[vertex]
    toward_right = rays[right] - rays[vertex]
    left_norm = float(np.linalg.norm(toward_left))
    right_norm = float(np.linalg.norm(toward_right))
    if left_norm == 0.0 or right_norm == 0.0:
        raise DegenerateGraph("Zerowy bok trójkąta.")
    cosine = float(np.dot(toward_left, toward_right) / (left_norm * right_norm))
    # Iloczyn jednostkowych boków bywa o ulp poza [-1, 1]. arccos tego nie przyjmuje.
    if cosine > 1.0:
        cosine = 1.0
    elif cosine < -1.0:
        cosine = -1.0
    return math.acos(cosine)


def directed_edges(rays: np.ndarray) -> tuple[EdgeRecord, ...]:
    """Buduje obie orientacje każdej krawędzi triangulacji."""

    points = np.asarray(rays, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise DegenerateGraph("Do triangulacji potrzeba co najmniej trzech kierunków.")
    if not np.all(np.isfinite(points)):
        raise DegenerateGraph("Kierunek nie jest skończoną liczbą.")
    thirds = _triangles(_stereographic(points))
    records: list[EdgeRecord] = []
    # sorted daje kolejność niezależną od numeracji ścian w Qhullu.
    for i, j in sorted(thirds):
        first, second = _order_thirds(i, j, thirds[(i, j)], points)
        angles = _angles(points, i, j, first, second)
        records.append(EdgeRecord(i, j, angles, first, second))
        # SPOZA: wiadomość zwrotna to [B1, A1, B2, A2], sekcja 3.2.
        records.append(
            EdgeRecord(j, i, (angles[1], angles[0], angles[3], angles[2]), first, second)
        )
    return tuple(records)


def _stereographic(rays: np.ndarray) -> np.ndarray:
    """Rzuca kierunki z bieguna (0, 0, −1) na płaszczyznę równika."""

    depth = rays[:, 2]
    if np.any(depth <= -1.0 + 1e-12):
        raise DegenerateGraph("Kierunek wpada w biegun rzutu stereograficznego.")
    projected = np.column_stack((rays[:, 0] / (1.0 + depth), rays[:, 1] / (1.0 + depth)))
    if _has_coincident(projected):
        raise DegenerateGraph("Dwa kierunki pokrywają się na sferze.")
    return projected


def _has_coincident(projected: np.ndarray) -> bool:
    """Mówi, czy dwa rzuty leżą bliżej niż próg zapisany w `_COINCIDENT`."""

    delta = projected[:, None, :] - projected[None, :, :]
    squared = np.einsum("ijc,ijc->ij", delta, delta)
    np.fill_diagonal(squared, np.inf)
    return bool(np.min(squared) <= _COINCIDENT)


def _triangles(projected: np.ndarray) -> dict[tuple[int, int], list[int]]:
    """Z płaskiego Delaunaya robi mapę krawędź → trzecie wierzchołki."""

    try:
        triangulation = Delaunay(projected)
    except QhullError as error:
        raise DegenerateGraph("Qhull nie zbudował triangulacji.") from error
    thirds: dict[tuple[int, int], list[int]] = {}
    for simplex in triangulation.simplices:
        vertices = [int(index) for index in simplex]
        if len(set(vertices)) != 3:
            raise DegenerateGraph("Trójkąt nie ma trzech wierzchołków.")
        a, b, c = vertices
        # Każdy bok ściany dokłada przeciwległy wierzchołek do swojej krawędzi.
        _push(thirds, a, b, c)
        _push(thirds, b, c, a)
        _push(thirds, c, a, b)
    if not thirds:
        raise DegenerateGraph("Triangulacja nie ma krawędzi.")
    return thirds


def _push(thirds: dict[tuple[int, int], list[int]], i: int, j: int, third: int) -> None:
    """Dopisuje trzeci wierzchołek do krawędzi {i, j}, już bez kierunku."""

    if i > j:
        i, j = j, i
    bucket = thirds.setdefault((i, j), [])
    if third not in bucket:
        bucket.append(third)
    if len(bucket) > 2:
        raise DegenerateGraph("Krawędź należy do więcej niż dwóch trójkątów.")


def _order_thirds(
    i: int, j: int, thirds: list[int], rays: np.ndarray
) -> tuple[int, int | None]:
    """Ustala, który trzeci wierzchołek jest trójkątem 1."""

    if len(thirds) == 1:
        return thirds[0], None
    ordered = sorted(thirds, key=lambda third: (-_triple(rays, i, j, third), third))
    return ordered[0], ordered[1]


def _triple(rays: np.ndarray, i: int, j: int, third: int) -> float:
    """Iloczyn mieszany trzech kierunków: znak mówi, po której stronie leży trzeci."""

    return float(np.dot(rays[i], np.cross(rays[j], rays[third])))


def _angles(
    rays: np.ndarray, i: int, j: int, first: int, second: int | None
) -> tuple[float, float, float, float]:
    """Liczy (A1, B1, A2, B2) dla wiadomości z i do j."""

    a1 = corner_angle(rays, i, j, first)
    b1 = corner_angle(rays, j, i, first)
    if second is None:
        # SPOZA: krawędź z jednym trójkątem ma [A1, B1, −1, −1], sekcja 3.2.
        return (a1, b1, SENTINEL, SENTINEL)
    a2 = corner_angle(rays, i, j, second)
    b2 = corner_angle(rays, j, i, second)
    return (a1, b1, a2, b2)
