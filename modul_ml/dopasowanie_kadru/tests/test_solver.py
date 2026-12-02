"""Ogniskowa z trójki i zamknięcie gwiazdami pola, bez sieci.

Prawdziwa trójka wierzchołków, z beczką i bez, zostawia pozę. Ta sama trójka
pikseli z kierunkami obróconymi o kąt prosty ma ten sam kształt boków i odpada,
bo gwiazdy pola nie siadają. Plik detekcji nie niesie macierzy.
"""

import json
import math
import sys

import numpy as np
import pytest

from dopasowanie_kadru.dopasowanie import match_frame, solve_known_triangle
from dopasowanie_kadru.katalog import load_catalog, load_visible_sky
from dopasowanie_kadru.obrot import rotation_angle
from dopasowanie_kadru.odczyt import read_frame
from dopasowanie_kadru.pole import assess_field, bright_detection_indices, search_focal
from dopasowanie_kadru.progi import REFUSAL_NO_POSE, ROTATION_TOLERANCE
from dopasowanie_kadru.sciezki import default_figures_path, default_star_catalog_path, repo_root
from scena import pixels_of, rays_from_offsets


_GEN = repo_root() / "modul_ml" / "generator_syntetyczny" / "src"
sys.path.insert(0, str(_GEN))

from generator_syntetyczny.catalog import load_figures, load_visible_stars  # noqa: E402
from generator_syntetyczny.files import render_frame_text  # noqa: E402
from generator_syntetyczny.frame import make_frame  # noqa: E402


TARGET = "CON western Ori"
# Przesunięcie beczki przy k1 = −0,18 ma być mniejsze niż połowa okna 6 px,
# żeby boki trójki nie rozjechały się o więcej niż dwadzieścia minut.
INNER_SHIFT_PX = 3.0


def test_focal_search_recovers_a_pinhole_triangle():
    """Trzy promienie rzucone znaną ogniskową wracają do niej z dokładnością jednego procenta."""

    rays = rays_from_offsets([(0.0, 0.0), (8.0, 1.0), (-6.0, 5.0)])
    width = 2400
    height = 1800
    fx = 1600.0
    pixels = pixels_of(rays, fx, fx, width / 2.0, height / 2.0)
    fit = search_focal(pixels[:, 0], pixels[:, 1], rays, width, height)
    assert fit is not None
    assert fit.camera[0] == pytest.approx(fx, rel=0.01)
    assert fit.residual < 0.01
    assert rotation_angle(fit.rotation, np.eye(3)) < 0.01


def test_true_vertices_keep_the_pose_with_and_without_barrel(solver_world):
    """Kadr generatora z pustą macierzą zostawia pozę, a trójka o tym samym kształcie odpada."""

    stars, figures, catalog, sky = solver_world
    frames = _two_frames(stars, figures)
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    for kind, (generated, indices, hips) in frames.items():
        frame = read_frame(_without_camera(render_frame_text(generated)))
        assert frame.camera is None
        directions = np.stack([catalog.directions[hip] for hip in hips])
        result = solve_known_triangle(frame, indices, directions, hips, catalog, sky)
        if result.refusal:
            fit = search_focal(
                [frame.points[index].x for index in indices],
                [frame.points[index].y for index in indices],
                directions,
                frame.width,
                frame.height,
            )
            report = None
            if fit is not None:
                report = assess_field(frame, fit.rotation, fit.camera, sky, hips)
            raise AssertionError(f"{kind}: {result.refusal}; dopasowanie {fit}; pole {report}")
        gap = rotation_angle(result.rotation, generated.pose.rotation)
        assert gap < ROTATION_TOLERANCE, (kind, gap, generated.radial_k1)
        assert result.figures
        wrong = solve_known_triangle(
            frame,
            indices,
            directions @ turn.T,
            hips,
            catalog,
            sky,
        )
        assert wrong.refusal == REFUSAL_NO_POSE, kind
        assert set(indices).issubset(bright_detection_indices(frame))
        listed = match_frame(
            _without_camera(render_frame_text(generated)),
            _pair_pool(indices[0], indices[1]),
            catalog,
            sky,
        )
        assert listed.refusal == "", kind
        listed_gap = rotation_angle(listed.rotation, generated.pose.rotation)
        assert listed_gap < ROTATION_TOLERANCE, (kind, listed_gap)


def test_network_lists_close_a_reception_pose(solver_world):
    """Listy sieci, a nie prawdziwe wierzchołki, zamykają pozę punktem spoza listy.

    Graf bierze co najwyżej 80 najjaśniejszych. Rozpoznawanie wpisuje do listy
    pierwotny numer wiersza. Solver dokleja trzeci punkt spoza tej listy.
    Wagi powstają po treningu tej kopii. Bez pliku test jest pomijany.
    """

    root = repo_root()
    frames = root / "modul_ml" / "generator_syntetyczny" / "wyniki" / "kadry"
    if not frames.is_dir():
        pytest.skip(
            "Tego zbioru odbioru nie ma w module wołanym przez backend. "
            "Kadry uczące tej linii leżą w modul_ml_testy/generator_syntetyczny/wyniki_uczenie."
        )
    weights = root / "modul_ml" / "model_b_trening" / "wyniki" / "wagi.pt"
    if not weights.is_file():
        pytest.skip("Wagi naprawy powstają po treningu tej kopii.")
    for folder in (
        root / "modul_ml" / "triangulacja" / "src",
        root / "modul_ml" / "model_b_trening" / "src",
        root / "modul_ml" / "rozpoznawanie" / "src",
    ):
        sys.path.insert(0, str(folder))
    from rozpoznawanie.sciezki import default_catalog_path
    from rozpoznawanie.wagi import load_rules
    from rozpoznawanie.wniosek import recognize
    from rozpoznawanie.zapis import render_pool
    from triangulacja.graph import build_graph, render_json

    model, rules = load_rules(weights, default_catalog_path())
    _stars, _figures, catalog, sky = solver_world
    frames = root / "modul_ml" / "generator_syntetyczny" / "wyniki" / "kadry"
    tried = []
    for number in range(1, 9):
        name = f"{number:04d}"
        points = (frames / f"{name}.txt").read_text(encoding="utf-8")
        graph = build_graph(points)
        if graph.refusal:
            tried.append((name, graph.refusal))
            continue
        pool = render_pool(recognize(render_json(graph), model, rules))
        overlay = match_frame(points, pool, catalog, sky)
        if overlay.refusal or overlay.rotation is None:
            tried.append((name, overlay.refusal or "bez_rotacji"))
            continue
        truth = _verification_rotation(frames / f"{name}.weryfikacja.txt")
        gap = rotation_angle(overlay.rotation, truth)
        tried.append((name, gap))
        if gap < ROTATION_TOLERANCE:
            return
    raise AssertionError(tried)


def _verification_rotation(path):
    """Czyta macierz obrotu z linii `macierz:` pliku weryfikacji, wiersz po wierszu."""

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("macierz:"):
            values = [float(item) for item in line.split()[1:]]
            return np.array(values, dtype=np.float64).reshape(3, 3)
    raise AssertionError(f"Brak macierzy w {path}")


@pytest.fixture(scope="module")
def solver_world():
    """HYG, figury western i katalog solvera, czytane raz na moduł."""

    root = repo_root()
    hyg = root / "dane" / "hyg_v42.csv"
    stars = load_visible_stars(hyg)
    figures = load_figures(default_figures_path())
    catalog = load_catalog(default_figures_path(), default_star_catalog_path())
    sky = load_visible_sky(default_star_catalog_path())
    return stars, figures, catalog, sky


def _two_frames(stars, figures):
    """Szuka jednego kadru bez beczki i jednego z beczką, oba z trójką w środku."""

    found = {}
    for seed in range(1, 60):
        if len(found) == 2:
            break
        rng = np.random.default_rng(seed)
        try:
            generated = make_frame(stars, figures, TARGET, rng, number=seed, seed=seed)
        except RuntimeError:
            continue
        kind = "zero" if generated.radial_k1 == 0.0 else "beczka"
        if kind in found:
            continue
        triple = _inner_triple(generated, figures)
        if triple is None:
            continue
        found[kind] = (generated, triple[0], triple[1])
    assert set(found) == {"zero", "beczka"}, sorted(found)
    return found


def _inner_triple(generated, figures):
    """Wybiera trzy wierzchołki Oriona blisko środka, o bokach dłuższych niż 40 px.

    Blisko środka beczka o k1 = −0,18 rusza piksel o mniej niż trzy piksele,
    więc dwadzieścia minut na boku jeszcze obejmuje szum centroidu.
    """

    figure_index = figures.ids.index(TARGET)
    vertices = set(figures.vertex_hips[figure_index])
    sensor = generated.sensor
    bright = set(range(min(80, len(generated.points))))
    # Punkty generatora są już malejąco po strumieniu, więc pierwsze 80
    # jest listą jasnych detekcji, z której solver bierze trzeci punkt.
    candidates = []
    for index, point in enumerate(generated.points):
        if index not in bright or point.noise or point.hip not in vertices:
            continue
        shift = _worst_barrel_shift(point.x, point.y, sensor)
        if shift > INNER_SHIFT_PX:
            continue
        candidates.append(index)
    if len(candidates) < 3:
        return None
    best = None
    best_score = -1.0
    for first in range(len(candidates)):
        for second in range(first + 1, len(candidates)):
            for third in range(second + 1, len(candidates)):
                chosen = (candidates[first], candidates[second], candidates[third])
                score = _min_pixel_side(generated, chosen)
                if score > best_score:
                    best_score = score
                    best = chosen
    if best is None or best_score < 40.0:
        return None
    hips = tuple(generated.points[index].hip for index in best)
    return best, hips


def _worst_barrel_shift(x: float, y: float, sensor) -> float:
    """Liczy przesunięcie piksela przy k1 = −0,18, w pikselach."""

    xn = (x - sensor.cx) / sensor.fx
    yn = (y - sensor.cy) / sensor.fy
    radius = math.hypot(xn, yn)
    return 0.18 * radius**3 * sensor.fx


def _min_pixel_side(generated, indices) -> float:
    """Zwraca najkrótszy bok trójki w pikselach."""

    points = [generated.points[index] for index in indices]
    sides = []
    for start, end in ((0, 1), (1, 2), (2, 0)):
        sides.append(math.hypot(points[start].x - points[end].x, points[start].y - points[end].y))
    return min(sides)


def _pair_pool(first: int, second: int) -> str:
    """Składa listę Oriona z dwóch indeksów. Trzeci wierzchołek zostaje poza nią."""

    payload = {
        "format": "model_b_pula 1",
        "odmowa": "",
        "figury": [
            {
                "identyfikator": TARGET,
                "gwiazdy_katalogu": 8,
                "dlugosc_listy": 2,
                "logistyczna_obecnosci": 0.9,
                "prog_obecnosci": 0.14,
                "wpuszczona": True,
                "punkty": [
                    {"indeks": int(first), "logistyczna": 0.5},
                    {"indeks": int(second), "logistyczna": 0.5},
                ],
            }
        ],
    }
    return json.dumps(payload)


def _without_camera(text: str) -> str:
    """Czyści pole macierzy, tak jak zdjęcie bez ogniskowej w pliku."""

    lines = []
    for line in text.splitlines():
        if line.startswith("kamera:"):
            lines.append("kamera: ")
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"
