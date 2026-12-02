"""Kontrakt grafu: odczyt Modelu A, cechy, Delaunay kierunków, plik JSON.

Każdy test zamyka jedną regułę z `dokumentacja.md`. Liczby w testach cech
są policzone ręcznie z wzoru percentyla, żeby zmiana metody w numpy nie
przeszła cicho. Test szerokiego pola porównuje krawędzie z niezależnie
napisanym rzutem stereograficznym i z Delaunayem pikseli.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import Delaunay

from triangulacja.__main__ import main
from triangulacja.geometry import corner_angle, directed_edges, unit_rays
from triangulacja.graph import (
    BAD_FLUX,
    DEGENERATE,
    GRAPH_FORMAT,
    NO_CAMERA,
    TOO_FEW,
    build_graph,
    choose_trial,
    focal_trial_graphs,
    render_json,
    write_graph,
)
from triangulacja.read import read_model_a


# Kadr generatora, jeśli katalog `wyniki` istnieje. Test, który go czyta,
# jest pomijany, gdy pliku nie ma, bo wyniki nie są częścią źródeł biblioteki.
SAMPLE = (
    Path(__file__).resolve().parents[2]
    / "generator_syntetyczny"
    / "wyniki"
    / "kadry"
    / "0001.txt"
)

# Sześć gwiazd na kadrze około 70°. Na tych współrzędnych Delaunay pikseli
# ma krawędź (1, 3), a Delaunay kierunków jej nie ma. Współrzędne są
# zamrożone, bo losowanie ziarna numpy między wersjami się zmienia.

WIDE_X = np.array(
    [447.31623621, 2478.55119862, 2066.25960375, 2380.18115126, 579.44756728, 2426.34922327]
)
WIDE_Y = np.array(
    [771.41806986, 328.82015321, 3448.27516033, 3472.69505659, 3534.19757275, 1902.73998845]
)


def frame_text(points, camera="100.0000 100.0000 0.0000 0.0000"):
    """Składa minimalny, poprawny plik `model_a 1`.

    `points` to krotki (x, y, flux, saturacja). Pusty `camera` daje linię
    `kamera:` bez liczb, czyli legalny brak macierzy. Współrzędne idą
    z 17 znaczącymi cyframi, żeby zapis tekstowy nie przesunął promienia.
    """

    lines = [
        "model_a 1",
        "szerokosc: 4000",
        "wysokosc: 4000",
        "profil: srgb",
        "linearyzacja: srgb",
        "orientacja: 1",
        f"kamera: {camera}",
        "fwhm: 2.0000",
        "k_progu: 5.0000",
        "k_lokalne: 25.0000",
        "sigma: 0.00000000e+00",
        "prog: 0.00000000e+00",
        "sufit: 1000",
        "odmowa: ",
        f"liczba: {len(points)}",
        "punkty: x y flux saturacja",
    ]
    for x, y, flux, saturation in points:
        lines.append(
            f"{format(float(x), '.17g')} {format(float(y), '.17g')} "
            f"{format(float(flux), '.8e')} {int(saturation)}"
        )
    return "\n".join(lines) + "\n"


def test_magnitude_gap_uses_the_tenth_percentile_and_keeps_order():
    """Cecha jest m − m10 w kolejności pliku, a bit saturacji przechodzi bez zmiany.

    Strumienie 1000, 100, 10, 1 dają wielkości −7,5, −5, −2,5, 0.
    Pozycja liniowa 0,1 · 3 = 0,3 leży między −7,5 a −5, więc m10 = −6,75.
    Różnice wychodzą −0,75, 1,75, 4,25, 6,75. Jaśniejsza gwiazda ma
    mniejszą cechę. Odniesienie stoi po jasnej stronie, nie przy słabym ogonie.
    """
    points = [(0.0, 0.0, 1000.0, 0), (3.0, 0.0, 100.0, 1), (3.0, 3.0, 10.0, 0), (0.0, 3.0, 1.0, 0)]
    graph = build_graph(frame_text(points, camera="100 100 1.5 1.5"))
    flux = np.array([1000.0, 100.0, 10.0, 1.0])
    magnitude = -2.5 * np.log10(flux)
    assert graph.refusal == ""
    assert graph.m10 == pytest.approx(-6.75)
    assert graph.m10 == pytest.approx(float(np.percentile(magnitude, 10, method="linear")))
    assert [row[0] for row in graph.features] == pytest.approx([-0.75, 1.75, 4.25, 6.75])
    assert [row[1] for row in graph.features] == [0, 1, 0, 0]


def test_fewer_than_three_points_keeps_features_and_skips_the_graph():
    """Dwa punkty mają cechy i percentyl, a listy krawędzi zostają puste."""
    graph = build_graph(frame_text([(1.0, 2.0, 4.0, 0), (3.0, 4.0, 1.0, 1)]))
    assert graph.refusal == TOO_FEW
    assert graph.m10 is not None
    assert len(graph.features) == 2
    assert graph.edges == ()
    assert graph.angles == ()


def test_empty_list_has_no_percentile():
    """Zero punktów nie ma z czego liczyć m10. Odmowa jest za małą liczbą punktów."""
    graph = build_graph(frame_text([]))
    assert graph.refusal == TOO_FEW
    assert graph.m10 is None
    assert graph.features == ()


def test_too_few_points_wins_over_a_missing_camera():
    """Pusta macierz przy jednym punkcie przegrywa z progiem trzech punktów.

    Jedyna gwiazda ma różnicę wielkości zero, bo percentyl pada na nią samą.
    """
    graph = build_graph(frame_text([(1.0, 1.0, 2.0, 0)], camera=""))
    assert graph.refusal == TOO_FEW
    assert len(graph.features) == 1
    assert graph.features[0][0] == pytest.approx(0.0)


def test_missing_camera_refuses_after_features():
    """Przy trzech punktach i pustym `kamera` cechy są, krawędzi nie ma."""
    points = [(0.0, 0.0, 4.0, 0), (2.0, 0.0, 3.0, 0), (1.0, 2.0, 2.0, 1)]
    graph = build_graph(frame_text(points, camera=""))
    assert graph.refusal == NO_CAMERA
    assert len(graph.features) == 3
    assert graph.edges == ()


def test_non_positive_flux_drops_features():
    """Jeden strumień zero kasuje cechy całego kadru, nie tylko własny wiersz."""
    points = [(0.0, 0.0, 4.0, 0), (2.0, 0.0, 0.0, 0), (1.0, 2.0, 2.0, 0), (0.0, 2.0, 1.0, 0)]
    graph = build_graph(frame_text(points, camera="100 100 1 1"))
    assert graph.refusal == BAD_FLUX
    assert graph.m10 is None
    assert graph.features == ()
    assert graph.edges == ()


def test_bad_flux_wins_over_too_few_points():
    """Niedodatni strumień jest sprawdzany przed progiem trzech punktów."""
    graph = build_graph(frame_text([(0.0, 0.0, -1.0, 0), (1.0, 1.0, 2.0, 0)]))
    assert graph.refusal == BAD_FLUX
    assert graph.features == ()


def test_collinear_directions_keep_features_without_edges():
    """Gwiazdy na jednej prostej przez środek kadru leżą na wielkim kole.

    Rzut stereograficzny jest wtedy odcinkiem, Qhull nie ma wnętrza i
    odmowa brzmi `zdegenerowany`. Cechy, w tym bit saturacji, zostają.
    """
    points = [(0.0, 0.0, 4.0, 0), (1.0, 0.0, 3.0, 0), (2.0, 0.0, 2.0, 1), (3.0, 0.0, 1.0, 0)]
    graph = build_graph(frame_text(points, camera="10 10 0 0"))
    assert graph.refusal == DEGENERATE
    assert len(graph.features) == 4
    assert graph.features[2][1] == 1
    assert graph.edges == ()


def test_reader_rejects_a_broken_contract():
    """Obcy baner, zła `liczba`, bit spoza {0, 1} i uszkodzona macierz są błędem pliku.

    To nie są odmowy grafu. Plik weryfikacji zaczyna się od `weryfikacja 1`
    i ma zostać odrzucony, zanim ktokolwiek weźmie jego etykiety za punkty.
    """
    with pytest.raises(ValueError):
        read_model_a("weryfikacja 1\n")
    text = frame_text([(0.0, 0.0, 1.0, 0), (1.0, 0.0, 1.0, 0)])
    with pytest.raises(ValueError):
        read_model_a(text.replace("liczba: 2", "liczba: 1"))
    with pytest.raises(ValueError):
        read_model_a(text.replace(" 0\n", " 2\n", 1))
    with pytest.raises(ValueError):
        build_graph(frame_text([(0.0, 0.0, 1.0, 0)] * 3, camera="0 10 0 0"))
    with pytest.raises(ValueError):
        build_graph(frame_text([(0.0, 0.0, 1.0, 0)] * 3, camera="1 2 3"))


def test_wide_triangle_angles_sum_to_pi_and_the_hull_is_marked():
    """Trzy gwiazdy w rogach szerokiego kadru dają jeden trójkąt i sześć krawędzi skierowanych.

    Suma kąta przy 0, przy 1 i przy 2 wynosi π. Każda krawędź jest otoczką,
    więc trzeci i czwarty składnik wektora to wartownik −1. Pole około 70°
    jest po to, żeby kąt sferyczny, który ma nadmiar powierzchni, tego testu
    nie spełnił.
    """
    points = [(100.0, 100.0, 3.0, 0), (2900.0, 200.0, 2.0, 0), (1600.0, 3800.0, 1.0, 1)]
    graph = build_graph(frame_text(points, camera="2700 2700 1512 2016"))
    assert graph.refusal == ""
    assert len(graph.edges) == 6
    by_edge = dict(zip(graph.edges, graph.angles))
    # Przy trzech punktach każda krawędź ma jedną ścianę. A1 i B1 wiadomości
    # 0→1 są kątami przy 0 i przy 1. B1 wiadomości 0→2 jest kątem przy 2.
    # Trzeci wierzchołek tej krawędzi jest punktem 1, więc to jest kąt trójkąta.
    total = by_edge[(0, 1)][0] + by_edge[(0, 1)][1] + by_edge[(0, 2)][1]
    assert total == pytest.approx(math.pi, abs=1e-8)
    for row in graph.angles:
        assert row[2] == -1.0
        assert row[3] == -1.0
    assert graph.features[2][1] == 1


def test_interior_point_orders_triangles_and_reverses_the_message():
    """Punkt w środku trójkąta dokłada trzy krawędzie wewnętrzne i zostawia trzy na otoczce.

    Przy krawędzi wewnętrznej trójkąt 1 ma dodatni iloczyn mieszany, trójkąt 2
    ujemny. Suma trzech kątów każdej ściany wynosi π. Wiadomość powrotna
    zamienia A z B i zachowuje numer trzeciego wierzchołka. Kolejność
    krawędzi w grafie z pliku jest tą samą kolejnością co z samej geometrii.
    """
    points = [(0.0, 0.0, 4.0, 0), (3.0, 0.0, 3.0, 0), (0.0, 3.0, 2.0, 0), (1.0, 1.0, 1.0, 0)]
    rays = unit_rays([0.0, 3.0, 0.0, 1.0], [0.0, 0.0, 3.0, 1.0], 100.0, 100.0, 0.0, 0.0)
    records = directed_edges(rays)
    undirected = {(min(item.source, item.target), max(item.source, item.target)) for item in records}
    assert undirected == {(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)}
    hull = {(0, 1), (0, 2), (1, 2)}
    seen = set()
    for record in records:
        reverse = next(
            item for item in records if item.source == record.target and item.target == record.source
        )
        assert reverse.angles == (record.angles[1], record.angles[0], record.angles[3], record.angles[2])
        assert reverse.first_third == record.first_third
        assert reverse.second_third == record.second_third
        if record.source > record.target:
            continue
        key = (record.source, record.target)
        assert key not in seen
        seen.add(key)
        if key in hull:
            assert record.second_third is None
            assert record.angles[2:] == (-1.0, -1.0)
            continue
        assert record.second_third is not None
        assert _triple(rays, record.source, record.target, record.first_third) > 0.0
        assert _triple(rays, record.source, record.target, record.second_third) < 0.0
        for third in (record.first_third, record.second_third):
            total = (
                corner_angle(rays, record.source, record.target, third)
                + corner_angle(rays, record.target, record.source, third)
                + corner_angle(rays, third, record.source, record.target)
            )
            assert total == pytest.approx(math.pi, abs=1e-8)
    graph = build_graph(frame_text(points))
    assert [pair for pair in graph.edges] == [(item.source, item.target) for item in records]


def test_edges_follow_directions_rather_than_pixels():
    """Na szerokim polu siatka kierunków gubi krawędź, którą ma Delaunay pikseli.

    Oczekiwane krawędzie są liczone w teście jeszcze raz, z wzoru rzutu
    stereograficznego wpisanego tutaj, a nie z funkcji biblioteki. Dzięki
    temu test łapie podmianę rzutu na płaszczyznę piksela.
    """
    points = [
        (float(x), float(y), 1.0 + index, 0)
        for index, (x, y) in enumerate(zip(WIDE_X, WIDE_Y))
    ]
    graph = build_graph(frame_text(points, camera="2700 2700 1512 2016"))
    assert graph.refusal == ""
    produced = _undirected(graph.edges)
    assert produced == _stereographic_edges(WIDE_X, WIDE_Y)
    assert (1, 3) in _pixel_edges(WIDE_X, WIDE_Y)
    assert (1, 3) not in produced


def test_json_contract_uses_int_sentinels_and_lf():
    """JSON ma ustaloną kolejność kluczy, całkowite −1 i same znaki LF.

    Krawędzie idą parami: najpierw od mniejszego indeksu do większego,
    pary posortowane. Wektor powrotny jest przestawieniem A z B.
    """
    points = [(0.0, 0.0, 4.0, 0), (3.0, 0.0, 3.0, 0), (0.0, 3.0, 2.0, 1), (1.0, 1.0, 1.0, 0)]
    graph = build_graph(frame_text(points))
    text = render_json(graph)
    assert "\r" not in text
    assert text.endswith("\n")
    payload = json.loads(text)
    assert list(payload) == [
        "format",
        "odmowa",
        "m10",
        "liczba_wezlow",
        "wiersze",
        "cechy",
        "krawedzie",
        "katy",
    ]
    assert payload["format"] == GRAPH_FORMAT
    assert payload["odmowa"] == ""
    assert payload["liczba_wezlow"] == 4
    assert payload["wiersze"] == [0, 1, 2, 3]
    assert payload["cechy"][2][1] == 1
    assert isinstance(payload["cechy"][2][1], int)
    assert len(payload["krawedzie"]) == len(payload["katy"]) == 12
    saw_hull = False
    for edge, angles in zip(payload["krawedzie"], payload["katy"]):
        assert edge[0] != edge[1]
        if angles[2] == -1:
            saw_hull = True
            assert angles[3] == -1
            assert isinstance(angles[2], int)
            assert isinstance(angles[3], int)
        else:
            assert all(0.0 < value < math.pi for value in angles)
    assert saw_hull
    canonical = []
    index = 0
    while index < len(payload["krawedzie"]):
        source, target = payload["krawedzie"][index]
        assert source < target
        assert payload["krawedzie"][index + 1] == [target, source]
        forward = payload["katy"][index]
        backward = payload["katy"][index + 1]
        assert backward == [forward[1], forward[0], forward[3], forward[2]]
        canonical.append((source, target))
        index += 2
    assert canonical == sorted(canonical)


def test_cli_writes_lf_and_rejects_a_foreign_file(tmp_path):
    """Polecenie zapisuje JSON i przy obcym pliku kończy się kodem 2, nic nie tworząc.

    Drugi zapis tego samego kadru daje te same bajty. Na Windowsie LF
    zostałby inaczej zamieniony na CRLF, gdyby zapis użył domyślnego trybu tekstowego.
    """
    source = tmp_path / "0001.txt"
    destination = tmp_path / "graf.json"
    source.write_text(
        frame_text([(0.0, 0.0, 3.0, 0), (2.0, 0.0, 2.0, 0), (1.0, 2.0, 1.0, 0)]),
        encoding="utf-8",
        newline="\n",
    )
    assert main([str(source), "-o", str(destination)]) == 0
    raw = destination.read_bytes()
    assert b"\r" not in raw
    assert json.loads(raw.decode("utf-8"))["liczba_wezlow"] == 3
    broken = tmp_path / "obcy.txt"
    broken.write_text("weryfikacja 1\n", encoding="utf-8")
    missing = tmp_path / "nie.json"
    assert main([str(broken), "-o", str(missing)]) == 2
    assert not missing.exists()
    write_graph(source, destination)
    assert destination.read_bytes() == raw


@pytest.mark.skipif(
    not SAMPLE.exists(),
    reason=(
        "Tego kadru nie ma w module wołanym przez backend. "
        "Kadry uczące tej linii leżą w modul_ml_testy/generator_syntetyczny/wyniki_uczenie."
    ),
)
def test_generated_frame_builds_a_closed_graph():
    """Prawdziwy kadr generatora ma 34 węzły, zgodny percentyl i domkniętą siatkę.

    Każda wiadomość ma kierunek powrotny o przestawionych kątach. Kąty inne
    niż wartownik leżą między 0 a π.
    """
    text = SAMPLE.read_text(encoding="utf-8")
    frame = read_model_a(text)
    graph = build_graph(text)
    assert graph.refusal == ""
    assert len(graph.features) == len(graph.rows) == min(80, len(frame.points))
    flux = np.array([frame.points[index].flux for index in graph.rows])
    magnitude = -2.5 * np.log10(flux)
    assert graph.m10 == pytest.approx(float(np.percentile(magnitude, 10, method="linear")))
    assert [row[1] for row in graph.features] == [frame.points[index].saturation for index in graph.rows]
    by_edge = dict(zip(graph.edges, graph.angles))
    assert len(by_edge) == len(graph.edges)
    for (source, target), angles in by_edge.items():
        assert by_edge[(target, source)] == (angles[1], angles[0], angles[3], angles[2])
        real = [value for value in angles if value != -1.0]
        assert real and all(0.0 < value < math.pi for value in real)


def test_bright_cut_keeps_the_original_row_and_drops_the_faintest():
    """Sto jeden punktów zostawia 80 najjaśniejszych i ich pierwotne numery.

    Najsłabszy stoi na początku pliku, więc po cięciu węzeł zero nie jest
    wierszem zero. Krawędź wskazuje węzeł, nie ten wiersz.
    """

    points = []
    for index in range(101):
        flux = 0.01 if index == 0 else float(index)
        points.append((float(index % 10), float(index // 10), flux, 0))
    graph = build_graph(frame_text(points, camera="2000 2000 2000 2000"))
    assert graph.refusal == ""
    assert len(graph.features) == 80
    assert graph.rows == tuple(range(21, 101))
    assert max(source for source, _target in graph.edges) < 80


def test_missing_camera_builds_a_short_field_grid():
    """Pusta macierz daje siedem triangulacji, a nie jedną odmowę braku kamery.

    Pojedyncze `build_graph` bez założonej ogniskowej nadal odmawia, bo
    jeden plik nie mieści siatki. Wybór próby zostawia tę, którą wołający
    przyjmie.
    """

    points = [(0.0, 0.0, 4.0, 0), (80.0, 10.0, 3.0, 0), (20.0, 90.0, 2.0, 1)]
    text = frame_text(points, camera="")
    assert build_graph(text).refusal == NO_CAMERA
    trials = focal_trial_graphs(text)
    assert len(trials) == 7
    assert all(trial.refusal == "" and trial.rows == (0, 1, 2) for trial in trials)
    chosen = choose_trial(trials, lambda graph: graph.features[2][1] == 1 and graph is trials[3])
    assert chosen is trials[3]


def _triple(rays, i, j, third) -> float:
    """Iloczyn mieszany trzech kierunków. Znak mówi, po której stronie łuku leży trzeci."""

    return float(np.dot(rays[i], np.cross(rays[j], rays[third])))


def _undirected(edges) -> set[tuple[int, int]]:
    """Zdejmuje kierunek z krawędzi, żeby porównać samą siatkę."""

    return {(min(source, target), max(source, target)) for source, target in edges}


def _pixel_edges(x, y) -> set[tuple[int, int]]:
    """Delaunay na surowych pikselach. To jest siatka, której graf ma nie kopiować."""

    return _delaunay_edges(np.column_stack((x, y)))


def _stereographic_edges(x, y) -> set[tuple[int, int]]:
    """Delaunay rzutu stereograficznego, policzony w teście obok biblioteki.

    Wzór jest wpisany tutaj drugi raz. Macierz jest tą samą czwórką
    2700, 2700, 1512, 2016 co w pliku tego testu. Zgodność z biblioteką
    sprawdza, że graf używa tego rzutu, a nie płaszczyzny piksela.
    """

    vx = (x - 1512.0) / 2700.0
    vy = (y - 2016.0) / 2700.0
    rays = np.column_stack((vx, vy, np.ones_like(x)))
    rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    projected = np.column_stack((rays[:, 0] / (1.0 + rays[:, 2]), rays[:, 1] / (1.0 + rays[:, 2])))
    return _delaunay_edges(projected)


def _delaunay_edges(points) -> set[tuple[int, int]]:
    """Zbiera krawędzie bez kierunku ze ścian Qhulla. Indeks mniejszy stoi pierwszy."""

    edges = set()
    for a, b, c in Delaunay(points).simplices:
        for i, j in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            if i > j:
                i, j = j, i
            edges.add((i, j))
    return edges
