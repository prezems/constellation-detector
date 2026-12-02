"""Nakładka rysuje figurę po zgodności boków, także przy ocenie poniżej 0,5."""

import math
import sys
from pathlib import Path

import pytest

import numpy as np

MODULE = Path(__file__).resolve().parents[1]
NAPRAWA = MODULE.parent
sys.path.insert(0, str(MODULE))
sys.path.insert(0, str(NAPRAWA / "dopasowanie_kadru" / "src"))
sys.path.insert(0, str(NAPRAWA / "rozpoznawanie" / "src"))

from dopasowanie_kadru.geometria import project_directions
from rysunek import dopasuj_nakladke, dopasuj_z_kodem, _prepared
from rozpoznawanie.wniosek import CandidatePoint, FigureList, PoolResult
from sklad import zloz_podglad


def _look_at(target: np.ndarray) -> np.ndarray:
    """Buduje obrót, który stawia podany kierunek na osi patrzenia aparatu."""

    z_axis = target / np.linalg.norm(target)
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(helper, z_axis))) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(helper, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.stack([x_axis, y_axis, z_axis])


def _camera(width=1600, height=1200, half_degrees=25.0):
    """Macierz, w której połowa szerokości kadru ma `half_degrees` stopni."""

    focal = (width / 2.0) / math.tan(math.radians(half_degrees))
    return (focal, focal, width / 2.0, height / 2.0), width, height


def _project(directions, rotation, camera):
    """Rzuca kierunki na piksele i sprawdza, że leżą przed aparatem."""

    x_values, y_values, in_front = project_directions(directions, rotation, camera)
    assert bool(np.all(in_front))
    return x_values, y_values


def _points_text(rows, camera, width, height):
    """Składa plik detekcji o znanym prostokącie i znanej ogniskowej."""

    fx, fy, cx, cy = camera
    lines = [
        "model_a 1",
        f"szerokosc: {width}",
        f"wysokosc: {height}",
        "profil: srgb",
        "linearyzacja: srgb",
        "orientacja: 1",
        f"kamera: {fx:.4f} {fy:.4f} {cx:.4f} {cy:.4f}",
        "fwhm: 2.0000",
        "k_progu: 5.0000",
        "k_lokalne: 25.0000",
        "sigma: 0.00000000e+00",
        "prog: 0.00000000e+00",
        "sufit: 1000",
        "odmowa: ",
        f"liczba: {len(rows)}",
        "punkty: x y flux saturacja",
    ]
    for x_coord, y_coord, flux in rows:
        lines.append(f"{x_coord:.4f} {y_coord:.4f} {flux:.8e} 0")
    return "\n".join(lines) + "\n"


def _pool(identifier: str, scored: list[tuple[int, float]], catalog_stars: int) -> PoolResult:
    """Składa jedną listę modelu B. Oceny mogą być niższe niż 0,5."""

    return PoolResult(
        refusal="",
        figures=(
            FigureList(
                identifier=identifier,
                catalog_stars=catalog_stars,
                list_length=12,
                presence=0.4,
                threshold=0.1,
                admitted=True,
                points=tuple(CandidatePoint(index=index, logistic=score) for index, score in scored),
            ),
        ),
    )


def _inside(x_values, y_values, width, height):
    """Mówi, czy wszystkie piksele leżą w prostokącie kadru."""

    return bool(np.all((x_values >= 0) & (x_values < width) & (y_values >= 0) & (y_values < height)))


def _field_rows(sky, rotation, camera, width, height, skip, avoid, count=6, gap=40.0):
    """Dokłada detekcje jasnych gwiazd pola, z dala od gwiazd figury.

    Trzy trafienia samej figury nie są rysowane, dopóki poza nie ma
    potwierdzenia. Te wiersze są tym potwierdzeniem: leżą na katalogu,
    więc liczą się jako gwiazdy pola, a do listy sieci nie wchodzą.
    """

    x_values, y_values, in_front = project_directions(sky.directions, rotation, camera)
    rows = []
    for index in range(len(sky.hips)):
        if not bool(in_front[index]) or int(sky.hips[index]) in skip:
            continue
        x_coord = float(x_values[index])
        y_coord = float(y_values[index])
        if not (0.0 <= x_coord < width and 0.0 <= y_coord < height):
            continue
        if any(abs(x_coord - left) < gap and abs(y_coord - top) < gap for left, top in avoid):
            continue
        rows.append((x_coord, y_coord, 0.3))
        if len(rows) == count:
            break
    return rows


def _pan(rotation, degrees):
    """Obraca kierunki w układzie kamery wokół osi w dół, o podane stopnie.

    Boki trójkąta zostają te same, bo obrót nie zmienia kątów. Gwiazdy
    wędrują w kadrze. Służy do położenia drugiej trójki obok prawdziwej.
    """

    radians = math.radians(degrees)
    cosine = math.cos(radians)
    sine = math.sin(radians)
    yaw = np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])
    return yaw @ rotation


def test_low_score_triangle_draws_the_figure_and_infers_the_missing_star():
    """Trzy oceny 0,2 rysują Źrebię, a czwarta gwiazda jest wnioskowana.

    Szum z wysoką oceną leży w rogu i nie dostaje numeru. Przesunięcie
    jednej gwiazdy o kilkaset pikseli rozjeżdża boki i kasuje rysunek.
    Same trzy trafienia odpadają, gdy poza nie potwierdzają gwiazdy pola,
    więc w kadrze leży sześć innych gwiazd katalogu. Nie ma ich na liście
    sieci i nie dostają numeru figury.
    """

    prepared = _prepared()
    figure = prepared.catalog.by_identifier["CON western Equ"]
    assert len(figure.stars) == 4
    camera, width, height = _camera()
    center = np.sum([star.direction for star in figure.stars], axis=0)
    rotation = _look_at(center)
    directions = np.stack([star.direction for star in figure.stars[:3]])
    x_values, y_values = _project(directions, rotation, camera)
    assert _inside(x_values, y_values, width, height)
    missing_x, missing_y = _project(figure.stars[3].direction.reshape(1, 3), rotation, camera)
    avoid = [(30.0, 40.0), (float(missing_x[0]), float(missing_y[0]))]
    avoid.extend((float(x_values[index]), float(y_values[index])) for index in range(3))
    field = _field_rows(
        prepared.sky,
        rotation,
        camera,
        width,
        height,
        {star.hip for star in figure.stars},
        avoid,
    )
    assert len(field) >= 4
    rows = [(30.0, 40.0, 1.0)]
    rows.extend((float(x_values[index]), float(y_values[index]), 0.5) for index in range(3))
    rows.extend(field)
    text = _points_text(rows, camera, width, height)
    scored = [(0, 0.99), (1, 0.2), (2, 0.2), (3, 0.2)]
    overlay = dopasuj_nakladke(text, _pool(figure.identifier, scored, 4))
    assert [item["identyfikator"] for item in overlay] == [figure.identifier]
    drawn = overlay[0]
    by_hip = {point["hip"]: point for point in drawn["punkty"]}
    for star in figure.stars[:3]:
        assert by_hip[star.hip]["wnioskowany"] is False
        assert by_hip[star.hip]["indeks"] != 0
    missing = figure.stars[3]
    assert by_hip[missing.hip]["wnioskowany"] is True
    assert by_hip[missing.hip]["indeks"] is None
    assert 0 not in {point["indeks"] for point in drawn["punkty"]}
    assert any(segment["przerywany"] for segment in drawn["odcinki"])
    assert any(not segment["przerywany"] for segment in drawn["odcinki"])

    shifted = list(rows)
    shifted[1] = (rows[1][0] + 400.0, rows[1][1], rows[1][2])
    missed = dopasuj_nakladke(_points_text(shifted, camera, width, height), _pool(figure.identifier, scored, 4))
    assert missed == []


def test_two_star_figure_needs_a_catalog_check_star_and_does_not_draw_it():
    """Para Małego Psa jest rysowana dopiero, gdy trzecia gwiazda katalogu siądzie.

    Ta gwiazda nie wchodzi w numery na łamanej. Po odsunięciu jej detekcji
    sama para, nawet z oceną 0,2 na obu punktach, linii nie dostaje.
    """

    prepared = _prepared()
    figure = prepared.catalog.by_identifier["CON western CMi"]
    checks = prepared.checks[figure.identifier]
    assert checks
    camera, width, height = _camera()
    placed = None
    for check in checks:
        center = figure.stars[0].direction + figure.stars[1].direction + check.star.direction
        rotation = _look_at(center)
        directions = np.stack(
            [figure.stars[0].direction, figure.stars[1].direction, check.star.direction]
        )
        x_values, y_values, in_front = project_directions(directions, rotation, camera)
        if not bool(np.all(in_front)) or not _inside(x_values, y_values, width, height):
            continue
        placed = (check, x_values, y_values)
        break
    assert placed is not None
    check, x_values, y_values = placed
    rows = [
        (float(x_values[0]), float(y_values[0]), 0.8),
        (float(x_values[1]), float(y_values[1]), 0.4),
        (float(x_values[2]), float(y_values[2]), 0.2),
    ]
    text = _points_text(rows, camera, width, height)
    overlay = dopasuj_nakladke(text, _pool(figure.identifier, [(0, 0.2), (1, 0.2)], 2))
    assert [item["identyfikator"] for item in overlay] == [figure.identifier]
    hips = [point["hip"] for point in overlay[0]["punkty"]]
    assert hips == [figure.stars[0].hip, figure.stars[1].hip]
    assert check.star.hip not in hips
    assert overlay[0]["odcinki"]
    assert all(not segment["przerywany"] for segment in overlay[0]["odcinki"])

    rows[2] = (rows[2][0] + 500.0, rows[2][1], rows[2][2])
    assert dopasuj_nakladke(_points_text(rows, camera, width, height), _pool(figure.identifier, [(0, 0.2), (1, 0.2)], 2)) == []


def test_empty_camera_returns_no_camera_and_an_empty_list():
    """Pusta macierz daje kod `NO_CAMERA`, a lista dla starych testów zostaje pusta.

    Bez ogniskowej bok na zdjęciu nie jest kątem na niebie. Trzy punkty
    nie zastępują tej ogniskowej.
    """

    camera, width, height = _camera()
    text = _points_text(
        [(10.0, 10.0, 1.0), (20.0, 30.0, 1.0), (40.0, 10.0, 1.0)],
        camera,
        width,
        height,
    )
    blank = "\n".join("kamera:" if line.startswith("kamera:") else line for line in text.splitlines()) + "\n"
    figures, code = dopasuj_z_kodem(blank, _pool("CON western Ori", [(0, 0.4), (1, 0.4), (2, 0.4)], 7))
    assert figures == []
    assert code == "NO_CAMERA"
    assert dopasuj_nakladke(blank, _pool("CON western Ori", [(0, 0.4)], 7)) == []


def test_holdout_frame_0001_draws_equuleus_by_geometry():
    """Kadr odbioru 0001 rysuje Źrebię, bo boki siadają, a nie bo ocena jest wysoka.

    Pegaz ma w tym pliku jedną gwiazdę, więc pary z katalogu nie domyka
    i na nakładkę nie wchodzi. Każdy numer na rysunku należy do swojej figury.
    """

    folder = NAPRAWA / "generator_syntetyczny" / "wyniki" / "kadry"
    points_path = folder / "0001.txt"
    verification_path = folder / "0001.weryfikacja.txt"
    if not points_path.is_file() or not verification_path.is_file():
        pytest.skip(
            "Tego zbioru odbioru nie ma w module wołanym przez backend. "
            "Kadry uczące tej linii leżą w modul_ml_testy/generator_syntetyczny/wyniki_uczenie."
        )
    text = points_path.read_text(encoding="utf-8")
    verification = verification_path.read_text(encoding="utf-8")
    view = zloz_podglad(punkty=text, weryfikacja=verification, nazwa="0001.txt")
    identifiers = [item["identyfikator"] for item in view["nakladka"]]
    equ_lists = [item for item in view["figury"] if item["identyfikator"] == "CON western Equ"]
    assert identifiers == ["CON western Equ"], equ_lists
    prepared = _prepared()
    for item in view["nakladka"]:
        catalog = prepared.catalog.by_identifier[item["identyfikator"]]
        allowed = {star.hip for star in catalog.stars}
        hips = {point["hip"] for point in item["punkty"]}
        assert hips <= allowed
        assert len(item["punkty"]) >= 2
        linked = {segment["hip_a"] for segment in item["odcinki"]} | {segment["hip_b"] for segment in item["odcinki"]}
        assert linked <= hips
    equ = next(item for item in view["nakladka"] if item["identyfikator"] == "CON western Equ")
    assert {point["hip"] for point in equ["punkty"]} <= {104987, 105570, 104858, 104521}
    assert len(equ["punkty"]) >= 3
    assert equ["odcinki"]


def _rows_for(figure, rotation, camera, width, height, omit=()):
    """Rzuca gwiazdy figury i zostawia te, które leżą w prostokącie.

    `omit` to numery Hipparcosa, których detekcji w pliku nie ma. Zwraca
    wiersze pikseli oraz numery gwiazd w tej samej kolejności.
    """

    kept = [star for star in figure.stars if star.hip not in omit]
    directions = np.stack([star.direction for star in kept])
    x_values, y_values, in_front = project_directions(directions, rotation, camera)
    rows = []
    hips = []
    for index, star in enumerate(kept):
        if not bool(in_front[index]):
            continue
        if not (0.0 <= float(x_values[index]) < width and 0.0 <= float(y_values[index]) < height):
            continue
        rows.append((float(x_values[index]), float(y_values[index]), 0.5))
        hips.append(star.hip)
    return rows, hips


def test_three_of_eleven_without_detections_is_not_drawn():
    """Byk z trzema detekcjami i resztą pustego nieba nie wchodzi na nakładkę.

    Te same gwiazdy, gdy wszystkie leżą na detekcjach, rysują figurę. Odpada
    więc proporcja trafień, a nie kształt trójkąta. Jedenastka w nazwie testu
    jest dolną granicą: w tym kadrze w prostokącie jest co najmniej jedenaście
    gwiazd Byka, a detekcje są tylko trzy.
    """

    prepared = _prepared()
    figure = prepared.catalog.by_identifier["CON western Tau"]
    camera, width, height = _camera(half_degrees=55.0)
    rotation = _look_at(np.sum([star.direction for star in figure.stars], axis=0))
    rows, hips = _rows_for(figure, rotation, camera, width, height)
    assert len(rows) >= 11
    full = dopasuj_nakladke(
        _points_text(rows, camera, width, height),
        _pool(figure.identifier, [(index, 0.4) for index in range(len(rows))], len(figure.stars)),
    )
    assert [item["identyfikator"] for item in full] == [figure.identifier]
    short = dopasuj_nakladke(
        _points_text(rows[:3], camera, width, height),
        _pool(figure.identifier, [(0, 0.9), (1, 0.9), (2, 0.9)], len(figure.stars)),
    )
    assert short == []
    assert len(hips) >= 11


def test_figure_with_one_missing_star_is_drawn_and_that_star_is_inferred():
    """Siedem gwiazd Korony Północnej z jedną usuniętą zostaje na rysunku.

    Sześć detekcji to więcej niż połowa siedmiu wierzchołków. Brakująca
    gwiazda leży w prostokącie, więc jest wnioskowana, a nie skasowana.
    """

    prepared = _prepared()
    figure = prepared.catalog.by_identifier["CON western CrB"]
    assert len(figure.stars) == 7
    camera, width, height = _camera()
    rotation = _look_at(np.sum([star.direction for star in figure.stars], axis=0))
    missing = figure.stars[-1]
    rows, hips = _rows_for(figure, rotation, camera, width, height, omit={missing.hip})
    assert len(rows) == 6
    missing_x, missing_y = _project(missing.direction.reshape(1, 3), rotation, camera)
    assert _inside(missing_x, missing_y, width, height)
    overlay = dopasuj_nakladke(
        _points_text(rows, camera, width, height),
        _pool(figure.identifier, [(index, 0.3) for index in range(len(rows))], 7),
    )
    assert [item["identyfikator"] for item in overlay] == [figure.identifier]
    by_hip = {point["hip"]: point for point in overlay[0]["punkty"]}
    for hip in hips:
        assert by_hip[hip]["wnioskowany"] is False
    assert by_hip[missing.hip]["wnioskowany"] is True
    assert by_hip[missing.hip]["indeks"] is None


def test_lower_score_triangle_that_explains_more_stars_wins():
    """Trójka o niższej sumie ocen wygrywa, gdy tłumaczy więcej gwiazd figury.

    Prawdziwe gwiazdy Korony Północnej mają ocenę 0,2. Trzy dodatkowe punkty
    są tymi samymi gwiazdami przesuniętymi w kadrze, z oceną 0,99. Ich boki
    siadają, ale reszta figury przy tym obrocie nie leży na detekcjach.
    Rysunek bierze trójkę o siedmiu trafieniach, nie tę o wyższej sumie.
    """

    prepared = _prepared()
    figure = prepared.catalog.by_identifier["CON western CrB"]
    camera, width, height = _camera()
    rotation = _look_at(np.sum([star.direction for star in figure.stars], axis=0))
    rows, hips = _rows_for(figure, rotation, camera, width, height)
    assert len(rows) == 7
    shifted = _pan(rotation, 16.0)
    impostor = np.stack([star.direction for star in figure.stars[:3]])
    x_values, y_values = _project(impostor, shifted, camera)
    assert _inside(x_values, y_values, width, height)
    for index in range(3):
        for left, top, _flux in rows:
            assert abs(float(x_values[index]) - left) > 30.0 or abs(float(y_values[index]) - top) > 30.0
        rows.append((float(x_values[index]), float(y_values[index]), 0.5))
    scored = [(index, 0.2) for index in range(7)] + [(7, 0.99), (8, 0.99), (9, 0.99)]
    overlay = dopasuj_nakladke(
        _points_text(rows, camera, width, height),
        _pool(figure.identifier, scored, 7),
    )
    assert [item["identyfikator"] for item in overlay] == [figure.identifier]
    by_hip = {point["hip"]: point for point in overlay[0]["punkty"]}
    assert set(by_hip) == set(hips)
    for hip in hips:
        assert by_hip[hip]["wnioskowany"] is False
        assert by_hip[hip]["indeks"] < 7


def test_focal_length_five_percent_off_still_places_the_far_star():
    """Ogniskowa zapisana o pięć procent za duża nadal kładzie skrajne gwiazdy.

    Piksele są policzone przy prawdziwej ogniskowej. Plik niesie tę ogniskową
    pomnożoną przez 1,05. Skala szukana w przedziale 0,94–1,06 ma wrócić
    blisko 1/1,05, a każda gwiazda Wolarza leżąca w prostokącie ma dostać
    detekcję, nie rzut obok niej.
    """

    prepared = _prepared()
    figure = prepared.catalog.by_identifier["CON western Boo"]
    true_camera, width, height = _camera(half_degrees=40.0)
    rotation = _look_at(np.sum([star.direction for star in figure.stars], axis=0))
    rows, hips = _rows_for(figure, rotation, true_camera, width, height)
    assert len(rows) >= 6
    fx, fy, cx, cy = true_camera
    recorded = (fx * 1.05, fy * 1.05, cx, cy)
    overlay = dopasuj_nakladke(
        _points_text(rows, recorded, width, height),
        _pool(figure.identifier, [(index, 0.4) for index in range(len(rows))], len(figure.stars)),
    )
    assert [item["identyfikator"] for item in overlay] == [figure.identifier]
    by_hip = {point["hip"]: point for point in overlay[0]["punkty"]}
    for hip in hips:
        assert by_hip[hip]["wnioskowany"] is False
        assert by_hip[hip]["indeks"] is not None
