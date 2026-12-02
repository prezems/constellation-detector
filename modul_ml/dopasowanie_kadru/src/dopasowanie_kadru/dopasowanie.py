"""Szukanie jednej rotacji kadru, gdy gwiazdy katalogu leżą na detekcjach.

Wejściem są detekcje oraz listy kandydatów. Gdy podane jest niebo do 6,5
wielkości, trójkąt jest parą indeksów z listy figury i jednym jasnym punktem
spoza tej listy. Ogniskowa jest szukana z boków tej trójki, a poza zostaje
dopiero wtedy, gdy gwiazdy pola pokryją detekcje. Pusta macierz w pliku
nie jest wtedy odmową.

Bez nieba zostaje dawna droga: trzy indeksy listy, skala ogniskowej z pliku
i połowa wierzchołków katalogu w kadrze. Tej drogi używają testy małego
katalogu, który nie ma gwiazd pola.

Jedna przyjęta rotacja, albo kilka rotacji odległych o co najwyżej jeden
stopień, zamraża pozę. Potem tą samą macierzą rysowana jest każda gwiazda
katalogu w kadrze. Dwie przyjęte rotacje dalej niż jeden stopień dają pustą
nakładkę.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from dopasowanie_kadru.geometria import (
    pixel_inside,
    project_directions,
    rays_from_pixels,
    scale_camera,
)
from dopasowanie_kadru.indeks import (
    FigureIndex,
    build_indexes,
    query_absolute_sides,
    query_triangle,
)
from dopasowanie_kadru.katalog import Catalog, Figure, Star, VisibleSky
from dopasowanie_kadru.obrot import rotation_angle, wahba
from dopasowanie_kadru.odczyt import Detection, Frame, Pool, read_frame, read_pool
from dopasowanie_kadru.pole import (
    angle_grid,
    assess_field,
    bright_detection_indices,
    rank_assignments,
    search_focal,
    shortlist_thirds,
)
from dopasowanie_kadru.progi import (
    BRIGHT_FRACTION,
    BRIGHT_LIMIT,
    FIELD_COARSE_SIDE,
    FIELD_GRID_QUERY,
    FIELD_MAX_DEG,
    FIELD_MIN_DEG,
    FOCAL_NEAR,
    FOCAL_SCALES,
    FOCAL_WIDE,
    FRAME_MATCH_FRACTION,
    INLIER_RADIUS,
    MINIMUM_DETECTIONS,
    REFUSAL_CONFLICT,
    REFUSAL_NO_CAMERA,
    REFUSAL_NO_POSE,
    REFUSAL_NO_TRIANGLE,
    REFUSAL_TOO_FEW,
    ROTATION_TOLERANCE,
    SEED_HITS,
    SIDE_ORDER_LIMIT,
    SEED_OUTSIDE,
    SHORT_FIGURE_LIMIT,
)


@dataclass(frozen=True)
class OverlayPoint:
    """Jeden wierzchołek narysowanej figury.

    `hip` jest numerem katalogu Hipparcosa. `inferred` jest prawdą, gdy
    piksel pochodzi z rzutowania, a nie ze środka detekcji.
    """

    x: float
    y: float
    hip: int
    inferred: bool


@dataclass(frozen=True)
class OverlayFigure:
    """Jedna figura nakładki.

    `name` jest nazwą do podpisu i nie wchodzi do pliku nakładki.
    `segments` to pary indeksów listy `points`.
    """

    identifier: str
    name: str
    points: tuple[OverlayPoint, ...]
    segments: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Overlay:
    """Wynik dopasowania jednego kadru.

    Pusty `refusal` znaczy, że poza została zamrożona. Niepusty znaczy,
    że lista figur jest pusta. `detections` zostają także przy odmowie.
    """

    refusal: str
    width: int
    height: int
    figures: tuple[OverlayFigure, ...]
    detections: tuple[Detection, ...]
    rotation: np.ndarray | None = None
    camera: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class _Hypothesis:
    """Jedna rotacja, która przeszła próg figury i połowę katalogu w kadrze."""

    identifier: str
    rotation: np.ndarray
    pairs: tuple[tuple[int, int, float], ...]


@dataclass(frozen=True)
class _Placed:
    """Piksel jednego numeru katalogu po zamrożeniu pozy."""

    x: float
    y: float
    hip: int
    inferred: bool
    detection: int | None


@dataclass(frozen=True)
class _Pose:
    """Zamrożona poza: jedna macierz i ogniskowa, przy której połowa kadru siadła."""

    rotation: np.ndarray
    camera: tuple[float, float, float, float]
    seeds: frozenset[str]


_CONFLICT = "conflict"


def match_frame(
    detections_text: str,
    pool_text: str,
    catalog: Catalog,
    sky: VisibleSky | None = None,
) -> Overlay:
    """Ustala jedną rotację kadru i zwraca figury do narysowania.

    Gdy `sky` jest podane, pusta macierz nie kończy się odmową. Trójka
    jest parą z listy i punktem spoza niej, ogniskowa wychodzi z boków,
    a pozę zamykają gwiazdy pola. Bez `sky` najpierw są odmowy pliku list,
    zbyt małej liczby punktów, pustej kamery i braku trójki. Potem szukanie
    idzie przy ogniskowej z pliku. Gdy nic nie przeszło, ta sama próba jest
    powtarzana dla skal 0,95 i 1,05, a gdy i one nie dadzą pozy, dla skal
    0,9 i 1,1. Konflikt dwóch rotacji dalej niż jeden stopień nie jest
    łagodzony kolejną skalą.
    """

    frame = read_frame(detections_text)
    pool = read_pool(pool_text)
    _bind(pool, catalog, len(frame.points))
    if sky is not None:
        return _match_field(frame, pool, catalog, sky)
    if pool.refusal:
        return _empty(pool.refusal, frame)
    if len(frame.points) < MINIMUM_DETECTIONS:
        return _empty(REFUSAL_TOO_FEW, frame)
    if frame.camera is None:
        return _empty(REFUSAL_NO_CAMERA, frame)
    admitted = _admitted(pool)
    if not any(len(indices) >= 3 for indices in admitted.values()):
        return _empty(REFUSAL_NO_TRIANGLE, frame)

    indexes = build_indexes(catalog)
    bright = _brightest_mask(frame)
    nominal = _search_scale(frame, admitted, catalog, indexes, bright, FOCAL_SCALES[0])
    if nominal is _CONFLICT:
        return _empty(REFUSAL_CONFLICT, frame)
    if isinstance(nominal, _Pose):
        return _draw(nominal, frame, catalog)
    near = _search_pair(frame, admitted, catalog, indexes, bright, FOCAL_NEAR)
    if near is _CONFLICT:
        return _empty(REFUSAL_CONFLICT, frame)
    if isinstance(near, _Pose):
        return _draw(near, frame, catalog)
    wide = _search_pair(frame, admitted, catalog, indexes, bright, FOCAL_WIDE)
    if wide is _CONFLICT:
        return _empty(REFUSAL_CONFLICT, frame)
    if not isinstance(wide, _Pose):
        return _empty(REFUSAL_NO_POSE, frame)
    return _draw(wide, frame, catalog)


def _bind(pool: Pool, catalog: Catalog, detection_count: int) -> None:
    """Sprawdza, że listy da się położyć na tej detekcji i na tym katalogu."""

    for entry in pool.figures:
        if entry.identifier not in catalog.by_identifier:
            raise ValueError(f"Nieznana figura w pliku list: {entry.identifier}.")
        for index in entry.indices:
            if index >= detection_count:
                raise ValueError(
                    f"{entry.identifier}: indeks {index} leży poza listą detekcji."
                )


def _admitted(pool: Pool) -> dict[str, tuple[int, ...]]:
    """Zwraca unikalne indeksy wpuszczonych figur, posortowane rosnąco."""

    admitted: dict[str, tuple[int, ...]] = {}
    for entry in pool.figures:
        if not entry.admitted:
            continue
        admitted[entry.identifier] = tuple(sorted(set(entry.indices)))
    return admitted


def solve_known_triangle(
    frame: Frame,
    detection_indices: tuple[int, int, int],
    directions: np.ndarray,
    seed_hips: tuple[int, ...],
    catalog: Catalog,
    sky: VisibleSky,
) -> Overlay:
    """Zamyka pozę z podanej trójki, bez listy kandydatów i bez macierzy pliku.

    `detection_indices` to trzy wiersze detekcji. Wiersze `directions` są
    ich kierunkami katalogu, w tej samej kolejności. Ogniskowa jest tą
    skalą z przedziału 10°–78°, przy której suma różnic trzech boków jest
    najmniejsza. `seed_hips` nie wchodzą do licznika gwiazd pola. Poza
    zostaje, gdy gwiazdy jaśniejsze niż 6,5 wielkości pokryją detekcje
    w oknie sześciu pikseli i będą rozrzucone po kadrze. Inaczej odmowa
    to `brak_pozy`. Jedna przyjęta poza rysuje wszystkie figury.
    """

    if len(frame.points) < MINIMUM_DETECTIONS:
        return _empty(REFUSAL_TOO_FEW, frame)
    for index in detection_indices:
        if index < 0 or index >= len(frame.points):
            raise ValueError(f"Indeks {index} leży poza listą detekcji.")
    rows = np.asarray(directions, dtype=np.float64)
    if rows.shape != (3, 3):
        raise ValueError("Trójka ma mieć trzy kierunki.")
    xs = [frame.points[index].x for index in detection_indices]
    ys = [frame.points[index].y for index in detection_indices]
    fit = search_focal(xs, ys, rows, frame.width, frame.height)
    if fit is None:
        return _empty(REFUSAL_NO_POSE, frame)
    report = assess_field(frame, fit.rotation, fit.camera, sky, seed_hips)
    if not report.accepted:
        return _empty(REFUSAL_NO_POSE, frame)
    pose = _Pose(rotation=fit.rotation, camera=fit.camera, seeds=frozenset())
    return _draw(pose, frame, catalog)


def _match_field(frame: Frame, pool: Pool, catalog: Catalog, sky: VisibleSky) -> Overlay:
    """Szuka pozy z par listy i punktu spoza niej, przy niebie do 6,5 wielkości.

    Pusta macierz nie jest odmową. Dla każdej wpuszczonej figury brane są
    pary indeksów jej listy i jasne detekcje, których na liście nie ma.
    Kształt jest sprawdzany bokami trójkątów tej figury. Zostaje skala o
    najmniejszej reszcie trzech boków, nie większej niż dwadzieścia minut.
    Pozę zamykają gwiazdy pola. Dwie pozy dalej niż jeden stopień dają
    `konflikt_rotacji`.
    """

    if pool.refusal:
        return _empty(pool.refusal, frame)
    if len(frame.points) < MINIMUM_DETECTIONS:
        return _empty(REFUSAL_TOO_FEW, frame)
    admitted = _admitted(pool)
    if not any(len(indices) >= 2 for indices in admitted.values()):
        return _empty(REFUSAL_NO_TRIANGLE, frame)
    indexes = build_indexes(catalog)
    bright = bright_detection_indices(frame)
    fields = np.geomspace(FIELD_MIN_DEG, FIELD_MAX_DEG, FIELD_GRID_QUERY)
    used: list[int] = []
    seen: set[int] = set()
    for point in list(bright) + [item for indices in admitted.values() for item in indices]:
        if point in seen or point < 0 or point >= len(frame.points):
            continue
        seen.add(point)
        used.append(point)
    slot = {point: index for index, point in enumerate(used)}
    grid = angle_grid(
        [frame.points[point].x for point in used],
        [frame.points[point].y for point in used],
        frame.width,
        frame.height,
        fields,
    )
    found: list[_Pose] = []
    saw_shape = False
    for identifier, indices in admitted.items():
        if len(indices) < 2:
            continue
        index = indexes[identifier]
        if not index.triangles:
            continue
        outside = [point for point in bright if point not in set(indices) and point in slot]
        if not outside:
            continue
        pair_points = [
            (first, second)
            for first, second in combinations(indices, 2)
            if first in slot and second in slot
        ]
        if not pair_points:
            continue
        sides = np.stack([item.sides for item in index.triangles])
        chosen = shortlist_thirds(
            grid,
            [(slot[first], slot[second]) for first, second in pair_points],
            [slot[point] for point in outside],
            sides,
        )
        for pair_number, outside_number, triangle_index in chosen:
            first, second = pair_points[pair_number]
            triple = (first, second, outside[outside_number])
            matched, pose = _pose_from_catalog_triangle(
                frame,
                triple,
                index.triangles[triangle_index],
                sky,
            )
            if matched:
                saw_shape = True
            if pose is not None:
                found.append(pose)
    if not found:
        return _empty(REFUSAL_NO_POSE if saw_shape else REFUSAL_NO_TRIANGLE, frame)
    agreed = _agree(found)
    if agreed is _CONFLICT:
        return _empty(REFUSAL_CONFLICT, frame)
    return _draw(agreed, frame, catalog)


def _pose_from_catalog_triangle(frame, triple, triangle, sky: VisibleSky):
    """Doprecyzowuje skalę jednej trójki katalogu i oddaje pozę, gdy pole ją przyjmie.

    Przypisania idą od najmniejszej różnicy boków na siatce. Do pełnego
    szukania ogniskowej wchodzi tylko przypisanie w luzie czterdziestu minut.
    Pierwsza wartość wyniku mówi, że któreś z nich zmieściło boki w dwudziestu
    minutach. Druga jest pozą, gdy gwiazdy pola tę skalę jeszcze przyjmą.
    Zostaje pierwsze takie przypisanie. Pusta poza przy prawdziwej pierwszej
    wartości znaczy, że kształt siadł, a pole nie.
    """

    xs = [frame.points[point].x for point in triple]
    ys = [frame.points[point].y for point in triple]
    ranked = rank_assignments(xs, ys, triangle.directions, frame.width, frame.height)
    if not ranked or ranked[0][0] > FIELD_COARSE_SIDE:
        return False, None
    floor = ranked[0][0]
    matched = False
    for residual, perm in ranked:
        if residual > FIELD_COARSE_SIDE or residual > floor + SIDE_ORDER_LIMIT:
            break
        ordered = triangle.directions[list(perm)]
        fit = search_focal(xs, ys, ordered, frame.width, frame.height)
        if fit is None:
            continue
        matched = True
        hips = tuple(int(triangle.hips[position]) for position in perm)
        report = assess_field(frame, fit.rotation, fit.camera, sky, hips)
        if report.accepted:
            pose = _Pose(rotation=fit.rotation, camera=fit.camera, seeds=frozenset())
            return True, pose
    return matched, None


def _agree(poses: list[_Pose]):
    """Zostawia jedną pozę albo znacznik konfliktu, gdy obroty rozchodzą się o stopień.

    Pozy w zasięgu jednego stopnia nie są uśredniane. Zostaje pierwsza.
    Dwie pozy dalej od siebie dają konflikt, tak jak na dawnej drodze.
    """

    for earlier, later in combinations(range(len(poses)), 2):
        gap = rotation_angle(poses[earlier].rotation, poses[later].rotation)
        if gap > ROTATION_TOLERANCE:
            return _CONFLICT
    return poses[0]


def _search_pair(
    frame: Frame,
    admitted: dict[str, tuple[int, ...]],
    catalog: Catalog,
    indexes: dict[str, FigureIndex],
    bright: np.ndarray,
    scales: tuple[float, float],
):
    """Szuka pozy na dwóch skalach i zostawia pierwszą, gdy leżą blisko.

    Konflikt wewnątrz jednej skali jest od razu konfliktem kadru. Dwie
    pozy dalej niż jeden stopień też są konfliktem. Dwie pozy nie dalej
    niż jeden stopień nie są uśredniane: zostaje wcześniejsza skala.
    """

    low = _search_scale(frame, admitted, catalog, indexes, bright, scales[0])
    if low is _CONFLICT:
        return _CONFLICT
    high = _search_scale(frame, admitted, catalog, indexes, bright, scales[1])
    if high is _CONFLICT:
        return _CONFLICT
    if isinstance(low, _Pose) and isinstance(high, _Pose):
        if rotation_angle(low.rotation, high.rotation) > ROTATION_TOLERANCE:
            return _CONFLICT
        return low
    if isinstance(low, _Pose):
        return low
    if isinstance(high, _Pose):
        return high
    return None


def _search_scale(
    frame: Frame,
    admitted: dict[str, tuple[int, ...]],
    catalog: Catalog,
    indexes: dict[str, FigureIndex],
    bright: np.ndarray,
    scale: float,
):
    """Szuka hipotez przy jednej skali ogniskowej.

    Zwraca pozę, znacznik konfliktu albo pusty wynik. Pusty wynik nie jest
    jeszcze odmową kadru.
    """

    assert frame.camera is not None
    camera = scale_camera(frame.camera, scale)
    rays = rays_from_pixels(
        [point.x for point in frame.points],
        [point.y for point in frame.points],
        camera,
    )
    hypotheses = _collect(frame, admitted, catalog, indexes, bright, camera, rays)
    pose = _resolve(hypotheses, camera, rays, catalog)
    if pose is _CONFLICT or pose is None:
        return pose
    if not _frame_matches(pose.rotation, camera, frame, rays, catalog):
        return None
    return pose


def _collect(
    frame: Frame,
    admitted: dict[str, tuple[int, ...]],
    catalog: Catalog,
    indexes: dict[str, FigureIndex],
    bright: np.ndarray,
    camera: tuple[float, float, float, float],
    rays: np.ndarray,
) -> list[_Hypothesis]:
    """Zbiera hipotezy, które przeszły próg figury i połowę katalogu w kadrze.

    Ta sama trójka jest pytana o stosunki boków i o długości boków. To
    samo przypisanie wierzchołków nie jest liczone drugi raz. Punkt spoza
    listy nie wchodzi do trójki, ale może być trafieniem.
    """

    found: list[_Hypothesis] = []
    for figure in catalog.figures:
        indices = admitted.get(figure.identifier)
        if indices is None or len(indices) < 3:
            continue
        index = indexes[figure.identifier]
        for first, second, third in combinations(indices, 3):
            photo = rays[[first, second, third]]
            seen: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
            matches = []
            for triangle, perm in (
                *query_triangle(index, photo),
                *query_absolute_sides(index, photo),
            ):
                key = (triangle.hips, perm)
                if key in seen:
                    continue
                seen.add(key)
                matches.append((triangle, perm))
            for triangle, perm in matches:
                ordered_directions = triangle.directions[list(perm)]
                ordered_hips = tuple(triangle.hips[position] for position in perm)
                first_rotation = wahba(ordered_directions, photo)
                if first_rotation is None:
                    continue
                first_pairs = _match_figure(figure, first_rotation, rays)
                if len(first_pairs) < 3:
                    continue
                second_rotation = wahba(
                    np.stack([catalog.directions[hip] for hip, _det, _angle in first_pairs]),
                    rays[[det for _hip, det, _angle in first_pairs]],
                )
                if second_rotation is None:
                    continue
                second_pairs = _match_figure(figure, second_rotation, rays)
                if not _figure_ready(
                    figure,
                    second_pairs,
                    ordered_hips,
                    second_rotation,
                    camera,
                    frame,
                    bright,
                ):
                    continue
                if not _frame_matches(second_rotation, camera, frame, rays, catalog):
                    continue
                found.append(
                    _Hypothesis(
                        identifier=figure.identifier,
                        rotation=second_rotation,
                        pairs=tuple(second_pairs),
                    )
                )
    return found


def _figure_ready(
    figure: Figure,
    pairs: list[tuple[int, int, float]],
    seed_hips: tuple[int, int, int],
    rotation: np.ndarray,
    camera: tuple[float, float, float, float],
    frame: Frame,
    bright: np.ndarray,
) -> bool:
    """Mówi, czy figura przy tej rotacji ma dość własnych trafień.

    Co najmniej pięć gwiazd w kadrze wymaga pięciu trafień i dwóch spoza
    trójki. Trzy albo cztery gwiazdy wymagają, żeby każda z nich była
    trafieniem. Nie wymaga się szóstej gwiazdy, której figura nie ma.
    Gwiazda jaśniejsza niż próg, jeśli leży w kadrze, musi paść na
    detekcję z najjaśniejszej dziesiątej części albo na saturację.
    """

    in_frame = _hips_in_frame(figure.stars, rotation, camera, frame)
    if len(in_frame) < 3:
        return False
    hit_hips = {hip for hip, _det, _angle in pairs}
    if len(in_frame) <= SHORT_FIGURE_LIMIT:
        if not all(hip in hit_hips for hip in in_frame):
            return False
    else:
        outside = sum(1 for hip, _det, _angle in pairs if hip not in seed_hips)
        if len(pairs) < SEED_HITS or outside < SEED_OUTSIDE:
            return False
    return _bright_pairs_pass(figure, pairs, rotation, camera, frame, bright)


def _hips_in_frame(
    stars: tuple[Star, ...],
    rotation: np.ndarray,
    camera: tuple[float, float, float, float],
    frame: Frame,
) -> list[int]:
    """Zwraca numery gwiazd, które ta rotacja kładzie w prostokącie kadru."""

    if not stars:
        return []
    directions = np.stack([star.direction for star in stars])
    x_values, y_values, in_front = project_directions(directions, rotation, camera)
    found: list[int] = []
    for index, star in enumerate(stars):
        if pixel_inside(
            float(x_values[index]),
            float(y_values[index]),
            bool(in_front[index]),
            frame.width,
            frame.height,
        ):
            found.append(star.hip)
    return found


def _bright_pairs_pass(
    figure: Figure,
    pairs: list[tuple[int, int, float]],
    rotation: np.ndarray,
    camera: tuple[float, float, float, float],
    frame: Frame,
    bright: np.ndarray,
) -> bool:
    """Mówi, czy jasne gwiazdy figury w kadrze siedzą na jasnych detekcjach.

    Brak takiej gwiazdy niczego nie kasuje. Badane są co najwyżej dwie
    najjaśniejsze. Detekcja przechodzi, gdy jest w najjaśniejszej dziesiątej
    części albo ma bit saturacji.
    """

    bright_stars = [
        star
        for star in figure.stars
        if star.magnitude is not None and star.magnitude < BRIGHT_LIMIT
    ]
    if not bright_stars:
        return True
    in_frame = set(_hips_in_frame(tuple(bright_stars), rotation, camera, frame))
    sample = [star for star in bright_stars if star.hip in in_frame]
    sample.sort(key=lambda star: (star.magnitude if star.magnitude is not None else 0.0, star.hip))
    by_hip = {hip: detection for hip, detection, _angle in pairs}
    for star in sample[:2]:
        detection = by_hip.get(star.hip)
        if detection is None:
            return False
        point = frame.points[detection]
        if point.saturation == 1:
            continue
        if not bool(bright[detection]):
            return False
    return True


def _frame_matches(
    rotation: np.ndarray,
    camera: tuple[float, float, float, float],
    frame: Frame,
    rays: np.ndarray,
    catalog: Catalog,
) -> bool:
    """Mówi, czy co najmniej połowa katalogu w kadrze leży na detekcjach.

    Liczone są unikalne wierzchołki wszystkich figur, nie tylko figury,
    która dała trójkę. Połowa zostawia zapas na gwiazdy usunięte przy
    generowaniu kadru i na gwiazdy, których detektor telefonu nie zgłosił.
    Zero gwiazd katalogu w prostokącie nie jest połową.
    """

    stars = _unique_stars(catalog)
    if not stars:
        return False
    in_frame = _hips_in_frame(tuple(stars), rotation, camera, frame)
    if not in_frame:
        return False
    by_hip = {star.hip: star for star in stars}
    chosen = [by_hip[hip] for hip in in_frame]
    pairs = _match_directions(
        np.stack([star.direction for star in chosen]),
        rotation,
        rays,
        [star.hip for star in chosen],
    )
    return len(pairs) >= len(in_frame) * FRAME_MATCH_FRACTION


def _unique_stars(catalog: Catalog) -> list[Star]:
    """Zwraca każdy numer katalogu raz, w kolejności figur."""

    unique: list[Star] = []
    seen: set[int] = set()
    for figure in catalog.figures:
        for star in figure.stars:
            if star.hip in seen:
                continue
            seen.add(star.hip)
            unique.append(star)
    return unique


def _resolve(
    hypotheses: list[_Hypothesis],
    camera: tuple[float, float, float, float],
    rays: np.ndarray,
    catalog: Catalog,
):
    """Zamienia przyjęte hipotezy w jedną pozę albo w konflikt."""

    if not hypotheses:
        return None
    for earlier, later in combinations(range(len(hypotheses)), 2):
        gap = rotation_angle(hypotheses[earlier].rotation, hypotheses[later].rotation)
        if gap > ROTATION_TOLERANCE:
            return _CONFLICT
    rotation = _merge_rotation(hypotheses, rays, catalog)
    if rotation is None:
        rotation = hypotheses[0].rotation
    seeds = frozenset(item.identifier for item in hypotheses)
    return _Pose(rotation=rotation, camera=camera, seeds=seeds)


def _merge_rotation(
    hypotheses: list[_Hypothesis],
    rays: np.ndarray,
    catalog: Catalog,
) -> np.ndarray | None:
    """Liczy obrót na sumie par trafień bliskich hipotez."""

    candidates = [
        (angle, hip, detection)
        for item in hypotheses
        for hip, detection, angle in item.pairs
    ]
    candidates.sort()
    used_hips: set[int] = set()
    used_detections: set[int] = set()
    chosen: list[tuple[int, int]] = []
    for _angle, hip, detection in candidates:
        if hip in used_hips or detection in used_detections:
            continue
        used_hips.add(hip)
        used_detections.add(detection)
        chosen.append((hip, detection))
    if len(chosen) < 2:
        return None
    catalog_rows = np.stack([catalog.directions[hip] for hip, _detection in chosen])
    camera_rows = rays[[detection for _hip, detection in chosen]]
    return wahba(catalog_rows, camera_rows)


def _draw(pose: _Pose, frame: Frame, catalog: Catalog) -> Overlay:
    """Rzutuje wszystkie figury i oddaje każdą gwiazdę katalogu w kadrze."""

    rays = rays_from_pixels(
        [point.x for point in frame.points],
        [point.y for point in frame.points],
        pose.camera,
    )
    placement = _place_catalog(catalog, pose, frame, rays)
    figures: list[OverlayFigure] = []
    for figure in catalog.figures:
        drawn = _draw_figure(figure, placement)
        if drawn is not None:
            figures.append(drawn)
    return Overlay(
        refusal="",
        width=frame.width,
        height=frame.height,
        figures=tuple(figures),
        detections=frame.points,
        rotation=pose.rotation,
        camera=pose.camera,
    )


def _place_catalog(
    catalog: Catalog,
    pose: _Pose,
    frame: Frame,
    rays: np.ndarray,
) -> dict[int, _Placed]:
    """Przypisuje piksel każdemu numerowi katalogu, który leży w kadrze."""

    unique = _unique_stars(catalog)
    if not unique:
        return {}
    directions = np.stack([star.direction for star in unique])
    x_values, y_values, in_front = project_directions(directions, pose.rotation, pose.camera)
    inside: list[int] = []
    for index, _star in enumerate(unique):
        if pixel_inside(
            float(x_values[index]),
            float(y_values[index]),
            bool(in_front[index]),
            frame.width,
            frame.height,
        ):
            inside.append(index)
    if not inside:
        return {}
    subset = [unique[index] for index in inside]
    pairs = _match_directions(
        np.stack([star.direction for star in subset]),
        pose.rotation,
        rays,
        [star.hip for star in subset],
    )
    detection_of = {hip: detection for hip, detection, _angle in pairs}
    placed: dict[int, _Placed] = {}
    for index in inside:
        star = unique[index]
        detection = detection_of.get(star.hip)
        if detection is None:
            placed[star.hip] = _Placed(
                x=float(x_values[index]),
                y=float(y_values[index]),
                hip=star.hip,
                inferred=True,
                detection=None,
            )
            continue
        point = frame.points[detection]
        placed[star.hip] = _Placed(
            x=point.x,
            y=point.y,
            hip=star.hip,
            inferred=False,
            detection=detection,
        )
    return placed


def _draw_figure(figure: Figure, placement: dict[int, _Placed]) -> OverlayFigure | None:
    """Buduje jedną figurę nakładki albo zwraca pusty wynik, gdy jej nie ma w kadrze."""

    in_frame = [star for star in figure.stars if star.hip in placement]
    if not in_frame:
        return None
    points: list[OverlayPoint] = []
    index_of: dict[int, int] = {}
    for star in in_frame:
        if star.hip in index_of:
            continue
        index_of[star.hip] = len(points)
        placed = placement[star.hip]
        points.append(
            OverlayPoint(
                x=placed.x,
                y=placed.y,
                hip=placed.hip,
                inferred=placed.inferred,
            )
        )
    segments: list[tuple[int, int]] = []
    seen_segments: set[tuple[int, int]] = set()
    for polyline in figure.polylines:
        for start, end in zip(polyline, polyline[1:]):
            if start == end or start not in index_of or end not in index_of:
                continue
            segment = (index_of[start], index_of[end])
            if segment in seen_segments or (segment[1], segment[0]) in seen_segments:
                continue
            seen_segments.add(segment)
            segments.append(segment)
    return OverlayFigure(
        identifier=figure.identifier,
        name=figure.name,
        points=tuple(points),
        segments=tuple(segments),
    )


def _match_figure(
    figure: Figure,
    rotation: np.ndarray,
    rays: np.ndarray,
) -> list[tuple[int, int, float]]:
    """Przypisuje detekcje wierzchołkom jednej figury w oknie dwunastu minut."""

    if not figure.stars:
        return []
    directions = np.stack([star.direction for star in figure.stars])
    return _match_directions(
        directions,
        rotation,
        rays,
        [star.hip for star in figure.stars],
    )


def _match_directions(
    directions: np.ndarray,
    rotation: np.ndarray,
    rays: np.ndarray,
    hips: list[int],
) -> list[tuple[int, int, float]]:
    """Rozdaje detekcje kierunkom katalogu, po obrocie, bez powtórzeń."""

    if directions.size == 0 or rays.size == 0:
        return []
    rotated = np.asarray(directions, dtype=np.float64) @ np.asarray(rotation, dtype=np.float64).T
    dots = np.clip(rotated @ rays.T, -1.0, 1.0)
    angles = np.arccos(dots)
    stars, detections = np.where(angles <= INLIER_RADIUS)
    if stars.size == 0:
        return []
    flat = angles[stars, detections]
    order = np.lexsort((detections, stars, flat))
    used_stars: set[int] = set()
    used_detections: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for position in order:
        star = int(stars[position])
        detection = int(detections[position])
        if star in used_stars or detection in used_detections:
            continue
        used_stars.add(star)
        used_detections.add(detection)
        pairs.append((hips[star], detection, float(flat[position])))
    return pairs


def _brightest_mask(frame: Frame) -> np.ndarray:
    """Zwraca maskę detekcji z najjaśniejszej dziesiątej części według strumienia."""

    count = len(frame.points)
    mask = np.zeros(count, dtype=bool)
    if count == 0:
        return mask
    kept = max(1, int(np.ceil(count * BRIGHT_FRACTION)))
    fluxes = np.array([point.flux for point in frame.points], dtype=np.float64)
    order = np.argsort(-fluxes, kind="mergesort")
    cutoff = float(fluxes[order[kept - 1]])
    mask[fluxes >= cutoff] = True
    return mask


def _empty(refusal: str, frame: Frame) -> Overlay:
    """Składa pustą nakładkę z powodem odmowy i z prostokątem kadru."""

    return Overlay(
        refusal=refusal,
        width=frame.width,
        height=frame.height,
        figures=tuple(),
        detections=frame.points,
    )
