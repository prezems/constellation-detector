"""Ogniskowa z trójki i zamknięcie pozy gwiazdami pola.

Macierz z pliku punktów nie jest warunkiem startu. Z trzech pikseli i trzech
kierunków katalogu szukana jest jedna ogniskowa: siatka logarytmiczna pola
widzenia od 10° do 78°, ta sama co w generatorze. Środek kadru zostaje
środkiem obrazu. Zostaje skala o najmniejszej sumie różnic trzech boków.
Obrót jest obrotem Wahby już obecnym w pakiecie.

Poza zostaje, gdy gwiazdy jaśniejsze niż 6,5 wielkości, poza trzema
gwiazdami trójki, pokrywają detekcje w oknie sześciu pikseli i te trafienia
są rozrzucone po kadrze. Gwiazda, którą najsilniejsza beczka generatora
przesunęłaby o więcej niż to okno, nie wchodzi do licznika ani do mianownika.
"""

import math
from dataclasses import dataclass

import numpy as np

from dopasowanie_kadru.geometria import (
    edge_lengths,
    measure_triangle,
    project_directions,
    rays_from_pixels,
)
from dopasowanie_kadru.katalog import VisibleSky
from dopasowanie_kadru.obrot import wahba
from dopasowanie_kadru.odczyt import Frame
from dopasowanie_kadru.progi import (
    ABSOLUTE_SIDE_TOLERANCE,
    BRIGHT_POINT_LIMIT,
    wybrane_wiersze,
    FIELD_BARREL_K1,
    FIELD_CHANCE_MARGIN,
    FIELD_COARSE_SIDE,
    FIELD_GRID_COARSE,
    FIELD_GRID_FINE,
    FIELD_GRID_QUERY,
    FIELD_HIT_FRACTION,
    FIELD_MAX_DEG,
    FIELD_MIN_DEG,
    FIELD_MIN_HITS,
    FIELD_SPREAD_FRACTION,
    FIELD_WINDOW_PX,
)


Camera = tuple[float, float, float, float]


@dataclass(frozen=True)
class FocalFit:
    """Ogniskowa i obrót dopasowane do jednej trójki.

    `residual` jest największą różnicą boku, w radianach, przy tej skali.
    `field_deg` jest polem w poziomie, z którego wzięto ogniskową.
    """

    camera: Camera
    rotation: np.ndarray
    residual: float
    field_deg: float


@dataclass(frozen=True)
class FieldReport:
    """Wynik zamknięcia pozy gwiazdami spoza trójki.

    `eligible` to gwiazdy, które weszły do mianownika. `hits` to te z nich,
    które leżą w oknie detekcji. `required` jest progiem trafień policzonym
    z ułamka, z minimum i z przypadku. `spread` mówi, czy trafienia nie
    siedzą w jednej grupie.
    """

    eligible: int
    hits: int
    required: int
    spread: bool
    accepted: bool


def camera_for_field(width: int, height: int, field_deg: float) -> Camera:
    """Buduje macierz z pola w poziomie i ze środka obrazu.

    Ogniskowa w pikselach jest połową szerokości podzieloną przez tangens
    połowy pola. Tak samo liczy ją generator. Piksel jest kwadratowy, więc
    obie ogniskowe są równe. Środek jest połową szerokości i połową wysokości,
    nie liczbą z pliku zdjęcia.
    """

    half = math.radians(float(field_deg)) / 2.0
    fx = (float(width) / 2.0) / math.tan(half)
    return (fx, fx, float(width) / 2.0, float(height) / 2.0)


def bright_detection_indices(frame: Frame, limit: int = BRIGHT_POINT_LIMIT) -> tuple[int, ...]:
    """Zwraca numery wierszy najjaśniejszych detekcji, w kolejności pliku.

    To jest ta sama funkcja, która tnie graf do 80 punktów. Dzięki temu
    trzeci punkt trójki i węzeł sieci są tą samą gwiazdą. `limit` równy
    osiemdziesięciu jest liczbą nazwaną w triangulacji. Plik krótszy
    wchodzi w całości.
    """

    return wybrane_wiersze([point.flux for point in frame.points], limit)


def search_focal(
    x,
    y,
    directions: np.ndarray,
    width: int,
    height: int,
) -> FocalFit | None:
    """Szuka ogniskowej, przy której boki pikseli schodzą się z bokami katalogu.

    `x` i `y` to trzy piksele, w tej samej kolejności co wiersze `directions`.
    Najpierw siatka logarytmiczna 10°–78°, potem gęstsza siatka między
    sąsiadami najlepszego węzła. Cel jest sumą wartości bezwzględnych różnic
    trzech boków. Wynik odpada, gdy którykolwiek bok zostaje dalej niż
    dwadzieścia minut łuku, albo gdy trójkąt jest zbyt cienki do obrotu Wahby.
    Pusty wynik znaczy, że ta trójka nie wyznacza skali.
    """

    rows = np.asarray(directions, dtype=np.float64)
    if measure_triangle(rows) is None:
        return None
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    coarse = np.geomspace(FIELD_MIN_DEG, FIELD_MAX_DEG, FIELD_GRID_COARSE)
    best_index, best_sum = _best_on_grid(xs, ys, rows, width, height, coarse)
    if best_index == 0:
        low = float(coarse[0])
    else:
        low = float(coarse[best_index - 1])
    if best_index == len(coarse) - 1:
        high = float(coarse[-1])
    else:
        high = float(coarse[best_index + 1])
    fine = np.geomspace(low, high, FIELD_GRID_FINE)
    fine_index, _fine_sum = _best_on_grid(xs, ys, rows, width, height, fine)
    field = float(fine[fine_index])
    camera = camera_for_field(width, height, field)
    rays = rays_from_pixels(xs, ys, camera)
    residual = float(np.max(np.abs(edge_lengths(rays) - edge_lengths(rows))))
    if residual > ABSOLUTE_SIDE_TOLERANCE:
        return None
    rotation = wahba(rows, rays)
    if rotation is None:
        return None
    return FocalFit(camera=camera, rotation=rotation, residual=residual, field_deg=field)


def photo_sides(x, y, width: int, height: int, fields: np.ndarray) -> np.ndarray:
    """Zwraca boki trójki pikseli na każdej wartości pola, w kolejności wierzchołków.

    Wynik ma kształt liczba pól na trzy: krawędzie 0-1, 1-2 i 2-0. Bok jest
    kątem między promieniami, nie odległością w pikselach. Sortowanie, gdy
    potrzebne, robi wołający.
    """

    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    cx = float(width) / 2.0
    cy = float(height) / 2.0
    half = np.radians(np.asarray(fields, dtype=np.float64)) / 2.0
    fx = (float(width) / 2.0) / np.tan(half)
    vx = (xs[None, :] - cx) / fx[:, None]
    vy = (ys[None, :] - cy) / fx[:, None]
    vz = np.ones_like(vx)
    rays = np.stack((vx, vy, vz), axis=2)
    rays = rays / np.linalg.norm(rays, axis=2, keepdims=True)
    return np.stack(
        (
            _pair_angle(rays, 0, 1),
            _pair_angle(rays, 1, 2),
            _pair_angle(rays, 2, 0),
        ),
        axis=1,
    )


def angle_grid(x, y, width: int, height: int, fields: np.ndarray) -> np.ndarray:
    """Zwraca kąt między każdą parą pikseli na każdej wartości pola.

    Wynik ma kształt liczba pól na liczba punktów na liczba punktów. Jest to
    ten sam kąt co bok z `photo_sides`, policzony raz na kadr, żeby każda
    trójka nie składała promieni od nowa. Przekątna jest zerem. Pole jest
    tą samą siatką logarytmiczną co przy szukaniu ogniskowej.
    """

    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    count = int(xs.shape[0])
    if count == 0:
        return np.zeros((len(fields), 0, 0), dtype=np.float64)
    cx = float(width) / 2.0
    cy = float(height) / 2.0
    half = np.radians(np.asarray(fields, dtype=np.float64)) / 2.0
    fx = (float(width) / 2.0) / np.tan(half)
    vx = (xs[None, :] - cx) / fx[:, None]
    vy = (ys[None, :] - cy) / fx[:, None]
    rays = np.stack((vx, vy, np.ones_like(vx)), axis=2)
    rays = rays / np.linalg.norm(rays, axis=2, keepdims=True)
    dots = np.matmul(rays, np.swapaxes(rays, 1, 2))
    return np.arccos(np.clip(dots, -1.0, 1.0))


# Bok 0 łączy wierzchołki 0 i 1, bok 1 wierzchołki 1 i 2, bok 2 wierzchołki 2 i 0.
# Trzecia liczba pary to indeks boku od trzeciego wierzchołka do pierwszego końca,
# czwarta do drugiego końca.
_EDGE_TO_THIRD = (
    (0, 2, 1),
    (1, 0, 2),
    (2, 1, 0),
)


def shortlist_thirds(
    grid: np.ndarray,
    pairs: list[tuple[int, int]],
    outside: list[int],
    sides: np.ndarray,
    limit: int = 64,
) -> list[tuple[int, int, int]]:
    """Zostawia kilka trójek, których trzy boki schodzą się na jednym polu.

    `grid` jest kątem z `angle_grid`. `pairs` i `outside` są slotami tej
    tablicy. `sides` ma kształt liczba trójkątów na trzy, w kolejności
    boków 0-1, 1-2 i 2-0. Para z listy musi zejść się z jednym bokiem, a
    punkt spoza listy z dwoma pozostałymi, na tym samym polu i w dwudziestu
    minutach.     Zostaje co najwyżej `limit` trójek o najmniejszej różnicy
    najgorszego boku: para w wyniku to numer pary, numer punktu spoza listy
    i numer trójkąta. Sześćdziesiąt cztery, bo na kadrze Wilka ze zbioru
    odbioru prawdziwa trójka była pięćdziesiąta trzecia: ciaśniejsze
    dopasowanie boków potrafi dać obca trójka, a odrzuca ją dopiero test
    gwiazd pola. Pełne szukanie ogniskowej i ten test robi wołający.
    Pusta lista znaczy, że żaden punkt nie leży przy wierzchołku katalogu.
    """

    if not pairs or not outside or sides.size == 0:
        return []
    outside_index = np.asarray(outside, dtype=np.int64)
    best: dict[tuple[int, int, int], float] = {}
    for pair_number, (first, second) in enumerate(pairs):
        separation = grid[:, first, second]
        to_first = grid[:, first, outside_index]
        to_second = grid[:, second, outside_index]
        for edge, side_first, side_second in _EDGE_TO_THIRD:
            edge_gap = np.abs(separation[:, None] - sides[None, :, edge])
            fields = np.flatnonzero(np.any(edge_gap <= ABSOLUTE_SIDE_TOLERANCE, axis=1))
            if fields.size == 0:
                continue
            dist_first = sides[:, side_first]
            dist_second = sides[:, side_second]
            for field in fields:
                triangles = np.flatnonzero(edge_gap[field] <= ABSOLUTE_SIDE_TOLERANCE)
                if triangles.size == 0:
                    continue
                gap_first = np.abs(to_first[field][:, None] - dist_first[triangles][None, :])
                gap_second = np.abs(to_second[field][:, None] - dist_second[triangles][None, :])
                direct = np.maximum(gap_first, gap_second)
                swapped = np.maximum(
                    np.abs(to_first[field][:, None] - dist_second[triangles][None, :]),
                    np.abs(to_second[field][:, None] - dist_first[triangles][None, :]),
                )
                worst = np.maximum(np.minimum(direct, swapped), edge_gap[field, triangles][None, :])
                stars, which = np.nonzero(worst <= ABSOLUTE_SIDE_TOLERANCE)
                for star, column in zip(stars.tolist(), which.tolist()):
                    residual = float(worst[star, column])
                    key = (pair_number, star, int(triangles[column]))
                    previous = best.get(key)
                    if previous is None or residual < previous:
                        best[key] = residual
    ordered = sorted(best.items(), key=lambda item: item[1])[:limit]
    return [(pair_number, star, triangle) for (pair_number, star, triangle), _residual in ordered]


def coarse_thirds(
    grid: np.ndarray,
    first: int,
    second: int,
    thirds: list[int],
    catalog_sorted: np.ndarray,
) -> list[list[tuple[int, float]]]:
    """Dla jednej pary pikseli zostawia trzeci punkt i trójkąt katalogu.

    `grid` jest kątem z `angle_grid`. `first`, `second` i `thirds` są slotami
    tej tablicy, nie numerami wierszy detekcji. `catalog_sorted` ma boki
    trójkątów figury, już posortowane. Para, której bok na żadnym polu nie
    leży w czterdziestu minutach od żadnego boku katalogu, nie przegląda
    trzecich punktów: taki bok i tak psułby każdą trójkę. Dla reszty par
    wynik ma jeden wpis na trzeci punkt, co najwyżej cztery trójkąty o
    najmniejszej różnicy boków, i tylko te w tym luzie.
    """

    empty = [[] for _ in thirds]
    if not thirds or catalog_sorted.size == 0:
        return empty
    edges = np.unique(catalog_sorted)
    separation = grid[:, first, second]
    if float(np.min(np.abs(separation[:, None] - edges[None, :]))) > FIELD_COARSE_SIDE:
        return empty
    found: list[list[tuple[int, float]]] = []
    step = 16
    for start in range(0, len(thirds), step):
        chunk = thirds[start : start + step]
        to_first = grid[:, first, chunk]
        to_second = grid[:, second, chunk]
        pair = np.broadcast_to(separation[:, None], to_first.shape)
        photo = np.sort(np.stack((pair, to_first, to_second), axis=2), axis=2)
        diff = np.max(
            np.abs(photo[:, :, None, :] - catalog_sorted[None, None, :, :]),
            axis=3,
        )
        best = np.min(diff, axis=0)
        for row in best:
            order = np.argsort(row, kind="mergesort")
            picked: list[tuple[int, float]] = []
            for triangle_index in order:
                residual = float(row[int(triangle_index)])
                if residual > FIELD_COARSE_SIDE:
                    break
                picked.append((int(triangle_index), residual))
                if len(picked) == 4:
                    break
            found.append(picked)
    return found


def sorted_side_grid(x, y, width: int, height: int, fields: np.ndarray) -> np.ndarray:
    """Zwraca posortowane boki trójki pikseli na każdej wartości pola.

    Kolejność wierzchołków nie jest jeszcze przypisana. Dzięki temu da się
    odsiać trójkąt katalogu, zanim sprawdzone zostanie sześć permutacji.
    """

    return np.sort(photo_sides(x, y, width, height, fields), axis=1)


def rank_assignments(x, y, directions: np.ndarray, width: int, height: int):
    """Ustawia sześć przypisań wierzchołków od najmniejszej różnicy boków.

    Różnica jest liczona na siatce logarytmicznej pola, bez doprecyzowania
    między węzłami. Para w wyniku to ta różnica w radianach i permutacja:
    pozycja permutacji mówi, który wiersz katalogu odpowiada kolejnemu
    pikselowi. Pusta lista znaczy, że kierunki nie tworzą trójkąta.
    """

    rows = np.asarray(directions, dtype=np.float64)
    fields = np.geomspace(FIELD_MIN_DEG, FIELD_MAX_DEG, FIELD_GRID_QUERY)
    photo = photo_sides(x, y, width, height, fields)
    ranked = []
    for perm in _PERMUTATIONS:
        ordered = rows[list(perm)]
        if measure_triangle(ordered) is None:
            continue
        catalog = edge_lengths(ordered)
        residual = float(np.min(np.max(np.abs(photo - catalog), axis=1)))
        ranked.append((residual, perm))
    ranked.sort(key=lambda item: item[0])
    return ranked


_PERMUTATIONS = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)


def coarse_catalog_hits(
    photo_sorted: np.ndarray,
    catalog_sorted: np.ndarray,
) -> list[tuple[int, float]]:
    """Zwraca trójkąty katalogu, które na siatce mieszczą się w luzie czterdziestu minut.

    `photo_sorted` ma kształt liczba pól na trzy, `catalog_sorted` liczba
    trójkątów na trzy. Luz jest szerszy niż dwadzieścia minut, bo węzeł siatki
    nie leży dokładnie w minimum. Para w wyniku to indeks trójkąta i najmniejsza
    różnica boku, od najmniejszej. Pusta lista znaczy, że nie ma kandydata
    do doprecyzowania.
    """

    if catalog_sorted.size == 0 or photo_sorted.size == 0:
        return []
    diff = np.max(
        np.abs(photo_sorted[:, None, :] - catalog_sorted[None, :, :]),
        axis=2,
    )
    best_field = np.argmin(diff, axis=0)
    best = diff[best_field, np.arange(diff.shape[1])]
    found: list[tuple[int, float]] = []
    for triangle_index in np.flatnonzero(best <= FIELD_COARSE_SIDE):
        found.append((int(triangle_index), float(best[int(triangle_index)])))
    found.sort(key=lambda item: item[1])
    return found


def assess_field(
    frame: Frame,
    rotation: np.ndarray,
    camera: Camera,
    sky: VisibleSky,
    seed_hips,
) -> FieldReport:
    """Liczy, czy gwiazdy pola do 6,5 wielkości siedzą na detekcjach.

    `sky` jest całym niebem jaśniejszym niż 6,5, nie tylko wierzchołkami figur.
    Trzy numery z `seed_hips` nie wchodzą do licznika. Gwiazda odpada z obu
    stron ułamka, gdy beczka o `k1` = −0,18 przesunęłaby jej piksel o więcej
    niż sześć pikseli: tyle wynosi okno, cztery razy szum centroidu 1,5 px.
    Trafienie jest unikalne: jedna detekcja obsadza co najwyżej jedną gwiazdę,
    bliższa para pierwsza. Próg jest większy z trzech liczb: czterech trafień,
    trzydziestu procent gwiazd w mianowniku oraz pięciokrotności trafień
    oczekiwanych przy równomiernym rozrzucie detekcji. Prostokąt trafień
    musi objąć co najmniej dziesiątą część szerokości i wysokości.
    """

    empty = FieldReport(eligible=0, hits=0, required=FIELD_MIN_HITS, spread=False, accepted=False)
    if sky.directions.size == 0 or not frame.points:
        return empty
    x_values, y_values, in_front = project_directions(sky.directions, rotation, camera)
    fx, fy, cx, cy = camera
    shift = _barrel_shift_px(x_values, y_values, fx, fy, cx, cy)
    inside = (
        in_front
        & (x_values >= 0.0)
        & (x_values < float(frame.width))
        & (y_values >= 0.0)
        & (y_values < float(frame.height))
    )
    seeded = _seed_mask(sky.hips, seed_hips)
    eligible = inside & (shift <= FIELD_WINDOW_PX) & ~seeded
    indices = np.flatnonzero(eligible)
    eligible_count = int(indices.size)
    if eligible_count == 0:
        return empty
    hit_x, hit_y = _match_window(
        x_values[indices],
        y_values[indices],
        frame,
    )
    hits = len(hit_x)
    chance = (
        eligible_count
        * len(frame.points)
        * math.pi
        * FIELD_WINDOW_PX
        * FIELD_WINDOW_PX
        / float(frame.width * frame.height)
    )
    required = max(
        FIELD_MIN_HITS,
        int(math.ceil(FIELD_HIT_FRACTION * eligible_count)),
        int(math.ceil(chance * FIELD_CHANCE_MARGIN)),
    )
    spread = _spread(hit_x, hit_y, frame.width, frame.height)
    accepted = hits >= required and spread and required <= eligible_count
    return FieldReport(
        eligible=eligible_count,
        hits=hits,
        required=required,
        spread=spread,
        accepted=accepted,
    )


def _best_on_grid(xs, ys, directions, width: int, height: int, fields: np.ndarray):
    """Zwraca indeks pola i sumę różnic boków dla najlepszego węzła siatki.

    Suma, nie największy bok, jest celem szukania. Największy bok jest
    progiem przyjęcia i liczy go wołający już po doprecyzowaniu.
    """

    catalog = edge_lengths(directions)
    best_index = 0
    best_sum = math.inf
    for index, field in enumerate(fields):
        camera = camera_for_field(width, height, float(field))
        residual = np.abs(edge_lengths(rays_from_pixels(xs, ys, camera)) - catalog)
        total = float(residual.sum())
        if total < best_sum:
            best_sum = total
            best_index = int(index)
    return best_index, best_sum


def _pair_angle(rays: np.ndarray, first: int, second: int) -> np.ndarray:
    """Zwraca kąt między dwoma wierzchołkami dla każdego wiersza siatki."""

    dots = np.sum(rays[:, first, :] * rays[:, second, :], axis=1)
    return np.arccos(np.clip(dots, -1.0, 1.0))


def _barrel_shift_px(x, y, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Liczy, o ile pikseli beczka o k1 = −0,18 ruszyłaby punkt otworkowy.

    Na współrzędnych znormalizowanych promień `r` przechodzi w
    `r * (1 + k1 * r²)`. Przesunięcie promienia jest `|k1| * r³`.
    Przy równych ogniskowych piksel jest tym przesunięciem razy ogniskowa.
    Tu ogniskowe są równe, bo skala szukana jest jedna. Składowa liczona
    z ogniskowej poziomej jest tą samą liczbą.
    """

    xn = (np.asarray(x, dtype=np.float64) - float(cx)) / float(fx)
    yn = (np.asarray(y, dtype=np.float64) - float(cy)) / float(fy)
    radius = np.sqrt(xn * xn + yn * yn)
    return abs(FIELD_BARREL_K1) * radius ** 3 * float(fx)


def _seed_mask(hips: np.ndarray, seed_hips) -> np.ndarray:
    """Zwraca maskę wierszy nieba, których numer jest w trójce ziarna."""

    seeds = np.asarray(list(seed_hips), dtype=np.int64)
    if seeds.size == 0:
        return np.zeros(len(hips), dtype=bool)
    return np.isin(hips, seeds)


def _match_window(star_x, star_y, frame: Frame) -> tuple[list[float], list[float]]:
    """Rozdaje detekcje gwiazdom w oknie sześciu pikseli, bez powtórzeń.

    Zwraca piksele gwiazd, które dostały detekcję. Kolejność par jest od
    najbliższej. Jedna detekcja nie pokrywa dwóch gwiazd. Gwiazdy idą
    paczkami, żeby iloczyn liczby gwiazd i liczby detekcji nie trzymał
    jednej wielkiej tablicy.
    """

    det_x = np.array([point.x for point in frame.points], dtype=np.float64)
    det_y = np.array([point.y for point in frame.points], dtype=np.float64)
    limit = FIELD_WINDOW_PX * FIELD_WINDOW_PX
    pairs: list[tuple[float, int, int]] = []
    step = 400
    for start in range(0, len(star_x), step):
        sx = star_x[start : start + step]
        sy = star_y[start : start + step]
        dx = det_x[None, :] - sx[:, None]
        dy = det_y[None, :] - sy[:, None]
        dist = dx * dx + dy * dy
        stars, detections = np.where(dist <= limit)
        for star, detection in zip(stars.tolist(), detections.tolist()):
            pairs.append((float(dist[star, detection]), start + star, detection))
    pairs.sort()
    used_stars: set[int] = set()
    used_detections: set[int] = set()
    hit_x: list[float] = []
    hit_y: list[float] = []
    for _distance, star, detection in pairs:
        if star in used_stars or detection in used_detections:
            continue
        used_stars.add(star)
        used_detections.add(detection)
        hit_x.append(float(star_x[star]))
        hit_y.append(float(star_y[star]))
    return hit_x, hit_y


def _spread(hit_x: list[float], hit_y: list[float], width: int, height: int) -> bool:
    """Mówi, czy prostokąt trafień obejmuje dziesiątą część kadru w obie strony."""

    if len(hit_x) < 2:
        return False
    span_x = max(hit_x) - min(hit_x)
    span_y = max(hit_y) - min(hit_y)
    return (
        span_x >= FIELD_SPREAD_FRACTION * float(width)
        and span_y >= FIELD_SPREAD_FRACTION * float(height)
    )
