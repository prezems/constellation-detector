"""Nakładka figur, które mają te same relacje punktów co katalog.

Lista modelu B podaje, które detekcje w ogóle próbować i w jakiej kolejności.
Nie rysuje figury. Rysunek powstaje dopiero wtedy, gdy trójkąt tych detekcji
ma te same stosunki boków, te same długości boków i ten sam znak orientacji
co trójkąt katalogu. Okno stosunku to cztery minuty łuku przez najdłuższy bok,
okno długości to dwadzieścia minut łuku na każdym boku. Odbicie lustrzane
odpada, bo ma przeciwny znak orientacji.

Ogniskowa zapisana w pliku punktów myli się do pięciu procent. Dla trójki,
która kształtem siada przy tej ogniskowej w szerszym oknie stosunków, szukana
jest skala od 0,94 do 1,06. Zostaje skala o najmniejszej reszcie trzech boków,
na której każdy bok mieści się w dwudziestu minutach i stosunki mieszczą się
w czterech minutach. Jedna skala obowiązuje cały kadr. Wygrywa ta, przy której
figury z co najmniej czterema własnymi trafieniami mają łącznie najwięcej
gwiazd pola. Trójka o trzech trafieniach skali nie wybiera. Gdy żadna figura
nie ma czterech trafień, skala zostaje jeden.

Przy wybranej skali zwycięża trójka o największej liczbie gwiazd tej figury
w dwunastu minutach od detekcji. Remis rozstrzyga mniejszy błąd boków, potem
większa suma ocen sieci. Ocena sieci nie jest pierwszym kluczem. Próg
„trzy punkty powyżej 0,5” tu nie wchodzi: punkt z oceną 0,2 zostaje w trójce,
gdy boki siadają i ta trójka tłumaczy resztę figury.

Po zebraniu trafień obrót Wahby jest liczony drugi raz na tych parach,
a trafienia są zbierane jeszcze raz w tym samym oknie dwunastu minut.
Trzeciego przejścia nie ma. Gwiazda bez detekcji w tym oknie, leżąca
w prostokącie, jest wnioskowana.

Figura jest rysowana, gdy co najmniej połowa jej wierzchołków leżących
w prostokącie siedzi na detekcji. Dokładnie trzy trafienia nie rysują figury,
gdy poza nie ma potwierdzenia: gwiazd pola jest mniej niż cztery i żadna
inna figura tej pozy nie ma co najmniej czterech trafień. Wnioskowana gwiazda
zostaje, gdy reszta figury już siedzi na detekcjach.

Jedna poza kadru jest tą, przy której najwięcej gwiazd katalogu do 6,5
wielkości, poza wierzchołkami trójki, wpada w dwanaście minut od detekcji.
Figura jest rysowana, gdy jej obrót leży nie dalej niż jeden stopień od
tej pozy. Dwie pozy o tej samej, najwyższej liczbie i dalsze od siebie niż
jeden stopień dają pustą nakładkę.

Figura o dwóch gwiazdach ma jeden odstęp, a ten sam odstęp ma wiele par.
Trzecia gwiazda jest brana z katalogu, spoza tych dwóch, i tylko sprawdza
trójkę. Na łamaną nie wchodzi.
"""

import csv
import math
import sys
from dataclasses import dataclass, replace
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

_MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(_MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(_MODULE_ROOT))

from zrodla import dolacz_zrodla

dolacz_zrodla()

from dopasowanie_kadru.geometria import (
    angle_between,
    edge_lengths,
    measure_triangle,
    orientation_sign,
    pixel_inside,
    project_directions,
    rays_from_pixels,
    scale_camera,
)
from dopasowanie_kadru.indeks import (
    _orders_agree,
    build_indexes,
    query_absolute_sides,
    query_triangle,
)
from dopasowanie_kadru.katalog import (
    VISIBLE_LIMIT,
    Catalog,
    Figure,
    Star,
    direction_from_equator,
    load_catalog,
    load_visible_sky,
)
from dopasowanie_kadru.obrot import rotation_angle, wahba
from dopasowanie_kadru.progi import (
    ABSOLUTE_SIDE_TOLERANCE,
    INLIER_RADIUS,
    RATIO_TOLERANCE,
    ROTATION_TOLERANCE,
)
from dopasowanie_kadru.sciezki import default_figures_path, default_star_catalog_path
from triangulacja import read_model_a


# Piętnaście stopni. Boki dwugwiazdkowych figur zachodnich mają od około
# trzech do ośmiu stopni. Gwiazda dalej niż piętnaście stopni od obu końców
# nie leży przy parze. Artykułowy piąty punkt szablonu brał około dwudziestu
# czterech stopni; tu trzecia gwiazda jest tylko sprawdzianem pary, więc
# okno jest węższe.
CONTEXT_RADIUS = math.radians(15.0)

# Osiem najjaśniejszych sąsiadów, którzy dają trójkąt o kącie co najmniej
# jeden stopień. Generator usuwa dwadzieścia procent gwiazd, więc sam
# najjaśniejszy sąsiad bywa nieobecny. Bierzemy kolejnych, a rysujemy parę
# po pierwszym, którego boki siadają. Reszta sprawdzianów nie wchodzi w kreskę.
CONTEXT_COUNT = 8

# Generator zapisuje ogniskową z błędem do pięciu procent. Mnożnik 0,94
# ściąga ogniskową zawyżoną o sześć procent, 1,06 podnosi zaniżoną o sześć.
# Siatka zgrubna idzie co pół procenta. Przy skali, która mieści boki,
# dokładne szukanie idzie co 0,1 procenta, bo próg kolejności boków to
# dwie minuty łuku i grubszy krok potrafi tę kolejność odwrócić.
_FOCAL_SCALES = tuple(round(step / 1000.0, 5) for step in range(940, 1061, 5))
_SCALE_VECTOR = np.asarray(_FOCAL_SCALES, dtype=np.float64)
_LOOSE_SIDE_ORDER = math.radians(2.0)

# Przy ogniskowej z pliku duży trójkąt zmienia stosunki boków, zanim długości
# wyjdą poza dwadzieścia minut. To okno tylko zbiera kandydatów. Przyjęcie
# i tak wymaga ścisłych czterech minut i dwudziestu minut na wybranej skali.
RATIO_CANDIDATE_FACTOR = 2.5

# Połowa wierzchołków w kadrze ma siedzieć na detekcji. Trzy trafienia bez
# gwiazd pola i bez sąsiedniej figury o czterech trafieniach nie są pozą.
HIT_FRACTION = 0.5
LONE_TRIANGLE_HITS = 3
POSE_CONFIRM_HITS = 4
POSE_CONFIRM_FIELD = 4

_PREPARED = None


@dataclass(frozen=True)
class _Check:
    """Jedna gwiazda katalogu dokładana do pary wyłącznie jako sprawdzian.

    `index` niesie trójkąt pary i tej gwiazdy, zmierzony tak samo jak
    trójkąty figur o trzech i więcej wierzchołkach. Gwiazda nie jest
    wierzchołkiem rysowanej łamanej.
    """

    star: Star
    index: object


@dataclass(frozen=True)
class _Prepared:
    """Katalog, indeksy trójkątów, sprawdziany par i jasne niebo, raz na proces."""

    catalog: Catalog
    indexes: dict
    checks: dict[str, tuple[_Check, ...]]
    sky: object


@dataclass(frozen=True)
class _Seed:
    """Jedna trójka detekcji, która przeszła i stosunki, i długości boków.

    `mapping` wiąże numer Hipparcosa z numerem wiersza detekcji. `hits`
    jest liczbą gwiazd tej figury w dwunastu minutach od detekcji i jest
    pierwszym kluczem wyboru. `error` jest największą różnicą odpowiadających
    sobie boków, w radianach. `score` jest sumą ocen sieci i rozstrzyga
    dopiero remis liczby trafień i remis błędu boków.
    """

    mapping: tuple[tuple[int, int], ...]
    rotation: np.ndarray
    score: float
    error: float
    hits: int


def dopasuj_nakladke(punkty_text: str, result) -> list[dict]:
    """Zwraca figury, których punkty mają relacje zgodne z katalogiem.

    `punkty_text` jest plikiem detekcji `model_a 1`. `result` jest wynikiem
    rozpoznawania: po jednej liście punktów na figurę. Lista może nieść
    oceny poniżej 0,5. Pusta macierz kamery daje pustą nakładkę, bo bez
    ogniskowej bok na zdjęciu nie jest kątem. Odmowa grafu też daje pustą
    nakładkę: sieć wtedy nie oddała list, a sama geometria detekcji nie
    zastępuje tej listy. Kod powodu pustki zwraca `dopasuj_z_kodem`.
    """

    figures, _code = dopasuj_z_kodem(punkty_text, result)
    return figures


def dopasuj_z_kodem(punkty_text: str, result) -> tuple[list[dict], str | None]:
    """Zwraca figury do narysowania i kod pustej nakładki.

    Kod jest `None`, gdy lista figur nie jest pusta. `NO_CAMERA` znaczy,
    że plik punktów nie ma ogniskowej, więc bok na zdjęciu nie jest kątem
    na niebie. `POSE_CONFLICT` znaczy, że dwie pozy mają tę samą, najwyższą
    liczbę gwiazd pola i leżą dalej niż jeden stopień od siebie. `NO_POSE`
    znaczy, że geometria nie złożyła żadnej figury. Niepusta odmowa list
    (`result.refusal`) zostawia kod `None`: tekst tej odmowy mapuje wołający,
    bo tu nie wiadomo, czy grafowi zabrakło punktów, czy kamery.
    Zestaw figur jest ten sam co przy `dopasuj_nakladke`.
    """

    if getattr(result, "refusal", ""):
        return [], None
    frame = read_model_a(punkty_text)
    if frame.camera is None:
        return [], "NO_CAMERA"
    if not frame.points or frame.width <= 0 or frame.height <= 0:
        return [], "NO_POSE"
    prepared = _prepared()
    scale = _frame_scale(frame, result, prepared)
    scaled = replace(frame, camera=scale_camera(frame.camera, scale))
    rays = rays_from_pixels(
        [point.x for point in scaled.points],
        [point.y for point in scaled.points],
        scaled.camera,
    )
    proposals = []
    for figure_list in result.figures:
        figure = prepared.catalog.by_identifier.get(figure_list.identifier)
        if figure is None:
            continue
        candidates, logistics = _candidates(figure_list, len(scaled.points))
        if len(figure.stars) == 2:
            proposal = _match_pair(
                figure,
                prepared.checks.get(figure.identifier, ()),
                candidates,
                logistics,
                rays,
                scaled,
            )
        elif len(figure.stars) >= 3:
            proposal = _match_figure(
                figure,
                prepared.indexes.get(figure.identifier),
                candidates,
                logistics,
                rays,
                scaled,
            )
        else:
            proposal = None
        if proposal is not None:
            proposals.append(proposal)
    return _one_pose(proposals, rays, scaled, prepared.sky)


def _one_pose(proposals, rays, frame, sky) -> tuple[list[dict], str | None]:
    """Zostawia figury jednej pozy, które mają dość własnych detekcji.

    Najpierw odpada figura, której mniej niż połowa wierzchołków w prostokącie
    siedzi na detekcji. Z pozostałych wygrywa poza z największą liczbą gwiazd
    pola. Gwiazda pola jest gwiazdą katalogu do 6,5 wielkości, która nie była
    wierzchołkiem trójki albo pary. Po obrocie musi leżeć w kadrze i nie dalej
    niż dwanaście minut łuku od jakiejś detekcji. Figura o obrocie dalszym niż
    jeden stopień od zwycięskiej pozy odpada. Gdy dwie pozy mają tę samą,
    najwyższą liczbę i są od siebie dalej niż jeden stopień, nakładka jest pusta.

    W wybranej pozie figura o dokładnie trzech trafieniach zostaje tylko wtedy,
    gdy gwiazd pola jest co najmniej cztery albo inna figura tej pozy ma co
    najmniej cztery trafienia. Inaczej trzy punkty bez tła nie są rysowane.
    Drugi element pary jest kodem pustki: `POSE_CONFLICT` przy dwóch pozach
    i `NO_POSE`, gdy nie zostało nic do narysowania. Przy niepustej liście
    kod jest `None`.
    """

    if not proposals:
        return [], "NO_POSE"
    scored = []
    for payload, rotation, excluded, hits, in_frame in proposals:
        if in_frame <= 0 or hits / in_frame < HIT_FRACTION:
            continue
        support = _support(rotation, excluded, rays, frame, sky)
        scored.append((support, hits, payload, rotation))
    if not scored:
        return [], "NO_POSE"
    best = max(item[0] for item in scored)
    leaders = [rotation for field_count, _hits, _payload, rotation in scored if field_count == best]
    for index, rotation in enumerate(leaders):
        for other in leaders[index + 1 :]:
            if rotation_angle(rotation, other) > ROTATION_TOLERANCE:
                return [], "POSE_CONFLICT"
    kept = leaders[0]
    group = [
        (field_count, hits, payload, rotation)
        for field_count, hits, payload, rotation in scored
        if rotation_angle(rotation, kept) <= ROTATION_TOLERANCE
    ]
    pose_field = max(field_count for field_count, _hits, _payload, _rotation in group)
    confirmed = pose_field >= POSE_CONFIRM_FIELD or any(
        hits >= POSE_CONFIRM_HITS for _field_count, hits, _payload, _rotation in group
    )
    drawn = []
    for _field_count, hits, payload, _rotation in group:
        if hits == LONE_TRIANGLE_HITS and not confirmed:
            continue
        drawn.append(payload)
    if not drawn:
        return [], "NO_POSE"
    return drawn, None


def _support(rotation, excluded, rays, frame, sky) -> int:
    """Liczy gwiazdy katalogu, które potwierdzają obrót poza samą trójką.

    `excluded` są numerami trójki albo pary. One już zostały użyte do
    obrotu, więc drugi raz nie są dowodem. Kierunek po obrocie porównuje
    się z promieniami detekcji iloczynem skalarnym. Próg jest kosinusem
    dwunastu minut łuku. Gwiazda za aparatem albo poza prostokątem nie
    wchodzi do liczenia, nawet gdy wzór rzutu dałby bliski piksel.
    """

    camera_dirs = np.asarray(sky.directions, dtype=np.float64) @ np.asarray(rotation, dtype=np.float64).T
    lengths = np.linalg.norm(camera_dirs, axis=1, keepdims=True)
    camera_dirs = camera_dirs / np.clip(lengths, 1e-12, None)
    nearest = (camera_dirs @ rays.T).max(axis=1)
    x_values, y_values, in_front = project_directions(sky.directions, rotation, frame.camera)
    inside = (
        in_front
        & (x_values >= 0.0)
        & (x_values < frame.width)
        & (y_values >= 0.0)
        & (y_values < frame.height)
    )
    keep = inside & (nearest >= math.cos(INLIER_RADIUS))
    if excluded:
        keep = keep & ~np.isin(sky.hips, np.fromiter(excluded, dtype=np.int64, count=len(excluded)))
    return int(np.count_nonzero(keep))


def _prepared() -> _Prepared:
    """Wczytuje katalog kresek i sąsiadów par raz na proces.

    Drugie rozpoznanie nie czyta pliku gwiazd od nowa. Kolejność figur
    zostaje kolejnością kluczy katalogu zachodniego, tą samą co głowy sieci.
    """

    global _PREPARED
    if _PREPARED is None:
        catalog = load_catalog(default_figures_path(), default_star_catalog_path())
        bright = _bright_stars(default_star_catalog_path())
        checks = {
            figure.identifier: _checks_for_pair(figure, bright)
            for figure in catalog.figures
            if len(figure.stars) == 2
        }
        _PREPARED = _Prepared(
            catalog=catalog,
            indexes=build_indexes(catalog),
            checks=checks,
            sky=load_visible_sky(default_star_catalog_path()),
        )
    return _PREPARED


def _bright_stars(path: Path) -> tuple[Star, ...]:
    """Czyta gwiazdy nie słabsze niż 6,5 wielkości, z numerem Hipparcosa.

    Granica 6,5 jest granicą gołego oka z generatora: jaśniejsza gwiazda
    ma mniejszą liczbę wielkości. Słońce i wiersz bez położenia odpadają,
    tak jak przy czytaniu nieba do weryfikacji gwiazd pola. Wiersz bez
    numeru Hipparcosa też odpada, bo sprawdzian ma być wskazaniem konkretnej
    gwiazdy, a nie anonimowym kierunkiem.
    """

    found: list[Star] = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Katalog gwiazd nie ma nagłówka.")
        for column in ("hip", "ra", "dec", "mag"):
            if column not in reader.fieldnames:
                raise ValueError(f"Katalog gwiazd nie ma kolumny {column}.")
        for row in reader:
            if (row.get("id") or "").strip() == "0":
                continue
            if (row.get("proper") or "").strip() == "Sol":
                continue
            raw_hip = (row.get("hip") or "").strip()
            raw_magnitude = (row.get("mag") or "").strip()
            raw_ra = (row.get("ra") or "").strip()
            raw_dec = (row.get("dec") or "").strip()
            if not raw_hip or not raw_magnitude or not raw_ra or not raw_dec:
                continue
            try:
                hip = int(raw_hip)
                magnitude = float(raw_magnitude)
                ra_hours = float(raw_ra)
                dec_degrees = float(raw_dec)
            except ValueError:
                continue
            if hip <= 0 or magnitude > VISIBLE_LIMIT:
                continue
            if not (math.isfinite(magnitude) and math.isfinite(ra_hours) and math.isfinite(dec_degrees)):
                continue
            found.append(
                Star(
                    hip=hip,
                    direction=direction_from_equator(ra_hours, dec_degrees),
                    magnitude=magnitude,
                )
            )
    if not found:
        raise ValueError("Katalog gwiazd nie ma jasnych gwiazd z numerem Hipparcosa.")
    return tuple(found)


def _checks_for_pair(figure: Figure, bright: tuple[Star, ...]) -> tuple[_Check, ...]:
    """Wybiera do ośmiu jasnych gwiazd leżących przy parze.

    Zostaje gwiazda w promieniu piętnastu stopni od któregoś z dwóch
    wierzchołków, spoza tych dwóch. Trójkąt cieńszy niż jeden stopień
    odpada już przy budowie indeksu, więc taki sąsiad nie jest sprawdzianem.
    Kolejność jest od najjaśniejszej. Przy remisie wielkości decyduje
    mniejszy numer, żeby wybór nie zależał od kolejności wierszy pliku.
    """

    if len(figure.stars) != 2:
        return ()
    first, second = figure.stars
    own = {first.hip, second.hip}
    chosen: list[tuple[float, int, _Check]] = []
    for star in bright:
        if star.hip in own or star.magnitude is None:
            continue
        near_first = angle_between(star.direction, first.direction) <= CONTEXT_RADIUS
        near_second = angle_between(star.direction, second.direction) <= CONTEXT_RADIUS
        if not near_first and not near_second:
            continue
        index = _index_of((first, second, star))
        if index.ratio_short.size == 0:
            continue
        chosen.append((float(star.magnitude), star.hip, _Check(star=star, index=index)))
    chosen.sort(key=lambda item: (item[0], item[1]))
    return tuple(item[2] for item in chosen[:CONTEXT_COUNT])


def _index_of(stars: tuple[Star, ...]):
    """Buduje indeks jednego trójkąta albo pusty indeks, gdy trójkąt jest zbyt cienki.

    Identyfikator jest lokalny. Do katalogu kresek ta figura nie wchodzi
    i nie dostaje łamanej. Służy tylko zapytaniu o stosunki i długości boków.
    """

    temporary = Figure(identifier="sprawdzian", name="sprawdzian", stars=stars, polylines=())
    catalog = Catalog(
        figures=(temporary,),
        by_identifier={temporary.identifier: temporary},
        directions={},
    )
    return build_indexes(catalog)[temporary.identifier]


def _candidates(figure_list, count: int) -> tuple[list[int], dict[int, float]]:
    """Zwraca indeksy listy w kolejności malejącej oceny, bez progu 0,5.

    Powtórzony indeks zostawia wcześniejszą, wyższą ocenę. Indeks spoza
    pliku punktów odpada: nie da się z niego zrobić promienia. Pusta lista
    znaczy, że tej figury sieć nie oddała do prób, a nie że ocena była niska.
    """

    logistics: dict[int, float] = {}
    for point in figure_list.points:
        index = int(point.index)
        if index < 0 or index >= count or index in logistics:
            continue
        logistics[index] = float(point.logistic)
    ordered = sorted(logistics, key=lambda index: (-logistics[index], index))
    return ordered, logistics


def _frame_scale(frame, result, prepared) -> float:
    """Wybiera jedną skalę ogniskowej dla całego kadru.

    Kandydatami są skale, na których jakaś figura ma co najmniej cztery
    własne trafienia. Głosem jest liczba gwiazd pola tej figury przy tej
    skali. Wygrywa skala o największej sumie głosów. Remis bierze skalę
    bliższą jedynki, czyli ogniskowej zapisanej w pliku. Brak takiego
    kandydata zostawia skalę jeden: fałszywa trójka o trzech trafieniach
    nie ściąga ogniskowej w swoją stronę.
    """

    points = frame.points
    xs = [point.x for point in points]
    ys = [point.y for point in points]
    cache: dict[float, np.ndarray] = {}

    def rays_at(scale: float) -> np.ndarray:
        """Zwraca promienie detekcji przy podanej skali ogniskowej.

        Ten sam mnożnik liczy promienie raz i trzyma je w pamięci, bo
        kilka figur głosuje na tę samą skalę.
        """

        stored = cache.get(scale)
        if stored is None:
            stored = rays_from_pixels(xs, ys, scale_camera(frame.camera, scale))
            cache[scale] = stored
        return stored

    votes: dict[float, int] = {}
    for figure_list in result.figures:
        figure = prepared.catalog.by_identifier.get(figure_list.identifier)
        if figure is None or len(figure.stars) < 3:
            continue
        candidates, logistics = _candidates(figure_list, len(points))
        nomination = _nominate(
            figure,
            prepared.indexes.get(figure.identifier),
            candidates,
            logistics,
            xs,
            ys,
            frame.camera,
            rays_at,
        )
        if nomination is None or nomination[0] < POSE_CONFIRM_HITS:
            continue
        hits, scale, rotation, excluded = nomination
        del hits
        scaled = replace(frame, camera=scale_camera(frame.camera, scale))
        support = _support(rotation, excluded, rays_at(scale), scaled, prepared.sky)
        votes[scale] = votes.get(scale, 0) + support
    if not votes:
        return 1.0
    best = max(votes.values())
    winners = [scale for scale, support in votes.items() if support == best]
    winners.sort(key=lambda scale: (abs(scale - 1.0), scale))
    return winners[0]


def _nominate(figure, index, candidates, logistics, xs, ys, base_camera, rays_at):
    """Zwraca skalę i obrót trójki, która tłumaczy najwięcej gwiazd figury.

    Najpierw stosunki przy ogniskowej z pliku są pytane szerzej niż cztery
    minuty, bo zła skala zmienia kształt dużego trójkąta. Dla takiej trójki
    skala z siatki 0,94–1,06 jest ta o najmniejszej reszcie boków, która
    jednocześnie mieści się w dwudziestu minutach i w ścisłych czterech
    minutach. Liczba trafień jest liczona już na tej skali. Wynik to
    `(trafienia, skala, obrót, wykluczone numery trójki)` albo `None`.
    """

    if index is None or len(candidates) < 3:
        return None
    file_rays = rays_at(1.0)
    by_hip = {star.hip: star for star in figure.stars}
    best = None
    seen: set[tuple[frozenset, frozenset]] = set()
    for combo in combinations(candidates, 3):
        photo = np.stack([file_rays[item] for item in combo])
        for triangle, perm in _wide_ratio_hits(index, photo):
            hips = [int(triangle.hips[perm[vertex]]) for vertex in range(3)]
            if len(set(hips)) < 3:
                continue
            key = (tuple(hips), tuple(int(item) for item in combo))
            if key in seen:
                continue
            seen.add(key)
            found = _scale_assignment(index, hips, combo, xs, ys, base_camera, by_hip)
            if found is None:
                continue
            error, scale, mapping = found
            rays = rays_at(scale)
            catalog_rows = np.stack([by_hip[hip].direction for hip, _detection in mapping])
            camera_rows = np.stack([rays[detection] for _hip, detection in mapping])
            rotation = wahba(catalog_rows, camera_rows)
            if rotation is None:
                continue
            hits = len(_snap_pairs(figure, rotation, rays))
            score = sum(logistics[detection] for _hip, detection in mapping)
            item = (hits, -error, score, scale, rotation, frozenset(hip for hip, _detection in mapping))
            if best is None or item[:3] > best[:3]:
                best = item
    if best is None:
        return None
    hits, _negative_error, _score, scale, rotation, excluded = best
    return hits, scale, rotation, excluded


def _scale_assignment(index, hips, combo, xs, ys, base_camera, by_hip):
    """Szuka skali, na której ta trójka przechodzi ścisłe boki.

    Kolejność `hips` jest kolejnością detekcji z szerokiego zapytania.
    Dla każdej skali z siatki liczona jest reszta trzech boków. Zostaje skala
    o najmniejszej reszcie, na której boki mieszczą się w dwudziestu minutach,
    stosunki w czterech minutach, a kolejność boków i znak orientacji są te
    same co w zwykłym zapytaniu. Indeks figur nie jest tu przeglądany drugi
    raz: trójkąt jest już znany z szerokiego zapytania.
    """

    del index
    detections = [int(item) for item in combo]
    catalog_rows = np.stack([by_hip[hip].direction for hip in hips])
    catalog_sides = edge_lengths(catalog_rows)
    margin = ABSOLUTE_SIDE_TOLERANCE + math.radians(15.0 / 60.0)
    coarse_errors = _side_errors(xs, ys, detections, base_camera, catalog_sides, _SCALE_VECTOR)
    best_slot = int(np.argmin(coarse_errors))
    if float(coarse_errors[best_slot]) > margin:
        return None
    center = float(_SCALE_VECTOR[best_slot])
    start = int(round((center - 0.006) * 1000.0))
    stop = int(round((center + 0.006) * 1000.0))
    fine = [round(step / 1000.0, 5) for step in range(max(940, start), min(1060, stop) + 1)]
    if not fine:
        return None
    fine_errors, fine_rays = _scaled_triangles(xs, ys, detections, base_camera, np.asarray(fine, dtype=np.float64))
    fine_errors = np.max(np.abs(_batch_sides(fine_rays) - catalog_sides), axis=1)
    mapping = tuple(sorted(zip(hips, detections)))
    for row in np.argsort(fine_errors, kind="mergesort"):
        if float(fine_errors[row]) > ABSOLUTE_SIDE_TOLERANCE:
            break
        error = _strict_triangle(catalog_rows, fine_rays[int(row)])
        if error is None:
            continue
        return (error, fine[int(row)], mapping)
    return None


def _side_errors(xs, ys, detections, base_camera, catalog_sides, scales) -> np.ndarray:
    """Zwraca największą różnicę boków na każdej skali, jednym rachunkiem.

    Osobne liczenie trzech promieni w pętli Pythona dla każdej trójki i
    każdej skali zajmowało całą minutę kadru. Tu wszystkie skale idą naraz.
    Kolejność boków jest 0-1, 1-2, 2-0, ta sama co w `edge_lengths`.
    """

    _errors, rays = _scaled_triangles(xs, ys, detections, base_camera, scales)
    return np.max(np.abs(_batch_sides(rays) - catalog_sides), axis=1)


def _scaled_triangles(xs, ys, detections, base_camera, scales):
    """Liczy promienie trzech detekcji na całej liście skal.

    Promienie mają kształt liczba skal na trzy wierzchołki na trzy
    współrzędne. Każdy wiersz wierzchołka ma długość jeden.
    """

    fx, fy, cx, cy = base_camera
    x_values = np.array([xs[item] for item in detections], dtype=np.float64)
    y_values = np.array([ys[item] for item in detections], dtype=np.float64)
    scale = np.asarray(scales, dtype=np.float64)[:, None]
    vx = (x_values[None, :] - float(cx)) / (float(fx) * scale)
    vy = (y_values[None, :] - float(cy)) / (float(fy) * scale)
    rays = np.stack((vx, vy, np.ones_like(vx)), axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return None, rays


def _batch_sides(rays: np.ndarray) -> np.ndarray:
    """Zwraca trzy boki dla każdej skali w `rays`.

    `rays` ma kształt liczba skal na trzy wierzchołki na trzy współrzędne.
    Jeden trójkąt wolno podać jako wycinek o pierwszej osi długości jeden.
    """

    sides = []
    for first, second in ((0, 1), (1, 2), (2, 0)):
        cosine = np.sum(rays[:, first, :] * rays[:, second, :], axis=-1)
        sides.append(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return np.stack(sides, axis=1)


def _strict_triangle(catalog_rows, photo) -> float | None:
    """Zwraca największą różnicę boków, gdy trójka spełnia ścisłe progi.

    `catalog_rows` są już w kolejności detekcji. Różnica każdego boku ma
    być co najwyżej dwadzieścia minut, a oba stosunki co najwyżej cztery
    minuty przez najdłuższy bok zdjęcia. Znak orientacji i kolejność boków
    są te same, których wymaga zapytanie indeksu. Kąty przy wierzchołkach
    nie są tu liczone drugi raz: trójkąt wszedł już z indeksu, który cienkie
    trójkąty odrzuca. `None` znaczy, że któryś z warunków odpadł.
    """

    if orientation_sign(photo) == 0 or orientation_sign(catalog_rows) != orientation_sign(photo):
        return None
    photo_sides = edge_lengths(photo)
    catalog_sides = edge_lengths(catalog_rows)
    error = float(np.max(np.abs(catalog_sides - photo_sides)))
    if error > ABSOLUTE_SIDE_TOLERANCE:
        return None
    photo_ratios = _ratio_pair(photo_sides)
    catalog_ratios = _ratio_pair(catalog_sides)
    if photo_ratios is None or catalog_ratios is None:
        return None
    tolerance = RATIO_TOLERANCE / photo_ratios[2]
    if abs(photo_ratios[0] - catalog_ratios[0]) > tolerance or abs(photo_ratios[1] - catalog_ratios[1]) > tolerance:
        return None
    if not _orders_agree(photo_sides, catalog_sides):
        return None
    return error


def _ratio_pair(sides: np.ndarray):
    """Zwraca krótszy stosunek, środkowy stosunek i najdłuższy bok.

    To jest ten sam podział co w pomiarze trójkąta, bez kątów przy
    wierzchołkach. Pusty wynik znaczy, że najdłuższy bok nie jest dodatni.
    """

    longest = float(np.max(sides))
    if not math.isfinite(longest) or longest <= 0.0:
        return None
    ordered = np.sort(sides)
    return float(ordered[0]) / longest, float(ordered[1]) / longest, longest


def _wide_ratio_hits(index, photo):
    """Zwraca trójkąty katalogu w oknie stosunków szerszym niż cztery minuty.

    Szerokość jest 2,5 raza większa od zwykłego okna. Służy tylko do zebrania
    trójek, które przy prawdziwej ogniskowej mają właściwy kształt, a przy
    ogniskowej z pliku już wychodzą z czterech minut. Znak orientacji zostaje
    ścisły. Kolejność boków jest tu luźniejsza, do dwóch stopni, bo zła skala
    potrafi zamienić boki różniące się o kilka minut. Ścisłe cztery minuty,
    dwadzieścia minut i zwykła kolejność boków sprawdzane są na wybranej skali.
    """

    measured = measure_triangle(photo)
    if measured is None or index.ratio_short.size == 0:
        return []
    tolerance = RATIO_CANDIDATE_FACTOR * RATIO_TOLERANCE / measured.longest
    left = int(np.searchsorted(index.ratio_short, measured.ratio_short - tolerance, side="left"))
    right = int(np.searchsorted(index.ratio_short, measured.ratio_short + tolerance, side="right"))
    if left >= right:
        return []
    window = np.arange(left, right)
    close = np.abs(index.ratio_middle[window] - measured.ratio_middle) <= tolerance
    found = []
    photo_sign = orientation_sign(photo)
    if photo_sign == 0:
        return []
    for position in window[close]:
        triangle = index.triangles[int(index.order[int(position)])]
        for perm in permutations(range(3)):
            ordered = triangle.directions[list(perm)]
            if orientation_sign(ordered) != photo_sign:
                continue
            catalog_sides = edge_lengths(ordered)
            if not _orders_loose(measured.sides, catalog_sides):
                continue
            photo_longest = float(np.max(measured.sides))
            catalog_longest = float(np.max(catalog_sides))
            if photo_longest <= 0.0:
                continue
            # Skala ogniskowej 0,94–1,06 zmienia długi bok o kilka procent.
            # Trójkąt dwa razy większy i tak nie wejdzie w dwadzieścia minut.
            size = catalog_longest / photo_longest
            if size < 0.85 or size > 1.18:
                continue
            found.append((triangle, perm))
    return found


def _orders_loose(photo_sides, catalog_sides) -> bool:
    """Mówi, czy kolejność boków nie jest wyraźnie odwrócona.

    Próg dwóch stopni jest szerszy niż dwie minuty zwykłego zapytania.
    Przy ogniskowej z pliku boki bliskie sobie potrafią zamienić się miejscami,
    choć przypisanie wierzchołków jest prawdziwe. Taki przypadek zostaje
    kandydatem. Przypisanie, w którym dłuższy bok zdjęcia odpowiada wyraźnie
    krótszemu bokowi katalogu, odpada już tutaj.
    """

    for first, second in ((0, 1), (1, 2), (0, 2)):
        photo_gap = float(photo_sides[first] - photo_sides[second])
        catalog_gap = float(catalog_sides[first] - catalog_sides[second])
        if abs(photo_gap) < _LOOSE_SIDE_ORDER or abs(catalog_gap) < _LOOSE_SIDE_ORDER:
            continue
        if (photo_gap > 0.0) != (catalog_gap > 0.0):
            return False
    return True


def _snap_pairs(figure: Figure, rotation, rays) -> list[tuple[int, int, float]]:
    """Zwraca pary gwiazda–detekcja w dwunastu minutach, każdą raz.

    Bliższa para bierze detekcję pierwsza. Druga gwiazda w tym samym oknie
    szuka innej detekcji. Kąt jest w radianach i służy tylko temu porządkowi.
    """

    limit = math.cos(INLIER_RADIUS)
    directions = np.stack([star.direction for star in figure.stars])
    camera_dirs = directions @ np.asarray(rotation, dtype=np.float64).T
    camera_dirs /= np.clip(np.linalg.norm(camera_dirs, axis=1, keepdims=True), 1e-12, None)
    cosine = np.clip(camera_dirs @ rays.T, -1.0, 1.0)
    star_index, detection_index = np.nonzero(cosine >= limit)
    pairs = [
        (math.acos(float(cosine[int(star), int(detection)])), figure.stars[int(star)].hip, int(detection))
        for star, detection in zip(star_index.tolist(), detection_index.tolist())
    ]
    pairs.sort()
    used_hips: set[int] = set()
    used_detections: set[int] = set()
    chosen: list[tuple[int, int, float]] = []
    for angle, hip, detection in pairs:
        if hip in used_hips or detection in used_detections:
            continue
        used_hips.add(hip)
        used_detections.add(detection)
        chosen.append((hip, detection, angle))
    return chosen


def _refine_rotation(figure: Figure, rotation, rays):
    """Liczy obrót drugi raz, na gwiazdach które już siedzą na detekcjach.

    Pierwsze zebranie trafień jest względem obrotu trójki. Drugi obrót
    Wahby używa tych par, a trafienia są zbierane jeszcze raz w tym samym
    oknie dwunastu minut. Trzeciego przejścia nie ma. Gdy drugie zadanie
    nie ma rozwiązania, zostaje obrót trójki i jego trafienia.
    """

    first = _snap_pairs(figure, rotation, rays)
    if len(first) < 2:
        return rotation, first
    by_hip = {star.hip: star for star in figure.stars}
    catalog_rows = np.stack([by_hip[hip].direction for hip, _detection, _angle in first])
    camera_rows = np.stack([rays[detection] for _hip, detection, _angle in first])
    second = wahba(catalog_rows, camera_rows)
    if second is None:
        return rotation, first
    return second, _snap_pairs(figure, second, rays)


def _match_figure(figure: Figure, index, candidates, logistics, rays, frame):
    """Dopasowuje figurę o co najmniej trzech wierzchołkach.

    Każda trójka z listy jest pytana o stosunki i o długości przy ogniskowej
    już wybranej dla kadru. Zostają tylko przypisania, które przeszły obie
    drogi i mają ten sam znak orientacji. Zwycięska trójka ma najwięcej
    gwiazd tej figury w dwunastu minutach. Przy remisie wygrywa mniejszy
    błąd boków, a dopiero potem większa suma ocen. Obrót jest potem liczony
    drugi raz na zebranych trafieniach. Reszta gwiazd w prostokącie, bez
    detekcji w dwunastu minutach, jest wnioskowana.
    """

    if index is None or len(candidates) < 3:
        return None
    seeds: list[_Seed] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    by_hip = {star.hip: star for star in figure.stars}
    for combo in combinations(candidates, 3):
        photo = np.stack([rays[item] for item in combo])
        for triangle, perm in _agreements(index, photo):
            mapping = tuple(sorted((int(triangle.hips[perm[vertex]]), int(combo[vertex])) for vertex in range(3)))
            if mapping in seen or len({hip for hip, _detection in mapping}) < 3:
                continue
            seen.add(mapping)
            catalog_rows = np.stack([by_hip[hip].direction for hip, _detection in mapping])
            camera_rows = np.stack([rays[detection] for _hip, detection in mapping])
            rotation = wahba(catalog_rows, camera_rows)
            if rotation is None:
                continue
            seeds.append(
                _Seed(
                    mapping=mapping,
                    rotation=rotation,
                    score=sum(logistics[detection] for _hip, detection in mapping),
                    error=float(np.max(np.abs(edge_lengths(catalog_rows) - edge_lengths(camera_rows)))),
                    hits=len(_snap_pairs(figure, rotation, rays)),
                )
            )
    if not seeds:
        return None
    seeds.sort(key=lambda seed: (-seed.hits, seed.error, -seed.score, seed.mapping))
    winner = seeds[0]
    refined, hits = _refine_rotation(figure, winner.rotation, rays)
    payload = _draw(figure, _place_hits(figure, hits, refined, frame), refined, frame)
    if payload is None:
        return None
    detected = sum(1 for point in payload["punkty"] if not point["wnioskowany"])
    return payload, refined, {hip for hip, _detection in winner.mapping}, detected, len(payload["punkty"])


def _match_pair(figure: Figure, checks, candidates, logistics, rays, frame):
    """Dopasowuje parę, dokładając trzecią gwiazdę katalogu jako sprawdzian.

    Same dwie detekcje nie wystarczą: zgodny odstęp ma wiele par. Dla pary
    z listy, której odstęp mieści się w dwudziestu minutach przy odstępie
    katalogu, obrót Wahby rzuca kolejne jasne gwiazdy z sąsiedztwa. Detekcja
    leżąca przy tym rzucie tworzy trójkę. Trójka musi przejść te same stosunki,
    długości i orientację co figura o trzech wierzchołkach. Na rysunek wchodzą
    tylko dwie gwiazdy figury. Sprawdzian zostaje poza łamaną.
    """

    if len(candidates) < 2 or not checks:
        return None
    first, second = figure.stars
    catalog_sep = angle_between(first.direction, second.direction)
    best: tuple[float, float, tuple[tuple[int, int], ...]] | None = None
    limit = math.cos(ABSOLUTE_SIDE_TOLERANCE)
    for left, right in combinations(candidates, 2):
        if abs(angle_between(rays[left], rays[right]) - catalog_sep) > ABSOLUTE_SIDE_TOLERANCE:
            continue
        for order in ((left, right), (right, left)):
            catalog_rows = np.stack([first.direction, second.direction])
            camera_rows = np.stack([rays[order[0]], rays[order[1]]])
            rotation = wahba(catalog_rows, camera_rows)
            if rotation is None:
                continue
            for check in checks:
                target = _unit(rotation @ check.star.direction)
                close = np.flatnonzero(rays @ target >= limit)
                for detection in close.tolist():
                    if detection in order:
                        continue
                    photo = np.stack([rays[order[0]], rays[order[1]], rays[detection]])
                    mapping = _pair_mapping(check, photo, order, int(detection), first.hip, second.hip)
                    if mapping is None:
                        continue
                    score = logistics[order[0]] + logistics[order[1]]
                    error = abs(angle_between(rays[order[0]], rays[order[1]]) - catalog_sep)
                    if best is None or (score, -error) > (best[0], -best[1]):
                        best = (score, error, mapping)
    if best is None:
        return None
    placed = {hip: (detection, False) for hip, detection in best[2]}
    payload = _draw(figure, placed, None, frame)
    if payload is None:
        return None
    catalog_rows = np.stack([first.direction, second.direction])
    camera_rows = np.stack([rays[best[2][0][1]], rays[best[2][1][1]]])
    rotation = wahba(catalog_rows, camera_rows)
    if rotation is None:
        return None
    detected = sum(1 for point in payload["punkty"] if not point["wnioskowany"])
    return payload, rotation, {first.hip, second.hip}, detected, len(payload["punkty"])


def _pair_mapping(check: _Check, photo, order, detection: int, first_hip: int, second_hip: int):
    """Zwraca przypisanie pary, gdy trzeci wierzchołek trójki jest sprawdzianem.

    Permutacja z zapytania mówi, który wierzchołek katalogu odpowiada
    kolejnej detekcji. Przyjmujemy tylko to przypisanie, w którym dwie
    gwiazdy figury siadają na dwóch punktach listy, a sprawdzian na
    pozostałej detekcji. Inna permutacja o tych samych bokach byłaby
    zamianą figury z tłem.
    """

    for triangle, perm in _agreements(check.index, photo):
        assigned = {int(triangle.hips[perm[vertex]]): (order[0], order[1], detection)[vertex] for vertex in range(3)}
        if assigned.get(first_hip) == order[0] and assigned.get(second_hip) == order[1] and assigned.get(check.star.hip) == detection:
            return ((first_hip, order[0]), (second_hip, order[1]))
    return None


def _agreements(index, photo):
    """Zwraca przypisania, które przeszły stosunki i długości boków naraz.

    Każda droga z osobna przepuszcza inny błąd: stosunek nie widzi skali,
    a dwadzieścia minut nie widzi kształtu tak ostrze, jak cztery minuty
    przez najdłuższy bok. Figurę rysujemy, gdy obie drogi wskazują tę samą
    trójkę i tę samą permutację wierzchołków. Znak orientacji jest już
    w obu zapytaniach. Pusta lista znaczy, że trójkąt zdjęcia do tej figury
    nie siadł.
    """

    ratio_hits = query_triangle(index, photo)
    if not ratio_hits:
        return []
    absolute_keys = {(triangle.hips, perm) for triangle, perm in query_absolute_sides(index, photo)}
    if not absolute_keys:
        return []
    return [(triangle, perm) for triangle, perm in ratio_hits if (triangle.hips, perm) in absolute_keys]


def _place_hits(figure: Figure, hits, rotation, frame) -> dict[int, tuple[int | None, bool]]:
    """Kładzie zebrane trafienia i wnioskuje gwiazdy, które zostały w kadrze.

    `hits` są parami z drugiego zebrania, już po drugim obrocie Wahby.
    Gwiazda z tej listy bierze środek swojej detekcji. Gwiazda spoza listy,
    której rzut leży w prostokącie, jest wnioskowana. Gwiazda poza kadrem
    nie wchodzi do rysunku i nie łączy sąsiadów na skróty.
    """

    placed: dict[int, tuple[int | None, bool]] = {
        hip: (detection, False) for hip, detection, _angle in hits
    }
    for star in figure.stars:
        if star.hip in placed:
            continue
        x_values, y_values, in_front = project_directions(
            star.direction.reshape(1, 3), rotation, frame.camera
        )
        if pixel_inside(float(x_values[0]), float(y_values[0]), bool(in_front[0]), frame.width, frame.height):
            placed[star.hip] = (None, True)
    return placed


def _pixels(figure: Figure, placed, rotation, frame) -> dict[int, tuple[float, float, int | None, bool]]:
    """Zamienia przypisanie na piksele detekcji albo rzutu.

    Gwiazda z detekcją bierze jej środek. Gwiazda wnioskowana bierze piksel
    z obrotu trójki, tego samego, który porównał boki. Para nie ma gwiazdy
    wnioskowanej, więc pusty obrót jej nie przeszkadza.
    """

    located: dict[int, tuple[float, float, int | None, bool]] = {}
    for star in figure.stars:
        if star.hip not in placed:
            continue
        detection, inferred = placed[star.hip]
        if not inferred and detection is not None:
            point = frame.points[detection]
            located[star.hip] = (float(point.x), float(point.y), int(detection), False)
            continue
        if rotation is None:
            continue
        x_values, y_values, in_front = project_directions(star.direction.reshape(1, 3), rotation, frame.camera)
        if pixel_inside(float(x_values[0]), float(y_values[0]), bool(in_front[0]), frame.width, frame.height):
            located[star.hip] = (float(x_values[0]), float(y_values[0]), None, True)
    return located


def _draw(figure: Figure, placed, rotation, frame) -> dict | None:
    """Składa jedną figurę nakładki: punkty z numerami i odcinki łamanej.

    Odcinek bierze się z dwóch kolejnych numerów łamanej katalogu. Ten sam
    numer dwa razy pod rząd odcinka nie daje. Koniec poza prostokątem też
    nie daje odcinka. Odcinek jest przerywany, gdy choć jeden koniec jest
    wnioskowany: aplikacja ma odróżnić pomiar od uzupełnienia. Figura
    bez dwóch gwiazd w kadrze nie wchodzi na listę, bo nie ma czego połączyć
    ani podpisać jako układu.
    """

    located = _pixels(figure, placed, rotation, frame)
    if len(located) < 2:
        return None
    points = []
    for star in figure.stars:
        if star.hip not in located:
            continue
        x_coord, y_coord, detection, inferred = located[star.hip]
        points.append(
            {
                "x": x_coord,
                "y": y_coord,
                "hip": int(star.hip),
                "wnioskowany": bool(inferred),
                "indeks": None if detection is None else int(detection),
            }
        )
    by_hip = {point["hip"]: point for point in points}
    segments = []
    for polyline in figure.polylines:
        for left, right in zip(polyline, polyline[1:]):
            if left == right or left not in by_hip or right not in by_hip:
                continue
            start = by_hip[left]
            end = by_hip[right]
            if not pixel_inside(start["x"], start["y"], True, frame.width, frame.height):
                continue
            if not pixel_inside(end["x"], end["y"], True, frame.width, frame.height):
                continue
            segments.append(
                {
                    "hip_a": int(left),
                    "hip_b": int(right),
                    "przerywany": bool(start["wnioskowany"] or end["wnioskowany"]),
                }
            )
    return {
        "identyfikator": figure.identifier,
        "nazwa": figure.name,
        "punkty": points,
        "odcinki": segments,
    }


def _unit(vector: np.ndarray) -> np.ndarray:
    """Zwraca wektor jednostkowy. Zerowy kierunek zostawia zera.

    Obrót i promień z piksela bywają o włos dłuższe albo krótsze niż jeden.
    Kąt i iloczyn skalarny biorą potem ten wektor jako kierunek, więc
    długość ma być jeden. Zerowa długość nie jest gwiazdą; zostawienie
    zer nie da fałszywego bliskiego kąta, bo iloczyn ze wszystkim jest zerem.
    """

    length = float(np.linalg.norm(vector))
    if length == 0.0 or not math.isfinite(length):
        return np.zeros(3, dtype=np.float64)
    return np.asarray(vector, dtype=np.float64) / length
