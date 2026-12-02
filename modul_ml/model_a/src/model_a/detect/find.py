"""Szukanie gwiazd na obrazie już przeliczonym do zliczeń liniowych.

Najpierw powstaje jedna mapa jasności: w każdym pikselu minimum z trzech
kanałów. Po lekkim rozmyciu i odjęciu tła detektor DAOStarFinder szuka
szczytów podobnych do gwiazdy. Zostają te, które są jasne względem lokalnego
szumu, mają nadmiar światła we wszystkich kanałach i nie są smugą.
Pary bliższe niż jedna szerokość połówkowa zwijają się do jaśniejszego punktu.
Potem odpada gęsta, prawie pozioma linia jasnych punktów, czyli rząd lamp.
Gdy zostałoby mniej niż 24 punkty, ta linia zostaje. Na końcu lista jest
obcinana do sufitu.
"""

import math
import warnings
from dataclasses import dataclass
from inspect import signature

import cv2
import numpy as np
from photutils.detection import DAOStarFinder
from photutils.utils.exceptions import NoDetectionsWarning
from scipy.ndimage import uniform_filter

from model_a.config import Config
from model_a.detect.background import subtract_background
from model_a.detect.fwhm import estimate_fwhm
from model_a.detect.sky import median_and_deviation
from model_a.types import StarPoint


# Latarnie i odbicia przy horyzoncie bywają jaśniejsze od gwiazd i układają
# się w gęstą, prawie poziomą linię przez kilka sektorów szerokości. Łuk
# figury tak nie leży. Dolna połowa kadru nie jest z góry horyzontem: źle
# wycięty pas zabrałby prawdziwe gwiazdy. Progi są dobrane tutaj. Szukane
# są wśród czterdziestu najjaśniejszych, bo lampa jest jasna.
LAMP_MIN_GAP_PX = 40.0
LAMP_MAX_SLOPE = 0.05
LAMP_BAND_PX = 8.0
LAMP_MIN_POINTS = 8
LAMP_MIN_SPAN_FRACTION = 0.35
LAMP_SECTORS = 6
LAMP_MIN_SECTORS = 3
LAMP_SEARCH_LIMIT = 40
# Poniżej tylu punktów po wycięciu filtr się wycofuje i zostawia pełną listę.
LAMP_MIN_KEEP = 24


@dataclass(frozen=True)
class _Candidate:
    x: float
    y: float
    flux: float
    snr: float


@dataclass(frozen=True)
class DetectionStats:
    """Liczby cięcia użyte na tym kadrze: szerokość gwiazdy, odchylenie nieba i próg findera."""

    fwhm: float
    sigma: float
    threshold: float


def merge_close(points: list[StarPoint], distance: float) -> list[StarPoint]:
    """Z pary punktów bliższej niż `distance` zostawia ten o większym strumieniu.

    Odległość równa progowi pary nie scala. Grupy liczy struktura zbiorów
    rozłącznych: każdy punkt wskazuje rodzica, a przy szukaniu korzenia
    ścieżka jest skracana. Wynik jest posortowany malejąco po strumieniu,
    a przy remisie po `y` i `x`. Pusta lista, jeden punkt albo niedodatnia
    odległość wracają bez zmian.
    """
    # SPOZA: szkielet zbiorów rozłącznych z kompresją ścieżki. Reguła „każda para
    # bliższa niż próg” jest z procedury modelu, sekcja 2.3. Pierwszy prototyp
    # zwijał tylko skupisko co najmniej trzech punktów w promieniu 12 px.
    if len(points) < 2 or distance <= 0:
        return list(points)
    limit = distance * distance
    parent = list(range(len(points)))

    def find(index: int) -> int:
        """Zwraca korzeń grupy punktu i spłaszcza ścieżkę do tego korzenia.

        Grupa łączy detekcje bliższe niż próg scalenia. Korzeń jest numerem
        punktu, który reprezentuje całą grupę.
        """

        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, first in enumerate(points):
        for j in range(i + 1, len(points)):
            second = points[j]
            if (first.x - second.x) ** 2 + (first.y - second.y) ** 2 >= limit:
                continue
            root_i = find(i)
            root_j = find(j)
            if root_i != root_j:
                parent[root_j] = root_i

    groups: dict[int, list[int]] = {}
    for index in range(len(points)):
        groups.setdefault(find(index), []).append(index)
    chosen = [points[max(indexes, key=lambda number: points[number].flux)] for indexes in groups.values()]
    chosen.sort(key=lambda point: (-point.flux, point.y, point.x))
    return chosen


def _has_star_color(rgb: np.ndarray, x: float, y: float, ratio: float) -> bool:
    """Mówi, czy punkt jest jaśniejszy od lokalnego tła w każdym kanale.

    W kole o promieniu 2 piksele liczona jest średnia każdego kanału liniowego.
    Od niej odejmuje się medianę pierścienia o promieniu od 7 do 10 pikseli.
    Wszystkie trzy nadmiary muszą być dodatnie, a najmniejszy musi być większy
    niż `ratio` razy największy. Dzięki temu odpada pomarańczowy kabel,
    brązowa chmura i szum jednego kanału. Jasna pomarańczowa gwiazda, która
    ma nadmiar we wszystkich kanałach, przechodzi. Punkt bliżej niż 14 pikseli
    od brzegu kadru odpada, bo pierścień by się nie zmieścił.
    """
    height, width = rgb.shape[:2]
    yi = int(round(y))
    xi = int(round(x))
    if not (14 <= yi < height - 14 and 14 <= xi < width - 14):
        return False
    patch = rgb[yi - 10 : yi + 11, xi - 10 : xi + 11]
    yy, xx = np.ogrid[-10:11, -10:11]
    radius2 = xx * xx + yy * yy
    core = radius2 <= 4
    ring = (radius2 >= 49) & (radius2 <= 100)
    excess = patch[core].mean(axis=0) - np.median(patch[ring], axis=0)
    if np.any(excess <= 0):
        return False
    return bool(float(excess.min()) > ratio * float(excess.max()))


def _nonnegative_sqrt(value: float) -> float:
    """Pierwiastek wartości dodatniej. Zero i liczby ujemne dają 0."""
    return value ** 0.5 if value > 0 else 0.0


def _is_elongated(residual: np.ndarray, x: float, y: float, fwhm: float, limit: float) -> bool:
    """Mówi, czy szczyt jest smugą albo kablem, a nie gwiazdą.

    W oknie o promieniu 2,5 szerokości połówkowej brane są piksele powyżej
    połowy wysokości lokalnego szczytu. Ich jasność waży macierz rozrzutu.
    Stosunek osi i długość większej osi biorą się z zamkniętego wzoru na
    pierwiastki macierzy 2×2. Szczyt jest wydłużony, gdy stosunek osi ma
    co najmniej `limit`, a dłuższa oś ma co najmniej 1,6 szerokości połówkowej.
    Za mało pikseli, brak brzegu na okno albo szczyt nie wyższy od mediany
    oznacza, że to nie jest smuga.
    """
    radius = max(4, int(round(2.5 * fwhm)))
    height, width = residual.shape
    yi = int(round(y))
    xi = int(round(x))
    if not (radius <= yi < height - radius and radius <= xi < width - radius):
        return False
    patch = residual[yi - radius : yi + radius + 1, xi - radius : xi + radius + 1]
    peak = float(np.max(patch))
    median = float(np.median(patch))
    if not np.isfinite(peak) or peak <= median:
        return False
    mask = patch >= median + 0.5 * (peak - median)
    if int(mask.sum()) < 6:
        return False
    ys, xs = np.nonzero(mask)
    weights = patch[ys, xs].astype(np.float64)
    weights = np.clip(weights, 0, None)
    total = float(weights.sum())
    if total <= 0:
        return False
    ys = ys.astype(np.float64)
    xs = xs.astype(np.float64)
    mean_y = float(np.sum(weights * ys) / total)
    mean_x = float(np.sum(weights * xs) / total)
    dy = ys - mean_y
    dx = xs - mean_x
    cov_yy = float(np.sum(weights * dy * dy) / total)
    cov_xx = float(np.sum(weights * dx * dx) / total)
    cov_xy = float(np.sum(weights * dx * dy) / total)
    trace = cov_xx + cov_yy
    # SPOZA: pierwiastki macierzy 2×2 z wielomianu charakterystycznego. Progi smugi są z pomiaru tego modułu.
    delta = _nonnegative_sqrt((cov_xx - cov_yy) ** 2 + 4.0 * cov_xy * cov_xy)
    major = 0.5 * (trace + delta)
    minor = max(0.5 * (trace - delta), 1e-8)
    axis_ratio = (major / minor) ** 0.5
    length = major ** 0.5
    return axis_ratio >= limit and length >= 1.6 * fwhm


def _convolved_sigma(image: np.ndarray, fwhm: float):
    """Splot obrazu z jądrem gwiazdy oraz odchylenie nieba poza brzegiem jądra.

    Zwraca spleciony obraz, odchylenie i współczynnik `relerr` jądra.
    Detektor mnoży podany próg przez ten współczynnik, zanim porówna go
    ze splotem. Żeby cięcie wypadło przy `k` odchyleniach splotu, do detektora
    trzeba podać `(k * sigma) / relerr`. Piksele w pasie o szerokości połowy
    jądra przy brzegu nie wchodzą do odchylenia, bo splot jest tam obcięty.
    """
    # SPOZA: dzielenie progu przez współczynnik jądra i obcięcie brzegu jądra.
    # DAOStarFinder mnoży podany próg przez relerr albo rel_err. Źródło photutils nie jest wklejone.
    # Splot liczy cv2.filter2D.
    finder = DAOStarFinder(threshold=1.0, fwhm=float(fwhm))
    kernel = finder.kernel
    convolved = cv2.filter2D(
        image,
        -1,
        np.asarray(kernel.data, dtype=np.float32),
        borderType=cv2.BORDER_CONSTANT,
    )
    radius = int(kernel.shape[0] // 2)
    sky = np.ones(image.shape, dtype=bool)
    if radius > 0 and min(image.shape) > 2 * radius + 1:
        sky[:radius, :] = False
        sky[-radius:, :] = False
        sky[:, :radius] = False
        sky[:, -radius:] = False
    _median, deviation = median_and_deviation(convolved[sky])
    # Photutils 3 nazywa ten współczynnik rel_err. Starsze wydania miały relerr.
    coefficient = getattr(kernel, "relerr", None)
    if coefficient is None:
        coefficient = kernel.rel_err
    return convolved, deviation, float(coefficient)


def _local_deviation(convolved: np.ndarray, fwhm: float) -> np.ndarray:
    """Lokalne odchylenie splotu, nie mniejsze niż bardzo mała liczba dodatnia.

    Od splotu odjęta jest mediana z okna 5 pikseli. Średnia wartość bezwzględna
    tej różnicy, w oknie `max(31, round(14 * FWHM))` zrobionym nieparzystym,
    jest mnożona przez 1,4826. Ta stała przelicza odchylenie medianowe rozkładu
    normalnego na zwykłe odchylenie standardowe.
    """
    median = cv2.medianBlur(np.ascontiguousarray(convolved, dtype=np.float32), 5)
    window = int(max(31, round(14.0 * fwhm))) | 1
    # SPOZA: 1,4826 to 1/Φ⁻¹(0,75). Nie jest skopiowana z astropy (tam stoi 1.482602218505602).
    local = uniform_filter(np.abs(convolved - median), size=window) * np.float32(1.4826)
    return np.maximum(local, np.float32(1e-8))


def _saturation_bit(encoded: np.ndarray, x: float, y: float, code_max: int) -> int:
    """1, gdy którykolwiek kanał w zaokrąglonym środku doszedł do maksimum pliku.

    Współrzędna poza kadrem jest dosuwana do brzegu. Bit mówi dalszemu etapowi,
    że strumień jest obcięty, bo sam piksel już nie jedzie razem z wynikiem.
    """
    # SPOZA: znaczenie bitu z procedury modelu, sekcja 3.1. Sprawdzenie „którykolwiek kanał” jest tutejsze.
    height, width = encoded.shape[:2]
    yi = int(np.clip(round(y), 0, height - 1))
    xi = int(np.clip(round(x), 0, width - 1))
    return int(np.any(encoded[yi, xi] >= code_max))


def drop_lamp_line(points: list[StarPoint], width: int) -> list[StarPoint]:
    """Zdejmuje gęstą, prawie poziomą linię jasnych punktów albo zostawia listę.

    Szukana jest para wśród co najwyżej czterdziestu najjaśniejszych, o odstępie
    w poziomie co najmniej 40 pikseli i nachyleniu co najwyżej 0,05. Na prostej
    tej pary, w pasie 8 pikseli, musi leżeć co najmniej osiem takich punktów,
    na co najmniej 35% szerokości kadru i w co najmniej trzech z sześciu
    sektorów szerokości. Te progi są dobrane tutaj. Łuk figury nie jest taką
    linią, a dolna połowa kadru nie jest z góry horyzontem: gdy po wycięciu
    zostałoby mniej niż 24 punkty, funkcja zwraca listę sprzed cięcia.
    Kolejność zostawionych punktów się nie zmienia.
    """

    if width < 2 or len(points) < LAMP_MIN_POINTS:
        return points
    pool = points[: min(len(points), LAMP_SEARCH_LIMIT)]
    best: list[int] | None = None
    for first in range(len(pool)):
        for second in range(first + 1, len(pool)):
            members = _lamp_members(pool, first, second, width)
            if members is None:
                continue
            if best is None or len(members) > len(best):
                best = members
    if best is None:
        return points
    drop = set(best)
    kept = [point for index, point in enumerate(points) if index >= len(pool) or index not in drop]
    if len(kept) < LAMP_MIN_KEEP:
        return points
    return kept


def _lamp_members(pool: list[StarPoint], first: int, second: int, width: int) -> list[int] | None:
    """Zwraca indeksy puli leżące na prostej pary, gdy para spełnia regułę lampy.

    Pusty wynik znaczy, że para jest za blisko, za stroma albo że zebrane
    punkty nie mają ani liczby, ani rozpiętości, ani trzech sektorów.
    """

    start = pool[first]
    end = pool[second]
    dx = end.x - start.x
    dy = end.y - start.y
    if abs(dx) < LAMP_MIN_GAP_PX:
        return None
    if abs(dy / dx) > LAMP_MAX_SLOPE:
        return None
    length = math.hypot(dx, dy)
    members: list[int] = []
    for index, point in enumerate(pool):
        area = abs(dx * (start.y - point.y) - (start.x - point.x) * dy)
        if area / length <= LAMP_BAND_PX:
            members.append(index)
    if len(members) < LAMP_MIN_POINTS:
        return None
    xs = [pool[index].x for index in members]
    if max(xs) - min(xs) < LAMP_MIN_SPAN_FRACTION * float(width):
        return None
    sector_width = float(width) / float(LAMP_SECTORS)
    sectors = {
        min(LAMP_SECTORS - 1, max(0, int(x / sector_width)))
        for x in xs
    }
    if len(sectors) < LAMP_MIN_SECTORS:
        return None
    return members


def _row_number(row, current: str, previous: str) -> float:
    """Czyta liczbę z wiersza pod nową albo starą nazwą kolumny photutils.

    Wydanie 3 nazywa środek `x_centroid`. Starsze wydanie miało `xcentroid`.
    Brak obu nazw jest błędem odczytu, nie cichym zerem.
    """

    names = row.colnames
    if current in names:
        return float(row[current])
    return float(row[previous])


def detect_on_linear(
    rgb: np.ndarray,
    encoded: np.ndarray,
    code_max: int,
    config: Config,
) -> tuple[list[StarPoint], DetectionStats]:
    """Zwraca gwiazdy na obrazie liniowym oraz liczby użyte przy cięciu.

    `rgb` to trzy kanały po krzywej sRGB. `encoded` to liczby z pliku,
    potrzebne tylko do bitu saturacji. Mapa jasności to minimum kanałów.
    Dodatnie `noise_blur` rozmywa ją gaussowsko przed odjęciem tła.
    Reszta ujemna jest obcinana do zera.

    Finder dostaje próg `threshold_k` razy odchylenie nieba po splocie,
    podzielony przez `relerr` jądra. Kształt zostawia domyślne photutils:
    ostrość od 0,2 do 1 i okrągłość w ±1. Do bramek wchodzi co najwyżej
    `candidate_pool` najjaśniejszych kandydatów, bo krótsza lista zapełnia
    się szczytami chmur.

    Zostaje szczyt, którego splot jest co najmniej `local_k` razy większy
    od lokalnego odchylenia, a to odchylenie nie schodzi poniżej odchylenia
    całego nieba. Dzięki temu gładka chmura, gdzie lokalny szum jest zaniżony,
    nie dostaje sztucznie wysokiego stosunku. Próg 25 zostaje: niższy dokłada
    detekcje bez gwiazdy w środku. Potem odpada zła barwa i smuga.
    Pary bliższe niż jedna szerokość połówkowa zwijają się do jaśniejszego
    punktu. Potem odpada rząd lamp, chyba że zostałoby mniej niż 24 punkty.
    Lista jest obcinana do `ceiling` punktów.
    """
    config.validate()
    # SPOZA: minimum kanałów z procedury modelu, sekcja 2.1. Biała gwiazda zostaje jasna, zieleń spada w niebieskim.
    scalar = np.min(rgb, axis=2).astype(np.float32, copy=False)
    if config.noise_blur > 0:
        scalar = cv2.GaussianBlur(scalar, (0, 0), config.noise_blur)
    residual = np.clip(subtract_background(scalar), 0, None)
    fwhm = estimate_fwhm(residual, config)
    convolved, sigma, relerr = _convolved_sigma(residual, fwhm)
    if sigma <= 0 or not np.isfinite(sigma) or relerr <= 0:
        return [], DetectionStats(fwhm=fwhm, sigma=0.0, threshold=0.0)

    # SPOZA: k razy sigma nieba po splocie, start k=5 z procedury, sekcja 2.1. Dzielenie przez relerr kompensuje jądro.
    threshold = (config.threshold_k * sigma) / relerr
    # SPOZA: wywołanie photutils DAOStarFinder (Stetson, DAOPHOT, 1987, w implementacji biblioteki).
    # Photutils 3 przyjmuje sharpness_range, roundness_range i n_brightest.
    # Starsze wydanie przyjmuje sharplo, sharphi, roundlo, roundhi i brightest.
    # 0,2–1,0 i ±1 to wartości domyślne. Węższe 0,3 i ±0,7 oraz pula 4000
    # gubiły gwiazdy na jasnym pasie i słabsze gwiazdy o widocznym środku.
    finder_arguments = {
        "threshold": float(threshold),
        "fwhm": float(fwhm),
        "exclude_border": True,
    }
    accepted = signature(DAOStarFinder).parameters
    if "sharpness_range" in accepted:
        finder_arguments["sharpness_range"] = (config.sharplo, config.sharphi)
        finder_arguments["roundness_range"] = (
            -config.roundness_limit,
            config.roundness_limit,
        )
        finder_arguments["n_brightest"] = config.candidate_pool
    else:
        finder_arguments["sharplo"] = config.sharplo
        finder_arguments["sharphi"] = config.sharphi
        finder_arguments["roundlo"] = -config.roundness_limit
        finder_arguments["roundhi"] = config.roundness_limit
        finder_arguments["brightest"] = config.candidate_pool
    finder = DAOStarFinder(**finder_arguments)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoDetectionsWarning)
        table = finder(np.ascontiguousarray(residual, dtype=np.float32))

    local = _local_deviation(convolved, fwhm)
    candidates: list[_Candidate] = []
    if table is not None:
        for row in table:
            flux = float(row["flux"])
            # SPOZA: procedura modelu, sekcja 2.2. Strumień nieliczbowy albo niedodatni odpada.
            if not np.isfinite(flux) or flux <= 0:
                continue
            x = _row_number(row, "x_centroid", "xcentroid")
            y = _row_number(row, "y_centroid", "ycentroid")
            yi = int(np.clip(round(y), 0, residual.shape[0] - 1))
            xi = int(np.clip(round(x), 0, residual.shape[1] - 1))
            reference = max(float(local[yi, xi]), sigma)
            snr = float(convolved[yi, xi]) / reference
            if snr < config.local_k:
                continue
            if not _has_star_color(rgb, x, y, config.color_ratio):
                continue
            if _is_elongated(residual, x, y, fwhm, config.elongation):
                continue
            candidates.append(_Candidate(x=x, y=y, flux=flux, snr=snr))

    points = [
        StarPoint(
            x=candidate.x,
            y=candidate.y,
            flux=candidate.flux,
            saturation=_saturation_bit(encoded, candidate.x, candidate.y, code_max),
        )
        for candidate in candidates
    ]
    # SPOZA: procedura, sekcja 2.3. Para bliższa niż jedno FWHM zostaje jaśniejszym punktem. Porównanie jest ostre.
    points = merge_close(points, fwhm)
    points = drop_lamp_line(points, int(residual.shape[1]))
    # SPOZA: procedura, sekcja 2.2. Najwyżej `ceiling` najjaśniejszych według flux. Lista jest już posortowana malejąco.
    points = points[: config.ceiling]
    return points, DetectionStats(fwhm=fwhm, sigma=sigma, threshold=threshold)
