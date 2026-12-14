from dataclasses import dataclass
import math

import numpy as np

from generator_syntetyczny.sky import (
    camera_rotation,
    equivalent_mm_from_field,
    focal_length_px,
    horizontal_field_radians,
    inside_frame,
    project_directions,
    radec_from_direction,
    shift_direction,
)


# Geometria kadru. Tych liczb nie ma w budżecie szumu. Procedura nie rozpisuje
# pola widzenia generatora, a bez pola nie ma kadru. Domyślny zakres idzie
# od około 10° do 78°

FIELD_MIN_DEG = 10.0
FIELD_MAX_DEG = 78.0
WIDTH_MIN_PX = 1600
WIDTH_MAX_PX = 4032
PORTRAIT_PROBABILITY = 0.5
ASPECTS = ((4, 3), (3, 2), (16, 9))

# Gwiazda, w którą celujemy, zostaje w wewnętrznych 72% koła wpisanego
# w prostokąt kadru. Reszta jest zapasem. Szum 1,5 piksela nie wynosi jej
# za krawędź, a środek kadru nie stoi zawsze na samym pikselu gwiazdy.
ANCHOR_DISK_FRACTION = 0.72

POINT_CEILING = 1000
FALSE_POINT_FRACTION = 0.10


@dataclass
class Sensor:
    """Rozmiar obrazu i prawdziwa ogniskowa"""

    width: int
    height: int
    field_radians: float
    fx: float
    fy: float
    cx: float
    cy: float
    equivalent_mm: float


@dataclass
class Pose:
    """Gdzie patrzy kadr i jak jest obrócony wokół osi widzenia."""

    boresight: np.ndarray
    ra_hours: float
    dec_degrees: float
    roll_radians: float
    rotation: np.ndarray
    target_id: str
    anchor_hip: int


@dataclass
class PointRecord:
    """Jedna detekcja, która może trafić do pliku Modelu A."""

    x: float
    y: float
    flux: float
    saturation: int
    hip: int
    ra_hours: float | None
    dec_degrees: float | None
    magnitude: float | None
    noise: int
    figure_ids: tuple


@dataclass
class Frame:
    """Wynik jednego losowania, gotowy do zapisania w dwóch plikach."""

    number: int
    seed: int
    sensor: Sensor
    pose: Pose
    reported_fx: float
    reported_fy: float
    fwhm: float
    points: list
    segments: list
    magnitude_limit: float


def flux_from_magnitude(magnitude: float) -> float:
    """Zamienia wielkość widomą na strumień zapisywany przy gwieździe."""

    return 10.0 ** (-0.4 * float(magnitude))


def share_count(count: int, fraction: float) -> int:
    """Ile sztuk daje udział `fraction` z `count`, z połówką zaokrągloną w górę."""

    if count < 0:
        raise ValueError("Liczba gwiazd nie może być ujemna.")
    return int(math.floor(count * float(fraction) + 0.5))


def check_field_bounds(field_min_deg: float, field_max_deg: float) -> tuple:
    """Sprawdza, że podana szerokość kadru jest przedziałem kątów w stopniach."""

    low = float(field_min_deg)
    high = float(field_max_deg)
    if not math.isfinite(low) or not math.isfinite(high) or low > high or low < 2.0 or high > 120.0:
        raise ValueError(
            "Szerokość kadru ma rosnąć i leżeć między 2 a 120 stopniami."
        )
    return low, high


def sample_field_radians(rng, field_min_deg: float, field_max_deg: float) -> float:
    """Losuje poziome pole widzenia"""

    low, high = check_field_bounds(field_min_deg, field_max_deg)
    focal_long = equivalent_mm_from_field(math.radians(low))
    focal_short = equivalent_mm_from_field(math.radians(high))
    log_focal = float(rng.uniform(math.log(focal_short), math.log(focal_long)))
    return horizontal_field_radians(math.exp(log_focal))


def choose_sensor(
    rng: np.random.Generator,
    field_min_deg: float = FIELD_MIN_DEG,
    field_max_deg: float = FIELD_MAX_DEG,
) -> Sensor:
    """Losuje szerokość kątową kadru i liczbę pikseli."""

    field = sample_field_radians(rng, field_min_deg, field_max_deg)
    width = int(rng.integers(WIDTH_MIN_PX, WIDTH_MAX_PX + 1))
    aspect_index = int(rng.integers(0, len(ASPECTS)))
    ratio_w, ratio_h = ASPECTS[aspect_index]
    height = int(round(width * ratio_h / ratio_w))
    if float(rng.random()) < PORTRAIT_PROBABILITY:
        width, height = height, width
    if width < 2 or height < 2:
        raise RuntimeError("Wylosowany kadr ma bok krótszy niż 2 piksele.")
    fx = focal_length_px(width, field)
    return Sensor(
        width=width,
        height=height,
        field_radians=field,
        fx=fx,
        fy=fx,
        cx=width / 2.0,
        cy=height / 2.0,
        equivalent_mm=equivalent_mm_from_field(field),
    )


def choose_pose(stars, vertex_hips, target_id: str, sensor: Sensor, rng) -> Pose:
    """Ustawia środek kadru przy gwieździe wybranej figury i losuje obrót."""

    available = [hip for hip in vertex_hips if hip in stars.hip_row]
    if not available:
        raise ValueError(
            f"Figura {target_id} nie ma gwiazdy jaśniejszej niż limit katalogu."
        )
    anchor_hip = int(available[int(rng.integers(0, len(available)))])
    anchor = stars.direction[stars.hip_row[anchor_hip]]
    half_width = sensor.field_radians / 2.0
    half_height = math.atan((sensor.height / 2.0) / sensor.fx)
    inscribed = min(half_width, half_height)
    step = float(rng.uniform(0.0, ANCHOR_DISK_FRACTION * inscribed))
    bearing = float(rng.uniform(0.0, 2.0 * math.pi))
    boresight = shift_direction(anchor, step, bearing)
    roll = float(rng.uniform(0.0, 2.0 * math.pi))
    rotation = camera_rotation(boresight, roll)
    ra_hours, dec_degrees = radec_from_direction(boresight)
    return Pose(
        boresight=boresight,
        ra_hours=ra_hours,
        dec_degrees=dec_degrees,
        roll_radians=roll,
        rotation=rotation,
        target_id=target_id,
        anchor_hip=anchor_hip,
    )


def stars_in_frame(stars, pose: Pose, sensor: Sensor):
    """Zwraca indeksy gwiazd katalogu, które wpadły w prostokąt, oraz piksele."""

    x, y, in_front = project_directions(
        stars.direction,
        pose.rotation,
        sensor.fx,
        sensor.fy,
        sensor.cx,
        sensor.cy,
    )
    mask = inside_frame(x, y, sensor.width, sensor.height, in_front)
    indices = np.flatnonzero(mask)
    return indices, x, y


def _catalog_record(stars, figures, index: int, x: float, y: float) -> PointRecord:
    """Składa rekord prawdziwej gwiazdy z wiersza katalogu i z piksela."""

    hip = int(stars.hip[index])
    magnitude = float(stars.magnitude[index])
    figure_ids = figures.members.get(hip, ()) if hip >= 0 else ()
    return PointRecord(
        x=float(x),
        y=float(y),
        flux=flux_from_magnitude(magnitude),
        saturation=0,
        hip=hip,
        ra_hours=float(stars.ra_hours[index]),
        dec_degrees=float(stars.dec_degrees[index]),
        magnitude=magnitude,
        noise=0,
        figure_ids=tuple(figure_ids),
    )


def _false_points(count: int, flux_low: float, flux_high: float, width: int, height: int, rng):
    """Dokłada punkty bez gwiazdy, równomiernie w prostokącie kadru."""

    made = []
    if count <= 0:
        return made
    log_low = math.log(flux_low)
    log_high = math.log(flux_high)
    for _ in range(count):
        if log_high == log_low:
            flux = flux_low
        else:
            flux = math.exp(float(rng.uniform(log_low, log_high)))
        made.append(
            PointRecord(
                x=float(rng.uniform(0.0, width)),
                y=float(rng.uniform(0.0, height)),
                flux=flux,
                saturation=0,
                hip=-1,
                ra_hours=None,
                dec_degrees=None,
                magnitude=None,
                noise=1,
                figure_ids=(),
            )
        )
    return made


def build_segments(points, figures):
    """Układa odcinki łamanych, których oba końce zostały na liście punktów."""

    hip_index = {}
    for index, point in enumerate(points):
        if point.noise or point.hip < 0:
            continue
        hip_index.setdefault(point.hip, index)
    segments = []
    for figure_index, figure_lines in enumerate(figures.lines):
        for line in figure_lines:
            previous = None
            for hip in line:
                if previous is not None and previous != hip:
                    start = hip_index.get(previous)
                    end = hip_index.get(hip)
                    if start is not None and end is not None and start != end:
                        segments.append((figure_index, start, end))
                previous = hip
    return segments


def make_frame(
    stars,
    figures,
    target_id: str,
    rng,
    number: int,
    seed: int,
    field_min_deg: float = FIELD_MIN_DEG,
    field_max_deg: float = FIELD_MAX_DEG,
) -> Frame:
    """Składa jeden kadr od losowania pola do listy punktów i etykiet.

    1. Losowany jest rozmiar kadru i poza. Szerokość kątowa jest ogniskową
       z logarytmu, między `field_min_deg` a `field_max_deg`. Środek stoi
       przy figurze `target_id`.
    2. Znajdowane są wszystkie gwiazdy katalogu w prostokącie, przy prawdziwej
       ogniskowej. Gwiazda kotwicząca musi zostać. Jeśli jej nie ma, rzut albo
       zapas koła wpisanego jest zły i kadr nie jest zapisywany.
    3. Dokładane jest 10% punktów szumu względem liczby prawdziwych gwiazd
       w prostokącie.
    """

    sensor = choose_sensor(rng, field_min_deg, field_max_deg)
    figure_index = figures.ids.index(target_id)
    pose = choose_pose(stars, figures.vertex_hips[figure_index], target_id, sensor, rng)
    indices, pixel_x, pixel_y = stars_in_frame(stars, pose, sensor)
    visible = [
        _catalog_record(stars, figures, int(index), float(pixel_x[index]), float(pixel_y[index]))
        for index in indices
    ]
    if not any(record.hip == pose.anchor_hip for record in visible):
        raise RuntimeError(
            "Gwiazda kotwicząca wypadła z kadru. "
            "Odsunięcie środka jest za duże albo rzut nie trzyma prostokąta."
        )

    in_frame = len(visible)
    false_count = share_count(in_frame, FALSE_POINT_FRACTION)
    true_flux = np.array([record.flux for record in visible], dtype=np.float64)
    flux_low = float(true_flux.min())
    flux_high = float(np.median(true_flux))
    kept = list(visible)
    kept.extend(_false_points(false_count, flux_low, flux_high, sensor.width, sensor.height, rng))
    kept = sorted(kept, key=lambda record: (-record.flux, record.y, record.x))
    segments = build_segments(kept, figures)
    return Frame(
        number=number,
        seed=seed,
        sensor=sensor,
        pose=pose,
        reported_fx=sensor.fx,
        reported_fy=sensor.fy,
        fwhm=0.0,
        points=kept,
        segments=segments,
        magnitude_limit=float(stars.magnitude_limit),
    )
