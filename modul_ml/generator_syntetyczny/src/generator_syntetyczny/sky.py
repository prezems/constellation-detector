"""Rzut kierunku gwiazdy na piksel kamery."""

import math

import numpy as np


FULL_FRAME_WIDTH_MM = 36.0


def horizontal_field_radians(equivalent_mm: float) -> float:
    """Poziome pole widzenia dla ekwiwalentu małoobrazkowego, w radianach.
        Wzór 2 * atan(36 / (2 * f)).
    """

    focal = float(equivalent_mm)
    if not math.isfinite(focal) or focal <= 0.0:
        raise ValueError("Ekwiwalent ogniskowej musi być dodatnią liczbą.")
    return 2.0 * math.atan(FULL_FRAME_WIDTH_MM / (2.0 * focal))


def equivalent_mm_from_field(field_radians: float) -> float:
    """Ekwiwalent w milimetrach, który daje podane poziome pole."""

    half = float(field_radians) / 2.0
    if half <= 0.0 or half >= math.pi / 2.0:
        raise ValueError("Poziome pole musi leżeć między zerem a 180 stopniami.")
    return (FULL_FRAME_WIDTH_MM / 2.0) / math.tan(half)


def focal_length_px(width: int, field_radians: float) -> float:
    """Ogniskowa w pikselach: (szerokość / 2) / tan(pole / 2)."""

    if width < 2:
        raise ValueError("Szerokość kadru musi mieć co najmniej 2 piksele.")
    half = float(field_radians) / 2.0
    if half <= 0.0 or half >= math.pi / 2.0:
        raise ValueError("Poziome pole musi leżeć między zerem a 180 stopniami.")
    return (width / 2.0) / math.tan(half)


def radec_from_direction(direction) -> tuple:
    """Odtwarza godziny rektascensji i stopnie deklinacji z wektora."""

    x = float(direction[0])
    y = float(direction[1])
    z = float(direction[2])
    ra = math.atan2(y, x)
    if ra < 0.0:
        ra += 2.0 * math.pi
    z = min(1.0, max(-1.0, z))
    dec = math.asin(z)
    ra_hours = ra * (12.0 / math.pi)
    dec_degrees = dec * (180.0 / math.pi)
    return ra_hours, dec_degrees


def shift_direction(direction, step_radians: float, bearing_radians: float) -> np.ndarray:
    """Przesuwa kierunek po sferze o podany kąt w podaną stronę."""

    start = np.asarray(direction, dtype=np.float64)
    start = start / np.linalg.norm(start)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(reference, start))) > 0.9:
        reference = np.array([1.0, 0.0, 0.0])
    east = np.cross(reference, start)
    east = east / np.linalg.norm(east)
    north = np.cross(start, east)
    horizontal = math.cos(bearing_radians) * east + math.sin(bearing_radians) * north
    moved = start * math.cos(step_radians) + horizontal * math.sin(step_radians)
    return moved / np.linalg.norm(moved)


def camera_rotation(boresight, roll_radians: float) -> np.ndarray:
    """Macierz 3×3 z układu katalogu do układu kamery."""

    forward = np.asarray(boresight, dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    parallel = _plane_reference(forward)
    up = parallel / np.linalg.norm(parallel)
    down = -up
    right = np.cross(down, forward)
    right = right / np.linalg.norm(right)
    cosine = math.cos(roll_radians)
    sine = math.sin(roll_radians)
    x_axis = cosine * right + sine * down
    y_axis = -sine * right + cosine * down
    return np.stack((x_axis, y_axis, forward), axis=0)


def _plane_reference(forward: np.ndarray) -> np.ndarray:
    """Kierunek „w górę” przed obrotem, leżący w płaszczyźnie kadru."""

    north = np.array([0.0, 0.0, 1.0])
    parallel = north - float(np.dot(north, forward)) * forward
    if np.linalg.norm(parallel) >= 1e-8:
        return parallel
    equinox = np.array([1.0, 0.0, 0.0])
    parallel = equinox - float(np.dot(equinox, forward)) * forward
    if np.linalg.norm(parallel) >= 1e-8:
        return parallel
    spare = np.array([0.0, 1.0, 0.0])
    return spare - float(np.dot(spare, forward)) * forward


def project_directions(directions, rotation, fx, fy, cx, cy):
    """Rzuca wiele kierunków katalogowych na piksele."""

    camera = np.asarray(directions, dtype=np.float64) @ np.asarray(rotation, dtype=np.float64).T
    depth = camera[:, 2]
    in_front = depth > 1e-8
    safe = np.where(in_front, depth, 1.0)
    x = float(fx) * (camera[:, 0] / safe) + float(cx)
    y = float(fy) * (camera[:, 1] / safe) + float(cy)
    return x, y, in_front


def inside_frame(x, y, width: int, height: int, in_front) -> np.ndarray:
    """Które rzuty leżą w prostokącie kadru."""

    return (
        np.asarray(in_front, dtype=bool)
        & (x >= 0.0)
        & (x < float(width))
        & (y >= 0.0)
        & (y < float(height))
    )
