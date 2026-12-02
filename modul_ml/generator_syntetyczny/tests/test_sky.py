"""Rzut otworkowy: kąt z katalogu wraca z piksela, a skala przy rogu jest tangensem."""

import math

import numpy as np
import pytest

from generator_syntetyczny.sky import (
    camera_rotation,
    focal_length_px,
    horizontal_field_radians,
    inside_frame,
    project_directions,
    radec_from_direction,
    rays_from_pixels,
    shift_direction,
)
from generator_syntetyczny.catalog import directions_from_radec


def _angle(first, second) -> float:
    """Zwraca kąt w radianach między dwoma kierunkami, obcięty do zakresu arcus cosinus."""
    dot = float(np.dot(first, second))
    dot = min(1.0, max(-1.0, dot))
    return math.acos(dot)


def test_twenty_four_millimetres_on_4032_px_is_2688():
    # Procedura: ekwiwalent 24 mm i szerokość 4032 dają fx = 2688.
    # Model A przy poziomym kadrze wychodzi w to samo. Tu 36 mm jest
    # szerokością, nie dłuższym bokiem.
    """Ogniskowa ekwiwalentna 24 mm przy szerokości 4032 pikseli daje fx równe 2688.

    Pionowy bok 3000 pikseli przy tym samym polu daje 2000, nie ogniskową z dłuższego boku."""
    field = horizontal_field_radians(24.0)
    fx = focal_length_px(4032, field)
    assert fx == pytest.approx(2688.0, abs=1e-9)
    portrait = focal_length_px(3000, field)
    assert portrait == pytest.approx(2000.0, abs=1e-9)


def test_hours_to_degrees_factor_is_fifteen():
    # Jedna godzina rektascensji to 15 stopni, nie jeden stopień.
    """Jedna godzina rektascensji jest piętnastoma stopniami, nie jednym stopniem."""
    vector = directions_from_radec([1.0], [0.0])[0]
    ra_hours, dec = radec_from_direction(vector)
    assert ra_hours == pytest.approx(1.0, abs=1e-9)
    assert dec == pytest.approx(0.0, abs=1e-9)
    assert _angle(vector, np.array([1.0, 0.0, 0.0])) == pytest.approx(math.radians(15.0), abs=1e-9)


def test_rotation_is_proper_and_roundtrips():
    """Macierz obrotu ma wyznacznik jeden i po złożeniu z odwrotnością wraca do identyczności."""
    rng = np.random.default_rng(3)
    for boresight in (
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, -1.0]),
        rng.normal(size=3),
    ):
        rotation = camera_rotation(boresight, roll_radians=0.4)
        assert abs(np.linalg.det(rotation) - 1.0) < 1e-9
        identity = rotation @ rotation.T
        assert np.allclose(identity, np.eye(3), atol=1e-9)


def test_center_pixel_is_the_boresight_and_north_is_up():
    """Środkowy piksel jest osią patrzenia, a przy obrocie zero północ jest w górę kadru."""
    width, height = 1000, 800
    field = math.radians(60.0)
    fx = focal_length_px(width, field)
    cx, cy = width / 2.0, height / 2.0
    boresight = np.array([1.0, 0.0, 0.0])
    rotation = camera_rotation(boresight, roll_radians=0.0)
    ahead = project_directions(boresight.reshape(1, 3), rotation, fx, fx, cx, cy)
    assert ahead[0][0] == pytest.approx(cx, abs=1e-6)
    assert ahead[1][0] == pytest.approx(cy, abs=1e-6)

    # 15° na północ od równika, rektascensja 0. Ma być nad środkiem (mniejszy y).
    north = directions_from_radec([0.0], [15.0])
    x, y, in_front = project_directions(north, rotation, fx, fx, cx, cy)
    assert bool(in_front[0])
    assert y[0] < cy
    assert abs(x[0] - cx) < 1e-6

    # 15° na wschód. Przy północy u góry wschód jest po lewej.
    east = directions_from_radec([1.0], [0.0])
    x, y, in_front = project_directions(east, rotation, fx, fx, cx, cy)
    assert bool(in_front[0])
    assert x[0] < cx
    assert abs(y[0] - cy) < 1e-6


def test_gnomonic_radius_is_tangent_not_the_angle_itself():
    # Gwiazda 30° od osi. Piksel = fx * tan(30°). Rzut „równomierny w kącie”
    # dałby fx * 30° w radianach i solver, odwracając K, dostałby inny kąt.
    """Odległość piksela od środka przy kącie od osi jest fx razy tangens tego kąta, nie sam kąt."""
    width = 2000
    fx = 1500.0
    cx = cy = 1000.0
    rotation = camera_rotation(np.array([1.0, 0.0, 0.0]), 0.0)
    right = rotation[0]
    forward = rotation[2]
    direction = math.cos(math.radians(30.0)) * forward + math.sin(math.radians(30.0)) * right
    direction = direction / np.linalg.norm(direction)
    x, y, in_front = project_directions(direction.reshape(1, 3), rotation, fx, fx, cx, cy)
    assert bool(in_front[0])
    radius = math.hypot(x[0] - cx, y[0] - cy)
    assert radius == pytest.approx(fx * math.tan(math.radians(30.0)), abs=1e-6)
    assert abs(radius - fx * math.radians(30.0)) > 50.0

    ray = rays_from_pixels(x, y, fx, fx, cx, cy)[0]
    catalog = ray @ rotation
    assert _angle(catalog, direction) < 1e-8


def test_star_behind_the_camera_is_not_inside_the_frame():
    """Gwiazda za aparatem, o składowej Z niedodatniej, nie leży w prostokącie kadru."""
    rotation = camera_rotation(np.array([1.0, 0.0, 0.0]), 0.0)
    behind = np.array([[-1.0, 0.0, 0.0]])
    x, y, in_front = project_directions(behind, rotation, 1000.0, 1000.0, 500.0, 400.0)
    mask = inside_frame(x, y, 1000, 800, in_front)
    assert not bool(mask[0])


def test_shift_by_zero_stays_put():
    """Przesunięcie kierunku o kąt zero zostawia ten sam wektor."""
    start = np.array([0.2, 0.3, 0.9])
    start = start / np.linalg.norm(start)
    moved = shift_direction(start, 0.0, 1.2)
    assert _angle(start, moved) < 1e-12
