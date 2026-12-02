import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from model_a import analyze, load_image, to_text
from model_a.config import Config
from model_a.detect.find import drop_lamp_line, merge_close
from model_a.types import StarPoint

ROOT = Path(__file__).resolve().parents[3]
PHONE = ROOT / "dane" / "przykladowe_zdjecia" / "IMG_9851.jpeg"
DATASET = ROOT / "dane" / "Constellation Datasest" / "stars" / "34.png"


def test_horizontal_lamp_line_goes_and_the_arc_stays():
    """Gęsta pozioma linia jasnych punktów schodzi, a łuk gwiazd zostaje.

    Dwanaście lamp na 800 pikselach spełnia odstęp, nachylenie, liczbę,
    rozpiętość i trzy sektory. Łuk jest słabszy i nie leży na tej prostej.
    Zostaje 24 punkty łuku, więc filtr się nie wycofuje.
    """

    width = 800
    lamps = [
        StarPoint(x=30.0 + index * 60.0, y=120.0, flux=500.0 - index, saturation=0)
        for index in range(12)
    ]
    arc = [
        StarPoint(x=80.0 + index * 25.0, y=240.0 + index * index * 2.0, flux=20.0 - index * 0.2, saturation=0)
        for index in range(24)
    ]
    points = sorted(lamps + arc, key=lambda point: (-point.flux, point.y, point.x))
    kept = drop_lamp_line(points, width)
    assert len(kept) == 24
    assert all(point.flux < 100.0 for point in kept)


def test_lamp_line_is_kept_when_too_few_points_would_remain():
    """Wycięcie, po którym zostałoby mniej niż 24 punkty, jest cofane."""

    width = 800
    lamps = [
        StarPoint(x=30.0 + index * 60.0, y=120.0, flux=500.0 - index, saturation=0)
        for index in range(12)
    ]
    kept = drop_lamp_line(lamps, width)
    assert kept == lamps


def _srgb(linear: np.ndarray) -> np.ndarray:
    """Koduje liniowe zliczenia z przedziału 0–1 do bajtów krzywej sRGB.

    sRGB jest profilem barwnym, którego odwrotność detektor stosuje przy pomiarze."""
    values = np.clip(linear, 0, 1)
    encoded = np.empty_like(values)
    small = values <= 0.0031308
    encoded[small] = values[small] * 12.92
    encoded[~small] = 1.055 * np.power(values[~small], 1.0 / 2.4) - 0.055
    return np.clip(np.rint(encoded * 255), 0, 255).astype(np.uint8)


def _star(rgb: np.ndarray, y: float, x: float, amplitude: float, sigma: float = 1.6) -> None:
    """Dodaje do obrazu plamę Gaussa o podanej amplitudzie, wspólnej dla trzech kanałów."""
    radius = int(np.ceil(4 * sigma))
    y0, y1 = max(0, int(y) - radius), min(rgb.shape[0], int(y) + radius + 1)
    x0, x1 = max(0, int(x) - radius), min(rgb.shape[1], int(x) + radius + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    profile = amplitude * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma**2))
    rgb[y0:y1, x0:x1] += profile[:, :, None]


def _png(linear_rgb: np.ndarray) -> bytes:
    """Zapisuje liniowy obraz RGB jako bajty pliku PNG po krzywej sRGB."""
    buffer = io.BytesIO()
    Image.fromarray(_srgb(linear_rgb), mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _near(points, y, x, tolerance=3.5) -> int:
    """Liczy, ile wykrytych punktów leży w tolerancji pikseli od podanego miejsca."""
    return sum(1 for point in points if abs(point.y - y) <= tolerance and abs(point.x - x) <= tolerance)


def test_merge_keeps_the_brighter_of_a_pair():
    """Scalenie pary bliższej niż próg zostawia punkt o większym strumieniu."""
    points = [
        StarPoint(0, 0, 2.0, 0),
        StarPoint(1.5, 0, 5.0, 0),
        StarPoint(40, 40, 1.0, 0),
    ]
    chosen = merge_close(points, distance=4)
    assert len(chosen) == 2
    assert chosen[0].flux == 5.0


def test_stars_stay_cloud_cable_and_streak_drop():
    """Gwiazdy zostają, a chmura, poziomy kabel i smuga nie wchodzą do listy punktów."""
    rng = np.random.default_rng(1)
    rgb = np.zeros((480, 480, 3), dtype=np.float64)
    rgb[:, :, 0] = 0.02
    rgb[:, :, 1] = 0.025
    rgb[:, :, 2] = 0.045
    rgb += rng.normal(0, 0.0015, rgb.shape)

    stars = [(70, 60), (80, 200), (160, 90), (220, 300), (300, 140), (360, 240)]
    for y, x in stars:
        _star(rgb, y, x, 0.55)
    _star(rgb, 120, 400, 0.7)
    _star(rgb, 122, 401, 0.35)

    yy, xx = np.mgrid[0:480, 0:480]
    cloud = np.exp(-((yy - 40) ** 2 + (xx - 400) ** 2) / (2 * 36**2))
    rgb[:, :, 0] += 0.25 * cloud + rng.normal(0, 0.01, cloud.shape) * cloud
    rgb[:, :, 1] += 0.18 * cloud
    rgb[:, :, 2] += 0.015 * cloud

    rgb[400:403, 40:440, 0] += 0.45
    rgb[400:403, 40:440, 1] += 0.28
    rgb[400:403, 40:440, 2] += 0.02

    streak = np.exp(-((yy - 250) ** 2) / (2 * 1.3**2) - ((xx - 80) ** 2) / (2 * 14**2))
    rgb += 0.35 * streak[:, :, None]

    result = analyze(_png(np.clip(rgb, 0, 1)))
    assert result.refusal == ""
    assert result.camera is None
    found = sum(_near(result.points, y, x) > 0 for y, x in stars)
    assert found >= 5
    assert _near(result.points, 121, 400, tolerance=6) <= 1
    assert all(not (point.y < 70 and point.x > 370) for point in result.points)
    on_cable = [point for point in result.points if abs(point.y - 401) <= 4 and 40 <= point.x <= 440]
    assert len(on_cable) <= 1
    on_streak = [point for point in result.points if abs(point.y - 250) <= 8 and abs(point.x - 80) <= 20]
    assert len(on_streak) <= 1
    text = to_text(result)
    assert "punkty: x y flux saturacja" in text
    assert f"liczba: {len(result.points)}" in text


def test_ceiling_truncates_the_list():
    """Sufit liczby punktów zostawia tylko tyle najjaśniejszych, ile podano w konfiguracji."""
    rgb = np.zeros((360, 360, 3), dtype=np.float64)
    rgb[:] = (0.02, 0.025, 0.04)
    for index, (y, x) in enumerate(((40, 40), (40, 180), (40, 300), (180, 60), (180, 220), (300, 160))):
        _star(rgb, y, x, 0.3 + 0.08 * index)
    result = analyze(_png(rgb), config=Config(ceiling=3))
    assert len(result.points) == 3
    assert result.points == sorted(result.points, key=lambda point: point.flux, reverse=True)


def test_phone_has_display_p3_and_matrix():
    """Zdjęcie telefonu ma profil Display P3, obrót 6 i macierz kamery o fx 2688.

    Display P3 jest profilem barwnym, który detektor przyjmuje obok sRGB."""
    image = load_image(PHONE)
    assert image.profile.name == "display_p3"
    assert image.profile.allowed
    assert image.orientation == 6
    assert image.width == 3024
    assert image.height == 4032
    assert image.camera is not None
    assert abs(image.camera.fx - 2688) < 1
    assert abs(image.camera.cx - 1512) < 0.1
    assert abs(image.camera.cy - 2016) < 0.1


@pytest.mark.skipif(
    not DATASET.exists(),
    reason=(
        "Tego kadru nie ma w tym drzewie. "
        "Zbiór ćwiczeń nie wchodzi do publikowanego repozytorium."
    ),
)
def test_dataset_png_is_srgb_without_camera():
    """Plik PNG ze zbioru ćwiczeń jest traktowany jako sRGB i nie ma ogniskowej."""
    image = load_image(DATASET)
    assert image.profile.allowed
    assert image.profile.name == "srgb"
    assert image.camera is None
    assert image.refusal == ""


def test_phone_frame_skips_the_cable():
    """Na zdjęciu telefonu z kablem detektor nie kładzie punktów na linii kabla."""
    path = ROOT / "dane" / "przykladowe_zdjecia" / "IMG_9853.jpeg"
    result = analyze(path)
    assert result.refusal == ""
    assert 80 <= len(result.points) <= 220
    assert result.camera is not None
    text = to_text(result)
    assert "kamera: 2688.0000 2688.0000 1512.0000 2016.0000" in text
    assert f"liczba: {len(result.points)}" in text
    assert all(abs(point.y - 3396) > 6 for point in result.points)


@pytest.mark.skipif(
    not DATASET.exists(),
    reason=(
        "Tego kadru nie ma w tym drzewie. "
        "Zbiór ćwiczeń nie wchodzi do publikowanego repozytorium."
    ),
)
def test_clean_dataset_returns_hundreds_of_stars():
    """Czysty kadr ze zbioru ćwiczeń, bez odmowy profilu, zwraca setki punktów."""
    result = analyze(DATASET)
    assert result.refusal == ""
    assert result.camera is None
    assert 400 <= len(result.points) <= 1000
