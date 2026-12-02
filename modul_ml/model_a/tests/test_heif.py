import io
from pathlib import Path

import numpy as np
from PIL import Image
from PIL.ExifTags import IFD

from model_a.preprocess.load import load_image

ROOT = Path(__file__).resolve().parents[3]
PHOTOS = ROOT / "dane" / "przykladowe_zdjecia"
_ORIENTATION = 274
_FOCAL_35_MM = 41989


def _marked(width: int, height: int, orientation: int, focal: int) -> Image.Image:
    """Buduje mały kadr z dwoma rogami i tagiem orientacji oraz ogniskowej."""

    image = Image.new("RGB", (width, height), (8, 8, 8))
    pixels = image.load()
    pixels[0, 0] = (255, 0, 0)
    pixels[width - 1, height - 1] = (0, 0, 255)
    exif = image.getexif()
    exif[_ORIENTATION] = orientation
    exif.get_ifd(IFD.Exif)[_FOCAL_35_MM] = focal
    image.info["exif"] = exif.tobytes()
    return image


def _save(image: Image.Image, file_format: str) -> bytes:
    """Zapisuje kadr do bajtów wybranego formatu, razem z blokiem EXIF."""

    buffer = io.BytesIO()
    image.save(buffer, format=file_format, exif=image.getexif())
    return buffer.getvalue()


def test_heif_with_only_exif_orientation_matches_jpeg():
    """HEIF bez obrotu w kontenerze ma wyjść tak samo jak JPEG z tym samym tagiem.

    Dekoder HEIF zeruje tag orientacji przy otwarciu. Wczytanie ma go
    przywrócić, obrócić piksele i zachować ekwiwalent ogniskowej.
    """

    image = _marked(64, 40, orientation=6, focal=24)
    jpeg = load_image(_save(image, "JPEG"))
    heif = load_image(_save(image, "HEIF"))
    assert heif.orientation == jpeg.orientation == 6
    assert heif.width == jpeg.width == 40
    assert heif.height == jpeg.height == 64
    assert _red_corner(heif.encoded) == _red_corner(jpeg.encoded)
    assert heif.refusal == ""
    assert heif.camera is not None
    assert jpeg.camera is not None
    assert abs(heif.camera.fx - jpeg.camera.fx) < 1e-6


def _red_corner(encoded: np.ndarray) -> tuple[int, int]:
    """Zwraca piksel, w którym czerwień najbardziej odstaje od zieleni.

    Zapis JPEG i HEIF jest stratny, więc porównanie całego kadru nic nie mówi.
    Róg pomalowany na czerwono zostaje najczerwieńszym miejscem po obu zapisach.
    """

    red = encoded[:, :, 0].astype(np.int16) - encoded[:, :, 1].astype(np.int16)
    index = int(np.argmax(red))
    width = encoded.shape[1]
    return index % width, index // width


def test_phone_heic_keeps_display_orientation_and_focal_length():
    """iPhone zapisuje obrót w kontenerze i drugi raz w EXIF.

    Po wczytaniu kadr ma zostać portretem 3024×4032, nie wrócić do układu
    matrycy. Ekwiwalent 24 mm na dłuższym boku 4032 daje ogniskową 2688 px.
    """

    image = load_image(PHOTOS / "IMG_5062.heic")
    assert image.orientation == 6
    assert image.width == 3024
    assert image.height == 4032
    assert image.profile.name == "display_p3"
    assert image.profile.allowed
    assert image.refusal == ""
    assert image.linear is not None
    assert image.camera is not None
    assert abs(image.camera.fx - 2688) < 1
    assert abs(image.camera.cx - 1512) < 0.1
    assert abs(image.camera.cy - 2016) < 0.1


def test_phone_heic_without_icc_is_measured():
    """HEIC bez profilu ICC nie jest odmową. Telefon i tak koduje go jak zdjęcie."""

    image = load_image(PHOTOS / "IMG_3284.heic")
    assert image.orientation == 6
    assert image.width == 1536
    assert image.height == 2048
    assert image.profile.name == "brak"
    assert image.profile.allowed
    assert image.refusal == ""
    assert image.camera is not None


def test_phone_heic_with_apple_wide_color_profile_is_measured():
    """Profil „Apple Wide Color Sharing” jest nazwą Display P3 w pliku HEIC."""

    image = load_image(PHOTOS / "IMG_9799.heic")
    assert image.orientation == 6
    assert image.width == 1200
    assert image.height == 1600
    assert image.profile.name == "display_p3"
    assert image.profile.allowed
    assert image.refusal == ""
    assert image.camera is not None
