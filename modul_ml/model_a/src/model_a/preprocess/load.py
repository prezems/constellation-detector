"""Wczytanie pliku do kadru, na którym wolno mierzyć gwiazdy."""

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from PIL.ExifTags import IFD
from pillow_heif import register_heif_opener

from model_a.preprocess.camera import camera_matrix
from model_a.types import InputImage, SourceError

# SPOZA: wtyczka pillow-heif. Pillow sam plików HEIC i HEIF nie otwiera.
register_heif_opener()

_ORIENTATION = 274  # SPOZA: numer tagu EXIF Orientation (0x0112), CIPA DC-008 / EXIF 2.3.
_FOCAL_35_MM = 41989  # SPOZA: numer tagu EXIF FocalLengthIn35mmFilm (0xA405), w pod-IFD Exif.


def _open_image(source) -> Image.Image:
    """Otwiera ścieżkę, bajty albo obiekt z metodą `read` jako obraz Pillow.
        Zwraca `SourceError`, gdy plik nie jest rozpoznanym obrazem.
    """
    try:
        if isinstance(source, (bytes, bytearray)):
            handle = Image.open(io.BytesIO(source))
        elif hasattr(source, "read"):
            handle = Image.open(io.BytesIO(source.read()))
        else:
            handle = Image.open(source)
        handle._constellation_heif_turned = _heif_pixels_already_turned(handle)
        handle.load()
        return handle
    except (OSError, ValueError, Image.UnidentifiedImageError) as error:
        raise SourceError("Nie da się odczytać obrazu.") from error


def _recorded_orientation(handle: Image.Image, exif) -> int:
    """Zwraca tag orientacji z pliku, zanim wtyczka HEIF nadpisze go jedynką."""

    stored = handle.info.get("original_orientation")
    if isinstance(stored, int) and not isinstance(stored, bool) and 1 <= stored <= 8:
        return stored
    try:
        number = int(exif.get(_ORIENTATION, 1) or 1)
    except (TypeError, ValueError):
        return 1
    if number < 1 or number > 8:
        return 1
    return number


def _heif_pixels_already_turned(handle: Image.Image) -> bool:
    """Mówi, czy dekoder HEIF oddał piksele już po obrocie kontenera."""

    heif_file = getattr(handle, "_heif_file", None)
    if heif_file is None:
        return bool(getattr(handle, "_constellation_heif_turned", False))
    try:
        frame = heif_file[handle.tell()]
        transformations = frame._c_image.transformations
    except (AttributeError, IndexError, TypeError, ValueError):
        return False
    for item in transformations:
        if not item:
            continue
        kind = item[0]
        if kind == "imir":
            return True
        if kind != "irot" or len(item) < 2:
            continue
        try:
            angle = int(item[1])
        except (TypeError, ValueError):
            continue
        if angle % 360 != 0:
            return True
    return False


def _equivalent_focal_length(exif) -> float | None:
    """Czyta ekwiwalent ogniskowej 35 mm."""
    try:
        ifd = exif.get_ifd(IFD.Exif)
    except (KeyError, ValueError, AttributeError):
        ifd = {}
    value = ifd.get(_FOCAL_35_MM)
    if value is None:
        value = exif.get(_FOCAL_35_MM)
    if value in (None, 0):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return number


def load_image(source: bytes | bytearray | str | Path) -> InputImage:
    """Obraca piksele według tagu orientacji i zostawia tylko dozwolone metadane."""
    handle = _open_image(source)
    try:
        exif = handle.getexif()
        equivalent = _equivalent_focal_length(exif)
        orientation = _recorded_orientation(handle, exif)
        if not _heif_pixels_already_turned(handle) and orientation not in (0, 1):
            exif[_ORIENTATION] = orientation
        # SPOZA: wywołanie Pillow. Osiem orientacji EXIF realizuje biblioteka; tabeli obrotów tu nie ma.
        turned = ImageOps.exif_transpose(handle)
        if turned is None:
            turned = handle
        if turned.mode != "RGB":
            turned = turned.convert("RGB")
        encoded = np.array(turned, copy=True)
    finally:
        handle.close()

    if encoded.ndim != 3 or encoded.shape[2] != 3:
        raise SourceError("Obraz musi mieć trzy kanały.")
    if min(encoded.shape[0], encoded.shape[1]) < 32:
        raise SourceError("Kadr jest za mały.")

    camera = camera_matrix(
        int(encoded.shape[1]), int(encoded.shape[0]), equivalent or 24.0
    )
    return InputImage(
        encoded=encoded,
        camera=camera,
    )


def preview_jpeg(image: InputImage, quality: int = 80) -> bytes:
    """Zwraca JPEG kadru po obrocie, bez bloku EXIF."""
    buffer = io.BytesIO()
    Image.fromarray(image.encoded, mode="RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()
