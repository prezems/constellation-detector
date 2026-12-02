"""Wczytanie pliku do kadru, na którym wolno mierzyć gwiazdy.

Kolejność jest wiążąca: najpierw dozwolone metadane, potem obrót pikseli
według EXIF, potem macierz kamery na obróconym kadrze, na końcu linearyzacja.
GPS, kompas, azymut i rozdzielczość druku nie są czytane.
"""

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from PIL.ExifTags import IFD
from pillow_heif import register_heif_opener

from model_a.preprocess.camera import camera_matrix
from model_a.preprocess.linearize import srgb_to_linear
from model_a.preprocess.profile import assess_profile
from model_a.types import InputImage, SourceError

# SPOZA: wtyczka pillow-heif. Pillow sam plików HEIC i HEIF nie otwiera.
register_heif_opener()

_ORIENTATION = 274  # SPOZA: numer tagu EXIF Orientation (0x0112), CIPA DC-008 / EXIF 2.3.
_FOCAL_35_MM = 41989  # SPOZA: numer tagu EXIF FocalLengthIn35mmFilm (0xA405), w pod-IFD Exif.
_FORMATS = {
    "JPEG": "jpeg",
    "MPO": "jpeg",
    "PNG": "png",
    "WEBP": "webp",
    "BMP": "bmp",
    "TIFF": "tiff",
    "HEIF": "heif",
    "HEIC": "heif",
}


def _open_image(source) -> Image.Image:
    """Otwiera ścieżkę, bajty albo obiekt z metodą `read` jako obraz Pillow.

    Rzuca `SourceError`, gdy plik nie jest rozpoznanym obrazem.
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
    """Zwraca tag orientacji z pliku, zanim wtyczka HEIF nadpisze go jedynką.

    Pillow-heif przy otwarciu wpisuje w EXIF orientację 1, a poprzednią
    wartość chowa w `original_orientation`. Odczyt samego tagu widziałby
    wtedy kadr już wyprostowany i nie obróciłby pliku, który ma obrót
    wyłącznie w EXIF. Wartość spoza 1–8 jest traktowana jak brak obrotu.
    """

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
    """Mówi, czy dekoder HEIF oddał piksele już po obrocie kontenera.

    iPhone zapisuje ten sam obrót dwa razy: w pudełku `irot` albo `imir`
    oraz w tagu EXIF. Libheif stosuje pudełko przy dekodowaniu, więc
    szerokość i wysokość są już takie jak na wyświetlaczu. Drugie
    zastosowanie tagu położyłoby portret na boku. Brak kontenera HEIF,
    albo kontener bez obrotu, zostawia obrót samemu tagowi, jak w JPEG.
    """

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
    """Czyta ekwiwalent ogniskowej 35 mm. Zero i brak tagu dają pusty wynik.

    Tag leży w podkatalogu Exif. Gdy biblioteka nie umie go otworzyć,
    funkcja próbuje jeszcze głównego katalogu i w razie porażki zwraca `None`.
    """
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


def _gamma(info: dict) -> float | None:
    """Czyta gammę zapisaną przy obrazie. Brak albo zły zapis daje `None`."""
    raw = info.get("gamma")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def load_image(source: bytes | bytearray | str | Path) -> InputImage:
    """Obraca piksele według tagu orientacji i zostawia tylko dozwolone metadane.

    `source` to ścieżka, bajty pliku albo obiekt z metodą `read`.
    Przyjmowane są JPEG, PNG, WebP, BMP, TIFF oraz HEIC i HEIF.
    Z EXIF używane są wyłącznie orientacja i ekwiwalent ogniskowej 35 mm.
    Gdy kontener HEIF już obrócił piksele, tag nie jest stosowany drugi raz.
    Kadr o krótszym boku poniżej 32 pikseli albo bez trzech kanałów jest błędem.
    Gdy profil nie pozwala na krzywą sRGB, `linear` jest puste, a `refusal`
    ma wartość `profil`. Macierz kamery i tak jest liczona, jeśli ekwiwalent był.
    """
    handle = _open_image(source)
    try:
        exif = handle.getexif()
        equivalent = _equivalent_focal_length(exif)
        orientation = _recorded_orientation(handle, exif)
        if not _heif_pixels_already_turned(handle) and orientation not in (0, 1):
            exif[_ORIENTATION] = orientation
        icc = handle.info.get("icc_profile")
        if isinstance(icc, str):
            icc = None
        gamma = _gamma(handle.info)
        has_srgb_chunk = "srgb" in handle.info
        file_format = _FORMATS.get(handle.format or "", (handle.format or "").lower())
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

    profile = assess_profile(
        icc=icc if isinstance(icc, (bytes, bytearray)) else None,
        has_srgb_chunk=has_srgb_chunk,
        gamma=gamma,
        file_format=file_format,
    )
    camera = camera_matrix(int(encoded.shape[1]), int(encoded.shape[0]), equivalent)
    if not profile.allowed:
        code_max = int(np.iinfo(encoded.dtype).max) if np.issubdtype(encoded.dtype, np.integer) else 255
        return InputImage(
            encoded=encoded,
            linear=None,
            code_max=code_max,
            profile=profile,
            camera=camera,
            orientation=orientation,
            refusal="profil",
        )

    code_max = int(np.iinfo(encoded.dtype).max) if np.issubdtype(encoded.dtype, np.integer) else 1
    if code_max <= 0:
        raise SourceError("Zakres kodu obrazu jest pusty.")
    # SPOZA: procedura modelu, sekcja 1.3, wartości 0–1. Dla 8 bitów dzieli się przez 255; tu przez maksimum typu.
    normalized = encoded.astype(np.float32) / np.float32(code_max)
    return InputImage(
        encoded=encoded,
        linear=srgb_to_linear(normalized),
        code_max=code_max,
        profile=profile,
        camera=camera,
        orientation=orientation,
        refusal="",
    )


def preview_jpeg(image: InputImage, quality: int = 80) -> bytes:
    """Zwraca JPEG kadru po obrocie, bez bloku EXIF.

    Służy tylko do rysowania znaczników na tym samym układzie pikseli,
    w którym detektor podał współrzędne. Metadane źródła nie są kopiowane.
    """
    buffer = io.BytesIO()
    Image.fromarray(image.encoded, mode="RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()
