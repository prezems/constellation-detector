"""Odczyt pliku punktów Modelu A."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    """Jedna detekcja, w tej kolejności, w jakiej stała w pliku."""

    x: float
    y: float
    flux: float
    saturation: int


@dataclass(frozen=True)
class FramePoints:
    """Macierz kamery i punkty odczytane z jednego pliku."""

    camera: tuple[float, float, float, float] | None
    points: tuple[Point, ...]
    width: int = 0
    height: int = 0


def read_model_a(text: str) -> FramePoints:
    """Czyta kontrakt `model_a 1` i oddaje macierz oraz punkty."""

    # BOM jest znakiem U+FEFF. splitlines go nie usuwa, więc ściągam go
    # zanim porównam baner.
    if text.startswith("\ufeff"):
        text = text[1:]
    # splitlines zdejmuje LF i CRLF. Ten sam plik da się czytać na obu systemach.
    lines = text.splitlines()
    if not lines or lines[0].strip() != "model_a 1":
        raise ValueError("To nie jest plik modelu A w wersji 1.")

    header: dict[str, str] = {}
    points: list[Point] = []
    # Do linii `punkty:` czytamy nagłówek. Od niej w dół same gwiazdy.
    reading_points = False
    for line in lines[1:]:
        if line.startswith("punkty:"):
            if reading_points:
                raise ValueError("Plik ma dwie sekcje punktów.")
            # Dokładna treść odcina plik, który ma punkty w innym układzie kolumn.
            if line.strip() != "punkty: x y flux saturacja":
                raise ValueError("Sekcja punktów nie ma układu x y flux saturacja.")
            reading_points = True
            continue
        if not reading_points:
            header[_header_key(line, header)] = _header_value(line)
            continue
        # Pusta linia między gwiazdami nie jest punktem i nie wlicza się do `liczba`.
        if not line.strip():
            continue
        points.append(_point(line))

    if not reading_points:
        raise ValueError("Brak sekcji punktów.")
    if "liczba" not in header:
        raise ValueError("Brak pola liczba.")
    try:
        declared = int(header["liczba"])
    except ValueError as error:
        raise ValueError("Pole liczba nie jest całkowite.") from error
    if declared != len(points):
        raise ValueError("Pole liczba nie zgadza się z liczbą wierszy punktów.")
    # Brak klucza `kamera` traktuję tak jak puste pole: macierzy nie ma.
    # Szerokość i wysokość są środkiem obrazu, gdy ogniskowej w pliku nie ma
    # i siatka pola ma sama przyjąć środek kadru.
    return FramePoints(
        camera=_camera(header.get("kamera", "")),
        points=tuple(points),
        width=_size(header, "szerokosc"),
        height=_size(header, "wysokosc"),
    )


def _size(header: dict[str, str], key: str) -> int:
    """Czyta szerokość albo wysokość."""

    raw = (header.get(key) or "").strip()
    if raw == "":
        return 0
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"Pole {key} nie jest całkowite.") from error
    if value <= 0:
        raise ValueError(f"Pole {key} nie jest dodatnie.")
    return value


def _header_key(line: str, header: dict[str, str]) -> str:
    """Zwraca etykietę linii nagłówka, czyli tekst przed pierwszym dwukropkiem."""

    if ":" not in line:
        raise ValueError("Linia nagłówka nie ma dwukropka.")
    key = line.split(":", 1)[0].strip()
    if not key:
        raise ValueError("Linia nagłówka nie ma etykiety.")
    if key in header:
        raise ValueError(f"Powtórzona etykieta nagłówka: {key}.")
    return key


def _header_value(line: str) -> str:
    """Zwraca wartość linii nagłówka, bez spacji przy dwukropku."""

    return line.split(":", 1)[1].strip()


def _point(line: str) -> Point:
    """Składa jeden wiersz gwiazdy."""

    parts = line.split()
    if len(parts) != 4:
        raise ValueError("Wiersz punktu nie ma czterech pól.")
    try:
        x = float(parts[0])
        y = float(parts[1])
        flux = float(parts[2])
        saturation = int(parts[3])
    except ValueError as error:
        raise ValueError("Wiersz punktu nie jest liczbą.") from error
    if saturation not in (0, 1):
        raise ValueError("Bit saturacji musi być 0 albo 1.")
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Współrzędna punktu nie jest skończona.")
    return Point(x=x, y=y, flux=flux, saturation=saturation)


def _camera(value: str) -> tuple[float, float, float, float] | None:
    """Czyta `fx fy cx cy` albo zwraca None, gdy pole jest puste."""

    if value == "":
        return None
    parts = value.split()
    if len(parts) != 4:
        raise ValueError("Pole kamera nie jest macierzą fx fy cx cy.")
    try:
        fx, fy, cx, cy = (float(part) for part in parts)
    except ValueError as error:
        raise ValueError("Pole kamera nie jest macierzą fx fy cx cy.") from error
    if not all(math.isfinite(number) for number in (fx, fy, cx, cy)):
        raise ValueError("Pole kamera nie jest macierzą fx fy cx cy.")
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("Pole kamera nie jest macierzą fx fy cx cy.")
    return (fx, fy, cx, cy)
