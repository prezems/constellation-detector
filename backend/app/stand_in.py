"""Wynik podstawiany zamiast sieci, gdy środowisko ma `CD_STAND_IN`.

Szerokość obrazu wybiera zakończenie. Podzielna przez 3 rysuje Oriona.
Reszta z dzielenia równa 1 kończy analizę pustą nakładką i kodem `NO_POSE`.
Reszta równa 2 zgłasza wyjątek, który kolejka traktuje jak `INTERNAL`.
Pola wyniku mają polskie nazwy, bo takie zwraca `modul_ml`.
"""

from __future__ import annotations

import io


class _Point:
    """Punkt o polach kontraktu modułu rozpoznawania."""

    def __init__(self, x: float, y: float, hip: int, inferred: bool, index: int | None) -> None:
        self.x = x
        self.y = y
        self.hip = hip
        self.wnioskowany = inferred
        self.indeks = index


class _Segment:
    """Odcinek o polach kontraktu modułu rozpoznawania."""

    def __init__(self, index_a: int, index_b: int, dashed: bool) -> None:
        self.indeks_a = index_a
        self.indeks_b = index_b
        self.przerywany = dashed


class _Figure:
    """Figura o polach kontraktu modułu rozpoznawania."""

    def __init__(self, identifier: str, name: str, points: tuple, segments: tuple) -> None:
        self.identyfikator = identifier
        self.nazwa = name
        self.punkty = points
        self.odcinki = segments


class _Result:
    """Cały wynik o polach kontraktu modułu rozpoznawania."""

    def __init__(self, frame: bytes, figures: tuple, empty: bool, code: str | None, width: int, height: int) -> None:
        self.kadr_jpeg = frame
        self.figury = figures
        self.nakladka_pusta = empty
        self.kod = code
        self.szerokosc = width
        self.wysokosc = height


def recognize_stand_in(data: bytes) -> _Result:
    """Zwraca wynik zależny od szerokości JPEG. Nie woła sieci.

    Nieczytelny plik zgłasza `RuntimeError`. Kadr zwracany do zapisu jest
    nowym JPEG o tych samych wymiarach, bez metadanych.
    """

    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise RuntimeError("Podstawienie nie odczytało obrazu.") from error
    kind = width % 3
    if kind == 2:
        raise RuntimeError("Podstawienie nie dokończyło analizy.")
    frame = _plain_jpeg(width, height)
    if kind == 1:
        return _Result(frame, (), True, "NO_POSE", width, height)
    figure = _Figure(
        "CON western Ori",
        "Orion",
        (
            _Point(width * 0.35, height * 0.45, 27989, False, 0),
            _Point(width * 0.62, height * 0.58, 1, True, None),
        ),
        (_Segment(0, 1, True),),
    )
    return _Result(frame, (figure,), False, None, width, height)


def _plain_jpeg(width: int, height: int) -> bytes:
    """Tworzy mały ciemny JPEG bez metadanych, o podanych wymiarach."""

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (max(width, 1), max(height, 1)), (12, 14, 20)).save(buffer, format="JPEG")
    return buffer.getvalue()
