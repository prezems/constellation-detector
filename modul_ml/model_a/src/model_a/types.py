"""Dane przekazywane między wczytaniem zdjęcia a listą gwiazd."""

from dataclasses import dataclass

import numpy as np


class SourceError(ValueError):
    """Plik nie jest obrazem, z którego da się odczytać piksele."""


@dataclass(frozen=True)
class CameraMatrix:
    """Macierz kamery w pikselach kadru po obrocie według EXIF.

    `fx` i `fy` są równe, bo piksel jest przyjęty jako kwadratowy.
    `cx` i `cy` to środek kadru. Jednostką jest piksel, nie milimetr.
    """

    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class StarPoint:
    """Jedna gwiazda: środek, strumień ponad tłem i bit obcięcia w pliku."""

    x: float
    y: float
    flux: float
    saturation: int  # SPOZA: bit „piksel doszedł do maksimum kodu” z procedury modelu, sekcja 3.1.


@dataclass(frozen=True)
class ModelAResult:
    """Pełna odpowiedź detektora dla jednego kadru."""

    points: list[StarPoint]
    width: int
    height: int
    camera: CameraMatrix | None
    refusal: str


@dataclass
class InputImage:
    """Kadr po obrocie EXIF."""

    encoded: np.ndarray
    camera: CameraMatrix | None

    @property
    def width(self) -> int:
        """Szerokość kadru po obrocie, w pikselach."""
        return int(self.encoded.shape[1])

    @property
    def height(self) -> int:
        """Wysokość kadru po obrocie, w pikselach."""
        return int(self.encoded.shape[0])
