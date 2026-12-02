"""Dane przekazywane między wczytaniem zdjęcia a listą gwiazd.

Wynik nie zawiera pikseli. Dalszy etap dostaje punkty, rozmiar kadru,
nazwę profilu barwnego i macierz kamery, jeśli dało się ją policzyć.
"""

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
class ProfileVerdict:
    """Czy liczby z pliku wolno zamienić na liniowe zliczenia krzywą sRGB.

    `name` to krótka nazwa profilu, na przykład `srgb` albo `display_p3`.
    `allowed` jest fałszem, gdy profil jest obcy albo obraz jest już liniowy.
    `linearization` ma wartość `srgb`, gdy krzywa wolno iść, inaczej jest puste.
    """

    name: str
    allowed: bool
    linearization: str


@dataclass(frozen=True)
class StarPoint:
    """Jedna gwiazda: środek, strumień ponad tłem i bit obcięcia w pliku.

    `x` rośnie w prawo, `y` w dół, na kadrze już obróconym tak, jak każe EXIF.
    `flux` jest strumieniem z detektora DAOStarFinder, nie jasnością katalogową.
    `saturation` jest 1, gdy którykolwiek kanał w zaokrąglonym środku doszedł
    do maksimum zapisu w pliku, na przykład 255 przy ośmiu bitach. Inaczej 0.
    """

    x: float
    y: float
    flux: float
    saturation: int  # SPOZA: bit „piksel doszedł do maksimum kodu” z procedury modelu, sekcja 3.1.


@dataclass(frozen=True)
class ModelAResult:
    """Pełna odpowiedź detektora dla jednego kadru.

    `points` jest puste, gdy `refusal` ma wartość `profil`: profil barwny
    nie pozwala mierzyć strumienia. `camera` jest puste, gdy w pliku nie było
    ekwiwalentu ogniskowej 35 mm. Detekcja gwiazd od tego nie zależy.
    `threshold_k` i `local_k` to krotności odchylenia nieba użyte przy cięciu.
    `threshold` jest progiem podanym detektorowi, już po przeliczeniu jądra.
    `ceiling` to górny limit liczby punktów, nie liczba gwiazd na niebie.
    """

    points: list[StarPoint]
    width: int
    height: int
    profile: str
    linearization: str
    orientation: int
    camera: CameraMatrix | None
    fwhm: float
    threshold_k: float
    local_k: float
    sigma: float
    threshold: float
    ceiling: int
    refusal: str


@dataclass
class InputImage:
    """Kadr po obrocie EXIF. GPS, kompas i rozdzielczość druku tu nie wchodzą.

    `encoded` to liczby tak, jak leżały w pliku, już w układzie po obrocie.
    `linear` to te same piksele po krzywej sRGB, w zakresie zliczeń liniowych.
    Jest puste, gdy profil nie pozwala tej krzywej użyć. `code_max` to
    maksimum zapisu, 255 dla zwykłego JPEG-a.
    """

    encoded: np.ndarray
    linear: np.ndarray | None
    code_max: int
    profile: ProfileVerdict
    camera: CameraMatrix | None
    orientation: int
    refusal: str

    @property
    def width(self) -> int:
        """Szerokość kadru po obrocie, w pikselach."""
        return int(self.encoded.shape[1])

    @property
    def height(self) -> int:
        """Wysokość kadru po obrocie, w pikselach."""
        return int(self.encoded.shape[0])
