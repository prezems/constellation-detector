"""Macierz kamery z ekwiwalentu ogniskowej 35 mm.

„35 mm” jest nazwą klatki odniesienia o szerokości 36 mm, nie założeniem,
że obiektyw ma 35 mm. Z pliku brana jest liczba, którą aparat wpisał jako
ekwiwalent. Rozdzielczość druku (na przykład 72 ppi) nie wchodzi do wzoru.
Gdy ekwiwalentu nie ma, funkcja zwraca pustą macierz i niczego nie zgaduje.
"""

import math

from model_a.types import CameraMatrix

_FULL_FRAME_WIDTH_MM = 36.0


def full_frame_horizontal_fov(equivalent_mm: float) -> float:
    """Poziome pole widzenia pełnej klatki, w radianach.

    Wzór to `2 * atan(36 / (2 * f))`, gdzie `f` jest ekwiwalentem w milimetrach,
    a 36 mm szerokością klatki małoobrazkowej.
    """
    # SPOZA: wzór z procedury modelu, sekcja 1.4.
    return 2.0 * math.atan(_FULL_FRAME_WIDTH_MM / (2.0 * equivalent_mm))


def camera_matrix(width: int, height: int, equivalent_mm: float | None) -> CameraMatrix | None:
    """Liczy `fx`, `fy` i środek kadru na obrazie już obróconym według EXIF.

    Pole widzenia bierze się z ekwiwalentu. Ogniskowa w pikselach to
    `(bok / 2) / tan(pole / 2)`. Piksel jest kwadratowy, więc `fy` równa się `fx`.
    Środek kadru to połowa szerokości i połowa wysokości.

    Procedura wiąże 36 mm z szerokością kadru. Tu 36 mm jest przypięte do
    dłuższego boku, żeby obrót o 90° nie zmieniał ogniskowej w pikselach.
    Przy 24 mm i dłuższym boku 4032 px wychodzi `fx` równe 2688.
    Brak ekwiwalentu, zero, liczba ujemna albo kadr mniejszy niż 2 piksele
    daje pusty wynik.
    """
    if equivalent_mm is None:
        return None
    try:
        focal = float(equivalent_mm)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(focal) or focal <= 0:
        return None
    if width < 2 or height < 2:
        return None
    long_side = float(max(width, height))
    field = full_frame_horizontal_fov(focal)
    # SPOZA: fx = (bok / 2) / tan(pole / 2), fy = fx, środek kadru. Wzór z procedury, sekcja 1.4.
    # 36 mm idzie na dłuższy bok, żeby obrót o 90° nie zmieniał fx.
    fx = (long_side / 2.0) / math.tan(field / 2.0)
    return CameraMatrix(
        fx=float(fx),
        fy=float(fx),
        cx=width / 2.0,
        cy=height / 2.0,
    )
