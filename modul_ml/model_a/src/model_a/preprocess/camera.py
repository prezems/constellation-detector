"""Macierz kamery z ekwiwalentu ogniskowej 35 mm."""

import math

from model_a.types import CameraMatrix

_FULL_FRAME_WIDTH_MM = 36.0


def full_frame_horizontal_fov(equivalent_mm: float) -> float:
    """Poziome pole widzenia pełnej klatki, w radianach.

    Wzór to `2 * atan(36 / (2 * f))`
    """
    # SPOZA: wzór z procedury modelu, sekcja 1.4.
    return 2.0 * math.atan(_FULL_FRAME_WIDTH_MM / (2.0 * equivalent_mm))


def camera_matrix(width: int, height: int, equivalent_mm: float | None) -> CameraMatrix | None:
    """Liczy `fx`, `fy` i środek kadru na obrazie już obróconym według EXIF."""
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
