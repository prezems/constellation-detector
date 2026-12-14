"""Szukanie gwiazd na obrazie."""

import numpy as np
from PIL import Image
from photutils.detection import DAOStarFinder

from model_a.types import StarPoint


def _row_number(row, current: str, previous: str) -> float:
    """Czyta liczbę z wiersza pod nową albo starą nazwą kolumny photutils."""

    names = row.colnames
    if current in names:
        return float(row[current])
    return float(row[previous])


def detect_on_linear(encoded: np.ndarray) -> list[StarPoint]:
    """Zwraca gwiazdy na obrazie liniowym oraz liczby użyte przy cięciu."""
    gray = np.asarray(Image.fromarray(encoded).convert("L"), dtype=float)
    gray = gray - np.median(gray)
    # SPOZA: wywołanie photutils DAOStarFinder (Stetson, DAOPHOT, 1987, w implementacji biblioteki).
    table = DAOStarFinder(fwhm=3.0, threshold=5.0)(gray)
    if table is None:
        return []
    points = []
    for row in table:
        flux = float(row["flux"])
        # SPOZA: procedura modelu, sekcja 2.2. Strumień nieliczbowy albo niedodatni odpada.
        if not np.isfinite(flux) or flux <= 0:
            continue
        points.append(
            StarPoint(
                x=_row_number(row, "x_centroid", "xcentroid"),
                y=_row_number(row, "y_centroid", "ycentroid"),
                flux=flux,
                saturation=0,
            )
        )
    return points
