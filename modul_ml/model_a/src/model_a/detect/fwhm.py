"""Szacunek szerokości połówkowej gwiazdy z jasnych, okrągłych szczytów.

FWHM jest średnicą gwiazdy w połowie jej wysokości, w pikselach.
Detektor używa tej liczby jako rozmiaru jądra i jako odległości,
poniżej której dwa punkty uznawane są za jedną gwiazdę.
"""

import numpy as np
from scipy.ndimage import maximum_filter

from model_a.config import Config
from model_a.detect.sky import median_and_deviation


def _half_width(profile: np.ndarray) -> float | None:
    """Szerokość jednowymiarowego profilu w połowie wysokości środkowego piksela.

    Od środka idzie w lewo i w prawo, aż wartość spadnie do połowy szczytu.
    Miejsce przejścia między dwoma pikselami jest interpolowane liniowo.
    Zwraca `None`, gdy szczyt nie jest dodatni albo połowa wypada poza profilem.
    """
    # SPOZA: interpolacja przejścia przez połowę szczytu. Ten sam pomiar był
    # w pierwszym prototypie detektora; okno i filtr okrągłości są tu inne.
    center = len(profile) // 2
    peak = float(profile[center])
    if not np.isfinite(peak) or peak <= 0:
        return None
    half = peak / 2.0

    def edge(direction: int) -> float | None:
        """Zwraca ułamek piksela, w którym profil spada do połowy szczytu.

        `direction` jest −1 w lewo albo 1 w prawo od środka profilu. Wynik
        jest pusty, gdy połowa wypada poza zapisanym profilem.
        """

        index = center
        while 0 <= index + direction < profile.size and profile[index + direction] > half:
            index += direction
        other = index + direction
        if other < 0 or other >= profile.size:
            return None
        height_here = float(profile[index])
        height_next = float(profile[other])
        if height_here == height_next:
            return float(index)
        return index + direction * (height_here - half) / (height_here - height_next)

    left = edge(-1)
    right = edge(1)
    if left is None or right is None or right <= left:
        return None
    return float(right - left)


def estimate_fwhm(residual: np.ndarray, config: Config) -> float:
    """Mediana szerokości kilku izolowanych szczytów, w pikselach.

    Szczyt musi być lokalnym maksimum w oknie 9 pikseli i leżeć powyżej
    mediany tła plus 12 odchyleń. Z profilu poziomego i pionowego, po 8 pikseli
    w każdą stronę, liczona jest szerokość połówkowa. Zostają tylko pary,
    w których stosunek tych szerokości mieści się między 0,5 a 2.
    Potrzeba co najmniej trzech takich szerokości. Inaczej wraca wartość
    domyślna z konfiguracji. Wynik jest przycinany do zakresu z konfiguracji.
    """
    median, deviation = median_and_deviation(residual)
    if deviation <= 0:
        return config.fwhm_default
    filled = np.where(np.isfinite(residual), residual, -np.inf)
    # SPOZA: lokalne maksima przez maximum_filter. W pierwszym prototypie okno miało 5 pikseli i próg 8 odchyleń.
    local = maximum_filter(filled, size=9, mode="constant", cval=-np.inf)
    ys, xs = np.nonzero((filled == local) & (filled > median + 12.0 * deviation))
    if ys.size == 0:
        return config.fwhm_default

    order = np.argsort(residual[ys, xs])[::-1][:20]
    widths: list[float] = []
    height, width = residual.shape
    for index in order:
        y = int(ys[index])
        x = int(xs[index])
        if not (10 < y < height - 10 and 10 < x < width - 10):
            continue
        horizontal = _half_width(residual[y, x - 8 : x + 9])
        vertical = _half_width(residual[y - 8 : y + 9, x])
        if horizontal and vertical and 0.5 <= horizontal / vertical <= 2.0:
            widths.append(0.5 * (horizontal + vertical))
    if len(widths) < 3:
        return config.fwhm_default
    return float(np.clip(np.median(widths), config.fwhm_min, config.fwhm_max))
