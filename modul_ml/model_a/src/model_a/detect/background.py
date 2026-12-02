"""Odjęcie gładkiego tła siatką większą od gwiazdy.

Siatka ma zdjąć poświatę i szeroką chmurę, a zostawić gwiazdę.
Oczko rzędu szerokości gwiazdy zjadłoby jej skrzydła.
"""

import numpy as np
from astropy.stats import SigmaClip
from photutils.background import Background2D, MedianBackground


def choose_box_size(height: int, width: int) -> int:
    """Dobiera bok oczka tła, w pikselach, z zakresu 8–128.

    Na krótszym boku kadru wychodzi około jednej dwudziestej czwartej,
    ale nie mniej niż 32 i nie więcej niż 128. Wynik nie przekracza
    połowy krótszego boku, żeby na małym kadrze zostało miejsce na oczko.
    """
    shorter = min(height, width)
    box = int(min(128, max(32, shorter // 24)))
    return max(8, min(box, shorter // 2))


def subtract_background(scalar: np.ndarray) -> np.ndarray:
    """Zwraca obraz po odjęciu gładkiego tła, w `float32`.

    Tło jest medianą w oczkach siatki, z odrzuceniem próbek dalej niż
    3 odchylenia, przez pięć iteracji. Gdy na krótszym boku mieszczą się
    co najmniej trzy oczka, sąsiednie oczka są wygładzane filtrem 3.
    Inaczej filtr ma rozmiar 1. Gdy oczko nie mieści się ani razu,
    odejmowana jest mediana całego kadru.
    """
    height, width = scalar.shape
    box = choose_box_size(height, width)
    boxes = min(height // box, width // box)
    if boxes < 1:
        median = float(np.median(scalar))
        return np.asarray(scalar, dtype=np.float32) - np.float32(median)
    filter_size = 3 if boxes >= 3 else 1
    # SPOZA: wywołanie photutils Background2D, MedianBackground i astropy SigmaClip.
    # Zakres oczka 32–128 i dzielenie krótszego boku przez 24 są z pomiaru na zdjęciach telefonu.
    background = Background2D(
        np.ascontiguousarray(scalar, dtype=np.float32),
        box_size=box,
        filter_size=filter_size,
        sigma_clip=SigmaClip(sigma=3.0, maxiters=5),
        bkg_estimator=MedianBackground(),
    )
    level = np.asarray(background.background, dtype=np.float32)
    return np.asarray(scalar, dtype=np.float32) - level
