"""Odporne odchylenie tła: mediana i odchylenie standardowe po obcięciu skrajnych próbek."""

import numpy as np
from astropy.stats import sigma_clip


def median_and_deviation(values: np.ndarray) -> tuple[float, float]:
    """Zwraca medianę i odchylenie standardowe wartości skończonych.

    Przed pomiarem odrzuca próbki dalej niż 3 odchylenia od mediany,
    najwyżej przez pięć iteracji. Pusta tablica albo same wartości
    nieliczbowe dają parę `(0, 0)`. Gdy obcięcie wyrzuci wszystko,
    mierzone są wszystkie skończone próbki.
    """
    # SPOZA: obcięcie sigma jest wywołaniem astropy. Ten sam układ pomiaru
    # był w pierwszym prototypie detektora; tam iteracji było dziesięć, tutaj pięć.
    flat = np.asarray(values, dtype=np.float64).ravel()
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return 0.0, 0.0
    clipped = sigma_clip(flat, sigma=3.0, maxiters=5)
    kept = clipped.compressed()
    if kept.size == 0:
        kept = flat
    return float(np.median(kept)), float(np.std(kept))
