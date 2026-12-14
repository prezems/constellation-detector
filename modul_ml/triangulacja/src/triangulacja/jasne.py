"""Jedna liczba najjaśniejszych detekcji, wspólna dla grafu i dla solvera."""

import numpy as np


# Do triangulacji i do trzeciego punktu trójki. Nazwana raz, tutaj.
JASNE_PUNKTY = 80


def wybrane_wiersze(fluxes, limit: int = JASNE_PUNKTY) -> tuple[int, ...]:
    """Zwraca numery wierszy najjaśniejszych punktów, w kolejności pliku."""

    values = np.asarray(list(fluxes), dtype=np.float64)
    count = int(values.shape[0])
    if count == 0:
        return tuple()
    kept = min(count, int(limit))
    order = np.argsort(-values, kind="mergesort")
    chosen = sorted(int(index) for index in order[:kept])
    return tuple(chosen)
