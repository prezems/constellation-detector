"""Jedna liczba najjaśniejszych detekcji, wspólna dla grafu i dla solvera.

Osiemdziesiąt zostawia w szerokim kadrze kilka figur, a nie wpuszcza słabych
gwiazd pola między jasne wierzchołki. Plik krótszy wchodzi w całości.
Ta sama funkcja tnie etykiety treningu, więc wiersz sieci i wiersz
weryfikacji zostają tą samą gwiazdą.
"""

import numpy as np


# Do triangulacji i do trzeciego punktu trójki. Nazwana raz, tutaj.
JASNE_PUNKTY = 80

# Krótka siatka pola, gdy plik nie ma ogniskowej. Ten sam zakres co generator,
# siedem węzłów na logarytmie, od 10° do 78°. Solver zostawia próbę,
# której poza się zamknęła. To nie jest nowa sieć, tylko pętla.
PROBY_POLA = 7
POLE_MIN_DEG = 10.0
POLE_MAX_DEG = 78.0


def wybrane_wiersze(fluxes, limit: int = JASNE_PUNKTY) -> tuple[int, ...]:
    """Zwraca numery wierszy najjaśniejszych punktów, w kolejności pliku.

    `fluxes` jest strumieniem w kolejności detekcji. Jaśniejszy punkt ma
    większy strumień. Przy remisie zostaje wcześniejszy wiersz, bo
    sortowanie jest stabilne. Wynik nie jest przestawiony według jasności:
    węzeł i jest i-tym zostawionym wierszem pliku. `limit` równy osiemdziesięciu
    jest domyślną liczbą z tego modułu. Krótsza lista wchodzi w całości.
    """

    values = np.asarray(list(fluxes), dtype=np.float64)
    count = int(values.shape[0])
    if count == 0:
        return tuple()
    kept = min(count, int(limit))
    order = np.argsort(-values, kind="mergesort")
    chosen = sorted(int(index) for index in order[:kept])
    return tuple(chosen)
