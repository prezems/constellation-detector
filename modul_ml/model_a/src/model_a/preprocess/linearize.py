"""Odwrotna krzywa sRGB, według IEC 61966-2-1.

JPEG i zwykły PNG trzymają jasność po korekcie gamma. Detektor porównuje
strumień z progiem, więc najpierw wraca do zliczeń proporcjonalnych do światła.
Ta sama krzywa idzie na profil sRGB i na Display P3.
"""

import numpy as np

SRGB_BREAK = 0.04045  # SPOZA: próg odcinka liniowego z IEC 61966-2-1.


def srgb_to_linear(values: np.ndarray) -> np.ndarray:
    """Zamienia wartości już podzielone przez maksimum kodu na zliczenia liniowe.

    Wejście jest w zakresie 0–1. Dla `V <= 0,04045` wynik to `V / 12,92`.
    Powyżej progu wynik to `((V + 0,055) / 1,055)` do potęgi 2,4.
    Zwraca tablicę `float32` tego samego kształtu.
    """
    encoded = np.asarray(values, dtype=np.float32)
    linear = np.empty(encoded.shape, dtype=np.float32)
    small = encoded <= SRGB_BREAK
    # SPOZA: odwrotna krzywa IEC 61966-2-1, ta sama co w procedurze modelu, sekcja 1.3.
    # Arytmetyka jest zapisana tutaj, nie wzięta z pliku colour-science ani scikit-image.
    linear[small] = encoded[small] / np.float32(12.92)
    large = ~small
    linear[large] = ((encoded[large] + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4)
    return linear
