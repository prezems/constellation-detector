"""Jedna macierz obrotu z par kierunków oraz kąt między dwiema macierzami.

Szukana jest macierz, która przeprowadza kierunki katalogowe na promienie
aparatu i ma wyznacznik równy jeden. Wyznacznik jeden zostawia orientację
przestrzeni. Odbicie lustrzane ma wyznacznik minus jeden i te same długości
boków trójkąta, więc sam trójkąt by go nie odrzucił. Poprawka na znak
w rozkładzie na wartości osobliwe tę możliwość odcina.

Translacji nie ma. Aparat na Ziemi patrzy ze środka sfery kierunków.
Trzy stopnie swobody to obrót kadru.
"""

import math

import numpy as np


def wahba(catalog: np.ndarray, camera: np.ndarray) -> np.ndarray | None:
    """Liczy obrót przeprowadzający kierunki katalogowe na promienie aparatu.

    Oba argumenty mają kształt liczba par na trzy. Wiersz o tym samym
    numerze jest jedną parą: gwiazda katalogu i promień, na który ma
    trafić. Rozwiązanie minimalizuje sumę kwadratów różnic po obrocie,
    bez wag. Najpierw składana jest macierz sumy iloczynów zewnętrznych
    promienia i kierunku. Jej rozkład na wartości osobliwe daje dwie
    macierze ortogonalne. Znak trzeciej wartości jest ustawiany tak, żeby
    wyznacznik wyniku wynosił jeden.

    Przy mniej niż dwóch parach funkcja zwraca pusty wynik. Przy macierzy
    osobliwej, z której nie wychodzi skończony obrót, też. Pusty wynik
    znaczy, że tej hipotezy nie da się policzyć, a nie że poza została
    odrzucona progiem trafień.
    """

    catalog_rows = np.asarray(catalog, dtype=np.float64)
    camera_rows = np.asarray(camera, dtype=np.float64)
    if catalog_rows.shape != camera_rows.shape:
        raise ValueError("Kierunki katalogu i promienie aparatu nie są równoliczne.")
    if catalog_rows.ndim != 2 or catalog_rows.shape[1] != 3 or catalog_rows.shape[0] < 2:
        return None
    # Suma w_i * v_i transponowane. Wiersze `camera_rows` są promieniami,
    # wiersze `catalog_rows` są kierunkami katalogu.
    matrix = camera_rows.T @ catalog_rows
    left, _, right = np.linalg.svd(matrix)
    correction = np.eye(3)
    correction[2, 2] = float(np.linalg.det(left) * np.linalg.det(right))
    rotation = left @ correction @ right
    if not np.isfinite(rotation).all():
        return None
    return rotation


def rotation_angle(first: np.ndarray, second: np.ndarray) -> float:
    """Zwraca kąt obrotu, który przeprowadza jedną macierz w drugą, w radianach.

    Macierz względna jest iloczynem drugiej i transpozycji pierwszej.
    Kosinus kąta jest połową śladu tej macierzy pomniejszonego o jeden.
    Wynik leży od zera do półpełnego kąta. Dwie macierze tej samej pozy
    dają kąt bliski zeru. Próg jednego stopnia, którym procedura rozcina
    konflikt, jest porównywany z tym wynikiem na zewnątrz.
    """

    relative = np.asarray(second, dtype=np.float64) @ np.asarray(first, dtype=np.float64).T
    cosine = (float(np.trace(relative)) - 1.0) / 2.0
    if cosine > 1.0:
        cosine = 1.0
    elif cosine < -1.0:
        cosine = -1.0
    return math.acos(cosine)
