"""Indeks trójkątów jednej figury i zapytanie o ten sam kształt.

Każda figura ma własny indeks. Wchodzą do niego trójki jej wierzchołków,
każdy numer katalogu Hipparcosa jeden raz. Trójkąt o najmniejszym kącie
poniżej jednego stopnia do indeksu nie wchodzi i nie jest pytany ze zdjęcia.

Kluczem kształtu, po posortowaniu boków od najkrótszego do najdłuższego,
są dwa stosunki: najkrótszy przez najdłuższy oraz środkowy przez najdłuższy.
Skala trójkąta w kluczu nie siedzi. Okno zapytania jest otoczeniem tego
punktu. Szerokość okna to cztery minuty łuku podzielone przez najdłuższy
bok trójkąta na zdjęciu. Ta sama minuta łuku rusza stosunek mocno przy
krótkim boku i słabo przy długim. Drugie zapytanie porównuje same długości
boków, co najwyżej dwadzieścia minut łuku na każdym, i łapie trójkę,
którą to okno stosunków już odrzuciło.

Odbicie lustrzane ma te same stosunki. Odcina je znak orientacji trzech
kierunków, liczony od nowa dla każdego przypisania wierzchołków. Gdy dwa
boki różnią się o mniej niż dwie minuty łuku, kolejność boków nie rozstrzyga
jednego przypisania i sprawdzane są wszystkie przypisania zgodne z tą
kolejnością, najwyżej sześć.
"""

from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np

from dopasowanie_kadru.geometria import (
    edge_lengths,
    measure_triangle,
    orientation_sign,
)
from dopasowanie_kadru.katalog import Catalog, Figure
from dopasowanie_kadru.progi import (
    ABSOLUTE_SIDE_TOLERANCE,
    RATIO_TOLERANCE,
    SIDE_ORDER_LIMIT,
)


@dataclass(frozen=True)
class CatalogTriangle:
    """Jeden trójkąt katalogu figury, już zmierzony.

    `hips` to trzy numery w tej kolejności, w jakiej leżą wiersze
    `directions`. `sides` to boki krawędzi 0-1, 1-2 i 2-0. Stosunki
    posortowanych boków leżą obok, żeby zapytanie nie liczyło ich drugi raz.
    """

    hips: tuple[int, int, int]
    directions: np.ndarray
    sides: np.ndarray
    ratio_short: float
    ratio_middle: float


@dataclass(frozen=True)
class FigureIndex:
    """Indeks trójkątów jednej figury, ułożony według krótszego stosunku boków.

    `order` mówi, który trójkąt stoi na danej pozycji po sortowaniu. Dzięki
    temu wyszukanie binarne po pierwszym stosunku zwraca spójny zakres, a
    drugi stosunek jest sprawdzany tylko w tym zakresie. `longest_order`
    i `longest_side` układają te same trójkąty po najdłuższym boku, żeby
    druga droga mogła szukać zgodnych długości bez przeglądania całej
    figury. Figura bez trójkąta, który przeszedł filtr kąta, ma puste tablice.
    """

    triangles: tuple[CatalogTriangle, ...]
    order: np.ndarray
    ratio_short: np.ndarray
    ratio_middle: np.ndarray
    longest_order: np.ndarray
    longest_side: np.ndarray


def build_indexes(catalog: Catalog) -> dict[str, FigureIndex]:
    """Buduje osobny indeks dla każdej figury katalogu.

    Trójki powstają ze wierzchołków figury, bez powtórzeń numeru. Kolejność
    trójek przed sortowaniem jest leksykograficzna po pozycji gwiazdy na
    liście wierzchołków. Do indeksu nie wchodzi trójkąt odrzucony przez
    pomiar: zbyt cienki, zdegenerowany albo o boku zerowym. Wynik jest
    słownikiem po identyfikatorze figury.
    """

    return {figure.identifier: _index_figure(figure) for figure in catalog.figures}


def query_triangle(
    index: FigureIndex,
    photo: np.ndarray,
) -> list[tuple[CatalogTriangle, tuple[int, int, int]]]:
    """Zwraca trójkąty katalogu o kształcie zgodnym z trójkątem na zdjęciu.

    Każdy wynik to trójkąt katalogu oraz permutacja jego wierszy. Pozycja
    permutacji mówi, który wierzchołek katalogu odpowiada kolejnemu
    wierzchołkowi zdjęcia. Pusta lista znaczy, że trójkąt zdjęcia jest zbyt
    cienki albo że w oknie stosunków nie zostało żadne przypisanie o tej
    samej orientacji.

    Tolerancja każdego stosunku jest równa czterem minutom łuku podzielonym
    przez najdłuższy bok trójkąta na zdjęciu. Oba stosunki muszą zmieścić
    się w tej tolerancji jednocześnie.
    """

    measured = measure_triangle(photo)
    if measured is None or index.ratio_short.size == 0:
        return []
    tolerance = RATIO_TOLERANCE / measured.longest
    left = int(np.searchsorted(index.ratio_short, measured.ratio_short - tolerance, side="left"))
    right = int(np.searchsorted(index.ratio_short, measured.ratio_short + tolerance, side="right"))
    if left >= right:
        return []
    window = np.arange(left, right)
    close = np.abs(index.ratio_middle[window] - measured.ratio_middle) <= tolerance
    found: list[tuple[CatalogTriangle, tuple[int, int, int]]] = []
    photo_sign = orientation_sign(photo)
    for position in window[close]:
        triangle = index.triangles[int(index.order[int(position)])]
        for perm in _labelings(photo, measured.sides, triangle.directions, photo_sign):
            found.append((triangle, perm))
    return found


def query_absolute_sides(
    index: FigureIndex,
    photo: np.ndarray,
) -> list[tuple[CatalogTriangle, tuple[int, int, int]]]:
    """Zwraca trójkąty katalogu o bokach zgodnych z trójkątem na zdjęciu.

    Każdy wynik to trójkąt katalogu oraz permutacja jego wierszy, tak samo
    jak przy zapytaniu o stosunki boków. Zgodność znaczy, że po przypisaniu
    wierzchołków każdy z trzech boków zdjęcia różni się od odpowiadającego
    boku katalogu o co najwyżej dwadzieścia minut łuku. Znak orientacji
    musi być ten sam. Kolejność boków, która przy stosunkach odcina
    zamianę już przy dwóch minutach, tutaj nie rozstrzyga: dwadzieścia
    minut jeszcze mieści zamianę sąsiednich boków, a długość ją sprawdza.

    Pusta lista znaczy, że trójkąt zdjęcia jest zbyt cienki, nie ma
    orientacji albo żaden trójkąt figury nie mieści się w tym oknie.
    Najdłuższy bok służy tylko do wybrania zakresu. Samo podobieństwo
    długości i tak jest sprawdzane na wszystkich trzech bokach.
    """

    measured = measure_triangle(photo)
    if measured is None or index.longest_side.size == 0:
        return []
    photo_sign = orientation_sign(photo)
    if photo_sign == 0:
        return []
    longest = float(np.max(measured.sides))
    tolerance = ABSOLUTE_SIDE_TOLERANCE
    left = int(np.searchsorted(index.longest_side, longest - tolerance, side="left"))
    right = int(np.searchsorted(index.longest_side, longest + tolerance, side="right"))
    if left >= right:
        return []
    found: list[tuple[CatalogTriangle, tuple[int, int, int]]] = []
    for slot in range(left, right):
        triangle = index.triangles[int(index.longest_order[slot])]
        for perm in permutations(range(3)):
            ordered = triangle.directions[list(perm)]
            if orientation_sign(ordered) != photo_sign:
                continue
            catalog_sides = edge_lengths(ordered)
            if float(np.max(np.abs(catalog_sides - measured.sides))) <= tolerance:
                found.append((triangle, perm))
    return found


def _index_figure(figure: Figure) -> FigureIndex:
    """Składa indeks jednej figury i sortuje go po krótszym stosunku boków.

    Mniej niż trzy wierzchołki dają pusty indeks. Taka figura nie zamraża
    rotacji. Może zostać narysowana później, już cudzą macierzą, gdy
    którykolwiek jej wierzchołek wpada w kadr.
    """

    stars = figure.stars
    triangles: list[CatalogTriangle] = []
    if len(stars) >= 3:
        for first, second, third in combinations(range(len(stars)), 3):
            directions = np.stack(
                (
                    stars[first].direction,
                    stars[second].direction,
                    stars[third].direction,
                )
            )
            measured = measure_triangle(directions)
            if measured is None:
                continue
            triangles.append(
                CatalogTriangle(
                    hips=(stars[first].hip, stars[second].hip, stars[third].hip),
                    directions=directions,
                    sides=measured.sides,
                    ratio_short=measured.ratio_short,
                    ratio_middle=measured.ratio_middle,
                )
            )
    count = len(triangles)
    if count == 0:
        empty = np.zeros(0, dtype=np.float64)
        empty_order = np.zeros(0, dtype=np.int64)
        return FigureIndex(
            triangles=tuple(),
            order=empty_order,
            ratio_short=empty,
            ratio_middle=empty,
            longest_order=empty_order,
            longest_side=empty,
        )
    ratio_short = np.array([item.ratio_short for item in triangles], dtype=np.float64)
    ratio_middle = np.array([item.ratio_middle for item in triangles], dtype=np.float64)
    order = np.argsort(ratio_short, kind="mergesort")
    longest_side = np.array([float(np.max(item.sides)) for item in triangles], dtype=np.float64)
    longest_order = np.argsort(longest_side, kind="mergesort")
    return FigureIndex(
        triangles=tuple(triangles),
        order=order,
        ratio_short=ratio_short[order],
        ratio_middle=ratio_middle[order],
        longest_order=longest_order,
        longest_side=longest_side[longest_order],
    )


def _labelings(
    photo: np.ndarray,
    photo_sides: np.ndarray,
    catalog: np.ndarray,
    photo_sign: int,
) -> list[tuple[int, int, int]]:
    """Zwraca permutacje wierzchołków katalogu zgodne z bokami i z orientacją.

    Permutacja na pozycji i mówi, który wiersz katalogu odpowiada i-temu
    wierzchołkowi zdjęcia. Przypisanie odpada, gdy kolejność wyraźnie
    różnych boków się nie zgadza albo gdy znak orientacji jest inny niż
    na zdjęciu. Przy bokach różniących się o co najmniej dwie minuty łuku
    zostaje jedno przypisanie. Przy bokach bliższych zostają wszystkie,
    które ta kolejność jeszcze dopuszcza, nie więcej niż sześć.
    """

    found: list[tuple[int, int, int]] = []
    for perm in permutations(range(3)):
        ordered = catalog[list(perm)]
        if orientation_sign(ordered) != photo_sign:
            continue
        if not _orders_agree(photo_sides, edge_lengths(ordered)):
            continue
        found.append(perm)
    return found


def _orders_agree(photo_sides: np.ndarray, catalog_sides: np.ndarray) -> bool:
    """Mówi, czy odpowiadające sobie boki mają tę samą kolejność długości.

    Porównanie idzie parami. Gdy na zdjęciu i w katalogu oba boki pary
    różnią się o co najmniej dwie minuty łuku, dłuższy bok zdjęcia musi
    odpowiadać dłuższemu bokowi katalogu. Różnica mniejsza niż dwie minuty
    nie rozstrzyga kolejności: taki bok wolno zamienić z sąsiednim, bo o
    tym właśnie mówi próg niepewności jednego trójkąta. Funkcja nie porównuje
    bezwzględnych długości między zdjęciem a katalogiem. Skala nie jest
    częścią klucza.
    """

    for first, second in ((0, 1), (1, 2), (0, 2)):
        photo_gap = float(photo_sides[first] - photo_sides[second])
        catalog_gap = float(catalog_sides[first] - catalog_sides[second])
        photo_clear = abs(photo_gap) >= SIDE_ORDER_LIMIT
        catalog_clear = abs(catalog_gap) >= SIDE_ORDER_LIMIT
        if photo_clear and catalog_clear and (photo_gap > 0.0) != (catalog_gap > 0.0):
            return False
    return True
