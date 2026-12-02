"""Promienie detekcji, rzut gwiazdy na piksel i miara trójkąta.

Układ kamery jest prawoskrętny. Pierwsza oś rośnie w prawo, druga w dół,
trzecia w głąb, przed aparatem. Piksel `(u, v)` staje się kierunkiem przez
odwrócenie macierzy kamery: różnica wobec środka kadru dzielona przez
ogniskową, trzecia składowa równa jeden, a potem normalizacja do długości
jeden.

W drugą stronę kierunek już obrócony do kamery wraca na piksel dzieląc
pierwszą i drugą składową przez trzecią i mnożąc przez ogniskową. To jest
ten sam rzut środkowy. Gwiazda o niedodatniej trzeciej składowej jest za
aparatem albo w płaszczyźnie bocznej i nie dostaje piksela w kadrze.

Bok trójkąta jest kątem między dwoma kierunkami, nie odległością w
pikselach. Kąt przy wierzchołku jest kątem sferycznym: leży między
składowymi dwóch sąsiadów prostopadłymi do kierunku wierzchołka.
"""

import math
from dataclasses import dataclass

import numpy as np

from dopasowanie_kadru.progi import MINIMUM_CORNER


Camera = tuple[float, float, float, float]


def scale_camera(camera: Camera, scale: float) -> Camera:
    """Mnoży obie ogniskowe przez skalę i zostawia środek kadru.

    Skale 0,95, 1,05, 0,9 i 1,1 są próbami, gdy ogniskowa z pliku nie dała
    przyjętej rotacji. Środek kadru nie jedzie ze skalą: próba dotyczy
    ogniskowej, nie przesunięcia osi. Obie ogniskowe są mnożone tak samo,
    także gdy plik podał dwie różne liczby.
    """

    fx, fy, cx, cy = camera
    return (fx * scale, fy * scale, cx, cy)


def rays_from_pixels(x, y, camera: Camera) -> np.ndarray:
    """Zamienia piksele na wektory jednostkowe w układzie kamery.

    `x` i `y` są współrzędnymi w pikselach. Wynik ma kształt liczba punktów
    na trzy i każdy wiersz ma długość jeden. Trzecia składowa przed
    normalizacją jest jedynką, czyli płaszczyzną z = 1. Dalsze dzielenie
    przez długość zdejmuje skalę piksela. Funkcja zakłada dodatnie ogniskowe.
    Odczyt pliku odrzuca ogniskową niedodatnią, zanim ta funkcja zostanie
    wywołana. Piksel poza prostokątem też dostaje promień: o tym, czy
    gwiazda jest w kadrze, decyduje osobno rzut katalogu, nie ta funkcja.
    """

    fx, fy, cx, cy = camera
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    vx = (x_values - float(cx)) / float(fx)
    vy = (y_values - float(cy)) / float(fy)
    vz = np.ones_like(vx)
    rays = np.column_stack((vx, vy, vz))
    length = np.linalg.norm(rays, axis=1, keepdims=True)
    return rays / length


def project_directions(directions, rotation: np.ndarray, camera: Camera):
    """Rzuca kierunki katalogowe na piksele.

    `directions` ma kształt liczba gwiazd na trzy. Mnożenie przez macierz
    obrotu przeprowadza kierunek z układu równikowego do układu kamery.
    Gwiazda, której składowa w głąb jest mniejsza albo równa jednej
    stumilionowej, jest za aparatem albo zbyt blisko płaszczyzny bocznej,
    żeby dzielić przez nią. W masce `in_front` ma wtedy fałsz, a odpowiadające
    jej piksele wolno zignorować.

    Dla gwiazdy z przodu piksel poziomy to ogniskowa pozioma razy pierwsza
    składowa podzielona przez głębokość, plus środek poziomy. Piksel pionowy
    liczy się tak samo z drugiej składowej. Im dalej od osi, tym ten sam
    kąt na niebie zajmuje więcej pikseli, bo dzielnik jest głębokością, a
    nie kątem.
    """

    fx, fy, cx, cy = camera
    rows = np.asarray(directions, dtype=np.float64)
    camera_rows = rows @ np.asarray(rotation, dtype=np.float64).T
    depth = camera_rows[:, 2]
    in_front = depth > 1e-8
    safe = np.where(in_front, depth, 1.0)
    x = float(fx) * (camera_rows[:, 0] / safe) + float(cx)
    y = float(fy) * (camera_rows[:, 1] / safe) + float(cy)
    return x, y, in_front


def pixel_inside(x: float, y: float, in_front: bool, width: int, height: int) -> bool:
    """Mówi, czy piksel leży w obrazie po orientacji.

    Gwiazda za aparatem nie leży w obrazie, nawet gdy wzór rzutu dałby
    liczbę w prostokącie. Brzeg należy do obrazu od strony zera i nie
    należy do obrazu na szerokości oraz na wysokości: piksel o współrzędnej
    równej szerokości jest już poza ostatnią kolumną.
    """

    return bool(in_front) and 0.0 <= float(x) < float(width) and 0.0 <= float(y) < float(height)


def angle_between(first: np.ndarray, second: np.ndarray) -> float:
    """Zwraca kąt między dwoma kierunkami, w radianach, od zera do półpełnego.

    Iloczyn skalarny wektorów jednostkowych bywa o włos poza przedziałem
    od minus jeden do jeden. Przed arcus cosinus jest obcinany, żeby taka
    wartość nie była błędem liczbowym. Wynik jest bokiem trójkąta na sferze,
    nie długością cięciwy.
    """

    cosine = float(np.dot(first, second))
    if cosine > 1.0:
        cosine = 1.0
    elif cosine < -1.0:
        cosine = -1.0
    return math.acos(cosine)


def spherical_corner(origin: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    """Zwraca kąt sferyczny przy `origin`, między kierunkami `left` i `right`.

    Z każdego sąsiada zostaje składowa prostopadła do wierzchołka. Kąt
    między tymi dwiema składowymi jest kątem przy wierzchołku na sferze.
    Leży od zera do półpełnego kąta. Zerowa składowa znaczy, że sąsiad
    pokrywa się z wierzchołkiem. Taki trójkąt nie nadaje się do rotacji
    i funkcja zwraca zero, żeby filtr najmniejszego kąta go odrzucił.
    """

    toward_left = left - origin * float(np.dot(origin, left))
    toward_right = right - origin * float(np.dot(origin, right))
    left_norm = float(np.linalg.norm(toward_left))
    right_norm = float(np.linalg.norm(toward_right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    cosine = float(np.dot(toward_left, toward_right) / (left_norm * right_norm))
    if cosine > 1.0:
        cosine = 1.0
    elif cosine < -1.0:
        cosine = -1.0
    return math.acos(cosine)


def orientation_sign(vectors: np.ndarray) -> int:
    """Zwraca znak orientacji trzech kierunków: 1, -1 albo 0.

    Liczony jest iloczyn składowy: pierwsza gwiazda kropka (druga
    przekrzyżowana z trzecią). Znak dodatni i ujemny rozróżniają trójkąt
    od jego odbicia lustrzanego. Oba mają te same długości boków, więc
    sam stosunek boków lustra nie odcina. Zero, z tolerancją jednej
    bilionowej, znaczy, że trzy kierunki leżą w jednej płaszczyźnie przez
    środek sfery i trójkąt nie ma orientacji.
    """

    a = vectors[0]
    b = vectors[1]
    c = vectors[2]
    triple = (
        float(a[0]) * (float(b[1]) * float(c[2]) - float(b[2]) * float(c[1]))
        + float(a[1]) * (float(b[2]) * float(c[0]) - float(b[0]) * float(c[2]))
        + float(a[2]) * (float(b[0]) * float(c[1]) - float(b[1]) * float(c[0]))
    )
    if triple > 1e-12:
        return 1
    if triple < -1e-12:
        return -1
    return 0


def edge_lengths(vectors: np.ndarray) -> np.ndarray:
    """Zwraca trzy boki trójkąta w kolejności krawędzi 0-1, 1-2 i 2-0.

    `vectors` ma trzy wiersze, po jednym kierunku. Kolejność boków jest
    przywiązana do kolejności wierzchołków, a nie posortowana. Sortowanie
    do stosunku najkrótszego i środkowego boku robi osobno pomiar trójkąta.
    """

    return np.array(
        [
            angle_between(vectors[0], vectors[1]),
            angle_between(vectors[1], vectors[2]),
            angle_between(vectors[2], vectors[0]),
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class TriangleMeasure:
    """Pomiary trójkąta, który wolno porównać z katalogiem.

    `sides` to trzy boki w kolejności krawędzi 0-1, 1-2, 2-0, w radianach.
    `ratio_short` jest najkrótszym bokiem podzielonym przez najdłuższy.
    `ratio_middle` jest środkowym bokiem podzielonym przez najdłuższy.
    `longest` jest najdłuższym bokiem w radianach i służy do zamiany
    czterech minut łuku na okno w przestrzeni tych dwóch stosunków.
    """

    sides: np.ndarray
    ratio_short: float
    ratio_middle: float
    longest: float


def measure_triangle(vectors: np.ndarray) -> TriangleMeasure | None:
    """Mierzy trójkąt albo zwraca pusty wynik, gdy nie wolno iść do rotacji.

    Odrzucany jest trójkąt o boku zerowym, o nieskończonym boku, o
    najmniejszym kącie mniejszym niż jeden stopień oraz o zerowej
    orientacji. Jeden stopień wycina gwiazdy leżące prawie na jednej
    prostej: obrót wokół tej prostej byłby słabo związany, a węższy próg
    nie jest tu stosowany. Pusty wynik nie jest błędem pliku. To jest
    trójkąt, którego procedura nie używa do pierwszej hipotezy.
    """

    rows = np.asarray(vectors, dtype=np.float64)
    if rows.shape != (3, 3):
        raise ValueError("Trójkąt ma mieć trzy kierunki.")
    sides = edge_lengths(rows)
    if not np.all(np.isfinite(sides)) or float(np.min(sides)) <= 0.0:
        return None
    corners = (
        spherical_corner(rows[0], rows[1], rows[2]),
        spherical_corner(rows[1], rows[0], rows[2]),
        spherical_corner(rows[2], rows[0], rows[1]),
    )
    if min(corners) < MINIMUM_CORNER:
        return None
    if orientation_sign(rows) == 0:
        return None
    ordered = np.sort(sides)
    longest = float(ordered[2])
    return TriangleMeasure(
        sides=sides,
        ratio_short=float(ordered[0] / longest),
        ratio_middle=float(ordered[1] / longest),
        longest=longest,
    )
