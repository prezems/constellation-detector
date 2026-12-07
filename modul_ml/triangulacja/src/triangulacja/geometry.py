"""Triangulacja Delaunaya na kierunkach i kąty krawędzi.

Z pikseli i macierzy K powstają promienie. Graf łączy te promienie, a nie
surowe współrzędne na matrycy. Przy poziomym polu około 70° ten sam kąt
na niebie zajmuje przy rogu kadru więcej pikseli niż przy osi, bo skala
radialna rzutu gnomonicznego rośnie jak sec² odległości od osi. Sieć
uczy się wtedy kształtu matrycy. Kierunki ten efekt zdejmują.

Sama siatka jest triangulacją sferyczną. Liczę ją jako zwykły Delaunay
na rzucie stereograficznym z bieguna za kamerą. Ten rzut zamienia okrąg
na sferze w okrąg na płaszczyźnie, więc puste koło opisane na sferze
zostaje pustym kołem na płaszczyźnie. Qhull robi już tylko płaską część.

Kąt zapisany przy krawędzi jest kątem płaskiego trójkąta, którego
wierzchołki stoją na końcach trzech promieni jednostkowych. Suma kątów
takiego trójkąta wynosi π, więc kąt przy trzeciej gwieździe jest resztą
i do wektora krawędzi nie wchodzi. Kąt między płaszczyznami wielkich kół
ma nadmiar równy polu na sferze. Trzeci wierzchołek przestałby być resztą,
a sekcja 3.2 właśnie na tej zależności opiera cztery liczby zamiast sześciu.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay, QhullError


# SPOZA: krawędź z jednym trójkątem dostaje −1, bo 0 jest legalnym kątem, sekcja 3.2.
SENTINEL = -1.0
# Kwadrat progu 1e-12 na płaszczyźnie rzutu. Poniżej tej odległości dwa
# kierunki są dla Qhulla jednym punktem i trójkąt ma bok z szumu float.
_COINCIDENT = 1e-24


class DegenerateGraph(Exception):
    """Kierunki nie rozpinają trójkąta o dodatnim polu.

    Łapie to przypadek współliniowy, dwa pokrywające się kierunki i odmowę
    Qhulla. `build_graph` zamienia ten wyjątek na odmowę `zdegenerowany`.
    Wołający geometrii może też złapać go sam, gdy składa samą siatkę.
    """


@dataclass(frozen=True)
class EdgeRecord:
    """Jedna skierowana krawędź grafu, gotowa jako wiadomość sieci.

    `source` jest początkiem wiadomości, czyli sąsiadem, który nadaje.
    `target` jest węzłem, który wiadomość odbiera. `angles` to
    (A1, B1, A2, B2): A przy początku, B przy końcu, osobno dla dwóch
    trójkątów po obu stronach krawędzi. `first_third` jest trzecim
    wierzchołkiem trójkąta 1. `second_third` jest trzecim wierzchołkiem
    trójkąta 2, a na otoczce jest None, bo drugiej strony nie ma.
    Oba kierunki tej samej krawędzi trzymają te same numery trzecich
    wierzchołków. Zamieniają się tylko A z B wewnątrz każdego trójkąta.
    """

    source: int
    target: int
    angles: tuple[float, float, float, float]
    first_third: int
    second_third: int | None


def unit_rays(x, y, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Z pikseli robi wektory jednostkowe w układzie kamery.

    Układ jest prawoskrętny: pierwsza oś w prawo, druga w dół, trzecia
    w głąb, przed aparat. Wynik ma kształt (N, 3) i każdy wiersz ma
    długość 1. Piksel poza prostokątem kadru też dostaje promień. Plik
    Modelu A już wybrał detekcje, a wzór K⁻¹ działa dla każdej skończonej
    pary (u, v). Funkcja zakłada dodatnie fx i fy. Odczyt pliku odrzuca
    ogniskową niedodatnią, zanim ta funkcja zostanie wywołana.
    """

    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    # SPOZA: K^{-1} [u, v, 1] = ((u - cx) / fx, (v - cy) / fy, 1), sekcja 1.4.
    # Jedynka na trzeciej osi jest płaszczyzną z = 1, czyli rzutem środkowym.
    # Dalsze dzielenie przez długość zdejmuje z tego wektora skalę piksela.
    vx = (x_values - float(cx)) / float(fx)
    vy = (y_values - float(cy)) / float(fy)
    vz = np.ones_like(vx)
    rays = np.column_stack((vx, vy, vz))
    length = np.linalg.norm(rays, axis=1, keepdims=True)
    return rays / length


def corner_angle(rays: np.ndarray, vertex: int, left: int, right: int) -> float:
    """Kąt przy `vertex` w trójkącie trzech końców promieni, w radianach.

    Wierzchołki trójkąta leżą na końcach wektorów jednostkowych, w punktach
    `rays[vertex]`, `rays[left]` i `rays[right]`. Kąt jest między bokami
    wychodzącymi z pierwszego z tych punktów. To jest kąt płaski, więc
    trzy takie kąty jednego trójkąta sumują się do π. Wynik leży w
    przedziale od 0 do π. Bok o długości zero oznacza dwa identyczne
    kierunki. Taki trójkąt nie jest ścianą grafu z sekcji 3.2.
    """

    # Wektor boku od końca promienia `vertex` do końca promienia sąsiada.
    toward_left = rays[left] - rays[vertex]
    toward_right = rays[right] - rays[vertex]
    left_norm = float(np.linalg.norm(toward_left))
    right_norm = float(np.linalg.norm(toward_right))
    if left_norm == 0.0 or right_norm == 0.0:
        raise DegenerateGraph("Zerowy bok trójkąta.")
    cosine = float(np.dot(toward_left, toward_right) / (left_norm * right_norm))
    # Iloczyn jednostkowych boków bywa o ulp poza [-1, 1]. arccos tego nie przyjmuje.
    if cosine > 1.0:
        cosine = 1.0
    elif cosine < -1.0:
        cosine = -1.0
    return math.acos(cosine)


def directed_edges(rays: np.ndarray) -> tuple[EdgeRecord, ...]:
    """Buduje obie orientacje każdej krawędzi triangulacji.

    Najpierw rzut stereograficzny i Delaunay, z niego lista trzecich
    wierzchołków przy każdej krawędzi bez kierunku. Potem każda krawędź
    jest zapisywana dwa razy. Kierunek kanoniczny idzie od mniejszego
    indeksu do większego i stoi w pliku pierwszy. Trójkąt 1 jest tym,
    przy którym iloczyn mieszany (początek, koniec, trzeci wierzchołek)
    jest dodatni. Wiadomość powrotna dostaje [B1, A1, B2, A2]: A i B
    zamieniają się wewnątrz trójkąta, a trójkąty 1 i 2 zostają na swoich
    miejscach. Odwrócenie całej czwórki zamieniłoby trójkąty miejscami
    i kąt przy początku wiadomości przestałby być kątem przy tym wierzchołku.

    Krawędzie w wyniku są posortowane po parze (mniejszy indeks, większy).
    Ta kolejność nie zależy od kolejności ścian, którą odda Qhull.
    """

    points = np.asarray(rays, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise DegenerateGraph("Do triangulacji potrzeba co najmniej trzech kierunków.")
    if not np.all(np.isfinite(points)):
        raise DegenerateGraph("Kierunek nie jest skończoną liczbą.")
    thirds = _triangles(_stereographic(points))
    records: list[EdgeRecord] = []
    # sorted daje kolejność niezależną od numeracji ścian w Qhullu.
    for i, j in sorted(thirds):
        first, second = _order_thirds(i, j, thirds[(i, j)], points)
        angles = _angles(points, i, j, first, second)
        records.append(EdgeRecord(i, j, angles, first, second))
        # SPOZA: wiadomość zwrotna to [B1, A1, B2, A2], sekcja 3.2.
        records.append(
            EdgeRecord(j, i, (angles[1], angles[0], angles[3], angles[2]), first, second)
        )
    return tuple(records)


def _stereographic(rays: np.ndarray) -> np.ndarray:
    """Rzuca kierunki z bieguna (0, 0, −1) na płaszczyznę równika.

    Dla wektora jednostkowego (x, y, z) współrzędne płaskie to
    x / (1 + z) oraz y / (1 + z). Biegun rzutu leży za kamerą. Promienie
    z K⁻¹ mają z > 0, więc mianownik jest większy od 1 i żaden punkt
    kadru nie ląduje w nieskończoności. Dwa obrazy bliższe niż 1e-12
    uznaję za jeden kierunek: Qhull zbudowałby wtedy trójkąt o boku
    z zaokrąglenia, a kąt przy nim nie jest kątem na niebie.
    """

    depth = rays[:, 2]
    if np.any(depth <= -1.0 + 1e-12):
        raise DegenerateGraph("Kierunek wpada w biegun rzutu stereograficznego.")
    projected = np.column_stack((rays[:, 0] / (1.0 + depth), rays[:, 1] / (1.0 + depth)))
    if _has_coincident(projected):
        raise DegenerateGraph("Dwa kierunki pokrywają się na sferze.")
    return projected


def _has_coincident(projected: np.ndarray) -> bool:
    """Mówi, czy dwa rzuty leżą bliżej niż próg zapisany w `_COINCIDENT`.

    Liczony jest kwadrat odległości, więc pierwiastka nie ma, a próg
    w stałej jest już podniesiony do kwadratu. Przekątna macierzy to
    odległość punktu od siebie i jest zastąpiona nieskończonością, żeby
    minimum nie wyszło zera z tego powodu.
    """

    delta = projected[:, None, :] - projected[None, :, :]
    squared = np.einsum("ijc,ijc->ij", delta, delta)
    np.fill_diagonal(squared, np.inf)
    return bool(np.min(squared) <= _COINCIDENT)


def _triangles(projected: np.ndarray) -> dict[tuple[int, int], list[int]]:
    """Z płaskiego Delaunaya robi mapę krawędź → trzecie wierzchołki.

    Klucz jest parą indeksów uporządkowaną rosnąco, więc krawędź nie ma
    tu jeszcze kierunku. Wartość ma jeden element na otoczce i dwa, gdy
    krawędź jest wspólna dla dwóch trójkątów. Trzeci element oznacza
    siatkę, która nie jest triangulacją, i kończy się odmową.

    `Delaunay` z SciPy woła Qhull. Punkty współliniowe nie mają wnętrza
    i Qhull rzuca `QhullError`. Ten błąd staje się `DegenerateGraph`.
    """

    try:
        triangulation = Delaunay(projected)
    except QhullError as error:
        raise DegenerateGraph("Qhull nie zbudował triangulacji.") from error
    thirds: dict[tuple[int, int], list[int]] = {}
    for simplex in triangulation.simplices:
        vertices = [int(index) for index in simplex]
        if len(set(vertices)) != 3:
            raise DegenerateGraph("Trójkąt nie ma trzech wierzchołków.")
        a, b, c = vertices
        # Każdy bok ściany dokłada przeciwległy wierzchołek do swojej krawędzi.
        _push(thirds, a, b, c)
        _push(thirds, b, c, a)
        _push(thirds, c, a, b)
    if not thirds:
        raise DegenerateGraph("Triangulacja nie ma krawędzi.")
    return thirds


def _push(thirds: dict[tuple[int, int], list[int]], i: int, j: int, third: int) -> None:
    """Dopisuje trzeci wierzchołek do krawędzi {i, j}, już bez kierunku.

    Ten sam wierzchołek nie jest dopisywany drugi raz. Ściana Qhulla
    bywa liczona przy składaniu sąsiadów, a duplikat udawałby drugi
    trójkąt po tej samej stronie. Trzeci różny wierzchołek przy jednej
    krawędzi psuje założenie, że krawędź ma co najwyżej dwie ściany.
    """

    if i > j:
        i, j = j, i
    bucket = thirds.setdefault((i, j), [])
    if third not in bucket:
        bucket.append(third)
    if len(bucket) > 2:
        raise DegenerateGraph("Krawędź należy do więcej niż dwóch trójkątów.")


def _order_thirds(
    i: int, j: int, thirds: list[int], rays: np.ndarray
) -> tuple[int, int | None]:
    """Ustala, który trzeci wierzchołek jest trójkątem 1.

    Przy jednym trójkącie jest on trójkątem 1 niezależnie od znaku
    iloczynu mieszanego, a drugi składnik wyniku jest None. Przy dwóch
    wygrywa większy iloczyn mieszany (początek i, koniec j, trzeci).
    Dodatni iloczyn jest właśnie trójkątem 1 z kontraktu. Remis rozstrzyga
    mniejszy indeks, żeby ta sama chmura punktów dawała ten sam plik.
    """

    if len(thirds) == 1:
        return thirds[0], None
    ordered = sorted(thirds, key=lambda third: (-_triple(rays, i, j, third), third))
    return ordered[0], ordered[1]


def _triple(rays: np.ndarray, i: int, j: int, third: int) -> float:
    """Iloczyn mieszany trzech kierunków: znak mówi, po której stronie leży trzeci.

    To jest objętość równoległościanu rozpiętego przez trzy promienie,
    ze znakiem. Zero oznacza, że trzy gwiazdy i środek kamery leżą na
    jednej płaszczyźnie, czyli łuk i–j jest dla tych trzech punktów
    łukiem wielkiego koła bez pola po bokach. Przy porządkowaniu trójkątów
    używany jest tylko znak i porównanie, nie sama objętość jako cecha.
    """

    return float(np.dot(rays[i], np.cross(rays[j], rays[third])))


def _angles(
    rays: np.ndarray, i: int, j: int, first: int, second: int | None
) -> tuple[float, float, float, float]:
    """Liczy (A1, B1, A2, B2) dla wiadomości z i do j.

    A jest kątem przy i, B kątem przy j. Indeks 1 i 2 rozróżnia ściany,
    nie końce krawędzi. Brak drugiej ściany wpisuje wartownik −1 na
    ostatnich dwóch miejscach. Kąty są liczone raz, dla kierunku
    kanonicznego. Kierunek powrotny tylko przestawia gotowe liczby.
    """

    a1 = corner_angle(rays, i, j, first)
    b1 = corner_angle(rays, j, i, first)
    if second is None:
        # SPOZA: krawędź z jednym trójkątem ma [A1, B1, −1, −1], sekcja 3.2.
        return (a1, b1, SENTINEL, SENTINEL)
    a2 = corner_angle(rays, i, j, second)
    b2 = corner_angle(rays, j, i, second)
    return (a1, b1, a2, b2)
