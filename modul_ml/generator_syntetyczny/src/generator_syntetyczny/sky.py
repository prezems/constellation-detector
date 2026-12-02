"""Rzut kierunku gwiazdy na piksel kamery otworkowej.

Wzory pola widzenia i macierzy K są z procedury modelu, sekcja 1.4,
oraz z REQ-CD-PRE-FUN-09. Układ pikseli (x w prawo, y w dół, oś w głąb
dodatnia przed aparatem) jest z sekcji 1.2. Wektor katalogowy jest
z sekcji 5.1. Nic z tego nie jest skopiowane z zewnętrznego repozytorium,
ze Stack Overflow ani z biblioteki WCS.

Moduł nie dodaje dystorsji radialnej, nie rozkłada gwiazd liniowo po
rektascensji i nie „prostuje” rozciągnięcia przy rogu kadru. To
rozciągnięcie jest własnością kamery otworkowej: promień piksela wraca
przez K^{-1}, a w drugą stronę piksel jest fx * X/Z + cx. Inny rzut
dawałby kąty inne niż te, które solver odczyta z tej samej macierzy.
"""

import math

import numpy as np


FULL_FRAME_WIDTH_MM = 36.0


def horizontal_field_radians(equivalent_mm: float) -> float:
    """Poziome pole widzenia dla ekwiwalentu małoobrazkowego, w radianach.

    Wzór to 2 * atan(36 / (2 * f)). f jest ekwiwalentem w milimetrach,
    36 mm jest szerokością klatki, nie ogniskową „35 mm” samą w sobie.
    Wynik jest kątem wzdłuż szerokości obrazu. Nie jest przekątną kadru.
    """

    focal = float(equivalent_mm)
    if not math.isfinite(focal) or focal <= 0.0:
        raise ValueError("Ekwiwalent ogniskowej musi być dodatnią liczbą.")
    return 2.0 * math.atan(FULL_FRAME_WIDTH_MM / (2.0 * focal))


def equivalent_mm_from_field(field_radians: float) -> float:
    """Ekwiwalent w milimetrach, który daje podane poziome pole.

    Odwrócenie wzoru z `horizontal_field_radians`: tan(pole / 2) = 18 / f,
    więc f = 18 / tan(pole / 2). Służy do zapisania w pliku weryfikacji,
    jaką ogniskową miałoby EXIF przy tym kącie. Nie jest osobnym źródłem
    geometrii. Geometrią jest kąt i liczba pikseli.
    """

    half = float(field_radians) / 2.0
    if half <= 0.0 or half >= math.pi / 2.0:
        raise ValueError("Poziome pole musi leżeć między zerem a 180 stopniami.")
    return (FULL_FRAME_WIDTH_MM / 2.0) / math.tan(half)


def focal_length_px(width: int, field_radians: float) -> float:
    """Ogniskowa w pikselach: (szerokość / 2) / tan(pole / 2).

    `width` jest szerokością obrazu po orientacji, tą samą, która w pliku
    Modelu A nazywa się szerokosc. Wysokość do tego wzoru nie wchodzi.
    Przy kwadratowym pikselu ta sama liczba jest później użyta jako fy.
    """

    if width < 2:
        raise ValueError("Szerokość kadru musi mieć co najmniej 2 piksele.")
    half = float(field_radians) / 2.0
    if half <= 0.0 or half >= math.pi / 2.0:
        raise ValueError("Poziome pole musi leżeć między zerem a 180 stopniami.")
    return (width / 2.0) / math.tan(half)


def radec_from_direction(direction) -> tuple:
    """Odtwarza godziny rektascensji i stopnie deklinacji z wektora.

    Rektascensja jest kątem atan2(y, x) w płaszczyźnie równika, przeliczonym
    na godziny (pełny obrót to 24, nie 360). Deklinacja jest arcsinem
    składowej z. Wektor nie musi być idealnie jednostkowy: składowa z jest
    obcinana do przedziału -1..1, żeby arcsin nie dostał liczby z błędu
    zaokrąglenia. Funkcja służy do zapisania środka kadru w pliku, nie do
    rysowania gwiazd. Gwiazdy idą z katalogu w drugą stronę.
    """

    x = float(direction[0])
    y = float(direction[1])
    z = float(direction[2])
    ra = math.atan2(y, x)
    if ra < 0.0:
        ra += 2.0 * math.pi
    z = min(1.0, max(-1.0, z))
    dec = math.asin(z)
    ra_hours = ra * (12.0 / math.pi)
    dec_degrees = dec * (180.0 / math.pi)
    return ra_hours, dec_degrees


def shift_direction(direction, step_radians: float, bearing_radians: float) -> np.ndarray:
    """Przesuwa kierunek po sferze o podany kąt w podaną stronę.

    `step_radians` jest odległością kątową od wyjściowego kierunku.
    `bearing_radians` wybiera stronę w płaszczyźnie stycznej: zero idzie
    ku „wschodowi” zbudowanemu w tej funkcji, wzrost kąta kręci w stronę
    lokalnej północy. Do celowania kadru strona nie ma znaczenia fizycznego,
    ma być tylko równomierna na kole.

    Przy biegunie zwykła północ świata jest równoległa do kierunku, więc
    do zbudowania płaszczyzny brany jest inny wektor pomocniczy (punkt
    Barana albo oś y). Sam przesunięty punkt i tak jest poprawnym kierunkiem
    na sferze. Wynik jest normalizowany.
    """

    start = np.asarray(direction, dtype=np.float64)
    start = start / np.linalg.norm(start)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(reference, start))) > 0.9:
        reference = np.array([1.0, 0.0, 0.0])
    east = np.cross(reference, start)
    east = east / np.linalg.norm(east)
    north = np.cross(start, east)
    horizontal = math.cos(bearing_radians) * east + math.sin(bearing_radians) * north
    moved = start * math.cos(step_radians) + horizontal * math.sin(step_radians)
    return moved / np.linalg.norm(moved)


def camera_rotation(boresight, roll_radians: float) -> np.ndarray:
    """Macierz 3×3 z układu katalogu do układu kamery.

    Wiersze macierzy to osie kamery zapisane współrzędnymi katalogu.
    Trzeci wiersz jest środkiem kadru (oś w głąb, dodatnia przed aparatem).
    Drugi wiersz jest kierunkiem rosnącego y, czyli w dół obrazu.
    Pierwszy wiersz jest kierunkiem rosnącego x, czyli w prawo.
    Osie są prawoskrętne, więc wyznacznik macierzy wynosi 1. Odbicie
    lustrzane miałoby wyznacznik -1 i zmieniłoby chiralność figur. Solver
    takiego odbicia nie przyjmuje.

    Przy obrocie równym zero „góra” obrazu patrzy ku północnemu biegunowi
    nieba. Składowa bieguna prostopadła do osi widzenia jest tą górą.
    Dół obrazu jest do niej przeciwny. Prawo jest iloczynem wektorowym
    dołu i osi widzenia. Przy takim ustawieniu wschód wypada po lewej
    stronie kadru, tak jak na mapie nieba oglądanej od środka sfery.

    Obrót wokół osi widzenia miesza prawo i dół: dodatni kąt przesuwa
    oś „w prawo” ku osi „w dół”. Telefon nie trzyma północy u góry,
    więc ten kąt jest losowany osobno. Nie jest dystorsją. Jest częścią
    tej samej rotacji, której szuka solver.

    Gdy patrzymy prawie w biegun, składowa północy w płaszczyźnie kadru
    ma długość bliską zera i nie da się nią wyznaczyć góry. Wtedy zamiast
    bieguna brany jest punkt Barana (wektor 1, 0, 0), też rzucony na
    płaszczyznę. Zero obrotu jest wtedy określone, a dzielenie przez zero
    nie występuje. Drugi zapas, oś y, jest na wypadek, gdyby i punkt Barana
    leżał na osi widzenia. Przy biegunie nie leży.
    """

    forward = np.asarray(boresight, dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    parallel = _plane_reference(forward)
    up = parallel / np.linalg.norm(parallel)
    down = -up
    right = np.cross(down, forward)
    right = right / np.linalg.norm(right)
    cosine = math.cos(roll_radians)
    sine = math.sin(roll_radians)
    x_axis = cosine * right + sine * down
    y_axis = -sine * right + cosine * down
    return np.stack((x_axis, y_axis, forward), axis=0)


def _plane_reference(forward: np.ndarray) -> np.ndarray:
    """Kierunek „w górę” przed obrotem, leżący w płaszczyźnie kadru.

    Najpierw północ świata. Gdy jej część prostopadła do osi widzenia
    jest krótsza niż 1e-8, oś jest praktycznie biegunem i ta część nie
    nadaje się na wektor. Wtedy używany jest punkt Barana, a gdyby i on
    zniknął, oś y katalogu. Zwracany wektor nie jest jeszcze znormalizowany.
    """

    north = np.array([0.0, 0.0, 1.0])
    parallel = north - float(np.dot(north, forward)) * forward
    if np.linalg.norm(parallel) >= 1e-8:
        return parallel
    equinox = np.array([1.0, 0.0, 0.0])
    parallel = equinox - float(np.dot(equinox, forward)) * forward
    if np.linalg.norm(parallel) >= 1e-8:
        return parallel
    spare = np.array([0.0, 1.0, 0.0])
    return spare - float(np.dot(spare, forward)) * forward


def project_directions(directions, rotation, fx, fy, cx, cy):
    """Rzuca wiele kierunków katalogowych na piksele.

    `directions` ma kształt (N, 3). Mnożenie przez macierz obrotu daje
    współrzędne w kamerze: X w prawo, Y w dół, Z w głąb. Gwiazda, której
    Z jest mniejsze albo równe zero, jest za plecami aparatu albo dokładnie
    w płaszczyźnie bocznej. Nie dostaje sensownego piksela. W masce
    `in_front` ma fałsz, a odpowiadające x i y wolno zignorować.

    Dla gwiazdy z przodu:
    x = fx * (X / Z) + cx
    y = fy * (Y / Z) + cy

    Dzielenie przez Z jest rzutem środkowym na płaszczyznę Z = 1. Im dalej
    od środka kadru, tym ten sam kąt na niebie zajmuje więcej pikseli.
    Przy kącie θ od osi promień na płaszczyźnie rośnie jak tan(θ), nie jak θ.
    Zostawiamy to. Procedura w sekcji 3.2 właśnie dlatego każe liczyć kąty
    grafu na promieniach, a nie na surowych pikselach. „Wyprostowanie”
    do równomiernej skali kątowej byłoby inną kamerą niż K zapisane w pliku.

    Próg Z > 1e-8 odcina kierunki bliższe niż około 0,0006 stopnia od
    płaszczyzny bocznej. Takie gwiazdy i tak leżą daleko poza kadrem
    obiektywu trzymanego w ręce. Próg jest tylko po to, żeby nie dzielić
    przez zero.
    """

    camera = np.asarray(directions, dtype=np.float64) @ np.asarray(rotation, dtype=np.float64).T
    depth = camera[:, 2]
    in_front = depth > 1e-8
    safe = np.where(in_front, depth, 1.0)
    x = float(fx) * (camera[:, 0] / safe) + float(cx)
    y = float(fy) * (camera[:, 1] / safe) + float(cy)
    return x, y, in_front


def apply_barrel(x, y, fx, fy, cx, cy, k1: float, k2: float = 0.0):
    """Ściąga piksele ku środkowi modelem radialnym Browna–Conrady’ego.

    Najpierw piksel wraca na płaszczyznę znormalizowaną, tę samą co rzut
    otworkowy: `xn = (x - cx) / fx`, `yn = (y - cy) / fy`. Promień na tej
    płaszczyźnie to `r² = xn² + yn²`. Obserwowany punkt jest

    `xn' = xn * (1 + k1 * r² + k2 * r⁴)`

    i tak samo dla `yn'`. Potem wraca na piksel: `fx * xn' + cx`. To jest
    ten sam wzór, którego używa OpenCV przy zniekształceniu radialnym.
    Ujemne `k1` zmniejsza promień, czyli beczka szerokiego obiektywu:
    róg zdjęcia jest bliżej środka niż na samym rzucie otworkowym.
    `k2` jest drugim wyrazem. Generator zostawia go zerem, bo duży `k2`
    przy polu 78° potrafi złożyć obraz. Wyrazy styczne nie wchodzą.

    Przy `k1 = 0` i `k2 = 0` funkcja oddaje te same piksele. Gwiazda za
    kadrem nie jest tu odrzucana: o prostokącie decyduje wołający.
    """

    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    xn = (x_values - float(cx)) / float(fx)
    yn = (y_values - float(cy)) / float(fy)
    radius_sq = xn * xn + yn * yn
    factor = 1.0 + float(k1) * radius_sq + float(k2) * radius_sq * radius_sq
    return float(fx) * xn * factor + float(cx), float(fy) * yn * factor + float(cy)


def remove_barrel(x, y, fx, fy, cx, cy, k1: float, k2: float = 0.0, steps: int = 12):
    """Cofa beczkę stałopunktowo, żeby test mógł wrócić do rzutu otworkowego.

    Obserwowane `xn'` dzieli się przez `1 + k1 r² + k2 r⁴`, a `r` jest
    liczone z bieżącego przybliżenia, nie z obserwacji. Kilkanaście takich
    kroków schodzi do punktu sprzed beczki. Solver tej funkcji nie używa:
    współczynnika `k1` nie dostaje. Służy sprawdzeniu, że generator
    naprawdę zastosował wzór.
    """

    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    observed_x = (x_values - float(cx)) / float(fx)
    observed_y = (y_values - float(cy)) / float(fy)
    estimated_x = observed_x.copy()
    estimated_y = observed_y.copy()
    for _ in range(int(steps)):
        radius_sq = estimated_x * estimated_x + estimated_y * estimated_y
        factor = 1.0 + float(k1) * radius_sq + float(k2) * radius_sq * radius_sq
        factor = np.where(np.abs(factor) < 1e-8, 1.0, factor)
        estimated_x = observed_x / factor
        estimated_y = observed_y / factor
    return float(fx) * estimated_x + float(cx), float(fy) * estimated_y + float(cy)


def rays_from_pixels(x, y, fx, fy, cx, cy) -> np.ndarray:
    """Z pikseli robi wektory jednostkowe w układzie kamery.

    To jest kierunek K^{-1} [u, v, 1], potem podzielony przez długość.
    K^{-1} [u, v, 1] = ((u - cx) / fx, (v - cy) / fy, 1). Składowa w głąb
    jest dodatnia. Funkcja służy do sprawdzenia rzutu: gwiazda rzucona
    na piksel i odczytana z powrotem ma wrócić do tego samego kierunku.
    Nie jest używana przy zapisie pliku. Solver liczy ten sam promień
    u siebie, z macierzy, którą dostanie w pliku.
    """

    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    vx = (x_values - float(cx)) / float(fx)
    vy = (y_values - float(cy)) / float(fy)
    vz = np.ones_like(vx)
    rays = np.stack((vx, vy, vz), axis=-1)
    length = np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays / length


def inside_frame(x, y, width: int, height: int, in_front) -> np.ndarray:
    """Mówi, które rzuty leżą w prostokącie kadru.

    Przedział jest domknięty z lewej i otwarty z prawej: 0 należy do obrazu,
    szerokość i wysokość już nie. Tak numeruje się kolumnę i wiersz.
    Gwiazda za kamerą odpada nawet wtedy, gdy wzór na piksel dałby liczbę
    w tym przedziale. Bez maski `in_front` dzielnie przez ujemne Z
    potrafi odbić gwiazdę zza pleców na środek kadru.
    """

    return (
        np.asarray(in_front, dtype=bool)
        & (x >= 0.0)
        & (x < float(width))
        & (y >= 0.0)
        & (y < float(height))
    )
