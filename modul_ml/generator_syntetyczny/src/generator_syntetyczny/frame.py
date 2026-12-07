"""Jeden kadr: geometria, gwiazdy w polu, budżet szumu, etykiety.

Czysty rzut jest w `sky.py`. Tutaj dochodzi losowanie kadru i te składniki
szumu, które wymienia REQ-CD-B-FUN-10, i żadne inne. Kolejność losowań
jest częścią ziarna. Przestawienie wywołań generatora liczb zmieni pliki
przy tym samym ziarnie, choć każdy z kroków z osobna zostanie poprawny.

Strumień z wielkości widomej jest odwróceniem wzoru m = -2,5 log10(flux)
z sekcji 3.1 procedury. To prawo Pogsona zapisane w drugą stronę. Nie ma
tu wywołania biblioteki fotometrycznej.

Scalanie par bliższych niż jedno FWHM idzie za sekcją 2.3 i za progiem
ostrym z `merge_close` w `serwisy/model_a/src/model_a/detect/find.py`:
odległość równa FWHM pary nie scala. Szkielet zbiorów rozłącznych jest
zapisany tutaj, żeby generator nie wciągał OpenCV ani photutils. Nie jest
wklejką z zewnętrznego wątku.
"""

from dataclasses import dataclass
import math

import numpy as np

from generator_syntetyczny.sky import (
    camera_rotation,
    equivalent_mm_from_field,
    focal_length_px,
    horizontal_field_radians,
    inside_frame,
    project_directions,
    radec_from_direction,
    shift_direction,
)


# Geometria kadru. Tych liczb nie ma w budżecie szumu. Procedura nie rozpisuje
# pola widzenia generatora, a bez pola nie ma kadru. Domyślny zakres idzie
# od około 10° (ekwiwalent około 200 mm: w kadrze zostaje jedna albo dwie
# figury) do 78° (ekwiwalent około 22 mm: figur jest kilka do kilkunastu).
# Losowanie idzie po logarytmie ogniskowej, nie po samym kącie, bo inaczej
# szeroki koniec przedziału zjada prawie cały zestaw.
FIELD_MIN_DEG = 10.0
FIELD_MAX_DEG = 78.0
WIDTH_MIN_PX = 1600
WIDTH_MAX_PX = 4032
PORTRAIT_PROBABILITY = 0.5
ASPECTS = ((4, 3), (3, 2), (16, 9))

# Gwiazda, w którą celujemy, zostaje w wewnętrznych 72% koła wpisanego
# w prostokąt kadru. Reszta jest zapasem. Szum 1,5 piksela nie wynosi jej
# za krawędź, a środek kadru nie stoi zawsze na samym pikselu gwiazdy.
ANCHOR_DISK_FRACTION = 0.72

POINT_CEILING = 1000
FALSE_POINT_FRACTION = 0.10


@dataclass
class Sensor:
    """Rozmiar obrazu i prawdziwa ogniskowa, jeszcze bez błędu z budżetu.

    `field_radians` jest polem wzdłuż `width`. `fx` i `fy` są równe.
    `cx` i `cy` są środkiem kadru. `equivalent_mm` jest tą samą informacją
    co pole, przeliczoną na ekwiwalent 35 mm, żeby dało się ją przeczytać
    obok liczby z EXIF.
    """

    width: int
    height: int
    field_radians: float
    fx: float
    fy: float
    cx: float
    cy: float
    equivalent_mm: float


@dataclass
class Pose:
    """Gdzie patrzy kadr i jak jest obrócony wokół osi widzenia.

    `rotation` przeprowadza wektor katalogowy do układu kamery. `target_id`
    jest figurą, na którą ten kadr został wylosowany przy równaniu liczebności.
    Na kadrze mogą być też inne figury. `anchor_hip` jest gwiazdą tej figury,
    od której odsunęliśmy środek. Ma leżeć w kadrze, zanim zacznie się budżet
    szumu. Po usunięciu 20% może jej w pliku punktów już nie być.
    """

    boresight: np.ndarray
    ra_hours: float
    dec_degrees: float
    roll_radians: float
    rotation: np.ndarray
    target_id: str
    anchor_hip: int


@dataclass
class PointRecord:
    """Jedna detekcja, która może trafić do pliku Modelu A.

    `noise` równe 1 to punkt bez gwiazdy. Ma puste współrzędne katalogowe.
    `figure_ids` jest puste i dla szumu, i dla gwiazdy pola. Gwiazda pola
    ma `noise` równe 0 i pustą krotkę. Wierzchołek ma w krotce każdą figurę,
    której łamana zawiera jego HIP. `magnitude` zostaje katalogowa także
    wtedy, gdy strumień został obcięty przez nasycenie.
    """

    x: float
    y: float
    flux: float
    saturation: int
    hip: int
    ra_hours: float | None
    dec_degrees: float | None
    magnitude: float | None
    noise: int
    figure_ids: tuple


@dataclass
class Frame:
    """Wynik jednego losowania, gotowy do zapisania dwoma plikami.

    `reported_fx` jest ogniskową wpisaną do pliku Modelu A. Różni się od
    `sensor.fx` o skalę z budżetu. Piksele prawdziwych gwiazd były liczone
    przy `sensor.fx`. Plik weryfikacji trzyma obie liczby. `segments` to
    odcinki, których oba końce zostały w `points`, jako (indeks figury,
    indeks punktu, indeks punktu).
    """

    number: int
    seed: int
    sensor: Sensor
    pose: Pose
    reported_fx: float
    reported_fy: float
    fwhm: float
    points: list
    segments: list
    magnitude_limit: float


def flux_from_magnitude(magnitude: float) -> float:
    """Zamienia wielkość widomą na strumień zapisywany przy gwieździe.

    Procedura liczy później wielkość instrumentalną jako -2,5 log10(flux).
    W drugą stronę flux = 10 ** (-0,4 * wielkość). Jaśniejsza gwiazda,
    czyli mniejsza liczba magnitudy, dostaje większy strumień. Dla gwiazdy
    nienasyconej z tego strumienia wychodzi z powrotem jej wielkość katalogowa.

    Jedynka przy magnitudzie zero jest wybranym zerem skali. Przeskalowanie
    wszystkich strumieni kadru tą samą dodatnią stałą nie zmienia różnicy
    m - m_10, więc wspólnego zera skali się nie losuje. Różnice między
    gwiazdami rusza osobno `_apply_magnitude_noise`, odchyleniem
    `MAGNITUDE_SIGMA`, zanim saturacja obetnie strumień.
    """

    return 10.0 ** (-0.4 * float(magnitude))


def share_count(count: int, fraction: float) -> int:
    """Ile sztuk daje udział `fraction` z `count`, z połówką zaokrągloną w górę.

    Przy 10 gwiazdach i udziale 0,2 wychodzi 2. Przy 1 gwieździe i udziale
    0,2 wychodzi 0: nie usuwamy jedynej gwiazdy tylko dlatego, że ułamek
    zaokrągliłby się w którąś stronę przy regule bankowej. Połówka (dokładnie
    0,5) idzie w górę, a nie do najbliższej parzystej, żeby wynik nie zależał
    od `round` Pythona.
    """

    if count < 0:
        raise ValueError("Liczba gwiazd nie może być ujemna.")
    return int(math.floor(count * float(fraction) + 0.5))


def check_field_bounds(field_min_deg: float, field_max_deg: float) -> tuple:
    """Sprawdza, że podana szerokość kadru jest przedziałem kątów w stopniach.

    Dolna granica może być równa górnej: wtedy każdy kadr dostaje tę jedną
    szerokość. Przedział 2°–120° jest polem obiektywu, od długiego tele
    (około 1000 mm) do bardzo szerokiego kąta. Poniżej 2° zostaje już pole
    teleskopu, powyżej 120° kadr obejmuje więcej niż jedną czwartą nieba
    i przestaje być zdjęciem jednej sceny. Funkcja zwraca obie granice jako
    liczby zmiennoprzecinkowe, już po tym sprawdzeniu.
    """

    low = float(field_min_deg)
    high = float(field_max_deg)
    if not math.isfinite(low) or not math.isfinite(high) or low > high or low < 2.0 or high > 120.0:
        raise ValueError(
            "Szerokość kadru ma rosnąć i leżeć między 2 a 120 stopniami."
        )
    return low, high


def sample_field_radians(rng, field_min_deg: float, field_max_deg: float) -> float:
    """Losuje poziome pole widzenia tak, żeby wąski i szeroki kadr miały szansę.

    Najpierw granice w stopniach zamieniane są na ekwiwalent ogniskowej
    wzorem z `equivalent_mm_from_field`: f = 18 / tan(pole / 2). Węższe
    pole ma dłuższą ogniskową, więc dolny kąt ląduje na górnym milimetrze.
    Z tego przedziału milimetrów losowana jest jedna liczba jednostajnie
    na logarytmie. Kąt kadru wraca wzorem 2 * atan(18 / f), tym samym co
    w sekcji 1.4 procedury.

    Logarytm jest tu dlatego, że przesłona obiektywu podwaja ogniskową,
    a nie dokłada stałą liczbę stopni. Między 10° a 20° mieści się jedna
    albo dwie figury, między 50° a 78° jest ich kilka do kilkunastu.
    Jednostajny kąt na całym przedziale 10°–78° kładłby większość kadrów
    po szerokiej stronie, bo ten kawałek przedziału jest dłuższy. Wtedy
    zdjęć z jedną figurą prawie by nie było. Jednakowe granice dają
    dokładnie ten jeden kąt. Wywołanie generatora i tak następuje, żeby
    reszta ziarna nie przesunęła się względem kadru o zmiennej szerokości.
    """

    low, high = check_field_bounds(field_min_deg, field_max_deg)
    focal_long = equivalent_mm_from_field(math.radians(low))
    focal_short = equivalent_mm_from_field(math.radians(high))
    log_focal = float(rng.uniform(math.log(focal_short), math.log(focal_long)))
    return horizontal_field_radians(math.exp(log_focal))


def choose_sensor(
    rng: np.random.Generator,
    field_min_deg: float = FIELD_MIN_DEG,
    field_max_deg: float = FIELD_MAX_DEG,
) -> Sensor:
    """Losuje szerokość kątową kadru i liczbę pikseli.

    Pole w poziomie bierze `sample_field_radians`: ogniskowa jednostajna
    na logarytmie, między podanymi kątami. Domyślnie jest to 10°–78°.
    Liczba pikseli szerokości, zanim ewentualnie zamienimy boki, jest
    jednostajna między WIDTH_MIN_PX a WIDTH_MAX_PX. Proporcja jest jedną
    z trzech: 4:3, 3:2 albo 16:9. Z prawdopodobieństwem PORTRAIT_PROBABILITY
    boki są zamieniane, bo telefon bywa trzymany w pionie.

    Po zamianie `field_radians` nadal jest polem wzdłuż ostatecznej szerokości,
    tej z pliku. Ogniskowa w pikselach jest (szerokość / 2) / tan(pole / 2).
    Wysokość nie wchodzi do fx. To jest wiązanie 36 mm z szerokością kadru
    z REQ-CD-PRE-FUN-09. Detektor Modelu A przy pionowym kadrze bierze dłuższy
    bok. Tutaj piksele i macierz powstają razem, więc muszą używać tej samej
    szerokości. Inaczej promień odczytany z K nie wróciłby do gwiazdy.

    Piksel jest kwadratowy, więc fy jest równe fx. Środek kadru to połowa
    szerokości i połowa wysokości. Osobnego punktu głównego nie losujemy.
    """

    field = sample_field_radians(rng, field_min_deg, field_max_deg)
    width = int(rng.integers(WIDTH_MIN_PX, WIDTH_MAX_PX + 1))
    aspect_index = int(rng.integers(0, len(ASPECTS)))
    ratio_w, ratio_h = ASPECTS[aspect_index]
    height = int(round(width * ratio_h / ratio_w))
    if float(rng.random()) < PORTRAIT_PROBABILITY:
        width, height = height, width
    if width < 2 or height < 2:
        raise RuntimeError("Wylosowany kadr ma bok krótszy niż 2 piksele.")
    fx = focal_length_px(width, field)
    return Sensor(
        width=width,
        height=height,
        field_radians=field,
        fx=fx,
        fy=fx,
        cx=width / 2.0,
        cy=height / 2.0,
        equivalent_mm=equivalent_mm_from_field(field),
    )


def choose_pose(stars, vertex_hips, target_id: str, sensor: Sensor, rng) -> Pose:
    """Ustawia środek kadru przy gwieździe wybranej figury i losuje obrót.

    Najpierw brana jest jedna gwiazda figury, każda z jednakową szansą.
    Środek kadru odsuwa się od niej o kąt jednostajny od zera do
    ANCHOR_DISK_FRACTION promienia koła wpisanego w prostokąt. Kierunek
    odsunięcia jest jednostajny na kole. Koło wpisane jest mniejsze z dwóch
    półkątów: poziomego (połowa pola) i pionowego (atan połowy wysokości
    przez fx). Gwiazda odsunięta nie dalej niż promień tego koła zostaje
    w prostokącie przy każdym obrocie wokół osi, bo obrót nie zmienia
    odległości od środka.

    Dzięki temu kadr jest „o tej figurze”, a nie o losowym kawałku nieba.
    Jednostajne losowanie środka po całej sferze dawałoby duże figury
    o wiele częściej niż małe. Równanie liczebności jest zrobione wcześniej,
    wyborem `target_id`. Tu tylko stawiamy kadr tak, żeby ta figura miała
    w polu przynajmniej gwiazdę kotwiczącą.

    Obrót wokół osi widzenia jest jednostajny na pełnym okręgu. Przy zerze
    północ byłaby u góry. Telefon tak nie leży i solver i tak szuka pełnej
    rotacji, więc zamrożenie północy u góry uczyłoby sieć przypadku, którego
    na zdjęciu nie ma.
    """

    available = [hip for hip in vertex_hips if hip in stars.hip_row]
    if not available:
        raise ValueError(
            f"Figura {target_id} nie ma gwiazdy jaśniejszej niż limit katalogu."
        )
    anchor_hip = int(available[int(rng.integers(0, len(available)))])
    anchor = stars.direction[stars.hip_row[anchor_hip]]
    half_width = sensor.field_radians / 2.0
    half_height = math.atan((sensor.height / 2.0) / sensor.fx)
    inscribed = min(half_width, half_height)
    step = float(rng.uniform(0.0, ANCHOR_DISK_FRACTION * inscribed))
    bearing = float(rng.uniform(0.0, 2.0 * math.pi))
    boresight = shift_direction(anchor, step, bearing)
    roll = float(rng.uniform(0.0, 2.0 * math.pi))
    rotation = camera_rotation(boresight, roll)
    ra_hours, dec_degrees = radec_from_direction(boresight)
    return Pose(
        boresight=boresight,
        ra_hours=ra_hours,
        dec_degrees=dec_degrees,
        roll_radians=roll,
        rotation=rotation,
        target_id=target_id,
        anchor_hip=anchor_hip,
    )


def stars_in_frame(stars, pose: Pose, sensor: Sensor):
    """Zwraca indeksy gwiazd katalogu, które wpadły w prostokąt, oraz piksele.

    Rzut idzie prawdziwą ogniskową, jeszcze bez błędu ±5%. Błąd ogniskowej
    jest dopisywany później, tylko do liczby w pliku, i nie przesuwa pikseli.
    Inaczej plik byłby spójny z błędnym K i błąd nic by solverowi nie robił.

    Jasność została obcięta przy wczytaniu katalogu. Tutaj nie ma drugiego
    cięcia magnitudy: w kadrze są wszystkie wczytane gwiazdy, których piksel
    leży w prostokącie i które są przed aparatem.
    """

    x, y, in_front = project_directions(
        stars.direction,
        pose.rotation,
        sensor.fx,
        sensor.fy,
        sensor.cx,
        sensor.cy,
    )
    mask = inside_frame(x, y, sensor.width, sensor.height, in_front)
    indices = np.flatnonzero(mask)
    return indices, x, y


def _catalog_record(stars, figures, index: int, x: float, y: float) -> PointRecord:
    """Składa rekord prawdziwej gwiazdy z wiersza katalogu i z piksela.

    Strumień wychodzi z wielkości widomej. Bit nasycenia jest na razie zerem.
    Przynależność do figur jest krotką identyfikatorów albo krotką pustą,
    gdy HIP nie stoi na żadnej łamanej albo gwiazda w ogóle nie ma HIP.
    """

    hip = int(stars.hip[index])
    magnitude = float(stars.magnitude[index])
    figure_ids = figures.members.get(hip, ()) if hip >= 0 else ()
    return PointRecord(
        x=float(x),
        y=float(y),
        flux=flux_from_magnitude(magnitude),
        saturation=0,
        hip=hip,
        ra_hours=float(stars.ra_hours[index]),
        dec_degrees=float(stars.dec_degrees[index]),
        magnitude=magnitude,
        noise=0,
        figure_ids=tuple(figure_ids),
    )


def _false_points(count: int, flux_low: float, flux_high: float, width: int, height: int, rng):
    """Dokłada punkty bez gwiazdy, równomiernie w prostokącie kadru.

    Budżet mówi, ile ich jest, i nie mówi, jak jasne. Na zdjęciach dodatkowe
    punkty Modelu A są słabymi szczytami, nie drugą kopią najjaśniejszej
    gwiazdy. Strumień jest więc losowany jednostajnie w logarytmie od
    najsłabszej prawdziwej gwiazdy tego kadru do mediany, nie do maksimum.
    Przedział bierze się sprzed obcięcia nasyceniem, żeby sufit 2 mag nie
    ściągnął też szumu. Gdy w kadrze jest jedna gwiazda, mediana jest nią
    samą i szum dostaje jej strumień.

    Położenie jest jednostajne w [0, szerokość) × [0, wysokość). Punkt nie
    dostaje HIP ani magnitudy. Etykieta szumu jest jedynką, etykieta gwiazdy
    pola zerem, wszystkie figury zerem. Bit nasycenia zostaje zerem: budżet
    nasyca gwiazdy jaśniejsze niż 2 mag, a nie szum.
    """

    made = []
    if count <= 0:
        return made
    log_low = math.log(flux_low)
    log_high = math.log(flux_high)
    for _ in range(count):
        if log_high == log_low:
            flux = flux_low
        else:
            flux = math.exp(float(rng.uniform(log_low, log_high)))
        made.append(
            PointRecord(
                x=float(rng.uniform(0.0, width)),
                y=float(rng.uniform(0.0, height)),
                flux=flux,
                saturation=0,
                hip=-1,
                ra_hours=None,
                dec_degrees=None,
                magnitude=None,
                noise=1,
                figure_ids=(),
            )
        )
    return made


def build_segments(points, figures):
    """Układa odcinki łamanych, których oba końce zostały na liście punktów.

    Indeks figury jest pozycją w `figures.ids`. Indeksy punktów są pozycjami
    na już obciętej i posortowanej liście. Odcinek, w którym katalog podaje
    ten sam HIP dwa razy pod rząd, jest pomijany. Nie powstaje też odcinek
    między sąsiadami usuniętej gwiazdy: A-B-C przy brakującym B nie zamienia
    się w A-C. Takiego odcinka w katalogu nie ma.

    Jeden HIP ma jeden punkt. Gdyby po scaleniu zostało ich więcej, odcinek
    używa pierwszego. Na tym generatorze drugi punkt tej samej gwiazdy nie
    powstaje, bo katalog ma jeden wiersz na HIP.
    """

    hip_index = {}
    for index, point in enumerate(points):
        if point.noise or point.hip < 0:
            continue
        hip_index.setdefault(point.hip, index)
    segments = []
    for figure_index, figure_lines in enumerate(figures.lines):
        for line in figure_lines:
            previous = None
            for hip in line:
                if previous is not None and previous != hip:
                    start = hip_index.get(previous)
                    end = hip_index.get(hip)
                    if start is not None and end is not None and start != end:
                        segments.append((figure_index, start, end))
                previous = hip
    return segments


def make_frame(
    stars,
    figures,
    target_id: str,
    rng,
    number: int,
    seed: int,
    field_min_deg: float = FIELD_MIN_DEG,
    field_max_deg: float = FIELD_MAX_DEG,
) -> Frame:
    """Składa jeden kadr od losowania pola do listy punktów i etykiet.

    Kolejność jest wiążąca dla ziarna i dla sensu budżetu:

    1. Losowany jest rozmiar kadru i poza. Szerokość kątowa jest ogniskową
       z logarytmu, między `field_min_deg` a `field_max_deg`. Środek stoi
       przy figurze `target_id`.
    2. Znajdowane są wszystkie gwiazdy katalogu w prostokącie, przy prawdziwej
       ogniskowej. Gwiazda kotwicząca musi zostać. Jeśli jej nie ma, rzut albo
       zapas koła wpisanego jest zły i kadr nie jest zapisywany.
    3. Dokładane jest 10% punktów szumu względem liczby prawdziwych gwiazd
       w prostokącie.

    Plik punktów nie dostaje nazwy figury ani HIP. Dostaje je plik weryfikacji,
    w tej samej kolejności punktów.
    """

    sensor = choose_sensor(rng, field_min_deg, field_max_deg)
    figure_index = figures.ids.index(target_id)
    pose = choose_pose(stars, figures.vertex_hips[figure_index], target_id, sensor, rng)
    indices, pixel_x, pixel_y = stars_in_frame(stars, pose, sensor)
    visible = [
        _catalog_record(stars, figures, int(index), float(pixel_x[index]), float(pixel_y[index]))
        for index in indices
    ]
    if not any(record.hip == pose.anchor_hip for record in visible):
        raise RuntimeError(
            "Gwiazda kotwicząca wypadła z kadru. "
            "Odsunięcie środka jest za duże albo rzut nie trzyma prostokąta."
        )

    in_frame = len(visible)
    false_count = share_count(in_frame, FALSE_POINT_FRACTION)
    true_flux = np.array([record.flux for record in visible], dtype=np.float64)
    flux_low = float(true_flux.min())
    flux_high = float(np.median(true_flux))
    kept = list(visible)
    kept.extend(_false_points(false_count, flux_low, flux_high, sensor.width, sensor.height, rng))
    kept = sorted(kept, key=lambda record: (-record.flux, record.y, record.x))
    segments = build_segments(kept, figures)
    return Frame(
        number=number,
        seed=seed,
        sensor=sensor,
        pose=pose,
        reported_fx=sensor.fx,
        reported_fy=sensor.fy,
        fwhm=0.0,
        points=kept,
        segments=segments,
        magnitude_limit=float(stars.magnitude_limit),
    )
