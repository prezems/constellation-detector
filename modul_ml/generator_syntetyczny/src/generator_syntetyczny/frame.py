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
    apply_barrel,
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

# Szerokość połówkowa do scalenia pary. 3,5 px jest zapasem detektora, gdy
# obrazu nie ma. Pomiar na zdjęciach z repozytorium dał dwa skupiska, i
# generator losuje z nich (`sample_fwhm`). Stała zostaje dla testu progu
# „bliżej niż jedno FWHM”, nie jako szerokość każdego kadru.
NOMINAL_FWHM_PX = 3.5
# 86 kadrów `dane/Constellation Datasest/stars`: min 2,147, max 3,092, mediana 2,63.
FWHM_CLEAN_MIN_PX = 2.147
FWHM_CLEAN_MAX_PX = 3.092
# 7 JPEG-ów `dane/przykladowe_zdjecia`: min 4,742, max 5,787, mediana 4,90.
FWHM_PHONE_MIN_PX = 4.742
FWHM_PHONE_MAX_PX = 5.787
# Oba skupiska wchodzą tak samo często. Między 3,1 a 4,7 px nie było żadnego zdjęcia.
FWHM_PHONE_PROBABILITY = 0.5
POINT_CEILING = 1000

# Budżet z REQ-CD-B-FUN-10 i z sekcji 5.11 procedury. Nie dopisuje się
# tu kolejnych udziałów: ani chmur, ani winiety, ani drugiego szumu.
CENTROID_SIGMA_PX = 1.5
REMOVAL_FRACTION = 0.20
FALSE_POINT_FRACTION = 0.10
SATURATION_PROBABILITY = 0.30
SATURATION_BRIGHTER_THAN = 2.0
FOCAL_SCALE_HALF_WIDTH = 0.05

# Beczka szerokiego obiektywu telefonu, model radialny OpenCV.
# Ujemne k1 ściąga róg ku środkowi. Przedział −0,18…−0,06 bierze się
# z |k1| = 0,148 zmierzonego dla iPhone 12 przy powiększeniu 1,0
# (The Photogrammetric Record, 2025) i z zakresu 0,08–0,25 podawanego
# jako typowa korekta szerokiego obiektywu telefonu. k2 zostaje zerem:
# drugi wyraz przy polu 78° potrafi złożyć skalę w rogu. Osiemdziesiąt
# procent kadrów losuje k1 z tego przedziału. Reszta ma zero, bo telefon
# często prostuje JPEG albo pole jest na tyle wąskie, że beczka w rogu
# jest słaba. To nie jest pomiar Modelu A na zdjęciach z tego repozytorium.
BARREL_PROBABILITY = 0.80
BARREL_K1_MIN = -0.18
BARREL_K1_MAX = -0.06

# Szum wielkości każdej gwiazdy z osobna, zanim saturacja obetnie strumień.
# Wspólne przesunięcie wszystkich strumieni kasuje się w różnicy m − m10,
# więc sieć i tak nie widzi zera skali. Ten szum rusza różnice między
# gwiazdami, żeby wagi nie wkuwały dokładnej wielkości katalogowej.
# Odchylenie 0,3 jest założeniem startowym, tym samym trybem co 1,5 px.
# Nie jest pomiarem detektora.
MAGNITUDE_SIGMA = 0.3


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
class OmittedStar:
    """Prawdziwa gwiazda, która była w polu i nie weszła do pliku punktów.

    `reason` jest jednym z: `usunieta` (budżet 20%), `poza_kadrem` (szum
    centroidu wyniósł ją za krawędź), `scalona` (przegrała scalenie z bliższym
    jaśniejszym punktem), `sufit` (była poza tysiącem najjaśniejszych),
    `kadr_bez_gwiazd` (kadr należy do udziału bez gwiazd katalogu i każda
    prawdziwa gwiazda schodzi z pliku punktów, zostaje sam szum).
    To nie są etykiety sieci. Sieć dostaje tylko punkty, które zostały.
    """

    x: float
    y: float
    hip: int
    ra_hours: float
    dec_degrees: float
    magnitude: float
    reason: str
    figure_ids: tuple


@dataclass
class FrameCounts:
    """Liczniki jednego kadru, zanim cokolwiek zostanie zaokrąglone w manifeście.

    `in_frame` jest liczbą prawdziwych gwiazd w prostokącie przed budżetem.
    `false_points` jest liczbą dołożonych punktów szumu. `after_merge` jest
    liczbą detekcji po scaleniu, jeszcze przed sufitem. `cut_by_ceiling`
    liczy wszystkie detekcje zdjęte sufitem, także szum. Na liście pominiętych
    z powodem `sufit` są tylko prawdziwe gwiazdy. Szum odcięty sufitem nie
    jest gwiazdą i nie dostaje statusu.
    """

    in_frame: int
    removed: int
    left_frame: int
    false_points: int
    merged_away: int
    after_merge: int
    cut_by_ceiling: int
    saturation_candidates: int
    saturated: int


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
    focal_scale: float
    fwhm: float
    points: list
    segments: list
    omitted: list
    counts: FrameCounts
    magnitude_limit: float
    radial_k1: float = 0.0
    without_stars: bool = False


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


def sample_fwhm(rng) -> float:
    """Losuje szerokość połówkową z pomiaru Modelu A na zdjęciach w repozytorium.

    Na 86 kadrach zbioru gwiazd FWHM mieści się w 2,147–3,092 px. Na siedmiu
    zdjęciach telefonu mieści się w 4,742–5,787 px. Między tymi przedziałami
    nie wypadło żadne zdjęcie, więc jeden przedział od 2 do 6 px wkładałby
    szerokości, których detektor na tych plikach nie zmierzył. Każdy kadr
    bierze jeden z dwóch przedziałów, z równym prawdopodobieństwem, i w nim
    liczbę jednostajną. Ta liczba scala pary i jest wpisywana do pliku jako
    `fwhm`. Stała 3,5 px zostaje tylko tam, gdzie test sprawdza sam próg
    odległości, bez zdjęcia.
    """

    if float(rng.random()) < FWHM_PHONE_PROBABILITY:
        low, high = FWHM_PHONE_MIN_PX, FWHM_PHONE_MAX_PX
    else:
        low, high = FWHM_CLEAN_MIN_PX, FWHM_CLEAN_MAX_PX
    return float(rng.uniform(low, high))


def faint_removal_weights(records) -> np.ndarray:
    """Wagi, z którymi 20% gwiazd wypada: słabsza znacznie częściej niż jasna.

    Na 86 czystych zdjęciach prawie każdy punkt Modelu A leży na lokalnym
    maksimum jasności, a zostaje jasny koniec listy. Zakres strumienia
    zatrzymanych punktów ma medianę 6,95 wielkości. Na telefonie mediana
    tego zakresu to 4,8 wielkości. Detektor ucina więc słaby ogon, a nie
    losową piątą część łącznie z najjaśniejszymi wierzchołkami.

    Waga gwiazdy jest odwrotnością jej strumienia. Pięć wielkości różnicy
    to sto razy mniejszy strumień i sto razy większa waga. Udział sztuk
    zostaje 20%. Inna jest tylko kolejka, z której te sztuki są brane.
    """

    flux = np.array([max(float(record.flux), 1e-12) for record in records], dtype=np.float64)
    weight = 1.0 / flux
    return weight / float(weight.sum())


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


def _omit_from(record: PointRecord, reason: str) -> OmittedStar:
    """Przepisuje prawdziwą gwiazdę na listę tych, których nie ma w pliku punktów."""

    return OmittedStar(
        x=record.x,
        y=record.y,
        hip=record.hip,
        ra_hours=record.ra_hours,
        dec_degrees=record.dec_degrees,
        magnitude=record.magnitude,
        reason=reason,
        figure_ids=record.figure_ids,
    )


def sample_barrel_k1(rng) -> float:
    """Losuje współczynnik beczki albo zero.

    Najpierw jeden rzut jednostajny z odcinka [0, 1). Gdy jest mniejszy
    niż `BARREL_PROBABILITY`, drugi rzut bierze `k1` z przedziału
    [`BARREL_K1_MIN`, `BARREL_K1_MAX`]. Inaczej kadr zostaje przy zerze
    i drugiego rzutu nie ma. Oba rzuty wchodzą do ziarna w tym miejscu,
    po wyborze ogniskowej i przed szumem centroidu.
    """

    if float(rng.random()) >= BARREL_PROBABILITY:
        return 0.0
    return float(rng.uniform(BARREL_K1_MIN, BARREL_K1_MAX))


def _apply_barrel(stars_index, pixel_x, pixel_y, sensor: Sensor, k1: float):
    """Przesuwa piksele beczką i zostawia tylko te, które nadal są w prostokącie.

    `k1` równe zero nic nie przesuwa. Ujemne ściąga róg ku środkowi, więc
    gwiazda z brzegu zwykle zostaje w kadrze. Gdy jednak wyjdzie, schodzi
    z listy widocznych. Zwraca indeksy, które zostały, oraz pełne tablice
    pikseli po beczce.
    """

    distorted_x, distorted_y = apply_barrel(
        pixel_x,
        pixel_y,
        sensor.fx,
        sensor.fy,
        sensor.cx,
        sensor.cy,
        k1,
    )
    inside = inside_frame(
        distorted_x,
        distorted_y,
        sensor.width,
        sensor.height,
        np.ones(len(distorted_x), dtype=bool),
    )
    kept = np.asarray([int(index) for index in stars_index if bool(inside[int(index)])], dtype=int)
    lost = [int(index) for index in stars_index if not bool(inside[int(index)])]
    return kept, lost, distorted_x, distorted_y


def _apply_magnitude_noise(records, rng) -> None:
    """Dodaje każdej prawdziwej gwieździe szum wielkości i przelicza strumień.

    Odchylenie jest `MAGNITUDE_SIGMA`. Wielkość katalogowa w rekordzie
    zostaje, bo plik weryfikacji ma podać prawdę, a plik punktów strumień
    po szumie. Szum, czyli punkt bez gwiazdy, nie ma wielkości katalogowej
    i tu nie jest ruszany. Saturacja przychodzi później i obcina już ten
    zaszumiony strumień.
    """

    for record in records:
        if record.noise or record.magnitude is None:
            continue
        shifted = float(record.magnitude) + float(rng.normal(0.0, MAGNITUDE_SIGMA))
        record.flux = flux_from_magnitude(shifted)


def _apply_centroid_noise(records, rng, width: int, height: int):
    """Dodaje do x i do y niezależny szum normalny o odchyleniu 1,5 piksela.

    Jeden rzut na współrzędną, bez ponawiania. Punkt, który po szumie ma
    x poza [0, szerokość) albo y poza [0, wysokość), schodzi z listy detekcji.
    Detektor na obrazie też nie oddaje środka leżącego za krawędzią. Taki
    ubytek jest liczony osobno jako `poza_kadrem`. Nie jest dopisany do 20%:
    dwadzieścia procent zostało zdjęte wcześniej, celowo, z gwiazd jeszcze
    na prawdziwych pikselach.

    Gwiazda kotwicząca stoi w wewnętrznej części kadru, więc ten krok jej
    nie rusza. Może ruszyć gwiazdę, która i tak leżała na samej krawędzi.
    """

    kept = []
    gone = []
    for record in records:
        record.x = record.x + float(rng.normal(0.0, CENTROID_SIGMA_PX))
        record.y = record.y + float(rng.normal(0.0, CENTROID_SIGMA_PX))
        inside = 0.0 <= record.x < width and 0.0 <= record.y < height
        if inside:
            kept.append(record)
        else:
            gone.append(_omit_from(record, "poza_kadrem"))
    return kept, gone


def _saturate(records, rng):
    """Stawia bit nasycenia części gwiazd jaśniejszych niż 2 mag i obcina strumień.

    Każda taka gwiazda dostaje bit niezależnie, z prawdopodobieństwem 0,3.
    Nie zaokrąglam 30% z liczby gwiazd na kadrze, bo przy jednej albo dwóch
    jasnych gwiazdach zaokrąglenie prawie zawsze daje zero i bit nigdy by
    nie wystąpił. Na wielu kadrach średnia i tak schodzi do 0,3.

    Sam bit przy pełnym strumieniu katalogowym mówiłby sieci odwrotność tego,
    co opisuje sekcja 3.1: tam strumień gwiazdy na suficie kodu jest obcięty,
    a bit tylko o tym ostrzega. Dlatego nasycona gwiazda dostaje strumień
    nie większy niż strumień gwiazdy 2 mag. Dwie mag to próg już nazwany
    w budżecie, nie nowa liczba. Gwiazda 1,9 mag, która nie wylosowała bitu,
    zostaje jaśniejsza w strumieniu od nasyconego Syriusza. O to chodzi:
    po nasyceniu samej liczby strumienia nie wolno czytać jako jasności.

    Wielkość katalogowa w rekordzie się nie zmienia. Plik weryfikacji nadal
    podaje prawdziwą magnitudę, a plik punktów podaje obcięty strumień i bit.
    """

    cap = flux_from_magnitude(SATURATION_BRIGHTER_THAN)
    candidates = 0
    saturated = 0
    for record in records:
        if record.magnitude is None or record.magnitude >= SATURATION_BRIGHTER_THAN:
            continue
        candidates += 1
        if float(rng.random()) >= SATURATION_PROBABILITY:
            continue
        record.saturation = 1
        if record.flux > cap:
            record.flux = cap
        saturated += 1
    return candidates, saturated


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


def _challenger_wins(current: PointRecord, other: PointRecord) -> bool:
    """Mówi, czy `other` zostaje zamiast `current` przy scaleniu pary.

    Wyższy strumień wygrywa. Przy równym strumieniu zostaje prawdziwa gwiazda,
    a nie punkt szumu: inaczej punkt dołożony z budżetu, który spadł na ten
    sam piksel z tym samym strumieniem, kasowałby wierzchołek bez powodu
    z sekcji 2.3. Przy pełnym remisie zostaje wcześniejszy rekord, żeby wynik
    nie zależał od kolejności przeglądania grupy.
    """

    if other.flux > current.flux:
        return True
    if other.flux < current.flux:
        return False
    if other.noise < current.noise:
        return True
    return False


def merge_records(records, fwhm: float):
    """Scala pary bliższe niż jedno FWHM i oddaje przegrane prawdziwe gwiazdy.

    Odległość równa FWHM nie scala. Porównanie jest na kwadracie odległości,
    bez pierwiastka. Grupy liczy struktura zbiorów rozłącznych: punkt wskazuje
    rodzica, a przy szukaniu korzenia ścieżka jest skracana. Z grupy zostaje
    rekord wygrany przez `_challenger_wins`. Prawdziwa gwiazda, która przegrała,
    wraca drugą listą z przeznaczeniem `scalona`. Przegrany punkt szumu znika.
    Nie był gwiazdą, więc nie ma statusu do zapisania.

    Przy mniej niż dwóch punktach albo przy niedodatnim FWHM nic się nie scala.
    """

    if len(records) < 2 or fwhm <= 0:
        return list(records), []
    limit = fwhm * fwhm
    parent = list(range(len(records)))

    def find(index: int) -> int:
        """Zwraca korzeń grupy tego punktu i po drodze skraca ścieżkę rodziców.

        Bez skracania każdy kolejny punkt pary szedłby od nowa po całej
        liście. Po skróceniu następne szukanie zaczyna się bliżej korzenia.
        Wynik grupy od tego skrótu się nie zmienia.
        """

        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, first in enumerate(records):
        for j in range(i + 1, len(records)):
            second = records[j]
            distance = (first.x - second.x) ** 2 + (first.y - second.y) ** 2
            if distance >= limit:
                continue
            root_i = find(i)
            root_j = find(j)
            if root_i != root_j:
                parent[root_j] = root_i

    groups = {}
    for index in range(len(records)):
        groups.setdefault(find(index), []).append(index)

    kept = []
    merged_away = []
    for indexes in groups.values():
        winner = indexes[0]
        for index in indexes[1:]:
            if _challenger_wins(records[winner], records[index]):
                winner = index
        kept.append(records[winner])
        for index in indexes:
            if index == winner:
                continue
            if records[index].noise == 0:
                merged_away.append(_omit_from(records[index], "scalona"))
    return kept, merged_away


def order_and_cut(records, ceiling: int):
    """Sortuje malejąco po strumieniu i zostawia co najwyżej `ceiling` punktów.

    Remis strumienia rozstrzyga mniejszy y, a potem mniejszy x. Tak sortuje
    detektor po scaleniu, i plik punktów ma być w tej kolejności. Odcięte
    prawdziwe gwiazdy wracają z powodem `sufit`. Odcięty szum znika. Sekcja
    2.2 mówi, że ogon nie wchodzi ani do grafu, ani do zbioru weryfikacji,
    więc te gwiazdy nie stoją wśród punktów pliku. Zostają tylko w sekcji
    `poza_zbiorem`, żeby dało się zobaczyć, że sufit zadziałał.
    """

    ordered = sorted(records, key=lambda record: (-record.flux, record.y, record.x))
    if len(ordered) <= ceiling:
        return ordered, []
    kept = ordered[:ceiling]
    cut = []
    for record in ordered[ceiling:]:
        if record.noise == 0:
            cut.append(_omit_from(record, "sufit"))
    return kept, cut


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


def assert_model_a_contract(points, fwhm: float, ceiling: int) -> None:
    """Przerywa zapis, gdy lista punktów łamie kontrakt detektora.

    Każdy strumień ma być skończony i dodatni. Punktów ma być co najwyżej
    tyle, ile wynosi sufit. Para bliższa niż FWHM nie może zostać. Kolejność
    ma być malejąca po strumieniu, a przy remisie po y i x. To są warunki,
    które dalszy etap wolno założyć o pliku Modelu A. Lepiej nie zapisać
    kadru niż oddać listę, której graf nie umie przyjąć.
    """

    if len(points) > ceiling:
        raise RuntimeError("Lista punktów jest dłuższa niż sufit.")
    limit = fwhm * fwhm
    for index, point in enumerate(points):
        if not math.isfinite(point.flux) or point.flux <= 0.0:
            raise RuntimeError("Strumień punktu nie jest dodatnią skończoną liczbą.")
        if point.saturation not in (0, 1):
            raise RuntimeError("Bit nasycenia musi być zerem albo jedynką.")
        if index == 0:
            continue
        previous = points[index - 1]
        if (point.flux, -point.y, -point.x) > (previous.flux, -previous.y, -previous.x):
            raise RuntimeError("Punkty nie są posortowane malejąco po strumieniu.")
    for i, first in enumerate(points):
        for second in points[i + 1 :]:
            distance = (first.x - second.x) ** 2 + (first.y - second.y) ** 2
            if distance < limit:
                raise RuntimeError("Została para bliższa niż jedno FWHM.")


def make_frame(
    stars,
    figures,
    target_id: str,
    rng,
    number: int,
    seed: int,
    field_min_deg: float = FIELD_MIN_DEG,
    field_max_deg: float = FIELD_MAX_DEG,
    without_stars: bool = False,
) -> Frame:
    """Składa jeden kadr od losowania pola do listy punktów i etykiet.

    Kolejność jest wiążąca dla ziarna i dla sensu budżetu:

    1. Losowany jest rozmiar kadru i poza. Szerokość kątowa jest ogniskową
       z logarytmu, między `field_min_deg` a `field_max_deg`. Środek stoi
       przy figurze `target_id`.
    2. Znajdowane są wszystkie gwiazdy katalogu w prostokącie, przy prawdziwej
       ogniskowej. Potem losowana jest beczka: w 80% kadrów `k1` z przedziału
       −0,18…−0,06, w pozostałych zero. Piksele są przeliczane tym
       współczynnikiem. Gwiazda, która wyjdzie z prostokąta, schodzi od razu.
       Gwiazda kotwicząca musi zostać. Jeśli jej nie ma, rzut albo zapas
       koła wpisanego jest zły i kadr nie jest zapisywany.
    3. Zdejmowane jest dokładnie zaokrąglone 20% tych gwiazd. Szansa jest
       odwrotnie proporcjonalna do strumienia, bo pomiar Modelu A ucina
       słaby koniec, a jasne gwiazdy zostawia. Liczba sztuk zostaje z budżetu.
    4. Zostawionym gwiazdom dodawany jest szum centroidu. Wyjście za krawędź
       usuwa gwiazdę z detekcji.
    5. Każda zostawiona gwiazda dostaje szum wielkości o odchyleniu 0,3.
       Potem gwiazdy jaśniejsze niż 2 mag w katalogu dostają bit nasycenia
       z prawdopodobieństwem 0,3, a ich strumień jest obcinany do strumienia
       2 mag.
    6. Dokładane jest 10% punktów szumu względem liczby prawdziwych gwiazd
       z kroku 2, nie względem tego, co zostało po usunięciu. Oba udziały
       liczą się od tego samego mianownika.
    7. Pary bliższe niż wylosowane FWHM zwijają się do jednego punktu.
       Szerokość jest z pomiaru zdjęć: albo 2,15–3,09 px, albo 4,74–5,79 px.
    8. Zostaje co najwyżej 1000 najjaśniejszych.
    9. Odcinki łamanych powstają tylko między punktami, które zostały.
    10. Skala ogniskowej do pliku Modelu A jest 1 plus liczba jednostajna
        z przedziału ±5%. Pikseli to już nie rusza.
    11. Gdy `without_stars` jest prawdą, po dołożeniu fałszywych punktów
        każda gwiazda katalogu schodzi do pominiętych z powodem
        `kadr_bez_gwiazd`. Zostaje szum. Gdy jest go mniej niż trzy,
        dokładane są brakujące punkty, do trzech, tym samym zakresem
        strumienia. Graf da się wtedy zbudować, a każda z 88 figur ma
        w pliku punktów same zera.

    Plik punktów nie dostaje nazwy figury ani HIP. Dostaje je plik weryfikacji,
    w tej samej kolejności punktów.
    """

    sensor = choose_sensor(rng, field_min_deg, field_max_deg)
    figure_index = figures.ids.index(target_id)
    pose = choose_pose(stars, figures.vertex_hips[figure_index], target_id, sensor, rng)
    indices, pixel_x, pixel_y = stars_in_frame(stars, pose, sensor)
    radial_k1 = sample_barrel_k1(rng)
    kept_indices, lost_indices, pixel_x, pixel_y = _apply_barrel(
        indices, pixel_x, pixel_y, sensor, radial_k1
    )
    visible = [
        _catalog_record(stars, figures, int(index), float(pixel_x[index]), float(pixel_y[index]))
        for index in kept_indices
    ]
    barrel_left = [
        _omit_from(
            _catalog_record(stars, figures, int(index), float(pixel_x[index]), float(pixel_y[index])),
            "poza_kadrem",
        )
        for index in lost_indices
    ]
    if not any(record.hip == pose.anchor_hip for record in visible):
        raise RuntimeError(
            "Gwiazda kotwicząca wypadła z kadru. "
            "Odsunięcie środka jest za duże albo rzut nie trzyma prostokąta."
        )

    in_frame = len(visible)
    # FWHM po beczce, przed usuwaniem, żeby szerokość z pomiaru weszła do ziarna
    # w znanym miejscu, zaraz po losowaniu k1.
    fwhm = sample_fwhm(rng)
    remove_count = share_count(in_frame, REMOVAL_FRACTION)
    false_count = share_count(in_frame, FALSE_POINT_FRACTION)
    omitted = list(barrel_left)
    if remove_count:
        weights = faint_removal_weights(visible)
        drop = {int(index) for index in rng.choice(in_frame, size=remove_count, replace=False, p=weights)}
    else:
        drop = set()
    kept = []
    for index, record in enumerate(visible):
        if index in drop:
            omitted.append(_omit_from(record, "usunieta"))
        else:
            kept.append(record)

    kept, left = _apply_centroid_noise(kept, rng, sensor.width, sensor.height)
    omitted.extend(left)
    # Przedział strumienia fałszywych punktów bierzemy z katalogu, zanim
    # szum wielkości i nasycenie ruszą jasne gwiazdy. Inaczej sufit 2 mag
    # i szum 0,3 wielkości ściągnęłyby też szum punktów bez gwiazdy.
    true_flux = np.array([record.flux for record in visible], dtype=np.float64)
    flux_low = float(true_flux.min())
    flux_high = float(np.median(true_flux))
    _apply_magnitude_noise(kept, rng)
    candidates, saturated = _saturate(kept, rng)
    kept.extend(_false_points(false_count, flux_low, flux_high, sensor.width, sensor.height, rng))
    if without_stars:
        # Gwiazdy katalogu schodzą dopiero po wylosowaniu szumu, żeby ciąg
        # liczb losowych geometrii i budżetu został taki sam aż do tego miejsca.
        # Powód `kadr_bez_gwiazd` odróżnia je od gwiazd zdjętych udziałem 20%.
        still = []
        for record in kept:
            if record.noise:
                still.append(record)
            else:
                omitted.append(_omit_from(record, "kadr_bez_gwiazd"))
        kept = still
        missing = 3 - len(kept)
        if missing > 0:
            kept.extend(
                _false_points(missing, flux_low, flux_high, sensor.width, sensor.height, rng)
            )
        false_count = sum(1 for record in kept if record.noise)

    kept, merged_away = merge_records(kept, fwhm)
    omitted.extend(merged_away)
    after_merge = len(kept)
    kept, cut = order_and_cut(kept, POINT_CEILING)
    omitted.extend(cut)
    if without_stars and len(kept) < 3:
        # Scalenie albo sufit potrafią zjeść szum, który dopiero co dociągnął
        # kadr do trzech punktów. Drugie dołożenie jest tym samym zakresem
        # strumienia. Przy kilku punktach sufit tysiąca ich nie ścina.
        extra = _false_points(3 - len(kept), flux_low, flux_high, sensor.width, sensor.height, rng)
        kept.extend(extra)
        false_count += len(extra)
    assert_model_a_contract(kept, fwhm, POINT_CEILING)

    segments = build_segments(kept, figures)
    focal_scale = 1.0 + float(rng.uniform(-FOCAL_SCALE_HALF_WIDTH, FOCAL_SCALE_HALF_WIDTH))
    counts = FrameCounts(
        in_frame=in_frame,
        removed=remove_count,
        left_frame=len(left) + len(barrel_left),
        false_points=false_count,
        merged_away=len(merged_away),
        after_merge=after_merge,
        cut_by_ceiling=after_merge - len(kept),
        saturation_candidates=candidates,
        saturated=saturated,
    )
    return Frame(
        number=number,
        seed=seed,
        sensor=sensor,
        pose=pose,
        reported_fx=sensor.fx * focal_scale,
        reported_fy=sensor.fy * focal_scale,
        focal_scale=focal_scale,
        fwhm=fwhm,
        points=kept,
        segments=segments,
        omitted=omitted,
        counts=counts,
        magnitude_limit=float(stars.magnitude_limit),
        radial_k1=radial_k1,
        without_stars=without_stars,
    )
