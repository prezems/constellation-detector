"""Odczyt detekcji i list kandydatów.

Detekcja jest tekstem `model_a 1`: prostokąt kadru, macierz kamery i
kolejne gwiazdy. Lista kandydatów jest zapisem obiektów `model_b_pula 1`:
przy każdej figurze indeksy wierszy tej detekcji. Indeks liczy się od zera
i oznacza ten sam wiersz, który triangulacja nazywała węzłem.

Ten moduł nie liczy promieni i nie odrzuca kadru za małą liczbę gwiazd.
Sprawdza tylko, że plik da się przeczytać uczciwie. Decyzja, czy z
poprawnego pliku powstaje nakładka, należy do dopasowania.
"""

import json
import math
from dataclasses import dataclass


FRAME_FORMAT = "model_a 1"
POOL_FORMAT = "model_b_pula 1"


@dataclass(frozen=True)
class Detection:
    """Jedna gwiazda zgłoszona przez detektor, w kolejności pliku.

    `x` rośnie w prawo, `y` w dół, w pikselach kadru już ustawionego
    według orientacji zdjęcia. `flux` jest strumieniem powyżej lokalnego
    tła, nie wielkością widomą z katalogu. `saturation` jest jedynką, gdy
    piksel w środku gwiazdy doszedł do maksimum kodu zapisu, inaczej zerem.
    """

    x: float
    y: float
    flux: float
    saturation: int


@dataclass(frozen=True)
class Frame:
    """Kadr odczytany z pliku detekcji.

    `width` i `height` są szerokością i wysokością w pikselach. Służą do
    pytania, czy rzucona gwiazda leży w obrazie. `camera` to czwórka
    ogniskowej wzdłuż szerokości, ogniskowej wzdłuż wysokości oraz środka
    kadru, wszystko w pikselach. `None` znaczy, że pole macierzy było puste:
    plik jest poprawny, ale promienia nie da się z niego zbudować.
    `points` zachowuje kolejność wierszy, bo indeks z listy kandydatów
    wskazuje właśnie ten wiersz.
    """

    width: int
    height: int
    camera: tuple[float, float, float, float] | None
    points: tuple[Detection, ...]


@dataclass(frozen=True)
class PoolEntry:
    """Jedna figura w pliku list kandydatów.

    `identifier` jest napisem z katalogu kresek, na przykład
    `CON western Ori`. `admitted` jest prawdą, gdy etap rozpoznawania
    wpuścił figurę do szukania trójkątów. `indices` są numerami wierszy
    detekcji, od zera, w kolejności z pliku. Wartość funkcji logistycznej
    stoi przy punkcie tylko po to, żeby tłumaczyć tamtą kolejność. Tutaj
    nie jest czytana i nie jest progiem rysowania.
    """

    identifier: str
    admitted: bool
    indices: tuple[int, ...]


@dataclass(frozen=True)
class Pool:
    """Listy kandydatów jednego kadru.

    Pusty `refusal` znaczy, że listy zostały policzone. Niepusty jest
    powodem, dla którego wcześniejszy etap nie uruchomił sieci albo nie
    zbudował grafu. `figures` może wtedy i tak nieść puste listy.
    """

    refusal: str
    figures: tuple[PoolEntry, ...]


def read_frame(text: str) -> Frame:
    """Czyta kontrakt `model_a 1` i zwraca prostokąt, macierz oraz punkty.

    Najpierw sprawdza pierwszą linię, potem zbiera nagłówek aż do linii
    rozpoczynającej punkty, potem czyta po jednym wierszu na gwiazdę.
    Pole `liczba` musi równać się liczbie wierszy, żeby ucięty plik nie
    udawał pełnej listy. Znacznik kolejności bajtów na początku jest
    zdejmowany, bo dopisują go niektóre edytory, a z nim pierwsza linia
    nie jest już nazwą kontraktu.

    Brak szerokości, brak wysokości, powtórzona etykieta albo macierz
    zapisana inaczej niż czterema liczbami jest błędem pliku. Pusta
    macierz błędem nie jest: detektor legalnie zostawia to pole puste,
    gdy zdjęcie nie miało ogniskowej. Wtedy `camera` jest puste.
    """

    if text.startswith("\ufeff"):
        text = text[1:]
    lines = text.splitlines()
    if not lines or lines[0].strip() != FRAME_FORMAT:
        raise ValueError("To nie jest plik detekcji w wersji 1.")

    header: dict[str, str] = {}
    points: list[Detection] = []
    reading_points = False
    for line in lines[1:]:
        if line.startswith("punkty:"):
            if reading_points:
                raise ValueError("Plik detekcji ma dwie sekcje punktów.")
            if line.strip() != "punkty: x y flux saturacja":
                raise ValueError("Sekcja punktów nie ma układu x y flux saturacja.")
            reading_points = True
            continue
        if not reading_points:
            header[_header_key(line, header)] = _header_value(line)
            continue
        if not line.strip():
            continue
        points.append(_detection(line))

    if not reading_points:
        raise ValueError("Brak sekcji punktów.")
    width = _positive_int(header, "szerokosc")
    height = _positive_int(header, "wysokosc")
    if "liczba" not in header:
        raise ValueError("Brak pola liczba.")
    try:
        declared = int(header["liczba"])
    except ValueError as error:
        raise ValueError("Pole liczba nie jest całkowite.") from error
    if declared != len(points):
        raise ValueError("Pole liczba nie zgadza się z liczbą wierszy punktów.")
    if "kamera" not in header:
        raise ValueError("Brak pola kamera.")
    return Frame(
        width=width,
        height=height,
        camera=_camera(header["kamera"]),
        points=tuple(points),
    )


def read_pool(text: str) -> Pool:
    """Czyta kontrakt `model_b_pula 1` i zwraca odmowę oraz listy indeksów.

    Plik jest zapisem obiektów. Nazwa kontraktu musi brzmieć dokładnie
    `model_b_pula 1`. Każda figura ma identyfikator, znacznik wpuszczenia
    i listę punktów. Z punktu brany jest tylko indeks wiersza detekcji.
    Nieznane klucze są pomijane. Brak klucza, który ten kontrakt wymienia,
    jest błędem pliku. Powtórzony identyfikator też, bo nie wiadomo byłoby,
    która lista obowiązuje.

    Ten odczyt nie sprawdza, czy indeks mieści się w detekcji. Do tego
    potrzebny jest drugi plik. Sprawdzenie połączenia obu plików robi
    dopasowanie, już po obu odczytach.
    """

    if text.startswith("\ufeff"):
        text = text[1:]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("Plik list nie jest zapisem obiektów.") from error
    if not isinstance(payload, dict):
        raise ValueError("Plik list nie jest obiektem.")
    if payload.get("format") != POOL_FORMAT:
        raise ValueError(
            f"Plik list ma mieć format {POOL_FORMAT}, a ma {payload.get('format')!r}."
        )
    refusal = payload.get("odmowa")
    if not isinstance(refusal, str):
        raise ValueError("Pole odmowy w pliku list nie jest tekstem.")
    raw_figures = payload.get("figury")
    if not isinstance(raw_figures, list):
        raise ValueError("Pole figur w pliku list nie jest listą.")
    figures: list[PoolEntry] = []
    seen: set[str] = set()
    for item in raw_figures:
        entry = _pool_entry(item)
        if entry.identifier in seen:
            raise ValueError(f"Powtórzony identyfikator figury: {entry.identifier}.")
        seen.add(entry.identifier)
        figures.append(entry)
    return Pool(refusal=refusal, figures=tuple(figures))


def _header_key(line: str, header: dict[str, str]) -> str:
    """Zwraca etykietę linii nagłówka, czyli tekst przed pierwszym dwukropkiem.

    Dzielenie tylko na pierwszym dwukropku zostawia resztę linii wartości.
    Pusta etykieta i etykieta powtórzona są błędem pliku. Druga kopia
    cicho nadpisałaby pierwszą.
    """

    if ":" not in line:
        raise ValueError("Linia nagłówka nie ma dwukropka.")
    key = line.split(":", 1)[0].strip()
    if not key:
        raise ValueError("Linia nagłówka nie ma etykiety.")
    if key in header:
        raise ValueError(f"Powtórzona etykieta nagłówka: {key}.")
    return key


def _header_value(line: str) -> str:
    """Zwraca wartość linii nagłówka, bez spacji przy dwukropku.

    Puste pole, na przykład pusta macierz, daje pusty napis. To nie jest
    błąd tej funkcji. O tym, czy pusta wartość jest legalna, decyduje
    miejsce, które tę wartość czyta.
    """

    return line.split(":", 1)[1].strip()


def _positive_int(header: dict[str, str], key: str) -> int:
    """Czyta dodatnią liczbę całkowitą z nagłówka detekcji.

    Brak pola jest błędem pliku, tak samo jak tekst, ułamek i zero.
    Szerokość oraz wysokość muszą być dodatnie, bo inaczej nie da się
    powiedzieć, czy piksel leży w obrazie.
    """

    if key not in header:
        raise ValueError(f"Brak pola {key}.")
    try:
        value = int(header[key])
    except ValueError as error:
        raise ValueError(f"Pole {key} nie jest dodatnią liczbą całkowitą.") from error
    if value <= 0:
        raise ValueError(f"Pole {key} nie jest dodatnią liczbą całkowitą.")
    return value


def _detection(line: str) -> Detection:
    """Składa jeden wiersz gwiazdy: poziomo, pionowo, strumień i bit saturacji.

    Białe znaki rozdzielają pola. Bit musi być całkowity 0 albo 1.
    Współrzędne i strumień muszą być skończone. Strumień niedodatni
    nie wywraca pliku: może tylko przegrać ranking jasności. Z
    nieskończonej współrzędnej nie powstałby promień.
    """

    parts = line.split()
    if len(parts) != 4:
        raise ValueError("Wiersz punktu nie ma czterech pól.")
    try:
        x = float(parts[0])
        y = float(parts[1])
        flux = float(parts[2])
        saturation = int(parts[3])
    except ValueError as error:
        raise ValueError("Wiersz punktu nie jest liczbą.") from error
    if saturation not in (0, 1):
        raise ValueError("Bit saturacji musi być 0 albo 1.")
    if not math.isfinite(x) or not math.isfinite(y) or not math.isfinite(flux):
        raise ValueError("Wiersz punktu nie jest liczbą skończoną.")
    return Detection(x=x, y=y, flux=flux, saturation=saturation)


def _camera(value: str) -> tuple[float, float, float, float] | None:
    """Czyta cztery liczby macierzy albo zwraca pustą macierz.

    Pusty napis jest legalny i oznacza brak ogniskowej w pliku zdjęcia.
    Tekst, zła liczba pól, nieskończona liczba albo ogniskowa niedodatnia
    są błędem zapisu. Z niedodatniej ogniskowej nie da się odwrócić macierzy,
    więc to nie jest traktowane jak brak danych, tylko jak uszkodzone pole.
    """

    if value == "":
        return None
    parts = value.split()
    if len(parts) != 4:
        raise ValueError("Pole kamera nie jest macierzą fx fy cx cy.")
    try:
        fx, fy, cx, cy = (float(part) for part in parts)
    except ValueError as error:
        raise ValueError("Pole kamera nie jest macierzą fx fy cx cy.") from error
    if not all(math.isfinite(number) for number in (fx, fy, cx, cy)):
        raise ValueError("Pole kamera nie jest macierzą fx fy cx cy.")
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("Pole kamera nie jest macierzą fx fy cx cy.")
    return (fx, fy, cx, cy)


def _pool_entry(item) -> PoolEntry:
    """Zamienia jeden obiekt figury z pliku list na wpis z indeksami.

    Identyfikator musi być niepustym tekstem. Znacznik wpuszczenia musi
    być prawdą albo fałszem, nie liczbą. Każdy punkt musi być obiektem
    z całkowitym indeksem. Indeks ujemny nie jest zamieniany na liczenie
    od końca. Wartość funkcji logistycznej może w obiekcie być, ale nie
    jest tu zachowywana.
    """

    if not isinstance(item, dict):
        raise ValueError("Figura w pliku list nie jest obiektem.")
    identifier = item.get("identyfikator")
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("Figura w pliku list nie ma identyfikatora.")
    admitted = item.get("wpuszczona")
    if not isinstance(admitted, bool):
        raise ValueError(f"{identifier}: pole wpuszczenia nie jest prawdą ani fałszem.")
    raw_points = item.get("punkty")
    if not isinstance(raw_points, list):
        raise ValueError(f"{identifier}: lista punktów nie jest listą.")
    indices: list[int] = []
    for point in raw_points:
        if not isinstance(point, dict):
            raise ValueError(f"{identifier}: punkt listy nie jest obiektem.")
        index = point.get("indeks")
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"{identifier}: indeks punktu nie jest liczbą całkowitą.")
        if index < 0:
            raise ValueError(f"{identifier}: indeks punktu jest ujemny.")
        indices.append(index)
    return PoolEntry(identifier=identifier, admitted=admitted, indices=tuple(indices))
