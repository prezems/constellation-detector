"""Odczyt pliku punktów Modelu A.

Plik Modelu A jest tekstem UTF-8. Pierwsza linia to `model_a 1`, potem
nagłówek `etykieta: wartość`, potem linia `punkty: x y flux saturacja`
i po jednym wierszu na gwiazdę. Ten moduł wyjmuje z tego tylko to, czego
potrzebuje graf: macierz kamery i listę punktów w zapisanej kolejności.

Detektora tu nie ma. Import `model_a` wciągnąłby OpenCV i photutils, a do
złożenia grafu wystarczy tekst. Etykiet figur ten plik nie niesie. Leżą
w osobnym pliku weryfikacji i doklejają się później tym samym indeksem.

Uszkodzony plik kończy się wyjątkiem `ValueError`. Pusta macierz wyjątkiem
nie jest: Model A legalnie zostawia pole `kamera` puste, gdy w zdjęciu nie
było ekwiwalentu ogniskowej. O tym, czy z poprawnego pliku da się zbudować
graf, decyduje `build_graph`, nie ten odczyt.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    """Jedna detekcja, w tej kolejności, w jakiej stała w pliku.

    `x` rośnie w prawo, `y` w dół, na kadrze już obróconym według EXIF.
    Jednostką jest piksel. `flux` jest strumieniem z detektora, powyżej
    lokalnego tła, a nie jasnością katalogową. `saturation` to 1, gdy
    którykolwiek kanał w zaokrąglonym środku doszedł do maksimum kodu
    pliku (przy ośmiu bitach jest to 255), inaczej 0. Obraz dalej już
    nie jedzie, więc ten bit jest jedyną informacją, że strumień jest
    obcięty przez zapis.
    """

    x: float
    y: float
    flux: float
    saturation: int


@dataclass(frozen=True)
class FramePoints:
    """Macierz kamery i punkty odczytane z jednego pliku.

    `camera` to czwórka (fx, fy, cx, cy) w pikselach. `fx` i `fy` są
    ogniskową, `cx` i `cy` środkiem kadru. None znaczy, że pole `kamera`
    było puste. Szerokość, profil, FWHM, progi i odmowa Modelu A nie
    wchodzą do tego obiektu: graf ich nie czyta. `points` zachowuje
    kolejność wierszy, bo indeks węzła ma zostać indeksem tej listy.
    """

    camera: tuple[float, float, float, float] | None
    points: tuple[Point, ...]
    width: int = 0
    height: int = 0


def read_model_a(text: str) -> FramePoints:
    """Czyta kontrakt `model_a 1` i oddaje macierz oraz punkty.

    Najpierw sprawdza baner wersji, potem zbiera nagłówek aż do linii
    rozpoczynającej punkty, potem czyta wiersze gwiazd. Na końcu porównuje
    pole `liczba` z liczbą wierszy, żeby ucięty plik nie udawał pełnej
    listy. Znacznik BOM na początku jest pomijany: dopisuje go część
    edytorów na Windowsie, a z nim pierwsza linia nie jest już banerem.
    """

    # BOM jest znakiem U+FEFF. splitlines go nie usuwa, więc ściągam go
    # zanim porównam baner.
    if text.startswith("\ufeff"):
        text = text[1:]
    # splitlines zdejmuje LF i CRLF. Ten sam plik da się czytać na obu systemach.
    lines = text.splitlines()
    if not lines or lines[0].strip() != "model_a 1":
        raise ValueError("To nie jest plik modelu A w wersji 1.")

    header: dict[str, str] = {}
    points: list[Point] = []
    # Do linii `punkty:` czytamy nagłówek. Od niej w dół same gwiazdy.
    reading_points = False
    for line in lines[1:]:
        if line.startswith("punkty:"):
            if reading_points:
                raise ValueError("Plik ma dwie sekcje punktów.")
            # Dokładna treść odcina plik, który ma punkty w innym układzie kolumn.
            if line.strip() != "punkty: x y flux saturacja":
                raise ValueError("Sekcja punktów nie ma układu x y flux saturacja.")
            reading_points = True
            continue
        if not reading_points:
            header[_header_key(line, header)] = _header_value(line)
            continue
        # Pusta linia między gwiazdami nie jest punktem i nie wlicza się do `liczba`.
        if not line.strip():
            continue
        points.append(_point(line))

    if not reading_points:
        raise ValueError("Brak sekcji punktów.")
    if "liczba" not in header:
        raise ValueError("Brak pola liczba.")
    try:
        declared = int(header["liczba"])
    except ValueError as error:
        raise ValueError("Pole liczba nie jest całkowite.") from error
    if declared != len(points):
        raise ValueError("Pole liczba nie zgadza się z liczbą wierszy punktów.")
    # Brak klucza `kamera` traktuję tak jak puste pole: macierzy nie ma.
    # Szerokość i wysokość są środkiem obrazu, gdy ogniskowej w pliku nie ma
    # i siatka pola ma sama przyjąć środek kadru.
    return FramePoints(
        camera=_camera(header.get("kamera", "")),
        points=tuple(points),
        width=_size(header, "szerokosc"),
        height=_size(header, "wysokosc"),
    )


def _size(header: dict[str, str], key: str) -> int:
    """Czyta szerokość albo wysokość. Brak pola zostawia zero.

    Zero znaczy, że plik tego rozmiaru nie podał. Triangulacja z gotową
    macierzą rozmiaru nie potrzebuje. Siatka pola bez macierzy już tak:
    środek obrazu jest połową tych dwóch liczb. Ujemna albo ułamkowa
    wartość jest błędem pliku, nie brakiem danych.
    """

    raw = (header.get(key) or "").strip()
    if raw == "":
        return 0
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"Pole {key} nie jest całkowite.") from error
    if value <= 0:
        raise ValueError(f"Pole {key} nie jest dodatnie.")
    return value


def _header_key(line: str, header: dict[str, str]) -> str:
    """Zwraca etykietę linii nagłówka, czyli tekst przed pierwszym dwukropkiem.

    Dzielenie tylko na pierwszym dwukropku zostawia resztę linii wartości.
    Pusta etykieta i powtórzona etykieta są błędem pliku: druga kopia
    cicho nadpisałaby pierwszą, a graf nie wiedziałby, która obowiązuje.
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

    Puste pole, na przykład `odmowa:` albo `kamera:`, daje pusty napis.
    Ten moduł i tak czyta potem tylko `liczba` i `kamera`.
    """

    return line.split(":", 1)[1].strip()


def _point(line: str) -> Point:
    """Składa jeden wiersz gwiazdy: x, y, strumień i bit saturacji.

    Białe znaki rozdzielają pola, więc działa i spacja, i tabulacja.
    Bit musi być całkowity 0 albo 1. Połówka albo 2 znaczy, że kolumna
    nie jest bitem z detektora. Współrzędne muszą być skończone, bo z
    nieskończonego piksela nie ma promienia. Strumień na tym etapie
    może być niedodatni: o odmowie `zly_strumien` decyduje budowa grafu,
    gdy już wiadomo, że plik w ogóle da się przeczytać.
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
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Współrzędna punktu nie jest skończona.")
    return Point(x=x, y=y, flux=flux, saturation=saturation)


def _camera(value: str) -> tuple[float, float, float, float] | None:
    """Czyta `fx fy cx cy` albo zwraca None, gdy pole jest puste.

    Puste pole jest legalnym wynikiem Modelu A: w pliku zdjęcia nie było
    ekwiwalentu ogniskowej i detektor i tak oddał punkty. Tekst, który
    nie jest czterema skończonymi liczbami z dodatnimi `fx` i `fy`, jest
    uszkodzoną macierzą. Z niedodatniej ogniskowej nie da się odwrócić K,
    więc to nie jest „brak kamery”, tylko błąd zapisu.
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
