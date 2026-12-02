"""Katalog figur i położenia gwiazd na sferze.

Figura przychodzi z pliku łamanych: identyfikator, nazwa, numery katalogu
Hipparcosa i kolejność odcinków. Położenie i wielkość widoma przychodzą
z katalogu gwiazd. Rektascensja jest tam w godzinach, deklinacja w
stopniach. Godzina zamieniana jest na stopnie mnożeniem przez piętnaście,
bo jedna godzina rektascensji to piętnaście stopni. Z tych dwóch kątów
powstaje wektor jednostkowy. Odległość gwiazdy w parsekach nie wchodzi
do wektora: zdjęcie widzi kierunek, nie dystans.

Kolejność figur jest kolejnością kluczy w pliku łamanych. Nie jest
sortowana alfabetycznie.
"""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SCHEMA = "constellation_lab.constellation_lines.v1"


@dataclass(frozen=True)
class Star:
    """Jedna gwiazda wierzchołka figury.

    `hip` jest numerem katalogu Hipparcosa. `direction` jest wektorem
    jednostkowym w układzie równikowym: pierwsza oś ku punktowi równonocy,
    druga o dziewięćdziesiąt stopni na wschód w płaszczyźnie równika,
    trzecia ku północnemu biegunowi nieba. `magnitude` jest wielkością
    widomą. Pusta wartość znaczy, że katalog tej liczby nie podał. Taka
    gwiazda nie wchodzi do testu jasnych gwiazd.
    """

    hip: int
    direction: np.ndarray
    magnitude: float | None


@dataclass(frozen=True)
class Figure:
    """Jedna figura z katalogu kresek.

    `identifier` jest pełnym identyfikatorem, na przykład `CON western Ori`.
    `name` jest nazwą do podpisu, na przykład Orion. `stars` to wierzchołki,
    każdy numer jeden raz, najpierw w kolejności pola gwiazd, a potem
    ewentualne numery, które pojawiły się tylko w łamanej. `polylines`
    to łamane: każda jest krotką numerów w kolejności rysowania. Odcinek
    powstaje z dwóch kolejnych numerów. Ten sam numer dwa razy pod rząd
    nie tworzy odcinka; o tym decyduje rysowanie, nie ten obiekt.
    """

    identifier: str
    name: str
    stars: tuple[Star, ...]
    polylines: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class VisibleSky:
    """Gwiazdy jaśniejsze niż 6,5 wielkości, także te bez numeru i bez figury.

    `hips` i `directions` mają tyle samo wierszy. Numer -1 znaczy, że w
    katalogu nie było numeru Hipparcosa. Taka gwiazda jest prawdziwą
    gwiazdą pola i może pokryć detekcję, ale nie dostaje podpisu numeru.
    """

    hips: np.ndarray
    directions: np.ndarray


@dataclass(frozen=True)
class Catalog:
    """Wszystkie figury jednego pliku kresek, z już policzonymi kierunkami.

    `figures` idzie w kolejności kluczy pliku. `by_identifier` pozwala
    znaleźć figurę po napisie z pliku list. `directions` zbiera wektor
    każdej gwiazdy, która jest wierzchołkiem choć jednej figury. Ten sam
    numer w dwóch figurach ma jeden wektor.
    """

    figures: tuple[Figure, ...]
    by_identifier: dict[str, Figure]
    directions: dict[int, np.ndarray]


def direction_from_equator(ra_hours: float, dec_degrees: float) -> np.ndarray:
    """Zamienia godziny rektascensji i stopnie deklinacji na wektor jednostkowy.

    Najpierw godzina jest mnożona przez piętnaście, co daje stopnie, i obie
    wielkości idą na radiany. Składowe są takie:

    - pierwsza: cosinus deklinacji razy cosinus rektascensji,
    - druga: cosinus deklinacji razy sinus rektascensji,
    - trzecia: sinus deklinacji.

    Wynik jest jeszcze dzielony przez swoją długość, żeby błąd zaokrąglenia
    nie zostawił wektora minimalnie dłuższego niż jeden. Funkcja nie czyta
    odległości. Dwie gwiazdy o tym samym kierunku mają ten sam wektor
    niezależnie od tego, ile parseków je dzieli.
    """

    ra = float(ra_hours) * 15.0 * math.pi / 180.0
    dec = float(dec_degrees) * math.pi / 180.0
    vector = np.array(
        [
            math.cos(dec) * math.cos(ra),
            math.cos(dec) * math.sin(ra),
            math.sin(dec),
        ],
        dtype=np.float64,
    )
    length = float(np.linalg.norm(vector))
    if length == 0.0 or not math.isfinite(length):
        raise ValueError("Położenie gwiazdy nie daje kierunku.")
    return vector / length


def star_from_direction(
    hip: int,
    direction: np.ndarray,
    magnitude: float | None,
) -> Star:
    """Buduje gwiazdę z gotowego kierunku i normalizuje ten kierunek.

    Używane, gdy test albo wołający już ma wektor jednostkowy i nie chce
    iść przez godziny rektascensji. Kierunek o długości zero jest błędem.
    Wielkość widoma, jeśli jest podana, musi być skończona.
    """

    vector = np.asarray(direction, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError("Kierunek gwiazdy ma mieć trzy składowe.")
    length = float(np.linalg.norm(vector))
    if length == 0.0 or not math.isfinite(length):
        raise ValueError("Kierunek gwiazdy ma mieć dodatnią długość.")
    if magnitude is not None and not math.isfinite(magnitude):
        raise ValueError("Wielkość widoma nie jest skończona.")
    return Star(hip=int(hip), direction=vector / length, magnitude=magnitude)


# Granica gołego oka. Generator kładzie na kadrze gwiazdy do tej wielkości.
VISIBLE_LIMIT = 6.5


def load_visible_sky(stars_path: Path | str, magnitude_limit: float = VISIBLE_LIMIT) -> VisibleSky:
    """Czyta gwiazdy katalogu nie słabsze niż podana wielkość widoma.

    Jaśniejsza gwiazda ma mniejszą liczbę, więc zostaje wiersz o `mag`
    mniejszej albo równej granicy. Słońce w tym pliku ma wypełniacz
    w punkcie Barana i jest pomijane. Gwiazda bez numeru zostaje, z
    numerem -1: na kadrze syntetycznym jest gwiazdą pola, nie szumem.
    """

    hips: list[int] = []
    directions: list[np.ndarray] = []
    with Path(stars_path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Katalog gwiazd nie ma nagłówka.")
        for column in ("hip", "ra", "dec", "mag"):
            if column not in reader.fieldnames:
                raise ValueError(f"Katalog gwiazd nie ma kolumny {column}.")
        for row in reader:
            if (row.get("id") or "").strip() == "0":
                continue
            if (row.get("proper") or "").strip() == "Sol":
                continue
            raw_magnitude = (row.get("mag") or "").strip()
            raw_ra = (row.get("ra") or "").strip()
            raw_dec = (row.get("dec") or "").strip()
            if not raw_magnitude or not raw_ra or not raw_dec:
                continue
            try:
                magnitude = float(raw_magnitude)
                ra_hours = float(raw_ra)
                dec_degrees = float(raw_dec)
            except ValueError:
                continue
            if not (
                math.isfinite(magnitude)
                and math.isfinite(ra_hours)
                and math.isfinite(dec_degrees)
            ):
                continue
            if magnitude > magnitude_limit:
                continue
            raw_hip = (row.get("hip") or "").strip()
            hip = int(raw_hip) if raw_hip else -1
            hips.append(hip)
            directions.append(direction_from_equator(ra_hours, dec_degrees))
    if not hips:
        raise ValueError("Katalog gwiazd nie ma gwiazd w przyjętej granicy jasności.")
    return VisibleSky(
        hips=np.asarray(hips, dtype=np.int64),
        directions=np.stack(directions),
    )


def load_catalog(figures_path: Path | str, stars_path: Path | str) -> Catalog:
    """Czyta łamane i katalog gwiazd, potem łączy je po numerze Hipparcosa.

    Z pliku figur brane są identyfikator, nazwa, lista wierzchołków i
    łamane. Z pliku gwiazd, dla tych numerów, które w figurach wystąpiły,
    brane są rektascensja, deklinacja i wielkość widoma. Reszta wierszy
    katalogu gwiazd jest pomijana. Numer, którego nie ma w katalogu gwiazd,
    jest błędem: bez kierunku nie da się ani zapytać indeksu, ani rzucić
    gwiazdy na kadr.

    Schemat pliku figur musi być kulturą western zapisaną jako
    `constellation_lab.constellation_lines.v1`. Inny schemat byłby innym
    zestawem odcinków. Kolejność kluczy zostaje kolejnością figur.
    """

    figures_file = Path(figures_path)
    stars_file = Path(stars_path)
    raw = json.loads(figures_file.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise ValueError(
            "Katalog kresek ma być kulturą western (constellation_lines.v1). "
            f"Plik {figures_file} ma schemat {raw.get('schema')!r}."
        )
    bodies = raw.get("constellations")
    if not isinstance(bodies, dict) or not bodies:
        raise ValueError("W katalogu kresek brak obiektu figur.")
    pending = [_pending_figure(key, body) for key, body in bodies.items()]
    needed: set[int] = set()
    for item in pending:
        needed.update(item.hips)
    equatorial = _read_stars(stars_file, needed)
    missing = needed.difference(equatorial)
    if missing:
        sample = ", ".join(str(number) for number in sorted(missing)[:8])
        raise ValueError(f"W katalogu gwiazd brak numerów: {sample}.")
    figures: list[Figure] = []
    by_identifier: dict[str, Figure] = {}
    directions: dict[int, np.ndarray] = {}
    for item in pending:
        stars = tuple(
            Star(
                hip=hip,
                direction=equatorial[hip][0],
                magnitude=equatorial[hip][1],
            )
            for hip in item.hips
        )
        figure = Figure(
            identifier=item.identifier,
            name=item.name,
            stars=stars,
            polylines=item.polylines,
        )
        if figure.identifier in by_identifier:
            raise ValueError(f"Powtórzony identyfikator figury: {figure.identifier}.")
        by_identifier[figure.identifier] = figure
        figures.append(figure)
        for star in stars:
            directions[star.hip] = star.direction
    return Catalog(
        figures=tuple(figures),
        by_identifier=by_identifier,
        directions=directions,
    )


@dataclass(frozen=True)
class _PendingFigure:
    """Figura jeszcze bez wektorów, tylko z numerami do dociągnięcia z katalogu.

    Trzymana jest osobno, żeby najpierw zebrać wszystkie numery i przeczytać
    katalog gwiazd jednym przejściem, a dopiero potem składać obiekty figur.
    """

    identifier: str
    name: str
    hips: tuple[int, ...]
    polylines: tuple[tuple[int, ...], ...]


def _pending_figure(key: str, body) -> _PendingFigure:
    """Wyjmuje identyfikator, nazwę, wierzchołki i łamane z jednego obiektu figury.

    Numer jest zachowywany raz, w kolejności pierwszego wystąpienia. Najpierw
    idzie pole gwiazd, potem numery z łamanych, których w tym polu nie było.
    Dzięki temu wierzchołek podany tylko w łamanej nie ginie z indeksu
    trójkątów. Pusta figura, bez żadnego numeru, jest błędem pliku.
    """

    if not isinstance(body, dict):
        raise ValueError(f"{key}: figura nie jest obiektem.")
    identifier = body.get("source_id")
    if not isinstance(identifier, str) or not identifier:
        raise ValueError(f"{key}: brak identyfikatora figury.")
    name = body.get("name")
    if not isinstance(name, str) or not name:
        name = str(key)
    ordered: list[int] = []
    seen: set[int] = set()
    for hip in _hip_list(body.get("stars"), f"{key}: gwiazdy"):
        if hip not in seen:
            seen.add(hip)
            ordered.append(hip)
    polylines_raw = body.get("polylines")
    if not isinstance(polylines_raw, list):
        raise ValueError(f"{key}: brak łamanych.")
    polylines: list[tuple[int, ...]] = []
    for polyline in polylines_raw:
        if not isinstance(polyline, dict):
            raise ValueError(f"{key}: łamana nie jest obiektem.")
        hips = tuple(_hip_list(polyline.get("hips"), f"{key}: łamana"))
        for hip in hips:
            if hip not in seen:
                seen.add(hip)
                ordered.append(hip)
        polylines.append(hips)
    if not ordered:
        raise ValueError(f"{key}: figura nie ma wierzchołków.")
    return _PendingFigure(
        identifier=identifier,
        name=name,
        hips=tuple(ordered),
        polylines=tuple(polylines),
    )


def _hip_list(value, label: str) -> list[int]:
    """Zamienia listę z pliku na numery katalogu Hipparcosa.

    Każdy element musi być całkowity. Wartość logiczna nie jest numerem,
    choć w Pythonie jest podtypem liczby całkowitej. Ułamek też nie jest
    numerem gwiazdy.
    """

    if not isinstance(value, list):
        raise ValueError(f"{label} nie są listą.")
    hips: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{label} zawierają numer, który nie jest całkowity.")
        hips.append(item)
    return hips


def _read_stars(
    path: Path,
    needed: set[int],
) -> dict[int, tuple[np.ndarray, float | None]]:
    """Czyta z katalogu gwiazd tylko te wiersze, których numer jest w figurach.

    Plik jest rozdzielany przecinkami i ma nagłówek. Używane kolumny to
    numer, rektascensja w godzinach, deklinacja w stopniach i wielkość
    widoma. Pusta wielkość zostaje pusta. Wiersz bez numeru, na przykład
    Słońce, jest pomijany. Wiersz potrzebnej gwiazdy z pustym położeniem
    albo z nieliczbową wielkością jest błędem, bo indexer nie ma czym
    zastąpić kierunku.
    """

    found: dict[int, tuple[np.ndarray, float | None]] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Katalog gwiazd nie ma nagłówka.")
        for column in ("hip", "ra", "dec", "mag"):
            if column not in reader.fieldnames:
                raise ValueError(f"Katalog gwiazd nie ma kolumny {column}.")
        for row in reader:
            raw_hip = (row.get("hip") or "").strip()
            if not raw_hip:
                continue
            try:
                hip = int(raw_hip)
            except ValueError as error:
                raise ValueError("Numer w katalogu gwiazd nie jest całkowity.") from error
            if hip not in needed or hip in found:
                continue
            found[hip] = _equatorial_row(hip, row)
            if len(found) == len(needed):
                break
    return found


def _equatorial_row(hip: int, row: dict) -> tuple[np.ndarray, float | None]:
    """Buduje kierunek i wielkość widomą z jednego wiersza katalogu gwiazd.

    Rektascensja i deklinacja muszą być skończonymi liczbami. Pusta
    wielkość widoma zostaje pusta i oznacza, że gwiazda nie wejdzie do
    testu jasności. Niepusty tekst, który nie jest liczbą, jest błędem
    wiersza.
    """

    try:
        ra_hours = float((row.get("ra") or "").strip())
        dec_degrees = float((row.get("dec") or "").strip())
    except ValueError as error:
        raise ValueError(f"Gwiazda {hip} nie ma położenia.") from error
    if not math.isfinite(ra_hours) or not math.isfinite(dec_degrees):
        raise ValueError(f"Gwiazda {hip} nie ma położenia.")
    raw_magnitude = (row.get("mag") or "").strip()
    magnitude: float | None
    if raw_magnitude == "":
        magnitude = None
    else:
        try:
            magnitude = float(raw_magnitude)
        except ValueError as error:
            raise ValueError(f"Gwiazda {hip} ma nieliczbową wielkość widomą.") from error
        if not math.isfinite(magnitude):
            raise ValueError(f"Gwiazda {hip} ma nieliczbową wielkość widomą.")
    return direction_from_equator(ra_hours, dec_degrees), magnitude
