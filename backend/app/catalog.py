"""Katalog 88 figur zachodnich i schemat figury do quizu.

Plik katalogu jest tym samym plikiem, z którego korzysta moduł rozpoznawania:
`dane/figury_western.json`. Aplikacja nie kopiuje figur do bazy. Glosariusz
składa się przy odczycie z tego pliku i z odkryć konta.

Schemat quizu jest rzutem wierzchołków na płaszczyznę styczną do sfery
w środku tych wierzchołków. Współrzędne na schemacie leżą w kwadracie
od 0 do 1. Nie ma na nich numeru gwiazdy, nazwy ani współrzędnych nieba.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from app.settings import settings

ATTRIBUTION = {
    "autorzy": "Stellarium team",
    "kultura": "western",
    "licencja": "CC BY-SA (wersja niepodana przez opis kultury western)",
    "opis_licencji": (
        "https://github.com/Stellarium/stellarium-skycultures/blob/"
        "014fbb5e59233d133c22f9811af96b67d05a95c9/western/description.md"
    ),
    "zrodlo": "Stellarium",
}


@dataclass(frozen=True)
class CatalogStar:
    """Jedna gwiazda zapisana przy katalogu kresek.

    `ra_degrees` i `dec_degrees` są współrzędnymi równikowymi epoki J2000
    w stopniach. Służą tylko do narysowania schematu quizu. Uczeń ich nie wpisuje.
    """

    hip: int
    ra_degrees: float
    dec_degrees: float


@dataclass(frozen=True)
class CatalogFigure:
    """Jedna figura kultury western.

    `identifier` jest polem `source_id`, na przykład `CON western Ori`.
    `name` jest polem `name` z katalogu. `stars` są numerami Hipparcosa
    wierzchołków. `edges` są parami tych numerów.
    """

    identifier: str
    name: str
    stars: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]


_FIGURES: tuple[CatalogFigure, ...] | None = None
_BY_ID: dict[str, CatalogFigure] | None = None
_STARS: dict[int, CatalogStar] | None = None
_TUTORIALS: dict[str, tuple[str, ...]] | None = None


def load_catalog() -> None:
    """Czyta katalog kresek i plik samouczków do pamięci procesu.

    Drugie wywołanie nie czyta plików ponownie. Brak pliku katalogu
    przerywa start, bo bez 88 nazw nie da się założyć glosariusza.
    Plik samouczków może nie mieć wpisu dla figury. Brak wpisu oznacza
    treść w przygotowaniu, a nie błąd pliku.
    """

    global _FIGURES, _BY_ID, _STARS, _TUTORIALS
    if _FIGURES is not None:
        return
    path = settings().figures_path
    data = json.loads(path.read_text(encoding="utf-8"))
    stars: dict[int, CatalogStar] = {}
    for record in data["stars_by_hip"].values():
        hip = int(record["hip"])
        stars[hip] = CatalogStar(
            hip=hip,
            ra_degrees=float(record["ra_deg"]),
            dec_degrees=float(record["dec_deg"]),
        )
    figures: list[CatalogFigure] = []
    for record in data["constellations"].values():
        edges = tuple((int(a), int(b)) for a, b in record["edges"])
        figures.append(
            CatalogFigure(
                identifier=str(record["source_id"]),
                name=str(record["name"]),
                stars=tuple(int(hip) for hip in record["stars"]),
                edges=edges,
            )
        )
    if len(figures) != 88:
        raise RuntimeError(f"Katalog kresek ma {len(figures)} figur, a ta wersja wymaga 88.")
    tutorials: dict[str, tuple[str, ...]] = {}
    tutorial_file = settings().tutorials_path
    if tutorial_file.is_file():
        raw = json.loads(tutorial_file.read_text(encoding="utf-8"))
        for identifier, steps in raw.items():
            tutorials[str(identifier)] = tuple(str(step) for step in steps)
    _STARS = stars
    _FIGURES = tuple(figures)
    _BY_ID = {figure.identifier: figure for figure in figures}
    _TUTORIALS = tutorials


def reset_catalog() -> None:
    """Czyści pamięć katalogu. Test woła to, gdy podmienia plik. Proces ucznia nie woła."""

    global _FIGURES, _BY_ID, _STARS, _TUTORIALS
    _FIGURES = None
    _BY_ID = None
    _STARS = None
    _TUTORIALS = None


def figures() -> tuple[CatalogFigure, ...]:
    """Zwraca 88 figur w kolejności kluczy pliku katalogu."""

    load_catalog()
    assert _FIGURES is not None
    return _FIGURES


def figure_by_id(identifier: str) -> CatalogFigure | None:
    """Zwraca figurę o tym `source_id` albo pustą wartość, gdy identyfikatora nie ma."""

    load_catalog()
    assert _BY_ID is not None
    return _BY_ID.get(identifier)


def tutorial_steps(identifier: str) -> tuple[str, ...]:
    """Zwraca kroki samouczka. Pusta krotka oznacza treść w przygotowaniu.

    Nieznany identyfikator też daje pustą krotkę. O tym, że figury nie ma
    w katalogu, decyduje `figure_by_id`, a nie ta funkcja.
    """

    load_catalog()
    assert _TUTORIALS is not None
    return _TUTORIALS.get(identifier, ())


def _vector(ra_degrees: float, dec_degrees: float) -> tuple[float, float, float]:
    """Zamienia rektascensję i deklinację w stopniach na wektor jednostkowy.

    Oś wyniku jest osią równikową: pierwsza składowa wskazuje punkt równonocy,
    trzecia wskazuje biegun północny. Długość wektora wynosi jeden.
    """

    ra = math.radians(ra_degrees)
    dec = math.radians(dec_degrees)
    return (
        math.cos(dec) * math.cos(ra),
        math.cos(dec) * math.sin(ra),
        math.sin(dec),
    )


def _cross(left: tuple[float, float, float], right: tuple[float, float, float]) -> tuple[float, float, float]:
    """Zwraca iloczyn wektorowy dwóch trójek. Kolejność argumentów wyznacza zwrot."""

    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _length(vector: tuple[float, float, float]) -> float:
    """Zwraca długość euklidesową trójki."""

    return math.sqrt(vector[0] ** 2 + vector[1] ** 2 + vector[2] ** 2)


def _unit(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    """Dzieli trójkę przez jej długość. Zerowa długość zostaje trójką zerową."""

    magnitude = _length(vector)
    if magnitude == 0:
        return (0.0, 0.0, 0.0)
    return (vector[0] / magnitude, vector[1] / magnitude, vector[2] / magnitude)


def figure_diagram(figure: CatalogFigure) -> dict:
    """Liczy schemat figury do jednego pytania quizu.

    Bierze wektory wierzchołków, uśrednia je i normalizuje. Ten średni
    kierunek jest środkiem płaszczyzny stycznej. Dwie osie płaszczyzny
    powstają z iloczynu ze stałym kierunkiem, który nie jest równoległy
    do środka. Każdy wierzchołek rzutuje się na te dwie osie.

    Potem prostokąt rzutu jest wpisywany w kwadrat od 0 do 1 z marginesem
    0,12 z każdej strony, tak aby figura była wyśrodkowana. Oś pionowa
    rośnie w dół, jak na ekranie. Odcinki wskazują pozycje na liście
    punktów, nie numery Hipparcosa. Gwiazda, której nie ma w słowniku
    współrzędnych, jest pomijana.
    """

    load_catalog()
    assert _STARS is not None
    pairs: list[tuple[int, tuple[float, float, float]]] = []
    for hip in figure.stars:
        star = _STARS.get(hip)
        if star is None:
            continue
        pairs.append((hip, _vector(star.ra_degrees, star.dec_degrees)))
    if len(pairs) < 2:
        return {"punkty": [{"x": 0.5, "y": 0.5}], "odcinki": []}
    sx = sum(vector[0] for _, vector in pairs) / len(pairs)
    sy = sum(vector[1] for _, vector in pairs) / len(pairs)
    sz = sum(vector[2] for _, vector in pairs) / len(pairs)
    center = _unit((sx, sy, sz))
    helper = (0.0, 0.0, 1.0) if abs(center[2]) < 0.9 else (1.0, 0.0, 0.0)
    axis_x = _unit(_cross(center, helper))
    axis_y = _unit(_cross(axis_x, center))
    projected: list[tuple[int, float, float]] = []
    for hip, vector in pairs:
        x = vector[0] * axis_x[0] + vector[1] * axis_x[1] + vector[2] * axis_x[2]
        y = vector[0] * axis_y[0] + vector[1] * axis_y[1] + vector[2] * axis_y[2]
        projected.append((hip, x, y))
    min_x = min(point[1] for point in projected)
    max_x = max(point[1] for point in projected)
    min_y = min(point[2] for point in projected)
    max_y = max(point[2] for point in projected)
    side = max(max_x - min_x, max_y - min_y, 1e-9)
    mid_x = (min_x + max_x) / 2
    mid_y = (min_y + max_y) / 2
    margin = 0.12
    scale = (1 - 2 * margin) / side
    index = {hip: position for position, (hip, _, _) in enumerate(projected)}
    points = [
        {"x": (x - mid_x) * scale + 0.5, "y": 0.5 - (y - mid_y) * scale}
        for _, x, y in projected
    ]
    segments = []
    for start, end in figure.edges:
        if start in index and end in index:
            segments.append([index[start], index[end]])
    return {"punkty": points, "odcinki": segments}
