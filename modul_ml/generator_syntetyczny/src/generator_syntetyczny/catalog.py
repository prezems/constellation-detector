"""Wczytanie gwiazd i figur, z których powstaje kadr.

Położenie bierzemy z kolumn `ra` i `dec` pliku HYG. `ra` jest w godzinach,
`dec` w stopniach. Kolumny `x`, `y`, `z` są odległością w parsekach. Zdjęcie
widzi kierunek, nie odległość, więc te kolumny nie są czytane. To jest
ustalenie z procedury modelu, sekcja 0.

Plik `figury_western.json` jest kulturą nieba Stellarium western. Autorzy
i licencja są w `dane/figury_western.licencja.txt`. Ten moduł pliku nie
przepisuje i nie zapisuje drugiej kopii.

Wektor jednostkowy jest z sekcji 5.1 tej samej procedury, łącznie z mnożeniem
godzin rektascensji przez 15. Nie jest wzięty z biblioteki astronomicznej.
"""

from dataclasses import dataclass
from pathlib import Path
import csv

import numpy as np


# Najsłabsza gwiazda, jaką generator kładzie na kadrze.
# 6,5 mag to klasyczna granica gołego oka przy ciemnym niebie. Wszystkie
# wierzchołki western są od niej jaśniejsze (najsłabszy ma około 6,47),
# więc łamana nie traci gwiazdy przez to cięcie. Obiektyw z Ziemi te same
# gwiazdy też zapisze. Słabsze pozycje HYG są już katalogiem, do którego
# potrzeba teleskopu, i do kadru nie wchodzą.
NAKED_EYE_LIMIT = 6.5


@dataclass
class StarTable:
    """Gwiazdy jaśniejsze niż przyjęty limit, już jako kierunki na sferze.

    `direction` ma kształt (N, 3). Wiersz jest wektorem jednostkowym:
    x ku punktowi Barana, y ku rektascensji 6h, z ku północnemu biegunowi.
    `hip` równe -1 znaczy, że w HYG nie było numeru. Taka gwiazda może leżeć
    na kadrze jako gwiazda pola, ale nie jest wierzchołkiem łamanej.
    `hip_row` prowadzi od numeru HIP do wiersza tablicy. Słońca w tablicy nie ma.
    """

    magnitude_limit: float
    hip: np.ndarray
    ra_hours: np.ndarray
    dec_degrees: np.ndarray
    magnitude: np.ndarray
    direction: np.ndarray
    hip_row: dict


@dataclass
class FigureCatalog:
    """Figury z pliku western, w kolejności tego pliku.

    Kolejność `ids` jest kolejnością 88 etykiet. Sieć ma po jednej głowie
    na figurę, więc tej kolejności nie wolno przestawiać po cichu między
    generowaniem a treningiem.

    `lines` to łamane: lista figur, w każdej liście lista łamanych, w łamanej
    numery HIP tak jak w pliku. Powtórzenie tego samego HIP dwa razy pod rząd
    zostaje. Odcinek o zerowej długości nie jest rysowany, ale gwiazda
    nadal należy do figury.

    `members` mówi, do których figur należy dany HIP. Jeden numer może
    wskazywać więcej niż jedną figurę. Wtedy etykieta ma jedynkę przy każdej
    z nich, a nie jedną wybraną nazwę.

    `vertex_hips` to te same numery bez powtórzeń, w kolejności pierwszego
    wystąpienia w łamanych tej figury. Służą do wycelowania kadru.

    `names` to pełne nazwy w tej samej kolejności co `ids`, pole `name`
    katalogu western (`Andromeda`, `Antlia`). Identyfikator zostaje skrótem
    dla sieci. Nazwa jest tym, co pokazuje podgląd.
    """

    ids: tuple
    lines: tuple
    members: dict
    vertex_hips: tuple
    names: tuple


def repo_root() -> Path:
    """Katalog repozytorium, ten z podkatalogiem `dane`.

    Liczony od położenia tego pliku, nie od bieżącego katalogu shella,
    żeby uruchomienie z innego miejsca nadal znalazło HYG.
    """

    return Path(__file__).resolve().parents[4]


def directions_from_radec(ra_hours, dec_degrees) -> np.ndarray:
    """Zamienia rektascensję i deklinację na wektory jednostkowe.

    Godzina rektascensji ma 15 stopni. Najpierw godziny są mnożone przez 15
    i dopiero wtedy idą na radiany. Pominięcie tej piętnastki obraca katalog
    i żaden kadr nie siada na łamanych. Deklinacja jest już w stopniach.

    Dla jednej gwiazdy i dla całej kolumny wzór jest ten sam:
    x = cos(dec) * cos(ra), y = cos(dec) * sin(ra), z = sin(dec).
    Wynik jest jeszcze dzielony przez swoją długość, żeby drobny błąd
    funkcji trygonometrycznej nie zostawiał wektora minimalnie dłuższego
    niż 1. Ta normalizacja nie zmienia kierunku.
    """

    ra = np.radians(np.asarray(ra_hours, dtype=np.float64) * 15.0)
    dec = np.radians(np.asarray(dec_degrees, dtype=np.float64))
    cos_dec = np.cos(dec)
    stacked = np.column_stack(
        (cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec))
    )
    length = np.linalg.norm(stacked, axis=1, keepdims=True)
    return stacked / length


def load_visible_stars(path: Path, magnitude_limit: float = NAKED_EYE_LIMIT) -> StarTable:
    """Czyta HYG i zostawia gwiazdy widoczne z Ziemi bez teleskopu.

    Zostaje wiersz, którego wielkość widoma z kolumny `mag` jest skończona
    i nie słabsza niż `magnitude_limit`. Jaśniejsza gwiazda ma mniejszą
    liczbę, więc warunek to `mag <= limit`, a nie odwrotnie. Wielkość
    absolutna z kolumny `absmag` nie jest używana: kadr widzi jasność
    z Ziemi, nie jasność „z bliska”.

    Wiersz Słońca (`id` równe 0 albo nazwa Sol) jest pomijany. W pliku ma
    rektascensję i deklinację równe zero oraz wielkość około -26. To jest
    wypełniacz, nie miejsce Słońca na niebie, i wstawiałby fałszywą gwiazdę
    w punkt Barana.

    Gwiazda bez numeru HIP zostaje, z `hip` równym -1. Jest prawdziwą
    gwiazdą pola. Nie da się jej przypiąć do łamanej, bo łamana jest listą
    numerów HIP.
    """

    hips = []
    ra_hours = []
    dec_degrees = []
    magnitudes = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("id", "").strip() == "0":
                continue
            if (row.get("proper") or "").strip() == "Sol":
                continue
            raw_mag = (row.get("mag") or "").strip()
            raw_ra = (row.get("ra") or "").strip()
            raw_dec = (row.get("dec") or "").strip()
            if not raw_mag or not raw_ra or not raw_dec:
                continue
            magnitude = float(raw_mag)
            ra = float(raw_ra)
            dec = float(raw_dec)
            if not (np.isfinite(magnitude) and np.isfinite(ra) and np.isfinite(dec)):
                continue
            if magnitude > magnitude_limit:
                continue
            raw_hip = (row.get("hip") or "").strip()
            hip = int(raw_hip) if raw_hip else -1
            hips.append(hip)
            ra_hours.append(ra)
            dec_degrees.append(dec)
            magnitudes.append(magnitude)

    ra_array = np.asarray(ra_hours, dtype=np.float64)
    dec_array = np.asarray(dec_degrees, dtype=np.float64)
    hip_array = np.asarray(hips, dtype=np.int64)
    hip_row = {}
    for index, hip in enumerate(hips):
        if hip >= 0:
            hip_row[hip] = index
    return StarTable(
        magnitude_limit=float(magnitude_limit),
        hip=hip_array,
        ra_hours=ra_array,
        dec_degrees=dec_array,
        magnitude=np.asarray(magnitudes, dtype=np.float64),
        direction=directions_from_radec(ra_array, dec_array),
        hip_row=hip_row,
    )


def default_figures_path() -> Path:
    """Ścieżka katalogu kresek, z którego generator bierze łamane."""

    return repo_root() / "dane" / "figury_western.json"


def _undirected_edges(pairs):
    """Zbiera odcinki bez kierunku i bez pętli o zerowej długości."""

    found = set()
    for left, right in pairs:
        left = int(left)
        right = int(right)
        if left == right:
            continue
        found.add((min(left, right), max(left, right)))
    return found


def load_figures(path: Path) -> FigureCatalog:
    """Czyta katalog western i składa przynależność numeru HIP do figur.

    `constellations` jest obiektem. Kolejność kluczy jest kolejnością 88
    etykiet. Łamana figury jest listą `polylines`, a każda łamana listą HIP.
    Odcinek o dwóch takich samych końcach, gdyby się trafił, zostaje w danych
    i nie jest rysowany. Lista `edges` musi opisywać te same odcinki co
    łamane. Gwiazda figury musi być końcem odcinka. Figury bez odcinka
    funkcja nie przyjmuje.

    Gdy liczba figur nie jest równa 88, funkcja odmawia pracy. Głowa sieci
    ma wymiar 88 właśnie dlatego, że w tym pliku jest 88 figur. Cicha zmiana
    szerokości etykiety psułaby trening.
    """

    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != "constellation_lab.constellation_lines.v1":
        raise ValueError("Katalog figur ma być plikiem western (constellation_lines.v1).")
    raw_figures = data["constellations"]
    if not isinstance(raw_figures, dict):
        raise ValueError("W katalogu western constellations jest obiektem, nie listą.")
    ids = []
    names = []
    lines = []
    vertex_hips = []
    belonging = {}
    for iau, figure in raw_figures.items():
        if figure.get("iau") != iau:
            raise ValueError(f"{iau}: skrót w środku to {figure.get('iau')}.")
        figure_id = figure["source_id"]
        if figure_id in ids:
            raise ValueError(f"Powtórzony identyfikator figury: {figure_id}")
        name = str(figure.get("name") or "").strip()
        if not name or ";" in name:
            raise ValueError(f"{figure_id}: brak pełnej nazwy albo nazwa zawiera średnik.")
        ids.append(figure_id)
        names.append(name)
        figure_lines = []
        seen = []
        seen_set = set()
        for line in figure["polylines"]:
            hips = tuple(int(hip) for hip in line["hips"])
            figure_lines.append(hips)
            for hip in hips:
                if hip not in seen_set:
                    seen_set.add(hip)
                    seen.append(hip)
        from_lines = _undirected_edges(
            (left, right) for hips in figure_lines for left, right in zip(hips, hips[1:])
        )
        from_edges = _undirected_edges(tuple(pair) for pair in figure["edges"])
        if from_lines != from_edges:
            raise ValueError(f"{figure_id}: edges i polylines opisują inne odcinki.")
        star_set = {int(hip) for hip in figure["stars"]}
        if star_set != set(seen) or not star_set:
            raise ValueError(f"{figure_id}: lista gwiazd nie jest zbiorem końców odcinków.")
        lines.append(tuple(figure_lines))
        vertex_hips.append(tuple(seen))
        for hip in seen:
            bucket = belonging.setdefault(hip, [])
            if figure_id not in bucket:
                bucket.append(figure_id)

    if len(ids) != 88:
        raise ValueError(
            f"Oczekiwano 88 figur, a w pliku jest {len(ids)}. "
            "Etykieta sieci ma szerokość 88 i nie wolno jej tu zmieniać."
        )
    members = {hip: tuple(figure_ids) for hip, figure_ids in belonging.items()}
    return FigureCatalog(
        ids=tuple(ids),
        lines=tuple(lines),
        members=members,
        vertex_hips=tuple(vertex_hips),
        names=tuple(names),
    )
