"""Wczytanie gwiazd i figur, z których powstaje kadr."""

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
    """Gwiazdy jaśniejsze niż przyjęty limit, już jako kierunki na sferze."""

    magnitude_limit: float
    hip: np.ndarray
    ra_hours: np.ndarray
    dec_degrees: np.ndarray
    magnitude: np.ndarray
    direction: np.ndarray
    hip_row: dict


@dataclass
class FigureCatalog:
    """Figury z pliku western, w kolejności tego pliku."""

    ids: tuple
    lines: tuple
    members: dict
    vertex_hips: tuple
    names: tuple


def repo_root() -> Path:
    """Katalog repozytorium"""

    return Path(__file__).resolve().parents[4]


def directions_from_radec(ra_hours, dec_degrees) -> np.ndarray:
    """Zamienia rektascensję i deklinację na wektory jednostkowe."""

    ra = np.radians(np.asarray(ra_hours, dtype=np.float64) * 15.0)
    dec = np.radians(np.asarray(dec_degrees, dtype=np.float64))
    cos_dec = np.cos(dec)
    stacked = np.column_stack(
        (cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec))
    )
    length = np.linalg.norm(stacked, axis=1, keepdims=True)
    return stacked / length


def load_visible_stars(path: Path, magnitude_limit: float = NAKED_EYE_LIMIT) -> StarTable:
    """Czyta HYG i zostawia gwiazdy widoczne z Ziemi"""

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
    """Czyta katalog western i składa przynależność numeru HIP do figur."""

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
