"""Pomiar skoków Delaunaya wzdłuż odcinka łamanej.

Bramka trzech warstw modelu B patrzy na jedną liczbę: medianę najkrótszej
ścieżki między końcami odcinka, który został w pliku punktów. Wszystkich
par wierzchołków figury się nie mierzy. To byłaby rozpiętość całej figury,
a ją składa solver, nie głębokość sieci.

Wejściem jest katalog `kadry` zbioru odbioru: plik punktów `model_a 1`
i plik weryfikacji o tym samym rdzeniu. Graf buduje `build_graph`, więc
pomiar idzie po tej samej siatce, którą dostanie sieć. Wynik jest plikiem
`pomiar_skokow 1`. Brak tego pliku unieważnia odbiór wag.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from triangulacja.graph import build_graph


RECORD_FORMAT = "pomiar_skokow 1"


def measure_frames(frames_dir: Path) -> dict:
    """Liczy rozkład skoków na parach końców odcinków, które zostały w pliku.

    Odcinek bierze się z pliku weryfikacji. Indeksy końców są indeksami
    wierszy pliku punktów, a więc też węzłami grafu. Ścieżka jest
    nieskierowana: krawędź wiadomości w obie strony ma wagę 1. Długość
    równa 1 znaczy, że końce są sąsiadami Delaunaya. Gwiazdy pola leżące
    między nimi zwiększają tę liczbę.
    """

    frames_dir = Path(frames_dir)
    paths = sorted(frames_dir.glob("*.weryfikacja.txt"))
    if not paths:
        raise ValueError(f"W {frames_dir} nie ma plików weryfikacji.")
    hops: list[int] = []
    disconnected = 0
    refused = Counter()
    graphs = 0
    for path in paths:
        _header, _points, segments = _sections(path.read_text(encoding="utf-8"))
        point_file = path.with_name(path.name.replace(".weryfikacja.txt", ".txt"))
        graph = build_graph(point_file.read_text(encoding="utf-8"))
        if graph.refusal:
            refused[graph.refusal] += 1
            continue
        graphs += 1
        n = len(graph.features)
        rows: list[int] = []
        cols: list[int] = []
        for source, target in graph.edges:
            if source < target:
                rows.append(source)
                cols.append(target)
        matrix = csr_matrix(
            (np.ones(len(rows), dtype=np.float64), (rows, cols)),
            shape=(n, n),
        )
        endpoints = sorted({int(piece) for raw in segments for piece in raw.split()[1:]})
        if not endpoints:
            continue
        distances = dijkstra(matrix, directed=False, indices=endpoints, unweighted=True)
        row_of = {node: row for row, node in enumerate(endpoints)}
        for raw in segments:
            _figure, a_text, b_text = raw.split()
            hop = float(distances[row_of[int(a_text)], int(b_text)])
            if hop > 1e8:
                disconnected += 1
                continue
            hops.append(int(hop))
    if not hops:
        raise ValueError("Żaden odcinek nie ma skończonej ścieżki.")
    values = np.asarray(hops, dtype=np.float64)
    median = float(np.median(values))
    return {
        "kadry": len(paths),
        "kadry_z_grafem": graphs,
        "odmowy": dict(refused),
        "odcinki": int(values.size),
        "rozlaczone": disconnected,
        "mediana": _whole_if_integer(median),
        "p90": _whole_if_integer(float(np.percentile(values, 90))),
        "maksimum": int(values.max()),
        "udzial_do_1": float(np.mean(values <= 1)),
        "udzial_do_2": float(np.mean(values <= 2)),
        "udzial_do_3": float(np.mean(values <= 3)),
        "rozklad": {str(hop): int(count) for hop, count in sorted(Counter(hops).items())},
    }


def render_record(stats: dict, manifest: dict) -> str:
    """Składa zapis bramki. Mediana nie większa niż 3 dopuszcza trzy warstwy.

    Gdy mediana jest większa, plik nie wymyśla czwartej warstwy. Zapisuje
    odmowę skrócenia jako rzecz do zrobienia przed treningiem. Tak każe
    procedura: głębokości się nie dokłada, graf się skraca i skrócenie
    wchodzi do specyfikacji.
    """

    median = stats["mediana"]
    allowed = float(median) <= 3
    if allowed:
        decision = {
            "warstwy": 3,
            "szerokosc_stanu": 64,
            "agregacja": "suma",
            "polaczenie_rezydualne_od_warstwy": 2,
            "skrocenie_grafu": False,
            "powod": (
                "Mediana ścieżki wzdłuż odcinka łamanej jest nie większa niż 3. "
                "Trzy warstwy są dopuszczone. Grafu się nie skraca i warstw się nie dokłada."
            ),
        }
    else:
        decision = {
            "warstwy": None,
            "szerokosc_stanu": 64,
            "agregacja": "suma",
            "polaczenie_rezydualne_od_warstwy": 2,
            "skrocenie_grafu": True,
            "powod": (
                "Mediana jest większa niż 3. Nie wolno dodać warstw. "
                "Trzeba skrócić graf, opisać skrócenie i zmierzyć medianę ponownie."
            ),
        }
    payload = {
        "format": RECORD_FORMAT,
        "definicja": {
            "para": "Odcinek łamanej z pliku weryfikacji, którego oba końce zostały w pliku punktów.",
            "dlugosc": "Liczba krawędzi na najkrótszej ścieżce w grafie Delaunaya kierunków.",
            "graf": "Triangulacja pliku model_a 1. NMS i sufit są już w tym pliku.",
            "nie_jest": "Mediana wszystkich par wierzchołków tej samej figury. To rozpiętość figury, którą składa solver.",
        },
        "zestaw": manifest,
        "wynik": stats,
        "decyzja": decision,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def read_manifest(path: Path) -> dict:
    """Bierze z manifestu ziarno i liczbę kadrów, żeby zapis wskazywał zestaw.

    Reszta manifestu zostaje w swoim pliku. Tu potrzebne jest tylko to,
    po czym da się odróżnić zbiór odbioru od zbioru uczącego.
    """

    found = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        found[key.strip()] = value.strip()
    return {
        "konfiguracja": "modul_ml/generator_syntetyczny/konfiguracja_odbioru.json",
        "katalog_kresek": "dane/figury_western.json",
        "liczba_kadrow": int(found["liczba_kadrow"]),
        "ziarno": int(found["ziarno"]),
    }


def _sections(text: str) -> tuple[dict[str, str], list[str], list[str]]:
    """Dzieli plik weryfikacji na nagłówek, punkty i odcinki."""

    lines = text.splitlines()
    header: dict[str, str] = {}
    index = 1
    while index < len(lines) and not lines[index].startswith("punkty:"):
        key, value = lines[index].split(":", 1)
        header[key] = value.strip()
        index += 1
    index += 1
    points: list[str] = []
    while index < len(lines) and not lines[index].startswith("odcinki:"):
        if lines[index].strip():
            points.append(lines[index])
        index += 1
    index += 1
    segments: list[str] = []
    while index < len(lines) and not lines[index].startswith("poza_zbiorem:"):
        if lines[index].strip():
            segments.append(lines[index])
        index += 1
    return header, points, segments


def _whole_if_integer(value: float) -> int | float:
    """Zostawia 2 zamiast 2.0, gdy mediana pada na jedną z długości."""

    if float(value).is_integer():
        return int(value)
    return float(value)
