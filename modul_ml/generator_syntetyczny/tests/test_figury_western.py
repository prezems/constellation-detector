"""Katalog kresek generatora jest kulturą western i ma 88 figur."""

import json

from generator_syntetyczny.catalog import default_figures_path, load_figures


def _edges(lines):
    """Zwraca zbiór odcinków łamanej, bez odcinka o obu końcach w tym samym numerze.

    Każdy odcinek jest parą numerów ustawioną od mniejszego, żeby kierunek
    kreski nie dublował krawędzi."""
    found = set()
    for line in lines:
        for left, right in zip(line, line[1:]):
            if left != right:
                found.add((min(left, right), max(left, right)))
    return found


def test_western_catalog_has_eighty_eight_figures_and_known_lines():
    """Sprawdza, że katalog kresek ma 88 figur zachodnich i znane łamane.

    Pierwsza figura to Andromeda, Antlia ma swoją nazwę, a odcinki nie
    zawierają pętli o długości zero."""
    path = default_figures_path()
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema"] == "constellation_lab.constellation_lines.v1"
    figures = load_figures(path)
    assert len(figures.ids) == 88
    assert figures.ids[0] == "CON western And"
    assert figures.names[0] == "Andromeda"
    assert figures.names[figures.ids.index("CON western Ant")] == "Antlia"
    assert len(figures.names) == len(figures.ids)
    assert "CON western Ori" in figures.ids
    assert all(figure_id.startswith("CON western ") for figure_id in figures.ids)

    by_id = {
        figure["source_id"]: figure["polylines"]
        for figure in raw["constellations"].values()
    }
    cas = _edges(line["hips"] for line in by_id["CON western Cas"])
    assert cas == {(6686, 8886), (4427, 6686), (3179, 4427), (746, 3179)}

    mic = _edges(line["hips"] for line in by_id["CON western Mic"])
    assert mic == {(103738, 105140), (102831, 103738)}

    ori = _edges(line["hips"] for line in by_id["CON western Ori"])
    assert {(26311, 26727), (25930, 26311)} <= ori

    assert figures.members[677] == ("CON western And", "CON western Peg")
    shared = [hip for hip, names in figures.members.items() if len(names) > 1]
    assert len(shared) == 4
    for hips in figures.vertex_hips:
        assert len(hips) >= 2
