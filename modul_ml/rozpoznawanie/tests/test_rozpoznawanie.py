"""Odczyt grafu, reguły wag i kształt zapisu list kandydatów."""

import inspect
import json
from pathlib import Path

import pytest

from model_b.loader import figure_ids_from_catalog
from model_b.pula import presence_class
from model_b.siec import FIGURE_COUNT, ModelB
from rozpoznawanie.odczyt import read_graph
from rozpoznawanie.sciezki import default_catalog_path, default_weights_path
from rozpoznawanie.wagi import FrozenRules, load_rules, rules_from_description
from rozpoznawanie.wniosek import recognize
from rozpoznawanie.zapis import POOL_FORMAT, render_pool


def _ids():
    """Kolejność figur z katalogu kresek, ta sama co kolejność wyjść sieci."""

    return figure_ids_from_catalog(default_catalog_path())


def _description(ids, thresholds=None, met=True):
    """Opis wag o 88 figurach, z progami klas albo z celowo pustym progiem."""

    chosen = {2: 0.01, 3: 0.08, 4: 0.06, 5: 0.14}
    if thresholds is not None:
        chosen.update(thresholds)
    return {
        "identyfikatory": list(ids),
        "epoka": 28,
        "dlugosci": {
            "lista": [8] * FIGURE_COUNT,
            "gwiazdy_katalogu": [2, 3, 4, 5] + [6] * (FIGURE_COUNT - 4),
        },
        "prog_obecnosci": {
            "spelniony": met,
            "wybrany": 0.14,
            "klasy": [
                {"klasa": star_class, "wybrany": value, "spelniony": met}
                for star_class, value in chosen.items()
            ],
        },
    }


def _graph(refusal="", features=None, edges=None, angles=None, rows=None):
    """Składa minimalny tekst grafu o podanej odmowie albo o trzech węzłach."""

    if features is None:
        features = [[0.0, 0], [0.4, 0], [-0.2, 1]]
    if edges is None:
        edges = [[0, 1], [1, 0], [1, 2], [2, 1], [0, 2], [2, 0]]
    if angles is None:
        angles = [[0.4, 0.5, 0.6, 0.7]] * len(edges)
    payload = {
        "format": "model_b_graf 1",
        "odmowa": refusal,
        "m10": 1.5,
        "liczba_wezlow": len(features),
        "wiersze": list(range(len(features))) if rows is None else list(rows),
        "cechy": features,
        "krawedzie": edges,
        "katy": angles,
    }
    return json.dumps(payload)


def test_read_graph_keeps_node_order_and_sentinel():
    """Cecha numer zero zostaje cechą węzła zero, a minus jeden zostaje wartownikiem."""

    text = _graph(
        features=[[0.25, 1], [-1.5, 0]],
        edges=[[0, 1], [1, 0]],
        angles=[[0.2, 0.3, -1, -1], [0.3, 0.2, -1, -1]],
    )
    # Dwa węzły bez odmowy są tu tylko sprawdzianem odczytu liczb.
    # Rozpoznawanie i tak wymaga krawędzi, które ten tekst ma.
    graph = read_graph(text)
    assert graph.refusal == ""
    assert graph.features == ((0.25, 1), (-1.5, 0))
    assert graph.edges[0] == (0, 1)
    assert graph.angles[0][2] == -1.0


def test_read_graph_rejects_foreign_contract_and_edge_past_the_end():
    """Obca nazwa kontraktu i indeks poza listą nie dochodzą do sieci."""

    with pytest.raises(ValueError, match="model_b_graf 1"):
        read_graph('{"format": "cos_innego"}')
    broken = _graph(edges=[[0, 3]], angles=[[0, 0, 0, 0]])
    with pytest.raises(ValueError, match="węzłów"):
        read_graph(broken)


def test_rules_map_each_figure_to_its_class_threshold():
    """Dwie gwiazdy dostają 0,01, trzy 0,08, cztery 0,06, a reszta 0,14."""

    ids = _ids()
    rules = rules_from_description(_description(ids), ids)
    assert rules.thresholds[0] == pytest.approx(0.01)
    assert rules.thresholds[1] == pytest.approx(0.08)
    assert rules.thresholds[2] == pytest.approx(0.06)
    assert rules.thresholds[3] == pytest.approx(0.14)
    assert rules.thresholds[-1] == pytest.approx(0.14)
    assert rules.epoch == 28


def test_rules_refuse_a_class_without_a_threshold():
    """Klasa bez dobranego progu nie dostaje progu sąsiada."""

    ids = _ids()
    description = _description(ids, met=False)
    with pytest.raises(ValueError, match="wszystkich klas"):
        rules_from_description(description, ids)


def test_rules_refuse_a_different_figure_order():
    """Zamiana dwóch pierwszych identyfikatorów zatrzymuje odczyt na pozycji zero."""

    ids = _ids()
    swapped = (ids[1], ids[0], *ids[2:])
    with pytest.raises(ValueError, match="pozycji 0"):
        rules_from_description(_description(swapped), ids)


def test_recognize_writes_the_detection_row_not_the_node():
    """Lista dostaje numer sprzed cięcia, nie numer węzła w grafie."""

    ids = _ids()
    rules = FrozenRules(
        identifiers=ids,
        star_counts=tuple(5 for _ in ids),
        lengths=tuple(4 for _ in ids),
        thresholds=tuple(0.01 for _ in ids),
        epoch=0,
    )
    result = recognize(_graph(rows=[4, 9, 1]), ModelB(), rules)
    assert result.refusal == ""
    seen = {point.index for figure in result.figures for point in figure.points}
    assert seen == {4, 9, 1}


def test_recognize_does_not_accept_a_verification_text():
    """Etykiety weryfikacji nie są argumentem przejścia sieci."""

    parameters = inspect.signature(recognize).parameters
    assert "graph_text" in parameters
    assert "model" in parameters
    assert "rules" in parameters
    assert "weryfikacja" not in parameters
    assert "verification" not in parameters


def test_refusal_does_not_run_the_network():
    """Odmowa triangulacji zostawia puste listy i nie woła przejścia sieci."""

    ids = _ids()
    rules = FrozenRules(
        identifiers=ids,
        star_counts=tuple(5 for _ in ids),
        lengths=tuple(12 for _ in ids),
        thresholds=tuple(0.14 for _ in ids),
        epoch=28,
    )
    model = ModelB()

    def _forbid(*_args, **_kwargs):
        """Zgłasza błąd, gdy odmowa grafu mimo to uruchomi sieć."""
        raise AssertionError("Sieć ruszyła mimo odmowy grafu.")

    model.forward = _forbid
    text = _graph(refusal="za_malo_punktow", features=[[0.0, 0], [1.0, 1]], edges=[], angles=[])
    result = recognize(text, model, rules)
    assert result.refusal == "za_malo_punktow"
    assert len(result.figures) == FIGURE_COUNT
    assert all(figure.points == () and figure.presence is None for figure in result.figures)
    assert all(figure.admitted is False for figure in result.figures)
    payload = json.loads(render_pool(result))
    assert payload["format"] == POOL_FORMAT
    assert payload["figury"][0]["logistyczna_obecnosci"] is None
    assert payload["figury"][0]["punkty"] == []


def test_recognize_does_not_run_the_auxiliary_heads():
    """Zdjęcie nie mnoży stanu przez głowę szumu ani głowę gwiazdy pola.

    Obie mapy zostają w sieci, bo plik wag je niesie. Rozpoznanie ich nie woła.
    """

    ids = _ids()
    rules = FrozenRules(
        identifiers=ids,
        star_counts=tuple(5 for _ in ids),
        lengths=tuple(4 for _ in ids),
        thresholds=tuple(0.01 for _ in ids),
        epoch=0,
    )
    model = ModelB()

    def _forbid(*_args, **_kwargs):
        """Zgłasza błąd, gdy rozpoznanie mimo to policzy głowę pomocniczą."""
        raise AssertionError("Głowa pomocnicza ruszyła przy rozpoznaniu.")

    model.noise_head.forward = _forbid
    model.field_head.forward = _forbid
    result = recognize(_graph(), model, rules)
    assert result.refusal == ""
    assert len(result.figures) == FIGURE_COUNT


def test_saved_weights_carry_the_measured_thresholds_and_lengths():
    """Plik wagi.pt tej kopii jest epoką 9 treningu na 200 000 kadrach.

    Progi klas są tymi, które tamten przebieg dobrał: 0,05 przy dwóch
    gwiazdach, 0,10 przy trzech, 0,14 przy czterech i 0,18 przy pięciu
    i więcej. Długości list mieszczą się między 7 a 24.
    """

    weights = default_weights_path()
    if not weights.is_file():
        pytest.skip("Wagi naprawy powstają po treningu tej kopii.")
    _model, rules = load_rules(weights, default_catalog_path())
    assert len(rules.lengths) == FIGURE_COUNT
    assert len(rules.identifiers) == FIGURE_COUNT
    assert rules.identifiers == _ids()
    assert rules.epoch == 9
    expected = {2: 0.05, 3: 0.1, 4: 0.14, 5: 0.18}
    for stars, threshold in zip(rules.star_counts, rules.thresholds):
        assert threshold == pytest.approx(expected[presence_class(stars)])
    assert min(rules.lengths) == 7
    assert max(rules.lengths) == 24


def test_real_graph_returns_eighty_eight_lists():
    """Trzy punkty z krawędziami dają zapis model_b_pula 1 i indeksy z tego grafu."""

    weights = default_weights_path()
    if not weights.is_file():
        pytest.skip("Wagi naprawy powstają po treningu tej kopii.")
    model, rules = load_rules()
    text = _graph()
    result = recognize(text, model, rules)
    assert result.refusal == ""
    assert len(result.figures) == FIGURE_COUNT
    payload = json.loads(render_pool(result))
    assert payload["format"] == POOL_FORMAT
    assert payload["odmowa"] == ""
    assert [item["identyfikator"] for item in payload["figury"]] == list(rules.identifiers)
    for figure in result.figures:
        assert figure.presence is not None
        assert 0.0 <= figure.presence <= 1.0
        if figure.admitted:
            assert figure.points
            assert len(figure.points) <= figure.list_length
        else:
            assert figure.points == ()
        previous = None
        for point in figure.points:
            assert 0 <= point.index < 3
            assert 0.0 <= point.logistic <= 1.0
            if previous is not None:
                assert point.logistic <= previous
            previous = point.logistic
    keys = list(payload["figury"][0])
    assert keys == [
        "identyfikator",
        "gwiazdy_katalogu",
        "dlugosc_listy",
        "logistyczna_obecnosci",
        "prog_obecnosci",
        "wpuszczona",
        "punkty",
    ]
