"""Długość listy, próg obecności i wybór epoki. Podłogi węzła w puli nie ma."""

import torch

from model_b.loader import FrameSample
from model_b.pula import (
    EPOCH_LIST_LENGTH,
    LIST_LENGTH_CAP,
    choose_epoch,
    choose_length,
    choose_presence_threshold,
    combinatorial_triples,
    star_counts,
    triple_pool,
)
from model_b.pula import EpochReport
from model_b.siec import FIGURE_COUNT


def _ids():
    """Zwraca 88 sztucznych identyfikatorów figur, w kolejności głów sieci."""
    return tuple(f"CON western {index:02d}" for index in range(FIGURE_COUNT))


def _sample(number, figures, noise, field):
    """Składa kadr treningowy o podanych etykietach i pustych krawędziach grafu."""
    nodes = figures.shape[0]
    return FrameSample(
        number=number,
        name=f"{number:04d}",
        seed=2,
        refusal="",
        features=torch.zeros(nodes, 2),
        source=torch.zeros(0, dtype=torch.long),
        target=torch.zeros(0, dtype=torch.long),
        angles=torch.zeros(0, 4),
        figures=figures,
        noise=noise,
        field=field,
        figure_ids=_ids(),
    )


def _lengths(first: int) -> list[int]:
    """Długość pierwszej figury i zera przy pozostałych, czyli puste pule."""

    values = [0] * FIGURE_COUNT
    values[0] = first
    return values


def test_pool_stops_at_the_requested_length_and_breaks_ties_by_index():
    """Trzynaście równych sigmoidów przy długości 12 daje indeksy 0..11.

    Stabilne sortowanie malejące zostawia mniejszy indeks wcześniej, gdy
    wartości są równe. Figura o długości zero nie dostaje listy, nawet
    gdy jej sigmoidy są wysokie.
    """

    scores = torch.zeros(13, FIGURE_COUNT)
    scores[:, 0] = 0.9
    scores[:, 1] = 0.9
    pool = triple_pool(scores, _lengths(EPOCH_LIST_LENGTH))
    assert len(pool[0]) == EPOCH_LIST_LENGTH
    assert pool[0] == list(range(12))
    assert 12 not in pool[0]
    assert pool[1] == []


def test_pool_does_not_read_the_noise_head():
    """Sygnatura puli nie ma głowy szumu ani gwiazdy pola.

    Wysoki sigmoid figury zostaje na liście niezależnie od tego, jaką
    etykietę szumu nosi węzeł. Filtr po głowie pomocniczej skasowałby
    wierzchołek, który wygląda nienormalnie i jest prawdziwą gwiazdą.
    """

    import inspect

    names = triple_pool.__code__.co_varnames
    assert "noise" not in names
    assert "field" not in names
    assert "hip" not in inspect.signature(triple_pool).parameters
    scores = torch.zeros(4, FIGURE_COUNT)
    scores[0, 3] = 0.4
    lengths = [0] * FIGURE_COUNT
    lengths[3] = 1
    assert triple_pool(scores, lengths)[3] == [0]


def test_presence_threshold_empties_the_list():
    """Sigmoid obecności pod progiem zostawia pustą pulę, choć ranking jest wysoki."""

    scores = torch.full((6, FIGURE_COUNT), 0.9)
    presence = torch.zeros(FIGURE_COUNT)
    presence[0] = 0.2
    pool = triple_pool(scores, _lengths(6), presence, 0.5)
    assert pool[0] == []


def test_presence_at_the_threshold_keeps_the_list():
    """Sigmoid obecności równy progowi wpuszcza figurę do trójek."""

    scores = torch.zeros(6, FIGURE_COUNT)
    scores[:, 0] = torch.tensor([0.1, 0.4, 0.2, 0.9, 0.3, 0.05])
    presence = torch.full((FIGURE_COUNT,), 0.5)
    pool = triple_pool(scores, _lengths(3), presence, 0.5)
    assert pool[0] == [3, 1, 4]


def test_length_grows_only_while_recall_rises_by_one_point():
    """Przyrost mniejszy niż jeden punkt procentowy kończy marsz.

    Szesnastka podnosi odzysk o dwa punkty, dwudziestka już nie. Dwudziestka
    czwórka znów by podniosła, ale marsz staje na pierwszym braku wzrostu,
    więc zostaje 16.
    """

    assert choose_length({12: 0.70, 16: 0.72, 20: 0.725, 24: 0.80}) == 16
    assert choose_length({7: 0.80, 9: 0.805, 12: 0.90}) == 7


def test_combinatorial_triple_counts_match_the_named_cost():
    """Z dwunastu punktów jest 220 trójek, z dwudziestu czterech jest 2024."""

    assert combinatorial_triples(12) == 220
    assert combinatorial_triples(24) == 2024
    assert combinatorial_triples(2) == 0
    assert LIST_LENGTH_CAP == 24


def test_short_figures_start_at_n_plus_two_without_the_fixed_dozen():
    """Dwie gwiazdy mają kandydatów 4, 6, 8 i 10. Piątka dokłada dwunastkę.

    Krótka figura nie dostaje stałych długości diagnostycznych, dopóki nie
    wypadną z ciągu n+2. Figura o pięciu gwiazdach startuje od siedmiu
    i ma też dwunastkę.
    """

    from model_b.pula import candidate_lengths

    assert candidate_lengths(2) == (4, 6, 8, 10)
    assert candidate_lengths(3) == (5, 7, 9, 11)
    assert candidate_lengths(4) == (6, 8, 10, 12)
    assert candidate_lengths(5)[0] == 7
    assert 12 in candidate_lengths(5)


def test_choose_epoch_falls_back_when_the_short_budget_is_missed():
    """Gdy żadna epoka nie trzyma odzysku pary, zostaje reguła dwóch procentów.

    Odzysk figur od pięciu gwiazd wskazałby epokę 2. Powód ma powiedzieć,
    że budżet krótkich figur nie wyszedł, i ma wymienić parę.
    """

    reports = (
        EpochReport(1, 1.0, 0.91, 1, 1, 0.30, 1, 5, recall_pair=0.40),
        EpochReport(2, 1.0, 0.95, 1, 1, 0.20, 1, 5, recall_pair=0.50),
        EpochReport(3, 1.0, 0.80, 1, 1, 0.15, 1, 5, recall_pair=0.20),
    )
    choice = choose_epoch(reports)
    assert choice.epoch == 2
    assert choice.short_budget_met is False
    assert "krótkich" in choice.reason
    assert "pary" in choice.reason


def test_choose_epoch_prefers_recall_inside_the_ten_percent_budget():
    """W budżecie 10 wygrywa wyższy odzysk. Remis odzysku zostawia wcześniejszą epokę."""

    reports = (
        EpochReport(1, 3.0, 0.95, 19, 20, 0.05, 1, 20),
        EpochReport(2, 2.0, 0.97, 19, 20, 0.09, 1, 20),
        EpochReport(3, 1.0, 0.99, 19, 20, 0.20, 4, 20),
    )
    choice = choose_epoch(reports)
    assert choice.epoch == 2
    assert choice.budget_ten_met is True


def test_choose_epoch_says_when_the_ten_percent_budget_is_missed():
    """Gdy nikt nie schodzi do 10, zostaje najniższy drugi procent przy odzysku od 90."""

    reports = (
        EpochReport(1, 1.0, 0.91, 1, 1, 0.30, 1, 5),
        EpochReport(2, 1.0, 0.95, 1, 1, 0.20, 1, 5),
        EpochReport(3, 1.0, 0.80, 1, 1, 0.15, 1, 5),
    )
    choice = choose_epoch(reports)
    assert choice.epoch == 2
    assert choice.budget_ten_met is False
    assert choice.recall_budget_met is True
    assert "nie wyszedł" in choice.reason


def test_choose_epoch_falls_back_when_both_budgets_miss():
    """Bez budżetu 10 i bez odzysku 90 zostaje najwyższy odzysk, z jawnym powodem."""

    reports = (
        EpochReport(1, 1.0, 0.70, 1, 1, 0.40, 1, 5),
        EpochReport(2, 1.0, 0.85, 1, 1, 0.30, 1, 5),
    )
    choice = choose_epoch(reports)
    assert choice.epoch == 2
    assert choice.budget_ten_met is False
    assert choice.recall_budget_met is False
    assert "nietknięte" in choice.reason


def test_presence_threshold_is_the_highest_that_keeps_recall():
    """Próg 0,80 gubi odzysk. 0,40 trzyma go i jest wyższy niż 0,10.

    Pięć prawdziwych wierzchołków ma sigmoid 0,6. Bez progu wchodzą do listy.
    Próg 0,40 je wpuszcza, próg 0,80 już nie, bo sigmoid obecności wynosi 0,55.
    Kadr bez jedynek ma sigmoid obecności 0,10, więc próg 0,40 nie składa
    na nim trójki, a próg 0,05 już by złożył. Wygrywa najwyższy próg, który
    trzyma odzysk.
    """

    seedable = torch.zeros(8, FIGURE_COUNT)
    seedable[:5, 0] = 1
    seed_noise = torch.zeros(8)
    seed_field = torch.zeros(8)
    seed_field[5:] = 1
    seed_scores = torch.zeros(8, FIGURE_COUNT)
    seed_scores[:5, 0] = 0.6
    seed_presence = torch.zeros(FIGURE_COUNT)
    seed_presence[0] = 0.55
    quiet = torch.zeros(6, FIGURE_COUNT)
    quiet_scores = torch.full((6, FIGURE_COUNT), 0.9)
    quiet_presence = torch.full((FIGURE_COUNT,), 0.10)
    lengths = _lengths(5)
    decision = choose_presence_threshold(
        (
            _sample(10, seedable, seed_noise, seed_field),
            _sample(20, quiet, torch.ones(6), torch.zeros(6)),
        ),
        [seed_scores, quiet_scores],
        [seed_presence, quiet_presence],
        lengths,
    )
    assert decision.met is True
    assert decision.chosen == 0.55


def test_catalog_has_thirty_figures_shorter_than_five_stars():
    """Trzydzieści figur ma mniej niż pięć gwiazd. Sekstant ma dwie, Erydan 28."""

    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    ids = []
    import json

    data = json.loads((root / "dane" / "figury_western.json").read_text(encoding="utf-8"))
    for body in data["constellations"].values():
        ids.append(body["source_id"])
    counts = star_counts(root / "dane" / "figury_western.json", tuple(ids))
    short = [count for count in counts if count < 5]
    assert len(short) == 30
    by_id = dict(zip(ids, counts))
    assert by_id["CON western Sex"] == 2
    assert by_id["CON western Lup"] == 12
    assert by_id["CON western Ori"] == 19
    assert by_id["CON western Sgr"] == 21
    assert by_id["CON western Eri"] == 28
    assert short.count(2) == 8
    assert short.count(3) == 14
    assert short.count(4) == 8
