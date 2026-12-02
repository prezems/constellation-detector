"""Sklejenie wiersza grafu z wierszem weryfikacji po indeksie punktu."""

from pathlib import Path

import pytest

from model_b.loader import join_texts
from model_b.podzial import training_frames

from conftest import REPO, SQUARE_POINTS, model_a_text, verification_text


def test_square_joins_labels_by_row_and_drops_hip(square_sample, figure_ids):
    """Wiersz 0 jest w dwóch figurach, wiersz 1 jest szumem, wiersz 2 gwiazdą pola.

    Cel kadru nie dostaje jedynki tylko dlatego, że generator na niego
    patrzył. HIP nie jest atrybutem kadru. Bit saturacji z pliku punktów
    przechodzi do cechy. Otoczka Delaunaya niesie wartownik −1. Piąty
    wiersz z sekcji poza zbiorem nie zwiększa liczby węzłów.
    """

    assert square_sample.number == 1
    assert square_sample.seed == 2
    assert square_sample.refusal == ""
    assert square_sample.figures.shape == (4, 88)
    assert square_sample.features.shape == (4, 2)
    assert int(square_sample.figures[0].sum()) == 2
    assert square_sample.figures[0, 0] == 1
    assert square_sample.figures[0, 1] == 1
    assert square_sample.noise[1] == 1
    assert int(square_sample.figures[1].sum()) == 0
    assert square_sample.field[2] == 1
    assert square_sample.figures[3, 4] == 1
    assert square_sample.figures[3, 7] == 0
    assert square_sample.figure_ids[7] == figure_ids[7]
    assert square_sample.features[1, 1] == 1
    assert (square_sample.angles == -1).any()
    assert not hasattr(square_sample, "hip")
    assert square_sample.source.shape[0] == square_sample.angles.shape[0]
    assert square_sample.source.shape[0] > 0


def test_coordinate_mismatch_is_rejected(figure_ids):
    """Przesunięty x oznacza inną parę plików, nawet przy tej samej liczbie wierszy."""

    labels = (
        (0, 0, (figure_ids[0],)),
        (1, 0, ()),
        (0, 1, ()),
        (0, 0, (figure_ids[4],)),
    )
    points = model_a_text(SQUARE_POINTS)
    shifted = ((5.0, 0.0, 1000.0, 0),) + SQUARE_POINTS[1:]
    text = verification_text(
        shifted, labels, figure_ids, name="0001", seed=2, target=figure_ids[0]
    )
    with pytest.raises(ValueError, match="wiersz 0"):
        join_texts(points, text, figure_ids, number=1, stem="0001")


def test_figure_order_must_match_the_catalog(figure_ids):
    """Zamiana dwóch pierwszych identyfikatorów w nagłówku jest błędem osi głów."""

    swapped = list(figure_ids)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    labels = (
        (0, 0, (swapped[0],)),
        (1, 0, ()),
        (0, 1, ()),
        (0, 0, (swapped[4],)),
    )
    text = verification_text(
        SQUARE_POINTS, labels, swapped, name="0001", seed=2, target=swapped[0]
    )
    with pytest.raises(ValueError, match="pozycji 0"):
        join_texts(model_a_text(SQUARE_POINTS), text, figure_ids, number=1, stem="0001")


def test_noise_with_a_figure_is_rejected(figure_ids):
    """Szum z listą figur nie jest żadnym z trzech rodzajów węzła z sekcji 3.3."""

    labels = (
        (1, 0, (figure_ids[0],)),
        (1, 0, ()),
        (0, 1, ()),
        (0, 0, (figure_ids[4],)),
    )
    text = verification_text(
        SQUARE_POINTS, labels, figure_ids, name="0001", seed=2, target=figure_ids[0]
    )
    with pytest.raises(ValueError, match="szum"):
        join_texts(model_a_text(SQUARE_POINTS), text, figure_ids, number=1, stem="0001")


def test_too_few_points_keep_labels_and_leave_training(figure_ids):
    """Jeden punkt nie ma grafu. Etykieta zostaje, a kadr wypada z listy wag.

    Odmowa nie kasuje wiersza weryfikacji. Kasuje udział w entropii, bo
    przekaz nie ma krawędzi. Waga klas nie powinna liczyć węzła, którego
    strata nigdy nie zobaczy. `training_frames` ten kadr wyrzuca.
    """

    points = ((1.0, 1.0, 10.0, 0),)
    labels = ((1, 0, ()),)
    sample = join_texts(
        model_a_text(points),
        verification_text(points, labels, figure_ids, name="0002", seed=2, target=figure_ids[0]),
        figure_ids,
        number=2,
        stem="0002",
    )
    assert sample.refusal == "za_malo_punktow"
    assert sample.noise[0] == 1
    assert training_frames((sample,)) == ()


def test_acceptance_frame_joins_and_is_not_a_training_step(figure_ids):
    """Kadr 0001 zbioru odbioru da się skleić. Ten test nie woła pętli uczącej.

    Plik leży w `wyniki` i ma ziarno 1. Służy tu jako prawdziwa gramatyka
    weryfikacji: kreska zamiast HIP, listy figur, sekcja poza zbiorem.
    Brak katalogu wyników pomija test. Nie jest częścią źródeł biblioteki.
    """

    folder = REPO / "modul_ml" / "generator_syntetyczny" / "wyniki" / "kadry"
    points = folder / "0001.txt"
    verification = folder / "0001.weryfikacja.txt"
    if not points.is_file() or not verification.is_file():
        pytest.skip(
            "Tego zbioru odbioru nie ma w module wołanym przez backend. "
            "Kadry uczące tej linii leżą w modul_ml_testy/generator_syntetyczny/wyniki_uczenie."
        )
    from model_b.loader import load_pair

    sample = load_pair(points, verification, figure_ids)
    assert sample.number == 1
    assert sample.seed == 1
    assert sample.figures.shape[1] == 88
    assert sample.features.shape[0] == sample.figures.shape[0]
    assert int(sample.noise.sum()) > 0
    assert int(sample.figures.sum()) > 0
    assert Path(points).name == "0001.txt"
