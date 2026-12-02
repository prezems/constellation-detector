"""Krok epoki zmienia wagi. Kadr walidacji do kroku nie wchodzi."""

from pathlib import Path

import torch

from generator_syntetyczny.config import RunConfig
from model_b.konfiguracja import TrainingConfig, TrainingInputs
from model_b.loader import join_texts
from model_b.petla import EpochReport, _write, load_checkpoint, run_epoch, run_epoch_from_graphs
from model_b.strumien import load_graph, save_graph
from model_b.podzial import training_frames
from model_b.siec import ModelB
from model_b.strata import positive_weights

from conftest import SQUARE_POINTS, model_a_text, verification_text


def _covered_square(figure_ids, number):
    """Kwadrat, na którym każda głowa ma jedynkę i zero.

    Wierzchołek pierwszy należy do wszystkich 88 figur. Drugi punkt jest
    szumem, trzeci gwiazdą pola, czwarty powtarza pierwszą figurę. Dzięki
    temu stosunek n0/n1 istnieje na każdej głowie i krok ma z czego liczyć
    gradient. Numer nie jest podzielny przez 10.
    """

    labels = (
        (0, 0, figure_ids),
        (1, 0, ()),
        (0, 1, ()),
        (0, 0, (figure_ids[0],)),
    )
    name = f"{number:04d}"
    return join_texts(
        model_a_text(SQUARE_POINTS),
        verification_text(
            SQUARE_POINTS, labels, figure_ids, name=name, seed=2, target=figure_ids[0]
        ),
        figure_ids,
        number=number,
        stem=name,
    )


def test_epoch_changes_weights_and_refuses_a_validation_frame(figure_ids):
    """Jeden krok Adama rusza głowę figur. Kadr 10 w tej samej liście jest błędem.

    Uczenie startuje z losowych wag i kroku 0,1, żeby zmiana nie utonęła
    w szumie zaokrąglenia. Sprawdzana jest głowa figur, bo to ona niesie
    zadanie. Kadr walidacji nie jest cicho pomijany w środku epoki.
    """

    import pytest

    sample = _covered_square(figure_ids, 2)
    weights = positive_weights(training_frames((sample,)))
    model = ModelB()
    before = model.figure_head.bias.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1, weight_decay=0.0)
    loss = run_epoch(model, (sample,), weights, optimizer, 1, torch.device("cpu"), seed=3)
    assert loss > 0
    assert not torch.allclose(model.figure_head.bias, before)
    held_out = _covered_square(figure_ids, 10)
    with pytest.raises(ValueError, match="epoki"):
        run_epoch(model, (held_out,), weights, optimizer, 1, torch.device("cpu"), seed=4)


def test_checkpoint_roundtrip_keeps_the_median_and_the_state(tmp_path, figure_ids):
    """Plik wag da się wczytać z powrotem. Opis niesie medianę i format.

    Podłoga w tym zapisie jest pusta, bo test nie liczy progu.
    Puste pole nie udaje dobranego progu. Kształt głowy po wczytaniu
    zostaje 88, czyli osią western, a nie numerem HIP.
    """

    sample = _covered_square(figure_ids, 2)
    weights = positive_weights((sample,))
    model = ModelB()
    config = TrainingConfig(
        generator_config=tmp_path / "generator.json",
        measurement=tmp_path / "pomiar.json",
        epochs=1,
        batch_size=1,
        learning_rate=0.001,
        seed=0,
        device="cpu",
        output_dir=tmp_path,
    )
    prepared = TrainingInputs(
        config=config,
        run=RunConfig(
            role="uczenie",
            description="",
            count=1,
            seed=2,
            output=tmp_path,
            magnitude_limit=6.5,
            field_min_deg=10.0,
            field_max_deg=78.0,
            hyg=tmp_path / "hyg.csv",
            figures=tmp_path / "figury_western.json",
            validation="co 10",
        ),
        frames_dir=tmp_path,
        measurement={
            "wynik": {"mediana": 2},
            "decyzja": {"warstwy": 3, "agregacja": "suma"},
        },
    )
    checkpoint, sidecar = _write(
        model,
        weights,
        prepared,
        figure_ids,
        EpochReport(1, 1.5, 1.0, 1, 1, 0.0, 0, 1),
        decision=None,
    )
    assert checkpoint.name == "wagi.pt"
    assert sidecar.name == "wagi.json"
    text = sidecar.read_text(encoding="utf-8")
    assert "pomiar_skokow" not in text or "mediana" in text
    assert '"mediana": 2' in text
    assert '"wybrany": null' in text
    loaded, opis = load_checkpoint(checkpoint)
    assert opis["format"] == "model_b_wagi 3"
    assert loaded.figure_head.out_features == 88
    assert torch.allclose(loaded.figure_head.weight, model.figure_head.weight)
    assert Path(sidecar).exists()


def test_disk_epoch_matches_the_memory_epoch(tmp_path, figure_ids):
    """Zapis grafu i odczyt wsadu dają ten sam krok co lista w pamięci.

    Tasowanie jednej ścieżki nic nie przestawia. Porównanie łapie zmianę
    dtype albo kształtu przy zapisie `.pt`, zanim pójdzie dwieście tysięcy
    kadrów. Waga klas z iteratora ma wyjść tak samo jak z krotki.
    """

    sample = _covered_square(figure_ids, 2)
    path = tmp_path / "0002.pt"
    save_graph(path, sample)
    loaded = load_graph(path, figure_ids)
    assert loaded.number == sample.number
    assert torch.equal(loaded.figures, sample.figures)
    assert torch.equal(loaded.features, sample.features)
    weights = positive_weights((sample,))
    streamed = positive_weights(iter((loaded,)))
    assert torch.equal(streamed.figures, weights.figures)
    torch.manual_seed(0)
    model_memory = ModelB()
    torch.manual_seed(0)
    model_disk = ModelB()
    optimizer_memory = torch.optim.Adam(model_memory.parameters(), lr=0.1, weight_decay=0.0)
    optimizer_disk = torch.optim.Adam(model_disk.parameters(), lr=0.1, weight_decay=0.0)
    loss_memory = run_epoch(
        model_memory, (sample,), weights, optimizer_memory, 1, torch.device("cpu"), seed=3
    )
    loss_disk = run_epoch_from_graphs(
        model_disk, (path,), figure_ids, weights, optimizer_disk, 1, torch.device("cpu"), seed=3
    )
    assert abs(loss_disk - loss_memory) < 1e-6
    assert torch.allclose(model_disk.figure_head.weight, model_memory.figure_head.weight)
