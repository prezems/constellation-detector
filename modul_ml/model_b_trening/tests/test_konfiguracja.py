"""Odmowa zbioru odbioru, brak pomiaru i mediana, która nie puszcza trzech warstw."""

import json
from pathlib import Path

import pytest

from model_b.konfiguracja import (
    default_config_path,
    load_training_config,
    require_measurement,
    require_training_set,
)


REPO = Path(__file__).resolve().parents[3]
MEASUREMENT = REPO / "modul_ml" / "triangulacja" / "pomiary" / "skoki_odcinka.json"


def _training_json(tmp_path: Path, **overrides) -> Path:
    """Zapisuje tymczasową konfigurację treningu z podmienionymi polami."""
    data = json.loads(default_config_path().read_text(encoding="utf-8"))
    data.update(overrides)
    path = tmp_path / "trening.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_default_config_points_at_the_training_generator_and_the_measurement():
    """Domyślny plik nie wskazuje katalogu `wyniki` ani ziarna 1."""

    config = load_training_config(default_config_path())
    assert config.device == "cpu"
    assert config.epochs == 50
    assert config.batch_size == 8
    assert config.generator_config.name == "konfiguracja_uczenia.json"
    assert config.measurement.name == "skoki_odcinka.json"
    assert config.learning_rate == 0.001


def test_recorded_measurement_allows_three_layers():
    """Plik w repozytorium ma medianę nie większą niż 3 i decyzję trzech warstw."""

    if not MEASUREMENT.is_file():
        pytest.skip("brak pomiaru skoków")
    data = require_measurement(MEASUREMENT)
    assert data["wynik"]["mediana"] <= 3
    assert data["decyzja"]["warstwy"] == 3
    assert data["decyzja"]["skrocenie_grafu"] is False


def test_missing_measurement_stops_training(tmp_path):
    """Bez pliku mediany odbiór wag jest nieważny, więc konfiguracja nie przechodzi."""

    with pytest.raises(ValueError, match="mediany"):
        require_measurement(tmp_path / "brak.json")


def test_median_above_three_does_not_add_a_layer(tmp_path):
    """Mediana 4 nie pogłębia sieci. Trening tej architektury odpada."""

    data = json.loads(MEASUREMENT.read_text(encoding="utf-8"))
    data["wynik"]["mediana"] = 4
    data["decyzja"]["warstwy"] = None
    data["decyzja"]["skrocenie_grafu"] = True
    path = tmp_path / "pomiar.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="nie dopuszcza"):
        require_measurement(path)


def test_acceptance_config_is_refused(tmp_path):
    """Rola odbior jest odmową, zanim kod zacznie szukać plików kadrów."""

    path = _training_json(
        tmp_path,
        konfiguracja_generatora="modul_ml/generator_syntetyczny/konfiguracja_odbioru.json",
    )
    config = load_training_config(path)
    with pytest.raises(ValueError, match="uczenie"):
        require_training_set(config)


def test_seed_one_is_refused_even_if_the_role_says_training(tmp_path):
    """Przepisanie roli na uczenie przy ziarnie 1 nadal jest zbiorem odbioru."""

    source = json.loads(
        (REPO / "modul_ml" / "generator_syntetyczny" / "konfiguracja_uczenia.json").read_text(
            encoding="utf-8"
        )
    )
    source["seed"] = 1
    generator = tmp_path / "generator.json"
    generator.write_text(json.dumps(source), encoding="utf-8")
    path = _training_json(tmp_path, konfiguracja_generatora=str(generator))
    config = load_training_config(path)
    with pytest.raises(ValueError, match="Ziarno 1"):
        require_training_set(config)


def test_student_photo_path_is_refused(tmp_path):
    """Nazwa zbioru spoza syntetyki w konfiguracji kończy odczyt pliku."""

    path = _training_json(tmp_path, katalog_wyjscia="Constellation Datasest/wagi")
    with pytest.raises(ValueError, match="Datasest"):
        load_training_config(path)


def test_training_set_must_already_exist():
    """Brak katalogu kadrów uczących jest odmową, nie poleceniem generowania.

    Gdy katalog już leży na dysku, test sprawdza tylko, że rola i ziarno
    przeszły zakaz zbioru odbioru. Pętli na tych kadrach nie uruchamia.
    """

    config = load_training_config(default_config_path())
    frames = REPO / "modul_ml" / "generator_syntetyczny" / "wyniki_uczenie" / "kadry"
    if not frames.is_dir():
        with pytest.raises(ValueError, match="nie generuje"):
            require_training_set(config)
        return
    prepared = require_training_set(config)
    assert prepared.run.role == "uczenie"
    assert prepared.run.seed != 1
    assert prepared.frames_dir == frames
