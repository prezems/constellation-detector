"""Dwa pliki konfiguracji: odbiór zostaje, uczenie dostaje osobny katalog."""

import json

import pytest

from generator_syntetyczny.config import acceptance_config_path, load_run_config, service_root


def test_acceptance_config_is_the_saved_five_hundred():
    """Zapisany plik odbioru to 500 kadrów, ziarno 1 i katalog wyniki."""

    config = load_run_config(acceptance_config_path())
    assert config.role == "odbior"
    assert config.count == 500
    assert config.seed == 1
    assert config.output == service_root() / "wyniki"
    assert config.figures.name == "figury_western.json"
    assert config.validation is None


def test_training_config_keeps_the_noise_and_changes_the_run():
    """Uczenie ma ten sam budżet, inne ziarno, 200000 kadrów i inny katalog."""

    acceptance = json.loads(acceptance_config_path().read_text(encoding="utf-8"))
    training_path = service_root() / "konfiguracja_uczenia.json"
    training = json.loads(training_path.read_text(encoding="utf-8"))
    assert training["szum"] == acceptance["szum"]
    assert training["geometria"] == acceptance["geometria"]
    assert training["magnitude_limit"] == acceptance["magnitude_limit"]
    assert training["figures"] == acceptance["figures"]
    assert training["hyg"] == acceptance["hyg"]
    loaded = load_run_config(training_path)
    assert loaded.role == "uczenie"
    assert loaded.count == 200000
    assert loaded.seed == 3
    assert loaded.empty_fraction == 0.15
    assert loaded.output == service_root() / "wyniki_uczenie"
    assert loaded.output != load_run_config(acceptance_config_path()).output
    assert "10" in loaded.validation
    assert load_run_config(acceptance_config_path()).empty_fraction == 0.0


def test_config_rejects_a_quiet_change_of_the_noise_budget(tmp_path):
    """Inny udział w pliku nie uruchamia generatora na cichym składzie."""

    data = json.loads(acceptance_config_path().read_text(encoding="utf-8"))
    data["szum"]["removal_fraction"] = 0.5
    path = tmp_path / "konfiguracja.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="removal_fraction"):
        load_run_config(path)
