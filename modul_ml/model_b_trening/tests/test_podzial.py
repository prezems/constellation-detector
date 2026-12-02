"""Trzy role numeru: wagi, wybór epoki, próg obecności."""

import json
from pathlib import Path

from model_b.podzial import is_epoch_selection, is_threshold_frame, is_weight_training


REPO = Path(__file__).resolve().parents[3]


def test_three_roles_split_the_frame_numbers():
    """Dziesiątka jest progiem, reszta 1 wybiera epokę, reszta uczy wagi.

    Zero nie jest kadrem generatora. Kadr 2 uczy wagi. Kadr 11 wybiera
    epokę i do Adama nie wchodzi. Kadr 20 jest progiem obecności.
    """

    import pytest

    assert is_threshold_frame(10) is True
    assert is_threshold_frame(20) is True
    assert is_epoch_selection(1) is True
    assert is_epoch_selection(11) is True
    assert is_weight_training(2) is True
    assert is_weight_training(12) is True
    assert is_weight_training(1) is False
    assert is_weight_training(10) is False
    assert is_epoch_selection(2) is False
    assert is_threshold_frame(11) is False
    with pytest.raises(ValueError):
        is_threshold_frame(0)


def test_training_config_states_the_same_split():
    """Zdanie w pliku uczenia nadal mówi o dziesiątce i o reszcie 1.

    Kod zdania nie parsuje. Test jest po to, żeby zmiana reguły w JSON
    bez zmiany funkcji, albo odwrotnie, nie przeszła niezauważona.
    """

    path = REPO / "modul_ml" / "generator_syntetyczny" / "konfiguracja_uczenia.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    text = data["walidacja"]
    assert "10" in text
    assert "resztę 1" in text
    assert data["rola"] == "uczenie"
    assert data["seed"] != 1
    assert data["count"] == 200000
    assert data["udzial_kadrow_bez_gwiazd"] == 0.15
