"""Zapisany pomiar skoków jest bramką trzech warstw, nie przeliczeniem w teście."""

import json
from pathlib import Path

RECORD = (
    Path(__file__).resolve().parents[1] / "pomiary" / "skoki_odcinka.json"
)


def test_recorded_hop_median_allows_three_layers():
    """Plik pomiaru opisuje odcinek łamanej i ma medianę nie większą niż 3.

    Test nie buduje grafów od nowa. Sprawdza zapis, bez którego odbiór wag
    jest nieważny. Przeliczenie zestawu odbioru jest w `pomiar_skokow.py`.
    """

    payload = json.loads(RECORD.read_text(encoding="utf-8"))
    assert payload["format"] == "pomiar_skokow 1"
    assert "odcinek" in payload["definicja"]["para"].lower() or "Odcinek" in payload["definicja"]["para"]
    assert "wszystkich par" in payload["definicja"]["nie_jest"]
    assert payload["zestaw"]["liczba_kadrow"] == 500
    assert payload["zestaw"]["ziarno"] == 1
    assert payload["zestaw"]["katalog_kresek"] == "dane/figury_western.json"
    assert payload["wynik"]["mediana"] <= 3
    assert payload["wynik"]["kadry_z_grafem"] == 500
    assert payload["decyzja"]["warstwy"] == 3
    assert payload["decyzja"]["skrocenie_grafu"] is False
    assert payload["decyzja"]["agregacja"] == "suma"
