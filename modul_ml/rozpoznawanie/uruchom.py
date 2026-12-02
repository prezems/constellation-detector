"""Uruchamia listy kandydatów z jednego pliku grafu.

Z katalogu `serwisy/rozpoznawanie`:

    python uruchom.py graf.json
    python uruchom.py graf.json -o listy.json

Kod wyjścia 0 znaczy, że plik list powstał. Odmowa triangulacji w środku
też jest sukcesem polecenia: puste listy są wynikiem procedury. Kod 1
oznacza, że grafu, wag albo katalogu kresek nie da się użyć. Komunikat
idzie na standardowe wyjście błędów.
"""

import sys
from pathlib import Path


# Ścieżki są wstawiane przed importem pakietu. Inaczej Python szuka
# `rozpoznawanie` w miejscu, z którego odpalono polecenie, i go nie znajduje.
# Trening niesie sieć i odczyt wag. Triangulacja niesie nazwy kontraktu grafu.
_HERE = Path(__file__).resolve().parent
# parents[0] to `modul_ml`, parents[1] to korzeń repozytorium.
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_HERE / "src"))
sys.path.insert(0, str(_REPO / "modul_ml" / "model_b_trening" / "src"))
sys.path.insert(0, str(_REPO / "modul_ml" / "triangulacja" / "src"))

from rozpoznawanie.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main())
