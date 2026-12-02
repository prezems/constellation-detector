"""Uruchamia trening z pliku konfiguracji.

Z katalogu `serwisy/model_b_trening`:

    python uruchom.py
    python uruchom.py --config konfiguracja_treningu.json

Kod wyjścia 0 znaczy, że wagi są zapisane i próg obecności został dobrany.
Kod 2 znaczy, że wagi są zapisane, a próg z siatki nie utrzymał odzysku.
Długość listy jest wtedy i tak zapisana przy wagach. Kod 1 jest odmową startu albo błędem
danych: zbiór odbioru, brak pomiaru, brak kadrów, zła etykieta.
"""

import sys
from pathlib import Path


# Ścieżki są wstawiane przed importem pakietu. Inaczej Python szuka
# `model_b` w miejscu, z którego odpalono polecenie, i go nie znajduje.
# Triangulacja buduje wiersz grafu. Generator tylko po to, żeby jego
# loader sprawdził budżet szumu tymi samymi stałymi co przy rysowaniu kadrów.
_HERE = Path(__file__).resolve().parent
# parents[0] to `modul_ml`, parents[1] to korzeń repozytorium.
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_HERE / "src"))
sys.path.insert(0, str(_REPO / "modul_ml" / "triangulacja" / "src"))
sys.path.insert(0, str(_REPO / "modul_ml" / "generator_syntetyczny" / "src"))

from model_b.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main())
