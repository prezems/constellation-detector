"""Uruchamia triangulację bez ręcznego ustawiania PYTHONPATH.

Pakiet leży w `src/triangulacja`. Samo `python -m` z katalogu serwisu
tego katalogu nie widzi, dopóki nie zostanie dopisany do sys.path.
Ten plik robi to przed importem i oddaje sterowanie `main`.

Z katalogu `serwisy/triangulacja`:

    python uruchom.py wejscie.txt -o wyjscie.json
"""

import sys
from pathlib import Path

# Ścieżka jest wstawiana przed importem pakietu. Inaczej Python szuka
# `triangulacja` w miejscu, z którego odpalono polecenie, i go nie znajduje.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from triangulacja.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main())
