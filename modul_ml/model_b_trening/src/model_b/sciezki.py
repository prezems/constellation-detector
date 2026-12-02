"""Dopisuje katalogi `src` sąsiednich serwisów do `sys.path`.

Model B jest uruchamiany na kilka sposobów: przez `uruchom.py`, przez
`python -m model_b` i przez testy albo debugger, który widzi tylko
`serwisy/model_b_trening/src`. Import triangulacji i generatora ma działać w
każdym z nich. Ścieżka jest liczona od położenia tego pliku, nie od
katalogu roboczego. Dzięki temu proces startujący wewnątrz `src` i tak
znajduje `generator_syntetyczny` i `triangulacja`.

Wstawienie jest idempotentne. Drugi import nie dubluje wpisów i nie
przestawia już ustawionej ścieżki na początek, jeśli katalog tam jest.
"""

import sys
from pathlib import Path


def ensure_sibling_sources() -> None:
    """Dodaje `src` generatora i triangulacji, gdy jeszcze ich nie ma.

    Ten plik leży w `modul_ml/model_b_trening/src/model_b`. `parents[4]`
    to korzeń repozytorium. Sąsiedzi są obok, w `modul_ml`, a nie w
    starym `serwisy` i nie obok katalogu, z którego ktoś odpalił polecenie.
    """

    repo = Path(__file__).resolve().parents[4]
    for name in ("generator_syntetyczny", "triangulacja"):
        folder = str(repo / "modul_ml" / name / "src")
        if folder not in sys.path:
            sys.path.insert(0, folder)


ensure_sibling_sources()
