"""Dopisuje katalogi źródeł modułu do ścieżki importu.

Ścieżka jest liczona od położenia tego pliku, nie od katalogu, z którego
ktoś uruchomił polecenie. Dzięki temu backend może zaimportować
`rozpoznaj_zdjecie` bez ustawiania katalogu roboczego na któryś z
pakietów wewnętrznych.
"""

import sys
from pathlib import Path


def katalog_modulu() -> Path:
    """Zwraca katalog `modul_ml`, w którym leży ten plik.

    Sąsiadami są detekcja, triangulacja, trening sieci, listy kandydatów,
    geometria i rysunek nakładki. Korzeń repozytorium jest katalogiem
    nadrzędnym i tam leżą katalogi gwiazd w folderze `dane`.
    """

    return Path(__file__).resolve().parent


def dolacz_zrodla() -> None:
    """Dopisuje źródła detekcji, grafu, sieci, list, geometrii i rysunku.

    Wstawienie jest idempotentne. Drugie wywołanie nie dubluje wpisów
    i nie przestawia już ustawionej ścieżki na początek. Katalog rysunku
    wchodzi na ścieżkę, bo funkcje nakładki importuje się jako `rysunek`,
    a nie jako zagnieżdżony pakiet.
    """

    root = katalog_modulu()
    folders = (
        root / "model_a" / "src",
        root / "triangulacja" / "src",
        root / "model_b_trening" / "src",
        root / "rozpoznawanie" / "src",
        root / "dopasowanie_kadru" / "src",
        root / "nakladka",
    )
    for folder in folders:
        text = str(folder)
        if text not in sys.path:
            sys.path.insert(0, text)
