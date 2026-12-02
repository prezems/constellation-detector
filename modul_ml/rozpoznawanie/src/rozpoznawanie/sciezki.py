"""Dopisuje katalogi źródeł sąsiednich serwisów do ścieżki importu.

Rozpoznawanie jest uruchamiane na kilka sposobów: przez `uruchom.py`,
przez `python -m rozpoznawanie` i przez testy, które widzą tylko
`serwisy/rozpoznawanie/src`. Sieć i odczyt wag leżą w pakiecie treningu.
Stałe nazw odmowy leżą w pakiecie triangulacji. Ścieżka jest liczona od
położenia tego pliku, nie od katalogu, z którego ktoś odpalił polecenie.

Wstawienie jest idempotentne. Drugi import nie dubluje wpisów i nie
przestawia już ustawionej ścieżki na początek, jeśli katalog tam jest.
"""

import sys
from pathlib import Path


def repo_root() -> Path:
    """Zwraca korzeń repozytorium, licząc katalogi w górę od tego pliku.

    Ten plik leży w `modul_ml/rozpoznawanie/src/rozpoznawanie`.
    `parents[4]` jest korzeniem, w którym leżą `dane` i `modul_ml`.
    Dzięki temu plik wag i katalog figur znajdują się niezależnie od tego,
    z którego katalogu uruchomiono polecenie.
    """

    return Path(__file__).resolve().parents[4]


def ensure_sources() -> None:
    """Dodaje źródła treningu i triangulacji, gdy jeszcze ich nie ma.

    Trening jest w `modul_ml/model_b_trening/src` i nadal nazywa się
    pakietem `model_b`. Triangulacja jest w `modul_ml/triangulacja/src`.
    Oba katalogi są sąsiadami tego serwisu, a nie sąsiadami katalogu roboczego.
    Stare pakiety w `serwisy/` nie wchodzą na ścieżkę, żeby import nie
    wziął wag ani grafu sprzed naprawy.
    """

    root = repo_root()
    for relative in (
        ("modul_ml", "model_b_trening", "src"),
        ("modul_ml", "triangulacja", "src"),
    ):
        folder = str(root.joinpath(*relative))
        if folder not in sys.path:
            sys.path.insert(0, folder)


def default_weights_path() -> Path:
    """Zwraca plik wag epoki wybranej przy treningu.

    To jest `wyniki/wagi.pt` w katalogu treningu. Ten plik niesie stan sieci
    oraz opis progów i długości list. Plik pojedynczej epoki ma sam stan
    sieci, jeszcze bez dopisanych progów, więc do list kandydatów nie służy.
    """

    return repo_root() / "modul_ml" / "model_b_trening" / "wyniki" / "wagi.pt"


def default_catalog_path() -> Path:
    """Zwraca katalog kresek zachodnich, z którego pochodzi kolejność 88 figur.

    Kolejność kluczy w tym pliku jest kolejnością wyjść sieci. Rozpoznawanie
    porównuje ją z kolejnością zapisaną przy wagach i odmawia startu, gdy
    te dwie listy się różnią.
    """

    return repo_root() / "dane" / "figury_western.json"


ensure_sources()
