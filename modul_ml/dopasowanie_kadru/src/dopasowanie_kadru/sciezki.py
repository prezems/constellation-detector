"""Ścieżki do katalogu figur i do katalogu gwiazd.

Liczone są od położenia tego pliku, nie od katalogu, z którego ktoś
uruchomił polecenie. Dzięki temu ten sam plik danych jest znajdowany
przy poleceniu i przy testach.
"""

from pathlib import Path


def repo_root() -> Path:
    """Zwraca korzeń repozytorium, w którym leżą katalogi `dane` i `serwisy`.

    Ten plik leży w `modul_ml/dopasowanie_kadru/src/dopasowanie_kadru`.
    Cztery katalogi w górę wychodzą z pakietu, ze źródeł, z katalogu
    serwisu i z `modul_ml`. Piąty katalog w górę, `parents[4]`, jest
    korzeniem repozytorium, w którym leżą `dane`.
    """

    return Path(__file__).resolve().parents[4]


def default_figures_path() -> Path:
    """Zwraca plik łamanych figur zachodnich."""

    return repo_root() / "dane" / "figury_western.json"


def default_star_catalog_path() -> Path:
    """Zwraca plik katalogu gwiazd z godzinami rektascensji i wielkością widomą."""

    return repo_root() / "dane" / "hyg_v42.csv"
