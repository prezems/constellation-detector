"""Dopisuje katalogi źródeł sąsiednich serwisów do ścieżki importu."""

import sys
from pathlib import Path


def repo_root() -> Path:
    """Zwraca korzeń repozytorium, licząc katalogi w górę od tego pliku."""

    return Path(__file__).resolve().parents[4]


def ensure_sources() -> None:
    """Dodaje źródła treningu i triangulacji, gdy jeszcze ich nie ma."""

    root = repo_root()
    for relative in (
        ("modul_ml", "model_b_trening", "src"),
        ("modul_ml", "triangulacja", "src"),
    ):
        folder = str(root.joinpath(*relative))
        if folder not in sys.path:
            sys.path.insert(0, folder)


def default_weights_path() -> Path:
    """Zwraca plik wag epoki wybranej przy treningu."""

    return repo_root() / "modul_ml" / "model_b_trening" / "wyniki" / "wagi.pt"


def default_catalog_path() -> Path:
    """Zwraca katalog kresek zachodnich, z którego pochodzi kolejność 88 figur."""

    return repo_root() / "dane" / "figury_western.json"


ensure_sources()
