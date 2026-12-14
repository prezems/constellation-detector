"""Dopisuje katalogi `src` sąsiednich serwisów do `sys.path`."""

import sys
from pathlib import Path


def ensure_sibling_sources() -> None:
    """Dodaje `src` generatora i triangulacji, gdy jeszcze ich nie ma."""

    repo = Path(__file__).resolve().parents[4]
    for name in ("generator_syntetyczny", "triangulacja"):
        folder = str(repo / "modul_ml" / name / "src")
        if folder not in sys.path:
            sys.path.insert(0, folder)


ensure_sibling_sources()
