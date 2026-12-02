"""Wspólne katalogi testów. HYG czyta się raz na sesję."""

from pathlib import Path

import pytest

from generator_syntetyczny.catalog import default_figures_path, load_figures, load_visible_stars, repo_root


@pytest.fixture(scope="session")
def catalogs():
    """Prawdziwe HYG i katalog western z katalogu `dane` repozytorium."""

    root = repo_root()
    hyg = root / "dane" / "hyg_v42.csv"
    figures_path = default_figures_path()
    assert hyg.is_file(), hyg
    assert figures_path.is_file(), figures_path
    stars = load_visible_stars(hyg)
    figures = load_figures(figures_path)
    return stars, figures


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    """Pusty katalog na pliki jednego testu."""

    return tmp_path
