"""Dopasowanie kadru: jedna rotacja i nakładka, także dla krótkiej figury.

Publiczne wejście to `match_frame` na tekście detekcji `model_a 1` i
tekście list `model_b_pula 1` oraz `render_overlay` dla pliku `nakladka 1`.
Moduł nie uruchamia sieci i nie czyta pikseli zdjęcia.
"""

from dopasowanie_kadru.dopasowanie import Overlay, OverlayFigure, OverlayPoint, match_frame
from dopasowanie_kadru.katalog import Catalog, Figure, Star, load_catalog
from dopasowanie_kadru.odczyt import Detection, Frame, Pool, read_frame, read_pool
from dopasowanie_kadru.sciezki import default_figures_path, default_star_catalog_path
from dopasowanie_kadru.zapis import OVERLAY_FORMAT, render_overlay

__all__ = [
    "OVERLAY_FORMAT",
    "Catalog",
    "Detection",
    "Figure",
    "Frame",
    "Overlay",
    "OverlayFigure",
    "OverlayPoint",
    "Pool",
    "Star",
    "default_figures_path",
    "default_star_catalog_path",
    "load_catalog",
    "match_frame",
    "read_frame",
    "read_pool",
    "render_overlay",
    "__version__",
]

__version__ = "1"
