"""Model A jako biblioteka: z pliku zdjęcia robi listę punktów gwiazd.

Publiczne wejście to `analyze`. Zwraca punkty `(x, y, flux)` po przygotowaniu
kadru. Opis działania jest w `dokumentacja.md` obok tego pakietu.
Miejsca oznaczone `SPOZA` biorą wzór ze specyfikacji, z procedury modelu
albo ze wcześniejszego prototypu detektora. Reszta jest zapisana tutaj.
"""

from model_a.analyze import analyze, analyze_frame
from model_a.config import Config
from model_a.preprocess.load import load_image, preview_jpeg
from model_a.text import to_text
from model_a.types import (
    CameraMatrix,
    InputImage,
    ModelAResult,
    SourceError,
    StarPoint,
)

__all__ = [
    "CameraMatrix",
    "Config",
    "InputImage",
    "ModelAResult",
    "SourceError",
    "StarPoint",
    "analyze",
    "analyze_frame",
    "load_image",
    "preview_jpeg",
    "to_text",
]
