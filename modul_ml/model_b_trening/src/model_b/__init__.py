"""Model B: sieć grafowa, strata, sklejanie etykiet i pętla ucząca.

Publiczne wejście przebiegu to `train` na pliku `konfiguracja_treningu.json`.
Sam obiekt `ModelB` da się zbudować bez kadrów.
"""

from model_b.konfiguracja import load_training_config
from model_b.loader import figure_ids_from_catalog, join_texts, load_directory, load_pair
from model_b.petla import TrainResult, load_checkpoint, run_epoch, train
from model_b.siec import FIGURE_COUNT, WIDTH, ModelB

__all__ = [
    "FIGURE_COUNT",
    "WIDTH",
    "ModelB",
    "TrainResult",
    "figure_ids_from_catalog",
    "join_texts",
    "load_checkpoint",
    "load_directory",
    "load_pair",
    "load_training_config",
    "run_epoch",
    "train",
    "__version__",
]

__version__ = "3"
