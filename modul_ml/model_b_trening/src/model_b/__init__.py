"""Model B: sieć grafowa, strata, sklejanie etykiet i pętla ucząca.

Publiczne wejście przebiegu to `train` na pliku `konfiguracja_treningu.json`.
Sam obiekt `ModelB` da się zbudować bez kadrów. Wagi z takiego obiektu
nie są odbiorem, dopóki pętla nie zapisze obok nich pomiaru skoków,
liczebności, wybranej epoki, długości list i progu obecności.

Opis decyzji, wzorów i tego, czego pętla nie liczy, jest w `dokumentacja.md`.
"""

from model_b.konfiguracja import load_training_config, require_measurement, require_training_set
from model_b.loader import figure_ids_from_catalog, join_texts, load_directory, load_pair
from model_b.petla import TrainResult, load_checkpoint, run_epoch, train
from model_b.podzial import (
    epoch_frames,
    is_epoch_selection,
    is_threshold_frame,
    is_weight_training,
    threshold_frames,
    training_frames,
)
from model_b.pula import EPOCH_LIST_LENGTH, choose_epoch, choose_presence_threshold, triple_pool
from model_b.siec import FIGURE_COUNT, WIDTH, ModelB
from model_b.strata import positive_weights

__all__ = [
    "EPOCH_LIST_LENGTH",
    "FIGURE_COUNT",
    "WIDTH",
    "ModelB",
    "TrainResult",
    "choose_epoch",
    "choose_presence_threshold",
    "epoch_frames",
    "figure_ids_from_catalog",
    "is_epoch_selection",
    "is_threshold_frame",
    "is_weight_training",
    "join_texts",
    "load_checkpoint",
    "load_directory",
    "load_pair",
    "load_training_config",
    "positive_weights",
    "require_measurement",
    "require_training_set",
    "run_epoch",
    "threshold_frames",
    "train",
    "training_frames",
    "triple_pool",
    "__version__",
]

__version__ = "3"
