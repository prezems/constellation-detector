"""Rozpoznawanie: listy kandydatów modelu B z grafu po triangulacji.

Publiczne wejście to `recognize` na tekście kontraktu `model_b_graf 1`
oraz `render_pool`, gdy listy mają wylądować w pliku `model_b_pula 1`.
Wagi domyślnie biorą się z `load_rules`. Moduł nie liczy triangulacji,
nie liczy obrotu i nie nadaje numeru katalogowego gwiazdy.

Opis przebiegu, progów i podglądu jest w `dokumentacja.md` obok tego pakietu.
"""

import rozpoznawanie.sciezki  # noqa: F401
from rozpoznawanie.odczyt import GraphRecord, read_graph
from rozpoznawanie.wagi import FrozenRules, load_rules, rules_from_description
from rozpoznawanie.wniosek import (
    CandidatePoint,
    FigureList,
    PoolResult,
    recognize,
)
from rozpoznawanie.zapis import POOL_FORMAT, render_pool

__all__ = [
    "POOL_FORMAT",
    "CandidatePoint",
    "FigureList",
    "FrozenRules",
    "GraphRecord",
    "PoolResult",
    "load_rules",
    "read_graph",
    "recognize",
    "render_pool",
    "rules_from_description",
    "__version__",
]

__version__ = "1"
