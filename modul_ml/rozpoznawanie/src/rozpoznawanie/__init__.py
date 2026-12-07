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
    FiguraNakladki,
    FigureList,
    PoolResult,
    PunktNakladki,
    recognize,
    trzy_figury,
)

__all__ = [
    "CandidatePoint",
    "FiguraNakladki",
    "FigureList",
    "FrozenRules",
    "GraphRecord",
    "PoolResult",
    "PunktNakladki",
    "load_rules",
    "read_graph",
    "recognize",
    "rules_from_description",
    "trzy_figury",
    "__version__",
]

__version__ = "1"
