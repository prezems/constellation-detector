"""Rozpoznawanie: listy kandydatów modelu B z grafu po triangulacji."""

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
