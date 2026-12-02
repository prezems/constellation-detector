"""Moduł rozpoznawania figur nieba wołany przez backend.

Jedyna funkcja dla reszty narzędzia to `rozpoznaj_zdjecie`. Dostaje
całą treść pliku zdjęcia w pamięci i zwraca kadr po obrocie oraz opis
figur do narysowania. Nie prowadzi kont, nie trzyma kolejki zadań
i nie porównuje przypuszczenia ucznia.
"""

from modul_ml.przebieg import rozpoznaj_zdjecie
from modul_ml.kontrakt import (
    FiguraNakladki,
    OdcinekNakladki,
    PunktNakladki,
    WynikRozpoznania,
)

__all__ = [
    "FiguraNakladki",
    "OdcinekNakladki",
    "PunktNakladki",
    "WynikRozpoznania",
    "rozpoznaj_zdjecie",
]
