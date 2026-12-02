"""Generator kadrów syntetycznych w formacie wyjścia Modelu A.

Z katalogu HYG i z łamanych western składa kadry: środek nieba, szerokość
pola, gwiazdy widoczne z Ziemi i ich piksele. Zapisuje plik punktów, jaki
oddaje detektor, oraz drugi plik z etykietami figur. Nie trenuje sieci
i nie liczy nakładki.

Opis decyzji jest w `dokumentacja.md` obok tego pakietu.
"""

__all__ = ["__version__"]

__version__ = "1"
