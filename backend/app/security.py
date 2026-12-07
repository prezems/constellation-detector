"""Nazwa konta, hasło i identyfikatory losowe.

Hasło nie jest zapisywane, zwracane ani dopisywane do dziennika.
W bazie zostaje tylko skrót bcrypt. Porównanie skrótu jest porównaniem
bcrypt, a nie porównaniem napisów skrótu w Pythonie.
"""

from __future__ import annotations

import uuid


def new_id() -> uuid.UUID:
    """Zwraca nowy identyfikator UUID wersji 4.

    Wersja 4 jest identyfikatorem losowym. Nie jest liczbą porządkową
    zadania i nie zawiera nazwy konta.
    """

    return uuid.uuid4()
