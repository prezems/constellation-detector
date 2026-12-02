"""Nazwa konta, hasło i identyfikatory losowe.

Hasło nie jest zapisywane, zwracane ani dopisywane do dziennika.
W bazie zostaje tylko skrót bcrypt. Porównanie skrótu jest porównaniem
bcrypt, a nie porównaniem napisów skrótu w Pythonie.
"""

from __future__ import annotations

import uuid

import bcrypt

from app.constants import PASSWORD_MAX_BYTES, PASSWORD_MIN_CHARS


def name_is_valid(name: str) -> bool:
    """Mówi, czy nazwa może być identyfikatorem konta.

    Długość liczy znaki, nie bajty, i mieści się w przedziale od 3 do 32.
    Znak może być literą, także polską, cyfrą albo kreską. Kreska nie może
    stać na początku, na końcu ani obok drugiej kreski. Spacja, znak
    podkreślenia i kropka nie wchodzą. Napis z białym znakiem na brzegu
    też nie wchodzi, bo nie jest obcinany po cichu.
    """

    if not isinstance(name, str):
        return False
    if name != name.strip():
        return False
    if not 3 <= len(name) <= 32:
        return False
    if name.startswith("-") or name.endswith("-") or "--" in name:
        return False
    for character in name:
        if character == "-":
            continue
        if character.isalpha() or character.isdigit():
            continue
        return False
    return True


def normalize_name(name: str) -> str:
    """Zwraca postać nazwy używaną do unikalności i do porównania z hasłem.

    `casefold` składa wielkie i małe litery, także poza alfabetem łacińskim.
    Nie usuwa kresek i nie zmienia kolejności znaków.
    """

    return name.casefold()


def password_is_valid(password: str, name: str) -> bool:
    """Mówi, czy hasło wolno zapisać przy tej nazwie.

    Hasło ma co najmniej 10 znaków i co najwyżej 72 bajty UTF-8, bo tyle
    przyjmuje bcrypt. Hasło równe nazwie po zignorowaniu wielkości liter
    jest odrzucane. Puste i nie-napisowe wartości też są odrzucane.
    """

    if not isinstance(password, str) or not isinstance(name, str):
        return False
    if len(password) < PASSWORD_MIN_CHARS:
        return False
    if len(password.encode("utf-8")) > PASSWORD_MAX_BYTES:
        return False
    if password.casefold() == name.casefold():
        return False
    return True


def hash_password(password: str) -> str:
    """Liczy skrót bcrypt i zwraca go jako tekst ASCII.

    Sól jest losowana przy każdym wywołaniu, więc dwa takie same hasła
    nie dają tego samego zapisu. Funkcja nie zapisuje hasła w dzienniku.
    """

    raw = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())
    return raw.decode("ascii")


def password_matches(password: str, password_hash: str) -> bool:
    """Zwraca prawdę, gdy hasło pasuje do zapisanego skrótu.

    Fałsz wraca także wtedy, gdy zapis w bazie nie jest skrótem bcrypt.
    Wtedy logowanie jest odmową, a nie wyjątkiem pokazywanym uczniowi.
    """

    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("ascii"))
    except (ValueError, TypeError):
        return False


def new_id() -> uuid.UUID:
    """Zwraca nowy identyfikator UUID wersji 4.

    Wersja 4 jest identyfikatorem losowym. Nie jest liczbą porządkową
    zadania i nie zawiera nazwy konta.
    """

    return uuid.uuid4()


def is_uuid4(text: str) -> bool:
    """Mówi, czy tekst jest identyfikatorem UUID wersji 4.

    Inna wersja UUID, pusty tekst i zwykły napis dają fałsz. Funkcja nie
    rzuca wyjątku przy złym tekście.
    """

    try:
        value = uuid.UUID(text)
    except (ValueError, AttributeError, TypeError):
        return False
    return value.version == 4
