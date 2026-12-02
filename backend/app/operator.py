"""Lokalne ustawienie hasła. Nie jest trasą HTTP i nie przyjmuje połączenia z sieci.

Operator uruchamia je na komputerze, na którym działa serwis:

    python -m app.operator ustaw-haslo --nazwa NAZWA --haslo HASLO

Polecenie czyta bazę z `DATABASE_URL` tak samo jak serwer. Wypisuje tylko
zdanie o skutku. Nie wypisuje hasła. Nazwy argumentów są po polsku, bo
operator czyta je w tym samym języku co resztę instrukcji.
"""

from __future__ import annotations

import argparse
import sys

from app.database import create_tables, session_factory
from app.errors import ServiceError
from app.sessions import set_password_as_operator


def set_password(name: str, password: str) -> None:
    """Zapisuje nowy skrót hasła wskazanego konta.

    Konto musi już istnieć. Hasło przechodzi tę samą kontrolę co przy
    rejestracji. Po zapisie stare hasło nie otwiera sesji, nowe otwiera.
    """

    create_tables()
    db = session_factory()()
    try:
        set_password_as_operator(db, name, password)
    finally:
        db.close()


def main(arguments: list[str] | None = None) -> int:
    """Czyta argumenty polecenia i ustawia hasło. Zwraca 0 przy sukcesie, 1 przy odmowie.

    Jedyna komenda to `ustaw-haslo`. Inna komenda kończy się kodem 1 i zdaniem
    o sposobie użycia, bez łączenia z bazą.
    """

    parser = argparse.ArgumentParser(prog="app.operator")
    subcommands = parser.add_subparsers(dest="command", required=True)
    command = subcommands.add_parser("ustaw-haslo")
    command.add_argument("--nazwa", required=True)
    command.add_argument("--haslo", required=True)
    options = parser.parse_args(arguments)
    if options.command != "ustaw-haslo":
        print("Dostępne polecenie: ustaw-haslo --nazwa NAZWA --haslo HASLO")
        return 1
    try:
        set_password(options.nazwa, options.haslo)
    except ServiceError as error:
        print(error.message)
        return 1
    print("Hasło zostało ustawione.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
