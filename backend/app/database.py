"""Połączenie z bazą i tworzenie tabel.

Produkcyjny adres jest adresem PostgreSQL. Test podstawia SQLite i woła
`reset_engine` po zmianie adresu, bo silnik jest pamiętany w procesie.
"""

from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.models import Base
from app.settings import settings

_ENGINE: Engine | None = None
_FACTORY: sessionmaker[Session] | None = None


def _enable_sqlite_foreign_keys(connection, _record) -> None:
    """Włącza klucze obce w SQLite. PostgreSQL ma je włączone bez tej komendy.

    SQLite domyślnie nie egzekwuje `REFERENCES`. Bez tej komendy test
    skasowałby konto i zostawił sesję. Połączenie produkcyjne nie wchodzi tutaj.
    """

    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def engine() -> Engine:
    """Zwraca silnik SQLAlchemy, tworząc go przy pierwszym użyciu.

    Dla SQLite wyłącza sprawdzenie wątku, bo serwer żądań i test
    mogą korzystać z połączenia poza wątkiem, który je otworzył.
    Dla PostgreSQL włącza `pool_pre_ping`, żeby połączenie zerwane
    przez restart bazy nie zostało oddane kolejnemu żądaniu jako żywe.
    """

    global _ENGINE
    if _ENGINE is None:
        url = settings().database_url
        arguments: dict = {}
        if url.startswith("sqlite"):
            arguments["connect_args"] = {"check_same_thread": False}
        _ENGINE = create_engine(url, future=True, pool_pre_ping=True, **arguments)
        if _ENGINE.dialect.name == "sqlite":
            event.listen(_ENGINE, "connect", _enable_sqlite_foreign_keys)
    return _ENGINE


def session_factory() -> sessionmaker[Session]:
    """Zwraca fabrykę sesji związaną z bieżącym silnikiem.

    `expire_on_commit` jest wyłączone, żeby obiekt konta dało się czytać
    po zatwierdzeniu transakcji, już w warstwie odpowiedzi HTTP.
    """

    global _FACTORY
    if _FACTORY is None:
        _FACTORY = sessionmaker(bind=engine(), expire_on_commit=False, future=True)
    return _FACTORY


def create_tables() -> None:
    """Tworzy brakujące tabele i usuwa kolumnę potwierdzenia pierwszego zdjęcia.

    Katalog plików powstaje przy tej samej okazji, bo pierwsze zdjęcie
    nie powinno kończyć się brakiem katalogu na dysku. `create_all` nie
    kasuje kolumn. Starsza baza ma `first_photo_confirmed`, a zapis konta
    tej wersji tej kolumny nie podaje, więc zostawienie jej zablokowałoby
    rejestrację.
    """

    settings().files_dir.mkdir(parents=True, exist_ok=True)
    create_tables_engine = engine()
    Base.metadata.create_all(create_tables_engine)


def db_session() -> Iterator[Session]:
    """Oddaje sesję jednemu żądaniu i zamyka ją po odpowiedzi.

    Zatwierdzenie albo wycofanie robi usługa, która zmienia wiersze.
    Zamknięcie bez zatwierdzenia wycofuje transakcję, która jeszcze trwa.
    """

    db = session_factory()()
    try:
        yield db
    finally:
        db.close()
