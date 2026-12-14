"""Połączenie z bazą i tworzenie tabel."""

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
    """Włącza klucze obce w SQLite."""

    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def engine() -> Engine:
    """Zwraca silnik SQLAlchemy, tworząc go przy pierwszym użyciu."""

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
    """Zwraca fabrykę sesji związaną z bieżącym silnikiem."""

    global _FACTORY
    if _FACTORY is None:
        _FACTORY = sessionmaker(bind=engine(), expire_on_commit=False, future=True)
    return _FACTORY


def create_tables() -> None:
    """Tworzy brakujące tabele i usuwa kolumnę potwierdzenia pierwszego zdjęcia."""

    settings().files_dir.mkdir(parents=True, exist_ok=True)
    create_tables_engine = engine()
    Base.metadata.create_all(create_tables_engine)


def db_session() -> Iterator[Session]:
    """Oddaje sesję jednemu żądaniu i zamyka ją po odpowiedzi."""

    db = session_factory()()
    try:
        yield db
    finally:
        db.close()
