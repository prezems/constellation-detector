"""Czas zapisywany w bazie i oddawany w JSON.

Wszystkie znaczniki są w czasie uniwersalnym z oznaczeniem strefy.
SQLite bywa zwracał czas bez strefy. Funkcja odczytu dopina strefę
uniwersalną, zamiast traktować taki czas jak czas lokalny komputera.
"""

from __future__ import annotations

from datetime import datetime, timezone


def now() -> datetime:
    """Zwraca bieżący czas uniwersalny z informacją o strefie."""

    return datetime.now(timezone.utc)


def as_aware(value: datetime) -> datetime:
    """Dopina strefę uniwersalną, gdy w bazie został czas bez strefy.

    Czas, który już ma strefę, jest zwracany bez przesuwania wskazówki.
    Nie zamienia godziny lokalnej na uniwersalną, bo ta aplikacja nie
    zapisuje czasu lokalnego.
    """

    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def time_json(value: datetime) -> str:
    """Zamienia czas na tekst ISO 8601 z przesunięciem strefy.

    Przeglądarka dostaje na przykład `2026-11-11T20:15:00+00:00`.
    Tekst nie jest znacznikiem lokalnym bez strefy.
    """

    return as_aware(value).isoformat()
