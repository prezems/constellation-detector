"""Czas zapisywany w bazie i oddawany w JSON."""

from __future__ import annotations

from datetime import datetime, timezone


def now() -> datetime:
    """Zwraca bieżący czas uniwersalny z informacją o strefie."""

    return datetime.now(timezone.utc)


def as_aware(value: datetime) -> datetime:
    """Dopina strefę uniwersalną, gdy w bazie został czas bez strefy."""

    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def time_json(value: datetime) -> str:
    """Zamienia czas na tekst ISO 8601 z przesunięciem strefy"""

    return as_aware(value).isoformat()
