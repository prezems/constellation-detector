from __future__ import annotations

import uuid


def new_id() -> uuid.UUID:
    """Zwraca nowy identyfikator UUID."""

    return uuid.uuid4()
