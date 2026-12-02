"""Wspólne przygotowanie testów API na pliku SQLite.

Wątek kolejki jest wyłączony. Test sam woła `process_task`, więc wynik
nie zależy od czasu sieci. Hasło testowe nie jest wypisywane.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch) -> TestClient:
    """Oddaje klienta HTTP z czystą bazą i pustym katalogiem plików.

    Środowisko jest ustawiane przed utworzeniem silnika. Po teście silnik
    jest zamykany, żeby następny test nie został przy starym pliku SQLite.
    """

    database_file = tmp_path / "test.db"
    monkeypatch.setenv("DATABASE_URL", "sqlite:///" + database_file.as_posix())
    monkeypatch.setenv("PLIKI_KATALOG", str(tmp_path / "pliki"))
    monkeypatch.setenv("CD_WORKER", "0")
    from app.database import reset_engine
    from app.settings import reset_settings

    reset_settings()
    reset_engine()
    from app.catalog import reset_catalog
    from app.main import app

    reset_catalog()
    with TestClient(app) as test_client:
        yield test_client
    reset_engine()
    reset_settings()
    reset_catalog()
