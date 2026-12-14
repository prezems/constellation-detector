"""Ścieżki i adres bazy czytane przy starcie procesu.

Korzeń repozytorium jest liczony od położenia tego pliku, nie od katalogu,
z którego uruchomiono polecenie. Dzięki temu katalog kresek i moduł
rozpoznawania są znajdowane tak samo w teście, w kontenerze i na hoście.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Wartości, bez których proces nie wie, gdzie pisać i skąd czytać."""

    database_url: str
    files_dir: Path
    worker_enabled: bool
    host_port: int
    root: Path


_SETTINGS: Settings | None = None


def repository_root() -> Path:
    """Zwraca katalog nadrzędny wobec `backend` i `modul_ml`."""

    here = Path(__file__).resolve()
    candidate = here.parents[2]
    if (candidate / "modul_ml").is_dir():
        return candidate
    for folder in here.parents:
        if (folder / "modul_ml").is_dir():
            return folder
    return candidate


def load_settings() -> Settings:
    """Czyta środowisko i składa ustawienia."""

    root = repository_root()
    files_dir = Path(os.environ.get("PLIKI_KATALOG", str(root / "backend" / "pliki")))
    url = os.environ.get("DATABASE_URL")
    if not url:
        url = "sqlite:///" + (files_dir / "aplikacja.db").as_posix()
    worker_enabled = os.environ.get("CD_WORKER", "1").strip() not in {"0", "false", "nie"}
    host_port = int(os.environ.get("PORT_HOSTA", "8080"))
    return Settings(
        database_url=url,
        files_dir=files_dir,
        worker_enabled=worker_enabled,
        host_port=host_port,
        root=root,
    )


def settings() -> Settings:
    """Zwraca ustawienia wczytane przy pierwszym użyciu w tym procesie."""

    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = load_settings()
    return _SETTINGS
