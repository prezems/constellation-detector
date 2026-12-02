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
    """Wartości, bez których proces nie wie, gdzie pisać i skąd czytać.

    `database_url` jest adresem SQLAlchemy. W kompozycji wskazuje PostgreSQL
    w sieci kontenerów. W teście wskazuje plik SQLite.

    `files_dir` jest katalogiem na dysku, pod którym leżą bajty zdjęć.
    W bazie nie ma tych bajtów, jest tylko ścieżka logiczna.

    `worker_enabled` mówi, czy przy starcie rusza wątek kolejki.
    Testy ustawiają fałsz i wołają przetwarzanie same, żeby wynik nie
    zależał od wyścigu z wątkiem.

    `host_port` jest portem opublikowanym na komputerze operatora.
    Proces w kontenerze nie widzi adresu karty sieciowej hosta, więc sam
    port służy tylko do zdania w dzienniku. Adresy do wpisania w telefonie
    wypisuje skrypt uruchomienia.

    `root` jest katalogiem, w którym leżą `modul_ml` i `dane`.
    """

    database_url: str
    files_dir: Path
    worker_enabled: bool
    host_port: int
    root: Path

    @property
    def figures_path(self) -> Path:
        """Zwraca plik 88 figur zachodnich używany też przez moduł rozpoznawania."""

        return self.root / "dane" / "figury_western.json"

    @property
    def tutorials_path(self) -> Path:
        """Zwraca plik kroków samouczka. Jest w tym pakiecie, nie w katalogu kresek."""

        return Path(__file__).resolve().parent / "tutorials.json"


_SETTINGS: Settings | None = None


def repository_root() -> Path:
    """Zwraca katalog nadrzędny wobec `backend` i `modul_ml`.

    Ten plik leży w `backend/app`. Dwa katalogi w górę są korzeniem,
    o ile obok `backend` leży `modul_ml`. Gdy układ jest inny, szuka
    w górę pierwszego katalogu, który zawiera `modul_ml`.
    """

    here = Path(__file__).resolve()
    candidate = here.parents[2]
    if (candidate / "modul_ml").is_dir():
        return candidate
    for folder in here.parents:
        if (folder / "modul_ml").is_dir():
            return folder
    return candidate


def load_settings() -> Settings:
    """Czyta środowisko i składa ustawienia. Nie otwiera bazy ani plików danych.

    Brak `DATABASE_URL` daje SQLite w katalogu plików, żeby dało się
    uruchomić proces bez kompozycji. Kompozycja zawsze ustawia adres
    PostgreSQL. `CD_WORKER=0` wyłącza wątek kolejki.
    """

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
    """Zwraca ustawienia wczytane przy pierwszym użyciu w tym procesie.

    Kolejne wywołania dostają ten sam obiekt. Test, który zmienia
    środowisko, woła najpierw `reset_settings`.
    """

    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = load_settings()
    return _SETTINGS


def reset_settings() -> None:
    """Kasuje zapamiętane ustawienia, żeby następne czytanie zobaczyło nowe środowisko."""

    global _SETTINGS
    _SETTINGS = None
