"""Bajty zdjęcia na dysku i wycięcie lokalizacji z pliku.

Ścieżka w bazie ma trzy segmenty: `users`, identyfikator konta i cel
`zdjecie`, a na końcu nazwę nadaną przez serwer. Ta ścieżka nie jest
adresem, który składa przeglądarka. Katalog fizyczny dokleja serwer
z ustawień.

Z JPEG schodzi blok GPS oraz notatka producenta, w której bywa kierunek
i przyspieszenie. Zostają orientacja i ogniskowa, bo bez nich moduł
rozpoznawania nie złoży figury. PNG jest odmową `UNSUPPORTED_FORMAT`:
ponowny zapis tego kontenera gubi metadane, których moduł potrzebuje.
"""

from __future__ import annotations

import io
import uuid
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from PIL.Image import DecompressionBombError

from app.constants import FILE_PURPOSE, MAX_EDGE_PX
from app.errors import ServiceError
from app.messages import sentence
from app.settings import settings

Image.MAX_IMAGE_PIXELS = MAX_EDGE_PX * MAX_EDGE_PX


def reject(status: int, code: str) -> ServiceError:
    """Składa odmowę z kodu i zdania ze słownika. Trasa nie dopisuje szczegółów."""

    return ServiceError(status, code, sentence(code))


def detect_format(data: bytes) -> str:
    """Rozpoznaje JPEG po pierwszych bajtach pliku.

    Nie ufa nagłówkowi `Content-Type` z przeglądarki. Inny początek,
    w tym PNG i HEIC, daje odmowę `UNSUPPORTED_FORMAT` i nie tworzy zadania.
    """

    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    raise reject(400, "UNSUPPORTED_FORMAT")


def image_size(data: bytes) -> tuple[int, int]:
    """Czyta szerokość i wysokość z nagłówka obrazu, bez trzymania pikseli.

    Plik, którego nie da się otworzyć, dostaje `UNREADABLE_IMAGE`.
    Obraz o dłuższym boku powyżej limitu albo o zbyt wielu pikselach
    dostaje `FILE_TOO_LARGE`. Funkcja nie zapisuje pliku.
    """

    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    except DecompressionBombError as error:
        raise reject(400, "FILE_TOO_LARGE") from error
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise reject(400, "UNREADABLE_IMAGE") from error
    if max(width, height) > MAX_EDGE_PX:
        raise reject(400, "FILE_TOO_LARGE")
    if width < 1 or height < 1:
        raise reject(400, "UNREADABLE_IMAGE")
    return width, height


def logical_path(account_id: uuid.UUID, file_name: str) -> str:
    """Składa ścieżkę logiczną z identyfikatora konta i nazwy nadanej przez serwer.

    Nazwa pliku jest samym UUID z rozszerzeniem. Nie pochodzi od ucznia,
    więc nie ma w niej `..` ani separatora katalogu. Cel segmentu to `zdjecie`.
    """

    return f"users/{account_id}/{FILE_PURPOSE}/{file_name}"


def physical_path(logical: str) -> Path:
    """Dokleja katalog plików z ustawień do ścieżki logicznej.

    Odrzuca ścieżkę, która po rozwiązaniu wychodzi poza ten katalog.
    Taka ścieżka nie powstaje z `logical_path`, ale odczyt z bazy
    nie może stać się odczytem dowolnego pliku dysku.
    """

    root = settings().files_dir.resolve()
    target = (root / logical).resolve()
    if root != target and root not in target.parents:
        raise reject(404, "NOT_FOUND")
    return target


def write_bytes(logical: str, data: bytes) -> None:
    """Tworzy katalogi i zapisuje całą treść pliku pod ścieżką logiczną.

    Zapis jest jednym `write_bytes`. Nie dopisuje do istniejącego pliku.
    """

    target = physical_path(logical)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def read_bytes(logical: str) -> bytes:
    """Czyta plik spod ścieżki logicznej. Brak pliku jest odmową `NOT_FOUND`."""

    target = physical_path(logical)
    if not target.is_file():
        raise reject(404, "NOT_FOUND")
    return target.read_bytes()


def delete_bytes(logical: str) -> None:
    """Usuwa plik, jeśli jest. Brak pliku nie jest błędem.

    Puste katalogi konta zostają. Nie zawierają już zdjęcia.
    """

    target = physical_path(logical)
    if target.is_file():
        target.unlink()
