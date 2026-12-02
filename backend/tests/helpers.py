"""Pomocnicze zdjęcia, konta i wynik podstawiany zamiast sieci.

Pola wyniku mają polskie nazwy, bo takie zwraca `modul_ml`. To kontrakt
tamtego modułu, a nie nazwy zmiennych tej aplikacji.
"""

from __future__ import annotations

import io
import uuid

from fastapi.testclient import TestClient
from PIL import Image


def jpeg_bytes(width: int = 64, height: int = 40) -> bytes:
    """Tworzy mały JPEG w pamięci. Nie zawiera bloku GPS."""

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (8, 10, 16)).save(buffer, format="JPEG")
    return buffer.getvalue()


def register_and_login(client: TestClient, name: str = "Ala", password: str = "haslo-testowe") -> None:
    """Zakłada konto i otwiera sesję w kliencie testowym."""

    created = client.post(
        "/cd/v1/konta",
        json={"nazwa": name, "haslo": password, "potwierdzenie_celu": True},
    )
    assert created.status_code == 201, created.text
    logged = client.post("/cd/v1/sesje", json={"nazwa": name, "haslo": password})
    assert logged.status_code == 201, logged.text


def upload(client: TestClient, data: bytes, name: str = "niebo.jpg") -> str:
    """Wysyła zdjęcie z korelacją. Zwraca identyfikator zadania."""

    response = client.post(
        "/cd/v1/zadania",
        files={"obraz": (name, data, "image/jpeg")},
        headers={"X-Korelacja": str(uuid.uuid4())},
    )
    assert response.status_code == 201, response.text
    return response.json()["zadanie_id"]


class Point:
    """Punkt o polach, których oczekuje zapis wyniku od modułu rozpoznawania."""

    def __init__(self, x, y, hip, inferred, index):
        self.x = x
        self.y = y
        self.hip = hip
        self.wnioskowany = inferred
        self.indeks = index


class Segment:
    """Odcinek o polach modułu rozpoznawania."""

    def __init__(self, index_a, index_b, dashed):
        self.indeks_a = index_a
        self.indeks_b = index_b
        self.przerywany = dashed


class Figure:
    """Figura o polach modułu rozpoznawania."""

    def __init__(self, identifier, name, points, segments):
        self.identyfikator = identifier
        self.nazwa = name
        self.punkty = tuple(points)
        self.odcinki = tuple(segments)


class Recognition:
    """Wynik podstawiany zamiast `rozpoznaj_zdjecie`."""

    def __init__(self, frame, figures=(), empty=False, code=None, width=64, height=40):
        self.kadr_jpeg = frame
        self.figury = tuple(figures)
        self.nakladka_pusta = empty
        self.kod = code
        self.szerokosc = width
        self.wysokosc = height


def orion_result(frame: bytes) -> Recognition:
    """Wynik z jedną figurą Oriona: punkt zmierzony i punkt wnioskowany."""

    return Recognition(
        frame,
        figures=[
            Figure(
                "CON western Ori",
                "Orion",
                [Point(10.0, 12.0, 27989, False, 0), Point(30.0, 20.0, 1, True, None)],
                [Segment(0, 1, True)],
            )
        ],
    )


def run_task(monkeypatch, task_id: str, result: Recognition) -> None:
    """Przenosi zadanie do toku i zapisuje podany wynik bez wołania sieci."""

    from app.database import session_factory
    from app.worker import claim_task, process_task

    monkeypatch.setattr("app.worker.recognize_bytes", lambda _data: result)
    db = session_factory()()
    try:
        claimed = claim_task(db)
    finally:
        db.close()
    assert str(claimed) == task_id
    process_task(claimed)
