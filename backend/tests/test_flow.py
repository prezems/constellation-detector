"""Droga konta, zdjęcia, przypuszczenia, odkrycia i quizu.

Sieć nie jest wołana. Wynik rozpoznania jest obiektem o polach modułu,
podstawionym w miejsce `recognize_bytes`.
"""

from __future__ import annotations

import io
import uuid

import piexif
from PIL import Image

from tests.helpers import jpeg_bytes, orion_result, register_and_login, run_task, upload


def test_registration_rejects_weak_password_and_duplicate_name(client):
    """Krótkie hasło i druga taka sama nazwa nie tworzą konta."""

    short = client.post(
        "/cd/v1/konta",
        json={"nazwa": "Ala", "haslo": "krotkie", "potwierdzenie_celu": True},
    )
    assert short.status_code == 400
    assert short.json()["kod"] == "HASLO_ZA_SLABE"
    assert "krotkie" not in short.text

    missing_text = client.post(
        "/cd/v1/konta",
        json={"nazwa": "Ala", "haslo": "haslo-testowe", "potwierdzenie_celu": False},
    )
    assert missing_text.status_code == 400
    assert missing_text.json()["kod"] == "POTWIERDZENIE_WYMAGANE"
    assert "zasadami" in missing_text.json()["komunikat"]

    register_and_login(client)
    again = client.post(
        "/cd/v1/konta",
        json={"nazwa": "ala", "haslo": "inne-haslo-12", "potwierdzenie_celu": True},
    )
    assert again.status_code == 409
    assert again.json()["kod"] == "IDENTIFIER_TAKEN"


def test_wrong_password_does_not_hint(client):
    """Złe hasło i nieznana nazwa dają to samo zdanie."""

    register_and_login(client)
    bad = client.post("/cd/v1/sesje", json={"nazwa": "Ala", "haslo": "zle-haslo-123"})
    missing = client.post("/cd/v1/sesje", json={"nazwa": "Nikt", "haslo": "zle-haslo-123"})
    assert bad.status_code == 401
    assert missing.status_code == 401
    assert bad.json() == missing.json()
    assert bad.json()["kod"] == "INVALID_CREDENTIALS"


def test_photo_requires_session_and_strips_gps(client, monkeypatch):
    """Bez sesji plik nie powstaje. Z sesją GPS schodzi, a ogniskowa zostaje."""

    frame = jpeg_bytes()
    refused = client.post(
        "/cd/v1/zadania",
        files={"obraz": ("a.jpg", frame, "image/jpeg")},
        headers={"X-Korelacja": str(uuid.uuid4())},
    )
    assert refused.status_code == 401

    register_and_login(client)
    gps = {
        piexif.GPSIFD.GPSLatitudeRef: b"N",
        piexif.GPSIFD.GPSLatitude: ((52, 1), (13, 1), (0, 1)),
    }
    exif = {
        "0th": {piexif.ImageIFD.Orientation: 1},
        "Exif": {piexif.ExifIFD.FocalLengthIn35mmFilm: 24},
        "GPS": gps,
        "1st": {},
        "thumbnail": None,
    }
    raw = io.BytesIO()
    Image.new("RGB", (32, 32), (1, 1, 1)).save(raw, format="JPEG", exif=piexif.dump(exif))
    task_id = upload(client, raw.getvalue())
    from app.database import session_factory
    from app.files import read_bytes
    from app.models import Task

    db = session_factory()()
    try:
        task = db.get(Task, uuid.UUID(task_id))
        assert task is not None
        assert task.state == "W_KOLEJCE"
        logical = task.logical_path
        stored = piexif.load(read_bytes(logical))
    finally:
        db.close()
    assert stored["GPS"] == {}
    assert stored["Exif"][piexif.ExifIFD.FocalLengthIn35mmFilm] == 24
    assert logical.startswith("users/")
    assert logical.count("/") == 3


def test_guess_before_overlay_and_discovery(client, monkeypatch):
    """Linie nie wychodzą przed przypuszczeniem. Odkryta zostaje tylko figura trafiona."""

    register_and_login(client)
    frame = jpeg_bytes()
    task_id = upload(client, frame)
    early = client.get(f"/cd/v1/zadania/{task_id}/nakladka")
    assert early.status_code == 409
    assert early.json()["kod"] == "NOT_READY"
    assert "odcinki" not in early.text

    run_task(monkeypatch, task_id, orion_result(frame))
    blocked = client.get(f"/cd/v1/zadania/{task_id}/nakladka")
    assert blocked.status_code == 409
    assert blocked.json()["kod"] == "GUESS_REQUIRED"
    assert "figury" not in blocked.json()

    saved = client.post(
        f"/cd/v1/zadania/{task_id}/przypuszczenie",
        json={"figury": ["CON western Ori"], "brak_rozpoznania": False},
    )
    assert saved.status_code == 200
    locked = client.post(
        f"/cd/v1/zadania/{task_id}/przypuszczenie",
        json={"figury": ["CON western Tau"], "brak_rozpoznania": False},
    )
    assert locked.status_code == 409
    assert locked.json()["kod"] == "GUESS_LOCKED"

    overlay = client.get(f"/cd/v1/zadania/{task_id}/nakladka")
    assert overlay.status_code == 200
    body = overlay.json()
    assert body["figury"][0]["nazwa"] == "Orion"
    assert body["figury"][0]["odcinki"][0]["przerywany"] is True
    assert "atrybucja" not in body

    glossary = client.get("/cd/v1/glosariusz")
    assert glossary.status_code == 200
    rows = glossary.json()["figury"]
    assert len(rows) == 88
    orion = next(row for row in rows if row["id"] == "CON western Ori")
    assert orion["odkryta"] is True
    assert len(orion["schemat"]["punkty"]) >= 2
    assert orion["schemat"]["punkty"][0].keys() == {"x", "y"}
    assert len(orion["schemat"]["odcinki"]) >= 1
    others = [row for row in rows if row["id"] != "CON western Ori"]
    assert all(row["odkryta"] is False for row in others)


def test_other_account_cannot_read_task(client, monkeypatch):
    """Cudze zadanie daje odmowę bez geometrii."""

    register_and_login(client, "Ala")
    frame = jpeg_bytes()
    task_id = upload(client, frame)
    run_task(monkeypatch, task_id, orion_result(frame))
    client.post(
        f"/cd/v1/zadania/{task_id}/przypuszczenie",
        json={"figury": [], "brak_rozpoznania": True},
    )
    logged_out = client.delete("/cd/v1/sesje/biezaca")
    assert logged_out.status_code == 204
    register_and_login(client, "Ola", "haslo-oli-123")
    foreign = client.get(f"/cd/v1/zadania/{task_id}/nakladka")
    assert foreign.status_code == 403
    assert foreign.json()["kod"] == "FORBIDDEN"
    assert "figury" not in foreign.json()
    assert "logical" not in foreign.text


def test_delete_photo_keeps_discovery(client, monkeypatch):
    """Usunięcie zdjęcia zostawia odkrycie i oznacza zadanie jako usunięte."""

    register_and_login(client)
    frame = jpeg_bytes()
    task_id = upload(client, frame)
    run_task(monkeypatch, task_id, orion_result(frame))
    client.post(
        f"/cd/v1/zadania/{task_id}/przypuszczenie",
        json={"figury": ["CON western Ori"], "brak_rozpoznania": False},
    )
    deleted = client.delete(f"/cd/v1/zadania/{task_id}")
    assert deleted.status_code == 204
    missing = client.get(f"/cd/v1/zadania/{task_id}")
    assert missing.status_code == 404
    history = client.get("/cd/v1/historia-nauki")
    discovery = history.json()["odkrycia"][0]
    assert discovery["id_figury"] == "CON western Ori"
    assert discovery["zadanie_id"] is None
    assert discovery["zadanie_usuniete"] is True


def test_empty_overlay_and_failure_use_different_sentences(client, monkeypatch):
    """Brak figur i niedokończona analiza mają dwa różne zdania i nie rysują linii."""

    register_and_login(client)
    frame = jpeg_bytes()
    empty_id = upload(client, frame)
    from tests.helpers import Recognition

    run_task(monkeypatch, empty_id, Recognition(frame, empty=True, code="NO_POSE"))
    client.post(
        f"/cd/v1/zadania/{empty_id}/przypuszczenie",
        json={"figury": ["CON western Ori"], "brak_rozpoznania": False},
    )
    empty = client.get(f"/cd/v1/zadania/{empty_id}/nakladka")
    assert empty.status_code == 200
    assert empty.json()["nakladka_pusta"] is True
    assert empty.json()["figury"] == []
    assert "progu zgodności" in empty.json()["komunikat"]
    glossary = client.get("/cd/v1/glosariusz")
    assert all(row["odkryta"] is False for row in glossary.json()["figury"])

    failed_id = upload(client, frame)

    def explode(_data):
        raise RuntimeError("sciezka/wewnetrzna")

    monkeypatch.setattr("app.worker.recognize_bytes", explode)
    from app.database import session_factory
    from app.worker import claim_task, process_task

    db = session_factory()()
    try:
        claimed = claim_task(db)
    finally:
        db.close()
    assert str(claimed) == failed_id
    process_task(claimed)
    # Pierwsza porażka wraca do kolejki. Dwie kolejne zamykają zadanie.
    for _ in range(2):
        db = session_factory()()
        try:
            claimed = claim_task(db)
        finally:
            db.close()
        process_task(claimed)
    state = client.get(f"/cd/v1/zadania/{failed_id}")
    assert state.status_code == 200
    assert state.json()["stan"] == "NIEPOWODZENIE"
    assert state.json()["kod"] == "INTERNAL"
    assert state.json()["komunikat"] != empty.json()["komunikat"]
    assert "sciezka" not in state.json()["komunikat"]
    overlay = client.get(f"/cd/v1/zadania/{failed_id}/nakladka")
    assert overlay.status_code == 409
    assert "figury" not in overlay.json()


def test_quiz_does_not_discover(client):
    """Quiz zapisuje wynik i nie zmienia listy odkryć."""

    register_and_login(client)
    before = client.get("/cd/v1/glosariusz").json()
    started = client.post("/cd/v1/quizy")
    assert started.status_code == 201
    payload = started.json()
    assert "id_poprawne" not in started.text
    assert len(payload["pytania"]) == 5
    from app.database import session_factory
    from app.models import QuizQuestion

    db = session_factory()()
    try:
        answers = []
        for question in payload["pytania"]:
            row = db.get(QuizQuestion, uuid.UUID(question["pytanie_id"]))
            assert row is not None
            assert row.correct_figure_id not in question
            answers.append({"pytanie_id": question["pytanie_id"], "id_figury": row.correct_figure_id})
    finally:
        db.close()
    graded = client.post(f"/cd/v1/quizy/{payload['quiz_id']}/odpowiedzi", json={"odpowiedzi": answers})
    assert graded.status_code == 200
    assert graded.json()["poprawne"] == 5
    after = client.get("/cd/v1/glosariusz").json()
    assert before == after
    history = client.get("/cd/v1/historia-nauki").json()
    assert history["quizy"][0]["poprawne"] == 5
    assert history["odkrycia"] == []


def test_tutorial_before_discovery(client):
    """Samouczki Oriona i Draco są czytelne bez odkrycia. Inna figura jest w przygotowaniu."""

    register_and_login(client)
    orion = client.get("/cd/v1/samouczki/CON western Ori")
    assert orion.status_code == 200
    assert orion.json()["w_przygotowaniu"] is False
    assert len(orion.json()["kroki"]) >= 1
    assert orion.json()["atrybucja"]["licencja"].startswith("CC BY-SA")
    draco = client.get("/cd/v1/samouczki/CON western Dra")
    assert draco.status_code == 200
    assert draco.json()["w_przygotowaniu"] is False
    assert len(draco.json()["kroki"]) == 3
    other = client.get("/cd/v1/samouczki/CON western Tau")
    assert other.status_code == 200
    assert other.json()["w_przygotowaniu"] is True
    assert other.json()["kroki"] == []
    assert "zdjęci" not in other.json().get("komunikat", "")


def test_unsupported_file_creates_no_task(client):
    """Plik tekstowy jest odmową i nie wchodzi do listy zadań."""

    register_and_login(client)
    response = client.post(
        "/cd/v1/zadania",
        files={"obraz": ("notatka.txt", b"to nie jest zdjecie", "text/plain")},
        headers={"X-Korelacja": str(uuid.uuid4())},
    )
    assert response.status_code == 400
    assert response.json()["kod"] == "UNSUPPORTED_FORMAT"
    listed = client.get("/cd/v1/zadania")
    assert listed.json()["zadania"] == []


def test_png_creates_no_task(client):
    """PNG jest odmową od razu i nie wchodzi do listy zadań."""

    register_and_login(client)
    raw = io.BytesIO()
    Image.new("RGB", (32, 32), (1, 1, 1)).save(raw, format="PNG")
    response = client.post(
        "/cd/v1/zadania",
        files={"obraz": ("niebo.png", raw.getvalue(), "image/png")},
        headers={"X-Korelacja": str(uuid.uuid4())},
    )
    assert response.status_code == 400
    assert response.json()["kod"] == "UNSUPPORTED_FORMAT"
    listed = client.get("/cd/v1/zadania")
    assert listed.json()["zadania"] == []
