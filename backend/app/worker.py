"""Kolejka jednego wątku w tym samym procesie co serwer HTTP.

Wątek bierze zadanie ze stanu `W_KOLEJCE` i woła `rozpoznaj_zdjecie`.
Nie dostaje przypuszczenia ani identyfikatora ucznia w argumencie tej funkcji.
Na PostgreSQL wiersz jest pobierany przez `FOR UPDATE SKIP LOCKED`, więc
drugi konsument nie weźmie tego samego zadania. Ta wersja uruchamia jednego
konsumenta.

Rozpoznawanie trwa poza transakcją. Po nim wiersz jest blokowany ponownie
i albo dostaje figury, albo wraca do kolejki, albo kończy się niepowodzeniem.
"""

from __future__ import annotations

import logging
import threading
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.constants import MAX_ATTEMPTS, STATE_QUEUED, STATE_RUNNING, TIMEOUT_SECONDS
from app.database import session_factory
from app.files import read_bytes
from app.models import Task
from app.tasks import mark_failed, store_result

_LOG = logging.getLogger("app.worker")
_STOP = threading.Event()
_THREAD: threading.Thread | None = None
_RULES = None


def recognize_bytes(data: bytes):
    """Oddaje cały plik zdjęcia do modułu rozpoznawania i zwraca jego wynik.

    Import jest w środku funkcji, żeby test mógł ją podmienić, zanim
    proces załaduje wagi sieci. Argumentem są bajty pliku, nie ścieżka
    i nie przypuszczenie ucznia. Nazwy pól wyniku należą do `modul_ml`
    i nie są zmieniane w tej aplikacji.

    Gdy środowisko ma `CD_STAND_IN` równe `1`, `true` albo `tak`, zamiast
    sieci wraca wynik opisany w `stand_in`. Ta ścieżka nie jest dla ucznia.
    Służy sprawdzeniu trzech zakończeń bez wag.
    """

    import sys
    from types import SimpleNamespace

    from app.settings import settings

    root = settings().root
    for parts in (
        ("modul_ml", "model_a", "src"),
        ("modul_ml", "triangulacja", "src"),
        ("modul_ml", "rozpoznawanie", "src"),
        ("modul_ml", "model_b_trening", "src"),
    ):
        folder = str(root.joinpath(*parts))
        if folder not in sys.path:
            sys.path.insert(0, folder)
    from model_a import SourceError, analyze_frame, load_image, preview_jpeg, to_text
    from rozpoznawanie import load_rules, recognize, trzy_figury
    from triangulacja import build_graph, render_json

    global _RULES
    codes = {
        "brak_kamery": "NO_CAMERA",
        "za_malo_punktow": "TOO_FEW_POINTS",
        "zly_strumien": "NO_POSE",
        "zdegenerowany": "NO_POSE",
    }

    def outcome(frame: bytes, width: int, height: int, code: str | None, figures: tuple):
        return SimpleNamespace(
            kadr_jpeg=frame,
            szerokosc=width,
            wysokosc=height,
            nakladka_pusta=not figures,
            kod=code,
            figury=figures,
        )

    try:
        image = load_image(data)
    except (SourceError, OSError, ValueError):
        return outcome(b"", 0, 0, "UNREADABLE_IMAGE", ())
    detected = analyze_frame(image)
    frame = preview_jpeg(image)
    text = to_text(detected)
    graph = build_graph(text)
    if graph.refusal:
        return outcome(frame, detected.width, detected.height, codes.get(graph.refusal, "NO_POSE"), ())
    if _RULES is None:
        _RULES = load_rules()
    model, rules = _RULES
    listed = recognize(render_json(graph), model, rules)
    if listed.refusal:
        return outcome(frame, detected.width, detected.height, codes.get(listed.refusal, "NO_POSE"), ())
    figures = trzy_figury(text, listed)
    return outcome(frame, detected.width, detected.height, None if figures else "NO_POSE", figures)


def recognize_with_limit(data: bytes, seconds: int = TIMEOUT_SECONDS):
    """Czeka na rozpoznanie co najwyżej `seconds` sekund.

    Zwraca trójkę: wynik albo pusta wartość, kod niepowodzenia albo pusta
    wartość, oraz informację, czy próbę wolno powtórzyć. Limit czasu daje
    kod `TIMEOUT` i nie jest powtarzany. Wyjątek z modułu daje kod `INTERNAL`
    i wolno go powtórzyć, dopóki nie skończą się podjęcia. Wątek liczenia,
    który nie zdąży, nie zapisuje już nic do bazy: zapis robi dopiero
    funkcja, która dostała wynik przed upływem limitu.
    """

    box: dict[str, object] = {}

    def compute() -> None:
        try:
            box["result"] = recognize_bytes(data)
        except Exception as error:
            box["error"] = error

    thread = threading.Thread(target=compute, name="recognition", daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        return None, "TIMEOUT", False
    if "error" in box:
        _LOG.error("Rozpoznawanie zgłosiło wyjątek typu %s.", type(box["error"]).__name__)
        return None, "INTERNAL", True
    return box.get("result"), None, False


def resume_interrupted(db: Session) -> None:
    """Po starcie procesu oddaje niedokończone zadania do kolejki albo zamyka je.

    Zadanie w `W_TOKU` nie ma wyniku. Gdy liczba podjęć jest mniejsza niż
    trzy, wraca do `W_KOLEJCE`. Po trzecim podjęciu staje się `NIEPOWODZENIE`
    z kodem `INTERNAL`. Zadania zakończone nie są ruszane.
    """

    interrupted = list(db.scalars(select(Task).where(Task.state == STATE_RUNNING)))
    for task in interrupted:
        if task.attempt_count < MAX_ATTEMPTS:
            task.state = STATE_QUEUED
        else:
            mark_failed(task, "INTERNAL")
    db.commit()


def claim_task(db: Session) -> uuid.UUID | None:
    """Przenosi najstarsze zadanie z kolejki do `W_TOKU` i zatwierdza to przejście.

    Na PostgreSQL klauzula `SKIP LOCKED` pomija wiersz wzięty przez innego
    konsumenta. Zwiększa liczbę podjęć o jeden. Zwraca identyfikator albo
    pustą wartość, gdy kolejka jest pusta. Transakcja kończy się przed
    liczeniem, żeby nie trzymać blokady przez czas sieci.
    """

    query = select(Task).where(Task.state == STATE_QUEUED).order_by(Task.created_at.asc()).limit(1)
    if db.get_bind().dialect.name == "postgresql":
        query = query.with_for_update(skip_locked=True)
    task = db.scalars(query).first()
    if task is None:
        db.rollback()
        return None
    task.state = STATE_RUNNING
    task.attempt_count += 1
    task_id = task.id
    db.commit()
    return task_id


def process_task(task_id: uuid.UUID) -> None:
    """Liczy jedno zadanie, które jest już w stanie `W_TOKU`, i zapisuje koniec.

    Czyta bajty pliku, woła rozpoznawanie z limitem czasu, a potem w nowej
    transakcji zapisuje figury albo niepowodzenie. Gdy wiersz zniknął albo
    nie jest już w toku, nic nie zapisuje. Powtórka po wyjątku wraca do
    `W_KOLEJCE` tylko wtedy, gdy zostało jeszcze podjęcie.
    """

    db = session_factory()()
    try:
        task = db.get(Task, task_id)
        if task is None or task.state != STATE_RUNNING:
            return
        try:
            payload = read_bytes(task.logical_path)
        except Exception:
            mark_failed(task, "INTERNAL")
            db.commit()
            return
    finally:
        db.close()

    result, code, retry = recognize_with_limit(payload)
    db = session_factory()()
    try:
        query = select(Task).where(Task.id == task_id)
        if db.get_bind().dialect.name == "postgresql":
            query = query.with_for_update()
        task = db.scalars(query).first()
        if task is None or task.state != STATE_RUNNING:
            db.rollback()
            return
        if code == "TIMEOUT":
            mark_failed(task, "TIMEOUT")
        elif code == "INTERNAL" and retry and task.attempt_count < MAX_ATTEMPTS:
            task.state = STATE_QUEUED
        elif code == "INTERNAL":
            mark_failed(task, "INTERNAL")
        else:
            store_result(db, task, result)
        db.commit()
    except Exception:
        db.rollback()
        _LOG.error("Zapis wyniku nie doszedł do końca.")
        _requeue_after_write_error(task_id)
    finally:
        db.close()


def _requeue_after_write_error(task_id: uuid.UUID) -> None:
    """Po nieudanym zapisie wraca do kolejki albo zamyka zadanie kodem `INTERNAL`.

    Osobna transakcja jest potrzebna, bo poprzednia została wycofana.
    """

    db = session_factory()()
    try:
        task = db.get(Task, task_id)
        if task is None or task.state != STATE_RUNNING:
            return
        if task.attempt_count < MAX_ATTEMPTS:
            task.state = STATE_QUEUED
        else:
            mark_failed(task, "INTERNAL")
        db.commit()
    finally:
        db.close()


def loop() -> None:
    """Bierze po jednym zadaniu, aż proces poprosi o stop.

    Pusta kolejka kończy się sekundą czekania, nie kręceniem zapytania
    bez przerwy. Wyjątek jednego zadania nie kończy pętli.
    """

    while not _STOP.is_set():
        db = session_factory()()
        try:
            task_id = claim_task(db)
        except Exception:
            _LOG.error("Pobranie zadania z kolejki nie wyszło.")
            task_id = None
        finally:
            db.close()
        if task_id is None:
            _STOP.wait(1.0)
            continue
        try:
            process_task(task_id)
        except Exception:
            _LOG.error("Przetwarzanie zadania nie wyszło.")


def start_worker() -> None:
    """Startuje wątek kolejki, jeśli jeszcze nie działa. Wątek jest demonem."""

    global _THREAD
    if _THREAD is not None and _THREAD.is_alive():
        return
    _STOP.clear()
    _THREAD = threading.Thread(target=loop, name="task-queue", daemon=True)
    _THREAD.start()


def stop_worker() -> None:
    """Prosi pętlę o wyjście i czeka najwyżej dwie sekundy. Nie przerywa sieci w połowie zapisu."""

    _STOP.set()
    if _THREAD is not None:
        _THREAD.join(timeout=2.0)
