"""Przyjęcie zdjęcia, przypuszczenie, odkrycie i odczyt wyniku.

Moduł rozpoznawania nie jest wołany przy przyjęciu pliku. Tu powstaje
zadanie w stanie `W_KOLEJCE`. Figury dopisuje wątek kolejki, gdy analiza
się skończy. Przypuszczenie nie wchodzi do wywołania rozpoznawania.
"""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.catalog import figure_by_id
from app.clock import time_json, now
from app.constants import (
    LIST_LIMIT,
    MAX_BYTES,
    STATE_DONE,
    STATE_FAILED,
    STATE_QUEUED,
    STATE_RUNNING,
)
from app.errors import ServiceError
from app.files import (
    delete_bytes,
    detect_format,
    image_size,
    logical_path,
    read_bytes,
    reject,
    strip_location,
    write_bytes,
)
from app.messages import sentence
from app.models import (
    Account,
    Discovery,
    Guess,
    GuessFigure,
    ResultFigure,
    ResultPoint,
    ResultSegment,
    Task,
)
from app.security import is_uuid4, new_id


def _lock_task(db: Session, task_id: uuid.UUID) -> Task | None:
    """Czyta zadanie i na PostgreSQL blokuje wiersz do końca transakcji.

    Blokada jest po to, żeby zapis przypuszczenia i zapis wyniku nie
    minęły się: jeden czeka, aż drugi zatwierdzi. SQLite w teście nie
    ma `FOR UPDATE`. Tam żądania idą po kolei.
    """

    query = select(Task).where(Task.id == task_id)
    if db.get_bind().dialect.name == "postgresql":
        query = query.with_for_update()
    return db.scalars(query).first()


def task_for_owner(db: Session, account: Account, task_id: uuid.UUID) -> Task:
    """Zwraca zadanie tego konta. Cudze daje `FORBIDDEN` bez treści zasobu.

    Brak wiersza daje `NOT_FOUND`. Kolejność jest taka: najpierw szukamy
    wiersza, a odmowa właściciela nie dokleja figur ani ścieżki.
    """

    task = db.get(Task, task_id)
    if task is None:
        raise reject(404, "NOT_FOUND")
    if task.account_id != account.id:
        raise ServiceError(403, "FORBIDDEN", sentence("FORBIDDEN"))
    return task


def accept_photo(
    db: Session,
    account: Account,
    data: bytes,
    correlation: str | None,
) -> Task:
    """Sprawdza plik, zapisuje go bez lokalizacji i tworzy zadanie w kolejce.

    Odmowa formatu, rozmiaru albo nieczytelnego pliku nie tworzy wiersza
    i nie zostawia pliku. Identyfikator korelacji musi być UUID wersji 4
    i nie staje się nazwą pliku. Odpowiedź może powstać, zanim ktokolwiek
    wywoła rozpoznawanie: stan to `W_KOLEJCE`.
    """

    if not is_uuid4(correlation or ""):
        raise reject(400, "KORELACJA_WYMAGANA")
    if len(data) > MAX_BYTES:
        raise reject(400, "FILE_TOO_LARGE")
    detect_format(data)
    image_size(data)
    cleaned = strip_location(data)
    file_name = f"{new_id()}.jpg"
    path = logical_path(account.id, file_name)
    task = Task(
        id=new_id(),
        account_id=account.id,
        state=STATE_QUEUED,
        code=None,
        correlation_id=uuid.UUID(str(correlation)),
        logical_path=path,
        width=None,
        height=None,
        overlay_empty=None,
        has_image=False,
        attempt_count=0,
        started_at=None,
        created_at=now(),
        finished_at=None,
    )
    try:
        write_bytes(path, cleaned)
        db.add(task)
        db.commit()
    except Exception:
        db.rollback()
        delete_bytes(path)
        raise
    return task


def save_guess(
    db: Session,
    account: Account,
    task_id: uuid.UUID,
    figure_ids: list[str],
    explicitly_empty: bool,
) -> None:
    """Zapisuje przypuszczenie jeden raz i, gdy wynik już jest, odkrywa trafienia.

    Trzeba albo podać co najmniej jedną znaną figurę bez powtórzeń, albo
    ustawić brak rozpoznania i pustą listę. Mieszanie tych dwóch rzeczy,
    pusta lista bez jawnego braku oraz drugi zapis dają odmowę. Zapis
    nie zmienia figur, które rozpozna moduł.
    """

    task = _lock_task(db, task_id)
    if task is None:
        raise reject(404, "NOT_FOUND")
    if task.account_id != account.id:
        raise ServiceError(403, "FORBIDDEN", sentence("FORBIDDEN"))
    if task.guess is not None:
        raise reject(409, "GUESS_LOCKED")
    mixed = explicitly_empty and bool(figure_ids)
    missing = not explicitly_empty and not figure_ids
    if mixed or missing or len(figure_ids) != len(set(figure_ids)):
        raise ServiceError(
            400,
            "UNKNOWN_FIGURE",
            "Wybierz figury albo wyraźnie zaznacz, że nie rozpoznajesz żadnej.",
        )
    for figure_id in figure_ids:
        if figure_by_id(figure_id) is None:
            raise reject(400, "UNKNOWN_FIGURE")
    guess = Guess(task_id=task.id, explicitly_empty=explicitly_empty, created_at=now())
    task.guess = guess
    db.add(guess)
    for figure_id in figure_ids:
        db.add(GuessFigure(task_id=task.id, figure_id=figure_id))
    db.flush()
    apply_discoveries(db, task)
    db.commit()


def apply_discoveries(db: Session, task: Task) -> None:
    """Odkrywa figury, które są i w przypuszczeniu, i na nakładce.

    Wołane po zapisie przypuszczenia oraz po zakończeniu analizy, w tej
    transakcji, która widzi oba zapisy. Pusta nakładka, brak przypuszczenia
    i stan inny niż `ZAKONCZONE` nie zmieniają odkryć. Figura już odkryta
    zostaje. Figura tylko wskazana albo tylko narysowana nie dostaje wiersza.
    """

    if task.state != STATE_DONE or task.overlay_empty:
        return
    guess = task.guess
    if guess is None or guess.explicitly_empty:
        return
    chosen = {row.figure_id for row in guess.figures}
    drawn = {figure.identifier for figure in task.figures}
    for figure_id in chosen & drawn:
        existing = db.get(Discovery, (task.account_id, figure_id))
        if existing is None:
            db.add(
                Discovery(
                    account_id=task.account_id,
                    figure_id=figure_id,
                    task_id=task.id,
                    task_deleted=False,
                    occurred_at=now(),
                )
            )


def delete_task(db: Session, account: Account, task_id: uuid.UUID) -> None:
    """Kasuje obraz, wynik i przypuszczenie. Odkrycie zostaje.

    Wiersze odkrycia tego zadania dostają puste wskazanie na zadanie
    i znacznik, że zadanie usunięto. Potem schodzi plik i wiersz zadania.
    Cudze zadanie dostaje `FORBIDDEN` i nie jest ruszane.
    """

    task = _lock_task(db, task_id)
    if task is None:
        raise reject(404, "NOT_FOUND")
    if task.account_id != account.id:
        raise ServiceError(403, "FORBIDDEN", sentence("FORBIDDEN"))
    discoveries = list(db.scalars(select(Discovery).where(Discovery.task_id == task.id)))
    for discovery in discoveries:
        discovery.task_id = None
        discovery.task_deleted = True
    path = task.logical_path
    db.delete(task)
    db.commit()
    delete_bytes(path)


def state_sentence(task: Task) -> str:
    """Wybiera zdanie o zadaniu według stanu i kodu.

    Zakończenie z figurami, zakończenie bez rysunku i niedokończona analiza
    dostają trzy różne zdania. Zdanie błędu bierze się ze słownika kodu.
    """

    if task.state == STATE_QUEUED:
        return sentence("PRZYJETE")
    if task.state == STATE_RUNNING:
        return sentence("W_TOKU")
    if task.state == STATE_DONE and not task.overlay_empty:
        return sentence("FIGURY_NARYSOWANE")
    if task.code:
        return sentence(task.code)
    return sentence("INTERNAL")


def task_state_json(task: Task) -> dict:
    """Składa odpowiedź stanu zadania. Nie zawiera odcinków ani ścieżki pliku."""

    return {
        "zadanie_id": str(task.id),
        "stan": task.state,
        "kod": task.code,
        "komunikat": state_sentence(task),
        "utworzono": time_json(task.created_at),
        "szerokosc": task.width,
        "wysokosc": task.height,
        "przypuszczenie_zapisane": task.guess is not None,
        "nakladka_pusta": task.overlay_empty,
    }


def list_tasks(db: Session, account: Account, offset: int) -> dict:
    """Zwraca co najwyżej 50 zadań konta, od najnowszego, oraz informację o dalszej stronie.

    `offset` jest liczbą zadań, które trzeba pominąć. Przy wartości 0 widać najnowsze.
    Identyfikatory figur wchodzą tylko przy stanie `ZAKONCZONE`. Cudze zadania
    nie wchodzą, bo filtr jest po koncie sesji.
    """

    if offset < 0:
        raise ServiceError(400, "NOT_FOUND", "Numer strony nie może być ujemny.")
    query = (
        select(Task)
        .where(Task.account_id == account.id)
        .order_by(Task.created_at.desc())
        .offset(offset)
        .limit(LIST_LIMIT + 1)
    )
    rows = list(db.scalars(query))
    has_more = len(rows) > LIST_LIMIT
    visible = rows[:LIST_LIMIT]
    tasks = []
    for task in visible:
        identifiers: list[str] = []
        if task.state == STATE_DONE:
            identifiers = [figure.identifier for figure in task.figures]
        tasks.append(
            {
                "zadanie_id": str(task.id),
                "utworzono": time_json(task.created_at),
                "stan": task.state,
                "kod": task.code,
                "komunikat": state_sentence(task),
                "identyfikatory_figur": identifiers,
            }
        )
    return {"zadania": tasks, "jest_dalsza_strona": has_more}


def overlay_json(task: Task) -> dict:
    """Składa geometrię do narysowania. Wołać tylko, gdy wolno ją pokazać.

    Punkt ma `x`, `y`, `hip` i `wnioskowany`. Nie ma numeru wiersza detekcji.
    Odcinek ma pozycje w liście punktów tej figury i znacznik linii przerywanej.
    """

    figures = []
    for figure in task.figures:
        figures.append(
            {
                "id": figure.identifier,
                "nazwa": figure.name,
                "punkty": [
                    {"x": point.x, "y": point.y, "hip": point.hip, "wnioskowany": point.inferred}
                    for point in figure.points
                ],
                "odcinki": [
                    {"indeks_a": segment.index_a, "indeks_b": segment.index_b, "przerywany": segment.dashed}
                    for segment in figure.segments
                ],
            }
        )
    return {
        "zadanie_id": str(task.id),
        "nakladka_pusta": bool(task.overlay_empty),
        "kod": task.code,
        "komunikat": state_sentence(task),
        "figury": figures,
    }


def read_overlay(db: Session, account: Account, task_id: uuid.UUID) -> dict:
    """Oddaje nakładkę albo odmawia, zanim w odpowiedzi pojawią się odcinki.

    Brak przypuszczenia daje `GUESS_REQUIRED` i ciało bez figur. Kolejka
    i analiza w toku dają `NOT_READY`. Niedokończona analiza daje ten sam
    kod co zadanie i nie daje geometrii. Dopiero zakończenie z zapisanym
    przypuszczeniem zwraca figury, także wtedy, gdy lista jest pusta.
    """

    task = task_for_owner(db, account, task_id)
    if task.state in {STATE_QUEUED, STATE_RUNNING}:
        raise reject(409, "NOT_READY")
    if task.state == STATE_FAILED:
        code = task.code or "INTERNAL"
        raise ServiceError(409, code, sentence(code))
    if task.guess is None:
        raise reject(409, "GUESS_REQUIRED")
    return overlay_json(task)


def image_bytes(db: Session, account: Account, task_id: uuid.UUID) -> bytes:
    """Zwraca kadr JPEG, na którego pikselach leżą współrzędne nakładki.

    Zanim analiza podmieni plik na ten kadr, odpowiedź to `NOT_READY`.
    Po niedokończonej analizie albo przy pustym kadrze pliku nie ma
    i odpowiedź to `NOT_FOUND`. Cudze zadanie dostaje `FORBIDDEN`.
    """

    task = task_for_owner(db, account, task_id)
    if task.state in {STATE_QUEUED, STATE_RUNNING}:
        raise reject(409, "NOT_READY")
    if not task.has_image:
        raise reject(404, "NOT_FOUND")
    return read_bytes(task.logical_path)


def store_result(db: Session, task: Task, result) -> None:
    """Wpisuje wynik rozpoznawania i podmienia plik na kadr bez metadanych.

    `result` jest obiektem z modułu rozpoznawania: szerokość, wysokość,
    bajty JPEG, flaga pustej nakładki, kod i figury. Pusta nakładka
    i niepusta nakładka są stanem `ZAKONCZONE`. Plik na dysku staje się
    kadrem JPEG, gdy te bajty nie są puste. Stara ścieżka PNG jest wtedy
    kasowana, a w bazie zostaje ścieżka z końcówką `.jpg`.
    Potem, jeśli przypuszczenie już jest, powstają odkrycia.
    """

    if result.kadr_jpeg:
        new_path = task.logical_path
        if not new_path.endswith(".jpg"):
            old_path = task.logical_path
            new_path = old_path.rsplit(".", 1)[0] + ".jpg"
            delete_bytes(old_path)
        write_bytes(new_path, result.kadr_jpeg)
        task.logical_path = new_path
        task.has_image = True
        task.width = int(result.szerokosc)
        task.height = int(result.wysokosc)
    else:
        delete_bytes(task.logical_path)
        task.has_image = False
        task.width = int(result.szerokosc) or None
        task.height = int(result.wysokosc) or None
    for position, figure in enumerate(result.figury):
        row = ResultFigure(
            id=new_id(),
            task_id=task.id,
            identifier=figure.identyfikator,
            name=figure.nazwa,
            position=position,
        )
        for index, point in enumerate(figure.punkty):
            row.points.append(
                ResultPoint(
                    id=new_id(),
                    figure_id=row.id,
                    position=index,
                    x=float(point.x),
                    y=float(point.y),
                    hip=int(point.hip),
                    inferred=bool(point.wnioskowany),
                    detection_index=point.indeks,
                )
            )
        for segment in figure.odcinki:
            row.segments.append(
                ResultSegment(
                    id=new_id(),
                    figure_id=row.id,
                    index_a=int(segment.indeks_a),
                    index_b=int(segment.indeks_b),
                    dashed=bool(segment.przerywany),
                )
            )
        task.figures.append(row)
    task.state = STATE_DONE
    task.overlay_empty = bool(result.nakladka_pusta) or len(tuple(result.figury)) == 0
    task.code = None if not task.overlay_empty else (result.kod or "NO_POSE")
    task.finished_at = now()
    db.flush()
    apply_discoveries(db, task)


def mark_failed(task: Task, code: str) -> None:
    """Ustawia stan `NIEPOWODZENIE` i kod. Nie dopisuje figur.

    Plik przyjęty zostaje na dysku, ale `has_image` zostaje fałszem, więc
    przeglądarka nie dostaje go jako kadru do rysowania. Odkrycie nie powstaje.
    """

    task.state = STATE_FAILED
    task.code = code
    task.overlay_empty = True
    task.finished_at = now()
    task.has_image = False
