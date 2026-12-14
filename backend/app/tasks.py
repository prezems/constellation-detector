"""Przyjęcie zdjęcia, przypuszczenie, odkrycie i odczyt wyniku."""

from __future__ import annotations

import uuid

from sqlalchemy.orm import Session

from app.clock import time_json, now
from app.constants import (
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
    write_bytes,
)
from app.messages import sentence
from app.models import (
    Account,
    ResultFigure,
    ResultPoint,
    Task,
)
from app.security import new_id


def task_for_owner(db: Session, account: Account, task_id: uuid.UUID) -> Task:
    """Zwraca zadanie tego konta. Cudze daje `FORBIDDEN` bez treści zasobu."""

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
) -> Task:
    """Sprawdza plik, zapisuje go bez lokalizacji i tworzy zadanie w kolejce."""

    if len(data) > MAX_BYTES:
        raise reject(400, "FILE_TOO_LARGE")
    detect_format(data)
    image_size(data)
    file_name = f"{new_id()}.jpg"
    path = logical_path(account.id, file_name)
    task = Task(
        id=new_id(),
        account_id=account.id,
        state=STATE_QUEUED,
        code=None,
        logical_path=path,
        width=None,
        height=None,
        overlay_empty=None,
        has_image=False,
        attempt_count=0,
        created_at=now(),
    )
    try:
        write_bytes(path, data)
        db.add(task)
        db.commit()
    except Exception:
        db.rollback()
        delete_bytes(path)
        raise
    return task


def state_sentence(task: Task) -> str:
    """Wybiera zdanie o zadaniu według stanu i kodu."""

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
        "nakladka_pusta": task.overlay_empty,
    }


def overlay_json(task: Task) -> dict:
    """Składa geometrię do narysowania. Punkt ma `x`, `y`, `hip` i `wnioskowany`."""

    figures = []
    for figure in task.figures:
        figures.append(
            {
                "id": figure.identifier,
                "nazwa": figure.name,
                "punkty": [
                    {"x": point.x, "y": point.y}
                    for point in figure.points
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
    """Oddaje nakładkę albo odmawia, zanim w odpowiedzi pojawią się odcinki."""

    task = task_for_owner(db, account, task_id)
    if task.state in {STATE_QUEUED, STATE_RUNNING}:
        raise reject(409, "NOT_READY")
    if task.state == STATE_FAILED:
        code = task.code or "INTERNAL"
        raise ServiceError(409, code, sentence(code))
    return overlay_json(task)


def image_bytes(db: Session, account: Account, task_id: uuid.UUID) -> bytes:
    """Zwraca kadr JPEG, na którego pikselach leżą współrzędne nakładki."""

    task = task_for_owner(db, account, task_id)
    if task.state in {STATE_QUEUED, STATE_RUNNING}:
        raise reject(409, "NOT_READY")
    if not task.has_image:
        raise reject(404, "NOT_FOUND")
    return read_bytes(task.logical_path)


def store_result(db: Session, task: Task, result) -> None:
    """Wpisuje wynik rozpoznawania i podmienia plik na kadr bez metadanych."""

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
                )
            )
        task.figures.append(row)
    task.state = STATE_DONE
    task.overlay_empty = bool(result.nakladka_pusta) or len(tuple(result.figury)) == 0
    task.code = None if not task.overlay_empty else (result.kod or "NO_POSE")
    db.flush()


def mark_failed(task: Task, code: str) -> None:
    """Ustawia stan `NIEPOWODZENIE` i kod. Nie dopisuje figur."""

    task.state = STATE_FAILED
    task.code = code
    task.overlay_empty = True
    task.has_image = False
