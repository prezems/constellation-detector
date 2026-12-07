"""Trasy HTTP pod przedrostkiem `/cd/v1`.

Każda trasa sprawdza sesję, woła jedną funkcję usługi i zwraca jej słownik
albo kod bez treści. Zdanie błędu bierze się z `ServiceError`, nie z wyjątku
Pythona. Hasło nie wchodzi do odpowiedzi. Nazwy ścieżek i pól JSON są po
polsku, bo tak nazywa je kontrakt wymagań. Nazwy funkcji są po angielsku.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, File, Request, Response, UploadFile
from sqlalchemy.orm import Session

from app.constants import MAX_BYTES
from app.database import db_session
from app.messages import sentence
from app.models import Account
from app.sessions import account_from_request
from app.tasks import (
    accept_photo,
    image_bytes,
    read_overlay,
    task_for_owner,
    task_state_json,
)

router = APIRouter()


def require_account(request: Request, response: Response, db: Session = Depends(db_session)) -> Account:
    """Wpuszcza dalej tylko żądanie z ważnym ciasteczkiem sesji.

    Brak sesji kończy się kodem `NO_SESSION` i nie wykonuje operacji,
    która miałaby zapisać zdjęcie albo odczytać cudzy wynik.
    """

    return account_from_request(db, request, response)


@router.post("/zadania", status_code=201)
async def create_task(
    obraz: UploadFile = File(...),
    account: Account = Depends(require_account),
    db: Session = Depends(db_session),
) -> dict:
    """Przyjmuje plik, zapisuje zadanie w kolejce i zwraca identyfikator, zanim powstanie rysunek."""

    data = await obraz.read(MAX_BYTES + 1)
    task = accept_photo(db, account, data)
    return {"zadanie_id": str(task.id), "stan": task.state, "komunikat": sentence("PRZYJETE")}


@router.get("/zadania/{zadanie_id}")
def task_state(
    zadanie_id: uuid.UUID,
    account: Account = Depends(require_account),
    db: Session = Depends(db_session),
) -> dict:
    """Zwraca stan jednego zadania. Nie zwraca odcinków."""

    return task_state_json(task_for_owner(db, account, zadanie_id))


@router.get("/zadania/{zadanie_id}/nakladka")
def overlay(
    zadanie_id: uuid.UUID,
    account: Account = Depends(require_account),
    db: Session = Depends(db_session),
) -> dict:
    """Zwraca figury do narysowania albo odmawia, zanim linie są dostępne."""

    return read_overlay(db, account, zadanie_id)


@router.get("/zadania/{zadanie_id}/obraz")
def image(
    zadanie_id: uuid.UUID,
    account: Account = Depends(require_account),
    db: Session = Depends(db_session),
) -> Response:
    """Oddaje kadr JPEG, do którego pasują współrzędne nakładki."""

    payload = image_bytes(db, account, zadanie_id)
    return Response(content=payload, media_type="image/jpeg")
