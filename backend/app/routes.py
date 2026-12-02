"""Trasy HTTP pod przedrostkiem `/cd/v1`.

Każda trasa sprawdza sesję, woła jedną funkcję usługi i zwraca jej słownik
albo kod bez treści. Zdanie błędu bierze się z `ServiceError`, nie z wyjątku
Pythona. Hasło nie wchodzi do odpowiedzi. Nazwy ścieżek i pól JSON są po
polsku, bo tak nazywa je kontrakt wymagań. Nazwy funkcji są po angielsku.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, File, Header, Query, Request, Response, UploadFile
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.constants import COOKIE_NAME, MAX_BYTES
from app.database import database_is_ready, db_session
from app.errors import ServiceError
from app.learning import glossary, grade_quiz, learning_history, start_quiz, tutorial
from app.messages import sentence
from app.models import Account, Task, UserSession
from app.sessions import (
    account_from_request,
    clear_cookie,
    close_session,
    count_discoveries,
    create_account,
    delete_account,
    open_session,
    set_cookie,
)
from app.tasks import (
    accept_photo,
    delete_task,
    image_bytes,
    list_tasks,
    read_overlay,
    save_guess,
    task_for_owner,
    task_state_json,
)

router = APIRouter()


class AccountBody(BaseModel):
    """Nazwa, hasło i potwierdzenie zapoznania się z zasadami przy rejestracji albo wejściu.

    Przy wejściu pole potwierdzenia może być fałszem. Przy rejestracji
    usługa i tak wymaga prawdy. Nazwy pól są po polsku, bo idą w JSON.
    """

    nazwa: str
    haslo: str
    potwierdzenie_celu: bool = False


class GuessBody(BaseModel):
    """Wybór figur albo jawny brak rozpoznania.

    `figury` są identyfikatorami `source_id`. `brak_rozpoznania` jest prawdą
    tylko razem z pustą listą.
    """

    figury: list[str]
    brak_rozpoznania: bool = False


class QuizAnswer(BaseModel):
    """Jedno wskazanie: pytanie i identyfikator wybranej nazwy."""

    pytanie_id: str
    id_figury: str


class QuizAnswersBody(BaseModel):
    """Wszystkie odpowiedzi jednego quizu, wysyłane jednym żądaniem."""

    odpowiedzi: list[QuizAnswer]


def require_account(request: Request, db: Session = Depends(db_session)) -> Account:
    """Wpuszcza dalej tylko żądanie z ważnym ciasteczkiem sesji.

    Brak sesji kończy się kodem `NO_SESSION` i nie wykonuje operacji,
    która miałaby zapisać zdjęcie albo odczytać cudzy wynik.
    """

    return account_from_request(db, request)


def _session_row(db: Session, request: Request) -> UserSession:
    """Znajduje wiersz sesji po ciasteczku. Nie przedłuża terminu drugi raz.

    Wołane przy wylogowaniu, gdy konto zostało już sprawdzone w tym samym
    żądaniu. Szuka tego samego identyfikatora.
    """

    raw = request.cookies.get(COOKIE_NAME, "")
    try:
        session_id = uuid.UUID(raw)
    except ValueError as error:
        raise ServiceError(401, "NO_SESSION", sentence("NO_SESSION")) from error
    user_session = db.get(UserSession, session_id)
    if user_session is None:
        raise ServiceError(401, "NO_SESSION", sentence("NO_SESSION"))
    return user_session


@router.post("/konta", status_code=201)
def register(body: AccountBody, db: Session = Depends(db_session)) -> dict:
    """Zakłada konto. Nie otwiera sesji. Hasło nie wraca w odpowiedzi."""

    account = create_account(db, body.nazwa, body.haslo, body.potwierdzenie_celu)
    return {"nazwa": account.name}


@router.post("/sesje", status_code=201)
def login(body: AccountBody, response: Response, db: Session = Depends(db_session)) -> dict:
    """Otwiera sesję i ustawia ciasteczko. Złe dane dają 401 bez wskazówki, co poprawić."""

    user_session = open_session(db, body.nazwa, body.haslo)
    set_cookie(response, user_session.id)
    account = db.get(Account, user_session.account_id)
    return {"nazwa": account.name if account else ""}


@router.delete("/sesje/biezaca", status_code=204)
def logout(
    request: Request,
    account: Account = Depends(require_account),
    db: Session = Depends(db_session),
) -> Response:
    """Unieważnia bieżącą sesję i kasuje ciasteczko. Inne sesje tego konta zostają."""

    del account
    close_session(db, _session_row(db, request))
    outgoing = Response(status_code=204)
    clear_cookie(outgoing)
    return outgoing


@router.get("/konta/biezace")
def current_account(account: Account = Depends(require_account), db: Session = Depends(db_session)) -> dict:
    """Zwraca nazwę zalogowanego konta oraz liczby odkryć i zadań.

    Służy ekranowi konta. Nie zwraca hasła ani skrótu.
    """

    task_count = int(
        db.scalar(select(func.count()).select_from(Task).where(Task.account_id == account.id)) or 0
    )
    return {
        "nazwa": account.name,
        "liczba_odkryc": count_discoveries(db, account.id),
        "liczba_zadan": task_count,
    }


@router.delete("/konta/biezace", status_code=204)
def remove_account(
    account: Account = Depends(require_account),
    db: Session = Depends(db_session),
) -> Response:
    """Kasuje konto i dane nauki, czyści ciasteczko. Stare hasło przestaje działać."""

    delete_account(db, account)
    outgoing = Response(status_code=204)
    clear_cookie(outgoing)
    return outgoing


@router.post("/zadania", status_code=201)
async def create_task(
    obraz: UploadFile = File(...),
    x_korelacja: str | None = Header(None, alias="X-Korelacja"),
    account: Account = Depends(require_account),
    db: Session = Depends(db_session),
) -> dict:
    """Przyjmuje plik, zapisuje zadanie w kolejce i zwraca identyfikator, zanim powstanie rysunek."""

    data = await obraz.read(MAX_BYTES + 1)
    task = accept_photo(db, account, data, x_korelacja)
    return {"zadanie_id": str(task.id), "stan": task.state, "komunikat": sentence("PRZYJETE")}


@router.get("/zadania")
def task_list(
    od: int = Query(0),
    account: Account = Depends(require_account),
    db: Session = Depends(db_session),
) -> dict:
    """Zwraca stronę historii zdjęć tego konta. Parametr `od` jest liczbą pominiętych wierszy."""

    return list_tasks(db, account, od)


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


@router.post("/zadania/{zadanie_id}/przypuszczenie")
def guess(
    zadanie_id: uuid.UUID,
    body: GuessBody,
    account: Account = Depends(require_account),
    db: Session = Depends(db_session),
) -> dict:
    """Zapisuje przypuszczenie jeden raz. Nie zmienia listy figur z rozpoznawania."""

    save_guess(db, account, zadanie_id, body.figury, body.brak_rozpoznania)
    return {"zadanie_id": str(zadanie_id), "zapisane": True}


@router.delete("/zadania/{zadanie_id}", status_code=204)
def remove_task(
    zadanie_id: uuid.UUID,
    account: Account = Depends(require_account),
    db: Session = Depends(db_session),
) -> Response:
    """Usuwa zdjęcie i wynik. Odkrycie zostaje."""

    delete_task(db, account, zadanie_id)
    return Response(status_code=204)


@router.get("/zadania/{zadanie_id}/obraz")
def image(
    zadanie_id: uuid.UUID,
    account: Account = Depends(require_account),
    db: Session = Depends(db_session),
) -> Response:
    """Oddaje kadr JPEG, do którego pasują współrzędne nakładki."""

    payload = image_bytes(db, account, zadanie_id)
    return Response(content=payload, media_type="image/jpeg")


@router.get("/glosariusz")
def glossary_route(account: Account = Depends(require_account), db: Session = Depends(db_session)) -> dict:
    """Zwraca 88 figur, schemat każdej i to, które są odkryte."""

    return glossary(db, account)


@router.get("/samouczki/{identyfikator:path}")
def tutorial_route(identyfikator: str, account: Account = Depends(require_account)) -> dict:
    """Zwraca samouczek figury. Konto jest wymagane, odkrycie nie jest."""

    del account
    return tutorial(identyfikator)


@router.post("/quizy", status_code=201)
def quiz_start(account: Account = Depends(require_account), db: Session = Depends(db_session)) -> dict:
    """Losuje quiz katalogowy. W odpowiedzi nie ma pola poprawnej figury."""

    return start_quiz(db, account)


@router.post("/quizy/{quiz_id}/odpowiedzi")
def quiz_answers(
    quiz_id: uuid.UUID,
    body: QuizAnswersBody,
    account: Account = Depends(require_account),
    db: Session = Depends(db_session),
) -> dict:
    """Ocenia odpowiedzi i zapisuje wynik. Odkryć nie zmienia."""

    return grade_quiz(db, account, quiz_id, [item.model_dump() for item in body.odpowiedzi])


@router.get("/historia-nauki")
def history_route(account: Account = Depends(require_account), db: Session = Depends(db_session)) -> dict:
    """Zwraca odkrycia i zakończone quizy tego konta."""

    return learning_history(db, account)


@router.get("/health/live")
def live() -> dict:
    """Mówi, że proces odpowiada. Nie sprawdza bazy i nie wymaga sesji."""

    return {"stan": "zyje"}


@router.get("/health/ready")
def ready() -> dict:
    """Mówi, że baza wykonuje zapytanie. Bez sesji. Przy braku bazy zwraca 503."""

    if not database_is_ready():
        raise ServiceError(503, "INTERNAL", "Baza nie odpowiada.")
    return {"stan": "gotowe"}
