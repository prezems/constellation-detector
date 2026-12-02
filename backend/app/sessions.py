"""Zakładanie konta, sesja w ciasteczku i usunięcie konta.

Ciasteczko nazywa się `cd_sesja`. Wartością jest identyfikator wiersza sesji.
Nie ma flagi `Secure`, bo telefon w sieci lokalnej otwiera zwykły adres HTTP.
Są flagi `HttpOnly` i `SameSite=Lax`, więc skrypt strony nie czyta ciasteczka,
a obce witryny nie wysyłają go przy swoim żądaniu.
"""

from __future__ import annotations

import uuid
from datetime import timedelta

from fastapi import Request, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.clock import as_aware, now
from app.constants import ABSOLUTE_DAYS, COOKIE_NAME, IDLE_DAYS
from app.errors import ServiceError
from app.files import delete_bytes
from app.messages import sentence
from app.models import Account, Discovery, Task, UserSession
from app.security import (
    hash_password,
    name_is_valid,
    new_id,
    normalize_name,
    password_is_valid,
    password_matches,
)


def create_account(db: Session, name: str, password: str, purpose_confirmed: bool) -> Account:
    """Tworzy puste konto i zatwierdza zapis.

    Odmowa następuje przed wstawieniem wiersza: brak potwierdzenia zasad,
    zła nazwa, słabe hasło albo nazwa już zajęta po `casefold`. Nowe konto
    nie ma sesji, zadań, odkryć ani quizów. Hasło do bazy nie wchodzi.
    """

    if purpose_confirmed is not True:
        raise ServiceError(400, "POTWIERDZENIE_WYMAGANE", sentence("POTWIERDZENIE_WYMAGANE"))
    if not name_is_valid(name):
        raise ServiceError(400, "NAZWA_NIEPOPRAWNA", sentence("NAZWA_NIEPOPRAWNA"))
    if not password_is_valid(password, name):
        raise ServiceError(400, "HASLO_ZA_SLABE", sentence("HASLO_ZA_SLABE"))
    normalized = normalize_name(name)
    taken = db.scalar(select(Account.id).where(Account.normalized_name == normalized))
    if taken is not None:
        raise ServiceError(409, "IDENTIFIER_TAKEN", sentence("IDENTIFIER_TAKEN"))
    account = Account(
        id=new_id(),
        name=name,
        normalized_name=normalized,
        password_hash=hash_password(password),
        account_purpose_confirmed=True,
        created_at=now(),
    )
    db.add(account)
    db.commit()
    return account


def open_session(db: Session, name: str, password: str) -> UserSession:
    """Tworzy sesję, gdy nazwa i hasło pasują do jednego konta.

    Zła nazwa i złe hasło dają to samo zdanie. Odpowiedź nie mówi, którego
    z tych dwóch brakuje. Sesja żyje 30 dni bez żądania i co najwyżej 90 dni
    od utworzenia.
    """

    account = db.scalar(select(Account).where(Account.normalized_name == normalize_name(name or "")))
    if account is None or not password_matches(password or "", account.password_hash):
        raise ServiceError(401, "INVALID_CREDENTIALS", sentence("INVALID_CREDENTIALS"))
    moment = now()
    user_session = UserSession(
        id=new_id(),
        account_id=account.id,
        created_at=moment,
        last_seen_at=moment,
        idle_expires_at=moment + timedelta(days=IDLE_DAYS),
        absolute_expires_at=moment + timedelta(days=ABSOLUTE_DAYS),
    )
    db.add(user_session)
    db.commit()
    return user_session


def set_cookie(response: Response, session_id: uuid.UUID) -> None:
    """Wpisuje identyfikator sesji do ciasteczka odpowiedzi.

    `httponly` zamyka je przed skryptem strony. `samesite=lax` wysyła je
    przy wejściu na ten adres z linku, a nie przy obcym formularzu.
    `secure` jest fałszem, bo adres w sieci lokalnej jest adresem HTTP.
    Ścieżka ciasteczka to cały serwer, bo strona i API mają ten sam adres.
    """

    response.set_cookie(
        key=COOKIE_NAME,
        value=str(session_id),
        httponly=True,
        samesite="lax",
        secure=False,
        path="/",
        max_age=ABSOLUTE_DAYS * 24 * 3600,
    )


def clear_cookie(response: Response) -> None:
    """Usuwa ciasteczko sesji z przeglądarki. Nie odwołuje się do hasła."""

    response.delete_cookie(key=COOKIE_NAME, path="/", httponly=True, samesite="lax")


def close_session(db: Session, user_session: UserSession) -> None:
    """Kasuje wiersz sesji. Poprzednie ciasteczko przestaje być ważne."""

    db.delete(user_session)
    db.commit()


def delete_account(db: Session, account: Account) -> None:
    """Kasuje konto, sesje, zadania, odkrycia, quizy i pliki zdjęć.

    Najpierw schodzą pliki, potem wiersz konta. Kaskada w bazie zabiera
    wiersze zależne. Operacji nie da się cofnąć przez API. Ta sama nazwa
    może zostać założona później jako puste konto, bo wiersz znika.
    """

    tasks = list(db.scalars(select(Task).where(Task.account_id == account.id)))
    for task in tasks:
        delete_bytes(task.logical_path)
    db.delete(account)
    db.commit()


def set_password_as_operator(db: Session, name: str, password: str) -> None:
    """Podmienia skrót hasła istniejącego konta. Nie tworzy sesji.

    Woła to lokalne polecenie operatora, nie trasa HTTP. Stare hasło
    przestaje pasować. Nowe hasło przechodzi tę samą kontrolę długości
    co przy rejestracji. Brak konta jest odmową `NOT_FOUND`.
    """

    if not name_is_valid(name):
        raise ServiceError(400, "NAZWA_NIEPOPRAWNA", sentence("NAZWA_NIEPOPRAWNA"))
    if not password_is_valid(password, name):
        raise ServiceError(400, "HASLO_ZA_SLABE", sentence("HASLO_ZA_SLABE"))
    account = db.scalar(select(Account).where(Account.normalized_name == normalize_name(name)))
    if account is None:
        raise ServiceError(404, "NOT_FOUND", sentence("NOT_FOUND"))
    account.password_hash = hash_password(password)
    db.commit()


def account_from_request(db: Session, request: Request) -> Account:
    """Zwraca konto ciasteczka albo odmawia kodem `NO_SESSION`.

    Brak ciasteczka, zły identyfikator, brak wiersza i sesja po terminie
    dają to samo zdanie. Sesja po terminie jest kasowana. Przy ważnej sesji
    przesuwa się termin bezczynności. Termin bezwzględny zostaje.
    """

    raw = request.cookies.get(COOKIE_NAME)
    if not raw:
        raise ServiceError(401, "NO_SESSION", sentence("NO_SESSION"))
    try:
        session_id = uuid.UUID(raw)
    except ValueError as error:
        raise ServiceError(401, "NO_SESSION", sentence("NO_SESSION")) from error
    user_session = db.get(UserSession, session_id)
    if user_session is None:
        raise ServiceError(401, "NO_SESSION", sentence("NO_SESSION"))
    moment = now()
    idle_deadline = as_aware(user_session.idle_expires_at)
    absolute_deadline = as_aware(user_session.absolute_expires_at)
    if moment > absolute_deadline or moment > idle_deadline:
        db.delete(user_session)
        db.commit()
        raise ServiceError(401, "NO_SESSION", sentence("NO_SESSION"))
    user_session.last_seen_at = moment
    user_session.idle_expires_at = moment + timedelta(days=IDLE_DAYS)
    db.commit()
    account = db.get(Account, user_session.account_id)
    if account is None:
        raise ServiceError(401, "NO_SESSION", sentence("NO_SESSION"))
    return account


def count_discoveries(db: Session, account_id: uuid.UUID) -> int:
    """Zwraca liczbę figur odkrytych na tym koncie."""

    return int(
        db.scalar(select(func.count()).select_from(Discovery).where(Discovery.account_id == account_id)) or 0
    )
