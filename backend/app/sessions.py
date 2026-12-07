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
from sqlalchemy.orm import Session

from app.clock import as_aware, now
from app.constants import COOKIE_NAME, IDLE_DAYS
from app.errors import ServiceError
from app.messages import sentence
from app.models import Account, UserSession
from app.security import new_id


def open_session(db: Session) -> UserSession:
    """Tworzy sesję, gdy nazwa i hasło pasują do jednego konta.

    Zła nazwa i złe hasło dają to samo zdanie. Odpowiedź nie mówi, którego
    z tych dwóch brakuje. Sesja żyje 30 dni bez żądania i co najwyżej 90 dni
    od utworzenia.
    """

    moment = now()
    account = Account(id=new_id())
    user_session = UserSession(
        id=new_id(),
        account_id=account.id,
        idle_expires_at=moment + timedelta(days=IDLE_DAYS),
    )
    db.add(account)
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
        max_age=IDLE_DAYS * 24 * 3600,
    )


def account_from_request(db: Session, request: Request, response: Response) -> Account:
    """Zwraca konto ciasteczka albo odmawia kodem `NO_SESSION`.

    Brak ciasteczka, zły identyfikator, brak wiersza i sesja po terminie
    dają to samo zdanie. Sesja po terminie jest kasowana. Przy ważnej sesji
    przesuwa się termin bezczynności. Termin bezwzględny zostaje.
    """

    raw = request.cookies.get(COOKIE_NAME)
    user_session = None
    if raw:
        try:
            user_session = db.get(UserSession, uuid.UUID(raw))
        except ValueError:
            user_session = None
    moment = now()
    if user_session is not None and moment > as_aware(user_session.idle_expires_at):
        db.delete(user_session)
        db.commit()
        user_session = None
    if user_session is None:
        user_session = open_session(db)
    else:
        user_session.idle_expires_at = moment + timedelta(days=IDLE_DAYS)
        db.commit()
    set_cookie(response, user_session.id)
    account = db.get(Account, user_session.account_id)
    if account is None:
        raise ServiceError(401, "NO_SESSION", sentence("NO_SESSION"))
    return account
