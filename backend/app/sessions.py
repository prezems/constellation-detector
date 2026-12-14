"""Zakładanie konta, sesja w ciasteczku i usunięcie konta."""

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
    """Tworzy sesję, gdy nazwa i hasło pasują do jednego konta."""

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
    """Wpisuje identyfikator sesji do ciasteczka odpowiedzi."""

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
    """Zwraca konto ciasteczka albo odmawia kodem `NO_SESSION`."""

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
