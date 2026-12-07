"""Proces HTTP. Strona ucznia i API stoją za jednym adresem w kompozycji.

Ten moduł nie publikuje osobnego serwisu rozpoznawania. Rozpoznawanie
jest funkcją wołaną w wątku kolejki. PostgreSQL nie jest wystawiany
na interfejs sieci lokalnej. Wystawiony jest tylko port strony.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.database import create_tables, session_factory
from app.errors import ServiceError
from app.settings import settings
from app.routes import router
from app.worker import resume_interrupted, start_worker, stop_worker


@asynccontextmanager
async def lifespan(_app: FastAPI) -> Iterator[None]:
    """Tworzy tabele, wznawia przerwaną kolejkę i uruchamia wątek, jeśli jest włączony.

    Przy starcie wypisuje port, pod którym komputer ma być widoczny w sieci
    lokalnej. Adres karty sieciowej dopisuje skrypt uruchomienia, bo proces
    w kontenerze widzi inną sieć niż telefon.
    """

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    create_tables()
    db = session_factory()()
    try:
        resume_interrupted(db)
    finally:
        db.close()
    if settings().worker_enabled:
        start_worker()
    try:
        yield
    finally:
        stop_worker()


app = FastAPI(title="Gwiazdozbiory", lifespan=lifespan)
app.include_router(router, prefix="/cd/v1")


@app.exception_handler(ServiceError)
async def handle_service_error(_request: Request, error: ServiceError) -> JSONResponse:
    """Zamienia odmowę usługi na JSON z kodem i polskim zdaniem.

    Do treści nie wchodzi ścieżka pliku ani nazwa wyjątku programowego.
    Klucze `kod` i `komunikat` są nazwami kontraktu, nie zmiennymi.
    """

    return JSONResponse(status_code=error.status, content={"kod": error.code, "komunikat": error.message})
