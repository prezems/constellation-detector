"""Proces HTTP. Strona ucznia i API stoją za jednym adresem w kompozycji.

Ten moduł nie publikuje osobnego serwisu rozpoznawania. Rozpoznawanie
jest funkcją wołaną w wątku kolejki. PostgreSQL nie jest wystawiany
na interfejs sieci lokalnej. Wystawiony jest tylko port strony.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from app.catalog import load_catalog
from app.database import create_tables, session_factory
from app.errors import ServiceError
from app.settings import settings
from app.routes import router
from app.worker import resume_interrupted, start_worker, stop_worker

_LOG = logging.getLogger("app")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> Iterator[None]:
    """Tworzy tabele, wznawia przerwaną kolejkę i uruchamia wątek, jeśli jest włączony.

    Przy starcie wypisuje port, pod którym komputer ma być widoczny w sieci
    lokalnej. Adres karty sieciowej dopisuje skrypt uruchomienia, bo proces
    w kontenerze widzi inną sieć niż telefon.
    """

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    create_tables()
    load_catalog()
    db = session_factory()()
    try:
        resume_interrupted(db)
    finally:
        db.close()
    port = settings().host_port
    addresses = [item.strip() for item in os.environ.get("LAN_ADRESY", "").split(",") if item.strip()]
    if addresses:
        for address in addresses:
            _LOG.info("Adres w sieci lokalnej: http://%s:%s", address, port)
    else:
        _LOG.info(
            "Strona i API są na porcie %s wszystkich interfejsów komputera. "
            "W telefonie, w tej samej sieci, otwórz http://<adres-ipv4-komputera>:%s",
            port,
            port,
        )
    if settings().worker_enabled:
        start_worker()
    try:
        yield
    finally:
        stop_worker()


def _mount_page(application: FastAPI) -> None:
    """Podpina zbudowaną stronę, gdy środowisko podaje `STRONA_KATALOG`.

    W kompozycji stronę podaje nginx, więc ta funkcja nic nie dopina.
    Lokalny start bez Dockera podaje katalog `frontend/dist` i jeden port.
    Nieznana ścieżka strony wraca do `index.html`. Ścieżka pod `cd/` zostaje
    odmową API, a nie stroną. Ścieżka wychodząca poza katalog strony też
    wraca do `index.html`, a nie do pliku spoza katalogu.
    """

    raw = os.environ.get("STRONA_KATALOG", "").strip()
    if not raw:
        return
    directory = Path(raw).resolve()
    index = directory / "index.html"

    @application.get("/", include_in_schema=False)
    def home() -> FileResponse:
        """Oddaje `index.html`. Brak pliku jest odmową `NOT_FOUND`."""

        from app.messages import sentence

        if not index.is_file():
            raise ServiceError(404, "NOT_FOUND", sentence("NOT_FOUND"))
        return FileResponse(index)

    @application.get("/{full_path:path}", include_in_schema=False)
    def page(full_path: str) -> FileResponse:
        """Oddaje plik strony albo `index.html` dla trasy przeglądarki.

        Żądanie pod `/cd/` nie jest stroną. Brak `index.html` jest odmową
        `NOT_FOUND`, bo wtedy nie ma czego pokazać.
        """

        from app.messages import sentence

        if full_path == "cd" or full_path.startswith("cd/"):
            raise ServiceError(404, "NOT_FOUND", sentence("NOT_FOUND"))
        if not index.is_file():
            raise ServiceError(404, "NOT_FOUND", sentence("NOT_FOUND"))
        candidate = (directory / full_path).resolve()
        if candidate.is_file() and (candidate == directory or directory in candidate.parents):
            return FileResponse(candidate)
        return FileResponse(index)


app = FastAPI(title="Gwiazdozbiory", lifespan=lifespan)
app.include_router(router, prefix="/cd/v1")
_mount_page(app)


@app.exception_handler(ServiceError)
async def handle_service_error(_request: Request, error: ServiceError) -> JSONResponse:
    """Zamienia odmowę usługi na JSON z kodem i polskim zdaniem.

    Do treści nie wchodzi ścieżka pliku ani nazwa wyjątku programowego.
    Klucze `kod` i `komunikat` są nazwami kontraktu, nie zmiennymi.
    """

    return JSONResponse(status_code=error.status, content={"kod": error.code, "komunikat": error.message})
