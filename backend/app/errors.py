"""Odmowa, którą trasa zamienia na JSON z polami `kod` i `komunikat`.

Wyjątek niesie status HTTP i zdanie po polsku. Nie niesie ścieżki pliku,
treści bazy ani nazwy wyjątku Pythona. Uczeń czyta tylko `komunikat`.
"""


class ServiceError(Exception):
    """Jedna odmowa albo jedno zakończenie opisane kodem maszynowym.

    `status` jest kodem HTTP. `code` jest stałym napisem, na przykład
    `NO_SESSION`. `message` jest zdaniem po polsku, gotowym do pokazania.
    Trasa nie dokleja do niego szczegółów wyjątku.
    """

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
