"""Odmowa, którą trasa zamienia na JSON z polami `kod` i `komunikat`."""


class ServiceError(Exception):
    """Admowa albo zakończenie opisane kodem maszynowym."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
