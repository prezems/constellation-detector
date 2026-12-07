"""Zdania, które uczeń czyta przy kodzie zakończenia albo odmowy.

Słownik jest jedynym miejscem tych zdań. Trasa i ekran nie składają ich
z nazwy wyjątku. Zdanie nie zawiera ścieżki na dysku ani nazwy błędu programu.
"""

SENTENCES: dict[str, str] = {
    "FILE_TOO_LARGE": "Zdjęcie przekracza dopuszczalny rozmiar.",
    "UNSUPPORTED_FORMAT": "Ten format pliku nie jest przyjmowany.",
    "UNREADABLE_IMAGE": "Pliku nie da się odczytać jako zdjęcia.",
    "NO_SESSION": "Brak ważnej sesji.",
    "FORBIDDEN": "To nie jest zasób tego konta.",
    "NOT_FOUND": "Nie ma takiego zasobu.",
    "NOT_READY": "Wynik jeszcze nie jest gotowy.",
    "TOO_FEW_POINTS": "Na zdjęciu jest za mało punktów, żeby złożyć figurę.",
    "NO_POSE": "Układ gwiazd nie przeszedł progu zgodności z katalogiem.",
    "NO_CAMERA": "W zdjęciu brakuje ogniskowej albo poziomego pola widzenia. Skala nie została odgadnięta.",
    "TIMEOUT": "Analiza trwała zbyt długo i została przerwana.",
    "INTERNAL": "Analizy nie udało się dokończyć.",
    "PRZYJETE": "Zdjęcie zostało przyjęte. Rysunek powstanie później.",
    "W_TOKU": "Zdjęcie jest analizowane.",
    "FIGURY_NARYSOWANE": "Na tym zdjęciu narysowano figury.",
}


def sentence(code: str) -> str:
    """Zwraca polskie zdanie przypisane do kodu.

    Nieznany kod dostaje zdanie o niedokończonej analizie, a nie sam kod.
    Uczeń nie widzi wtedy nazwy, której nie ma w słowniku.
    """

    return SENTENCES.get(code, SENTENCES["INTERNAL"])
