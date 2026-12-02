"""Zdania, które uczeń czyta przy kodzie zakończenia albo odmowy.

Słownik jest jedynym miejscem tych zdań. Trasa i ekran nie składają ich
z nazwy wyjątku. Zdanie nie zawiera ścieżki na dysku ani nazwy błędu programu.
"""

SENTENCES: dict[str, str] = {
    "FILE_TOO_LARGE": "Zdjęcie przekracza dopuszczalny rozmiar.",
    "UNSUPPORTED_FORMAT": "Ten format pliku nie jest przyjmowany.",
    "UNREADABLE_IMAGE": "Pliku nie da się odczytać jako zdjęcia.",
    "INVALID_CREDENTIALS": "Nazwa albo hasło nie pasuje.",
    "NO_SESSION": "Brak ważnej sesji.",
    "FORBIDDEN": "To nie jest zasób tego konta.",
    "LOCKED": "Samouczek tej figury jest dostępny po odkryciu.",
    "NOT_FOUND": "Nie ma takiego zasobu.",
    "IDENTIFIER_TAKEN": "Ten identyfikator jest już zajęty.",
    "NOT_READY": "Wynik jeszcze nie jest gotowy.",
    "GUESS_REQUIRED": "Najpierw zapisz przypuszczenie.",
    "GUESS_LOCKED": "Przypuszczenie jest już zapisane.",
    "UNKNOWN_FIGURE": "Nieznana figura.",
    "NO_PHOTO": "Nie ma jeszcze zdjęcia z figurą do tego quizu.",
    "TOO_FEW_POINTS": "Na zdjęciu jest za mało punktów, żeby złożyć figurę.",
    "NO_TRIANGLE": "Żadna figura nie złożyła trzech punktów do sprawdzenia.",
    "NO_POSE": "Układ gwiazd nie przeszedł progu zgodności z katalogiem.",
    "POSE_CONFLICT": "Kadr pasuje do dwóch niezgodnych położeń nieba. Nakładka nie została narysowana.",
    "NO_CAMERA": "W zdjęciu brakuje ogniskowej albo poziomego pola widzenia. Skala nie została odgadnięta.",
    "BAD_PROFILE": "Profil barwny nie jest sRGB ani Display P3 albo obraz jest już liniowy. Pomiar został pominięty.",
    "NARROW_FRAME": "Kadr jest za wąski. Większość jednej figury na nim jest, a innej figury nie znaleziono.",
    "TIMEOUT": "Analiza trwała zbyt długo i została przerwana.",
    "RECOGNIZER_UNAVAILABLE": "Usługa rozpoznawania nie odpowiedziała.",
    "INTERNAL": "Analizy nie udało się dokończyć.",
    "RATE_LIMITED": "Za dużo prób. Spróbuj później.",
    "HASLO_ZA_SLABE": "Hasło musi mieć co najmniej 10 znaków, nie więcej niż 72 bajty i nie może być takie samo jak nazwa konta.",
    "NAZWA_NIEPOPRAWNA": "Nazwa ma mieć od 3 do 32 znaków: litery, cyfry i pojedyncze kreski wewnątrz.",
    "POTWIERDZENIE_WYMAGANE": "Najpierw potwierdź, że zapoznałeś się z zasadami.",
    "KORELACJA_WYMAGANA": "Brakuje identyfikatora korelacji albo nie jest on identyfikatorem UUID wersji 4.",
    "QUIZ_ZAKONCZONY": "Ten quiz jest już zakończony.",
    "NIEPELNE_ODPOWIEDZI": "Trzeba odpowiedzieć na każde pytanie tego quizu.",
    "ODPOWIEDZ_POZA_PYTANIEM": "Ta nazwa nie jest jedną z czterech odpowiedzi tego pytania.",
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
