"""Liczby wersji pierwszej, wzięte z zestawu parametrów P1.

Żadna z tych liczb nie jest czytana ze środowiska. Zmiana progu wymagałaby
nowej wersji specyfikacji, więc proces nie ma przełącznika, który cicho
podstawiłby inny zestaw.
"""

# Największy plik przyjmowany do kolejki, w bajtach. 20 MiB.
MAX_BYTES = 20971520

# Najdłuższy bok zdjęcia po odczytaniu nagłówka, w pikselach.
MAX_EDGE_PX = 8192

# Po tylu sekundach w stanie W_TOKU zadanie kończy się kodem TIMEOUT.
TIMEOUT_SECONDS = 120

# Ile razy wolno podjąć to samo zadanie, zanim awaria staje się NIEPOWODZENIE.
MAX_ATTEMPTS = 3

# Sesja wygasa po tylu dniach bez żądania.
IDLE_DAYS = 365

# Sesja wygasa po tylu dniach od utworzenia, nawet gdy uczeń jest aktywny.

# Nazwa ciasteczka z identyfikatorem sesji. Ciasteczko nie zawiera hasła.
COOKIE_NAME = "cd_sesja"

# Hasło krótsze niż ta liczba znaków jest odrzucane.

# bcrypt przyjmuje co najwyżej 72 bajty UTF-8. Dłuższe hasło jest odrzucane,
# zamiast być ucinane w milczeniu.

# Segment celu pliku w ścieżce users/{id}/zdjecie/{nazwa}. Słowo jest wartością
# wymaganą przez specyfikację, nie angielskim identyfikatorem.
FILE_PURPOSE = "zdjecie"

STATE_QUEUED = "W_KOLEJCE"
STATE_RUNNING = "W_TOKU"
STATE_DONE = "ZAKONCZONE"
STATE_FAILED = "NIEPOWODZENIE"
