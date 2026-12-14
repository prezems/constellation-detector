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

# Segment celu pliku w ścieżce users/{id}/zdjecie/{nazwa}.
FILE_PURPOSE = "zdjecie"

STATE_QUEUED = "W_KOLEJCE"
STATE_RUNNING = "W_TOKU"
STATE_DONE = "ZAKONCZONE"
STATE_FAILED = "NIEPOWODZENIE"
