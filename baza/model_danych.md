# Model danych

Ten plik opisuje tabele aplikacji ucznia. Jest czytelny bez innych notatek. Bajty zdjęcia nie są kolumną. Leżą na dysku pod ścieżką z `task.logical_path`. Odpowiednik SQL jest w `baza/schemat.sql`. Zachowanie przy usunięciu i restarcie jest w `baza/dokumentacja.md`.

Nazwy tabel i kolumn są po angielsku. Identyfikatory figur mają postać tekstu katalogu, na przykład `CON western Ori`.

```mermaid
erDiagram
  account ||--o{ user_session : has
  account ||--o{ task : has
  account ||--o{ discovery : has
  account ||--o{ quiz : has
  task ||--o| guess : has
  guess ||--o{ guess_figure : contains
  task ||--o{ result_figure : has
  result_figure ||--o{ result_point : has
  result_figure ||--o{ result_segment : has
  quiz ||--|{ quiz_question : has
  discovery }o--o| task : caused_by
```

Czasy są znacznikami z strefą (`TIMESTAMPTZ`). Identyfikatory są UUID wersji 4, poza kluczem odkrycia i kluczem figury w przypuszczeniu.

## `account`

Jedno konto ucznia.

| Kolumna | Typ | Znaczenie |
| --- | --- | --- |
| `id` | UUID, klucz | Identyfikator konta. Wchodzi do ścieżki pliku. |
| `name` | tekst do 32 znaków | Nazwa wpisana przy rejestracji. |
| `normalized_name` | tekst do 32 znaków, unikalny | Ta sama nazwa po `casefold`. Służy do unikalności bez względu na wielkość liter. |
| `password_hash` | tekst | Skrót bcrypt. Hasło nie jest zapisywane. |
| `account_purpose_confirmed` | prawda albo fałsz | Prawda, gdy rejestracja przysłała potwierdzenie zapoznania się z zasadami. Bez tego potwierdzenia konto nie powstaje. |
| `created_at` | czas | Moment utworzenia konta. |

## `user_session`

Jedno wejście. Tabela nazywa się `user_session`, żeby nie myliła się ze słowem sesji w SQLAlchemy.

| Kolumna | Typ | Znaczenie |
| --- | --- | --- |
| `id` | UUID, klucz | Wartość ciasteczka `cd_sesja`. |
| `account_id` | UUID, klucz obcy do `account`, kasowanie kaskadowe | Konto tej sesji. |
| `created_at` | czas | Początek sesji. Od niego liczy się termin bezwzględny. |
| `last_seen_at` | czas | Ostatnie żądanie z tym ciasteczkiem. |
| `idle_expires_at` | czas | Koniec sesji bez żądania. Przesuwa się przy każdym żądaniu, o 30 dni. |
| `absolute_expires_at` | czas | Koniec sesji bez względu na aktywność. 90 dni od `created_at`. Nie przesuwa się. |

Indeks: `user_session_account_id`.

## `task`

Jedno przyjęte zdjęcie i jego analiza.

| Kolumna | Typ | Znaczenie |
| --- | --- | --- |
| `id` | UUID, klucz | Identyfikator zadania w adresie HTTP. |
| `account_id` | UUID, klucz obcy, kasowanie kaskadowe | Właściciel. |
| `state` | tekst do 16 znaków | `W_KOLEJCE`, `W_TOKU`, `ZAKONCZONE` albo `NIEPOWODZENIE`. |
| `code` | tekst do 64 znaków albo pusty | Kod zakończenia albo niepowodzenia. Przy narysowanych figurach pusty. |
| `correlation_id` | UUID | Identyfikator z nagłówka `X-Korelacja`. Nie jest nazwą pliku. |
| `logical_path` | tekst | Ścieżka `users/{konto}/zdjecie/{plik}`. |
| `width` | liczba całkowita albo pusta | Szerokość kadru do rysowania, w pikselach. |
| `height` | liczba całkowita albo pusta | Wysokość kadru. |
| `overlay_empty` | prawda, fałsz albo puste | Puste, zanim analiza się skończy. Prawda, gdy zakończenie nie ma figur. |
| `has_image` | prawda albo fałsz | Prawda, gdy na dysku leży kadr JPEG, który wolno oddać przeglądarce. |
| `attempt_count` | liczba całkowita | Ile razy zadanie weszło w `W_TOKU`. |
| `started_at` | czas albo pusty | Początek ostatniego podjęcia. Pusty w kolejce. |
| `created_at` | czas | Przyjęcie pliku. |
| `finished_at` | czas albo pusty | Koniec analizy albo niepowodzenia. |

Indeksy: `(account_id, created_at)` i `(state, created_at)`.

## `guess`

Jednorazowe przypuszczenie. Kluczem jest `task_id`, więc drugiego wiersza dla tego zadania nie da się wstawić.

| Kolumna | Typ | Znaczenie |
| --- | --- | --- |
| `task_id` | UUID, klucz i klucz obcy do `task`, kasowanie kaskadowe | Zadanie. |
| `explicitly_empty` | prawda albo fałsz | Prawda, gdy uczeń zaznaczył brak rozpoznania. Wtedy nie ma wierszy w `guess_figure`. |
| `created_at` | czas | Moment zapisu. |

## `guess_figure`

Jedna figura wskazana w przypuszczeniu.

| Kolumna | Typ | Znaczenie |
| --- | --- | --- |
| `task_id` | UUID, część klucza, klucz obcy do `guess` | Przypuszczenie. |
| `figure_id` | tekst, część klucza | Identyfikator katalogu, na przykład `CON western Ori`. |

## `result_figure`

Jedna figura narysowana na zadaniu.

| Kolumna | Typ | Znaczenie |
| --- | --- | --- |
| `id` | UUID, klucz | Identyfikator wiersza. |
| `task_id` | UUID, klucz obcy, kasowanie kaskadowe | Zadanie. |
| `identifier` | tekst | Identyfikator katalogu. |
| `name` | tekst | Nazwa z katalogu, na przykład Orion. |
| `position` | liczba całkowita | Kolejność z modułu rozpoznawania, od zera. Unikalna w zadaniu. |

## `result_point`

Wierzchołek figury w pikselach kadru. Oś `x` rośnie w prawo, oś `y` w dół, początek jest w lewym górnym rogu.

| Kolumna | Typ | Znaczenie |
| --- | --- | --- |
| `id` | UUID, klucz | Identyfikator wiersza. |
| `figure_id` | UUID, klucz obcy do `result_figure`, kasowanie kaskadowe | Figura. |
| `position` | liczba całkowita | Pozycja na liście punktów, od zera. Unikalna w figurze. |
| `x` | liczba | Piksel w poziomie. |
| `y` | liczba | Piksel w pionie. |
| `hip` | liczba całkowita | Numer gwiazdy w katalogu Hipparcosa. Do przeglądarki nie idzie jako napis przy gwieździe. |
| `inferred` | prawda albo fałsz | Prawda, gdy punkt pochodzi z katalogu, a nie z pomiaru na zdjęciu. |
| `detection_index` | liczba całkowita albo pusta | Numer wiersza detekcji. Pusty przy punkcie wnioskowanym. Nie jest wysyłany do przeglądarki. |

## `result_segment`

Odcinek łamanej. Końce są pozycjami w punktach tej samej figury, nie numerami Hipparcosa.

| Kolumna | Typ | Znaczenie |
| --- | --- | --- |
| `id` | UUID, klucz | Identyfikator wiersza. |
| `figure_id` | UUID, klucz obcy, kasowanie kaskadowe | Figura. |
| `index_a` | liczba całkowita | Pozycja pierwszego końca. |
| `index_b` | liczba całkowita | Pozycja drugiego końca. |
| `dashed` | prawda albo fałsz | Prawda, gdy linia ma być przerywana. |

## `discovery`

Figura trafiona przypuszczeniem i narysowana na zdjęciu tego konta. Drugi wiersz tej samej pary nie powstaje.

| Kolumna | Typ | Znaczenie |
| --- | --- | --- |
| `account_id` | UUID, część klucza, klucz obcy, kasowanie kaskadowe | Konto. |
| `figure_id` | tekst, część klucza | Identyfikator katalogu. |
| `task_id` | UUID albo pusty, klucz obcy do `task`, przy kasowaniu zadania staje się pusty | Analiza, która odkryła figurę. Po usunięciu zdjęcia puste. |
| `task_deleted` | prawda albo fałsz | Prawda, gdy zdjęcie odkrycia zostało usunięte. |
| `occurred_at` | czas | Moment odkrycia. |

## `quiz`

Jedno podejście do quizu katalogowego. Nie tworzy wierszy w `discovery`.

| Kolumna | Typ | Znaczenie |
| --- | --- | --- |
| `id` | UUID, klucz | Identyfikator quizu. |
| `account_id` | UUID, klucz obcy, kasowanie kaskadowe | Konto. |
| `kind` | tekst do 32 znaków | W tej wersji `katalogowy`. |
| `created_at` | czas | Start quizu. |
| `finished_at` | czas albo pusty | Moment oceny. Puste, dopóki odpowiedzi nie przyjdą. |
| `correct_count` | liczba całkowita albo pusta | Liczba trafień. Pusta przed oceną. |
| `question_count` | liczba całkowita | W tej wersji 5. |

Indeks: `(account_id, created_at)`.

## `quiz_question`

Jedno pytanie. Poprawny identyfikator zostaje tutaj i nie wchodzi do odpowiedzi rozpoczęcia quizu.

| Kolumna | Typ | Znaczenie |
| --- | --- | --- |
| `id` | UUID, klucz | Identyfikator pytania w odpowiedzi startu. |
| `quiz_id` | UUID, klucz obcy, kasowanie kaskadowe | Quiz. |
| `position` | liczba całkowita | Kolejność od zera. Unikalna w quizie. |
| `correct_figure_id` | tekst | Identyfikator poprawnej figury. |
| `choices_json` | tekst | Cztery obiekty z polami `id` i `nazwa`, w pomieszanej kolejności. |
| `diagram_json` | tekst | Obiekt z polami `punkty` i `odcinki`. Bez numeru HIP i bez nazwy. |
