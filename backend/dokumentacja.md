# Backend aplikacji ucznia

Ten plik opisuje proces HTTP i funkcje serwera. Czyta się go bez innych notatek z czatu. Tabele są w `baza/model_danych.md`. Każde żądanie HTTP jest w `dokumentacja/interfejsy.md`. Uruchomienie jest w `dokumentacja/uruchomienie.md`.

Serwer jest w katalogu `backend`, w pakiecie `app`. Stos to Python, FastAPI, SQLAlchemy 2, psycopg, bcrypt, Pillow i piexif. Korzeń API to `/cd/v1`. Błąd ma postać `{"kod","komunikat"}`.

Identyfikatory w kodzie są po angielsku: moduły, funkcje, klasy, tabele i kolumny. Po polsku są komentarze, opisy funkcji i zdania dla ucznia. Ścieżki HTTP i pola JSON zostają po polsku, bo tak nazywa je kontrakt wymagań. W kodzie te napisy są stałymi łańcuchami.

Rozpoznawanie nie jest osobnym mikroserwisem. Wątek w tym samym procesie woła `modul_ml.rozpoznaj_zdjecie` na całym pliku zdjęcia. Przypuszczenie ucznia nie wchodzi do tego wywołania.

Hasło nie jest zapisywane, zwracane ani dopisywane do dziennika. W bazie zostaje skrót bcrypt.

## `app.constants`

Stałe tej wersji, bez funkcji. Plik do 20 MB (`20971520` bajtów). Dłuższy bok do 8192 pikseli. Limit jednego podjęcia 120 sekund. Najwyżej 3 podjęcia. Lista zadań po 50 pozycji. Quiz ma 5 pytań. Sesja bezczynna 30 dni, bezwzględnie 90 dni. Ciasteczko nazywa się `cd_sesja`. Hasło ma co najmniej 10 znaków i co najwyżej 72 bajty. Cel pliku w ścieżce to `zdjecie`. Rodzaj quizu to `katalogowy`. Stany zadania to `W_KOLEJCE`, `W_TOKU`, `ZAKONCZONE`, `NIEPOWODZENIE`.

## `app.settings`

### `repository_root()`

Dostaje nic. Nie zmienia plików. Zwraca katalog, w którym leżą `modul_ml` i `dane`. Liczy go od położenia pliku `settings.py`: dwa katalogi w górę, a gdy tam nie ma `modul_ml`, szuka wyżej. Gdy nic nie znajdzie, zwraca kandydata dwa katalogi w górę.

### `load_settings()`

Dostaje środowisko procesu. Nie otwiera bazy. Zwraca obiekt `Settings`: adres bazy, katalog plików, czy wątek kolejki jest włączony, port hosta i korzeń repozytorium.

Brak `DATABASE_URL` daje SQLite w katalogu plików. `CD_WORKER` równe `0`, `false` albo `nie` wyłącza wątek. `PORT_HOSTA` bez ustawienia to 8080. `PLIKI_KATALOG` bez ustawienia to `backend/pliki`.

### `settings()`

Dostaje nic. Przy pierwszym użyciu woła `load_settings` i zapamiętuje wynik. Kolejne wywołania zwracają ten sam obiekt. Nie odmawia.

### `reset_settings()`

Kasuje zapamiętane ustawienia. Następne `settings()` czyta środowisko od nowa. Woła to test. Proces ucznia tego nie woła.

### `Settings.figures_path`

Zwraca `dane/figury_western.json` względem korzenia.

### `Settings.tutorials_path`

Zwraca `backend/app/tutorials.json`.

## `app.errors`

### `ServiceError`

Wyjątek odmowy. Ma status HTTP, kod i polskie zdanie. Nie niesie ścieżki dysku ani hasła. Uchwyt w `main` zamienia go na JSON.

## `app.messages`

### `sentence(code)`

Dostaje kod. Nie zmienia stanu. Zwraca polskie zdanie ze słownika. Nieznany kod dostaje zdanie „Analizy nie udało się dokończyć.”, a nie sam kod.

Słownik obejmuje kody załącznika oraz kody tej wersji: `HASLO_ZA_SLABE`, `NAZWA_NIEPOPRAWNA`, `POTWIERDZENIE_WYMAGANE`, `KORELACJA_WYMAGANA`, `QUIZ_ZAKONCZONY`, `NIEPELNE_ODPOWIEDZI`, `ODPOWIEDZ_POZA_PYTANIEM`, `PRZYJETE`, `W_TOKU`, `FIGURY_NARYSOWANE`.

Trzy zakończenia mają trzy różne zdania. Figury narysowane: „Na tym zdjęciu narysowano figury.” Pusta nakładka z kodem `NO_POSE`: „Układ gwiazd nie przeszedł progu zgodności z katalogiem.” Niedokończona analiza: „Analizy nie udało się dokończyć.” albo zdanie kodu `TIMEOUT`.

## `app.clock`

### `now()`

Zwraca bieżący czas uniwersalny ze strefą. Nie zmienia stanu.

### `as_aware(value)`

Dostaje czas. Gdy nie ma strefy, dopina strefę uniwersalną bez przesuwania wskazówki. Czas ze strefą zwraca bez zmiany. SQLite bywa oddawał czas bez strefy.

### `time_json(value)`

Zwraca czas jako tekst ISO 8601 ze strefą, na przykład `2026-11-11T20:15:00+00:00`.

## `app.security`

### `name_is_valid(name)`

Zwraca prawdę, gdy nazwa ma od 3 do 32 znaków, składa się z liter, cyfr i pojedynczych kresek wewnątrz, nie zaczyna się ani nie kończy kreską i nie ma białego znaku na brzegu. Spacja, podkreślenie i kropka nie wchodzą. Inna wartość daje fałsz. Nie rzuca wyjątku.

### `normalize_name(name)`

Zwraca `casefold` nazwy. Nie usuwa kresek.

### `password_is_valid(password, name)`

Zwraca prawdę, gdy hasło ma co najmniej 10 znaków, co najwyżej 72 bajty UTF-8 i po `casefold` nie jest równe nazwie. Inaczej fałsz.

### `hash_password(password)`

Zwraca skrót bcrypt jako tekst ASCII. Sól jest nowa przy każdym wywołaniu. Nie zapisuje hasła w dzienniku.

### `password_matches(password, password_hash)`

Zwraca prawdę, gdy hasło pasuje do skrótu. Zły zapis skrótu daje fałsz, a nie wyjątek dla ucznia.

### `new_id()`

Zwraca UUID wersji 4. Nie zawiera nazwy konta.

### `is_uuid4(text)`

Zwraca prawdę tylko dla UUID wersji 4. Inna wersja, pusty tekst i zwykły napis dają fałsz. Nie rzuca wyjątku.

## `app.database`

### `engine()`

Tworzy silnik przy pierwszym użyciu i zwraca go. SQLite dostaje `check_same_thread` wyłączone i komendę `PRAGMA foreign_keys=ON` na każdym połączeniu. PostgreSQL dostaje `pool_pre_ping`.

### `session_factory()`

Zwraca fabrykę sesji z `expire_on_commit` wyłączonym, żeby obiekt konta dało się czytać po zatwierdzeniu.

### `reset_engine()`

Zamyka silnik. Następne użycie czyta ustawienia od nowa. Woła to test po zmianie `DATABASE_URL`.

### `create_tables()`

Tworzy katalog plików i brakujące tabele. Potem usuwa kolumnę `first_photo_confirmed`, jeśli starsza baza jeszcze ją ma. Nowa baza tej kolumny nie tworzy.

### `_drop_retired_photo_confirmation(current)`

Usuwa z tabeli `account` kolumnę `first_photo_confirmed`, gdy ona jeszcze jest. Na PostgreSQL używa `DROP COLUMN IF EXISTS`. Na SQLite najpierw czyta `PRAGMA table_info`. Brak kolumny nie jest błędem. Inny silnik zostawia tabelę bez tej komendy.

### `database_is_ready()`

Zwraca prawdę, gdy `SELECT 1` się uda. Wyjątek połączenia daje fałsz, bez zrzutu adresu bazy.

### `db_session()`

Oddaje jedną sesję jednemu żądaniu i zamyka ją po odpowiedzi. Zatwierdzenie robi usługa. Zamknięcie bez zatwierdzenia wycofuje otwartą transakcję.

## `app.catalog`

### `load_catalog()`

Czyta `figury_western.json` i plik samouczków do pamięci. Drugie wywołanie nie czyta ponownie. Gdy figur nie ma 88, przerywa start. Brak kroku dla figury oznacza treść w przygotowaniu.

Atrybucja trzymana obok katalogu: autorzy Stellarium team, kultura western, licencja CC BY-SA z dopiskiem, że wersja nie została podana w opisie kultury, oraz adres opisu licencji z pliku `dane/figury_western.licencja.txt`.

### `reset_catalog()`

Czyści pamięć katalogu. Woła to test.

### `figures()`

Zwraca 88 figur w kolejności kluczy pliku. Przed odczytem ładuje katalog.

### `figure_by_id(identifier)`

Zwraca figurę o tym `source_id` albo pustą wartość.

### `tutorial_steps(identifier)`

Zwraca kroki samouczka. Brak wpisu daje pustą krotkę.

### `figure_diagram(figure)`

Liczy schemat quizu. Uśrednia wektory wierzchołków z rektascensji i deklinacji, rzutuje je na płaszczyznę styczną i wpisuje w kwadrat od 0 do 1 z marginesem 0,12. Oś pionowa rośnie w dół. Odcinki wskazują pozycje na liście punktów. Gwiazda bez współrzędnych jest pomijana. Gdy zostaną mniej niż dwa punkty, zwraca jeden punkt na środku i brak odcinków. Nie zwraca numeru HIP ani nazwy.

Funkcje `_vector`, `_cross`, `_length` i `_unit` liczą ten rzut. Dostają liczby albo trójki i zwracają trójki albo długość. Nie czytają bazy.

## `app.files`

### `reject(status, code)`

Zwraca `ServiceError` z kodu i zdania ze słownika.

### `detect_format(data)`

Zwraca `jpeg` po pierwszych bajtach. Nie ufa nagłówkowi z przeglądarki. Inny początek, w tym PNG i HEIC, odmawia `UNSUPPORTED_FORMAT`.

### `image_size(data)`

Zwraca szerokość i wysokość. Nieczytelny plik odmawia `UNREADABLE_IMAGE`. Dłuższy bok powyżej limitu albo zbyt wiele pikseli odmawia `FILE_TOO_LARGE`.

### `strip_location(data)`

Kasuje z JPEG blok GPS, notatkę producenta i komentarz użytkownika. Zostawia orientację (znacznik 274) i ogniskową ekwiwalentną 35 mm (znacznik 41989). Nie koduje pikseli ponownie. Gdy biblioteka metadanych zawiedzie, zwraca bajty wejściowe.

### `logical_path(account_id, file_name)`

Zwraca `users/{id}/zdjecie/{nazwa}`. Nazwa jest UUID z rozszerzeniem.

### `physical_path(logical)`

Dokleja katalog plików. Ścieżka wychodząca poza ten katalog odmawia `NOT_FOUND`.

### `write_bytes(logical, data)`

Tworzy katalogi i zapisuje całą treść. Nie dopisuje do istniejącego pliku.

### `read_bytes(logical)`

Zwraca bajty. Brak pliku odmawia `NOT_FOUND`.

### `delete_bytes(logical)`

Usuwa plik, jeśli jest. Brak pliku nie jest błędem.

## `app.sessions`

### `create_account(db, name, password, purpose_confirmed)`

Tworzy konto i zatwierdza zapis. Odmawia przed wstawieniem wiersza: brak potwierdzenia zasad `POTWIERDZENIE_WYMAGANE`, zła nazwa `NAZWA_NIEPOPRAWNA`, słabe hasło `HASLO_ZA_SLABE`, nazwa zajęta po `casefold` `IDENTIFIER_TAKEN`. Nowe konto nie ma sesji. Zwraca konto. Hasło do bazy nie wchodzi.

### `open_session(db, name, password)`

Tworzy sesję, gdy nazwa i hasło pasują. Zła nazwa i złe hasło dają to samo zdanie `INVALID_CREDENTIALS`. Zwraca wiersz sesji. Termin bezczynności to 30 dni, bezwzględny 90 dni.

### `set_cookie(response, session_id)`

Wpisuje identyfikator sesji do ciasteczka. `HttpOnly`, `SameSite=Lax`, `Secure` fałsz, ścieżka `/`, czas życia równy terminowi bezwzględnemu.

### `clear_cookie(response)`

Usuwa ciasteczko z przeglądarki.

### `close_session(db, user_session)`

Kasuje jeden wiersz sesji i zatwierdza.

### `delete_account(db, account)`

Kasuje pliki zadań, potem wiersz konta. Kaskada zabiera sesje, zadania, odkrycia i quizy. Zatwierdza. Nie da się tego cofnąć przez API.

### `set_password_as_operator(db, name, password)`

Podmienia skrót istniejącego konta. Nie tworzy sesji. Ta sama kontrola nazwy i hasła co przy rejestracji. Brak konta to `NOT_FOUND`. Woła to polecenie operatora, nie trasa HTTP.

### `account_from_request(db, request)`

Zwraca konto ciasteczka. Brak ciasteczka, zły identyfikator, brak wiersza i sesja po terminie dają `NO_SESSION` ze statusem 401. Sesja po terminie jest kasowana. Przy ważnej sesji przesuwa się termin bezczynności. Termin bezwzględny zostaje.

### `count_discoveries(db, account_id)`

Zwraca liczbę odkryć konta.

## `app.tasks`

### `task_for_owner(db, account, task_id)`

Zwraca zadanie tego konta. Brak wiersza to `NOT_FOUND`. Cudze zadanie to `FORBIDDEN` bez figur i bez ścieżki.

### `accept_photo(db, account, data, correlation)`

Sprawdza UUID korelacji, rozmiar, format i dłuższy bok. Zły UUID to `KORELACJA_WYMAGANA`. Za duży plik to `FILE_TOO_LARGE`. Zły format to `UNSUPPORTED_FORMAT`. Wycina lokalizację, zapisuje plik i wstawia zadanie w stanie `W_KOLEJCE` z `has_image` fałszem. Nie pyta o potwierdzenie zasad: to dzieje się przy zakładaniu konta. Odmowa nie tworzy wiersza. Błąd zapisu kasuje plik i wycofuje transakcję. Zwraca zadanie. Nie woła rozpoznawania.

### `save_guess(db, account, task_id, figure_ids, explicitly_empty)`

Zapisuje przypuszczenie jeden raz. Na PostgreSQL blokuje wiersz zadania. Brak zadania to `NOT_FOUND`. Cudze to `FORBIDDEN`. Drugi zapis to `GUESS_LOCKED`. Mieszanie jawnego braku z listą, pusta lista bez jawnego braku i powtórzony identyfikator dają `UNKNOWN_FIGURE` ze zdaniem, żeby wybrać figury albo zaznaczyć brak. Nieznany identyfikator daje `UNKNOWN_FIGURE`. Potem, gdy wynik już jest, dopisuje odkrycia. Zatwierdza. Nie zmienia figur z rozpoznawania.

### `apply_discoveries(db, task)`

Dopisuje odkrycia dla przecięcia przypuszczenia i figur na nakładce. Nic nie robi, gdy stan nie jest `ZAKONCZONE`, nakładka jest pusta, nie ma przypuszczenia albo przypuszczenie jest jawnym brakiem. Istniejące odkrycie zostaje. Figura tylko wskazana albo tylko narysowana nie dostaje wiersza.

### `delete_task(db, account, task_id)`

Odkryciom tego zadania czyści `task_id` i ustawia `task_deleted`. Kasuje wiersz zadania i plik. Cudze zadanie dostaje `FORBIDDEN` i nie jest ruszane.

### `state_sentence(task)`

Zwraca zdanie według stanu. Kolejka i tok mają własne zdania. Zakończenie z figurami ma zdanie o narysowanych figurach. Zakończenie puste i niepowodzenie biorą zdanie z kodu.

### `task_state_json(task)`

Zwraca słownik stanu. Nie zawiera odcinków ani ścieżki pliku.

### `list_tasks(db, account, offset)`

Zwraca co najwyżej 50 zadań konta, od najnowszego, oraz `jest_dalsza_strona`. Ujemny `offset` odmawia. Identyfikatory figur wchodzą tylko przy stanie `ZAKONCZONE`.

### `overlay_json(task)`

Składa geometrię: `id`, `nazwa`, punkty `x`, `y`, `hip`, `wnioskowany` oraz odcinki `indeks_a`, `indeks_b`, `przerywany`. Nie ma numeru detekcji ani pewności. Wołać tylko, gdy wolno pokazać linie.

### `read_overlay(db, account, task_id)`

Oddaje nakładkę albo odmawia, zanim w odpowiedzi pojawią się odcinki. Kolejka i tok to `NOT_READY`. Niepowodzenie zwraca ten sam kod co zadanie, bez geometrii. Brak przypuszczenia to `GUESS_REQUIRED` bez figur. Zakończenie z przypuszczeniem zwraca figury, także pustą listę.

### `image_bytes(db, account, task_id)`

Zwraca bajty kadru. Kolejka i tok to `NOT_READY`. Brak kadru to `NOT_FOUND`. Cudze zadanie to `FORBIDDEN`.

### `store_result(db, task, result)`

Wpisuje wynik modułu. `result` ma pola o nazwach z `modul_ml`: `kadr_jpeg`, `szerokosc`, `wysokosc`, `nakladka_pusta`, `kod`, `figury`, a w figurze `identyfikator`, `nazwa`, `punkty`, `odcinki`. Punkt ma `x`, `y`, `hip`, `wnioskowany`, `indeks`. Odcinek ma `indeks_a`, `indeks_b`, `przerywany`.

Podmienia plik na JPEG bez polegania na starym rozszerzeniu: ścieżka kończy się na `.jpg`. Pusta nakładka i niepusta są stanem `ZAKONCZONE`. Pusta dostaje kod z wyniku albo `NO_POSE`. Potem woła `apply_discoveries`.

### `mark_failed(task, code)`

Ustawia `NIEPOWODZENIE`, kod i pustą nakładkę. `has_image` zostaje fałszem. Nie dopisuje figur. Nie tworzy odkrycia.

### `_lock_task(db, task_id)`

Czyta zadanie. Na PostgreSQL dokłada `FOR UPDATE`. Na SQLite czyta bez tej klauzuli. Zwraca wiersz albo pustą wartość.

## `app.worker`

Wątek w procesie HTTP. Startuje, gdy `CD_WORKER` nie jest `0`, `false` ani `nie`. Domyślnie włączony. Testy ustawiają `0` i same wołają `process_task`. Bierze `W_KOLEJCE`, czyta plik, nie dostaje sesji ani przypuszczenia.

### `recognize_bytes(data)`

Oddaje bajty do `modul_ml.rozpoznaj_zdjecie` i zwraca wynik. Import jest w środku, żeby test mógł podmienić funkcję przed załadowaniem wag. Gdy `CD_STAND_IN` jest `1`, `true` albo `tak`, woła `recognize_stand_in` i nie ładuje sieci. Ta zmienna nie jest włączona w kompozycji.

### `recognize_with_limit(data, seconds=120)`

Czeka najwyżej podaną liczbę sekund. Zwraca trójkę: wynik albo pusto, kod albo pusto, oraz czy próbę wolno powtórzyć. Limit czasu daje `TIMEOUT` bez powtórki. Wyjątek daje `INTERNAL` z powtórką. W dzienniku zostaje typ wyjątku, nie jego treść, bo treść może nieść ścieżkę.

### `resume_interrupted(db)`

Zadania w `W_TOKU` z liczbą podjęć mniejszą niż 3 wracają do kolejki. Pozostałe dostają `NIEPOWODZENIE` i kod `INTERNAL`.

### `claim_task(db)`

Bierze najstarsze zadanie z `W_KOLEJCE`, ustawia `W_TOKU`, zwiększa liczbę podjęć i zatwierdza. Na PostgreSQL używa `SKIP LOCKED`. Pusta kolejka zwraca pustą wartość. Zwraca identyfikator.

### `process_task(task_id)`

Czyta plik, liczy z limitem czasu i w nowej transakcji zapisuje wynik albo niepowodzenie. Gdy wiersz zniknął albo nie jest w toku, nic nie zapisuje. `INTERNAL` przy liczbie podjęć mniejszej niż 3 wraca do kolejki. Inaczej zamyka zadanie. Błąd zapisu też wraca do kolejki albo zamyka zadanie, w osobnej transakcji (`_requeue_after_write_error`).

### `loop()`

Bierze po jednym zadaniu, aż `stop_worker` poprosi o stop. Pusta kolejka czeka sekundę. Wyjątek jednego zadania nie kończy pętli.

### `start_worker()`

Startuje wątek demona, jeśli jeszcze nie działa.

### `stop_worker()`

Prosi pętlę o wyjście i czeka najwyżej dwie sekundy.

## `app.stand_in`

Wynik zamiast sieci, gdy `CD_STAND_IN` jest `1`, `true` albo `tak`. Trzy zakończenia od `szerokość % 3`: Orion, pusta nakładka `NO_POSE`, wyjątek zapisywany jako niepowodzenie. Kompozycja zmiennej nie ustawia.

### `recognize_stand_in(data)`

Używane tylko przy `CD_STAND_IN`. Szerokość obrazu wybiera zakończenie. Podzielna przez 3 rysuje Oriona z punktem zmierzonym i punktem wnioskowanym oraz odcinkiem przerywanym. Reszta 1 zwraca pustą nakładkę i kod `NO_POSE`. Reszta 2 zgłasza `RuntimeError`. Nieczytelny plik też zgłasza `RuntimeError`. Zwraca obiekt o polach modułu rozpoznawania. Nie woła sieci.

## `app.learning`

### `glossary(db, account)`

Zwraca 88 figur, znacznik `odkryta`, schemat i atrybucję. Kolejność odpowiedzi jest kolejnością katalogu. Nowe konto ma same fałsze. Nazwa jest widoczna także bez odkrycia. Nie trzyma 88 wierszy na puste konto.

`schemat` każdej figury ma `punkty` i `odcinki`. Punkt ma `x` i `y` w kwadracie od 0 do 1. Odcinek jest parą pozycji na liście punktów, nie numerem HIP. Nie ma znacznika linii przerywanej. To ten sam rzut, którego używa pytanie quizu. Liczy go `figure_diagram`. Schemat nie pochodzi ze zdjęcia ucznia.

### `tutorial(identifier)`

Zwraca kroki albo stan w przygotowaniu. Nieznany identyfikator to `NOT_FOUND`. Pusta lista kroków daje `w_przygotowaniu` prawda i puste `kroki`. Odkrycie nie jest wymagane. Dekoduje identyfikator z adresu.

### `start_quiz(db, account, generator=None)`

Losuje 5 figur, liczy schematy i cztery nazwy, zapisuje quiz. W odpowiedzi są `quiz_id`, `rodzaj`, `pytania` i atrybucja. W pytaniu są `pytanie_id`, `schemat` i `nazwy`. Nie ma pola poprawnej figury. Poprawny identyfikator zostaje w `quiz_question.correct_figure_id`. Nie zmienia odkryć.

### `grade_quiz(db, account, quiz_id, answers)`

Liczy trafienia i zamyka quiz. Trzeba przysłać dokładnie jedną odpowiedź na każde pytanie. Brak, powtórzenie albo złe pytanie to `NIEPELNE_ODPOWIEDZI`. Nazwa spoza czterech to `ODPOWIEDZ_POZA_PYTANIEM`. Drugie wysłanie to `QUIZ_ZAKONCZONY`. Cudzy albo nieznany quiz to `NOT_FOUND` bez treści pytań. Zwraca liczbę trafień i przy każdym pytaniu `trafione` oraz `poprawna_nazwa`. Nie zmienia odkryć.

### `learning_history(db, account)`

Zwraca odkrycia i zakończone quizy, od najnowszych. Odkrycie po usuniętym zdjęciu ma puste `zadanie_id` i `zadanie_usuniete` prawda. Quiz bez odpowiedzi nie wchodzi. Czytanie nie zmienia odkryć.

## `app.routes`

Każda trasa pod `/cd/v1` woła jedną funkcję z modułów wyżej. Szczegóły pól są w `dokumentacja/interfejsy.md`.

`require_account` wpuszcza tylko żądanie z ważną sesją. `_session_row` znajduje wiersz sesji przy wylogowaniu.

`register` zakłada konto i zwraca nazwę, bez sesji. `login` otwiera sesję i ustawia ciasteczko. `logout` unieważnia bieżącą sesję i zwraca 204. `current_account` zwraca nazwę oraz liczby odkryć i zadań. `remove_account` kasuje konto i zwraca 204.

`create_task` czyta plik do limitu plus jeden bajt, więc większy plik dostaje odmowę rozmiaru. `task_list` czyta parametr `od`. `task_state` zwraca stan. `overlay` zwraca geometrię albo odmowę. `guess` zapisuje przypuszczenie. `remove_task` kasuje zdjęcie i zwraca 204. `image` oddaje JPEG.

`glossary_route`, `tutorial_route`, `quiz_start`, `quiz_answers` i `history_route` wołają naukę.

`live` zwraca `{"stan":"zyje"}` bez sesji i bez bazy. `ready` zwraca `{"stan":"gotowe"}`, a przy martwej bazie status 503 i kod `INTERNAL`.

## `app.main`

### `lifespan`

Tworzy tabele, ładuje katalog, wznawia przerwaną kolejkę i uruchamia wątek, gdy jest włączony. W dzienniku wypisuje adresy z `LAN_ADRESY` i port z `PORT_HOSTA`. Gdy adresów nie ma, wypisuje, że strona jest na tym porcie wszystkich interfejsów. Przy końcu procesu zatrzymuje wątek.

### `handle_service_error`

Zamienia `ServiceError` na JSON `kod` i `komunikat`.

### `_mount_page`

Gdy ustawiono `STRONA_KATALOG`, serwuje zbudowaną stronę z tego katalogu i nieznane ścieżki strony odsyła do `index.html`. Ścieżka pod `cd/` zostaje odmową API. W kompozycji ta zmienna nie jest ustawiona: stronę podaje nginx. Ścieżka wychodząca poza katalog nie jest odczytywana.

## `app.operator`

Polecenie lokalne, nie trasa HTTP:

```text
python -m app.operator ustaw-haslo --nazwa NAZWA --haslo HASLO
```

### `set_password(name, password)`

Tworzy tabele, jeśli ich nie ma, i podmienia skrót. Nie wypisuje hasła.

### `main(arguments=None)`

Czyta argumenty. Sukces zwraca kod 0 i zdanie „Hasło zostało ustawione.” Odmowa zwraca kod 1 i zdanie błędu, bez hasła.

## Testy

Testy są w `backend/tests`. Używają SQLite i wyłączonego wątku. `recognize_bytes` jest podmieniane. Wagi sieci nie są ładowane. Hasło testowe nie jest wypisywane.
