# Baza danych aplikacji ucznia

Ten plik opisuje, co jest pamiętane w bazie, co leży na dysku i co dzieje się przy usunięciu oraz restarcie procesu. Czyta się go bez innych notatek z czatu. Schemat kolumn i diagram są w `baza/model_danych.md`. Kontrakt HTTP jest w `dokumentacja/interfejsy.md`.

Aplikacja uczy rozpoznawania figur nieba. Uczeń ma konto, wysyła zdjęcie, raz zapisuje przypuszczenie, a potem ogląda rysunek. Baza trzyma stan tej drogi. Nie trzyma pikseli.

## Gdzie to stoi

Produkcyjny układ to Docker Compose. PostgreSQL 16 jest w sieci kontenerów, pod nazwą `postgres`, użytkownikiem `cd`, bazą `cd` i hasłem `cd`. Port bazy nie jest publikowany na kartę sieciową komputera. Backend łączy się adresem `postgresql+psycopg://cd:cd@postgres:5432/cd`.

Bez Dockera, gdy nie ustawiono `DATABASE_URL`, proces używa pliku SQLite `backend/pliki/aplikacja.db`. Testy podstawiają własny plik SQLite i nie dotykają bazy produkcyjnej.

Tabele powstają przy starcie procesu z modeli SQLAlchemy (`Base.metadata.create_all`). Plik `baza/schemat.sql` jest tym samym układem zapisany dla człowieka. Nie ma osobnych migracji: zmiana kolumny na istniejącej bazie wymaga ręcznego dostosowania albo nowej bazy.

Nazwy tabel i kolumn są po angielsku. Zdania, które czyta uczeń, są po polsku i nie leżą w bazie jako osobny słownik. Leżą w kodzie serwera.

## Co jest w bazie, a co na dysku

W bazie są konta, sesje, zadania, przypuszczenia, geometria wyniku, odkrycia i quizy.

Na dysku są bajty zdjęcia. Katalog dysku pochodzi ze zmiennej `PLIKI_KATALOG`. W kompozycji jest to wolumen `/dane/pliki`. W bazie zostaje tylko ścieżka logiczna, na przykład `users/3f1c…/zdjecie/9ab2….jpg`. Trzy segmenty katalogu to `users`, identyfikator konta i cel `zdjecie`. Nazwę pliku nadaje serwer. Jest to UUID z rozszerzeniem `.jpg`. Uczeń tej ścieżki nie składa i nie dostaje jej w odpowiedzi HTTP.

Po analizie serwer podmienia plik na kadr JPEG bez metadanych. Współrzędne punktów odnoszą się do tego kadru. Gdy kadr nie powstanie, plik przyjęty zostaje na dysku, ale znacznik `has_image` jest fałszem i przeglądarka tego pliku nie dostaje jako obrazu do rysowania.

Katalog 88 figur nie jest tabelą. Jest plikiem `dane/figury_western.json`, tym samym, z którego korzysta moduł rozpoznawania. Kroki samouczka są plikiem `backend/app/tutorials.json`. W tej wersji tekst mają Orion (`CON western Ori`) i Draco (`CON western Dra`).

Hasło do bazy nie wchodzi. W kolumnie `password_hash` jest skrót bcrypt.

## Sesja

Wiersz `user_session` jest jedną wizytą. Identyfikator wiersza jest wartością ciasteczka `cd_sesja`. Ciasteczko ma `HttpOnly` i `SameSite=Lax`. Nie ma flagi `Secure`, bo adres w sieci lokalnej jest zwykłym HTTP.

Termin bezczynności to 30 dni od ostatniego żądania. Termin bezwzględny to 90 dni od utworzenia sesji i nie przesuwa się. Po terminie wiersz jest kasowany przy następnym żądaniu z tym ciasteczkiem. Wylogowanie kasuje jeden wiersz. Inne sesje tego konta zostają.

## Zadanie i odkrycie

Zadanie zaczyna w stanie `W_KOLEJCE`. Wątek kolejki przenosi je do `W_TOKU` i zwiększa `attempt_count`. Zakończenie z figurami albo z pustą nakładką to `ZAKONCZONE`. Wyjątek i limit czasu to `NIEPOWODZENIE`.

Odkrycie powstaje tylko wtedy, gdy stan jest `ZAKONCZONE`, nakładka nie jest pusta, przypuszczenie nie jest jawnym brakiem rozpoznania, a identyfikator figury jest i w przypuszczeniu, i na rysunku. Klucz odkrycia to para konta i figury. Drugie trafienie tej samej figury nie dodaje drugiego wiersza i nie cofa pierwszego. Quiz nie tworzy odkrycia.

## Usunięcie

Usunięcie zdjęcia kasuje plik, wiersz zadania, przypuszczenie i geometrię wyniku. Odkrycia wskazujące to zadanie dostają puste `task_id` i `task_deleted` równe prawdzie. Odkrycie zostaje.

Usunięcie konta najpierw kasuje pliki zadań tego konta, potem wiersz konta. Kaskada kasuje sesje, zadania, odkrycia, quizy i pytania. Tej samej nazwy można użyć później. Nowe konto jest puste: nie dziedziczy odkryć.

## Restart procesu

Przy starcie proces tworzy brakujące tabele i szuka zadań w stanie `W_TOKU`. Takie zadanie nie ma zapisanego wyniku, bo proces przerwał się w trakcie liczenia. Gdy `attempt_count` jest mniejsze niż 3, zadanie wraca do `W_KOLEJCE`. Po trzecim podjęciu staje się `NIEPOWODZENIE` z kodem `INTERNAL`. Zadania zakończone i zdjęcia na dysku nie są ruszane.

PostgreSQL przy pobraniu z kolejki używa `SELECT … FOR UPDATE SKIP LOCKED`. SQLite w teście nie ma tej klauzuli. Ta wersja uruchamia jednego konsumenta.

## Czego baza nie trzyma

Nie trzyma wartości pewności sieci, numeru wiersza detekcji wysyłanego do przeglądarki (numer jest w `detection_index` i nie wychodzi w JSON), adresu e-mail, tokenu odświeżania ani osobnej tabeli 88 figur na każde konto. Glosariusz składa się przy odczycie z pliku katalogu i z wierszy `discovery`.
