# Interfejsy

Ten plik opisuje każde żądanie HTTP i każdy ekran. Czyta się go bez innych notatek z czatu. Korzeń API to `/cd/v1`. Strona i API stoją pod tym samym adresem, więc ciasteczko jest własne dla tej witryny.

Błąd ma zawsze dwa pola: `kod` i `komunikat`. `komunikat` jest zdaniem po polsku. Odpowiedź błędu nie zawiera geometrii, ścieżki pliku, hasła ani nazwy wyjątku programowego.

Ciasteczko nazywa się `cd_sesja`. Jest `HttpOnly` i `SameSite=Lax`. Nie ma flagi `Secure`, bo adres w sieci lokalnej jest HTTP. Wartością jest identyfikator sesji, nie hasło.

Pola JSON są po polsku, bo tak nazywa je kontrakt. W kodzie serwera zmienne, które je niosą, mają angielskie nazwy.

## Kody odmowy używane przez tę wersję

Kody z załącznika, które ta wersja zwraca: `FILE_TOO_LARGE`, `UNSUPPORTED_FORMAT`, `UNREADABLE_IMAGE`, `INVALID_CREDENTIALS`, `NO_SESSION`, `FORBIDDEN`, `NOT_FOUND`, `IDENTIFIER_TAKEN`, `NOT_READY`, `GUESS_REQUIRED`, `GUESS_LOCKED`, `UNKNOWN_FIGURE`, `TOO_FEW_POINTS`, `NO_POSE`, `POSE_CONFLICT`, `NO_CAMERA`, `BAD_PROFILE`, `TIMEOUT`, `INTERNAL`.

Kody tej wersji, których nie ma w załączniku: `HASLO_ZA_SLABE`, `NAZWA_NIEPOPRAWNA`, `POTWIERDZENIE_WYMAGANE`, `KORELACJA_WYMAGANA`, `QUIZ_ZAKONCZONY`, `NIEPELNE_ODPOWIEDZI`, `ODPOWIEDZ_POZA_PYTANIEM`.

`RECOGNIZER_UNAVAILABLE` nie jest zwracane, bo rozpoznawanie jest w tym samym procesie. `NO_TRIANGLE` i `NARROW_FRAME` należą do poprzedniej procedury i nie są zwracane. `LOCKED` jest w słowniku zdań, ale samouczek tej wersji da się czytać przed odkryciem, więc trasa go nie zwraca. `RATE_LIMITED` nie jest zwracane: limitu częstości nie ma. `NO_PHOTO` nie jest zwracane: quizu ze zdjęć ucznia nie ma.

Zdania trzech zakończeń:

- figury narysowane: „Na tym zdjęciu narysowano figury.”
- analiza skończona bez rysunku: zdanie kodu, dla `NO_POSE` „Układ gwiazd nie przeszedł progu zgodności z katalogiem.”
- analizy nie dokończono: „Analizy nie udało się dokończyć.” albo „Analiza trwała zbyt długo i została przerwana.”

## Konto i sesja

### `POST /cd/v1/konta`

Ciało: `nazwa`, `haslo`, `potwierdzenie_celu` (prawda albo fałsz). Prawda oznacza, że uczeń potwierdził zapoznanie się z zasadami na ekranie rejestracji.

Sukces 201: `{"nazwa"}`. Sesji nie otwiera.

Odmowa: brak potwierdzenia 400 `POTWIERDZENIE_WYMAGANE`, zła nazwa 400 `NAZWA_NIEPOPRAWNA`, słabe hasło 400 `HASLO_ZA_SLABE`, nazwa zajęta 409 `IDENTIFIER_TAKEN`. Hasło nie wraca.

### `POST /cd/v1/sesje`

Ciało jak przy rejestracji. `potwierdzenie_celu` może być fałszem.

Sukces 201: `{"nazwa"}` i ciasteczko `cd_sesja`.

Odmowa 401 `INVALID_CREDENTIALS`. Zła nazwa i złe hasło dają to samo ciało.

### `DELETE /cd/v1/sesje/biezaca`

Wymaga sesji. Sukces 204 i kasowanie ciasteczka. Inne sesje konta zostają. Brak sesji: 401 `NO_SESSION`.

### `GET /cd/v1/konta/biezace`

Ta trasa jest dodatkiem wobec klauzuli 8. Służy ekranowi konta.

Sukces 200: `nazwa`, `liczba_odkryc`, `liczba_zadan`. Bez hasła. Wymaga sesji.

### `DELETE /cd/v1/konta/biezace`

Wymaga sesji. Sukces 204. Kasuje sesje, pliki, zadania, odkrycia i quizy. Czyści ciasteczko.

## Zdjęcie

### `POST /cd/v1/zadania`

Wymaga sesji. Treść to formularz. Pole pliku nazywa się `obraz`. Nagłówek `X-Korelacja` jest UUID wersji 4. Zasady nie są powtarzane przy zdjęciu.

Sukces 201, zanim powstanie rysunek: `zadanie_id`, `stan` równe `W_KOLEJCE`, `komunikat` „Zdjęcie zostało przyjęte. Rysunek powstanie później.”

Odmowa, bez wiersza zadania: brak sesji 401, zła korelacja 400 `KORELACJA_WYMAGANA`, plik powyżej 20 MB albo dłuższy bok powyżej 8192 pikseli 400 `FILE_TOO_LARGE`, format inny niż JPEG 400 `UNSUPPORTED_FORMAT`, nieczytelny obraz 400 `UNREADABLE_IMAGE`.

### `GET /cd/v1/zadania?od=0`

Wymaga sesji. `od` jest liczbą pominiętych zadań. Sukces 200: `zadania` (do 50) i `jest_dalsza_strona`. Element ma `zadanie_id`, `utworzono`, `stan`, `kod`, `komunikat`, `identyfikatory_figur`. Identyfikatory figur są tylko przy stanie `ZAKONCZONE`. Ujemne `od` jest odmową.

### `GET /cd/v1/zadania/{zadanie_id}`

Wymaga sesji. Sukces 200: `zadanie_id`, `stan`, `kod`, `komunikat`, `utworzono`, `szerokosc`, `wysokosc`, `przypuszczenie_zapisane`, `nakladka_pusta`. Bez odcinków. Cudze zadanie: 403 `FORBIDDEN`. Brak: 404 `NOT_FOUND`.

### `POST /cd/v1/zadania/{zadanie_id}/przypuszczenie`

Ciało: `figury` (lista identyfikatorów) i `brak_rozpoznania`.

Sukces 200: `zadanie_id`, `zapisane` prawda.

Odmowa: drugi zapis 409 `GUESS_LOCKED`, mieszanie braku z listą, pusta lista bez jawnego braku, powtórzenie albo nieznana figura 400 `UNKNOWN_FIGURE`, cudze 403, brak zadania 404.

### `GET /cd/v1/zadania/{zadanie_id}/nakladka`

Wymaga sesji i zapisanego przypuszczenia oraz stanu `ZAKONCZONE`.

Sukces 200: `zadanie_id`, `nakladka_pusta`, `kod`, `komunikat`, `figury`.

Figura: `id`, `nazwa`, `punkty`, `odcinki`. Punkt: `x`, `y`, `hip`, `wnioskowany`. Odcinek: `indeks_a`, `indeks_b`, `przerywany`. Nie ma pola pewności. Nie ma numeru wiersza detekcji. `hip` jest w JSON, a strona nie rysuje go jako napisu przy gwieździe.

Kolejka i tok: 409 `NOT_READY`, bez figur. Brak przypuszczenia: 409 `GUESS_REQUIRED`, bez figur. Niepowodzenie: 409 z kodem zadania (`INTERNAL` albo `TIMEOUT`), bez figur. Cudze: 403 bez geometrii.

### `GET /cd/v1/zadania/{zadanie_id}/obraz`

Sukces 200, treść `image/jpeg`, kadr, do którego pasują współrzędne. Kolejka i tok: 409 `NOT_READY`. Brak kadru: 404. Cudze: 403.

### `DELETE /cd/v1/zadania/{zadanie_id}`

Sukces 204. Znika obraz, wynik i przypuszczenie. Odkrycie zostaje, z pustym `zadanie_id` i `zadanie_usuniete` prawda. Cudze: 403.

## Nauka

### `GET /cd/v1/glosariusz`

Sukces 200: `figury` (88 elementów `id`, `nazwa`, `odkryta`, `schemat`) i `atrybucja`. `schemat` ma `punkty` (`x`, `y` od 0 do 1) i `odcinki` (pary pozycji). Kolejność `figury` jest kolejnością katalogu. Wymaga sesji. Odkrycie nie jest wymagane, żeby zobaczyć nazwę i schemat.

### `GET /cd/v1/samouczki/{identyfikator}`

Identyfikator może zawierać spacje, na przykład `CON western Ori`. Sukces 200: `id`, `nazwa`, `w_przygotowaniu`, `kroki`, `atrybucja`. Orion i Draco mają po trzy kroki i `w_przygotowaniu` fałsz. Pozostałe 86 figur katalogu ma puste kroki i `w_przygotowaniu` prawda. Nieznany identyfikator: 404 `NOT_FOUND`. Odkrycie nie jest wymagane. Wymaga sesji.

### `POST /cd/v1/quizy`

Sukces 201: `quiz_id`, `rodzaj` równe `katalogowy`, `pytania`, `atrybucja`. Pytanie: `pytanie_id`, `schemat` (`punkty` z `x` i `y`, `odcinki` jako pary pozycji), `nazwy` (cztery obiekty `id` i `nazwa`). Nie ma pola poprawnej odpowiedzi. Quiz nie zmienia odkryć.

### `POST /cd/v1/quizy/{quiz_id}/odpowiedzi`

Ciało: `odpowiedzi`, lista obiektów `pytanie_id` i `id_figury`. Trzeba przysłać każde pytanie tego quizu dokładnie raz.

Sukces 200: `quiz_id`, `poprawne`, `liczba_pytan`, `wyniki` (`pytanie_id`, `trafione`, `poprawna_nazwa`).

Odmowa: niepełne albo powtórzone 400 `NIEPELNE_ODPOWIEDZI`, nazwa spoza czterech 400 `ODPOWIEDZ_POZA_PYTANIEM`, drugie wysłanie 409 `QUIZ_ZAKONCZONY`, cudzy albo nieznany 404 `NOT_FOUND`. Odkryć nie zmienia.

### `GET /cd/v1/historia-nauki`

Sukces 200: `odkrycia` (`id_figury`, `nazwa`, `czas`, `zadanie_id`, `zadanie_usuniete`) i `quizy` (`quiz_id`, `rodzaj`, `czas`, `poprawne`, `liczba_pytan`). Quiz bez wysłanych odpowiedzi nie wchodzi. Czytanie nie zmienia odkryć.

## Gotowość

### `GET /cd/v1/health/live`

Bez sesji. 200: `{"stan":"zyje"}`. Nie sprawdza bazy.

### `GET /cd/v1/health/ready`

Bez sesji. 200: `{"stan":"gotowe"}`, gdy baza wykonuje zapytanie. Inaczej 503 i kod `INTERNAL`.

## Polecenie operatora

Nie jest trasą HTTP. Na komputerze serwera:

```text
python -m app.operator ustaw-haslo --nazwa NAZWA --haslo HASLO
```

Wypisuje „Hasło zostało ustawione.” albo zdanie odmowy. Hasła nie wypisuje.

## Ekrany

Adresy strony:

| Adres | Co uczeń robi |
| --- | --- |
| `/wejscie` | Wpisuje nazwę i hasło. |
| `/rejestracja` | Czyta pięć zasad, potwierdza zapoznanie się z nimi, zakłada konto. |
| `/` | Dodaje zdjęcie aparatem albo z pliku. Od razu widzi podgląd i pytanie o figurę. Niżej jest galeria zdjęć. |
| `/zadania/{id}` | Z zapisanym przypuszczeniem i skończoną analizą od razu widzi rysunek. Bez przypuszczenia odpowiada na to samo pytanie. Może usunąć zdjęcie. |
| `/odkrycia` | Widzi wszystkie 88 figur: odkryte jasne i wyżej, nieodkryte przyciemnione. Stuknięcie otwiera samouczek. |
| `/odkrycia/{id}` | Czyta samouczek. Orion i Draco mają po trzy kroki. Reszta jest w przygotowaniu. |
| `/quiz` | Odpowiada na pięć schematów. Start jest z Quizów. |
| `/quizy` | Zaczyna quiz. Niżej widzi zakończone quizy: trafione z liczby pytań i czas. |
| `/konto` | Wychodzi albo usuwa konto po drugim potwierdzeniu. Na dole czyta autorów figur, kulturę western, CC BY-SA i odnośnik do opisu licencji. |

Pasek jest na ekranach od nieba w dół i ma cztery cele: Niebo, Odkrycia, Quizy, Konto. Zakładki Nauka nie ma. Wejście i rejestracja paska nie mają. Bez sesji strona przenosi na `/wejscie`. Tras `/historia` i `/nauka` nie ma. Zdjęcia są galerią na dole Nieba.

Rysunek: obraz i SVG o tych samych wymiarach, na prawie całą szerokość ekranu, bez karty szkła. Linia jasna, co najmniej 2 piksele, przerywana gdy odcinek jest przerywany. Punkt zmierzony to pełne koło. Punkt dorysowany to kwadrat bez wypełnienia. Jest legenda tych dwóch znaków. Przy nazwie figury jest pole, które chowa jej linie, kwadraty i koła zmierzone. Gwiazda wspólna dla dwóch figur znika tylko z odznaczonej. Numeru HIP przy gwieździe nie ma. Atrybucji pod kadrem nie ma i nie otwiera jej ikona. To samo zdanie stoi tylko na dole Konta. Odkrycia, samouczek i quiz go nie pokazują. Pole „Gwiazdy na zdjęciu” wyłączone chowa cały rysunek. Włączone przywraca figury według pól przy nazwach.

Po wybraniu pliku podgląd jest od razu, z pliku w przeglądarce. Pytanie „Co tu widzisz?” leży na wierzchu. Po zapisie, jeśli analiza jeszcze trwa, po zdjęciu jedzie jedna fala i zdanie „Zdjęcie jest analizowane.”. Fala zaczyna w całości na lewo od zdjęcia i znika za prawą krawędzią, zanim wjedzie znowu. Jeśli analiza już się skończyła, fala nie wchodzi i od razu widać rysunek. Niepowodzenie zostawia zdanie serwera, bez linii.

Przeglądarka nie prosi o położenie. Z JPEG schodzi blok GPS przed wysłaniem. Plik nie jest rysowany ponownie na płótnie. „Zrób zdjęcie” na iPhonie dostaje JPEG bez ekwiwalentu 35 mm, bo Safari koduje kadr od nowa. Klient dopisuje wtedy 25 mm, zanim plik wyjdzie, i pokazuje notatkę. „Wybierz plik”, Android i plik, który już ma ten znacznik, zostają przy liczbie z aparatu albo bez niej.
