# Frontend aplikacji ucznia

Ten plik opisuje stronę w katalogu `frontend`. Czyta się go bez innych notatek z czatu. Żądania HTTP są w `dokumentacja/interfejsy.md`. Uruchomienie jest w `dokumentacja/uruchomienie.md`.

Strona jest w React i TypeScript, składana przez Vite. Na telefonie jest jedną kolumną o szerokości do 28 rem. Na szerszym ekranie ta sama kolumna zostaje wyśrodkowana. Kadr zdjęcia wychodzi z tej kolumny na prawie całą szerokość ekranu. Dolny pasek ma cztery cele: Niebo, Odkrycia, Quizy, Konto. Zakładki Nauka nie ma. Cele dotyku mają co najmniej 44 piksele. Napis na pasku może złamać się na dwie linie. Strona nie przewija się w poziomie.

Tło jest ciepłą czernią `#141311`. Tekst jest kością słoniową. Bursztyn `#c4a15a` jest tylko na głównej czynności ekranu. Tytuły są krojem Fraunces. Reszta jest krojem Public Sans. Nie ma fioletowego gradientu, trzech jednakowych kart, emoji jako ikon ani haseł reklamowych.

Identyfikatory w kodzie są po angielsku. Zdania, które czyta uczeń, są po polsku. Pola JSON zostają po polsku, bo taki jest kontrakt API.

Ciasteczko sesji jest `HttpOnly`. Skrypt go nie czyta. Przeglądarka dokleja je sama, bo żądania idą na ten sam adres z `credentials: include`. Adres API to względne `/cd/v1`.

Szkło z biblioteki `liquid-glass-react` jest tylko na dolnym pasku. Kadr zdjęcia jest zwykłym obrazem, bez karty szkła. Przesunięcie szkła jest małe, żeby tekst dało się czytać. Pod spodem jest półprzezroczyste tło. Safari i Firefox nie pokazują załamania. Układ na tym nie polega.

## `src/api.ts`

### `ApiError`

Błąd HTTP. Ma status, kod z pola `kod` i zdanie z pola `komunikat`. To zdanie wolno pokazać uczniowi.

### `send(path, init)`

Wysyła żądanie pod `/cd/v1`. Przy statusie 204 zwraca pustą wartość. Przy innym błędzie rzuca `ApiError`. Hasła nie dopisuje do wyjątku.

### `registerAccount(name, password, purposeConfirmed)`

Wysyła rejestrację. Nie otwiera sesji. Brak potwierdzenia celu kończy się odmową serwera i konto nie powstaje.

### `openSession(name, password)`

Otwiera sesję. Przeglądarka zapisuje ciasteczko z odpowiedzi. Zła nazwa i złe hasło dają to samo zdanie.

### `closeSession()`

Unieważnia bieżącą sesję i każe przeglądarce skasować ciasteczko.

### `currentAccount()`

Zwraca nazwę, liczbę odkryć, liczbę zadań i to, czy pierwsze zdjęcie było już potwierdzone.

### `deleteAccount()`

Kasuje konto i dane nauki. Nie da się tego cofnąć przez stronę.

### `listTasks(offset)`

Zwraca stronę historii zdjęć. `offset` jest liczbą pominiętych pozycji.

### `taskState(taskId)`

Zwraca stan jednego zadania, bez odcinków.

### `uploadPhoto(file, source)`

`source` jest `"camera"` albo `"file"`. Wycina GPS z JPEG, dokleja nagłówek `X-Korelacja` z UUID wersji 4 i wysyła plik. Identyfikator liczy `correlationId`, bo `crypto.randomUUID` nie działa na zwykłym adresie HTTP w sieci lokalnej. Nie rysuje obrazu ponownie na płótnie, bo to zgubiłoby ogniskową. Pole formularza nazywa się `obraz`. Nie pyta o zasady: uczeń potwierdził je przy zakładaniu konta.

Gdy `source` jest `"camera"`, a `navigator.userAgent` zawiera `iPhone` i w JPEG nie ma ekwiwalentu 35 mm (znacznik 41989) albo jest zerem, dopisuje 25 mm w tym samym przejściu co wycięcie GPS. To jest główny obiektyw iPhone’a: 24 mm i 26 mm mieszczą się w korekcie skali 0,94–1,06. Safari przy zdjęciu z przycisku samo koduje JPEG i ten znacznik wyrzuca. Galeria, Android i plik, który już ma ogniskową, tego wpisu nie dostają. Zwraca `przyjetoOgniskowa`, gdy 25 mm zostało dopisane.

### `correlationId()`

Zwraca UUID wersji 4 złożony z `crypto.getRandomValues`. Bity wersji i wariantu są ustawione tak, jak wymaga identyfikator wersji 4. Nie używa `crypto.randomUUID`, bo ta funkcja przeglądarki milczy na stronie otwartej przez `http://` w sieci lokalnej i wysyłka zdjęcia kończyła się przed wyjściem pliku z telefonu.

### `stripGps(file, assumeIphoneMainLens)`

Z JPEG kasuje blok GPS i zwraca nowy plik o tej samej nazwie oraz `assumedFocal`. Drugi argument dopisuje 25 mm, gdy znacznika 41989 nie ma albo jest zerem. Istniejąca ogniskowa zostaje. Plik, który nie jest JPEG, oraz plik, przy którym biblioteka metadanych zawiedzie, wracają bez zmian i bez wpisu ogniskowej. Serwer odrzuca format inny niż JPEG i sam wycina lokalizację drugi raz. Piksele nie są kodowane ponownie. JPEG bez bloku EXIF dostaje nowy blok z samym tym znacznikiem.

### `readDataUrl(file)`

Czyta plik jako data URL dla biblioteki metadanych. Nie rysuje obrazu.

### `dataUrlToFile(dataUrl, name)`

Składa plik z data URL po wycięciu GPS. Nie zmienia pikseli.

### `saveGuess(taskId, figureIds, explicitlyEmpty)`

Zapisuje przypuszczenie jeden raz. Jawny brak rozpoznania idzie z pustą listą. Drugi zapis dostaje odmowę `GUESS_LOCKED`.

### `overlay(taskId)`

Zwraca geometrię. Przed przypuszczeniem serwer odmawia i nie daje odcinków.

### `imageObjectUrl(taskId)`

Pobiera kadr JPEG i zwraca adres obiektu przeglądarki. Wołać, gdy analiza jest skończona. Adres trzeba zwolnić przez `URL.revokeObjectURL`, gdy ekran znika.

### `deleteTask(taskId)`

Kasuje zdjęcie i wynik. Odkrycie zostaje na serwerze.

### `glossary()`

Zwraca 88 figur. Każda ma `id`, `nazwa`, `odkryta` i `schemat`. Schemat ma `punkty` z `x` i `y` w kwadracie od 0 do 1 oraz `odcinki` jako pary pozycji. Jest też atrybucja.

### `tutorial(figureId)`

Zwraca kroki albo stan w przygotowaniu. Identyfikator w adresie jest kodowany, bo zawiera spacje.

### `startQuiz()`

Losuje quiz. W odpowiedzi nie ma pola poprawnej figury.

### `gradeQuiz(quizId, answers)`

Wysyła wszystkie odpowiedzi jednym żądaniem. Nie zmienia odkryć.

### `learningHistory()`

Zwraca odkrycia i zakończone quizy.

## `src/session.tsx`

### `SessionProvider`

Przy pierwszym rysowaniu pyta `currentAccount`. Trzyma ostatnią odpowiedź albo pustą wartość, gdy sesji nie ma. `ready` staje się prawdą po tej odpowiedzi, także przy odmowie.

### `useSession()`

Zwraca konto, znacznik gotowości, funkcję odświeżenia i funkcję ustawienia konta. Wołać tylko wewnątrz dostawcy. Poza nim przerywa działanie strony.

## `src/copy.ts`

### `RULES`

Pięć zdań pokazywanych tylko przed założeniem konta. Mówią, że hasło zostaje jako skrót, zdjęcie służy rozpoznaniu, historii i nauce, nie służy treningowi sieci, miejsce i kierunek z pliku są usuwane, a zdjęcie i konto da się usunąć. Odkrycie zostaje po usunięciu zdjęcia i znika razem z kontem.

## `src/components/Glass.tsx`

### `Glass`

Owija treść szkłem o małym przesunięciu. Na pasku `cornerRadius` zostaje zerem. Pod spodem zostaje półprzezroczyste tło, gdy przeglądarka nie pokazuje załamania. Kadr zdjęcia tego komponentu nie używa.

Biblioteka dokłada warstwy z `top: 50%` i własny krój. W arkuszu te warstwy są wyjęte z biegu dokumentu, a treść zostaje w kroju Public Sans i w szerokości kolumny. Układ nie zależy od załamania.

## `src/components/Credit.tsx`

### `Credit`

Pokazuje autorów, kulturę, licencję i odnośnik do opisu licencji. Nie wmalowuje tego w piksele. Stoi tylko na dole Konta, pod wyjściem i usunięciem. Odkrycia, samouczek, quiz i kadr zdjęcia tego akapitu nie mają. Nie ma ikony, która by go otwierała.

## `src/components/GuessForm.tsx`

### `GuessForm`

Pyta „Co tu widzisz?”. Uczeń zaznacza nazwy z glosariusza albo „Nie rozpoznaję żadnej.”. Szukanie filtruje listę po polsku, bez zmiany wielkości liter. Przycisk „Zapisz przypuszczenie” jest wyłączony, dopóki nic nie wybrano albo dopóki zdjęcie jeszcze się nie przyjęło. Samo zapisanie wyboru nie rysuje linii. Odkrycie powstaje po stronie serwera, tylko gdy figura jest i w tym wyborze, i na rysunku.

## `src/components/PhotoFrame.tsx`

### `PhotoFrame`

Kładzie obraz na szerokość ekranu, z małym oddechem przy krawędzi, poza kolumną 28 rem. Dzieci leżą na tym samym prostokącie i służą liniom. Gdy `wave` jest prawdą, po obrazie jedzie jeden jasny pas. Zaczyna w całości na lewo od zdjęcia, przechodzi przez kadr i znika za prawą krawędzią. Dopiero potem wjeżdża znowu z lewej. Kadr przycina pas, więc nie wychodzi na margines strony. Przy `prefers-reduced-motion` pas nie jedzie i stoi na środku zdjęcia.

## `src/components/PhotoGallery.tsx`

### `PhotoGallery`

Siatka trzech kolumn. Kafelek skończonej analizy jest kadrem z `GET /cd/v1/zadania/{id}/obraz`. Ciasteczko sesji idzie samo, bo to ten sam adres. Zdjęcie bez kadru, analiza w toku i niepowodzenie są ciemnym kafelkiem ze zdaniem stanu. Błąd odczytu obrazu też zamienia kafelek na to zdanie. Stuknięcie otwiera `/zadania/:id`. Pusta lista nie rysuje kafelków. Zdanie „Nie ma jeszcze zdjęcia.” pisze Niebo.

## `src/components/Drawing.tsx`

### `Drawing`

Rysuje obraz i SVG o tym samym prostokącie, w kadrze na szerokość ekranu. Linia jest kością słoniową i ma co najmniej 2 piksele CSS przez `vector-effect: non-scaling-stroke`. Linia przerywana dostaje kreski, gdy odcinek ma `przerywany`. Punkt zmierzony (`wnioskowany` fałsz) jest pełnym kołem. Punkt dorysowany (`wnioskowany` prawda) jest kwadratem bez wypełnienia. Rozmiar znaku rośnie z krótszym bokiem kadru, żeby został widoczny i na małym kadrze, i na zdjęciu z telefonu. Numeru HIP nie ma.

Przy każdej narysowanej nazwie jest pole, domyślnie włączone. Gdy „Gwiazdy na zdjęciu” są włączone, wyłączenie tego pola chowa całą tę figurę: linie, linię przerywaną, kwadraty i koła zmierzone. Gwiazda zapisana w dwóch figurach znika tylko z odznaczonej. Pole „Gwiazdy na zdjęciu” jest domyślnie włączone. Wyłączenie chowa cały rysunek wszystkich figur: linie, linie przerywane, kwadraty i koła. Zostaje samo zdjęcie. Włączenie przywraca figury według ich własnych pól i nie kasuje tych pól. W nakładce są tylko punkty figur. Osobnej listy wszystkich detekcji API nie ma. Pod rysunkiem zostaje legenda dwóch znaków. Atrybucji pod kadrem nie ma. Jest na dole Konta.

## `src/components/Shell.tsx`

### `Shell`

Gdy sesja jeszcze się sprawdza, pokazuje zdanie „Czytam sesję.” Bez sesji przenosi na `/wejscie`. Z sesją rysuje kolumnę i dolny pasek. Paska nie poprzedza ikona. Pasek ma cztery cele: Niebo, Odkrycia, Quizy, Konto. Tras `/historia` i `/nauka` nie ma.

## Ekrany

### `Enter` (`/wejscie`)

Pyta o nazwę i hasło. Po sesji przenosi na niebo. Zalogowanego przenosi od razu. Zdanie po rejestracji bierze ze stanu przejścia. Hasło czyści po próbie. Główna czynność to „Wejdź”.

### `Register` (`/rejestracja`)

Pokazuje pięć zasad i wymaga potwierdzenia „Zapoznałem się z zasadami i je potwierdzam.”, zanim da się założyć konto. Przycisk jest wyłączony bez tego potwierdzenia. Po sukcesie przenosi na wejście ze zdaniem, że konto jest gotowe. Nie otwiera sesji. Hasło czyści także po odmowie.

### `Sky` (`/`)

Przyjmuje zdjęcie z aparatu albo z pliku. Nie powtarza zasad ani nie pyta o potwierdzenie. Plik widać od razu, z lokalnego adresu obiektu, bo serwer oddaje kadr dopiero po analizie. Na wierzchu jest pytanie „Co tu widzisz?”. Zdjęcie pod spodem jest przyciemnione. Strona zostaje na `/`. Gdy przycisk „Zrób zdjęcie” na iPhonie nie miał ogniskowej i klient dopisał 25 mm, pod spodem stoi notatka: w pliku nie było ogniskowej, przyjęto główny obiektyw iPhone’a, 25 mm. Wybór pliku tej notatki nie dostaje.

Po zapisie przypuszczenia okienko znika. Gdy analiza jest już `ZAKONCZONE`, od razu wchodzi kadr z serwera i nakładka. Fali nie ma. Gdy stan jest `W_KOLEJCE` albo `W_TOKU`, zdjęcie zostaje odkryte, idzie po nim jedna fala i zdanie „Zdjęcie jest analizowane.”. Fala wjeżdża z lewej, poza kadr, i schodzi całkiem w prawo, zanim zacznie od nowa. Po dojściu do końca fala znika i wchodzi rysunek. Przy `NIEPOWODZENIE` zostaje zdanie serwera, bez linii. Stan zadania jest pytany co dwie sekundy.

Niżej jest galeria zdjęć tego konta, w trzech kolumnach, zamiast listy „Ostatnie”. Zanim pierwsza strona wróci, jest zdanie „Czytam zdjęcia.”. Pusta galeria mówi „Nie ma jeszcze zdjęcia.”. Gdy któreś zdjęcie czeka, pierwsza strona odświeża się co dwie sekundy, a wcześniej wczytane starsze pozycje zostają. „Starsze zdjęcia” dokleja następną stronę. Stuknięcie miniatury otwiera `/zadania/:id`.

### `TaskPage` (`/zadania/:taskId`)

Co dwie sekundy czyta stan. Skończone zdjęcie z zapisanym przypuszczeniem otwiera rysunek samo, bez przycisku „Otwórz rysunek”. Brak przypuszczenia pokazuje to samo okienko co Niebo. W kolejce i w toku, już po zapisie, widać falę i zdanie „Zdjęcie jest analizowane.”. Niepowodzenie pokazuje zdanie serwera i nie rysuje linii. Trzy zakończenia są trzema zdaniami z serwera: figury narysowane, analiza skończona bez rysunku, analizy nie dokończono. Usunięcie jest na dole i wymaga drugiego kliknięcia. Po usunięciu powrót jest na `/`.

### `DiscoveriesPage` (`/odkrycia`)

Czyta `GET /glosariusz` i pokazuje wszystkie 88 figur. Zanim odpowiedź wróci, jest zdanie „Czytam figury.”. Kolejność: najpierw odkryte, potem nieodkryte. W każdej grupie nazwy są alfabetycznie po polsku. Kafelek to odnośnik: po lewej kwadratowy schemat, po prawej nazwa. Odkryta figura ma białe linie i białe pełne koła. Nieodkryta jest tym samym rysunkiem przyciemnionym, a nazwa jest przygaszona. Stuknięcie otwiera `/odkrycia/:id`. Nie ma odnośnika do zdjęcia ani dopisku „zdjęcie usunięte”. Zdjęcia zostają w galerii na Niebo. Atrybucji na dole nie ma. Czytanie nie zmienia odkryć.

`sortFigures` kopiuje listę i układa ją tak, jak wyżej. Nie zmienia tablicy z odpowiedzi.

`Shape` rysuje `schemat` w kwadracie od 0 do 1. Odcinek, którego pozycja nie wskazuje punktu, jest pomijany. Nieodkryta figura dostaje klasę `dim`.

### `TutorialPage` (`/odkrycia/:figureId`)

Pokazuje kroki albo zdanie „Ten samouczek jest w przygotowaniu.” To nie jest komunikat o zdjęciu. „Wróć do odkryć” prowadzi na `/odkrycia`. Atrybucji pod spodem nie ma. Samouczek da się czytać przed odkryciem.

### `QuizPage` (`/quiz`)

Start losuje pięć schematów. „Wróć do quizów” prowadzi na `/quizy`. Schemat jest w kwadracie, bez numerów i bez nazwy. Cztery nazwy są przyciskami. Po piątej odpowiedzi wszystkie idą jednym żądaniem. Wynik pokazuje liczbę trafień i poprawną nazwę przy każdym pytaniu. Quiz nie odkrywa figury. Zdanie na starcie mówi o tym wprost. Atrybucji na tej stronie nie ma.

### `QuizzesPage` (`/quizy`)

Na górze jest „Zacznij quiz”. Otwiera `/quiz`. Pod spodem lista zakończonych quizów: trafione z liczby pytań i czas. Pusta lista mówi „Nie ma zakończonego quizu.”, a przycisk startu zostaje nad tym zdaniem. Czytanie nie otwiera pytań ponownie.

### `AccountPage` (`/konto`)

Pokazuje nazwę, liczbę odkryć i liczbę zdjęć. „Wyjdź” zamyka sesję. „Usuń konto” wymaga drugiego kliknięcia „Usuń konto i dane”. Pod spodem jest zdanie, że kasowane są sesje, zdjęcia, odkrycia i quizy oraz że tej samej nazwy można użyć później jako pustego konta.

Na samym dole jest nagłówek „Licencja figur” i atrybucja z glosariusza: autorzy, kultura western, CC BY-SA i odnośnik do opisu licencji. Zanim tekst wróci, widać „Czytam.”. Gdy odczyt się nie uda, zostaje zdanie błędu. Ikony nie ma. To jedyne miejsce tego zdania: Odkrycia, samouczek i quiz go nie pokazują.

## `src/App.tsx` i `src/main.tsx`

`App` składa trasy. Wejście i rejestracja są poza paskiem. Reszta jest w `Shell`. Adresy z sesją to `/`, `/zadania/:taskId`, `/odkrycia`, `/odkrycia/:figureId`, `/quiz`, `/quizy` i `/konto`. Tras `/historia` i `/nauka` nie ma.

`main` ładuje kroje, osadza router i dostawcę sesji. Brak elementu `root` przerywa start strony.
