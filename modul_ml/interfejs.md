# Moduł rozpoznawania w narzędziu do nauki gwiazdozbiorów

Ten dokument opisuje, po co w narzędziu jest katalog `modul_ml` i jak reszta programu ma z niego korzystać. Da się go czytać bez innych plików. Skróty są rozwinięte przy pierwszym użyciu.

## Rola

Narzędzie służy osobie, która uczy się rozpoznawać figury nieba na własnym zdjęciu. Zdjęcie jest plikiem z aparatu albo telefonu: nocne niebo, czasem z latarniami przy horyzoncie. Backend, czyli część programu, która przyjmuje plik od przeglądarki, oddaje całą treść tego pliku funkcji opisanej niżej. Funkcja zwraca kadr, na którym wolno rysować, oraz listę figur. Każda figura ma punkty i odcinki. Backend kładzie te odcinki na zwróconym kadrze. Sam nie szuka gwiazd, nie uruchamia sieci i nie liczy obrotu nieba.

Moduł nie zakłada konta, nie trzyma kolejki zadań i nie porównuje przypuszczenia ucznia z wynikiem. Te rzeczy należą do backendu. Moduł nie dostaje identyfikatora osoby ani nazwy figury, którą uczeń wybrał.

## Wywołanie

Jedyna funkcja dla reszty programu:

```python
from modul_ml import rozpoznaj_zdjecie

wynik = rozpoznaj_zdjecie(bajty_zdjecia)
```

Katalog nadrzędny wobec `modul_ml` musi być na ścieżce importu Pythona. Funkcja nie czyta katalogu roboczego procesu.

`bajty_zdjecia` to cały plik zdjęcia trzymany w pamięci, nie ścieżka na dysku i nie sama tablica pikseli. W tych bajtach jest nagłówek kontenera, blok metadanych EXIF (Exchangeable Image File Format, wymienny format pliku obrazu) oraz piksele. Z EXIF używane są tylko orientacja, czyli znacznik 274, oraz ogniskowa ekwiwalentna 35 mm, czyli znacznik 41989. Ogniskowa ekwiwalentna 35 mm jest taką ogniskową, jaką miałby aparat na błonie o szerokości 35 mm, żeby objąć to samo pole widzenia. Przyjmowane formaty to JPEG, PNG, WebP, BMP, TIFF oraz HEIC i HEIF.

Limit rozmiaru pliku stawia backend, zanim odda bajty. Ta funkcja limitu nie powtarza.

## Układ pikseli

Współrzędne są w kadrze po zastosowaniu orientacji EXIF. Oś x rośnie w prawo, oś y w dół, początek jest w lewym górnym rogu. `wynik.szerokosc` i `wynik.wysokosc` są rozmiarem tego kadru w pikselach.

`wynik.kadr_jpeg` jest tym samym kadrem zapisanym jako JPEG, bez bloku metadanych. Jakość zapisu wynosi 80. Wymiary w pikselach są wymiarami pełnego kadru po obrocie, nie pomniejszonej miniatury. Backend ma rysować odcinki na tym JPEG-u. Rysowanie na surowym pliku z aparatu rozjedzie linie, bo plik HEIC bywa już obrócony przez kontener, a plik JPEG często niesie obrót tylko w znaczniku.

Gdy pliku nie da się odczytać, `kadr_jpeg` jest pusty, a szerokość i wysokość są zerem.

## Co wraca

`wynik` jest obiektem `WynikRozpoznania`.

- `szerokosc` i `wysokosc` — liczby całkowite, piksele kadru po obrocie.
- `kadr_jpeg` — bajty JPEG albo pusty ciąg bajtów.
- `nakladka_pusta` — prawda, gdy nie ma żadnej figury do narysowania.
- `kod` — `None`, gdy figury są. Przy pustej nakładce jest jednym z napisów z tabeli niżej.
- `figury` — krotka obiektów `FiguraNakladki`. Przy pustej nakładce jest pusta.

Figura:

- `identyfikator` — napis z katalogu kresek, na przykład `CON western Ori`. Kolejność liter jest częścią identyfikatora. Nie jest to numer gwiazdy.
- `nazwa` — podpis dla człowieka, na przykład `Orion`. Na odcinki nie wpływa.
- `punkty` — wierzchołki, które leżą w prostokącie kadru. Gwiazda poza kadrem nie wchodzi i nie łączy sąsiadów na skróty.
- `odcinki` — odcinki łamanej.

Punkt, obiekt `PunktNakladki`:

- `x`, `y` — piksele, liczby zmiennoprzecinkowe. Środek detekcji albo rzut katalogu.
- `hip` — numer katalogu Hipparcosa (HIP). HIP jest numerem gwiazdy w katalogu, nie numerem wiersza na zdjęciu.
- `wnioskowany` — prawda, gdy piksel jest rzutem kierunku z katalogu, bo w oknie dwunastu minut łuku nie było detekcji. Fałsz, gdy piksel jest środkiem wykrytej gwiazdy.
- `indeks` — numer wiersza detekcji, od zera, albo `None`, gdy punkt jest wnioskowany. Zero byłoby pierwszą detekcją, więc brak wiersza nie jest zerem.

Odcinek, obiekt `OdcinekNakladki`:

- `indeks_a`, `indeks_b` — pozycje w `punkty` tej samej figury, od zera. Nie są numerami HIP i nie są numerami wierszy detekcji.
- `przerywany` — prawda, gdy choć jeden koniec ma `wnioskowany` równe prawdzie. Linia ciągła łączy dwa środki detekcji. Linia przerywana mówi, że choć jeden koniec został dorysowany z katalogu.

Kolejność punktów w figurze jest kolejnością gwiazd tej figury w katalogu kresek, z pominięciem gwiazd poza kadrem. Kolejność figur jest kolejnością, w której rysunek je zostawił po wyborze jednej pozy kadru.

## Kody pustej nakładki

| Kod | Kiedy |
| --- | --- |
| `UNREADABLE_IMAGE` | Bajty nie są zdjęciem, obraz nie ma trzech kanałów albo krótszy bok ma mniej niż 32 piksele. |
| `BAD_PROFILE` | Krzywa jasności nie jest sRGB ani Display P3, albo obraz jest już liniowy. sRGB i Display P3 są profilami barwnymi, z których detektor umie policzyć zliczenia liniowe. Pomiar gwiazd jest wtedy pomijany. |
| `NO_CAMERA` | W pliku nie ma ogniskowej ekwiwalentnej 35 mm. Bez niej odcinek na zdjęciu nie jest kątem na niebie, więc figura nie powstaje. |
| `TOO_FEW_POINTS` | Po detekcji zostały mniej niż trzy punkty. Trójkąta nie ma z czego złożyć. |
| `NO_POSE` | Sieć albo geometria nie złożyły figury, która przechodzi progi opisane niżej. Ten sam kod dostaje graf, którego nie da się ztriangulować, oraz strumień, z którego nie da się policzyć jasności. |
| `POSE_CONFLICT` | Dwie pozy nieba mają tę samą, najwyższą liczbę gwiazd pola i leżą dalej niż jeden stopień od siebie. Nakładka nie wybiera jednej z nich. |

Przy kodzie innym niż `UNREADABLE_IMAGE` kadr JPEG wraca, żeby backend mógł pokazać zdjęcie bez linii.

## Jak powstaje rysunek

Kroki są zawsze te same. Plików pośrednich backend nie widzi.

1. Detekcja czyta cały plik, obraca piksele według EXIF i szuka środków gwiazd. Para bliższa niż jedna szerokość połówkowa gwiazdy jest scalana. Szerokość połówkowa jest szerokością obrazu gwiazdy w połowie jej wysokości. Gęsta, prawie pozioma linia jasnych punktów, czyli rząd lamp, odpada, chyba że po wycięciu zostałoby mniej niż 24 punkty. Zostaje co najwyżej 1000 najjaśniejszych. Punkt niesie piksel, strumień i bit saturacji. Saturacja znaczy, że gwiazda weszła w sufit jasności przetwornika.
2. Graf. Do triangulacji Delaunaya wchodzi co najwyżej 80 najjaśniejszych detekcji. Triangulacja Delaunaya łączy punkty tak, że okrąg opisany na trójkącie nie zawiera innego punktu. Siatka jest na kierunkach z macierzy kamery, nie na surowych pikselach. Reszta detekcji zostaje w pamięci i służy później dopasowaniu gwiazd do katalogu. Gdy ogniskowej nie ma, graf dostaje odmowę `brak_kamery` i na tym zdjęcie się kończy kodem `NO_CAMERA`, o ile punktów było dość. Siedmiu prób ogniskowej ta droga nie liczy.
3. Sieć. Zamrożone wagi leżą w `modul_ml/model_b_trening/wyniki/wagi.pt`. To jest epoka 9 treningu na 200 000 kadrach syntetycznych, ziarno generatora liczb losowych równe 3. Sieć ma trzy warstwy przekazu wiadomości, szerokość 64 i 88 głów, po jednej na zachodnią figurę. Razem 27 675 wag. Dla każdej figury zwraca wartość obecności oraz wartość funkcji logistycznej przy punktach grafu. Funkcja logistyczna, zwana też sigmoidem, zamienia liczbę przed progiem na przedział od 0 do 1. Numeru HIP sieć nie zna.
4. Lista. Figura dostaje listę punktów tylko wtedy, gdy jej obecność jest nie mniejsza niż próg jej grupy. Progi, zapisane w pliku wag, wynoszą 0,05 przy dwóch gwiazdach katalogu, 0,10 przy trzech, 0,14 przy czterech oraz 0,18 przy pięciu i więcej. Długość listy tej figury też jest w pliku wag i leży między 7 a 24. Indeks na liście jest pierwotnym numerem wiersza detekcji, nie numerem węzła po cięciu do 80. Wartość 0,5 nie jest progiem rysowania.
5. Rysunek. Katalog kresek to `dane/figury_western.json` w korzeniu repozytorium, 88 figur zachodnich. Katalog gwiazd to `dane/hyg_v42.csv`. Jedna skala ogniskowej obowiązuje cały kadr i leży w przedziale od 0,94 do 1,06 razy ogniskowa zapisana w pliku. Głosują tylko figury, które przy swojej trójce mają co najmniej cztery własne trafienia. Wygrywa skala o największej liczbie gwiazd pola. Przy remisie zostaje skala bliższa jedynce. Gdy nikt nie ma czterech trafień, skala zostaje 1.

Trójka punktów z listy musi mieć te same stosunki boków, te same długości boków i ten sam znak orientacji co trójkąt katalogu. Okno stosunku to cztery minuty łuku przez najdłuższy bok. Okno długości to dwadzieścia minut łuku na każdym boku. Zostaje trójka, która kładzie najwięcej gwiazd tej figury w dwunastu minutach łuku od detekcji. Remis rozstrzyga mniejszy błąd boków, a dopiero potem większa suma odpowiedzi sieci.

Obrót Wahby jest jedną macierzą obrotu złożoną z par kierunków: kierunek katalogu i promień z piksela. Jest liczony drugi raz na gwiazdach, które weszły w okno dwunastu minut, nie tylko na trzech wierzchołkach trójki. Gwiazda w prostokącie bez detekcji w tym oknie jest wnioskowana.

Figura jest rysowana, gdy co najmniej połowa jej wierzchołków leżących w prostokącie siedzi na detekcji. Dokładnie trzy trafienia nie wystarczą, chyba że poza ma inne potwierdzenie: co najmniej cztery gwiazdy pola albo inną figurę tej pozy z co najmniej czterema trafieniami. Gwiazda pola jest gwiazdą katalogu do 6,5 wielkości widomej, która nie była wierzchołkiem trójki albo pary użytej do obrotu. Wielkość widoma jest mniejsza dla jaśniejszej gwiazdy.

Figura o dwóch gwiazdach bierze z katalogu do ośmiu sąsiadów w promieniu piętnastu stopni, nie słabszych niż 6,5 wielkości. Sąsiad tylko sprawdza trójkę. Na łamaną nie wchodzi.

Na końcu zostaje jedna poza: ta, przy której najwięcej gwiazd pola wpada w dwanaście minut od detekcji. Figura dalsza niż jeden stopień od tej pozy odpada. Dwie pozy o tej samej, najwyższej liczbie, dalsze od siebie niż jeden stopień, dają kod `POSE_CONFLICT` i pustą listę.

## Czego to wywołanie nie uruchamia

W tym samym katalogu leżą jeszcze dwa pakiety, których `rozpoznaj_zdjecie` nie importuje.

Generator kadrów syntetycznych, `generator_syntetyczny`, rysuje sztuczne listy punktów do treningu. Nie jest wołany przy zdjęciu ucznia. 200 000 gotowych kadrów nie leży w tym module. Leży w `modul_ml_testy/generator_syntetyczny/wyniki_uczenie`.

Trening sieci, `model_b_trening`, uczy wagi. Przy zdjęciu czytany jest tylko plik `wagi.pt` i opis w `wagi.json`. Archiwum pięćdziesięciu epok i zapisane grafy uczące leżą w `modul_ml_testy/model_b_trening/wyniki`.

Pakiet `dopasowanie_kadru` dostarcza geometrii, katalogu i indeksu trójkątów, z których korzysta rysunek. Funkcja `match_frame` z tego pakietu, która szuka ogniskowej z trójkąta nawet bez EXIF i zapisuje plik `nakladka 1`, nie jest wołana. Jej opis jest w `dopasowanie_kadru/dokumentacja_obsoleted.md`.

Stron podglądu w tym module nie ma. Zachowana kopia ze stronami, z kadrami i z epokami jest katalogiem `modul_ml_testy`.
