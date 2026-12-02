# Listy kandydatów

Ten pakiet bierze graf jednego kadru, już po triangulacji Delaunaya, oraz zamrożone wagi i zwraca listy punktów. Triangulacja Delaunaya łączy punkty tak, że okrąg opisany na trójkącie nie zawiera innego punktu. Każda lista należy do jednej z 88 figur zachodnich i bywa dłuższa niż liczba jej gwiazd.

Na zdjęciu ucznia jedynym odbiorcą tych list jest rysunek w `nakladka`. Backend pakietu nie woła. Woła `rozpoznaj_zdjecie`, a ta funkcja woła `recognize`. Funkcja `match_frame` z `dopasowanie_kadru` list nie czyta na tej drodze. Strony podglądu list w tym module nie ma. Jej opis jest w `dokumentacja_obsoleted.md`.

Pakiet nie liczy triangulacji, nie nadaje numeru HIP (katalog Hipparcosa, numer gwiazdy) i nie rysuje odcinków. Indeks w liście jest pierwotnym numerem wiersza detekcji, z pola `wiersze` grafu, nie numerem węzła po cięciu do 80 najjaśniejszych punktów i nie numerem HIP.

## Wagi

Domyślny plik to `modul_ml/model_b_trening/wyniki/wagi.pt`. Jest epoką 9 treningu na 200 000 kadrach syntetycznych, ziarno generatora liczb losowych równe 3. Progi obecności wynoszą 0,05 przy dwóch gwiazdach katalogu, 0,10 przy trzech, 0,14 przy czterech oraz 0,18 przy pięciu i więcej. Leżą w przedziale od zera wyłącznie do jedynki włącznie. Długości list leżą między 7 a 24 i są w tym samym pliku. Sam `wagi.json` opisuje przebieg bez tensorów. Da się z niego odczytać progi, ale nie da się nim policzyć sieci.

Wagi epoki 30 z treningu na 20 000 kadrach, leżące w `serwisy/naprawa`, ten odczyt odrzuca. Plik pojedynczej epoki, bez dopisanych progów, też nie służy do list. Archiwum epok nie zostało skopiowane do tego modułu. Leży w `modul_ml_testy/model_b_trening/wyniki/epoki`.

Starsze progi 0,01, 0,08, 0,06 i 0,14 pochodzą z przebiegu epoki 28 na mniejszym zbiorze. Ten plik wag ich nie niesie. Opis tamtego przebiegu jest w `dokumentacja_obsoleted.md` i nie jest regułą tego modułu.

`load_rules` sprawdza, że format pliku to `model_b_wagi 3`, wczytuje stan do sieci `ModelB` i zostawia ją w trybie oceny, na procesorze. 88 identyfikatorów jest porównywanych pozycja po pozycji z katalogiem kresek `dane/figury_western.json`. Różnica na którejkolwiek pozycji zatrzymuje odczyt, bo kolumna sieci należałaby do innej figury niż łamana katalogu.

Sieć nie jest tu napisana drugi raz. `ModelB`, `load_checkpoint`, `triple_pool` i `presence_class` pochodzą z pakietu `model_b` w `model_b_trening/src`. Liczba wag zostaje tą, którą trening sprawdził: 27 675.

## Jedno przejście

`recognize` dostaje tekst grafu, obiekt sieci i reguły. Tekstu weryfikacji, numeru HIP i piksela wśród argumentów nie ma.

1. Odczyt grafu. Uszkodzony kontrakt kończy się błędem. List nie ma.
2. Niepusta odmowa grafu pomija sieć. Wynik ma ten sam powód i 88 pustych list. Wartość obecności jest pusta, a nie zerem. Zero udawałoby, że sieć oceniła figurę jako nieobecną.
3. Przy pustej odmowie jedno przejście zwraca logity, czyli liczby przed funkcją logistyczną. Funkcja logistyczna, zwana też sigmoidem, zamienia je na przedział od 0 do 1 już poza grafem wag, bez gradientu. Głowa szumu i głowa gwiazdy pola zostają w pliku wag, bo uczenie ich używa. Przy zdjęciu te dwie mapy nie są liczone. Listy biorą się z głowy figur i z głowy obecności.
4. Punkty jednej figury są ustawiane malejąco według tej wartości. Przy remisie wygrywa mniejszy indeks węzła. Lista urywa się na długości z wag. Gdy obecność jest ostro mniejsza niż próg klasy tej figury, lista jest pusta. Przy równości z progiem lista powstaje.
5. Indeks węzła jest zamieniany na pierwotny numer wiersza detekcji.

Kolejność 88 list jest kolejnością głów sieci, a ta jest kolejnością kluczy w katalogu kresek.

Wartość 0,5 nie jest progiem wpuszczenia na listę i nie jest progiem rysowania. W treningu służy tylko do porównywania epok. Rysunek może wziąć punkt z wartością 0,2, gdy boki trójkąta zgadzają się z katalogiem.

## Zapis list

`render_pool` pisze kontrakt `model_b_pula 1`. Zdjęcie trzyma ten tekst tylko wewnątrz procesu. Backend go nie dostaje.

`format` jest napisem `model_b_pula 1`. `odmowa` jest pusta albo jest nazwą odmowy triangulacji. `figury` ma zawsze 88 obiektów. Każdy ma, w tej kolejności: `identyfikator`, `gwiazdy_katalogu`, `dlugosc_listy`, `logistyczna_obecnosci`, `prog_obecnosci`, `wpuszczona`, `punkty`. Punkt ma `indeks` i `logistyczna`. Współrzędnych i numeru HIP w tym pliku nie ma.

Gdy żadna lista nie złoży figury, o pustej nakładce decyduje rysunek, nie ten pakiet. Ten pakiet zapisuje to, co wyszło z progu i z długości, także przy dwóch punktach na liście.

## Testy

Z katalogu `modul_ml/rozpoznawanie`: `python -m pytest`. Testy na prawdziwym `wagi.pt` oczekują epoki 9 i progów 0,05, 0,10, 0,14, 0,18.
