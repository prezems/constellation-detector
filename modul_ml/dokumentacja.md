# Od zdjęcia do nakładki

Ten katalog, `modul_ml`, jest częścią narzędzia, którą woła backend. Jedyna funkcja dla reszty programu to `rozpoznaj_zdjecie` w pliku `__init__.py`. Dostaje całą treść pliku zdjęcia w pamięci i zwraca kadr oraz figury do narysowania. Pełny kontrakt pól i kodów jest w `interfejs.md` obok. Ten plik opisuje drogę liczenia.

Skróty przy pierwszym użyciu. EXIF (Exchangeable Image File Format) jest wymiennym formatem metadanych zdjęcia. Znacznik 274 to orientacja, znacznik 41989 to ogniskowa ekwiwalentna 35 mm, czyli ogniskowa aparatu na błonie o szerokości 35 mm o tym samym polu widzenia. HIP (katalog Hipparcosa) jest numerem gwiazdy. Wielkość instrumentalna jest jasnością policzoną ze strumienia detekcji, wzorem `m = −2,5 log10(flux)`, a nie wielkością z katalogu. Triangulacja Delaunaya łączy punkty tak, że okrąg opisany na trójkącie nie zawiera innego punktu. Obrót Wahby jest jedną macierzą obrotu złożoną z par kierunków. Funkcja logistyczna, zwana też sigmoidem, zamienia liczbę przed progiem na przedział od 0 do 1. sRGB i Display P3 są profilami barwnymi, z których detektor umie przejść do zliczeń liniowych.

Starsze katalogi w `serwisy/` zostają nietknięte i czytają własne wagi, te z treningu na 20 000 kadrach. Procedura tej drogi jest w `model_architecture.md` w korzeniu repozytorium. Poprzednia procedura, z grafem wszystkich punktów i z progiem pięciu gwiazd, leży w `model_architecture_obsoleted.md`. Tutaj sieć czyta graf co najwyżej osiemdziesięciu najjaśniejszych punktów, a rysunek dostraja skalę ogniskowej zapisanej w pliku.

## Kolejność przy zdjęciu

1. Detekcja, pakiet `model_a`, zwraca punkty: piksel, strumień, bit saturacji. Po scaleniu par bliższych niż jedna szerokość połówkowa odpada gęsta, prawie pozioma linia jasnych punktów, czyli rząd lamp. Szerokość połówkowa jest szerokością obrazu gwiazdy w połowie jej wysokości. Gdy zostałoby mniej niż 24 punkty, linia zostaje. Potem lista jest cięta do 1000 najjaśniejszych. Generator lamp nie rysuje, więc ten filtr na kadrze syntetycznym nic nie zdejmuje. Brak ogniskowej nie jest odmową detektora: macierz kamery jest wtedy pusta, a punkty i tak powstają. Obcy profil barwny daje odmowę `profil` i kod `BAD_PROFILE`. Krótszy bok poniżej 32 pikseli jest błędem odczytu i kodem `UNREADABLE_IMAGE`.
2. Graf, pakiet `triangulacja`, funkcja `build_graph`. Do triangulacji Delaunaya wchodzi co najwyżej 80 najjaśniejszych detekcji. Stała jest nazwana raz, w `triangulacja/src/triangulacja/jasne.py`. Reszta punktów zostaje przy wyniku detekcji i służy rysunkowi. Węzeł pamięta pierwotny numer wiersza. Cecha węzła to `m − m10` oraz bit saturacji. `m10` jest 10. percentylem wielkości instrumentalnej na tych węzłach, nie na całym pliku. Zdjęcie woła `build_graph` jeden raz. Gdy macierzy nie ma, odmowa grafu to `brak_kamery` i kod wyniku to `NO_CAMERA`. Funkcja `focal_trial_graphs`, która przy pustej kamerze liczy siedem grafów na logarytmie pola od 10° do 78°, na tej drodze nie jest wołana.
3. Sieć. Trzy warstwy przekazu wiadomości, szerokość 64, 88 głów figur, głowa szumu, głowa gwiazdy pola i głowa obecności. Razem 27 675 wag. Głowa szumu i głowa gwiazdy pola powstają przy przejściu, bo trening ich potrzebował. Do list nie wchodzą. Sieć odpowiada na 88 figur naraz. Nie zna numeru HIP.
4. Listy, pakiet `rozpoznawanie`, funkcja `recognize`. Czyta `model_b_trening/wyniki/wagi.pt`, epokę 9, i wpisuje do listy pierwotny numer wiersza, nie numer węzła po cięciu. Figura, której obecność jest poniżej progu jej grupy liczebności, dostaje pustą listę. Progi wynoszą 0,05, 0,10, 0,14 i 0,18. Leżą w przedziale (0, 1]. Długości list leżą między 7 a 24.
5. Rysunek, pakiet `nakladka`, funkcja `dopasuj_z_kodem`. Dla trójki, która kształtem siada, dostraja skalę ogniskowej z pliku w przedziale 0,94–1,06. Zostawia trójkę o największej liczbie gwiazd tej figury na detekcjach, nie o największej sumie odpowiedzi sieci. Rysuje figurę, gdy co najmniej połowa jej wierzchołków w kadrze siedzi na detekcji i gdy jej obrót leży przy jednej pozie kadru, nie dalej niż jeden stopień. Brakująca gwiazda w prostokącie jest wnioskowana, a odcinek z takim końcem jest przerywany. Dwie pozy o tej samej, najwyższej liczbie gwiazd pola, dalsze niż jeden stopień, dają kod `POSE_CONFLICT`. Pełne okna, skala, figura o dwóch gwiazdach i gwiazdy pola są w `nakladka/dokumentacja.md`.

Funkcja `match_frame` w `dopasowanie_kadru` na tej drodze nie jest wołana. Szuka ona ogniskowej z trójkąta nawet bez EXIF i zapisuje plik `nakladka 1`. Zostaje w kodzie, bo testy geometrii jej używają, a rysunek importuje z tego pakietu promienie, katalog, indeks trójkątów i obrót Wahby. Opis tej drugiej drogi jest w `dopasowanie_kadru/dokumentacja_obsoleted.md`.

## Skąd liczby rysunku

Osiemdziesiąt punktów grafu: dość, żeby w szerokim kadrze zostało kilka figur, dość mało, żeby słaba gwiazda pola nie przecinała krawędzi między jasnymi wierzchołkami.

Skala 0,94–1,06 jest szersza niż błąd ±5%, z jakim generator zapisuje ogniskową, żeby zmieścić jeszcze krok siatki. Na zdjęciu ucznia ogniskowa bierze się z EXIF. Gdy jej nie ma, rysunek się nie zaczyna.

Okno dwunastu minut łuku jest oknem trafienia gwiazdy katalogu w detekcję. Okno dwudziestu minut jest oknem długości boku. Okno czterech minut przez najdłuższy bok jest oknem stosunku boków. Jeden stopień jest progiem, od którego dwie macierze obrotu są już innym niebem.

Rząd lamp. Na zdjęciu z horyzontem latarnie i odbicia bywają jaśniejsze od gwiazd i wchodzą między najjaśniejsze detekcje. Rząd latarni jest gęstą, prawie poziomą linią: duży odstęp w poziomie, małe nachylenie, wiele punktów na jednej prostej, rozpiętość przez dużą część szerokości i pokrycie co najmniej trzech sektorów. Łuk figury tego układu nie ma. Dolna połowa kadru nie jest z góry horyzontem, bo źle wycięty pas zabrałby prawdziwe gwiazdy. Dlatego gdy zostałoby mniej niż 24 punkty, linia zostaje. Progi są dobrane tutaj: odstęp 40 pikseli, nachylenie 0,05, pas 8 pikseli, co najmniej 8 punktów, rozpiętość 35% szerokości, trzy z sześciu sektorów, szukane wśród 40 najjaśniejszych.

Beczka Browna–Conrady’ego, czyli radialne ściągnięcie punktu ku środkowi kadru, jest w generatorze kadrów uczących. Rysunek na zdjęciu jej nie stosuje. Dostraja tylko skalę ogniskowej.

## Zbiory

Są trzy zestawy kadrów i nie wolno ich mieszać. W tym module nie leżą pliki kadrów. Leżą w katalogu `modul_ml_testy`, który jest zachowaną kopią ze stronami podglądu.

Zbiór odbioru ma 500 kadrów wylosowanych ziarnem 1. Ziarno jest numerem startowym generatora liczb losowych: to samo ziarno i ta sama liczba kadrów dają te same pliki. Nie uczy się na nich wag i nie dobiera na nich progu. Mają służyć późniejszemu pomiarowi całego narzędzia, już po geometrii. Tego pomiaru nie było.

Zbiór wcześniejszego treningu ma 20 000 kadrów ziarna 2 i zostaje w `serwisy/naprawa`. Wagi tamtego przebiegu, epoka 30, leżą w `serwisy/naprawa/model_b_trening/wyniki/wagi.pt`. Ten moduł tego pliku nie otwiera.

Zbiór tej linii ma 200 000 kadrów ziarna 3. Leży w `modul_ml_testy/generator_syntetyczny/wyniki_uczenie`. Piętnaście procent kadrów nie ma gwiazd katalogu: zostaje sam szum, co najmniej trzy punkty. Manifest po wygenerowaniu ma dokładnie 30 000 takich kadrów. Nazwy plików mają sześć cyfr, od `000001.txt`. Skład szumu: 20% gwiazd usuniętych, 10% fałszywych punktów, szum położenia 1,5 piksela, beczka na 80% kadrów, szum jasności o odchyleniu 0,3 na każdą gwiazdę, pole od 10° do 78°.

Numer kadru dzieli zbiór uczący na trzy role. Numer podzielny przez 10 służy tylko do dobrania progu „czy figurę wolno rozpatrywać” i do dobrania długości listy. Numer, który po dzieleniu przez 10 daje resztę 1, służy tylko do wyboru epoki. Pozostałe numery zmieniają wagi.

## Wagi, które zdjęcie otwiera

Trening poszedł na procesorze, od losowych wag, bez wczytywania pliku z dwudziestu tysięcy kadrów. Optymalizator Adam, krok 0,001, grupa 8 kadrów, 50 epok, ziarno startu sieci 0. Grafy nie mieściły się w pamięci naraz, więc każdy został zapisany raz, w `modul_ml_testy/model_b_trening/wyniki/grafy`.

Plik `wagi.pt` w tym module nie jest kopią ostatniej epoki. Jest kopią epoki 9, z dopisanymi progami i długościami list. Reguła wyboru epoki jest opisana w `model_b_trening/dokumentacja.md`. W tym przebiegu krótkie odzyski przez 50 epok zostały poniżej 0,90, a udział fałszywych trójek nie zszedł do 0,10. Odzysk figur od pięciu gwiazd przeszedł 0,90 w epoce 3. W tej grupie najniższy udział fałszywych trójek ma epoka 9. Jej liczby, na 20 000 kadrach wyboru epoki:

- odzysk figur od pięciu gwiazd: 0,9178, czyli 27 211 z 29 648 wystąpień, w których plik miał co najmniej pięć prawdziwych gwiazd figury i co najmniej trzy weszły do listy dwunastu najwyższych odpowiedzi,
- udział figur nieobecnych ze złożoną trójką: 0,1242, czyli 186 927 z 1 505 009,
- dwie gwiazdy: 0,5159 (1 410 z 2 733), trzy gwiazdy: 0,3873 (1 759 z 4 542), cztery gwiazdy: 0,6851 (3 348 z 4 887),
- strata tej epoki: 22,159.

Epoka 50 ma niższą stratę, 20,212, i wyższy odzysk długich figur, 0,9439, ale udział fałszywych trójek 0,1423 jest wyższy niż w epoce 9. Reguła jej nie bierze.

Progi w `wagi.pt`: 0,05 przy dwóch gwiazdach, 0,10 przy trzech, 0,14 przy czterech, 0,18 przy pięciu i więcej. Są to najwyższe progi, przy których odzysk danej grupy spada o co najwyżej jeden punkt procentowy. Długości 88 list są w `wagi.json`. Rozpoznawanie i rysunek czytają `wagi.pt`, nie plik pojedynczej epoki. Plików epok w tym module nie ma.

Porównanie obu treningów na wspólnych 500 kadrach ziarna 1 jest w `serwisy/porownanie_modeli_b.md`. Metryk całego narzędzia po geometrii, umownie nazywanych 80% i 95%, ten przebieg nie liczył.

## Czego zdjęcie nie woła

Generator syntetyczny zostaje w `generator_syntetyczny`, żeby dało się powtórzyć trening, ale `rozpoznaj_zdjecie` go nie importuje. Pętla treningu też nie jest wołana. Stron podglądu w tym module nie ma. Kopia ze stronami na portach 8766, 8767, 8768, 8770 i 8772 jest katalogiem `modul_ml_testy`.
