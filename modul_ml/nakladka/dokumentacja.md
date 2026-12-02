# Rysunek figur na kadrze

Ten pakiet bierze listę detekcji i listy kandydatów sieci, a zwraca figury, których trójkąty mają te same relacje boków co katalog. Samą wysoką odpowiedzią sieci figury nie rysuje. Backend woła `rozpoznaj_zdjecie` z katalogu `modul_ml`. Ta funkcja woła stąd `dopasuj_z_kodem`. `dopasuj_nakladke` zwraca tę samą listę figur bez kodu powodu, żeby starsze testy geometrii mogły porównać sam rysunek.

Wagi leżą w `modul_ml/model_b_trening/wyniki/wagi.pt`. To jest epoka 9 treningu na 200 000 kadrach syntetycznych, ziarno generatora liczb losowych równe 3. Progi obecności wynoszą 0,05 przy dwóch gwiazdach, 0,10 przy trzech, 0,14 przy czterech oraz 0,18 przy pięciu i więcej. Wag z `serwisy/naprawa`, czyli epoki 30 na 20 000 kadrach, ten rysunek nie otwiera.

Skróty przy pierwszym użyciu. HIP (katalog Hipparcosa) jest numerem gwiazdy. Funkcja logistyczna, zwana też sigmoidem, zamienia liczbę przed progiem na przedział od 0 do 1. Obrót Wahby jest jedną macierzą obrotu złożoną z par kierunków. EXIF (Exchangeable Image File Format) jest wymiennym formatem metadanych zdjęcia. Wielkość widoma jest mniejsza dla jaśniejszej gwiazdy.

Funkcja `match_frame` w `dopasowanie_kadru` nie jest wołana. Szuka ona ogniskowej z trójkąta nawet bez macierzy kamery i zapisuje plik `nakladka 1`. Jej opis jest w `dopasowanie_kadru/dokumentacja_obsoleted.md`. Strona, która dawniej rysowała ten sam algorytm w przeglądarce na porcie 8772, jest opisana w `dokumentacja_obsoleted.md` obok. W tym module tej strony nie ma.

## Co robi sieć, a co robi rysunek

Rozpoznawanie jest funkcją `recognize` z `modul_ml/rozpoznawanie`. Dla każdej z 88 figur zachodnich sieć podaje wartość obecności całej figury oraz wartość funkcji logistycznej przy każdym punkcie grafu. Lista figury powstaje tylko wtedy, gdy obecność jest nie mniejsza niż próg grupy liczebności zapisany w `wagi.pt`. Długość listy jest długością tej figury z tego samego pliku, od 7 do 24 punktów. Kolejność punktów na liście jest malejąca według odpowiedzi sieci. Indeks jest pierwotnym numerem wiersza detekcji, nie numerem węzła po cięciu do 80 i nie numerem HIP.

Głowa szumu i głowa gwiazdy pola powstają przy przejściu sieci, bo trening ich potrzebował. Do list nie wchodzą i rysunku nie kasują. Punkt, który psuje boki, nie dostaje numeru HIP.

Wartość 0,5 nie jest progiem rysowania. W treningu służy tylko do porównywania epok: udział figur nieobecnych, które mimo to złożyły trzy punkty o odpowiedzi co najmniej 0,5. Tutaj suma odpowiedzi jest trzecim kluczem wyboru trójki, po liczbie trafień i po błędzie boków. Punkt z odpowiedzią 0,2 zostaje w trójce, gdy ta trójka tłumaczy więcej gwiazd figury niż trójka o wyższej sumie. Pusta lista znaczy, że obecność figury nie przeszła progu, a nie że pojedynczy punkt miał niską odpowiedź. Progi obecności i długości list z epoki 9 nie są w tym rysunku obniżane.

## Kiedy figura jest rysowana

Katalog kresek to `dane/figury_western.json`, katalog gwiazd to `dane/hyg_v42.csv`. Ścieżki liczy pakiet dopasowania od korzenia repozytorium. Sieć numeru HIP nie zna. Numer pojawia się dopiero wtedy, gdy trójkąt detekcji pasuje do trójkąta katalogu.

Dla figury o co najmniej trzech gwiazdach rysunek nie bierze pierwszej trójki, która kształtem przypomina katalog. Najpierw ustalana jest jedna skala ogniskowej dla całego kadru. Potem, już przy tej skali, wybierana jest trójka, która tłumaczy najwięcej gwiazd tej figury. Obrót jest liczony drugi raz na tych gwiazdach. Figura wchodzi na nakładkę, gdy co najmniej połowa jej wierzchołków w prostokącie siedzi na detekcji i gdy jej obrót należy do jednej pozy kadru.

Piksele są w kadrze po obrocie według orientacji EXIF. Oś x rośnie w prawo, oś y w dół.

### Skala ogniskowej

Plik punktów niesie ogniskową. Generator zapisuje ją z błędem do pięciu procent: liczba w pliku bywa o tyle za duża albo za mała wobec ogniskowej, którą kadr był rysowany. Kąt na niebie jest arcusem tangensem odległości piksela od środka, podzielonej przez ogniskową. Zła ogniskowa zmienia więc nie tylko długości boków, ale i ich stosunki. Duży trójkąt przy błędzie pięciu procent potrafi wyjść z okna czterech minut, choć przy prawdziwej ogniskowej mieści się w nim swobodnie. Okno dwunastu minut wokół gwiazdy też wtedy pudłuje.

Skala jest mnożnikiem obu ogniskowych z pliku. Środek kadru zostaje. Szukany przedział to 0,94–1,06. Dolny koniec ściąga ogniskową zawyżoną o około sześć procent, górny podnosi zaniżoną o tyle samo. Sześć procent jest szersze niż pięć procent z generatora, żeby zmieścić jeszcze drobny błąd siatki.

Kandydatów nie szuka się osobnym przebiegiem całego indeksu na każdej skali. Przy ogniskowej z pliku trójka z listy jest pytana o stosunki w oknie 2,5 raza szerszym niż zwykłe cztery minuty. Mnożnik nazywa się `RATIO_CANDIDATE_FACTOR` w `rysunek.py`. To tylko lista trójek, które mogłyby siąść po poprawce skali. Znak orientacji zostaje ścisły. Kolejność boków jest tu luźniejsza, do dwóch stopni, bo zła skala zamienia boki różniące się o kilka minut. Przypisanie, w którym dłuższy bok zdjęcia odpowiada wyraźnie krótszemu bokowi katalogu, odpada już na tej liście.

Dla każdej takiej trójki siatka co pół procenta odrzuca skale, na których boki wychodzą wyraźnie poza dwadzieścia minut. Wokół skal, które zostały, szukanie idzie co 0,1 procenta. Zostaje skala o najmniejszej reszcie trzech boków, na której jednocześnie każdy bok mieści się w dwudziestu minutach (`ABSOLUTE_SIDE_TOLERANCE`), oba stosunki mieszczą się w czterech minutach przez najdłuższy bok (`RATIO_TOLERANCE`), znak orientacji jest ten sam, a kolejność boków jest tą zwykłą, z progiem dwóch minut (`SIDE_ORDER_LIMIT`). Promienie trzech punktów liczone są przy danej skali i nie wołają indeksu drugi raz. Promienie całego kadru, potrzebne do liczenia trafień, są liczone raz na skalę i trzymane w pamięci.

Jedna skala obowiązuje cały kadr. Głosują tylko figury, które przy swojej najlepszej trójce mają co najmniej cztery własne trafienia w dwunastu minutach. Głosem jest liczba gwiazd pola tej figury przy tej skali. Wygrywa skala o największej sumie głosów. Przy remisie zostaje skala bliższa jedynce, czyli ogniskowej zapisanej w pliku. Trójka o trzech trafieniach głosu nie ma. Fałszywa figura złożona z trzech punktów nie ściąga ogniskowej w swoją stronę. Gdy żadna figura nie ma czterech trafień, skala zostaje 1 i kadr jest liczony przy ogniskowej z pliku.

### Wybór trójki i drugi obrót

Przy wybranej skali każda trójka punktów z listy figury jest pytana dwiema drogami z `dopasowanie_kadru/src/dopasowanie_kadru/indeks.py`. Obie muszą wskazać tę samą trójkę i tę samą permutację wierzchołków.

Pierwsza droga porównuje stosunki boków. Okno to cztery minuty łuku podzielone przez najdłuższy bok trójkąta. Druga droga porównuje długości boków w kątach na niebie, po co najwyżej dwadzieścia minut na każdym boku. Znak orientacji jest w obu zapytaniach. Odbicie lustrzane ma przeciwny znak i odpada. Trójkąt o kącie mniejszym niż jeden stopień (`MINIMUM_CORNER`) nie wchodzi do indeksu, bo z cienkiego trójkąta obrót wychodzi niestabilny. Gdy dwa boki różnią się o mniej niż dwie minuty łuku, kolejność tych boków nie jest pewna i zapytanie to uwzględnia.

Z trójek, które przeszły obie drogi, zostaje ta, przy której najwięcej gwiazd tej figury leży w dwunastu minutach łuku od detekcji (`INLIER_RADIUS`). To jest liczba trafień. Przy remisie liczby zostaje mniejsza różnica odpowiadających sobie boków. Przy remisie różnicy zostaje większa suma trzech odpowiedzi sieci. Trójka o wyższej sumie, która tłumaczy tylko trzy gwiazdy, przegrywa z trójką o niższej sumie, która kładzie na detekcjach resztę figury.

Obrót zwycięskiej trójki liczy metoda Wahby. Potem trafienia są zbierane w dwunastu minutach. Na tych parach, nie tylko na trzech wierzchołkach trójki, obrót Wahby jest liczony drugi raz. Trafienia są zbierane jeszcze raz, w tym samym oknie. Trzeciego przejścia nie ma. Okno dwunastu minut nie jest poszerzane.

Detekcja w tym oknie dostaje numer HIP i przestaje być wolna. Gdy w jednym oknie leżą dwie gwiazdy, zostaje bliższa. Gwiazda bez takiej detekcji, ale leżąca w prostokącie kadru, jest wnioskowana. Piksel jest rzutem katalogu po drugim obrocie, pole `wnioskowany` jest prawdziwe. Odcinek, którego choć jeden koniec jest wnioskowany, jest przerywany. Gwiazda poza kadrem nie wchodzi do rysunku i nie łączy sąsiadów na skróty. Figura, w której po tym zostały mniej niż dwie gwiazdy w prostokącie, na listę rysunku nie wchodzi.

### Połowa wierzchołków i sama trójka

`N` jest liczbą wierzchołków figury, które ta poza kładzie w prostokącie kadru. `H` jest liczbą tych spośród nich, które siedzą na detekcji, a nie na wnioskowanym rzucie. Figura jest rysowana, gdy `H / N` jest co najmniej 0,5. Trzy trafienia na jedenaście wierzchołków w kadrze odpadają. Odpada też każda inna figura poniżej połowy, niezależnie od tego, jak blisko jej obrót leży pozy sąsiadów.

Dokładnie trzy trafienia są osobnym przypadkiem, nawet gdy połowa jest spełniona. Trzy na cztery albo trzy na pięć to nadal co najmniej połowa, a na niebie obca trójka o zgodnych bokach zdarza się bez reszty figury. Taka figura jest rysowana tylko wtedy, gdy poza ma inne potwierdzenie. Potwierdzeniem jest co najmniej cztery gwiazdy pola albo inna figura tej samej pozy z co najmniej czterema trafieniami. Gdy nie ma ani jednego, ani drugiego, rysunku nie ma.

Twardszy próg nie jest używany. Dwie trzecie albo wymóg czterech trafień przy pięciu gwiazdach w kadrze odciąłby prawdziwą figurę, z której generator usunął dwie gwiazdy, a która leży na pozie potwierdzonej przez sąsiadów. Wnioskowana gwiazda zostaje, gdy reszta figury już siedzi na detekcjach. Brak jednej gwiazdy nie kasuje rysunku, który połowę już spełnia.

Wspólne stałe dwunastu minut i dwudziestu minut nie są rozluźniane wobec drugiej drogi opisanej w `dopasowanie_kadru/dokumentacja_obsoleted.md`. Ta druga droga i tak nie jest wołana przy zdjęciu.

## Figura o dwóch gwiazdach

Dwie gwiazdy dają jeden odstęp, a taki sam odstęp ma wiele par na niebie. Trzecia gwiazda jest brana z katalogu, spoza tych dwóch, i tylko sprawdza trójkę. Na łamaną nie wchodzi. Etykiety treningowej też nie dostaje: ta sama jasna gwiazda leży przy kilku figurach, więc w treningu byłaby przypisana do więcej niż jednej głowy. Trening uczy sieć samych dwóch wierzchołków figury. Sprawdzian dochodzi tutaj, przy rysunku.

Sąsiad musi leżeć w promieniu piętnastu stopni od któregoś z dwóch wierzchołków (`CONTEXT_RADIUS` w `rysunek.py`) i być nie słabszy niż 6,5 wielkości widomej. Zostaje co najwyżej osiem najjaśniejszych takich sąsiadów (`CONTEXT_COUNT`). Przy remisie jasności decyduje mniejszy numer HIP, żeby wybór nie zależał od kolejności wierszy pliku. Generator usuwa dwadzieścia procent gwiazd, więc sam najjaśniejszy sąsiad bywa nieobecny. Bierzemy kolejnych, a rysujemy parę po pierwszym, którego boki siadają.

Odstęp pary jest liczony przy skali ogniskowej już wybranej dla kadru. Gdy żadna figura o trzech i więcej gwiazdach nie zagłosowała, skala zostaje 1 i para jest liczona przy ogniskowej z pliku. Najpierw odstęp dwóch punktów listy musi mieścić się w dwudziestu minutach łuku przy odstępie katalogu. Potem obrót Wahby z tych dwóch gwiazd rzuca kolejnych sąsiadów. Detekcja leżąca przy rzucie tworzy trójkę. Trójka przechodzi te same dwie drogi, stosunki i długości, co figura o trzech wierzchołkach. Na rysunek wchodzą tylko dwie gwiazdy figury.

## Jedna poza na kadr

Jedna trójka o zgodnych bokach jeszcze nie nazywa kadru. Na wąskim polu obca figura też potrafi złożyć taki kształt. Zanim liczone są gwiazdy pola, odpada figura poniżej połowy własnych detekcji. Taka figura nie wybiera pozy. Po zebraniu figur, które zostały, zostaje jedna poza. Liczy się, przy której pozie najwięcej gwiazd katalogu do 6,5 wielkości, poza wierzchołkami samej trójki albo pary, wpada w dwanaście minut łuku od jakiejś detekcji i leży w prostokącie kadru. Te gwiazdy są gwiazdami pola. Wierzchołki trójki drugi raz dowodem nie są, bo już posłużyły do obrotu.

Figura jest rysowana, gdy jej obrót leży nie dalej niż jeden stopień od tej pozy. Jeden stopień jest progiem `ROTATION_TOLERANCE`. Figura o obrocie dalszym odpada, choć jej własna trójka miała zgodne boki: to jest inne niebo. Gdy dwie pozy mają tę samą, najwyższą liczbę gwiazd pola i są od siebie dalej niż jeden stopień, nakładka jest pusta, a `dopasuj_z_kodem` zwraca kod `POSE_CONFLICT`. Remis nie wybiera macierzy.

Pusta macierz kamery też daje pustą nakładkę i kod `NO_CAMERA`. Bez ogniskowej bok na zdjęciu nie jest kątem na niebie. Odmowa grafu daje pustą listę: sieć nie oddała list, a sama geometria detekcji list nie zastępuje. Kod tej odmowy, na przykład brak punktów albo zły strumień, ustawia `rozpoznaj_zdjecie`, nie ten pakiet.

## Wynik, który dostaje przebieg zdjęcia

Słownik jednej figury ma `identyfikator`, `nazwa`, `punkty` i `odcinki`. Punkt ma `x`, `y`, `hip`, `wnioskowany` i `indeks` wiersza detekcji albo pustą wartość. Odcinek w tym słowniku łączy parę numerów HIP i niesie `przerywany`. `rozpoznaj_zdjecie` zamienia tę parę na pozycje w liście punktów tej figury. Kontrakt dla backendu jest w `interfejs.md` w katalogu `modul_ml`.

## Testy

Z katalogu `modul_ml/nakladka`: `python -m pytest`. Test kadru Źrebięcia ze zbioru 500 kadrów ziarna 1 jest pomijany, bo tego zbioru w module nie ma. Kadry uczące tej linii leżą w `modul_ml_testy/generator_syntetyczny/wyniki_uczenie`.

Rysunek nie uczy wag i nie wybiera epoki. Nie ogłasza metryk całego narzędzia po geometrii. Te metryki, w procedurze nazywane 80% i 95%, zostają do osobnego pomiaru na 500 kadrach ziarna 1. Procenty z wyboru epoki 9 są udziałami list na kadrach wewnątrz zbioru uczącego. Porównanie tych wag z wagami z 20 000 kadrów jest w `serwisy/porownanie_modeli_b.md`.
