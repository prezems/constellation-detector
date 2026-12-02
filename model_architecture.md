# Rozpoznawanie figur — procedura modelu

Ta procedura jest drogą, którą przechodzi zdjęcie ucznia. Wejściem jest funkcja `rozpoznaj_zdjecie` w katalogu `modul_ml`. Dostaje całą treść pliku zdjęcia trzymaną w pamięci i zwraca kadr oraz figury do narysowania. Pełna lista pól wyniku jest w `modul_ml/interfejs.md`. Ten plik opisuje kolejne kroki i powód każdej liczby. Nie opisuje konta, kolejki zadań, quizu ani bazy.

Poprzednia procedura leży w `model_architecture_obsoleted.md`. Graf brał tam wszystkie punkty aż do sufitu 1000, wagi były epoką 28 treningu na 16 000 kadrach, a rysunek zamrażał obrót przy co najmniej pięciu gwiazdach jednej figury i próbował skale ogniskowej 0,9 oraz 1,1. Tej drogi zdjęcie nie woła. Katalogi w `serwisy/` zostają przy własnych wagach i przy własnym kodzie. Nie są tą procedurą.

Skróty przy pierwszym użyciu. EXIF (Exchangeable Image File Format) jest wymiennym formatem metadanych zdjęcia. Znacznik 274 to orientacja, znacznik 41989 to ogniskowa ekwiwalentna 35 mm: taka ogniskowa, jaką miałby aparat na błonie o szerokości 35 mm, żeby objąć to samo pole widzenia. HIP (katalog Hipparcosa) jest numerem gwiazdy. sRGB i Display P3 są profilami barwnymi. Szerokość połówkowa, w skrócie z angielskiego FWHM (full width at half maximum), jest szerokością obrazu gwiazdy w połowie jej wysokości. `DAOStarFinder` jest wykrywaczem szczytów z biblioteki photutils, według algorytmu DAOPHOT Stetsona z 1987 roku. Triangulacja Delaunaya łączy punkty tak, że okrąg opisany na trójkącie nie zawiera innego punktu. Obrót Wahby jest jedną macierzą obrotu złożoną z par kierunków. Funkcja logistyczna, zwana też sigmoidem, zamienia liczbę przed progiem na przedział od 0 do 1. Wielkość instrumentalna jest jasnością policzoną ze strumienia detekcji, `m = −2,5 log10(flux)`, a nie wielkością z katalogu. Wielkość widoma jest mniejsza dla jaśniejszej gwiazdy.

Przy każdej decyzji jest akapit **Dlaczego**. Mówi, skąd wzięła się liczba albo reguła i jaką pomyłkę miała odciąć. Inżynier wykonuje krok tak, jak jest napisany.

## 0. Dane, których rysunek używa

Katalog kresek to `dane/figury_western.json`. Położenie gwiazdy to `ra` i `dec` z `dane/hyg_v42.csv`. W HYG (Hipparcos-Yale-Gliese, katalog gwiazd) `ra` jest w godzinach, `dec` w stopniach. Figur w pliku western jest 88. Identyfikator jest polem `source_id`, na przykład `CON western Ori`. Kolejność 88 głów sieci jest kolejnością kluczy w `constellations` i nie wolno jej przestawiać między generowaniem etykiet a treningiem.

**Dlaczego ten katalog kresek.** IAU (Międzynarodowa Unia Astronomiczna) zatwierdziła granice gwiazdozbiorów, nie łączenie kropek. Kolumna `con` w HYG daje jedną nazwę regionu i nie rysuje łamanej. Plik western jest listą odcinków, na której da się narysować nakładkę i nadać etykietę. Wcześniejsza konsultacja wskazywała plik `modern_st`. Tego pliku w danych nie ma, a generator i etykiety są zbudowane na western. Jeden katalog ma nazywać i kreski, i głowy sieci. Ten sam numer HIP może stać w dwóch łamanych: Alpheratz, Elnath oraz dwie gwiazdy Kila i Rufy. Stąd sieć ma osobną funkcję logistyczną na każdą figurę, a nie jeden softmax, czyli rozkład, który musiałby wybrać dokładnie jedną figurę.

**Dlaczego nie kolumny `x`, `y`, `z`.** Te kolumny są położeniem w parsekach. Zdjęcie z telefonu widzi kierunek, nie odległość. Dwie gwiazdy Oriona mogą leżeć setki parseków od siebie i jeden stopień na niebie. Rachunek na współrzędnych z odległością ruszałby kamerę z Ziemi i dopasowywał paralaksę, której na kadrze nie ma.

**Dlaczego bez GPS i kompasu.** Narzędzie ma rozpoznać kadr z samej geometrii. Kierunek z telefonu myli się o wiele stopni i odrzucałby dobrą pozę. GPS nie wchodzi nawet jako lista figur nad horyzontem.

## 1. Preprocessing

Cel: obraz, na którym da się mierzyć strumień, oraz macierz kamery w tym samym układzie pikseli co środki gwiazd.

### 1.1. Metadane

Z pliku detektor czyta tylko:

- znacznik orientacji 274,
- ogniskową ekwiwalentną 35 mm, znacznik 41989.

GPS, kierunek obrazu, azymut, akcelerometr, rozdzielczość druku `XResolution` i `YResolution` oraz ogniskowa fizyczna nie są czytane. Poziomego pola widzenia z pliku kod też nie czyta.

**Dlaczego te pola odpadają.** Rozpoznanie nie może zależeć od tego, czy przeglądarka wycięła EXIF. Jedno wycięcie po stronie klienta tego nie gwarantuje, więc detektor tych pól w ogóle nie bierze. `XResolution` równe 72 ppi w pliku przykładowym jest znacznikiem druku, nie rozmiarem piksela sensora. Wstawienie 72 ppi do ogniskowej w pikselach myli skalę o rząd wielkości. Ogniskowa fizyczna telefonu bywa kilkoma milimetrami. Bez rozmiaru sensora nie daje pola widzenia. Odległość ostrości, balans bieli i krzywa HDR zmieniają liczby w pikselu albo opisują ostrość rzędu centymetrów, nie kierunek promienia.

### 1.2. Orientacja

Przed środkiem kadru, przed macierzą kamery i przed detekcją piksele są obracane tak, jak każe znacznik orientacji. Układ po obrocie: `x` w prawo, `y` w dół, zgodnie z kolumną i wierszem tablicy. Wszystkie późniejsze współrzędne są w tym układzie.

Plik HEIC i HEIF idzie tą samą drogą. Dekoder HEIF stosuje obrót zapisany w kontenerze i oddaje kadr już w układzie wyświetlacza. Znacznik EXIF powtarza wtedy ten sam obrót i nie jest wykonywany drugi raz. Gdy kontener obrotu nie ma, obowiązuje sam znacznik, tak jak w JPEG.

**Dlaczego przed macierzą.** Na przykładowym JPEG znacznik mówi o obrocie o 90°. Środek kadru liczony na buforze sprzed obrotu trafia w inny róg niż obraz, który widzi uczeń. Nakładka byłaby wtedy spójna wewnętrznie i przesunięta względem zdjęcia.

### 1.3. Linearyzacja

Przed fotometrią wartości kanału są w przedziale 0–1. Dla zapisu 8-bitowego jest to podzielenie przez 255. Dla szerszego typu całkowitego dzielnik jest maksimum tego typu.

Gdy profil jest sRGB albo Display P3, wartości przechodzą odwrotną krzywą sRGB:

- gdy `V ≤ 0,04045`, wartość liniowa to `V / 12,92`,
- w przeciwnym razie `((V + 0,055) / 1,055) ^ 2,4`.

Profil ICC (International Color Consortium, opis barwy w pliku) jest czytany z tablicy tagów, nie z nazwy nadanej przez system. Opis zawierający „display p3” albo „wide color sharing” jest Display P3. Opis zawierający „srgb” albo „iec61966” jest sRGB. Inny niepusty opis, profil bez odczytanej nazwy oraz gamma w okolicy 1,0 z tolerancją 0,02 kończą pomiar. Wynik ma pustą listę punktów i odmowę `profil`. Funkcja zdjęcia zwraca wtedy kod `BAD_PROFILE`. JPEG, PNG, WebP, BMP, TIFF, HEIC i HEIF bez profilu są przyjęte jako sRGB.

**Dlaczego ta krzywa.** `DAOStarFinder` porównuje strumień z progiem. Na JPEG-u liczba w pliku jest po gamma, czyli po krzywej, która ściska jasne wartości. Bez odwrotnej krzywej słaba gwiazda i jasna nie są w stosunku swoich zliczeń, a próg tnie nie to, co ma ciąć. Wzór jest odwrotnością krzywej z IEC 61966-2-1.

**Dlaczego ta sama krzywa dla Display P3.** Docelowe zdjęcie z telefonu ma często profil Display P3. Odrzucenie wszystkiego poza sRGB wyrzucałoby właśnie te kadry. Osobnej krzywej P3 nie wybrano. Różnica gamma wobec sRGB jest mała przy progu detekcji. Nie jest to fotometria katalogowa.

**Dlaczego pusto przy innym pliku.** Odwrotna krzywa sRGB na danych już liniowych podnosi wartości do potęgi i przesuwa próg detektora. Lepiej nie rysować niż mierzyć strumień na złej skali.

Linearyzacja nie odzyskuje saturacji, nie zdejmuje czasu naświetlania ani czułości ISO i nie jest jeszcze wielkością gwiazdową. Ekstrapolacja szczytu z profilu gwiazdy nie weszła do procedury: na stosie klatek z telefonu skrzydło gwiazdy jest za wąskie, a zły szczyt wyglądałby jak pomiar.

### 1.4. Macierz kamery

Detekcja idzie na kadrze po orientacji, bez zmniejszania dłuższego boku. Macierz jest liczona na tym samym kadrze.

**Dlaczego bez zmniejszania.** Skrócenie dłuższego boku do 2048 pikseli, które robił wcześniejszy prototyp, dodaje drugi układ pikseli. Ogniskowa z pełnego pliku na środkach gwiazd ze zmniejszonego obrazu przesuwa promienie. Jeden kadr po orientacji ten błąd usuwa.

1. Poziome pole widzenia, w radianach: `2 · atan(36 / (2 · f_35))`. Liczba 36 jest szerokością klatki małoobrazkowej w milimetrach. `f_35` jest ogniskową ekwiwalentną 35 mm. W tym module 36 mm jest przypięte do dłuższego boku kadru po orientacji, nie do szerokości przed obrotem.
2. Ogniskowa w pikselach: `fx = (dłuższy bok / 2) / tan(pole / 2)`.
3. Przy kwadratowym pikselu `fy = fx`.
4. Punkt główny to środek kadru: `cx = szerokość / 2`, `cy = wysokość / 2`.
5. Promień piksela `(u, v)` to wektor jednostkowy z `((u − cx) / fx, (v − cy) / fy, 1)`. Składowa w głąb jest dodatnia przed aparatem.

**Dlaczego dłuższy bok.** Obrót o 90° nie zmienia ogniskowej w pikselach. Przypięcie 36 mm do szerokości po obrocie zmieniałoby `fx` tylko dlatego, że telefon był pionowo. Dla ekwiwalentu 24 mm i dłuższego boku 4032 pikseli wychodzi `fx = fy = 2688`.

Gdy ekwiwalentu nie ma, jest zerem albo nie jest liczbą, macierz jest pusta. Detekcja i tak szuka punktów. Brak skali nie jest odmową detektora. Graf przy pustej macierzy dostaje odmowę `brak_kamery`, a funkcja zdjęcia zwraca kod `NO_CAMERA`. Nie przyjmuje się 24 mm „bo taki był przykład”. Siedmiu prób pola widzenia, od 10° do 78°, ta droga nie liczy. Funkcja, która te próby umie policzyć, zostaje w kodzie triangulacji i nie jest wołana.

**Dlaczego pusto, a nie zgadywana ogniskowa.** Skala rysunku, opisana w sekcji 5, krąży wokół ogniskowej zapisanej w pliku, w przedziale 0,94–1,06. Wstawienie 24 mm dla każdego aparatu przepuszcza złą skalę albo odrzuca dobry kadr z innego obiektywu. Brak skali kończy się odmową.

### 1.5. Kolejność

Kolejność jest wiążąca, bo każdy krok zużywa wynik poprzedniego:

1. Wczytać plik. Krótszy bok poniżej 32 pikseli, brak trzech kanałów albo bajty, które nie są obrazem, dają kod `UNREADABLE_IMAGE`. Sieć się nie uruchamia.
2. Obrócić piksele według sekcji 1.2.
3. Zbudować macierz na tym kadrze. Pusta macierz nie przerywa detekcji.
4. Zlinearyzować kanały. Obcy profil albo obraz już liniowy daje `BAD_PROFILE`.
5. Dopiero potem detekcja z sekcji 2.

Różnica wielkości instrumentalnych nie jest liczona tutaj. Wzór potrzebuje strumienia gwiazdy, a ten powstaje w detekcji.

## 2. Działanie detektora

Detektor jest źródłem punktów. Nie nazywa gwiazdy, nie nazywa figury i nie liczy obrotu.

**Dlaczego osobny detektor, a nie sieć na pikselach.** Sygnał na kadrze jest rzadki. Obrót i skala dominują nad kształtem figury. Dalej geometria i tak pracuje na punktach.

### 2.1. Mapa, tło, szerokość gwiazdy i bramki

Jedna mapa jasności: `min(R, G, B)` każdego piksela już liniowego. Potem rozmycie Gaussa o odchyleniu 0,55, odjęcie tła i `DAOStarFinder`.

**Dlaczego minimum kanałów.** Biała gwiazda zostaje jasna we wszystkich kanałach. Zieleń liścia jest słaba w niebieskim i spada.

**Dlaczego rozmycie 0,55.** Zdejmuje szum zapisu JPEG, zanim tło i wykrywacz policzą szczyty. Tej liczby nie było w poprzedniej procedurze. Weszła po strojeniu na zdjęciach telefonu.

Tło schodzi siatką `Background2D`: mediana w oczku, obcięcie odchyleń przy 3 sigma przez pięć iteracji. Oczko to `min(128, max(32, krótszy bok // 24))`, potem przycięte tak, żeby mieściło się w kadrze. Gdy oczko nie mieści się ani razu, odejmowana jest mediana całego kadru. Reszta ujemna jest obcinana do zera.

Szerokość połówkowa jest medianą szerokości kilku jasnych, okrągłych szczytów. Szczyt musi być lokalnym maksimum w oknie 9 pikseli i leżeć powyżej mediany plus 12 odchyleń. Zostają pary, w których stosunek szerokości poziomej do pionowej mieści się w 0,5–2. Potrzeba co najmniej trzech takich szerokości. Inaczej zostaje 3,5 piksela. Wynik jest przycinany do przedziału 1,8–12.

Wykrywacz porównuje splot z progiem `5 · sigma` poza brzegiem jądra. Do konstruktora idzie ten próg podzielony przez `kernel.relerr`, bo biblioteka mnoży próg przez `relerr` jeszcze raz. Kształt przyjmuje wartości domyślne photutils: ostrość od 0,2 do 1,0, okrągłość od −1 do 1. Pula kandydatów przed bramkami ma 12 000 miejsc.

Sam próg `5 · sigma` na JPEG-u z telefonu wpuszczał szczyty chmur i szumu, bo szum nie jest gaussowski, a gładka chmura zaniża lokalne odchylenie. Po wykrywaczu zostają trzy bramki. Ich liczb nie było w poprzedniej procedurze. Są regułą tego detektora:

1. Stosunek do lokalnego odchylenia. Od splotu odjęta jest mediana z okna 5 pikseli. Średnia wartość bezwzględna tej różnicy, w oknie `max(31, round(14 · szerokość połówkowa))` zrobionym nieparzystym, jest mnożona przez 1,4826. To jest stała, którą odchylenie medianowe rozkładu normalnego przelicza się na sigma. Lokalne odchylenie nie schodzi poniżej sigma całego nieba. Kandydat zostaje, gdy splot w jego pikselu jest co najmniej 25 razy większy od tego odniesienia. Obniżenie 25 dokłada detekcje bez widocznego środka.
2. Barwa. W kole o promieniu 2 pikseli średnia każdego kanału liniowego ma być wyższa od mediany pierścienia o promieniu 7–10 pikseli. Najmniejszy z trzech nadmiarów ma być większy niż 0,35 razy największy nadmiar. Odpadają pomarańczowy kabel, brązowa chmura i szum jednego kanału. Jasna pomarańczowa gwiazda, która ma nadmiar we wszystkich kanałach, przechodzi.
3. Wydłużenie. Piksele powyżej połowy wysokości lokalnego szczytu dostają macierz kowariancji ważoną jasnością. Stosunek osi co najmniej 4 i dłuższa oś co najmniej `1,6 · szerokość połówkowa` wyrzucają smugę i kabel. Krótka para gwiazd przy jednej szerokości połówkowej zostaje, bo scalenie jest osobnym krokiem.

Punkt ze strumieniem nieliczbowym albo niedodatnim odpada.

### 2.2. Sufit

Do dalszych kroków idzie co najwyżej 1000 najjaśniejszych punktów według strumienia. Przy równym strumieniu o kolejności decydują `y` i `x`. Reszta nie wchodzi ani do grafu, ani do zbioru, w którym rysunek szuka trafień.

**Dlaczego 1000, a nie 100 i nie 250.** Limit 100 był wartością testową i na zestawie ćwiczeń ucinał listę, a nie niebo. Sufit 250 też odpadł, gdy zbiorem sprawdzenia stała się pełna lista detekcji. Bez sufitu jedna klatka z progiem przy szumie buduje triangulację z tysięcy punktów. Tysiąc zostawia gwiazdy jasne, które niosą figury, i odcina ogon najsłabszych. W gęstym polu wierzchołek przy granicy katalogu może wypaść z tysiąca. To jest koszt tego sufitu.

### 2.3. Skupiska i rząd lamp

Po bramkach, a przed sufitem, każda para punktów bliższa niż jedna szerokość połówkowa zostaje jednym punktem, tym o większym strumieniu. Odległość równa tej szerokości pary nie scala.

**Dlaczego w ogóle scalać.** Dwa środki jednej gwiazdy dają w triangulacji trójkąt o polu bliskim zera albo krawędź o długości szumu.

**Dlaczego jedna szerokość połówkowa, a nie 12 pikseli.** Ta szerokość jest już liczona przy detekcji i jedzie za rozmiarem obrazu gwiazdy. Stałe 12 pikseli na pełnym kadrze i na zmniejszonym oznacza inny kąt. Para wystarczy, żeby zepsuć krawędź, więc zwija się już dwa punkty, nie dopiero skupisko trzech.

Po scaleniu odpada gęsta, prawie pozioma linia jasnych punktów, czyli rząd lamp. Na zdjęciu z horyzontem latarnie i odbicia bywają jaśniejsze od gwiazd i wchodzą między najjaśniejsze detekcje. Szukane jest to wśród 40 najjaśniejszych. Linia musi mieć odstęp pary co najmniej 40 pikseli, nachylenie co najwyżej 0,05, pas 8 pikseli wokół prostej, co najmniej 8 punktów, rozpiętość co najmniej 35% szerokości i pokrycie trzech z sześciu sektorów kadru. Gdy po wycięciu zostałoby mniej niż 24 punkty, linia zostaje. Łuk figury tego układu nie ma, a dolna połowa kadru nie jest z góry horyzontem: źle wycięty pas zabrałby prawdziwe gwiazdy. Generator lamp nie rysuje, więc na kadrze syntetycznym filtr nic nie zdejmuje.

Dopiero potem lista jest cięta do 1000.

### 2.4. Wyjście

Wyjście detektora to lista punktów `(x, y, flux)` po bramkach, po scaleniu, po filtrze lamp i po suficie, plus bit saturacji. Bit jest jedynką, gdy którykolwiek kanał pliku w zaokrąglonym środku gwiazdy doszedł do maksimum kodu, czyli do 255 przy 8 bitach. Ta lista, w całości, jest zbiorem, w którym rysunek szuka trafień. Do grafu wchodzi z niej tylko co najwyżej 80 najjaśniejszych, sekcja 3.2.

**Dlaczego rysunek widzi wszystkie punkty detektora, a nie tylko punkty grafu.** Sieć ma skrócić listę trójek, nie wykreślać gwiazdy z dowodu. Gwiazda, która nie weszła do osiemdziesiątki, nadal może potwierdzić rzut katalogu.

Mniej niż trzy punkty jest poprawnym wynikiem detektora. Graf się wtedy nie buduje, sieć nie startuje, a funkcja zdjęcia zwraca kod `TOO_FEW_POINTS`.

**Dlaczego trzy.** Trójkąt ma trzy wierzchołki. Mniej punktów nie daje jednej hipotezy obrotu. Pusta nakładka jest tu wynikiem, nie błędem programu.

## 3. Przygotowanie grafu dla sieci

### 3.1. Cecha węzła

Z `flux` liczy się wielkość instrumentalna `m = −2,5 log10(flux)`.

Cecha węzła to para:

- `m − m10`, gdzie `m10` jest 10. percentylem wielkości instrumentalnej na węzłach, które weszły do grafu, nie na całym pliku detekcji,
- bit saturacji: 1 albo 0, bez przeliczenia.

Wielkość z HYG na wejściu nie występuje. Tożsamość gwiazdy nie jest jeszcze znana.

**Dlaczego różnica, a nie surowy strumień.** Surowy `flux` jedzie za czasem naświetlania i czułością ISO. Różnica dwóch wielkości instrumentalnych ten czynnik skraca: `m_i − m_j = −2,5 log10(flux_i / flux_j)`.

**Dlaczego 10. percentyl wielkości.** Mediana pada na liczne słabe detekcje przy progu. Zmiana progu przesuwałaby cechę każdej gwiazdy, także jasnych. Maksimum oddaje skalę jednemu obiektowi. Wielkość rośnie ku słabym gwiazdom, więc 90. percentyl wielkości leży po słabej stronie. 10. percentyl wielkości jest 90. percentylem strumienia, bo wzór jest funkcją malejącą. Stoi po jasnej stronie, tam gdzie są wierzchołki figur. Percentyl jest liniowy: przy N próbkach pozycja to `0,1 · (N − 1)`.

**Dlaczego bit, a nie odzyskany szczyt.** Najjaśniejsze gwiazdy pierwsze wchodzą w sufit kodu. Ich strumień jest za mały względem katalogu. Bit mówi sieci, że liczba jest obcięta. Zero jest legalną różnicą jasności, więc obcięcia nie da się poznać z samej cechy `m − m10`.

### 3.2. Graf

Do triangulacji Delaunaya wchodzi co najwyżej 80 najjaśniejszych detekcji według strumienia. Krótsza lista wchodzi w całości. Graf jest triangulacją na kierunkach z sekcji 1.4, nie na surowych pikselach. Kąty krawędzi są kątami między tymi promieniami. Węzeł po cięciu nie jest już wierszem pliku detekcji. Graf zapisuje pole `wiersze`: numer węzła wskazuje pierwotny numer wiersza. Lista kandydatów niesie ten pierwotny numer, nie numer po cięciu i nie numer HIP.

**Dlaczego 80.** Tyle zostawia w szerokim kadrze kilka figur i jest dość mało, żeby słaba gwiazda spoza figur nie przecinała krawędzi między jasnymi wierzchołkami. Stała jest nazwana raz, w `modul_ml/triangulacja/src/triangulacja/jasne.py`.

**Dlaczego kierunki, a nie piksele.** Indeks w sekcji 5 porównuje kształty na niebie. Kąty triangulacji na pikselach, przy polu około 70°, przy rogu kadru nie są tymi kątami: skala radialna rzutu gnomonicznego rośnie jak sec² kąta od osi. Sieć uczyłaby się kształtu matrycy, a rysunek porównuje kształty na sferze.

Krawędź wewnętrzna ma cechy `[A1, B1, A2, B2]`: kąt przy końcu początkowym i przy końcu końcowym wiadomości, osobno dla dwóch trójkątów po obu stronach krawędzi. Kąty przy trzecich wierzchołkach nie wchodzą. Krawędź z jednym trójkątem ma `[A1, B1, −1, −1]`. Wiadomość zwrotna ma `[B1, A1, B2, A2]`.

**Dlaczego tylko te cztery.** W jednym trójkącie suma kątów wynosi π. Kąt przy trzecim wierzchołku jest resztą. Dwa trójkąty mają cztery niezależne kąty przy wspólnej krawędzi.

**Dlaczego −1, a nie 0.** Zero jest legalnym kątem trójkąta zdegenerowanego. Otoczka nie ma drugiego trójkąta. Sieć ma dostać inną liczbę niż kąt.

**Dlaczego nie odwrócenie całej listy.** Odwrócenie `[A1, B1, A2, B2]` daje `[B2, A2, B1, A1]` i zamienia trójkąty miejscami. Kąt przy początku wiadomości ma zostać kątem przy tym wierzchołku. Zamiana końców wewnątrz każdego trójkąta to robi.

Kąty na krawędzi są kątami trójkątów Delaunaya. Nie są kątami kreski z katalogu figur. Wielki trójkąt gwiazdozbioru ma w okręgu opisanym inne gwiazdy, więc w siatce go nie ma. Długość boku nie wchodzi do wektora krawędzi. Długość w pikselach powtórzyłaby ogniskową. Długość kątowa między promieniami od macierzy od ogniskowej nie zależy, ale krawędź triangulacji nie jest kreską figury i skacze, gdy wypadnie gwiazda pola. Skalę sprawdza rysunek, jedną ogniskową na cały kadr.

Odmowa grafu, w tej kolejności, wyłącza sieć:

- `zly_strumien`, gdy którykolwiek strumień jest niedodatni albo nieliczbowy,
- `za_malo_punktow`, gdy po cięciu zostały mniej niż trzy punkty,
- `brak_kamery`, gdy macierz jest pusta, a punktów jest co najmniej trzy,
- `zdegenerowany`, gdy kierunki nie rozpinają trójkąta.

Dwa punkty i pusta macierz dają `za_malo_punktow`, bo siatki i tak by nie było. Funkcja zdjęcia mapuje `brak_kamery` na `NO_CAMERA`, `za_malo_punktow` na `TOO_FEW_POINTS`, a `zly_strumien` i `zdegenerowany` na `NO_POSE`.

### 3.3. Etykiety uczenia

Sieć nie dostaje numeru HIP.

**Dlaczego.** Numer HIP na wyjściu sieci wrócił jako zadanie geometrii, która umie odmówić. Sieć, która sama nazywa HIP, nie ma tego progu.

Na jeden węzeł przypadają 88 etykiet figur oraz etykieta szumu i etykieta gwiazdy pola. Szum i gwiazda pola są osobnymi celami binarnymi, nie klasami softmaxu. Wierzchołek łamanej dostaje jedynkę przy każdej figurze, której kreska zawiera jego numer HIP, oraz zero przy szumie i przy gwieździe pola. Prawdziwa gwiazda, która nie jest wierzchołkiem żadnej łamanej, dostaje jedynkę tylko przy gwieździe pola. Detekcja bez gwiazdy dostaje jedynkę tylko przy szumie. Te trzy przypadki wykluczają się. Suma po figurach może być większa niż 1, bo jeden numer HIP bywa w dwóch łamanych.

**Dlaczego osobna głowa szumu.** Zero na wszystkich figurach nie mówi, czy węzeł jest gwiazdą pola, przez którą ma przejść geometria, czy gorącym pikselem. Na wnioskowaniu ta głowa i głowa gwiazdy pola nie wyłączają węzła: jasna gwiazda potrafi dostać wysoki szum i wysoką figurę naraz. Wycięcie jej z listy kasowałoby wierzchołek.

Trening jest tylko na danych syntetycznych. Prawdziwe zdjęcie, w tym zbiór ćwiczeń `Constellation Datasest`, do treningu nie wchodzi.

**Dlaczego nie prawdziwe zdjęcia.** Na prawdziwym kadrze nie ma etykiety punkt–HIP, dopóki ktoś jej nie nada. Dopasowanie geometryczne użyte jako nauczyciel uczyłoby sieć powtarzać to dopasowanie, a metryka na tych samych podpisach przestawałaby być sprawdzianem.

Skład generatora, który narysował zbiór tej linii, jest w sekcji 5.11.

## 4. Działanie sieci

Sieć proponuje, które punkty mogą należeć do której figury, i czy figurę wolno wpuścić do trójek. Nie przypisuje numeru HIP, nie liczy obrotu i nie decyduje o narysowaniu. Kod sieci, straty, wczytywania kadrów i pętli jest w `modul_ml/model_b_trening`. Listy na zamrożonych wagach liczy `modul_ml/rozpoznawanie`. Plik, który otwiera zdjęcie, to `modul_ml/model_b_trening/wyniki/wagi.pt`. Jest kopią epoki 9, z dopisanymi progami i długościami list. Format pliku to `model_b_wagi 3`. Sam `wagi.json` obok opisuje przebieg bez tensorów i sieci nie liczy.

Wagi epoki 30 z treningu na 20 000 kadrach, leżące w `serwisy/naprawa`, ten odczyt odrzuca. Starsze progi 0,01, 0,08, 0,06 i 0,14 pochodzą z epoki 28 na 16 000 kadrach i w tym pliku ich nie ma. Ich opis jest w `model_architecture_obsoleted.md`.

**Dlaczego w ogóle jest sieć, skoro sekcja 5 umie szukać trójkątów.** Bez krótkiej listy figura ma trójkąty ze wszystkich detekcji. Indeks wtedy nadal działa, ale liczba zapytań jest liczbą trójek spośród nawet tysiąca punktów. Sieć tę liczbę ścina. Nie zastępuje indeksu.

### 4.1. Wejście

Graf z sekcji 3. Odmowa grafu pomija sieć. Wartość obecności jest wtedy pusta, a nie zerem. Zero udawałoby, że sieć oceniła figurę jako nieobecną.

### 4.2. Przekaz wiadomości

Warstwa jest własnym przekazem wiadomości. Wiadomość skleja stan sąsiada z czterema kątami i przechodzi przez perceptron o dwóch mapach liniowych z funkcją ReLU między nimi. ReLU (rectified linear unit) zostawia liczbę dodatnią bez zmiany i zeruje ujemną. Stoi między mapami, nie na wyjściu wiadomości, żeby suma mogła nieść także znak. Sąsiad jest źródłem krawędzi. Cel krawędzi sumuje wiadomości, które do niego wchodzą.

**Dlaczego nie sama uwaga na jasności.** W warstwie uwagi GATv2 (Graph Attention Network, wersja 2) cecha krawędzi wchodzi do wagi, a wiadomość zostaje stanem sąsiada. Kąt, dla którego zbudowano krawędź, nie dochodzi wtedy do klasyfikatora. Sklejenie stanu z kątami jest sposobem, przy którym geometria jest treścią wiadomości.

Na pierwszej warstwie stan wejściowy jest cechą z sekcji 3.1, czyli dwiema liczbami. Sklejenie ma 6 liczb. Od drugiej warstwy stan sąsiada jest wyjściem warstwy poprzedniej, o szerokości 64. Sklejenie ma 68 liczb. Wektor krawędzi się nie zmienia. Głowy szumu i gwiazdy pola nie wracają do grafu.

Architektura dopuszczona pomiarem skoków wzdłuż odcinka łamanej:

- trzy warstwy przekazu,
- stan o szerokości 64,
- agregacja sumą,
- połączenie rezydualne od drugiej warstwy: stan po warstwie jest sumą stanu sprzed warstwy i zagregowanych wiadomości, bez uczonej macierzy na skrócie.

Pierwsza warstwa rezyduum nie ma, bo cecha ma szerokość 2, a suma wiadomości ma szerokość 64. Sześć warstw, stan 128 i agregacja średnią nie wchodzą. Mediana liczby krawędzi wzdłuż odcinka łamanej, na zbiorze 500 kadrów ziarna 1, wynosi 2. Zapis pomiaru to `modul_ml/triangulacja/pomiary/skoki_odcinka.json`. Brak tego pliku, mediana większa niż 3 albo pole, które kazałoby skracać graf, zatrzymują trening. Dokładanie czwartej warstwy jest zabronione.

**Dlaczego trzy warstwy i suma.** Trzy skoki widzą sąsiada sąsiada sąsiada. Mediana 2 mówi, że wiadomość między sąsiednimi wierzchołkami figury przechodzi przez krótką ścieżkę gwiazd pola. Średnia po sąsiadach dzieliłaby rzadki sygnał wierzchołka przez stopień węzła, rzędu sześciu. Suma tego nie robi.

Liczba wag wynosi 27 675. Rozbicie: pierwsza warstwa 4608, druga 8576, trzecia 8576, głowa 88 figur 5720, głowa szumu 65, głowa gwiazdy pola 65, głowa obecności 65.

### 4.3. Wyjście

88 wartości funkcji logistycznej punktu, po jednej na figurę. Dwa wyjścia pomocnicze, szum i gwiazda pola, są w treningu i nie filtrują listy na wnioskowaniu.

Osobno jest jedna wspólna głowa obecności. Po trzeciej warstwie, dla każdej figury, bierze się średnią tylu najwyższych stanów, ile gwiazd figura ma w katalogu, z sufitem pięć. Dwie gwiazdy uśredniają dwa stany, trzy trzy, cztery cztery, a od pięciu zostaje pięć. Gdy punktów jest mniej niż ta szerokość, średnia bierze wszystkie. Ta średnia, szerokości 64, idzie na jedną warstwę liniową o jednym wyjściu. Funkcja logistyczna tego wyjścia mówi, czy figurę wolno wpuścić do trójek. Wybór stanów jest dyskretny: gradient idzie przez wybrane stany i przez tę warstwę, nie przez klucz sortowania.

Etykieta obecności jest jedynką według klasy. Dwie gwiazdy: obie w pliku. Trzy gwiazdy: wszystkie trzy w pliku. Cztery gwiazdy: co najmniej trzy w pliku. Od pięciu gwiazd: co najmniej pięć wierzchołków w pliku. Piąta gwiazda krótkiej figury nie dostaje etykiety treningowej. Przy rysunku wchodzi do gwiazd pola jak każda inna gwiazda katalogu.

### 4.4. Strata, którą uczono te wagi

Entropia binarna na 88 wyjściach punktu. Waga etykiety dodatniej, osobno dla każdej głowy, jest równa liczbie zer podzielonej przez liczbę jedynek na zbiorze treningowym, a potem obcięta do 50. Surowy stosunek zostaje w `wagi.json`. W tym przebiegu wszystkie 88 wag figur stoją na suficie 50. Osobna entropia binarna, z własną wagą liczoną tak samo i bez sufitu, jest na szumie i na gwieździe pola.

Kara składu listy w trakcie epok patrzy na stałą długość: dwunastka dla figur od pięciu gwiazd oraz n+2 dla krótszych, gdzie n jest liczbą gwiazd figury w katalogu. Długość zmierzona po zamrożeniu do kroku nie wraca.

- Figura od pięciu gwiazd, z co najmniej pięcioma prawdziwymi wierzchołkami: miękka kara, gdy dwunasty logit nie zostaje o 1 pod trzecim logitem prawdziwych wierzchołków. Przy mniej niż dwunastu punktach składnik wynosi zero.
- Figura od pięciu gwiazd bez ani jednej jedynki: kara trzeciego najwyższego logitu kolumny.
- Figura od pięciu gwiazd z jedną do czterech jedynek nie wchodzi do żadnej z tych dwóch kar.
- Dwie gwiazdy i obie w pliku: drugi prawdziwy logit ma wystawać nad czwarty logit o zapas 1. Zero jedynek: kara drugiego logitu. Jedna jedynka nie wchodzi.
- Trzy gwiazdy i wszystkie w pliku: trzeci prawdziwy ma wystawać nad piąty logit. Zero jedynek: kara trzeciego logitu.
- Cztery gwiazdy i co najmniej trzy w pliku: trzeci prawdziwy ma wystawać nad szósty logit. Zero jedynek: kara trzeciego logitu.

Każda klasa jest uśredniana osobno, osobno dla figur obecnych i osobno dla nieobecnych. Jedna figura o dwóch gwiazdach nie rozpuszcza się w średniej z Oriona.

Trzeci składnik to binarna entropia głowy obecności. Waga jedynki jest liczona osobno w każdej z czterech klas, jako zera podzielone przez jedynki tej klasy. Sufit 50 jej nie ucina. W tym przebiegu wagi wynoszą 57,73 przy dwóch gwiazdach (21 796 jedynek i 1 258 188 zer), 59,48 przy trzech (37 039 i 2 202 933), 32,09 przy czterech (38 683 i 1 241 301) oraz 38,51 przy pięciu i więcej (234 875 i 9 045 009). Przebieg odpada, gdy którejś klasie na kadrach uczących brakuje zera albo jedynki.

Optymalizator tego przebiegu to Adam, krok 0,001, grupa 8 kadrów, 50 epok, ziarno startu sieci 0, urządzenie to procesor, wygaszanie wag równe zero. Te liczby są zapisane obok wag. Nie są progiem rysowania. Grafy 200 000 kadrów nie mieściły się w pamięci naraz, więc każdy został zapisany raz. W tym module plików kadrów i plików epok nie ma. Leżą w `modul_ml_testy`.

### 4.5. Lista kandydatów

Dla każdej figury osobno:

- punkty są ustawiane malejąco według funkcji logistycznej tej figury,
- przy remisie wygrywa mniejszy indeks węzła,
- lista urywa się na długości zapisanej przy wagach,
- lista powstaje tylko wtedy, gdy wartość obecności jest nie mniejsza niż próg klasy tej figury.

Podłogi na wartości punktu nie ma. Wartość 0,5 jest tylko linijką, którą epoki się porównuje: udział figur nieobecnych, które mimo to złożyły trzy punkty o odpowiedzi co najmniej 0,5. Nie jest progiem rysowania. Punkt z odpowiedzią 0,2 zostaje w trójce, gdy ta trójka tłumaczy więcej gwiazd figury niż trójka o wyższej sumie. Głowa szumu i głowa gwiazdy pola do listy nie wchodzą.

Długość w trakcie epok jest dwunastką dla figur od pięciu gwiazd oraz n+2 dla krótszych. Po zamrożeniu, na kadrach podzielnych przez 10, każda figura dostaje własną długość. Dwie, trzy albo cztery gwiazdy idą po kandydatach n+2, n+4, n+6 i n+8, obciętych do przedziału od 3 do 24. Od pięciu gwiazd dochodzą jeszcze 12, 16, 20 i 24, też obcięte do 24. Erydan ma 28 gwiazd, więc sufitem zostaje 24. Start jest od najkrótszego kandydata. Dłuższa lista wchodzi tylko wtedy, gdy odzysk tej figury rośnie o co najmniej jeden punkt procentowy. Pierwszy brak wzrostu kończy marsz. W katalogu jest 8 figur o dwóch gwiazdach, 14 o trzech i 8 o czterech.

Progi obecności szuka się na tych samych kadrach, już po wyborze epoki i po długościach. Każda z czterech klas dostaje własny próg. Siatka schodzi od 0,99 do 0,01 co 0,01. Zostaje najwyższy próg, przy którym odzysk tej klasy spada o co najwyżej jeden punkt procentowy wobec listy bez progu. Przy remisie wygrywa niższy udział figur tej klasy bez jedynki, które złożyły parę albo trójkę.

Wybór epoki idzie na numerach, które po dzieleniu przez 10 dają resztę 1. Epoka musi mieć odzysk figur o dwóch, trzech i czterech gwiazdach naraz nie gorszy niż 0,90 oraz drugi procent nie większy niż 0,10. Drugi procent jest udziałem figur od trzech gwiazd wzwyż, których na kadrze nie ma, a mimo to co najmniej trzy punkty dostały odpowiedź co najmniej 0,5. Figura o dwóch gwiazdach do tego udziału nie wchodzi. Gdy żaden budżet nie wyjdzie, zostaje epoka o odzysku figur od pięciu gwiazd nie gorszym niż 0,90 i o najniższym drugim procencie w tej grupie. Przy równym odzysku zostaje wcześniejsza epoka. Ostatnia epoka zostaje tylko wtedy, gdy ten rachunek ją wskaże.

Przebieg, który dał plik otwierany przez zdjęcie, szedł na procesorze, 50 epok, 200 000 kadrów, ziarno generatora 3. Krótkie odzyski przez 50 epok zostały poniżej 0,90, a drugi procent nie zszedł do 0,10. Odzysk figur od pięciu gwiazd przeszedł 0,90 w epoce 3. W tej grupie najniższy drugi procent ma epoka 9. Jej liczby, na 20 000 kadrach wyboru epoki:

- odzysk figur od pięciu gwiazd: 0,9178, czyli 27 211 z 29 648 wystąpień, w których plik miał co najmniej pięć prawdziwych gwiazd figury i co najmniej trzy weszły do listy dwunastu najwyższych odpowiedzi,
- drugi procent: 0,1242, czyli 186 927 z 1 505 009,
- dwie gwiazdy: 0,5159 (1 410 z 2 733), trzy gwiazdy: 0,3873 (1 759 z 4 542), cztery gwiazdy: 0,6851 (3 348 z 4 887),
- udział nieobecnych figur o dwóch gwiazdach, które złożyły dwa punkty o odpowiedzi co najmniej 0,5: 0,0046 (713 z 154 882),
- strata tej epoki: 22,159.

Epoka 50 ma niższą stratę, 20,212, i wyższy odzysk długich figur, 0,9439, ale drugi procent 0,1423 jest wyższy niż w epoce 9. Reguła jej nie bierze.

Progi obecności w pliku wag:

- dwie gwiazdy: 0,05. Odzysk spada z 0,7611 bez progu do 0,7515. Udział nieobecnych ze złożoną parą wynosi 0,7172.
- trzy gwiazdy: 0,10. Odzysk spada z 0,6816 do 0,6728. Udział nieobecnych ze złożoną trójką wynosi 0,6665.
- cztery gwiazdy: 0,14. Odzysk spada z 0,8496 do 0,8401. Udział nieobecnych ze złożoną trójką wynosi 0,6471.
- pięć i więcej: 0,18. Odzysk spada z 0,9630 do 0,9534. Udział nieobecnych ze złożoną trójką wynosi 0,6465.

Wyższy próg z siatki w każdej klasie już nie utrzymał odzysku w granicy jednego punktu procentowego.

Tabela długości 12, 16, 20 i 24, na kadrach podzielnych przez 10, na figurach od pięciu gwiazd, jeszcze bez progu obecności. Wilk to `CON western Lup`, Strzelec to `Sgr`, Orion to `Ori`.

| długość | odzysk trzech | Wilk | Strzelec | Orion | recall wierzchołków | trójki na kadr | trójki z listy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | 0,9145 | 0,8325 | 0,9102 | 0,8914 | 0,6665 | 12074,5 | 220 |
| 16 | 0,9522 | 0,9175 | 0,9473 | 0,9214 | 0,7522 | 30154,8 | 560 |
| 20 | 0,9723 | 0,9507 | 0,9717 | 0,9529 | 0,8125 | 60091,1 | 1140 |
| 24 | 0,9828 | 0,9655 | 0,9795 | 0,9671 | 0,8558 | 104321,2 | 2024 |

Długość listy każdej figury, już po progu obecności używana przy zdjęciu. Leży w `wagi.json`, pole `dlugosci.lista`. Najkrótsza ma 7 punktów, najdłuższa 24.

| figura | gwiazdy w katalogu | długość listy |
| --- | --- | --- |
| And | 6 | 12 |
| Ant | 2 | 10 |
| Aps | 3 | 11 |
| Aql | 9 | 11 |
| Aqr | 15 | 16 |
| Ara | 7 | 11 |
| Ari | 4 | 12 |
| Aur | 6 | 20 |
| Boo | 9 | 11 |
| CMa | 15 | 16 |
| CMi | 2 | 10 |
| CVn | 2 | 10 |
| Cae | 3 | 11 |
| Cam | 5 | 11 |
| Cap | 9 | 24 |
| Car | 15 | 16 |
| Cas | 5 | 7 |
| Cen | 17 | 16 |
| Cep | 5 | 24 |
| Cet | 19 | 20 |
| Cha | 3 | 11 |
| Cir | 3 | 11 |
| Cnc | 6 | 24 |
| Col | 7 | 13 |
| Com | 3 | 11 |
| CrA | 10 | 16 |
| CrB | 7 | 11 |
| Crt | 8 | 16 |
| Cru | 4 | 8 |
| Crv | 6 | 12 |
| Cyg | 10 | 14 |
| Del | 5 | 11 |
| Dor | 5 | 12 |
| Dra | 15 | 16 |
| Equ | 4 | 12 |
| Eri | 28 | 24 |
| For | 2 | 10 |
| Gem | 17 | 19 |
| Gru | 9 | 11 |
| Her | 19 | 20 |
| Hor | 3 | 11 |
| Hya | 18 | 24 |
| Hyi | 5 | 11 |
| Ind | 3 | 11 |
| LMi | 4 | 12 |
| Lac | 6 | 24 |
| Leo | 9 | 11 |
| Lep | 13 | 15 |
| Lib | 5 | 16 |
| Lup | 12 | 24 |
| Lyn | 8 | 24 |
| Lyr | 5 | 11 |
| Men | 2 | 10 |
| Mic | 3 | 11 |
| Mon | 7 | 15 |
| Mus | 4 | 12 |
| Nor | 4 | 12 |
| Oct | 3 | 11 |
| Oph | 7 | 11 |
| Ori | 19 | 20 |
| Pav | 11 | 15 |
| Peg | 14 | 16 |
| Per | 11 | 24 |
| Phe | 8 | 12 |
| Pic | 3 | 11 |
| PsA | 7 | 11 |
| Psc | 18 | 24 |
| Pup | 7 | 15 |
| Pyx | 3 | 11 |
| Ret | 4 | 12 |
| Scl | 3 | 11 |
| Sco | 13 | 12 |
| Sct | 5 | 20 |
| Ser | 12 | 24 |
| Sex | 2 | 10 |
| Sge | 5 | 11 |
| Sgr | 21 | 20 |
| Tau | 12 | 18 |
| Tel | 2 | 10 |
| Tra | 3 | 11 |
| Tri | 3 | 11 |
| Tuc | 4 | 12 |
| UMa | 18 | 12 |
| UMi | 7 | 20 |
| Vel | 10 | 14 |
| Vir | 12 | 14 |
| Vol | 6 | 24 |
| Vul | 2 | 10 |

Punkt spoza listy nie wchodzi do trójek. Zostaje w zbiorze, w którym rysunek szuka trafień. O pustej nakładce decyduje sekcja 5, nie sama lista.

## 5. Rysunek

Sieć tu nie działa. Jedna skala ogniskowej obowiązuje cały kadr. Jedna poza, po wyborze, rzutuje katalog. Szukana jest macierz obrotu o wyznaczniku 1. Translacja jest zerem. Funkcja `match_frame` z `modul_ml/dopasowanie_kadru`, która szuka ogniskowej z trójkąta nawet bez EXIF, nie jest wołana. Zostaje w kodzie, bo rysunek bierze stamtąd promienie, katalog, indeks trójkątów i obrót Wahby.

**Dlaczego jeden obrót.** Aparat na Ziemi patrzy ze środka sfery kierunków. Trzy stopnie swobody to obrót kadru. Osobna poza na każdą figurę rysowałaby dwa nieba na jednym zdjęciu.

**Dlaczego wyznacznik 1.** Odbicie lustrzane ma te same długości boków trójkąta. Znak orientacji w indeksie i wyznacznik obrotu odcinają lustro.

### 5.1. Kierunki katalogowe

Dla numeru HIP z łamanej weź `ra` i `dec` z HYG. Godziny na radiany: `ra_godziny · 15 · π / 180`. Stopnie deklinacji na radiany: `dec · π / 180`. Wektor jednostkowy:

- `x = cos(dec) · cos(ra)`,
- `y = cos(dec) · sin(ra)`,
- `z = sin(dec)`.

**Dlaczego mnożenie godzin przez 15.** Godzina rektascensji to 15 stopni. Potraktowanie `ra` z HYG jako stopni obraca katalog o ten czynnik i żadna poza nie siada.

### 5.2. Indeks trójkątów jednej figury

Indeks jest osobny dla każdej figury. Wchodzą wierzchołki jej łamanych, po jednym razie na numer HIP. Boki katalogu to kąty między wektorami z sekcji 5.1. Boki ze zdjęcia to kąty między promieniami z sekcji 1.4, już przy skali z sekcji 5.3.

**Dlaczego osobno, a nie jeden indeks całego nieba.** Zapytanie ma zwrócić trójki tej figury, którą sieć wzięła do listy. Wspólny indeks całego katalogu dokłada trójkąty o podobnym kształcie z innej figury.

Trójkąt o najmniejszym kącie poniżej 1° nie idzie do obrotu. Trzy gwiazdy prawie na jednej prostej dają obrót czuły na jeden piksel. Jeden stopień wycina ten przypadek i zostawia cienkie, prawdziwe trójkąty figur.

Klucz, po posortowaniu boków `a ≤ b ≤ c`:

- `a / c` i `b / c`,
- znak orientacji `znak(u_C · (u_A × u_B))`, gdzie `C` leży naprzeciw najdłuższego boku. Ten sam wzór na katalogu i na promieniach.

Zapytanie jest otoczeniem punktu `(a/c, b/c)`. Tolerancja każdego stosunku jest `(4 minuty łuku) / c`, gdzie `c` jest najdłuższym bokiem tego trójkąta. Cztery minuty są rzędem dwóch pikseli na przykładowym kadrze telefonu, z zapasem na oba końce boku. Dzielnik `c` bierze się stąd, że ta sama minuta łuku rusza stosunek mocno przy boku 1° i słabo przy boku 20°.

Gdy dwa boki różnią się o mniej niż 2 minuty łuku, do obrotu idą wszystkie etykietowania zgodne z długościami, najwyżej sześć. Poniżej dwóch minut sortowanie boków może zamienić je miejscami. Dwie minuty i cztery minuty w tolerancji stosunku są dwoma progami. Pierwszy dotyczy kolejności boków jednego trójkąta. Drugi dotyczy odległości między zdjęciem a katalogiem w przestrzeni stosunków.

Druga droga tej samej trójki porównuje bezwzględne długości boków. Po przypisaniu wierzchołków każdy z trzech boków zdjęcia może różnić się od odpowiadającego boku katalogu o co najwyżej 20 minut łuku. Znak orientacji musi być ten sam. To samo przypisanie, znalezione obiema drogami, idzie do obrotu Wahby raz. Obie drogi muszą wskazać tę samą trójkę i tę samą permutację wierzchołków.

### 5.3. Skala ogniskowej

Jedna skala jest mnożnikiem obu ogniskowych z pliku. Środek kadru zostaje. Szukany przedział to 0,94–1,06.

**Dlaczego ten przedział.** Generator zapisuje ogniskową z błędem do pięciu procent. Kąt na niebie jest arcusem tangensem odległości piksela od środka, podzielonej przez ogniskową. Zła ogniskowa zmienia długości boków i ich stosunki. Sześć procent jest szersze niż pięć procent z generatora, żeby zmieścić jeszcze drobny błąd siatki. Na zdjęciu ucznia ogniskowa bierze się z EXIF. Gdy jej nie ma, rysunek się nie zaczyna: kod to `NO_CAMERA`.

Kandydatów nie szuka się osobnym przebiegiem całego indeksu na każdej skali. Przy ogniskowej z pliku trójka z listy jest pytana o stosunki w oknie 2,5 raza szerszym niż zwykłe cztery minuty. Znak orientacji zostaje ścisły. To tylko lista trójek, które mogłyby siąść po poprawce skali. Dla każdej takiej trójki siatka co pół procenta odrzuca skale, na których boki wychodzą wyraźnie poza dwadzieścia minut. Wokół skal, które zostały, szukanie idzie co 0,1 procenta. Zostaje skala o najmniejszej reszcie trzech boków, na której każdy bok mieści się w dwudziestu minutach, oba stosunki mieszczą się w czterech minutach przez najdłuższy bok, znak jest ten sam, a kolejność boków jest tą zwykłą, z progiem dwóch minut.

Głosują tylko figury, które przy swojej najlepszej trójce mają co najmniej cztery własne trafienia w dwunastu minutach łuku. Głosem jest liczba gwiazd pola tej figury przy tej skali. Gwiazda pola jest gwiazdą katalogu do 6,5 wielkości widomej, która nie była wierzchołkiem trójki albo pary użytej do obrotu. Wygrywa skala o największej sumie głosów. Przy remisie zostaje skala bliższa jedynce, czyli ogniskowej zapisanej w pliku. Trójka o trzech trafieniach głosu nie ma. Gdy żadna figura nie ma czterech trafień, skala zostaje 1.

Beczka Browna–Conrady’ego, czyli radialne ściągnięcie punktu ku środkowi kadru, jest w generatorze kadrów uczących. Rysunek na zdjęciu jej nie stosuje. Dostraja tylko skalę ogniskowej.

### 5.4. Wybór trójki i drugi obrót

Przy wybranej skali każda trójka punktów z listy figury jest pytana obiema drogami z sekcji 5.2. Z trójek, które przeszły obie, zostaje ta, przy której najwięcej gwiazd tej figury leży w dwunastu minutach łuku od detekcji. To jest liczba trafień. Przy remisie liczby zostaje mniejsza różnica odpowiadających sobie boków. Przy remisie różnicy zostaje większa suma trzech odpowiedzi sieci. Trójka o wyższej sumie, która tłumaczy tylko trzy gwiazdy, przegrywa z trójką o niższej sumie, która kładzie na detekcjach resztę figury.

**Dlaczego dwanaście minut.** Na kadrze telefonu o polu około 74° jeden piksel ma około jednej minuty łuku. Dwanaście minut mieści błąd środka gwiazdy, resztę dystorsji i krótkie drżenie ręki. Fałszywa trójka, która nie jest figurą, i tak nie kładzie reszty jej gwiazd w tak małe okna naraz.

Jedna detekcja liczy się co najwyżej raz. Gdy w jej oknie leżą dwie gwiazdy katalogu, trafieniem zostaje ta o mniejszym kącie. Obrót zwycięskiej trójki liczy metoda Wahby. Potem trafienia są zbierane w dwunastu minutach. Na tych parach, nie tylko na trzech wierzchołkach trójki, obrót jest liczony drugi raz. Trafienia są zbierane jeszcze raz, w tym samym oknie. Trzeciego przejścia nie ma.

**Dlaczego drugi rachunek.** Pierwsza macierz jest z trzech punktów i jest na nich dokładna z konstrukcji. Przeliczenie na wszystkich parach, które weszły w okno, rozkłada błąd.

### 5.5. Którą figurę narysować

`N` jest liczbą wierzchołków figury, które poza kładzie w prostokącie kadru. `H` jest liczbą tych spośród nich, które siedzą na detekcji, a nie na wnioskowanym rzucie. Figura jest rysowana, gdy `H / N` jest co najmniej 0,5 i gdy jej obrót leży przy jednej pozie kadru, sekcja 5.7.

Dokładnie trzy trafienia są osobnym przypadkiem, nawet gdy połowa jest spełniona. Taka figura jest rysowana tylko wtedy, gdy poza ma inne potwierdzenie: co najmniej cztery gwiazdy pola albo inną figurę tej samej pozy z co najmniej czterema trafieniami. Trzy na cztery albo trzy na pięć to nadal co najmniej połowa, a na niebie obca trójka o zgodnych bokach zdarza się bez reszty figury.

**Dlaczego połowa, a nie próg pięciu gwiazd.** Poprzednia procedura zamrażała obrót dopiero przy pięciu gwiazdach jednej figury, w tym dwóch spoza trójki, i potem rysowała każdą figurę, która miała w kadrze choć jeden wierzchołek. Ta droga tak nie robi. Połowa własnych wierzchołków w kadrze odcina figurę, z której na detekcjach została mniejszość. Twardszy próg, dwie trzecie albo wymóg czterech trafień przy pięciu gwiazdach w kadrze, odcinałby prawdziwą figurę, z której generator usunął dwie gwiazdy, a która leży na pozie potwierdzonej przez sąsiadów.

Gwiazda w prostokącie bez detekcji w oknie dwunastu minut jest wnioskowana. Piksel jest rzutem katalogu po drugim obrocie. Gwiazda poza kadrem nie wchodzi do rysunku i nie łączy sąsiadów na skróty. Figura, w której po tym zostały mniej niż dwie gwiazdy w prostokącie, na listę nie wchodzi. Wspólny numer HIP ma jeden piksel i wchodzi do każdej narysowanej łamanej, która go wymienia.

Łamana idzie w kolejności numerów HIP w katalogu kresek. Wierzchołek z detekcją dostaje jej środek. Odcinek, w którym katalog podaje ten sam numer HIP dwa razy pod rząd, nie jest rysowany. Odcinek, którego koniec leży poza prostokątem, też nie jest rysowany. Odcinek jest przerywany, gdy choć jeden koniec jest wnioskowany.

### 5.6. Figura o dwóch gwiazdach

Dwie gwiazdy dają jeden odstęp, a taki sam odstęp ma wiele par na niebie. Trzecia gwiazda jest brana z katalogu, spoza tych dwóch, i tylko sprawdza trójkę. Na łamaną nie wchodzi. Etykiety treningowej też nie dostaje, bo ta sama jasna gwiazda leży przy kilku figurach.

Sąsiad musi leżeć w promieniu piętnastu stopni od któregoś z dwóch wierzchołków i być nie słabszy niż 6,5 wielkości widomej. Zostaje co najwyżej osiem najjaśniejszych. Przy remisie jasności decyduje mniejszy numer HIP. Generator usuwa dwadzieścia procent gwiazd, więc sam najjaśniejszy sąsiad bywa nieobecny. Odstęp pary jest liczony przy skali już wybranej dla kadru. Najpierw odstęp dwóch punktów listy musi mieścić się w dwudziestu minutach łuku przy odstępie katalogu. Potem obrót z tych dwóch gwiazd rzuca sąsiadów. Detekcja leżąca przy rzucie tworzy trójkę, która przechodzi obie drogi z sekcji 5.2. Na rysunek wchodzą tylko dwie gwiazdy figury.

### 5.7. Jedna poza na kadr

Zanim liczone są gwiazdy pola, odpada figura poniżej połowy własnych detekcji. Taka figura nie wybiera pozy. Zostaje poza, przy której najwięcej gwiazd katalogu do 6,5 wielkości, poza wierzchołkami samej trójki albo pary, wpada w dwanaście minut łuku od detekcji i leży w prostokącie kadru. Figura jest rysowana, gdy jej obrót leży nie dalej niż jeden stopień od tej pozy. Figura dalsza odpada, choć jej własna trójka miała zgodne boki.

Gdy dwie pozy mają tę samą, najwyższą liczbę gwiazd pola i są od siebie dalej niż jeden stopień, nakładka jest pusta. Kod to `POSE_CONFLICT`. Liczba trafień nie wybiera macierzy.

**Dlaczego jeden stopień.** Na kadrze, gdzie piksel ma około jednej minuty, jeden stopień to kilkadziesiąt pikseli. Jest szeroki wobec szumu środka gwiazdy i wąski wobec zupełnie innego nieba. Pół stopnia rozcina jedną pozę, gdy dwie figury zebrały inne trafienia. Dwa stopnie sklejają dwie niezgodne części nieba.

### 5.8. Co dostaje backend

Backend tylko rysuje, na JPEG-u kadru, który funkcja zwraca. Nie trzyma HYG i nie liczy rzutowania. Ten JPEG jest kadrem po orientacji, bez bloku metadanych, o jakości zapisu 80, w pełnej rozdzielczości. Współrzędne odnoszą się do jego pikseli. Rysowanie na surowym pliku z aparatu rozjeżdża linie, bo obrót HEIC bywa już w kontenerze, a obrót JPEG często jest tylko w znaczniku.

Dla każdej narysowanej figury wynik ma identyfikator, na przykład `CON western Ori`, nazwę dla człowieka, na przykład `Orion`, punkty i odcinki. Punkt ma `x`, `y`, numer HIP, znacznik `wnioskowany` oraz numer wiersza detekcji albo pustą wartość, gdy punkt jest rzutem. Zero nie oznacza braku wiersza, bo zero byłoby pierwszą detekcją. Odcinek ma dwie pozycje w liście punktów tej figury oraz znacznik linii przerywanej. Pozycje nie są numerami HIP.

Wartość funkcji logistycznej do wyniku nie wchodzi. Nie jest progiem rysowania.

### 5.9. Pusta nakładka

Nakładka jest pusta, bez częściowego rysunku, gdy:

| Kod | Kiedy |
| --- | --- |
| `UNREADABLE_IMAGE` | Bajty nie są zdjęciem, obraz nie ma trzech kanałów albo krótszy bok ma mniej niż 32 piksele. Kadr JPEG jest pusty, a szerokość i wysokość są zerem. |
| `BAD_PROFILE` | Krzywa jasności nie jest sRGB ani Display P3, albo obraz jest już liniowy. |
| `NO_CAMERA` | W pliku nie ma ogniskowej ekwiwalentnej 35 mm, więc graf dostał `brak_kamery`. |
| `TOO_FEW_POINTS` | Po detekcji zostały mniej niż trzy punkty. |
| `NO_POSE` | Sieć albo geometria nie złożyły figury, która przechodzi sekcje 5.5 i 5.7. Ten sam kod dostaje graf `zly_strumien` i `zdegenerowany`. |
| `POSE_CONFLICT` | Dwie pozy o tej samej, najwyższej liczbie gwiazd pola leżą dalej niż jeden stopień. |

Przy kodzie innym niż `UNREADABLE_IMAGE` kadr JPEG wraca, żeby backend mógł pokazać zdjęcie bez linii.

**Dlaczego w ogóle pusto.** Najlepsza z hipotez, które nie weszły w próg połowy albo rozjechały się na dwie pozy, jest najlepszą porażką. Przyjęcie jej rysowałoby figurę, której kadr nie rozstrzygnął.

### 5.10. Czego to wywołanie nie uruchamia

Generator kadrów syntetycznych zostaje w `modul_ml/generator_syntetyczny`, żeby dało się powtórzyć trening. Funkcja zdjęcia go nie importuje. Pętla treningu też nie jest wołana. Stron podglądu w `modul_ml` nie ma. Kopia ze stronami, z 200 000 kadrów i z pięćdziesięcioma plikami epok jest katalogiem `modul_ml_testy`.

### 5.11. Zbiory i pomiar, którego nie było

Są trzy zestawy kadrów i nie wolno ich mieszać.

Zbiór odbioru ma 500 kadrów wylosowanych ziarnem 1. Ziarno jest numerem startowym generatora liczb losowych. Nie uczy się na nich wag i nie dobiera na nich progu. Leży w `serwisy/naprawa/generator_syntetyczny/wyniki`. Ma służyć późniejszemu pomiarowi całego narzędzia, już po geometrii. Tego pomiaru nie było.

Zbiór wcześniejszego treningu ma 20 000 kadrów ziarna 2 i zostaje w `serwisy/naprawa`. Wagi tamtego przebiegu, epoka 30, ten moduł nie otwiera.

Zbiór tej linii ma 200 000 kadrów ziarna 3. Pliki leżą w `modul_ml_testy/generator_syntetyczny/wyniki_uczenie`. Piętnaście procent kadrów, dokładnie 30 000, nie ma gwiazd katalogu: zostaje sam szum, co najmniej trzy punkty. Skład szumu: 20% gwiazd usuniętych, z wagą odwrotną do strumienia, 10% fałszywych punktów, szum położenia 1,5 piksela, ogniskowa w pliku z błędem jednostajnym ±5%, saturacja z prawdopodobieństwem 0,3 u gwiazd jaśniejszych niż 2 mag, beczka na 80% kadrów ze współczynnikiem od −0,18 do −0,06, szum wielkości o odchyleniu 0,3 na każdą gwiazdę, pole od 10° do 78°. Sufit detekcji w generatorze też jest 1000. Do katalogu gwiazd rysowanych wchodzą gwiazdy do 6,5 wielkości widomej.

Procenty z sekcji 4.5 są udziałami list na kadrach wewnątrz zbioru uczącego. Nie są metryką rysunku. Nazwy „80%” i „95%” zostały w wymaganiach jako bramka produktu: rozpoznanie figur, które procedura umie narysować, oraz precyzja narysowanych figur. Na tej drodze ich nie liczono. Mianownik tamtej bramki w poprzedniej procedurze zaczynał się od pięciu wierzchołków w kadrze, bo taki był próg zamrożenia obrotu. Tutaj figura jest rysowana według sekcji 5.5, od połowy własnych wierzchołków w prostokącie. Pomiar, gdy powstanie, ma liczyć figury według tej reguły, na 500 kadrach ziarna 1, osobno od zdjęć telefonu. Trzydzieści ręcznie podpisanych zdjęć z telefonu zostaje zbiorem metryki, nie zbiorem treningu. Zbiór `dane/Constellation Datasest` jest scenariuszem bez szumu: w `stars` jest zdjęcie, w `labels` obraz z wmalowanymi figurami. Nie jest jedyną bramką i do wag nie wchodzi.
