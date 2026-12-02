# Model B

To jest kopia w `modul_ml/model_b_trening`. Starych wag się nie wczytuje: graf jest już grafem 80 najjaśniejszych punktów, więc tamten plik opisuje inną siatkę. Sieć zostaje ta sama: trzy warstwy przekazu, 88 głów figur, głowa szumu, głowa gwiazdy pola i głowa obecności, 27 675 wag. Głowa obecności mówi, czy figurę wolno wpuścić do trójki. Piąta gwiazda krótkiej figury nie dostaje etykiety treningowej. Wchodzi do testu gwiazd pola jak każda inna gwiazda katalogu.

Zestaw uczący ma 200 000 kadrów, ziarno 3. W tym module tych plików nie ma. Leżą w `modul_ml_testy/generator_syntetyczny/wyniki_uczenie`. Zapisane grafy i pięćdziesiąt plików epok leżą w `modul_ml_testy/model_b_trening/wyniki`. Tutaj zostają `wyniki/wagi.pt` i `wyniki/wagi.json`. Ziarno 2 zostaje przy wcześniejszych 20 000 kadrach w `serwisy/naprawa`. Zbiór odbioru, 500 kadrów ziarna 1, do wag nie wchodzi i nie jest tu generowany drugi raz.

Katalog uczy sieć, która dla każdego punktu kadru podaje 88 wartości funkcji logistycznej figur oraz, tylko w treningu, wartość szumu i wartość gwiazdy pola. Osobno, raz na figurę i kadr, podaje wartość obecności: czy tę figurę wolno wpuścić do trójek. Nie przypisuje numeru Hipparcosa (HIP), nie liczy rotacji i nie rysuje nakładki. Listy kandydatów na zamrożonych wagach liczy `modul_ml/rozpoznawanie`. Rysunek na zdjęciu jest w `modul_ml/nakladka` i nie woła `match_frame`. `rozpoznaj_zdjecie` pętli treningu nie uruchamia. Czyta tylko `wagi.pt`.

Funkcja logistyczna, zwana też sigmoidem, zamienia liczbę przed progiem na przedział od zera do jedynki. Dalszy tekst mówi o niej „sigmoid”, gdy cytuje nazwę z pliku wag. Procedura tej drogi jest w `model_architecture.md`. Poprzednia procedura, z epoką 28 i z progiem pięciu gwiazd, leży w `model_architecture_obsoleted.md`. Ten katalog procedury nie przepisuje: opisuje wykonanie treningu.

Procedura rozstrzyga wejście, głębokość, wzór wagi klas, głowę obecności, karę listy, wybór epoki, długość puli i zakaz uczenia na prawdziwych zdjęciach. Ten dokument opisuje wykonanie tych reguł oraz decyzje, których procedura nie dopowiedziała: kształt MLP, redukcję straty, optymalizator i zapis wag. Liczby wzięte z procedury są w kodzie oznaczone komentarzem `SPOZA`. Liczby dopowiedziane tutaj (krok 0,001, 50 epok, grupa 8 kadrów) stoją w `konfiguracja_treningu.json` i nie są progiem rysowania. Poprzedni przebieg, z 27 610 wagami i kratką podłogi, leży nietknięty w `serwisy/model_b_archiwum`. Przebieg, który zwracał listę tylko figurom od pięciu gwiazd, leży nietknięty w `serwisy/model_b_przebieg_od_5`.

## Czego ten katalog nie robi

Nie generuje kadrów. Zestaw 200 000 kadrów powstał w generatorze z pliku `konfiguracja_uczenia.json` i leży w `modul_ml_testy/generator_syntetyczny/wyniki_uczenie`. Dopóki katalogu `wyniki_uczenie/kadry` nie ma w tym module, pętla odmawia startu i komunikat mówi, że kadrów sama nie tworzy.

Nie czyta zbioru odbioru. To jest 500 kadrów ziarna 1 w `serwisy/naprawa/generator_syntetyczny/wyniki`, opisanych w tej kopii przez `konfiguracja_odbioru.json`. Na nich mają być liczone metryki całego narzędzia po geometrii, w procedurze nazywane 80% i 95%, już z beczką i szumem wielkości 0,3. Tego pomiaru nie było. Ten moduł tych procentów nie liczy. Odmowa następuje, gdy rola konfiguracji generatora nie jest `uczenie`, gdy ziarno jest 1, albo gdy katalog kadrów leży w `wyniki` tego serwisu.

Nie trenuje na zdjęciu ucznia ani na zbiorze nazwanym `Constellation Datasest`. Samo wystąpienie tej nazwy w tekście konfiguracji kończy odczyt.

Nie skraca grafu i nie dokłada czwartej warstwy. Zgoda na trzy warstwy jest plikiem `modul_ml/triangulacja/pomiary/skoki_odcinka.json`. Brak pliku, mediana większa niż 3, puste pole warstw albo `skrocenie_grafu` równe true zatrzymują trening. Mediana na zbiorze odbioru wynosi 2, więc zapisany pomiar tę sieć puszcza.

Nie filtruje puli głową szumu ani głową gwiazdy pola. Nie porównuje sigmoidu punktu z 0,8 i nie stawia podłogi na tym sigmoidzie. Sigmoid 0,5 jest tylko linijką, którą epoki się porównuje. Długość listy w trakcie epok jest stała: dwunastka dla figur od pięciu gwiazd i n+2 dla krótszych. Po zamrożeniu wag każda figura dostaje własną długość, od najkrótszego kandydata do sufitu 24. Gdy któraś z czterech klas nie utrzyma odzysku na siatce progu, kod i tak zapisuje wagi i kończy się kodem 2, z powodem w `wagi.json`. Czwarta warstwa przekazu nie dochodzi.

## Pliki

| Plik | Co robi |
| --- | --- |
| `src/model_b/loader.py` | Czyta parę plików, buduje graf 80 najjaśniejszych i dokleja etykietę po pierwotnym numerze wiersza. |
| `src/model_b/siec.py` | Trzy warstwy przekazu, trzy głowy punktowe i wspólna głowa obecności. 27 675 wag. |
| `src/model_b/strata.py` | Waga klas n0/n1 z sufitem 50 na figurach, entropia węzłowa, kara listy według klasy i entropia obecności z czterema wagami. |
| `src/model_b/podzial.py` | Trzy role numeru: wagi, wybór epoki, próg obecności i długość listy. |
| `src/model_b/pula.py` | Długość listy każdej figury, próg obecności i reguła wyboru epoki. |
| `src/model_b/konfiguracja.py` | JSON przebiegu i zakazy: zbiór odbioru, ziarno 1, brak pomiaru, obcy budżet szumu. |
| `src/model_b/petla.py` | Epoki Adama, plik każdej epoki, wybór epoki, potem długości i próg. |
| `src/model_b/__main__.py` | Kod wyjścia 0, 1 albo 2. |
| `uruchom.py` | Dopisuje `src` tego katalogu, triangulacji i generatora do ścieżki importu. |
| `konfiguracja_treningu.json` | Epoki, wsad, krok, urządzenie, ścieżki do generatora i do pomiaru. |
| `tests/` | Kontrakt warstw, sklejenia, wagi, puli i odmowy zbioru odbioru. |

Graf powstaje przez `triangulacja.build_graph`. Ten katalog triangulacji nie liczy drugi raz. Budżet szumu sprawdza `generator_syntetyczny.config.load_run_config` wobec stałych w `frame.py`. Drugiej kopii procentów szumu tutaj nie ma. Dzięki temu plik JSON nie może zamówić innego składu, niż naprawdę rysuje generator.

Modelu A ten katalog nie importuje. Do sklejenia wystarczy tekst `model_a 1` i tekst `weryfikacja 1`. OpenCV i photutils nie wchodzą do treningu.

## Sklejenie wiersza grafu z wierszem weryfikacji

Generator zapisuje dwa pliki o tym samym rdzeniu nazwy. `0007.txt` jest kontraktem `model_a 1`: piksel, strumień, bit saturacji, macierz kamery. `0007.weryfikacja.txt` jest kontraktem `weryfikacja 1`: te same punkty, w tej samej kolejności, plus bity szumu i gwiazdy pola oraz lista figur. Triangulacja zostawia co najwyżej 80 najjaśniejszych punktów i zapisuje ich pierwotne numery w polu `wiersze`. Węzeł i nie jest już wierszem i pliku, gdy punktów jest więcej niż 80. Etykieta węzła i jest wierszem `wiersze[i]` sekcji punktów weryfikacji. Loader tnie etykiety tą samą funkcją co graf. Innego klucza nie ma.

HIP nie jest kluczem. Szum go nie ma, a ten sam HIP potrafi stać w dwóch łamanych. Pozycja w pliku jest jednoznaczna. Kolumna HIP jest czytana tylko po to, żeby sprawdzić, że w wierszu jest dziesięć pól (`-` albo liczba całkowita), i jest odrzucana. Obiekt `FrameSample` nie ma pola `hip`. Sieć nie ma argumentu `hip`. Zostawienie numeru w obiekcie, który idzie do pętli, dawałoby możliwość podania go sieci. Tej możliwości nie ma.

Pole `cel` też nie jest etykietą. Generator wpisuje tam figurę, na którą wycelował kadr. Sąsiad tej figury, jeśli jego HIP stoi w łamanej i punkt został w pliku, dostaje jedynkę swojej figury. Jedynka nie wędruje na głowę celu tylko dlatego, że kadr był na niego nastawiony.

Wiersze `poza_zbiorem` nie są węzłami. To gwiazdy, których detekcja nie zawiera. Doklejenie ich zrobiłoby etykietę bez punktu i rozjechało indeks z plikiem Modelu A. Parser czyta dokładnie tyle wierszy, ile mówi `liczba`, i wymaga, żeby zaraz potem zaczynała się sekcja `odcinki:`. Sekcja poza zbiorem leży jeszcze dalej i do tensora nie wchodzi.

Odcinki z weryfikacji też nie budują etykiety. Przynależność do figury jest listą przy punkcie. Wierzchołek zostaje wierzchołkiem także wtedy, gdy drugi koniec łamanej wypadł z kadru i odcinka już nie ma.

### Co jest sprawdzane, zanim powstanie tensor

1. Baner `weryfikacja 1` i baner punktów czytany przez triangulację.
2. Pole `kadr` równa się rdzeniowi nazwy pliku punktów. `0010.txt` z weryfikacją `kadr: 0009` jest złożeniem dwóch nieb, nawet gdy liczebność punktów przypadkiem się zgadza.
3. Linia `figury:` jest dokładnie listą `source_id` z `dane/figury_western.json`, w kolejności kluczy obiektu `constellations`. Różnica na pozycji 0 jest błędem. Alfabetyczne sortowanie dałoby inną oś niż generator, który idzie po kluczach tak, jak leżą w pliku. Python zachowuje tę kolejność przy `json.loads`. Figur jest 88. Inna liczba nie poszerza głowy. Poszerzenie głowy byłoby innym modelem.
4. Każdy numer z `wiersze` wskazuje ten sam punkt w pliku detekcji i w weryfikacji. Liczba cech grafu jest liczbą tych numerów, niekoniecznie liczbą wszystkich punktów pliku. Pusty graf przy niepustym pliku i złym strumieniu nadal jest błędem.
5. x, y, strumień i bit saturacji zgadzają się między plikiem punktów a weryfikacją. Próg x i y to 0,001 piksela, próg strumienia to względne 1e-5. To jest luz na zapis dziesiętny, nie na zamianę gwiazd. Gwiazdy po scaleniu FWHM dzielą co najmniej jeden piksel.
6. Bit saturacji w cesze grafu jest tym samym bitem co w weryfikacji, w wierszu wskazanym przez `wiersze`. Cecha jasności, czyli m − m10, przychodzi gotowa z triangulacji i jest liczona na zostawionych węzłach. Loader jej nie liczy drugi raz. Wielkość instrumentalna to `m = −2,5 log10(flux)`. M10 jest jej 10. percentylem. Wzór jasnej strony jest w `modul_ml/triangulacja`.
7. Trzy rodzaje węzła wykluczają się. Wierzchołek ma co najmniej jedną figurę oraz zero przy szumie i przy gwieździe pola. Szum ma jedynkę tylko przy szumie. Gwiazda pola ma jedynkę tylko przy gwieździe pola. Oba bity naraz nie opisują żadnego z tych trzech przypadków. Wierzchołek bez figury też nie: same zera na 88 głowach nie mówią, czy węzeł jest szumem, czy gwiazdą pola. Te dwie głowy istnieją właśnie jako osobne jedynki.

Wspólny HIP dostaje jedynkę przy każdej figurze ze swojej listy. Suma po wierszu może być większa niż 1. To nie jest softmax.

### Co jedzie dalej

`FrameSample` trzyma:

- `features` o kształcie `[N, 2]`, czyli (m − m10, bit saturacji),
- `source` i `target` o kształcie `[E]`, typ całkowity, pierwsza liczba pary to źródło wiadomości, druga to cel,
- `angles` o kształcie `[E, 4]`, czyli (A1, B1, A2, B2), z wartownikiem −1 na krawędzi otoczki,
- `figures` o kształcie `[N, 88]`, zera i jedynki,
- `noise` i `field` o kształcie `[N]`,
- `refusal`. Pusty napis znaczy, że graf ma krawędzie. Niepusty jest tekstem triangulacji: `za_malo_punktow`, `brak_kamery`, `zly_strumien` albo `zdegenerowany`.

Etykiety przy odmowie zostają. Widać, czym punkty były. Do entropii nie wchodzą. Przekaz bez krawędzi nie ma czego nieść, a waga klas ma opisywać węzły, które naprawdę dają składnik straty. Doliczenie odmowy do stosunku zer i jedynek przesunęłoby wagę przykładami, których model nie widzi.

Macierz K, piksel, rektascensja, wielkość katalogowa i macierz obrotu do tensora sieci nie wchodzą. K zostało zużyte przy budowie kierunków, zanim powstały kąty. Wielkość z HYG na wejściu nie występuje: sieć nie zna jeszcze tożsamości gwiazdy.

## Sieć

Obiekt `ModelB` ma trzy warstwy przekazu, trzy głowy punktowe i jedną wspólną głowę obecności. Liczba wag wynosi 27 675. Rozbicie:

- warstwa 1: `Linear(6, 64)` to 6·64+64 = 448 wag, `Linear(64, 64)` to 64·64+64 = 4160, razem 4608,
- warstwa 2: `Linear(68, 64)` to 68·64+64 = 4416 oraz `Linear(64, 64)` = 4160, razem 8576,
- warstwa 3: tyle samo, 8576,
- głowa figur: `Linear(64, 88)` to 64·88+88 = 5720,
- głowa szumu: 64+1 = 65,
- głowa gwiazdy pola: 65,
- głowa obecności: `Linear(64, 1)` to 64+1 = 65.

Trzy warstwy przekazu i trzy głowy punktowe dają 27 610. Jedna wspólna mapa obecności dokłada 65. Razem 27 675. ReLU nie ma wag. Test `test_parameter_count_is_the_three_layer_contract` zamyka tę sumę. Dodanie warstwy przekazu, poszerzenie stanu do 128 albo ukrytej warstwy w głowie zmienia liczbę inaczej niż o te 65 i test odpada.

### Jedna warstwa

Wiadomość skleja stan sąsiada z czterema kątami i puszcza sklejenie przez MLP. Sąsiad jest źródłem krawędzi. Cel krawędzi sumuje wiadomości, które do niego wchodzą. Taka jest kolejność par w grafie triangulacji.

Na pierwszej warstwie stan źródła jest cechą `[2]`. Sklejenie ma 6 liczb. Na drugiej i trzeciej stan źródła jest wyjściem poprzedniej warstwy, czyli `[64]`. Sklejenie ma 68 liczb. Kąty między warstwami się nie przeliczają. Głowy szumu i gwiazdy pola nie wracają do grafu: następna warstwa czyta stan sprzed głów, nie ich logit.

MLP to dwie mapy liniowe z ReLU między nimi. Jedna mapa liniowa nie jest MLP, bo dwie liniowe mapy bez nieliniowości zwijają się w jedną. ReLU stoi w środku, nie na wyjściu wiadomości. ReLU na wyjściu wyzerowałby ujemne współrzędne przed sumą, a suma ma nieść także znak. Obciążenia map są zwykłymi obciążeniami `Linear`. Osobnej inicjalizacji nie ma: zostaje inicjalizacja PyTorcha. Specjalny start nie wynika z procedury i łatwo stałby się drugim, cichym hiperparametrem.

Warstwy 2 i 3 nie dzielą wag. Wspólne wagi byłyby jedną funkcją stosowaną dwa razy. Procedura mówi o trzech warstwach, nie o jednej warstwie w pętli.

Warstwa nie dziedziczy po bibliotece grafowej. Operacja jest na tyle krótka, że widać ją w `MessageLayer.forward`: sklejenie, MLP, `index_add_` na indeks celu. Biblioteka geometrii grafów zasłoniłaby ten wzór i dodałaby zależność, która przy 27 675 wagach nic nie przyspiesza. GATv2 jest wykluczone z innego powodu, zapisanego w sekcji 4.2: tam kąt wchodzi do wagi uwagi, a do klasyfikatora jedzie sama jasność sąsiada. Kąt ma być treścią wiadomości.

### Suma, nie średnia

`index_add_` dodaje wiadomość do stanu celu. Dwie wiadomości o wartości 1 dają 2. Średnia dałaby 1 i podzieliłaby rzadki sygnał wierzchołka przez stopień węzła. W triangulacji ten stopień jest rzędu sześciu. Test `test_aggregation_is_a_sum_of_messages` ustawia MLP tak, żeby każda krawędź niosła wektor jedynek, i sprawdza węzeł z dwiema krawędziami, z jedną i bez żadnej.

### Reziduum od drugiej warstwy

Od drugiej warstwy nowy stan jest sumą stanu sprzed warstwy i zagregowanych wiadomości. Skrót jest identycznością, bez dodatkowej macierzy. Uczona macierz na skrócie byłaby mapą, której procedura nie wymienia.

Pierwsza warstwa reziduum nie ma. Cecha ma szerokość 2, suma wiadomości ma szerokość 64. Dodanie ich nie jest określone. Uczona projekcja cechy na 64, która by to dodawanie umożliwiła, byłaby właśnie tą dodatkową mapą. Dlatego przy wyzerowanym MLP pierwsza warstwa oddaje zero, a druga oddaje stan bez zmiany. Test `test_residual_starts_at_the_second_layer` to zamyka.

Własna jasność węzła nie wchodzi do jego stanu na pierwszej warstwie. Wchodzi do wiadomości, którą ten węzeł wysyła sąsiadom. Krawędź jest zapisana w obie strony, więc na drugiej warstwie sąsiad odsyła stan złożony już z tej wiadomości. Od trzeciej warstwy logit zależy i od własnej cechy, i od kątów na ścieżce. Osobnej krawędzi „węzeł do siebie” procedura nie wymienia i kod jej nie dokłada.

Węzeł bez wchodzących krawędzi dostaje na pierwszej warstwie zero, a na kolejnych zero dodane do tego, co już ma. Przy co najmniej trzech punktach triangulacja daje krawędzie. Pusta lista zdarza się na kadrze z odmową, którego pętla i tak nie uczy.

Wartownik −1 jest zwykłą współrzędną MLP. Zero byłoby legalnym kątem trójkąta zdegenerowanego, więc otoczka dostała inną liczbę już w pliku grafu. Zamiana −1 na uczony znacznik byłaby drugim kanałem obok tego, który triangulacja już zapisała.

Po trzeciej warstwie nie ma normalizacji ani odrzucania współrzędnych. Normalizacja dzieliłaby stan przez statystykę sąsiedztwa i robiła coś bliskiego średniej, której procedura nie chce. Dropout wycinałby losowo rzadką wiadomość wierzchołka. Żadnego z tych składników procedura nie wymienia.

### Głowy

Stan `[N, 64]` idzie na trzy osobne mapy liniowe. Wynik to logity: `figures` o kształcie `[N, 88]`, `noise` i `field` o kształcie `[N]`. Osobne mapy, a nie jeden nienazwany rząd 90 liczb, zostawiają w pliku wag trzy głowy, których wymaga odbiór. Matematycznie jest to ten sam rodzaj przekształcenia.

Drugiego MLP na głowie nie ma. Kolejna nieliniowość byłaby czwartą głębokością. Pomiar skoków dopuścił trzy warstwy przekazu. Mapa liniowa jest najmniejszym sposobem, żeby ze stanu zrobić logit, i sama skoku po grafie nie dodaje. Głowa obecności też jest jedną mapą liniową. Nie jest czwartą warstwą przekazu: nie wysyła wiadomości po krawędzi.

Sigmoidu w `forward` nie ma. Entropia liczy go razem z logarytmem, w postaci stabilnej. Osobny sigmoid przed stratą nasysa logit do zera albo do jedynki i gubi gradient. Sigmoid jest liczony drugi raz dopiero przy puli i przy progu obecności, już bez gradientu.

Kolejność 88 kolumn jest kolejnością `figure_ids` kadru, a ta jest kolejnością katalogu western. Głowa 0 jest pierwszą figurą pliku, nie „najjaśniejszą” i nie celem kadru.

### Głowa obecności

Po trzeciej warstwie, dla każdej z 88 figur, punkty są ustawiane malejąco po logice tej figury. Średnia bierze tyle najwyższych stanów, ile gwiazd figura ma w katalogu, z sufitem pięć. Figura o dwóch gwiazdach uśrednia dwa stany, o trzech trzy, o czterech cztery. Od pięciu gwiazd zostaje średnia pięciu stanów. Gdy punktów na kadrze jest mniej niż ta szerokość, średnia bierze wszystkie. Ta średnia, szerokości 64, idzie na jedną wspólną warstwę `Linear(64, 1)`. Wybór stanów jest dyskretny. Gradient idzie przez wybrane stany i przez tę warstwę, nie przez klucz sortowania. Szerokości siedzą w buforze modelu. Katalog ustawia je przed pierwszą epoką, a plik wag je pamięta. Bez katalogu bufor ma same piątki, więc dotychczasowe wywołanie sieci w testach zostawia dotychczasowe znaczenie. Sigmoid tego logitu jest oceną „tę figurę wolno wpuścić do trójek”. Osiemdziesiąt osiem osobnych map uczyłoby to samo pytanie osiemdziesiąt osiem razy. Bufor nie jest wagą, więc liczba wag zostaje 27 675.

Etykieta jest jedynką według klasy liczebności, liczonej długością listy `stars`. Dwie gwiazdy: jedynka, gdy obie są w pliku punktów. Trzy gwiazdy: jedynka, gdy wszystkie trzy są w pliku. Cztery gwiazdy: jedynka, gdy w pliku są co najmniej trzy. Od pięciu gwiazd: jedynka, gdy w pliku jest co najmniej pięć wierzchołków. Nowej kolumny w pliku weryfikacji do tego nie trzeba: suma kolumny figur już to mówi. Linia `bez_gwiazd: tak` znaczy, że kadr nie ma gwiazd katalogu i wszystkie 88 etykiet obecności są zerami. Brak tej linii znaczy, że kadr jest zwykły. Wartość inna niż `tak` albo `nie` jest błędem odczytu.

## Strata

Dla jednej głowy i jednego węzła składnik jest binarną entropią z logitem x i etykietą y:

- gdy y = 1, składnik to waga dodatnia razy −log sigmoid(x),
- gdy y = 0, składnik to −log(1 − sigmoid(x)).

Waga dodatnia głowy wynosi liczba zer podzielona przez liczbę jedynek. Zera i jedynki liczy się na węzłach kadrów uczących, które mają graf. W PyTorch ten mnożnik nazywa się `pos_weight` i dotyczy tylko członu jedynki. Przy logiecie 0 obie klasy mają człon równy ln 2, więc suma członów jedynki wynosi n1 · (n0/n1) · ln 2 = n0 · ln 2, a suma członów zera wynosi n0 · ln 2. Koszty są w tym samym rzędzie. To jest powód wzoru. Stała 10 takiego rachunku nie daje, bo Sekstant i Orion mają inne częstości.

Głowa bez jedynki daje dzielenie przez zero. Głowa bez zera daje wagę zero: pomyłka na jedynce nic nie kosztuje i sieć może zostać przy samych jedynkach. Oba przypadki kończą się błędem z nazwą głowy. Wagi zastępczej, jedynki albo dziesiątki, kod nie podstawia. Gdy któraś z 88 figur nie ma ani jednej prawdziwej gwiazdy w kadrach uczących, przebieg się kończy. Na wcześniejszym zestawie 16 000 kadrów każda figura zachodnia, która w ogóle wpadała w pole, takie gwiazdy miała. Zestaw tej kopii ma 200 000 kadrów.

Waga jedynki 88 głów figur jest obcinana: `min(n0/n1, 50)`. Sufit 50 stoi w `konfiguracja_treningu.json` i w `wagi.json`, obok stosunku sprzed obcięcia, żeby było widać, że rzadka głowa została ucięta. Szum i gwiazda pola zostają przy surowym `n0/n1`. Sufit ich nie dotyczy.

Liczebności schodzą do float64, potem waga idzie do entropii jako float32, bo w tym typie liczy sieć. Przy samych zerach i jedynkach suma mieści się w całościach. Obie liczebności są zapisywane obok wagi w `wagi.json`, żeby odbiór przeliczył stosunek bez odtwarzania zbioru.

### Jak głowy się dodają

Najpierw, w obrębie wsadu, każda głowa sumuje swoje składniki po węzłach. Potem ta suma dzieli się przez liczbę węzłów wsadu. Na końcu 90 takich średnich się dodaje: 88 figur, szum, gwiazda pola.

Dzielenie przez węzły, a nie przez kadry, jest konieczne dla tożsamości wagi. Waga została policzona na węzłach całego zbioru uczącego. Średnia najpierw wewnątrz kadru, a potem po kadrach, dałaby klatce z trzydziestoma punktami taki sam głos jak klatce z tysiącem. Stosunek n0/n1 przestałby być stosunkiem składników straty.

Dodawanie głów, a nie uśrednianie bloku figur przed dodaniem dwóch głów pomocniczych, jest konieczne z innego powodu. Średnia po 88 figurach, a potem dodanie szumu i gwiazdy pola, dałaby dwóm głowom pomocniczym taki sam głos jak całemu zadaniu. Figury są zadaniem. Po wliczeniu wagi każda głowa ma średnią rzędu jedności, gdy model startuje od logitów bliskich zeru. Suma 90 takich średnich jest rzędu 90 · 2 · (n0/n) · ln 2. Przy rzadkiej jedynce n0/n jest bliskie 1, więc strata węzłowa na starcie jest rzędu 120. To nie jest próg odbioru. Jest skalą, wobec której widać, czy wydruk epoki w ogóle ruszył.

Do tej sumy, już po podzieleniu przez węzły, dochodzą dwa składniki liczone na kadr, nie na węzeł. Inaczej kadr z tysiącem punktów zagłuszyłby je samą liczebnością.

Kara listy w epokach patrzy na stałą długość, inną w każdej klasie. Długość zmierzona po zamrożeniu wag do optymalizatora nie wraca. Figura od pięciu gwiazd patrzy na dwunastkę. Przy co najmniej pięciu prawdziwych wierzchołkach dokłada `softplus(dwunasty logit + 1 − trzeci logit prawdziwych)`. Przy mniej niż dwunastu punktach składnik wynosi zero, a figura nadal wchodzi do średniej. Figura bez ani jednej jedynki dokłada `softplus(trzeci najwyższy logit kolumny)`. Przy mniej niż trzech punktach składnik wynosi zero. Figura z jedną do czterech jedynek do tych dwóch kar nie wchodzi.

Figura o dwóch gwiazdach i obu w pliku dokłada `softplus`, gdy drugi prawdziwy logit nie wystaje nad czwarty logit kolumny o zapas 1. Zero jedynek: kara drugiego najwyższego logitu. Jedna jedynka nie wchodzi do żadnej z tych kar. Figura o trzech gwiazdach i wszystkich trzech w pliku chce, żeby trzeci prawdziwy wystawał nad piąty logit. Zero jedynek: kara trzeciego logitu. Jedna albo dwie jedynki nie wchodzą. Figura o czterech gwiazdach i co najmniej trzech w pliku chce, żeby trzeci prawdziwy wystawał nad szósty logit. Zero jedynek: kara trzeciego logitu. Jedna albo dwie jedynki nie wchodzą.

Każda klasa jest uśredniana osobno po figurach, które do niej weszły, osobno dla figur obecnych i osobno dla nieobecnych, i te średnie się dodają. Jedna figura o dwóch gwiazdach nie rozpuszcza się w średniej z Oriona. Przy zbyt małej liczbie punktów składnik wynosi zero, a figura i tak wchodzi do średniej swojej klasy. Potem całość uśrednia się po kadrach wsadu.

Entropia obecności jest binarną entropią jednego logitu na figurę. Średnia idzie po 88 figurach i po kadrach wsadu. Waga jedynki jest liczona osobno w każdej z czterech klas, jako zera podzielone przez jedynki tej klasy. Sufit 50 jej nie dotyczy i waga węzłowa jej nie mnoży. Cztery wagi i ich liczebności są w `wagi.json`. Gdy na małym teście żadna klasa nie ma obu stron, waga obecności zostaje pusta i entropia liczy się z wagą 1. Pełny przebieg takiego braku nie puszcza: `train` odmawia startu, gdy którejś klasie na kadrach uczących brakuje zera albo jedynki.

Test `test_zero_logits_match_the_weighted_binary_entropy` zeruje sieć, więc każdy logit jest zerem, i sprawdza konkretny rachunek. Dwa węzły: wierzchołek pierwszej figury oraz szum. Waga pierwszej głowy wynosi 3, pozostałe wagi węzłowe wynoszą 1. Suma średnich węzłowych wynosi 91 ln 2. Obecność na tym kadrze ma same zera i logit zero, więc dokłada jeszcze ln 2. Kary listy nie ma, bo punktów jest mniej niż trzy. Razem 92 ln 2.

Kadr progu, kadr wyboru epoki i kadr z odmową funkcja wagi odrzuca, zamiast je cicho pomijać. Ciche pominięcie zmieniłoby mianownik w sposób niewidoczny w wywołaniu. Lista ma przyjść z `training_frames`.

## Podział kadrów

Zdanie w `konfiguracja_uczenia.json` mówi o trzech rolach numeru. Kod tego zdania nie parsuje. Reguły są funkcjami w `podzial.py`, na numerze z rdzenia nazwy. `0010.txt` to numer 10. Test sprawdza, że zdanie nadal zawiera dziesiątkę i zwrot „resztę 1”. Gdyby pętla czytała polski opis, zmiana jednego słowa zmieniłaby podział bez zmiany architektury. Gdyby kod ciął co dziesiąty kadr, a plik już o tym nie mówił, `require_training_set` odmawia startu.

- Numer podzielny przez 10 mierzy próg obecności i długość listy. Do Adama nie wchodzi.
- Reszta 1, czyli 1, 11, 21 i tak dalej, służy do wyboru epoki. Do Adama też nie wchodzi.
- Pozostałe numery uczą wagi.

Numer 0 nie jest kadrem. Generator liczy od 1. Funkcja podnosi błąd, zamiast wrzucać zero do którejś roli.

Te trzy zbiory się nie mieszają. Wybór epoki na kadrach progu zużyłby tę samą próbkę dwa razy. Próg na kadrach, które uczyły wagi, też. Wydruk straty na kadrach uczących pokazuje, czy przebieg jest skończony i czy strata spadła. Nie jest kryterium zapisu. Ostatnia epoka zostaje tylko wtedy, gdy reguła krótkich odzysków i dwóch procentów ją wskaże.

Zbiór odbioru do tego podziału nie wchodzi. Reguła tnie numery wewnątrz zestawu uczącego. Pięćset kadrów ziarna 1 jest odrzucane wcześniej, po ścieżce i po ziarnie, a nie przepuszczane i potem cięte co dziesiąty.

## Pętla

`train` robi po kolei:

1. Czyta `konfiguracja_treningu.json`. Ścieżki względne liczą się od korzenia repozytorium, nie od katalogu, z którego odpalono polecenie.
2. Sprawdza urządzenie. Domyślnie `cpu`. Gdy plik mówi `cuda`, a instalacja PyTorcha karty nie widzi, przebieg odpada. Ciche zejście na procesor zapisałoby w opisie inne urządzenie, niż policzyło wagi.
3. Wczytuje konfigurację generatora jego własnym loaderem. Budżet szumu i geometria kadru muszą równać się stałym `frame.py`. Rola musi być `uczenie`. Ziarno nie może być 1. Katalog wyjścia nie może być `wyniki`.
4. Czyta pomiar skoków i wymaga formatu `pomiar_skokow 1`, katalogu `figury_western.json`, 500 kadrów, ziarna 1, mediany nie większej niż 3, trzech warstw, stanu 64, sumy i `skrocenie_grafu` równego false.
5. Wymaga istniejącego katalogu `kadry` i manifestu, którego liczba kadrów i ziarno równają się konfiguracji generatora. Brak katalogu nie uruchamia generatora.
6. Buduje graf każdego kadru raz i zapisuje go jako osobny plik w `wyniki/grafy`, obok indeksu z ziarnem, liczbą kadrów i skrótem kolejności 88 figur. Przy 200 000 kadrach trzymanie wszystkich grafów w pamięci przez 50 epok nie mieści się na maszynie, na której poszedł ten przebieg. Gdy indeks zgadza się z manifestem, istniejący plik nie jest liczony drugi raz. Zbiór numerów musi być dokładnie od 1 do liczby kadrów, a ziarno w każdym pliku musi być ziarnem manifestu. Mieszanka dwóch przebiegów generatora w jednym katalogu uczyłaby wag na niebie, którego manifest nie opisuje. Epoka czyta z dysku tylko kadry uczące, grupami po 8. Po epoce czyta tylko kadry wyboru epoki, żeby policzyć procenty. Mały test kilku kadrów nadal może trzymać grafy w pamięci. Wzór straty jest w obu drogach ten sam.
7. Dzieli numery na trzy role. Z kadrów uczących liczy wagi klas, z sufitem 50 na głowach figur, oraz cztery wagi etykiety obecności. Gdy po podziale brakuje kadru uczącego z grafem, kadru wyboru epoki albo kadru progu, przebieg odpada. Gdy którejś klasie obecności brakuje zera albo jedynki, też odpada.
8. Losuje wagi początkowe ziarnem `ziarno` z pliku treningu. To ziarno nie jest ziarnem generatora. Generator tej kopii ma ziarno 3 i 200 000 kadrów. Ziarno 2 zostaje przy wcześniejszych 20 000 kadrach w `serwisy/naprawa`. Przebieg ma własne ziarno 0. Dotyczy tylko startu sieci i kolejności kadrów w epoce, nie nieba.
9. Przez `epoki` powtórzeń woła Adama. Domyślnie 50 epok, grupa 8 kadrów, krok 0,001. Kadry uczące są czytane z plików grafów takimi grupami. Po każdej epoce zapisuje osobny plik `wyniki/epoki/epoka_XXX.pt` oraz JSON z procentami na kadrach, których numer po dzieleniu przez 10 daje resztę 1. Jedno wystąpienie jest jedną figurą na jednym kadrze. Figura od pięciu gwiazd jest odzyskana, gdy plik ma co najmniej pięć jej prawdziwych gwiazd i co najmniej trzy z nich weszły do listy dwunastu najwyższych odpowiedzi. Krótka figura jest mierzona na liście o długości n+2, gdzie n jest liczbą jej gwiazd w katalogu: obie gwiazdy przy figurze o dwóch, wszystkie trzy przy figurze o trzech, co najmniej trzy przy figurze o czterech. Drugi procent jest udziałem wystąpień figur od trzech gwiazd wzwyż, których na kadrze nie ma ani jednej prawdziwej gwiazdy, a mimo to co najmniej trzy punkty dostały odpowiedź na tę figurę równą 0,5 albo wyższą. Figura o dwóch gwiazdach do tego udziału nie wchodzi, bo dwa punkty nie są trójką. Jej osobna liczba to dwa punkty o odpowiedzi co najmniej 0,5 przy zerze prawdziwych gwiazd. Odpowiedź 0,5 nie jest progiem rysowania.
10. Wybiera epokę. Najpierw zostawia epoki, w których odzysk figur o dwóch, trzech i czterech gwiazdach jest naraz nie gorszy niż 0,90. Gdy żadna taka nie ma, rachunek idzie po wszystkich epokach, a opis mówi, który z tych trzech odzysków nie doszedł do 0,90. Na zostawionym zbiorze działa reguła dwóch procentów. Zostają epoki, których drugi procent jest nie większy niż 0,10, i spośród nich bierze się najwyższy odzysk figur od pięciu gwiazd. Gdy w tym zbiorze drugi procent nigdzie nie schodzi do 0,10, bierze się najniższy drugi procent wśród epok o odzysku figur od pięciu gwiazd nie gorszym niż 0,90. Gdy i takich nie ma, zostaje epoka o najwyższym takim odzysku. Przy remisie odzysku zostaje wcześniejsza epoka. Ostatnia epoka wygrywa tylko wtedy, gdy ten rachunek na nią wskaże.
11. Na wagach wybranej epoki, bez dalszego treningu, na kadrach podzielnych przez 10 mierzy długości list, a potem cztery progi obecności. Końcowe `wagi.pt` i `wagi.json` są kopią tej epoki z dopisanymi progami, długościami i procentami. Przerwany przebieg zostawia ostatnią skończoną epokę w katalogu `epoki`, nie pół kroku.

### Optymalizator

Adam, krok z pliku, wygaszanie wag równe zero. Procedura optymalizatora nie nazywa. Adam jest tu dlatego, że wagi klas różnią się między głowami o rzędy wielkości. Jeden wspólny krok stochastycznego spadku musiałby być jednocześnie mały dla częstej głowy i duży dla rzadkiej. Adam skaluje krok osobno na parametr. Wygaszanie jest zapisane jako zero, a nie pominięte jako domyślne ustawienie biblioteki. Wygaszanie ściąga logity do zera, a same zera są pomyłką, przed którą istnieje waga klas.

Wsad jest grupą całych kadrów. Zlepienie węzłów z różnych zdjęć w jeden graf dodałoby krawędzie między niebami albo wymusiło sztuczne dopełnienie. Każdy kadr idzie własnym przekazem. Składniki entropii z kadrów wsadu sumują się i dzielą przez liczbę węzłów wsadu. Jeden taki iloraz jest jednym krokiem Adama.

Kolejność kadrów w epoce losuje biblioteka standardowa, ziarnem `ziarno + numer epoki`, licząc epoki od 1. Ciąg PyTorcha i ciąg kolejności są rozdzielone. Dopisanie komunikatu albo zmiana kolejności operacji na tensorach nie przestawia kadrów, a przestawienie kadrów nie zmienia wag startowych.

Strata nieskończona albo NaN zatrzymuje przebieg przed krokiem. Krok na nieliczbie zapisałby wagi, których nie da się już użyć.

Wydruk epoki jest sumą dwóch średnich. Część węzłowa dzieli się przez wszystkie węzły epoki, nie przez liczbę wsadów. Kara listy i entropia obecności dzielą się przez liczbę kadrów. Podział na wsady zmienia chwile kroków Adama. Nie zmienia liczby w wydruku, bo każdy wsad dokłada sumę składników węzłowych i sumę składników kadrowych.

### CPU

Domyślne urządzenie to CPU. 27 675 wag nie wypełnia karty graficznej. Przenoszenie kadrów o kilkuset węzłach między pamięciami dodaje kopiowanie, a nie przyspiesza mnożenia, które i tak jest małe. Plik może powiedzieć `cuda`, gdy instalacja kartę widzi. Domyślny plik mówi `cpu`.

## Pula, długość listy i próg obecności

Dla każdej figury osobno bierze się węzły o najwyższym sigmoidzie tej figury i ucina listę na długości tej figury. Kolejność na liście jest malejąca. Przy równych sigmoidach wygrywa mniejszy indeks węzła, bo kolejność pliku jest jedyną stabilną kolejnością, której nie ma w wartości sigmoidu. `argsort(..., stable=True)` tę kolejność zachowuje. Osobnej podłogi na sigmoidzie punktu nie ma. Punkt zostaje w zbiorze weryfikacji także wtedy, gdy do listy nie wchodzi.

Głowa szumu i głowa gwiazdy pola nie są argumentem `triple_pool`. Jasna gwiazda potrafi dostać wysoki szum i wysoką figurę naraz. Wycięcie jej z listy skasowałoby wierzchołek, którego pula miała bronić. Test sprawdza, że nazwy `noise` i `field` nie występują wśród zmiennych tej funkcji, i że węzeł z najwyższym sigmoidem figury zostaje pierwszy na liście.

### Lista każdej figury

Każda z 88 figur dostaje listę. W katalogu western jest 8 figur o dwóch gwiazdach, 14 o trzech i 8 o czterech. Sekstant ma dwie. Głowy i szerokość 88 zostają. Ta lista nie liczy obrotu. Rysunek na zdjęciu jest w sekcji 5 `model_architecture.md`: figura wchodzi na nakładkę, gdy co najmniej połowa jej wierzchołków w prostokącie siedzi na detekcji. Próg pięciu gwiazd jest poprzednią procedurą, w `model_architecture_obsoleted.md`. Solvera ten katalog nie implementuje.

### Długość po zamrożeniu

Na zamrożonych wagach, bez dalszego treningu i bez bramki obecności, na kadrach podzielnych przez 10 mierzony jest odzysk dla długości 12, 16, 20 i 24. Ta tabela dotyczy tylko figur od pięciu gwiazd. Dla każdej długości w `wagi.json` lądują: odzysk trzech wierzchołków na wszystkich parach z co najmniej pięcioma gwiazdami, ten sam odzysk osobno dla Wilka (`CON western Lup`, 12 gwiazd), Strzelca (`Sgr`, 21) i Oriona (`Ori`, 19), recall wszystkich wierzchołków oraz liczba trójek na kadr. Z dwunastu punktów jest 220 trójek, z dwudziestu czterech 2024. Czwarta warstwa nie dochodzi.

Osobno każda z 88 figur dostaje własną długość. `n` jest długością listy `stars`.

- Dwie, trzy albo cztery gwiazdy: kandydaci to `n+2`, `n+4`, `n+6` i `n+8`, obcięci do przedziału od 3 do 24. Dwunastki z urzędu nie dostają. Odzysk, który decyduje o wydłużeniu, to obie gwiazdy w liście na kadrach, gdzie obie są w pliku, wszystkie trzy przy trzech gwiazdach, albo co najmniej trzy trafienia na kadrach z co najmniej trzema w pliku przy czterech gwiazdach.
- Pięć i więcej gwiazd: kandydaci to `n+2`, `n+4`, `n+6`, `n+8` oraz 12, 16, 20, 24, obcięci do przedziału od 3 do 24. Erydan ma 28 gwiazd, więc `n+2` wypada poza 24 i sufitem zostaje 24. Odzysk jest odzyskiem trzech wierzchołków.

Start jest od najkrótszego kandydata. Kolejny dłuższy wchodzi tylko wtedy, gdy odzysk tej figury rośnie o co najmniej jeden punkt procentowy. Pierwszy brak wzrostu kończy marsz. Figura o pięciu gwiazdach startuje więc od siedmiu miejsc, figura o dwóch od czterech. Gdy na kadrach progu nie ma pary, na której ten odzysk da się policzyć, zostaje najkrótszy kandydat.

Ta długość jest potem używana w puli razem z progiem obecności tej figury. Kara listy w epokach nadal patrzy na stałą długość epoki, dwunastkę albo n+2.

### Próg obecności

Progi, już na zamrożonych wagach i po wyborze długości, są szukane na tych samych kadrach podzielnych przez 10. Każda z czterech klas dostaje własny próg z tej samej siatki, od 0,99 do 0,01 co 0,01. Zostaje najwyższy, przy którym odzysk tej klasy spada o co najwyżej jeden punkt procentowy wobec listy bez progu. Odzysk klasy dwóch gwiazd to obie gwiazdy w liście. Odzysk trzech to wszystkie trzy. Odzysk czterech to co najmniej trzy trafienia na kadrach z co najmniej trzema w pliku. Odzysk od pięciu gwiazd to trzy wierzchołki na parach z co najmniej pięcioma w pliku. Remis rozstrzyga niższy udział figur tej klasy bez ani jednej jedynki, które mimo to złożyły parę, gdy klasa ma dwie gwiazdy i lista ma co najmniej dwa punkty, albo trójkę w pozostałych klasach. Liczba 0,10 z przebiegu od pięciu gwiazd nie jest progiem żadnej klasy tego przebiegu.

Długość dodatnia i sigmoid obecności poniżej progu tej figury dają pustą listę. Gdy któraś klasa nie utrzyma odzysku, jej próg zostaje pusty, wagi zostają zapisane, a kod wyjścia jest 2. Kod 0 jest wtedy, gdy próg dostały wszystkie cztery klasy.

Sigmoid 0,5 zostaje wyłącznie linijką porównawczą między epokami. Nie jest progiem rysowania i nie jest progiem obecności.

Kadr z odmową grafu nie jest dowodem. Sieć na nim nie liczy sigmoidu. Zera wstawione na takiej pozycji, żeby lista sigmoidów była równoliczna z kadrami, są pomijane.

## Zapis wag

`wagi.pt` jest słownikiem z formatem `model_b_wagi 3`, ze `state_dict` na CPU i z opisem. Wersja 3 niesie cztery wagi obecności, cztery progi i długości także krótkich figur. Ładowanie formatu 2 odmawia. Plik z wersji 1, ten z archiwum kratki, do tej sieci nie pasuje. `wagi.json` jest tym samym opisem bez tensorów, UTF-8, z polskimi znakami. Sam JSON nie wystarcza, żeby policzyć sigmoid. Jest po to, żeby odbiór sprawdził stosunek zer do jedynek, sufit, medianę pomiaru, wybraną epokę, długości list i decyzje progów bez wczytywania stanu sieci.

Opis zawiera: numer wybranej epoki i jej stratę, odzysk figur od pięciu gwiazd, drugi procent, trzy odzyski krótkich klas, udział fałszywej pary, zdanie wyboru i informację, czy budżet krótkich figur wyszedł, ścieżkę i medianę pomiaru, 88 identyfikatorów w kolejności głów, wagę dodatnią każdej głowy, stosunek sprzed sufitu, liczebności zer i jedynek, cztery wagi etykiety obecności z liczebnościami, rolę, liczbę kadrów, ziarno i katalog generatora, krok, wsad, ziarno przebiegu, urządzenie, wygaszanie równe zero, tabelę długości 12/16/20/24, długość listy każdej figury oraz próby czterech progów. Zanim próg zostanie policzony, `prog_obecnosci.wybrany` jest pusty.

Każda epoka ma też własną parę `wyniki/epoki/epoka_XXX.pt` i `.json`. Końcowy plik jest kopią wybranej epoki z dopisanymi polami, niekoniecznie kopią epoki ostatniej.

`load_checkpoint` sprawdza format, wczytuje stan do nowego `ModelB` i zostawia sieć w trybie ewaluacji. Niezgodny kształt głowy jest błędem: to byłby inny model. `weights_only` jest wyłączone, bo plik niesie listy identyfikatorów, nie sam tensor. Funkcja jest dla pliku wyprodukowanego przez tę pętlę.

## Liczby ze starszych przebiegów

Liczby od tego miejsca do nagłówka konfiguracji nie opisują wag leżących w tym katalogu. To jest pomiar poprzedniego rozwiązania na 16 000 kadrach bez beczki soczewki. Pliki tamtego przebiegu leżą poza tą kopią. Przebieg 30 epok i 20 000 kadrów z beczką jest przebiegiem `serwisy/naprawa` i jest streszczony niżej, w sekcji poprzedniej kopii. Przebieg tej kopii, 50 epok i 200 000 kadrów ziarna 3, jest na końcu dokumentu. Starych wag się nie wczytuje.

Słowo „wystąpienie” w tych procentach znaczy jedną figurę na jednym kadrze, która ma dość prawdziwych gwiazd w pliku, żeby pytać, czy lista je złapała. W starszych notatkach to samo liczenie bywa nazwane „parą”, także przy figurze o pięciu i więcej gwiazdach. „Drugi procent” jest udziałem figur od trzech gwiazd wzwyż, których na kadrze nie ma, a mimo to co najmniej trzy punkty dostały odpowiedź na tę figurę równą 0,5 albo wyższą. Odpowiedź jest wartością funkcji logistycznej, od 0 do 1. Próg 0,5 służy tylko do porównania epok. Progiem rysowania jest liczba dobrana później, osobno dla każdej grupy liczebności. „Budżet krótkich figur” znaczy, że odzysk figur o dwóch, trzech i czterech gwiazdach ma być naraz nie gorszy niż 0,90. „Budżet 10” znaczy, że drugi procent ma być nie większy niż 0,10.

Przebieg na 16 000 kadrach szedł na procesorze, 30 epok, ziarno 2, bez beczki.

Budżet krótkich figur nie wyszedł: żadna epoka nie trzyma odzysku od 0,90 dla figur o dwóch gwiazdach ani dla trzech gwiazd. Najwyższy odzysk dwóch gwiazd to 0,8615 w epoce 25, najwyższy odzysk trzech gwiazd to 0,8507 w epoce 24. Odzysk czterech gwiazd doszedł do 0,9427 w epoce 25. Została reguła dwóch procentów. Budżet 10 też nie wyszedł. Żadna z 30 epok nie zeszła z drugim procentem do 0,10. Została epoka 28, bo jej odzysk figur od pięciu gwiazd 0,9857 (2 887 z 2 929 wystąpień) jest nie gorszy niż 0,90, a drugi procent 0,1101 (13 212 z 120 054) jest najniższy w tej grupie. Strata tej epoki wynosi 6,125.

Na tej epoce odzysk dwóch gwiazd wynosi 0,8589 (341 z 397), odzysk trzech gwiazd 0,8478 (585 z 690), odzysk czterech gwiazd 0,9368 (474 z 506). Udział nieobecnych figur o dwóch gwiazdach, które złożyły dwa punkty o odpowiedzi co najmniej 0,5, wynosi 0,0027 (33 z 12 237). Ta liczba jest osobnym udziałem w opisie epoki.

Progi obecności:

- dwie gwiazdy: 0,01. Odzysk spada z 0,9515 bez progu do 0,9439, czyli o 0,0077. Udział nieobecnych ze złożoną parą wynosi 0,6407.
- trzy gwiazdy: 0,08. Odzysk spada z 0,9496 do 0,9407, czyli o 0,0089. Udział nieobecnych ze złożoną trójką wynosi 0,4596.
- cztery gwiazdy: 0,06. Odzysk spada z 0,9733 do 0,9657, czyli o 0,0076. Udział nieobecnych ze złożoną trójką wynosi 0,5425.
- pięć i więcej: 0,14. Odzysk spada z 0,9876 do 0,9781, czyli o 0,0096. Udział nieobecnych ze złożoną trójką wynosi 0,4510.

Wyższy próg z siatki w każdej klasie już nie utrzymał odzysku w granicy jednego punktu procentowego. Wagi etykiety obecności wynoszą 32,01 przy dwóch gwiazdach (3102 jedynek i 99298 zer), 31,75 przy trzech, 22,86 przy czterech i 31,37 przy pięciu i więcej. Sufit 50 ich nie uciął.

Tabela długości 12, 16, 20 i 24, na kadrach podzielnych przez 10, na figurach od pięciu gwiazd, jeszcze bez progu obecności:

| długość | odzysk trzech | Wilk | Strzelec | Orion | recall wierzchołków | trójki na kadr | trójki z listy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | 0,9855 | 0,9559 | 0,9889 | 1,0000 | 0,7664 | 12068,5 | 220 |
| 16 | 0,9901 | 0,9706 | 0,9889 | 1,0000 | 0,8381 | 30129,4 | 560 |
| 20 | 0,9936 | 0,9853 | 1,0000 | 1,0000 | 0,8834 | 60147,0 | 1140 |
| 24 | 0,9950 | 0,9853 | 1,0000 | 1,0000 | 0,9128 | 104854,3 | 2024 |

Długość listy każdej figury.

| figura | gwiazdy w katalogu | długość listy |
| --- | --- | --- |
| And | 6 | 8 |
| Ant | 2 | 10 |
| Aps | 3 | 9 |
| Aql | 9 | 11 |
| Aqr | 15 | 12 |
| Ara | 7 | 9 |
| Ari | 4 | 8 |
| Aur | 6 | 8 |
| Boo | 9 | 11 |
| CMa | 15 | 16 |
| CMi | 2 | 4 |
| CVn | 2 | 6 |
| Cae | 3 | 11 |
| Cam | 5 | 7 |
| Cap | 9 | 13 |
| Car | 15 | 16 |
| Cas | 5 | 7 |
| Cen | 17 | 12 |
| Cep | 5 | 7 |
| Cet | 19 | 20 |
| Cha | 3 | 11 |
| Cir | 3 | 7 |
| Cnc | 6 | 8 |
| Col | 7 | 9 |
| Com | 3 | 7 |
| CrA | 10 | 12 |
| CrB | 7 | 9 |
| Crt | 8 | 10 |
| Cru | 4 | 6 |
| Crv | 6 | 8 |
| Cyg | 10 | 12 |
| Del | 5 | 7 |
| Dor | 5 | 7 |
| Dra | 15 | 12 |
| Equ | 4 | 12 |
| Eri | 28 | 16 |
| For | 2 | 4 |
| Gem | 17 | 12 |
| Gru | 9 | 11 |
| Her | 19 | 12 |
| Hor | 3 | 11 |
| Hya | 18 | 12 |
| Hyi | 5 | 7 |
| Ind | 3 | 9 |
| LMi | 4 | 6 |
| Lac | 6 | 8 |
| Leo | 9 | 11 |
| Lep | 13 | 12 |
| Lib | 5 | 7 |
| Lup | 12 | 14 |
| Lyn | 8 | 10 |
| Lyr | 5 | 7 |
| Men | 2 | 10 |
| Mic | 3 | 9 |
| Mon | 7 | 9 |
| Mus | 4 | 10 |
| Nor | 4 | 12 |
| Oct | 3 | 11 |
| Oph | 7 | 9 |
| Ori | 19 | 12 |
| Pav | 11 | 12 |
| Peg | 14 | 16 |
| Per | 11 | 12 |
| Phe | 8 | 10 |
| Pic | 3 | 11 |
| PsA | 7 | 12 |
| Psc | 18 | 12 |
| Pup | 7 | 9 |
| Pyx | 3 | 9 |
| Ret | 4 | 8 |
| Scl | 3 | 9 |
| Sco | 13 | 12 |
| Sct | 5 | 7 |
| Ser | 12 | 12 |
| Sex | 2 | 6 |
| Sge | 5 | 7 |
| Sgr | 21 | 12 |
| Tau | 12 | 14 |
| Tel | 2 | 6 |
| Tra | 3 | 9 |
| Tri | 3 | 5 |
| Tuc | 4 | 12 |
| UMa | 18 | 12 |
| UMi | 7 | 9 |
| Vel | 10 | 12 |
| Vir | 12 | 12 |
| Vol | 6 | 8 |
| Vul | 2 | 4 |

## Konfiguracja przebiegu

`konfiguracja_treningu.json`:

- `format` równy `model_b_trening 1`,
- `konfiguracja_generatora` wskazuje `konfiguracja_uczenia.json`,
- `pomiar_skokow` wskazuje zapis mediany,
- `epoki` równe 50,
- `rozmiar_wsadu` równy 8,
- `krok_uczenia` równy 0,001,
- `ziarno` równe 0, czyli ziarno wag początkowych i, po dodaniu numeru epoki, ziarno kolejności kadrów,
- `urzadzenie` równe `cpu`,
- `katalog_wyjscia` równy `modul_ml/model_b_trening/wyniki`,
- `sufit_wagi_jedynki` równy 50. Brak tego pola znaczy ten sam sufit. Liczba ma być dodatnia.

50, 8 i 0,001 nie wynikają z pomiaru. Są długością przebiegu, wielkością grupy kadrów i krokiem Adama, zapisanymi obok wag, żeby dało się je powtórzyć. Zmiana którejkolwiek z nich nie zmienia liczby warstw ani wzoru wagi. Nie jest też obietnicą, że po 50 epokach recall trzech wierzchołków już wychodzi. To sprawdza próg obecności po wyborze epoki, a 80% i 95% sprawdzają się później, na zbiorze odbioru, poza tym katalogiem.

## Uruchomienie

Z katalogu `modul_ml/model_b_trening`, po zainstalowaniu zależności z `requirements.txt` (PyTorch, NumPy, SciPy, pytest):

```text
python uruchom.py
python uruchom.py --config konfiguracja_treningu.json
```

`uruchom.py` dopisuje do ścieżki importu trzy katalogi `src`: ten, triangulacji i generatora. Bez tego Python nie znajdzie pakietów, gdy polecenie jest odpalone spoza nich.

Najpierw musi istnieć zestaw uczący. Z katalogu generatora:

```text
python uruchom.py --config konfiguracja_uczenia.json
```

To jest osobne, długie uruchomienie. Ten katalog go nie zastępuje. Zbiór 500 kadrów ziarna 1 leży w `serwisy/naprawa/generator_syntetyczny/wyniki` i ta kopia go nie trzyma. Konfiguracja uczenia pisze do `wyniki_uczenie`. Katalog `wyniki` przy tym generatorze jest zakazany jako wejście treningu, razem z ziarnem 1, żeby odbiór nie wszedł do wag.

Kody wyjścia:

- 0: wagi zapisane, każda z czterech klas dostała próg obecności, na stdout są epoka, cztery progi i ścieżki,
- 2: wagi zapisane, co najmniej jedna klasa nie utrzymała odzysku w granicy jednego punktu, powód na stderr,
- 1: odmowa startu albo błąd danych. Zbiór odbioru, ziarno 1, brak pomiaru, mediana powyżej 3, brak kadrów, zła etykieta, brak obu stron w którejś klasie obecności, nieskończona strata.

## Testy

Z katalogu `modul_ml/model_b_trening`: `python -m pytest`.

Trzymają między innymi:

- 27 675 wag, szerokości 6, 68 i 64, głowę obecności `Linear(64, 1)`, średnią dwóch stanów przy figurze o dwóch gwiazdach, reziduum dopiero od drugiej warstwy, sumę dwóch wiadomości równą 2,
- brak argumentu HIP w `forward` i kształt obecności `[88]`,
- sklejenie kwadratu czterech punktów: dwie figury na jednym wierzchołku, szum, gwiazda pola, cel kadru bez jedynki, wartownik −1, brak atrybutu HIP,
- odrzucenie przesuniętego x, przestawionej osi figur i szumu z listą figur,
- jeden punkt zostaje z odmową `za_malo_punktow` i wypada z listy wag,
- kadr `0001` zbioru odbioru, jeśli leży na dysku, da się skleić, a test pętli na nim nie woła,
- surowy stosunek 89 obcięty do 50 na głowach figur, szum i gwiazda pola zostają przy 89, odmowa głowy bez jedynki, odmowa kadru 10 i kadru 1 podanych wprost do licznika wag,
- entropia wyzerowanej sieci równa 92 ln 2 na opisanym wyżej przykładzie dwóch węzłów,
- kara listy schodzi prawie do zera, gdy trzeci prawdziwy logit wystaje nad dwunasty, i rośnie, gdy nie wystaje,
- kara pary patrzy na drugi prawdziwy logit i na czwarty logit kolumny, a nieobecna para na drugi logit,
- wagi obecności klas 2, 3, 4 oraz 5 i więcej liczą się osobno,
- pula ucina się na zamówionej długości, długość zero zostawia pustą listę, a sigmoid obecności pod progiem tej figury też,
- marsz długości staje na pierwszym braku wzrostu o jeden punkt procentowy,
- krótka figura startuje od n+2 i nie dostaje stałej dwunastki, dopóki ta długość nie wypadnie z ciągu n+2,
- 220 trójek z dwunastu punktów i 2024 z dwudziestu czterech,
- katalog ma osiem figur o dwóch gwiazdach, czternaście o trzech i osiem o czterech, Sekstant dwie, Erydan 28,
- wybór epoki: w budżecie 10 wyższy odzysk, przy braku budżetu 10 najniższy drugi procent wśród odzysku od 90, a przy braku obu budżetów najwyższy odzysk,
- gdy żaden raport nie trzyma odzysku krótkich klas, zostaje reguła dwóch procentów i zdanie o budżecie, który nie wyszedł,
- próg obecności jest najwyższy, który trzyma odzysk,
- konfiguracja odbioru i ziarno 1 są odmową, mediana 4 nie pogłębia sieci, nazwa `Constellation Datasest` kończy odczyt,
- krok epoki zmienia obciążenie głowy figur, kadr 10 w epoce jest błędem, plik wag wczytuje się z powrotem, niesie format `model_b_wagi 3` i medianę 2.

Testy nie uczą zestawu 200 000 kadrów i nie liczą metryki 80% ani 95%.

## Przebieg poprzedniej kopii, 20 000 kadrów

Te liczby opisują `serwisy/naprawa`, nie ten katalog. CPU, 30 epok, 20 000 kadrów ziarna 2, z beczką na 80% kadrów i szumem wielkości 0,3. Graf ma co najwyżej 80 najjaśniejszych punktów. Starych wag nie wczytano. Pliki zostały w `serwisy/naprawa/model_b_trening/wyniki/wagi.pt` i w `epoka_030.pt`. Ten katalog ich nie kopiuje.

Słowa „wystąpienie”, „drugi procent”, „budżet krótkich figur” i „budżet 10” znaczą tu to samo co w sekcji starszych przebiegów. Kadry wyboru epoki tego przebiegu to 2 000 plików, numery 1, 11, 21 i dalej w zbiorze 20 000. W przebiegu na 200 000 kadrów kadrów wyboru jest 20 000. To inne niebo i inny mianownik. Procenty obu przebiegów opisują własne zbiory.

Budżet krótkich figur nie wyszedł: żadna epoka nie trzyma odzysku od 0,90 dla figur o dwóch, trzech ani czterech gwiazdach. Budżet 10 też nie wyszedł: drugi procent nie zszedł do 0,10. Została epoka 30, bo przy braku obu budżetów wygrywa najwyższy odzysk figur od pięciu gwiazd. Ten odzysk wynosi 0,8954 (2 577 z 2 878). Drugi procent tej epoki wynosi 0,2104 (31 678 z 150 572). Strata wynosi 24,76. To jest odzysk na kadrach wyboru epoki. Metryk 80% i 95% na 500 kadrach ziarna 1 ten przebieg nie liczył.

Na tej epoce odzysk dwóch gwiazd wynosi 0,4359 (119 z 273), odzysk trzech gwiazd 0,2944 (136 z 462), odzysk czterech gwiazd 0,5918 (287 z 485). Udział nieobecnych figur o dwóch gwiazdach, które złożyły dwa punkty o odpowiedzi co najmniej 0,5, wynosi 0,0134 (207 z 15 475).

Progi obecności, najwyższe, które utrzymały odzysk w granicy jednego punktu procentowego:

- dwie gwiazdy: 0,10. Odzysk spada z 0,6360 bez progu do 0,6287, czyli o 0,0074. Udział figur nieobecnych, które przy tym progu złożyły dwa punkty listy, wynosi 0,6266.
- trzy gwiazdy: 0,10. Odzysk spada z 0,5630 do 0,5543, czyli o 0,0087. Udział nieobecnych ze złożoną trójką wynosi 0,6674.
- cztery gwiazdy: 0,13. Odzysk spada z 0,7667 do 0,7586, czyli o 0,0081. Udział nieobecnych ze złożoną trójką wynosi 0,6657.
- pięć i więcej: 0,14. Odzysk spada z 0,9481 do 0,9383, czyli o 0,0098. Udział nieobecnych ze złożoną trójką wynosi 0,6661.

## Przebieg tej kopii, 200 000 kadrów

Te liczby opisują plik `modul_ml/model_b_trening/wyniki/wagi.pt`. Trening szedł na procesorze, 50 epok, 200 000 kadrów ziarna 3, z beczką na 80% kadrów i szumem jasności o odchyleniu 0,3. Graf ma co najwyżej 80 najjaśniejszych punktów. Sieć wystartowała od losowych wag, z 27 675 liczbami do nauczenia. Wag z `serwisy/naprawa` nie wczytano. Każdy graf został zapisany raz w `model_b_trening/wyniki/grafy`, a epoka czytała grupy kadrów z dysku. Końcowy plik jest kopią epoki 9. Ma format `model_b_wagi 3` i niesie progi oraz długości list. Rozpoznawanie w tej kopii czyta właśnie ten plik.

Waga klas, czyli to, jak mocno kara za pudło rzadkiej figury przewyższa karę za pudło częstej, policzyła 159 998 kadrów. Numerów uczących, czyli reszt od 2 do 9 przy dzieleniu przez 10, jest 160 000. Dwa dostały odmowę triangulacji i do wagi nie weszły, bo bez odcinków sieć nie ma czego liczyć.

Żadna z 50 epok nie doszła naraz do odzysku 0,90 dla figur o dwóch, trzech i czterech gwiazdach. Udział figur nieobecnych, które złożyły trójkę przy odpowiedzi co najmniej 0,5, też nie zszedł do 0,10. Odzysk figur od pięciu gwiazd przeszedł 0,90 już w epoce 3. W tej grupie najniższy udział fałszywych trójek ma epoka 9, więc ona została zapisana.

Na jej 20 000 kadrach wyboru, czyli na numerach 1, 11, 21 i dalej:

- figury od pięciu gwiazd: odzysk 0,9178, czyli 27 211 z 29 648 wystąpień, w których plik miał co najmniej pięć prawdziwych gwiazd i co najmniej trzy weszły do listy dwunastu najwyższych odpowiedzi,
- figury nieobecne ze złożoną trójką: 0,1242, czyli 186 927 z 1 505 009,
- dwie gwiazdy, obie w liście o długości n+2: 0,5159, czyli 1 410 z 2 733,
- trzy gwiazdy, wszystkie trzy w liście: 0,3873, czyli 1 759 z 4 542,
- cztery gwiazdy, co najmniej trzy w liście: 0,6851, czyli 3 348 z 4 887,
- dwie gwiazdy nieobecne, a dwa punkty mają odpowiedź co najmniej 0,5: 0,0046, czyli 713 z 154 882,
- strata: 22,159.

n w długości n+2 jest liczbą gwiazd figury w katalogu. Dwunastka i n+2 są długościami używanymi w trakcie epok. Po zamrożeniu wag każda figura dostaje własną długość, mierzoną osobno.

Epoka 50 na tych samych kadrach wyboru ma stratę 20,212 i odzysk figur od pięciu gwiazd 0,9439 (27 984 z 29 648). Udział fałszywych trójek wynosi 0,1423 (214 192 z 1 505 009) i jest wyższy niż w epoce 9. Dwie gwiazdy dochodzą do 0,5982 (1 635 z 2 733), trzy do 0,4833 (2 195 z 4 542), cztery do 0,7553 (3 691 z 4 887). Reguła jej nie bierze. Przez pozostałe epoki krótkie odzyski dochodzą z grubsza do 0,61, 0,50 i 0,76 i tam się zatrzymują.

Progi „czy figurę wolno rozpatrywać” są z 20 000 kadrów o numerze podzielnym przez 10, już przy długościach listy zmierzonych na tych samych kadrach. Wygrywa najwyższy próg grupy, który traci co najwyżej jeden punkt procentowy odzysku:

- dwie gwiazdy: 0,05, odzysk spada z 0,7611 bez progu do 0,7515,
- trzy gwiazdy: 0,10, odzysk spada z 0,6816 do 0,6728,
- cztery gwiazdy: 0,14, odzysk spada z 0,8496 do 0,8401,
- pięć i więcej: 0,18, odzysk spada z 0,9630 do 0,9534.

Osiemdziesiąt osiem długości list jest w `wagi.json`, pole `dlugosci.lista`. Rozkład: jedna lista długości 7, jedna długości 8, osiem długości 10, dwadzieścia siedem długości 11, trzynaście długości 12, jedna długości 13, trzy długości 14, cztery długości 15, dziewięć długości 16, jedna długości 18, jedna długości 19, siedem długości 20 i dwanaście długości 24.

Te procenty są z kadrów wewnątrz zbioru uczącego. Nie są pomiarem 500 kadrów ziarna 1 i nie są metryką rysunku po geometrii. Porównanie zapisanych wag tej kopii z wagami z 20 000 kadrów, na tych 500 kadrach, jest w `serwisy/porownanie_modeli_b.md`.
