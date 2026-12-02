# Generator kadrów syntetycznych

To jest kopia w `modul_ml/generator_syntetyczny`. Stary generator zostaje przy rzucie otworkowym i przy 16 000 kadrach uczących. Ta kopia dokłada beczkę soczewki na 80% kadrów i szum wielkości 0,3 na każdą gwiazdę. Zbiór uczący ma 200 000 kadrów, ziarno 3. Zbiór odbioru, 500 kadrów ziarna 1, nie jest tu generowany drugi raz i zostaje w `serwisy/naprawa/generator_syntetyczny/wyniki`.

Beczka Browna–Conrady’ego jest zniekształceniem radialnym: punkt na współrzędnych znormalizowanych `xn = X/Z`, `yn = Y/Z` idzie w

```text
xn' = xn · (1 + k1 · r²)
yn' = yn · (1 + k1 · r²)
```

gdzie `r² = xn² + yn²`. Ujemne `k1` ściąga punkt ku środkowi. Wyrazy styczne są pominięte. W pomiarze telefonów z The Photogrammetric Record (2025, siedem modeli) są one bliskie zera. iPhone 12 przy powiększeniu 1,0 ma |k1| = 0,148. Zalecany zakres korekty szerokiego obiektywu telefonu to 0,08–0,25. Stąd 80% kadrów losuje `k1` jednostajnie od −0,18 do −0,06, przy `k2 = 0`. Jeden wyraz, bo duży `k2` przy rogu pola 78° potrafi złożyć obraz. Pozostałe 20% ma `k1 = 0`: zdjęcie już wyprostowane albo wąski koniec pola. Do pliku punktów `k1` nie wchodzi. Solver ma go nie dostać, tak jak nie dostaje prawdziwej ogniskowej. Plik weryfikacji zapisuje `k1`.

Wielkość instrumentalna jest jasnością policzoną ze strumienia detekcji, `m = −2,5 log10(flux)`. Cecha węzła zostaje `m − m10` oraz bit saturacji. `m10` to 10. percentyl tej wielkości na węzłach grafu. Wspólne przesunięcie wszystkich strumieni kasuje się w tej różnicy, więc szum „maksimum kadru” nic by sieci nie zmienił. Każda gwiazda dostaje własny szum wielkości o odchyleniu 0,3, zanim strumień zostanie obcięty saturacją. Stała 0,3 jest założeniem startowym, tym samym trybem co 1,5 piksela. Nie jest pomiarem Modelu A. Siedem plików JPEG w `dane/przykladowe_zdjecia` nie ma numerów Hipparcosa, więc nie da się z nich uczciwie wymienić budżetu. Pomiar detektora nadal jest przed nami. Metryki 80% i 95% liczy się na zbiorze odbioru z tym składem, łącznie z beczką i szumem 0,3.

Narzędzie w `serwisy/generator_syntetyczny` składa kadry nieba, których plik punktów da się podać dalej tak samo jak wyjście Modelu A. Obok powstaje plik weryfikacji: która gwiazda jest wierzchołkiem figury, która jest gwiazdą pola, a która jest szumem. Sieć i solver tu nie działają. Jest geometria, budżet szumu z wymagań i podgląd.

## Co sprawdzono w Modelu A

Model A w tej kopii, `modul_ml/model_a`, jest detektorem punktów. Starszy pakiet `serwisy/model_a` zostaje bez filtru rzędu lamp. Detektor nie nazywa gwiazdy i nie liczy obrotu. Jedyna rzecz, którą dalszy etap ma dostać, to lista `(x, y, flux)` po scaleniu par i po suficie 1000, plus to, czego z samych pikseli już nie odtworzy: bit nasycenia i macierz kamery. Funkcja `to_text` zapisuje to jako tekst UTF-8. Test generatora porównuje swój plik z `to_text` bajt po bajcie.

Taki plik nadaje się do dalszego przetwarzania:

- każdy strumień jest skończony i większy od zera, lista jest malejąca po strumieniu,
- par bliższych niż jedno FWHM nie ma, a punktów jest co najwyżej 1000,
- w pliku nie ma HIP ani identyfikatora figury (tak ma być: REQ-CD-A-FUN-01),
- jest szerokość, wysokość i macierz `fx fy cx cy`, albo puste pole `kamera`, gdy ekwiwalentu nie było,
- bit nasycenia jest przy punkcie, więc da się złożyć cechę z sekcji 3.1 bez powrotu do JPEG-a,
- mniej niż trzy punkty jest poprawną listą. Odmowa `TOO_FEW_POINTS` należy do serwisu, nie do detektora.

Są trzy odstępstwa detektora od procedury. Nie zmieniają kształtu pliku, ale generator ich nie kopiuje tam, gdzie procedura mówi co innego.

1. REQ-CD-A-FUN-02 każe masce obiektów rozciągłych wejść przed finderem. W Modelu A tej maski nie ma. Zostają inne bramki (lokalny próg 25, barwa, wydłużenie, lekkie rozmycie). Procedura pozwala zmienić próg dopiero nową wersją specyfikacji. Samo `k = 5` zostało. Generator nie udaje, że te bramki zmierzył: w pliku `sigma` i `prog` są zerami, a `k_progu` i `k_lokalne` są nominalnymi stałymi, żeby nagłówek miał te same linie.
2. Przy pionowym kadrze Model A przypina 36 mm do dłuższego boku, nie do szerokości. REQ-CD-PRE-FUN-09 wiąże pole z szerokością. Generator liczy `fx` z szerokości, bo piksele i macierz powstają razem. Inaczej promień odczytany z K nie wróciłby do gwiazdy, która ten piksel dostała.
3. Detektor sam nie zapisuje pliku na dysk. Zapisem jest `to_text`. Generator używa tego samego układu linii.

## Dwa pliki, nie jeden

Plik punktów ma zostać kontraktem Modelu A. Dopisanie do niego numeru HIP albo nazwy figury łamałoby rolę detektora: dalszy etap nie może dostać odpowiedzi, której na zdjęciu nie ma. Dlatego etykiety, prawdziwa macierz i gwiazdy odrzucone przez budżet idą do drugiego pliku, o tym samym rdzeniu nazwy:

```text
wyniki/manifest.txt
wyniki/kadry/0001.txt
wyniki/kadry/0001.weryfikacja.txt
```

Kolejność punktów w obu plikach jest ta sama. Podgląd, gdy dostanie oba, sprawdza, czy x i y się zgadzają. Jak nie, etykiet nie przypina.

## Skąd gwiazdy

Położenie jest parą `ra`, `dec` z `dane/hyg_v42.csv`. Godziny rektascensji zamienia się na stopnie mnożeniem przez 15, potem na wektor jednostkowy tak, jak w sekcji 5.1 procedury. Kolumny `x`, `y`, `z` są odległością w parsekach i nie są czytane. Dwie gwiazdy Oriona mogą leżeć setki parseków od siebie i jeden stopień na niebie. Kadr widzi kierunek.

Jasność jest wielkością widomą z kolumny `mag`, nie wielkością absolutną. Zostają gwiazdy nie słabsze niż 6,5 mag. To jest klasyczna granica gołego oka. Wszystkie wierzchołki western są od niej jaśniejsze (najsłabszy ma około 6,47), więc łamana nie traci gwiazdy przez to cięcie, a obiektyw z Ziemi te same gwiazdy też zapisze. Słabsze pozycje HYG są już katalogiem teleskopowym. Na polu około 70° gwiazd do 6,5 mag jest kilkaset do około tysiąca, czyli w okolicy sufitu Modelu A, a nie dziesiątki tysięcy.

Słońce (wiersz `id` 0) jest pomijane. W pliku ma rektascensję i deklinację równe zero oraz wielkość około −26. To jest wypełniacz, nie miejsce na niebie. Gwiazda bez numeru HIP zostaje jako gwiazda pola. Do łamanej i tak nie wejdzie, bo łamana jest listą numerów.

## Katalog kresek

Generator czyta `dane/figury_western.json`. To kultura nieba Stellarium western: 88 figur, 691 różnych HIP, 674 odcinki. Każdy z tych numerów jest w HYG i jest końcem odcinka. Cienkie odcinki też są rysowane. Cztery numery stoją w dwóch figurach (Alpheratz w Andromedzie i Pegazie, Elnath w Woźnicy i Byku oraz dwie gwiazdy wspólne dla Kila i Rufy). Etykieta nie wybiera jednej nazwy. Dostaje jedynkę przy każdej figurze, której łamana ten numer zawiera. Kolejność 88 identyfikatorów w pliku weryfikacji jest kolejnością kluczy w tym pliku, od `CON western And`. Tej kolejności nie wolno przestawić między generowaniem a treningiem, bo głowa sieci ma szerokość 88.

Położenie gwiazdy bierze generator z `dane/hyg_v42.csv`. Współrzędne wpisane w katalogu western są tylko śladem źródła i nie wchodzą do rzutu. Licencja i autorzy są w `dane/figury_western.licencja.txt`. Generator tego pliku nie przepisuje. `--figures` wskazuje inny plik tylko wtedy, gdy ma ten sam układ western.

Pełna nazwa figury jest polem `name` (`Andromeda`, `Antlia`). W pliku weryfikacji stoi w linii `nazwy`, w tej samej kolejności co `figury`. Identyfikator `CON western Ant` zostaje etykietą sieci. Podgląd w legendzie i przy gwieździe pokazuje pełną nazwę.

## Jak losowany jest kadr

Jednostajny punkt na całej sferze nie da równomiernego rozkładu figur. Hydra ma prawie 100° rozpiętości, Mikroskop niecały stopień. Przy losowym środku duże figury wpadałyby w pole o wiele częściej. Dlatego najpierw rozdzielane są cele. Każda figura, która ma choć jedną gwiazdę jaśniejszą niż limit, dostaje tyle samo kadrów, a reszta (gdy liczba kadrów nie dzieli się przez liczbę figur) po jednym dodatkowym. Potem kolejność jest tasowana. Przy limicie 6,5 mag pominiętych figur nie ma. Na 88 kadrach każda figura jest celem dokładnie raz. Na 90 dwie figury są celem dwa razy, reszta raz.

Cel nie znaczy „na kadrze jest tylko ta figura”. Szerokie pole zabiera sąsiadów, wąskie zwykle zostawia jedną albo dwie figury, a sąsiad, który naprawdę wpadł w prostokąt, zostaje. Manifest liczy osobno `cele` (wyrównane) i `obecne` (na ilu kadrach figura ma choć jeden wierzchołek w pliku punktów). `obecne` nie jest równomierne: szerokie pole zabiera sąsiadów, a 20% usuwa wierzchołki. Równany jest cel, nie przypadek sąsiedztwa.

Środek kadru nie stoi na środku figury. Losowana jest jedna jej gwiazda, a środek odsuwa się od niej o kąt z wewnętrznych 72% koła wpisanego w prostokąt. Koło wpisane jest mniejsze z dwóch półkątów: poziomego i pionowego. Gwiazda w tym kole zostaje w prostokącie przy każdym obrocie wokół osi, bo obrót nie zmienia odległości od środka. Zapas jest po to, żeby szum 1,5 piksela nie wynosił kotwicy za krawędź, i po to, żeby figura nie leżała zawsze na tym samym pikselu. Duża figura, na przykład Hydra, nie mieści się w wąskim kadrze. W kadrze jest jej kawałek przy wylosowanej gwieździe, nie cała łamana na siłę.

Szerokość kątowa jest zmienna. Domyślnie każdy kadr losuje poziome pole między 10° a 78°. Przy 10°–18° w prostokącie zostają wierzchołki jednej albo dwóch figur. Przy 50°–78° jest ich kilka do kilkunastu, czasem ponad dwadzieścia. To jest ten sam obiektyw z Ziemi, od około 200 mm do około 22 mm ekwiwalentu, nie teleskop i nie cała półsfera.

Kąt nie jest losowany jednostajnie. Przedział 40°–78° jest dłuższy niż 10°–20°, a właśnie wąski koniec daje zdjęcia jednej albo dwóch figur. Ogniskowa jest losowana jednostajnie na logarytmie, między ekwiwalentem szerszego pola a ekwiwalentem węższego, i dopiero z niej wychodzi kąt wzorem `2 * atan(18 / f)` z sekcji 1.4. Logarytm jest skalą przesłon: podwojenie milimetrów, nie dodanie stałej liczby stopni. Dzięki temu kadr około 15° i kadr około 70° powstają oba. Jednakowe `--field-min` i `--field-max` wyłączają rozrzut i dają jedną szerokość.

Liczba pikseli szerokości, zanim ewentualnie zamienimy boki, jest jednostajna od 1600 do 4032. To jest rozdzielczość matrycy, nie kąt na niebie. Proporcja jest 4:3, 3:2 albo 16:9. Z prawdopodobieństwem jedną drugą boki są zamieniane, bo telefon bywa w pionie. Pole zostaje wtedy polem wzdłuż tej szerokości, która weszła do pliku. Te liczby nie są budżetem szumu. Procedura budżet rozpisuje, a pola widzenia generatora nie. Bez pola nie ma kadru.

Obrót wokół osi widzenia jest jednostajny na pełnym okręgu. Przy zerze północ jest u góry, a wschód po lewej, jak na mapie oglądanej od środka sfery. Telefon tak nie leży. Zamrożenie północy u góry uczyłoby sieć ustawienia, którego zdjęcie nie ma. Solver i tak szuka pełnej rotacji.

## Rzut na płaszczyznę

Kierunek katalogowy obraca macierz 3×3 do układu kamery. Trzeci wiersz macierzy to oś w głąb, na środek kadru, dodatnia przed aparatem. Drugi wiersz to dół obrazu (rosnące y). Pierwszy to prawo (rosnące x). Osie są prawoskrętne, wyznacznik jest 1. Odbicie miałoby wyznacznik −1 i zmieniłoby chiralność figur. Solver takiego odbicia nie przyjmuje.

Przy biegunie północ świata leży na osi widzenia i nie da się nią wyznaczyć góry kadru. Wtedy zamiast bieguna brany jest punkt Barana, też rzucony na płaszczyznę kadru. Zero obrotu jest określone, a przez zero się nie dzieli.

Piksel gwiazdy z przodu kamery:

```text
x = fx * (X / Z) + cx
y = fy * (Y / Z) + cy
```

`fx = (szerokość / 2) / tan(pole / 2)`, `fy = fx`, środek kadru to połowa boków. To jest wzór z sekcji 1.4. Dzielenie przez Z jest rzutem środkowym. Ten sam kąt na niebie zajmuje przy rogu więcej pikseli niż przy osi: promień na płaszczyźnie rośnie jak `tan` kąta od osi, nie jak sam kąt. Zostawiamy to. Sekcja 3.2 właśnie dlatego każe liczyć kąty grafu na promieniach z `K⁻¹`, a nie na surowych pikselach. „Wyprostowanie” do równomiernej skali kątowej byłoby inną kamerą niż macierz zapisana w pliku. Test sprawdza gwiazdę 30° od osi: odległość od środka w pikselach jest `fx * tan(30°)`, a nie `fx` razy 30° w radianach, i promień odczytany z piksela wraca do kierunku katalogowego.

Po rzucie otworkowym, a przed szumem centroidu, 80% kadrów dostaje beczkę opisaną na górze. Gwiazda, która po beczce wyjdzie z prostokąta, schodzi z powodu `poza_kadrem`. Nie ma mapy `ra`/`dec` jako płaskiej kartki ani rzutu walcowego. Gwiazda za plecami (`Z ≤ 0`) nie dostaje piksela. Przedział kadru jest domknięty z lewej: 0 należy do obrazu, szerokość i wysokość już nie.

Szum centroidu, szum wielkości i błąd ogniskowej dokładane są po tym rzucie, osobno. Sam rzut otworkowy ich nie zawiera. Błąd ogniskowej nie przesuwa pikseli. Piksele liczone są prawdziwym `fx`, a do pliku punktów wpisywane jest `fx` pomnożone przez skalę z przedziału ±5%. Inaczej plik byłby spójny z błędnym K i błąd nic by solverowi nie robił. Prawdziwa macierz, skala i `k1` są w pliku weryfikacji. Środek kadru się nie rusza. Budżet mówi o ogniskowej, nie o punkcie głównym. `k1` do pliku punktów nie wchodzi.

Sprawdzenie na Orionie, przy obrocie zero i bez szumu: Betelgeza (wyższa deklinacja, większa rektascensja) leży u góry po lewej od pasa, Rigel na dole po prawej, Saiph na dole po lewej. Tak rysuje się ta figura na mapie z północą u góry.

## Co Model A robi na zdjęciach

Pomiar objął 86 kadrów `dane/Constellation Datasest/stars`, siedem JPEG-ów `dane/przykladowe_zdjecia` i trzy pliki z `ml/ewaluacja/zdjecia`. Detektor był wołany przez `analyze`, bez zmiany progów.

Na zbiorze 86 punktów jest od 60 do 1000. Mediana to 593. Dziewięć kadrów dochodzi do sufitu 1000. Szerokość połówkowa mieści się w 2,15–3,09 px, mediana 2,63. Zakres strumienia od najsłabszego zatrzymanego punktu do najjaśniejszego ma medianę 6,95 wielkości. Nasycenie dotyczy ułamka procenta punktów, mediana 0,5%. Prawie każdy punkt leży na lokalnym maksimum jasności: przy progu „mediana plus 8 odchyleń” mediana zgodności to 0,999. Odległość punktu od tego szczytu ma medianę 0,54 px.

Na telefonie (siedem kadrów 3024×4032, pole 58,7°, `fx` 2688) punktów jest 135–378, mediana 197. FWHM mieści się w 4,74–5,79 px, mediana 4,90. Zakres strumienia ma medianę 4,8 wielkości. Tu też ponad 97% punktów leży na lokalnym maksimum w oknie 5 px. Jasnych szczytów, które przebijają chmurę, jest mało, i detektor je znajduje. Reszta punktów to słabsze maksima, nie kreski na gałęzi: na `niebo-z-galazka1.jpg` gałąź zostaje bez kółek, a niebo pod nią ma punkty.

Z tego wyszły dwie poprawki generatora. Udział 20% zostaje, ale waga jest odwrotnością strumienia, więc wypada słaby koniec, a nie Rasalhague na równi z gwiazdą 6 mag. FWHM nie jest już stałym 3,5 px: kadr losuje jeden z dwóch zmierzonych przedziałów. Szum centroidu zostaje 1,5 px, bo zmierzona odległość do szczytu jest mniejsza i budżet ją nakrywa. Udział fałszywych punktów zostaje 10%, bo na czystym zbiorze prawie nie ma punktów poza szczytami, a na telefonie dodatkowe punkty i tak są maksimami. Ich strumień idzie od najsłabszej gwiazdy kadru do mediany, nie do najjaśniejszej.

## Budżet szumu

Liczby sztuk są z REQ-CD-B-FUN-10 i z sekcji 5.11 procedury. Pomiar wyżej zmienia to, czego ten punkt nie rozstrzyga: które gwiazdy wchodzą w 20% i jaka szerokość scala parę. Nie doszły chmury, winieta ani drugie rozmycie.

Kolejność na jednym kadrze:

1. Rozmiar i poza, środek przy figurze celu.
2. Wszystkie gwiazdy katalogu w prostokącie, przy prawdziwej ogniskowej. Potem beczka: 80% kadrów ma `k1` z przedziału od −0,18 do −0,06, reszta ma zero. Gwiazda, która wyjdzie z prostokąta, ma powód `poza_kadrem`.
3. Zdejmowane jest zaokrąglone 20% tych gwiazd. Waga jest odwrotnością strumienia, więc słaba gwiazda wypada dużo częściej niż jasna. Liczba sztuk jest ta sama co przy losowaniu jednostajnym. Połówka idzie w górę, nie do parzystej, żeby wynik nie zależał od reguły bankowej Pythona. Jedna gwiazda przy udziale 0,2 nie jest usuwana, bo 0,2 zaokrągla się do zera.
4. Zostawionym dodawany jest szum normalny o odchyleniu 1,5 piksela, osobno na x i na y, jeden rzut. Punkt, który wyjdzie za krawędź, schodzi z detekcji. To nie jest dopisane do 20%. Przy kotwicy schowanej w głąb kadru prawie się nie zdarza. Potem każda zostawiona gwiazda dostaje własny szum wielkości o odchyleniu 0,3, o średniej zero. Zakres strumienia fałszywych punktów jest liczony ze strumieni sprzed tego szumu.
5. Gwiazda jaśniejsza niż 2 mag dostaje bit nasycenia z prawdopodobieństwem 0,3, niezależnie. Nie zaokrąglam 30% z liczby jasnych gwiazd na kadrze, bo przy jednej takiej gwieździe zaokrąglenie prawie zawsze daje zero i bit by nie występował. Na wielu kadrach średnia schodzi do 0,3. Strumień nasyconej gwiazdy jest obcinany do strumienia gwiazdy 2 mag. Sam bit przy pełnym strumieniu katalogowym mówiłby sieci odwrotność sekcji 3.1: tam liczba na suficie kodu jest obcięta, a bit tylko o tym ostrzega. Dwie mag to próg już nazwany w budżecie, nie nowa liczba. Wielkość katalogowa w pliku weryfikacji zostaje prawdziwa.
6. Dokładane jest 10% punktów bez gwiazdy, liczone od liczby prawdziwych gwiazd z kroku 2, nie od tego, co zostało po usunięciu. Leżą jednostajnie w prostokącie. Strumień jest jednostajny w logarytmie od najsłabszej prawdziwej gwiazdy tego kadru do mediany, sprzed obcięcia nasyceniem. Fałszywy punkt nie dostaje jasności Syriusza. Bitu nasycenia nie dostaje.
7. Para bliższa niż wylosowane FWHM zostaje jednym punktem, tym o większym strumieniu. Przedział jest albo 2,147–3,092 px (zbiór 86), albo 4,742–5,787 px (telefon), każdy z prawdopodobieństwem jedną drugą. Odległość równa progowi nie scala. To jest sekcja 2.3. Przy równym strumieniu zostaje prawdziwa gwiazda, a nie punkt szumu.
8. Zostaje co najwyżej 1000 najjaśniejszych. Ogon nie wchodzi do pliku punktów. Prawdziwa gwiazda z ogona jest w sekcji `poza_zbiorem` z powodem `sufit`.
9. Odcinki powstają tylko między punktami, które zostały. Brak środkowej gwiazdy łamanej nie zamienia sąsiadów w nowy odcinek.
10. Skala ogniskowej do pliku punktów: 1 plus liczba jednostajna z ±5%.

Na jednym kadrze wycelowanym w Oriona (ziarno użyte bezpośrednio, nie jako zestaw) w prostokącie było 1027 gwiazd, zdjęto 205, dołożono 103 punkty szumu, nasycono 1 z 10 jasnych, scalenie zabrało 9 gwiazd, za krawędź nie wyszła żadna, sufit nie ciął. Zostało 916 punktów. To jest ilustracja składu, nie stała.

Strumień nienasyconej gwiazdy to `10 ** (−0,4 * wielkość)`. Odwrócenie wzoru `m = −2,5 log10(flux)` z sekcji 3.1. Jaśniejsza gwiazda dostaje większy strumień. Jedynka przy magnitudzie zero jest wybranym zerem skali. Wspólne przeskalowanie strumieni kadru i tak kasuje się w różnicy `m − m_10`.

## Etykiety

Na punkt, który został w pliku:

- wierzchołek: jedynka przy każdej figurze, której łamana zawiera jego HIP, zero przy szumie, zero przy gwieździe pola,
- gwiazda pola: prawdziwa gwiazda spoza każdej łamanej, jedynka tylko przy gwieździe pola,
- szum: punkt bez gwiazdy, jedynka tylko przy szumie.

Suma nie jest jedynką. HIP 677 jest i w Andromedzie, i w Pegazie. Plik wypisuje obie nazwy.

Gwiazdy, których w pliku punktów nie ma, są w sekcji `poza_zbiorem` z powodem: `usunieta`, `poza_kadrem`, `scalona` albo `sufit`. To nie są węzły grafu. Są po to, żeby status gwiazdy nie ginął razem z budżetem i żeby dało się policzyć udziały. Szum, który przegrał scalenie albo sufit, nie jest gwiazdą i tej sekcji nie zapełnia.

## Format

Plik punktów, układ `to_text`. Pusta odmowa to puste pole po dwukropku. Macierz jest tą z błędem ogniskowej.

```text
model_a 1
szerokosc: 3744
wysokosc: 2496
profil: srgb
linearyzacja: srgb
orientacja: 1
kamera: 2395.7379 2395.7379 1872.0000 1248.0000
fwhm: 3.5000
k_progu: 5.0000
k_lokalne: 25.0000
sigma: 0.00000000e+00
prog: 0.00000000e+00
sufit: 1000
odmowa: 
liczba: 916
punkty: x y flux saturacja
2599.5035 992.5907 9.28966387e-01 0
```

`profil`, `linearyzacja` i `orientacja` mówią, że lista jest z tej ścieżki, którą detektor oddaje, gdy profil wolno zmierzyć i piksele są już w układzie x w prawo, y w dół. Kadr syntetyczny nie ma JPEG-a. `sigma` i `prog` są zerami, bo finder na pikselach tu nie stał.

Plik weryfikacji. Identyfikatory figur mają spacje, więc lista figur jest za ciągiem ` | `, a kolejne nazwy dzieli średnik. Liczniki sekcji stoją w nagłówku, nad punktami, żeby parser nie wziął ich za gwiazdę.

```text
weryfikacja 1
kadr: 0001
ziarno: 4
cel: CON western Ori
hip_kotwicy: 27913
szerokosc: 3744
wysokosc: 2496
pole_poziome_rad: 1.3156393280
ekwiwalent_mm: 23.297437
srodek_ra_h: 5.26375487
srodek_dec_deg: 28.34366764
obrot_rad: 5.0384938815
macierz: <9 liczb, wiersz po wierszu, katalog → kamera>
kamera_prawdziwa: 2422.9335 2422.9335 1872.0000 1248.0000
kamera_zapisana: 2395.7379 2395.7379 1872.0000 1248.0000
skala_ogniskowej: 0.9887757899
limit_mag: 6.5000
fwhm: 3.5000
w_kadrze: 1027
usuniete: 205
falszywe: 103
nasycenie_kandydaci: 10
nasycenie: 1
poza_kadrem: 0
scalone: 9
po_scalaniu: 916
sciete_sufitem: 0
bez_gwiazd: nie
figury: CON western And;CON western Ant;...
nazwy: Andromeda;Antlia;...
liczba: 916
liczba_odcinkow: 60
liczba_poza: 214
punkty: x y flux saturacja hip ra_h dec_deg mag szum gwiazda_pola | figury
2599.5035 992.5907 9.28966387e-01 0 24608 5.27815000 45.99799100 0.0800 0 0 | CON western Aur
odcinki: indeks_figury punkt_a punkt_b
poza_zbiorem: x y hip ra_h dec_deg mag powod | figury
```

W tym przykładzie cel jest Orion, a najjaśniejszy punkt jest Kapelą z Woźnicy. Szerokie pole tak wygląda. `macierz` przeprowadza wektor katalogowy do kamery. Do grafu idzie `kamera_zapisana`, ta sama co w pliku punktów. `kamera_prawdziwa` służy do sprawdzenia rzutu i do treningu, który ma znać prawdziwe K. Liczba `fwhm: 3.5000` w tym wypisie jest starą stałą detektora. Aktualny generator wpisuje w to pole wylosowaną szerokość z przedziału 2,147–3,092 px albo 4,742–5,787 px.

`manifest.txt` powtarza udziały budżetu (0,20, 0,10, 1,5 px, ±0,05, 2 mag, prawdopodobieństwo 0,30, 500 nie jest wpisane na sztywno: liczbę kadrów podaje się przy uruchomieniu) oraz sumy z rzeczywistych kadrów i liczebność celów. `pole_stopnie` jest zakresem z uruchomienia, `rozklad_pola: log_ogniskowa` jest sposobem losowania, `pole_w_zestawie_stopnie` jest najwęższym i najszerszym kadrem, który powstał. `fwhm_zbior_px` i `fwhm_telefon_px` są dwoma przedziałami z pomiaru zdjęć, `fwhm_telefon_udzial` jest szansą przedziału telefonu, a `fwhm_w_zestawie_px` jest najmniejszą i największą szerokością, która naprawdę weszła do kadrów. `kadry_bez_gwiazd` jest liczbą kadrów, z których zeszły gwiazdy katalogu. `udzial_kadrow_bez_gwiazd` jest udziałem z konfiguracji. `figury_w_kadrach` grupuje kadry po liczbie figur, które po budżecie szumu mają jeszcze wierzchołek w pliku punktów. Wiersz `2 40` znaczy czterdzieści kadrów z dokładnie dwiema figurami. Wiersz `0` to kadry bez gwiazd katalogu.

Ziarno dotyczy całego zestawu i danego pliku HYG. Kadr drugi zjada liczby losowe po kadrze pierwszym. Zmiana katalogu przesuwa ciąg. Powtórzenie z tym samym ziarnem i tym samym kodem daje te same pliki.

## Dwa pliki konfiguracji

Ustawienia uruchomienia są w JSON obok `uruchom.py`. Stałe szumu i geometrii kadru nadal stoją w `frame.py`. Loader odmawia startu, gdy plik podaje inną liczbę niż kod. Dzięki temu plik nie obiecuje cichego składu, którego generator nie liczy.

`konfiguracja_odbioru.json` jest zapisem ustawień zbioru odbioru: 500 kadrów, ziarno 1, udział kadrów bez gwiazd równy zero. Pliki tego zbioru leżą w `serwisy/naprawa/generator_syntetyczny/wyniki`. W katalogu `wyniki` tej kopii ich nie ma. Na tym zbiorze mają być liczone metryki całego narzędzia po geometrii. Tego pomiaru nie było. Nie uczy się na nim wag i nie dobiera progu obecności. Ponowne uruchomienie generatora do katalogu, w którym te pliki leżą, kasuje pliki `txt` w `kadry`. Tego uruchomienia się nie powtarza.

`konfiguracja_uczenia.json` jest zestawem do wag. Wobec pliku odbioru zmienione są tylko te pola:

- `rola` jest `uczenie`, a opis mówi, do czego zestaw służy. Inaczej oba pliki wyglądałyby jak dwa sposoby na ten sam odbiór.
- `count` jest 200 000, nie 500. Po odjęciu 15% kadrów bez gwiazd i 20% numerów trzymanych poza Adamem zostaje 136 000 kadrów z gwiazdami w numerach uczących. Odmowa grafu zdejmuje z wagi jeszcze część z nich. Pięćset kadrów zostało policzone pod przedział ufności przy 95%, nie pod liczbę przykładów wierzchołka.
- `udzial_kadrow_bez_gwiazd` jest 0,15. Wewnątrz każdej reszty modulo 10 losuje się około 15% numerów. Przy 200 000 jest to 3 000 numerów na resztę, razem 30 000. Geometria i kotwica powstają po staremu. Po fałszywych punktach każda gwiazda katalogu schodzi do `poza_zbiorem` z powodem `kadr_bez_gwiazd`. Zostaje szum. Gdy jest go mniej niż trzy, dokładane są brakujące punkty, do trzech, tym samym zakresem strumienia. Graf da się wtedy zbudować, a głowa obecności dostaje osiemdziesiąt osiem zer. Weryfikacja dostaje linię `bez_gwiazd: tak`. Udział zero nie zużywa liczb losowych, więc odbiór z tym udziałem zostaje przy zerze kadrów bez gwiazd.
- `seed` jest 3. Ziarno 1 zostaje przy odbiorze, ziarno 2 przy wcześniejszych 20 000 kadrach. Ta sama liczba kadrów i to samo ziarno odtwarzają ten zbiór.
- `output` jest `wyniki_uczenie`, nie `wyniki`. Generator przy starcie kasuje `*.txt` w `kadry` katalogu wyjścia. Wspólny katalog skasowałby zbiór odbioru. Nazwy plików mają sześć cyfr, bo 200 000 ich wymaga.
- `walidacja` mówi, że numer podzielny przez 10 mierzy próg obecności i długość listy, resztę 1 zostawia się na wybór epoki, a pozostałe numery uczą wagi. Generator plików nie dzieli. Reguła jest dla pętli uczącej. Zbiór odbioru nie wchodzi do żadnej z tych trzech ról.

Zostają udziały 1,5 px, 20%, 10%, saturacja 30% jaśniejszych niż 2 mag i ogniskowa ±5%, sufit 1000, limit 6,5 mag, pole 10°–78° na logarytmie ogniskowej, rozdzielczość, proporcje, pion, koło kotwicy i oba przedziały szerokości połówkowej. Dochodzą beczka na 80% kadrów i szum wielkości 0,3. Metryki całego narzędzia po geometrii zostają do pomiaru na zbiorze odbioru, już z tym składem. Piętnaście procent kadrów bez gwiazd jest osobnym polem. Budżet 20% usuniętych gwiazd i 10% fałszywych punktów zostaje.

Manifest zestawu uczącego, po wygenerowaniu, ma 200 000 kadrów i 30 000 kadrów bez gwiazd katalogu, po 3 000 w każdej reszcie modulo 10.

## Zestaw uczący tej kopii

Wygenerowany katalog to `modul_ml/generator_syntetyczny/wyniki_uczenie`. Manifest ma 200 000 kadrów, ziarno 3 i 30 000 kadrów bez gwiazd katalogu, po 3 000 w każdej reszcie z dzielenia numeru przez 10. Nazwy plików mają sześć cyfr. Zbiór 500 kadrów ziarna 1 nie został wygenerowany drugi raz. Leży w `serwisy/naprawa/generator_syntetyczny/wyniki`.

Sieć uczona na tym zestawie jest opisana w `modul_ml/model_b_trening/dokumentacja.md`. Zapisane wagi to epoka 9 pliku `model_b_trening/wyniki/wagi.pt`. Na kadrach, których numer po dzieleniu przez 10 daje resztę 1, odzysk figur mających w katalogu co najmniej pięć gwiazd wynosi 0,9178 (27 211 z 29 648 wystąpień). Udział figur, których na kadrze nie ma, a które mimo to dostały trzy punkty o odpowiedzi co najmniej 0,5, wynosi 0,1242 (186 927 z 1 505 009). Progi „czy figurę wolno rozpatrywać” wynoszą 0,05 przy dwóch gwiazdach, 0,10 przy trzech, 0,14 przy czterech i 0,18 przy pięciu i więcej. Te procenty liczą listy sieci. Nie liczą rysunku po geometrii.

## Pomiar starszego rozwiązania, zestaw bez beczki

Liczby i tabele od tego miejsca do nagłówka „Uruchomienie” nie opisują katalogu `wyniki_uczenie` ani wag w `modul_ml`. Pochodzą z wcześniejszego treningu: 30 epok, zestaw bez beczki soczewki. Zostały, żeby było widać, skąd w tamtym rozwiązaniu wzięły się progi długości listy. Długości w tabeli, w tym zera przy krótkich figurach, nie są długościami zapisanymi przy wagach tej kopii. Ta kopia daje każdej figurze dodatnią długość. Najkrótsza lista w `wagi.json` epoki 9 ma 7 punktów, najdłuższa 24.

W tamtym starszym przebiegu udział fałszywych trójek nie zszedł do 0,10. Żadna z 30 epok nie zeszła z nim do tej granicy. Została epoka 26, bo jej odzysk figur od pięciu gwiazd, 0,9884 (2 895 z 2 929 wystąpień), był nie gorszy niż 0,90, a udział fałszywych trójek 0,1229 (16 254 z 132 291) był najniższy w tej grupie. Strata tej epoki wynosi 5,155.

Próg obecności wynosi 0,10. Odzysk trzech wierzchołków spada z 0,9915 bez progu do 0,9834, czyli o 0,0081. Udział figur bez jedynki, które przy tym progu złożyły trójkę, wynosi 0,4504. Wyższy próg z siatki już nie utrzymał odzysku w granicy jednego punktu procentowego. Waga etykiety obecności wynosi 48,11. Sufit 50 jej nie uciął.

Tabela długości 12, 16, 20 i 24, na kadrach podzielnych przez 10, jeszcze bez progu obecności:

| długość | odzysk trzech | Wilk | Strzelec | Orion | recall wierzchołków | trójki na kadr | trójki z listy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | 0,9876 | 0,9706 | 1,0000 | 1,0000 | 0,7856 | 12068,5 | 220 |
| 16 | 0,9922 | 1,0000 | 1,0000 | 1,0000 | 0,8559 | 30129,4 | 560 |
| 20 | 0,9950 | 1,0000 | 1,0000 | 1,0000 | 0,8971 | 60147,0 | 1140 |
| 24 | 0,9965 | 1,0000 | 1,0000 | 1,0000 | 0,9246 | 104854,3 | 2024 |

Długość listy każdej figury. Zero znaczy pustą pulę.

| figura | gwiazdy w katalogu | długość listy |
| --- | --- | --- |
| And | 6 | 8 |
| Ant | 2 | 0 |
| Aps | 3 | 0 |
| Aql | 9 | 11 |
| Aqr | 15 | 12 |
| Ara | 7 | 9 |
| Ari | 4 | 0 |
| Aur | 6 | 8 |
| Boo | 9 | 11 |
| CMa | 15 | 12 |
| CMi | 2 | 0 |
| CVn | 2 | 0 |
| Cae | 3 | 0 |
| Cam | 5 | 7 |
| Cap | 9 | 11 |
| Car | 15 | 16 |
| Cas | 5 | 7 |
| Cen | 17 | 12 |
| Cep | 5 | 9 |
| Cet | 19 | 20 |
| Cha | 3 | 0 |
| Cir | 3 | 0 |
| Cnc | 6 | 8 |
| Col | 7 | 11 |
| Com | 3 | 0 |
| CrA | 10 | 12 |
| CrB | 7 | 9 |
| Crt | 8 | 10 |
| Cru | 4 | 0 |
| Crv | 6 | 8 |
| Cyg | 10 | 12 |
| Del | 5 | 7 |
| Dor | 5 | 7 |
| Dra | 15 | 12 |
| Equ | 4 | 0 |
| Eri | 28 | 12 |
| For | 2 | 0 |
| Gem | 17 | 12 |
| Gru | 9 | 11 |
| Her | 19 | 12 |
| Hor | 3 | 0 |
| Hya | 18 | 22 |
| Hyi | 5 | 7 |
| Ind | 3 | 0 |
| LMi | 4 | 0 |
| Lac | 6 | 8 |
| Leo | 9 | 11 |
| Lep | 13 | 12 |
| Lib | 5 | 7 |
| Lup | 12 | 16 |
| Lyn | 8 | 10 |
| Lyr | 5 | 7 |
| Men | 2 | 0 |
| Mic | 3 | 0 |
| Mon | 7 | 11 |
| Mus | 4 | 0 |
| Nor | 4 | 0 |
| Oct | 3 | 0 |
| Oph | 7 | 11 |
| Ori | 19 | 12 |
| Pav | 11 | 12 |
| Peg | 14 | 16 |
| Per | 11 | 12 |
| Phe | 8 | 10 |
| Pic | 3 | 0 |
| PsA | 7 | 9 |
| Psc | 18 | 16 |
| Pup | 7 | 9 |
| Pyx | 3 | 0 |
| Ret | 4 | 0 |
| Scl | 3 | 0 |
| Sco | 13 | 12 |
| Sct | 5 | 9 |
| Ser | 12 | 12 |
| Sex | 2 | 0 |
| Sge | 5 | 7 |
| Sgr | 21 | 12 |
| Tau | 12 | 12 |
| Tel | 2 | 0 |
| Tra | 3 | 0 |
| Tri | 3 | 0 |
| Tuc | 4 | 0 |
| UMa | 18 | 12 |
| UMi | 7 | 11 |
| Vel | 10 | 12 |
| Vir | 12 | 12 |
| Vol | 6 | 8 |
| Vul | 2 | 0 |

## Uruchomienie

Z katalogu `modul_ml/generator_syntetyczny`:

```text
python uruchom.py
python uruchom.py --config konfiguracja_uczenia.json
```

Bez flagi czytany jest plik odbioru. `--count` jest liczbą kadrów i, gdy jest podane, wygrywa z plikiem. Rozkład celów i tak różni się co najwyżej o jeden. `--field-min` i `--field-max` są poziomą szerokością kadru w stopniach, domyślnie 10 i 78. Z tego przedziału każdy kadr bierze własny kąt. `--field-min 15 --field-max 15` daje same kadry piętnastostopniowe. Dozwolone wartości leżą między 2 a 120, od mniejszej do większej. `--magnitude-limit` domyślnie 6,5. Ostrzejszy limit pomija figury bez gwiazdy i wypisuje je w manifeście jako `pominiete_figury`. Lista 88 etykiet zostaje, z zerami przy pominiętych. `--hyg` i `--figures` wskazują inne pliki niż `dane/hyg_v42.csv` i `dane/figury_western.json`.

Ponowne uruchomienie do tego samego katalogu kasuje poprzednie `*.txt` w `kadry` i pisze manifest od nowa. Innych plików obok nie rusza.

Zależność uruchomieniowa to NumPy. Testy chcą jeszcze pytest i pakiet `model_a` na ścieżce, bo porównują tekst z `to_text`.

## Czego zdjęcie nie woła

`rozpoznaj_zdjecie` tego pakietu nie importuje. Generator służy do powtórzenia treningu, nie do nakładki na zdjęciu ucznia. 200 000 kadrów ziarna 3 nie leży w tym module. Leży w `modul_ml_testy/generator_syntetyczny/wyniki_uczenie`. Uruchomienie generatora w tym katalogu pisałoby nowy zestaw do `wyniki_uczenie` i nie odtwarza tamtego archiwum, dopóki plików się tu nie wstawi. Strony podglądu kadrów w tym module nie ma.

## Testy

Z katalogu narzędzia: `python -m pytest`. Trzymają między innymi:

- 24 mm i szerokość 4032 dają `fx` 2688, a pionowa szerokość 3000 przy tym samym polu daje 2000, nie ogniskową z dłuższego boku,
- godzina rektascensji to 15°, nie jeden stopień,
- wyznacznik obrotu jest 1, także przy biegunie,
- północ przy obrocie zero idzie w górę, wschód w lewo, na prawdziwych gwiazdach Oriona też,
- promień 30° od osi jest `fx * tan(30°)`, a odczyt z piksela wraca do katalogu,
- gwiazda za kamerą nie wchodzi w prostokąt,
- scalenie zostawia jaśniejszy punkt i nie rusza pary w odległości równej FWHM,
- powtórzony HIP w łamanej nie daje odcinka o długości zero,
- plik punktów jest równy `to_text` i nie zawiera `CON western`,
- punkt nienasycony ma strumień zgodny z magnitudą, nasycony jest obcięty do 2 mag,
- promień odczytany prawdziwą ogniskową leży w stopniu od kierunku katalogowego (zostaje miejsce na szum 1,5 px),
- HIP 677 jest w Andromedzie i w Pegazie, każdy wierzchołek western jest w HYG jaśniejszy niż 6,5, Słońca w tablicy nie ma,
- 88 kadrów daje po jednym celu na figurę, a manifest wypisuje udziały budżetu,
- domyślna szerokość 10°–78° na jednym zestawie schodzi poniżej 18° i wychodzi powyżej 50°, a wymuszone 10°–14° zostawia w większości kadrów jedną albo dwie figury,
- gwiazda 0 mag prawie nie wchodzi w usuwaną piątą część, gdy obok stoją gwiazdy 6 mag, a FWHM kadru wpada w jeden z dwóch przedziałów ze zdjęć,
- to samo ziarno daje te same bajty.

## Czego tu nie ma

W tym katalogu nie ma sieci, grafu ani solvera. Model B, czyli sieć, strata, sklejenie etykiet i pętla, jest w `modul_ml/model_b_trening` i czyta pliki tego generatora, ale sam ich nie tworzy. Listy kandydatów na zamrożonych wagach epoki 9 liczy `modul_ml/rozpoznawanie`. Nie ma zdjęć z telefonu. Nie ma procentów szumu spoza REQ-CD-B-FUN-10. Plik `figury_western.json` nie jest nadpisywany. Nie ma licencji dopisanej do HYG: narzędzie tylko czyta kolumny, których procedura każe użyć.

## Skąd wzory

Wzory pola, macierzy i wektora katalogowego są z `model_architecture.md` (sekcje 1.2, 1.4, 5.1) oraz z REQ-CD-PRE-FUN-09 i REQ-CD-B-FUN-10. Układ tekstu punktów jest z `modul_ml/model_a/src/model_a/text.py`, ten sam kontrakt co w starszym pakiecie `serwisy/model_a`. Próg scalenia i sortowanie są z sekcji 2.3 oraz z `merge_close` w `modul_ml/model_a`. Szkielet zbiorów rozłącznych jest zapisany w generatorze, żeby nie wciągać OpenCV. Nie jest wklejką z zewnętrznego wątku.

Strumień z magnitudy jest odwróceniem wzoru z sekcji 3.1. To prawo Pogsona zapisane w drugą stronę, bez biblioteki fotometrycznej.

NumPy jest arytmetyką tablic (mnożenie macierzy, generator liczb). Algorytm nieba nie jest przeniesiony z dokumentacji NumPy, z Astropy ani z biblioteki WCS. Strona podglądu nie używa biblioteki do rysowania: płótno przeglądarki i odczyt pliku. Serwer podglądu to `http.server` ze standardowej biblioteki Pythona.
