# Triangulacja dla modelu B

To jest kopia w `modul_ml/triangulacja`. Starszy katalog `serwisy/triangulacja` zostaje przy grafie ze wszystkich punktów. Ta kopia wpuszcza do triangulacji Delaunaya co najwyżej 80 najjaśniejszych detekcji według strumienia. Reszta zostaje w pliku punktów i służy dopasowaniu kadru, nie sieci. Stała 80 jest nazwana raz, w `jasne.py`: dość gwiazd, żeby w szerokim kadrze zostało kilka figur, dość mało, żeby słabe gwiazdy spoza figur nie przecinały krawędzi między jasnymi wierzchołkami. Krótszy plik wchodzi w całości.

Triangulacja Delaunaya łączy punkty tak, że okrąg opisany na trójkącie nie zawiera innego punktu. Tutaj liczy się ją na kierunkach z macierzy kamery, nie na surowych pikselach.

Węzeł po cięciu nie jest już wierszem pliku detekcji. Graf zapisuje pole `wiersze`: numer węzła wskazuje pierwotny numer wiersza. Rozpoznawanie wpisuje do listy ten numer. Loader treningu tnie etykiety tą samą funkcją.

Gdy plik ma ogniskową, `build_graph` liczy jedną triangulację. Gdy pola nie ma, ta sama funkcja zwraca odmowę `brak_kamery`, bo jeden plik grafu nie mieści kilku prób, a zdjęcie ucznia nie wybiera próby. Funkcja `focal_trial_graphs` umie policzyć siedem triangulacji na logarytmie pola od 10° do 78°, ze środkiem kadru jako środkiem obrazu. `rozpoznaj_zdjecie` jej nie woła. Zostaje dla testu siatki. Sieć przy jednej próbie ma 27 675 wag.

Biblioteka czyta plik punktów Modelu A i zapisuje graf, którego wejściem jest model B. Nie liczy wartości funkcji logistycznej, nie przypisuje numeru Hipparcosa i nie rysuje nakładki.

Procedura jest w `model_architecture.md`, sekcje 1.4, 3.1 i 3.2. Ten dokument mówi, jak tamte reguły są wykonane w kodzie i dlaczego wzór wygląda tak, a nie inaczej.

## Gdzie to stoi w łańcuchu

Model A oddaje listę gwiazd: piksel, strumień, bit saturacji i macierz kamery. Model B jest siecią na grafie. Między nimi jest ta biblioteka. Z listy robi węzły i krawędzie.

Indeks węzła jest pozycją wśród co najwyżej 80 najjaśniejszych wierszy, w kolejności pliku, nie w kolejności jasności. Pole `wiersze` mówi, który wiersz detekcji to jest. Etykieta figury dokleja się tym numerem, nie numerem po cięciu.

Sieć na pierwszej warstwie dostaje cechę węzła. Od drugiej warstwy stanem sąsiada jest wyjście warstwy poprzedniej. Wektor krawędzi się nie zmienia. Stąd kąty są liczone raz, przy budowie pliku, i jadą dalej jako gotowa tablica.

Z pliku da się złożyć tensory wprost:

- `cechy` ma kształt `[N, 2]` i jest stanem wejściowym węzła,
- `krawedzie` po transpozycji ma kształt `[2, E]` i jest listą wiadomości (źródło, cel),
- `katy` ma kształt `[E, 4]` i jest wektorem krawędzi doklejanym do stanu sąsiada.

Sklejenie wiersza grafu z wierszem pliku weryfikacji robi `modul_ml/model_b_trening`. Ta biblioteka etykiety nie czyta. Listy kandydatów na zamrożonym grafie liczy `modul_ml/rozpoznawanie`, z wag epoki 9.

## Pliki pakietu

| Plik | Co robi |
| --- | --- |
| `read.py` | Czyta kontrakt `model_a 1`. Zwraca macierz i punkty albo rzuca błąd pliku. |
| `geometry.py` | Z pikseli robi promienie, z promieni triangulację i kąty. |
| `graph.py` | Liczy cechy, ustala odmowę i składa JSON. |
| `__main__.py` | Jedno wywołanie z wiersza poleceń. |
| `uruchom.py` | Dopisuje `src` do ścieżki importu i woła polecenie. |
| `tests/test_graf.py` | Zamyka kontrakt: wzór cechy, kształt siatki, kąty, JSON i kod wyjścia. |

## Uruchomienie

Z katalogu `modul_ml/triangulacja`, po `pip install -r requirements.txt`:

```text
python uruchom.py wejscie.txt -o wyjscie.json
```

Bez `-o` JSON powstaje obok wejścia. Przyrostek `.txt` jest wymieniany na `.json`, więc `0001.txt` daje `0001.json`.

Zapis jest UTF-8, końce linii to LF także na Windowsie. Zwykły zapis tekstowy wstawiłby CR i plik rozjechałby się z kontraktem Modelu A.

Kod wyjścia 0 oznacza, że plik grafu powstał. Odmowa w środku też jest sukcesem polecenia: pusty graf jest wynikiem procedury, nie awarią dysku. Kod 2 oznacza, że wejścia nie da się przeczytać jako `model_a 1` albo że ścieżki nie da się otworzyć. Komunikat idzie na stderr. Treść grafu na stdout nie leci.

Z kodu:

```python
from pathlib import Path
from triangulacja import build_graph, render_json, write_graph

graph = build_graph(Path("wejscie.txt").read_text(encoding="utf-8"))
text = render_json(graph)
write_graph("wejscie.txt", "wyjscie.json")
```

`graph.refusal` puste znaczy, że krawędzie są. Inaczej jest jedną z nazw opisanych niżej. `graph.features` to pary `(m - m10, saturacja)`, `graph.edges` to pary `(źródło, cel)`, `graph.angles` to `(A1, B1, A2, B2)`.

Zdjęcie ucznia woła `build_graph` jeden raz, z wnętrza `rozpoznaj_zdjecie`. Gdy plik nie ma macierzy kamery, odmowa to `brak_kamery` i nakładka dostaje kod `NO_CAMERA`. Funkcja `focal_trial_graphs`, która przy pustej kamerze liczy siedem grafów, na tej drodze nie jest wołana. Zostaje w kodzie dla testu siatki ogniskowych. Strony podglądu triangulacji w tym module nie ma. Zachowana kopia ze stroną jest w `modul_ml_testy`.

## Co jest czytane z pliku Modelu A

Baner musi brzmieć `model_a 1`. Dalej nagłówek `etykieta: wartość`, aż do linii `punkty: x y flux saturacja`. Potem jeden wiersz na gwiazdę: `x y flux saturacja`.

Z nagłówka graf zużywa dwa pola.

`liczba` musi być równa liczbie wierszy punktów. Ucięty plik ma wtedy błąd, a nie cicho krótszą listę.

`kamera` to `fx fy cx cy` w pikselach. `fx` i `fy` są ogniskową, `cx` i `cy` środkiem kadru. Puste pole jest legalne: Model A zostawia je puste, gdy zdjęcie nie miało ekwiwalentu ogniskowej. Cztery liczby z niedodatnim `fx` albo `fy`, zła liczba pól albo tekst zamiast liczby są błędem zapisu. Z takiej ogniskowej nie da się odwrócić macierzy.

Pozostałe linie nagłówka (`szerokosc`, `profil`, `fwhm`, `sigma`, `prog`, `odmowa` Modelu A i reszta) są sprawdzone tylko o tyle, że mają dwukropek i nie powtarzają etykiety. Do rachunku nie wchodzą. Pole `odmowa` z detektora nie jest przepisywane do JSON. Odmowa w grafie mówi wyłącznie o triangulacji.

Do węzłów wchodzi co najwyżej 80 najjaśniejszych wierszy, w kolejności pliku. Biblioteka nie scala par bliższych niż szerokość połówkowa i nie obcina listy do tysiąca. Oba cięcia są po stronie Modelu A, zanim plik powstanie. Cięcie do 80 jest tutaj.

Bit saturacji w wierszu musi być całkowity 0 albo 1. Współrzędne muszą być skończone. Strumień niedodatni albo nieliczbowy pliku nie wywraca: przechodzi do odmowy `zly_strumien`, opisanej niżej.

Znacznik BOM na początku pliku jest ścinany. Dopisują go niektóre edytory na Windowsie, a z nim pierwsza linia nie jest banerem.

## Przebieg jednego kadru

`build_graph` idzie w kolejności, w której późniejszy krok zużywa wynik wcześniejszego.

1. Odczyt. Zły kontrakt kończy się wyjątkiem. Graf nie powstaje i polecenie zwraca kod 2.
2. Strumień. Którykolwiek `flux` niedodatni albo nieliczbowy kasuje cechy całego kadru. Jeden zły logarytm psuje skalę reszty.
3. Cięcie. Zostaje co najwyżej 80 najjaśniejszych wierszy. Percentyl `m10` liczy się tylko z nich.
4. Liczba punktów. Mniej niż trzy i triangulacji się nie buduje. Trójkąt ma trzy wierzchołki. Przy zerze punktów nie ma też percentyla. Przy jednym albo dwóch cechy już są, krawędzi nie ma.
5. Macierz. Pusta, a punktów jest co najmniej trzy: `build_graph` zostawia cechy i `wiersze`, krawędzi nie ma. `focal_trial_graphs` buduje wtedy siedem grafów.
6. Promienie, rzut, triangulacja Delaunaya, kąty. Gdy kierunki nie rozpinają trójkąta, cechy zostają, a odmowa brzmi `zdegenerowany`.

Wygrywa pierwszy powód z tej listy. Dwa punkty i pusta macierz dają `za_malo_punktow`, bo siatki i tak by nie było. Jeden ujemny strumień przy dwóch punktach daje `zly_strumien`, bo wielkości nie ma z czego policzyć.

## Cecha węzła

Dla strumienia liczę wielkość instrumentalną

```text
m = −2,5 log10(flux)
```

Jasna gwiazda ma małe `m`. Surowy `flux` jedzie za czasem naświetlania i ISO. Różnica dwóch wielkości ten czynnik skraca, bo stoi w obu wyrazach:

```text
m_i − m_j = −2,5 log10(flux_i / flux_j)
```

Wspólnym `j` kadru jest `m10`, 10. percentyl wielkości instrumentalnej na zostawionych węzłach, nie na całym pliku. Wielkość instrumentalna to `m = −2,5 log10(flux)` ze strumienia detekcji, nie wielkość katalogowa. Cecha węzła to para

```text
[m − m10, saturacja]
```

Percentyl jest liniowy, jak `numpy.percentile(m, 10, method="linear")`. Przy N próbkach pozycja to `0,1 · (N − 1)` w wielkości uporządkowanej rosnąco, a wartość jest wagą między dwiema sąsiednimi próbkami.

Przykład. Strumienie 1000, 100, 10 i 1 dają wielkości −7,5, −5, −2,5 i 0. Pozycja `0,1 · 3 = 0,3` leży między −7,5 a −5:

```text
m10 = −7,5 + 0,3 · 2,5 = −6,75
```

Cechy wychodzą −0,75, 1,75, 4,25 i 6,75. Jaśniejsza gwiazda ma mniejszą liczbę.

Wielkość rośnie ku słabym gwiazdom, więc 10. percentyl leży po jasnej stronie: 10% gwiazd kadru jest od niego jaśniejszych. To jest ten sam punkt co 90. percentyl strumienia, bo `m = −2,5 log10(flux)` jest funkcją malejącą. Mediana padałaby na liczne słabe detekcje, maksimum na jeden pik, a 90. percentyl wielkości na słaby ogon. Zmiana progu detektora ruszałaby wtedy cechę jasnych gwiazd. Dziesiąty percentyl wielkości tego nie robi.

Bit saturacji przechodzi z pliku Modelu A bez przeliczenia. Jedynka oznacza, że piksel w środku gwiazdy doszedł do maksimum kodu, więc `flux` jest obcięty przez zapis zdjęcia. Najjaśniejsze gwiazdy wchodzą w ten sufit pierwsze. Sam obraz z punktami dalej nie jedzie, więc sieć nie sprawdzi piksela ponownie. Zero jest legalną różnicą jasności, więc obcięcia nie da się poznać z samej cechy `m − m10`.

## Promień piksela

Piksel `(u, v)` dostaje wektor

```text
((u − cx) / fx,  (v − cy) / fy,  1)
```

i jest dzielony przez własną długość. Trzecia składowa przed normalizacją jest jedynką: to płaszczyzna z = 1, czyli rzut środkowy kamery otworkowej. Po normalizacji składowa w głąb zostaje dodatnia. Osie: x w prawo, y w dół, z przed aparat. Układ jest prawoskrętny.

`K` do pliku grafu nie wchodzi. Skala kadru jest jedną ogniskową dla wszystkich gwiazd. Długość w pikselach powtórzyłaby tę ogniskową. Długość kątowa między promieniami od `K` nie zależy, ale też nie wchodzi do wektora: krawędź Delaunaya nie jest kreską figury, a jej długość skacze, gdy wypadnie gwiazda pola. Skalę sprawdza solver.

## Dlaczego siatka jest na kierunkach

Delaunay na pikselach łączy gwiazdy w płaszczyźnie matrycy. Przy polu około 70° skala radialna przy rogu jest wyraźnie inna niż przy osi, bo w rzucie gnomonicznym rośnie jak sec² kąta od osi. Kąt trójkąta narysowanego na pikselach przestaje być kątem na niebie. Sieć uczyłaby się wtedy kształtu matrycy, a solver w dalszej części procedury porównuje kształty na sferze.

Test `test_edges_follow_directions_rather_than_pixels` trzyma sześć gwiazd, na których krawędź `(1, 3)` jest w Delaunayu pikseli i nie ma jej w grafie. Siatka z tego pliku jest siatką kierunków.

## Jak powstaje triangulacja

Promienie leżą na sferze, wszystkie przed kamerą. Delaunay na sferze jest zdefiniowany pustym okręgiem opisanym na sferze. Rzut stereograficzny z bieguna za kamerą, punktu `(0, 0, −1)`, zamienia taki okrąg w okrąg na płaszczyźnie. Wzór dla wektora jednostkowego `(x, y, z)`:

```text
X = x / (1 + z)
Y = y / (1 + z)
```

Biegun rzutu leży po przeciwnej stronie niż gwiazdy. Przy `z > 0` mianownik jest większy od 1, więc żaden punkt kadru nie ucieka do nieskończoności. Planarny Delaunay tych `(X, Y)` jest triangulacją sferyczną. Liczy go Qhull przez `scipy.spatial.Delaunay`.

Dwa obrazy bliższe niż `1e-12` są traktowane jak jeden kierunek. Poniżej tego progu bok trójkąta jest zaokrągleniem float, a kąt przy nim nie jest kątem na niebie. Gwiazdy rozdzielone o tysięczną piksela przy ogniskowej rzędu tysięcy pikseli leżą od tego progu daleko. Odmowa zapada dopiero, gdy dwa wiersze pliku są praktycznie tym samym promieniem.

Punkty na jednej prostej przechodzącej przez środek kadru leżą na wielkim kole przez oba bieguny. Ich rzut jest odcinkiem. Qhull nie ma wnętrza i kadr dostaje odmowę `zdegenerowany`. Cechy jasności zostają.

## Kąty na krawędzi

Dla trzech promieni jednostkowych wierzchołki trójkąta stoją na ich końcach, w punktach przestrzeni trójwymiarowej. Kąt przy gwieździe jest kątem między dwoma bokami tego płaskiego trójkąta. Suma trzech kątów wynosi π, więc kąt przy trzecim wierzchołku jest resztą i do wektora nie wchodzi. Trzymanie go udawałoby czwarty stopień swobody.

Kąt między płaszczyznami wielkich kół, czyli kąt sferyczny przy gwieździe, ma nadmiar równy polu trójkąta na sferze. Suma jest wtedy większa od π. Cztery liczby przestałyby wystarczać. Dlatego w wektorze jest kąt płaski końców promieni, a nie kąt sferyczny. Test trzech gwiazd w rogach kadru o polu około 70° sprawdza, że suma wynosi π. Kąt sferyczny na takim trójkącie by tej równości nie spełnił.

Krawędź wewnętrzna, z trójkątem po obu stronach, ma cztery liczby `[A1, B1, A2, B2]`:

- `A` jest kątem przy początku wiadomości, `B` przy końcu,
- `1` i `2` są dwiema ścianami, nie dwoma końcami.

Wiadomość `i → j` niesie kąt przy `i` jako `A` i kąt przy `j` jako `B`. Sieć skleja stan sąsiada, czyli źródła wiadomości, z tym wektorem. Kąt ma być przy tym sąsiedzie, który nadaje, i przy węźle, który odbiera.

Krawędź otoczki ma jedną ścianę. Wektor to `[A1, B1, −1, −1]`. Wartownik jest liczbą całkowitą. Zero zostałoby kątem trójkąta o polu zero, a otoczka nie jest takim trójkątem. Sieć ma dostać inną liczbę niż kąt.

Każda krawędź jest w pliku dwa razy. Kierunek kanoniczny idzie od mniejszego indeksu do większego i stoi pierwszy. Pary są posortowane po tej parze indeksów, więc kolejność nie zależy od kolejności ścian oddanej przez Qhull.

Trójkąt 1 przy kierunku kanonicznym jest tym, dla którego iloczyn mieszany kierunków (początek, koniec, trzeci wierzchołek) jest dodatni. Iloczyn mieszany jest objętością równoległościanu rozpiętego przez trzy promienie, ze znakiem. Znak mówi, po której stronie płaszczyzny łuku leży trzecia gwiazda. Przy jednej ścianie jest ona trójkątem 1 niezależnie od znaku: drugiego trójkąta nie ma i wartownik i tak zajmuje miejsca `A2`, `B2`. Remis znaku rozstrzyga mniejszy indeks trzeciego wierzchołka, żeby ten sam kadr dał ten sam plik.

Wiadomość powrotna ma `[B1, A1, B2, A2]`. Odwrócenie całej listy dałoby `[B2, A2, B1, A1]` i zamieniło trójkąty miejscami. Kąt przy początku wiadomości ma zostać kątem przy tym wierzchołku. Zamiana końców wewnątrz każdego trójkąta to robi. Oba kierunki wskazują te same trzecie wierzchołki. Zmienia się tylko to, który koniec jest początkiem wiadomości.

Kąty są w radianach. Długość boku do wektora nie wchodzi.

## Odmowa

Gdy graf nie powstaje, `krawedzie` i `katy` są puste, a plik i tak jest zapisywany. Model B na takim pliku nie startuje.

| `odmowa` | Kiedy | Co zostaje w cechach |
| --- | --- | --- |
| `zly_strumien` | którykolwiek `flux` nie jest skończony i dodatni | pusto, `m10` jest `null`, `liczba_wezlow` jest 0 |
| `za_malo_punktow` | mniej niż trzy punkty | policzone; przy zerze punktów pusto i `m10` jest `null` |
| `brak_kamery` | puste `kamera`, punktów co najmniej trzy | policzone |
| `zdegenerowany` | kierunki nie rozpinają trójkąta | policzone |

`liczba_wezlow` jest liczbą wierszy `cechy`. Przy `zly_strumien` cech nie ma, więc licznik jest zerem, choć plik wejściowy mógł mieć punkty. Loader ma stanąć na `odmowa`, a nie dopowiadać węzły.

## Plik wynikowy

Jeden JSON, kontrakt `model_b_graf 1`. Klucze stoją w tej kolejności:

| Pole | Znaczenie |
| --- | --- |
| `format` | zawsze `model_b_graf 1` |
| `odmowa` | pusty napis albo powód z tabeli wyżej |
| `m10` | 10. percentyl wielkości, albo `null` |
| `liczba_wezlow` | liczba wierszy `cechy` |
| `cechy` | `[m − m10, saturacja]` |
| `krawedzie` | `[źródło, cel]` |
| `katy` | `[A1, B1, A2, B2]` w tej samej kolejności co krawędzie |

Fragment poniżej pokazuje układ pól. `m10` i `cechy` są policzone z przykładu strumieni 1000, 100, 10 i 1. Kąty są skrócone do dwóch miejsc i pokazują tylko układ: pierwsza para krawędzi jest otoczką, druga jest krawędzią wewnętrzną. W pliku z programu kąt ma pełną precyzję JSON, a krawędzi jest tyle, ile odda triangulacja.

```json
{
  "format": "model_b_graf 1",
  "odmowa": "",
  "m10": -6.75,
  "liczba_wezlow": 4,
  "cechy": [
    [-0.75, 0],
    [1.75, 1],
    [4.25, 0],
    [6.75, 0]
  ],
  "krawedzie": [
    [0, 1],
    [1, 0],
    [0, 3],
    [3, 0]
  ],
  "katy": [
    [0.84, 0.51, -1, -1],
    [0.51, 0.84, -1, -1],
    [0.62, 1.10, 1.20, 0.39],
    [1.10, 0.62, 0.39, 1.20]
  ]
}
```

Pierwsza para krawędzi jest otoczką: trzeci i czwarty kąt to całkowite `-1`, a kierunek powrotny zamienia `0.84` z `0.51`. Druga para jest krawędzią wewnętrzną: cztery kąty są prawdziwe, a powrót zamienia je wewnątrz każdego trójkąta, bez zamiany trójkątów miejscami.

W pliku nie ma HIP-a, nazwy figury, długości boku ani macierzy. Długość w pikselach dublowałaby skalę, którą solver bierze z ogniskowej. Długość kątowa tej skali nie dubluje, ale do wektora i tak nie wchodzi. Etykiety uczenia zostają w pliku weryfikacji.

## Zapis pomiaru skoków

Bramka trzech warstw z sekcji 4.2 procedury jest plikiem `pomiary/skoki_odcinka.json`, format `pomiar_skokow 1`. Liczy go `python pomiar_skokow.py` na zestawie odbioru: 500 kadrów, ziarno 1. Innego zestawu skrypt nie zapisuje, żeby mediana z kadrów uczących nie weszła w odbiór wag.

Para jest odcinkiem łamanej z pliku weryfikacji, którego oba końce zostały w pliku punktów. Długość jest liczbą krawędzi na najkrótszej ścieżce w grafie z tego pakietu. Mediana wszystkich par wierzchołków jednej figury do pliku nie wchodzi. To rozpiętość figury, a ją składa solver.

Plik ma cztery bloki. `definicja` mówi, co jest parą, a co nią nie jest. `zestaw` wskazuje konfigurację odbioru, katalog western, liczbę kadrów i ziarno. `wynik` ma liczbę odcinków, medianę, dziewięćdziesiąty percentyl, maksimum, udział odcinków o ścieżce co najwyżej 3 oraz rozkład długości. `decyzja` ma trzy warstwy, szerokość 64, agregację sumą i `skrocenie_grafu` równe false, gdy mediana jest nie większa niż 3. Gdy jest większa, `warstwy` jest puste, a `skrocenie_grafu` jest true: warstw się nie dokłada.

Na zbiorze odbioru mediana wynosi 2. Grafu się nie skraca.

## Błąd pliku a odmowa

Odmowa jest kadrem, z którego grafu się nie buduje, i daje JSON. Błąd pliku jest tekstem, który nie jest kontraktem Modelu A, i daje wyjątek oraz kod 2.

Błędem pliku jest: inny baner niż `model_a 1` (także plik weryfikacji, który zaczyna się od `weryfikacja 1`), brak sekcji punktów, `liczba` niezgodna z wierszami albo niecałkowita, powtórzona etykieta nagłówka, wiersz gwiazdy o innej liczbie pól, bit saturacji spoza {0, 1}, nieskończona współrzędna, macierz o złej liczbie pól, z tekstem albo z niedodatnią ogniskową.

## Testy

Z katalogu `modul_ml/triangulacja`:

```text
python -m pytest
```

Testy sprawdzają wzór percentyla na liczbach policzonych ręcznie, priorytet odmów, sumę kątów równą π, znak iloczynu mieszanego przy trójkącie 1, przestawienie wiadomości powrotnej, całkowite `-1`, kolejność kluczy JSON, końce linii LF i kod 2 przy obcym pliku. Osobny test porównuje krawędzie z rzutem stereograficznym wpisanym w teście drugi raz oraz z Delaunayem pikseli. Gdy leży plik `modul_ml/generator_syntetyczny/wyniki/kadry/0001.txt`, dochodzi sprawdzenie tego kadru: liczba węzłów jest mniejsza z dwóch liczb, 80 i liczby punktów, percentyl jest liczony na zostawionych strumieniach, a siatka jest domknięta. Ta kopia zbioru 500 kadrów ziarna 1 tam nie trzyma. Zbiór odbioru zostaje w `serwisy/naprawa/generator_syntetyczny/wyniki`. Brak pliku `0001.txt` w katalogu tej kopii test pomija.

## Wykaz miejsc oznaczonych SPOZA

Linia w tabeli to linia komentarza. Oznaczona reguła stoi w tym komentarzu albo w najbliższej instrukcji pod nim. Wzór został zapisany tutaj według procedury modelu. Nie jest wklejką z cudzego pliku.

| Miejsce | Linia | Źródło | Co przeszło |
| --- | --- | --- | --- |
| `geometry.py` | 29 | procedura modelu, sekcja 3.2 | wartownik −1, bo zero jest legalnym kątem |
| `geometry.py` | 79 | procedura modelu, sekcja 1.4 | promień `K⁻¹ [u, v, 1]` |
| `geometry.py` | 146 | procedura modelu, sekcja 3.2 | wiadomość zwrotna `[B1, A1, B2, A2]` |
| `geometry.py` | 282 | procedura modelu, sekcja 3.2 | krawędź z jedną ścianą `[A1, B1, −1, −1]` |
| `graph.py` | 175 | procedura modelu, sekcja 3.1 | `m = −2,5 log10(flux)`, cecha `m − m10` i bit saturacji |

Poza tymi liniami zostały decyzje wykonawcze, których procedura nie rozpisuje co do funkcji: rzut stereograficzny z bieguna `(0, 0, −1)` jako sposób policzenia Delaunaya na kierunkach, kąt płaski końców promieni jako kąt o sumie π, porządek trójkątów po znaku iloczynu mieszanego oraz cztery teksty odmowy. Qhull jest wołany jako `scipy.spatial.Delaunay`. Algorytm triangulacji zostaje w bibliotece. W tym pakiecie jest wybór płaszczyzny, na którą padają kierunki, i wzór kąta.
