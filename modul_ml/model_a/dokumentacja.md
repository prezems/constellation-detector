# Model A — jak działa kod

To jest kopia w `modul_ml/model_a`. Starszy pakiet `serwisy/model_a` zostaje bez filtru lamp. Ta kopia, po scaleniu par i przed sufitem 1000, zdejmuje gęstą, prawie poziomą linię jasnych punktów. Na zdjęciu z horyzontem latarnie i odbicia bywają jaśniejsze od gwiazd. Taki punkt wchodzi między najjaśniejsze detekcje i zajmuje miejsce, na którym dalsze dopasowanie spodziewa się gwiazdy. Rząd latarni nie jest przy tym jednym szczytem: rozciąga się w poziomie, z małym nachyleniem, przez dużą część szerokości i przez kilka sektorów kadru. Łuk figury tak nie leży. Filtr nie zakłada, że dolna połowa zdjęcia jest horyzontem. Źle wskazany pas wyciąłby prawdziwe gwiazdy, więc gdy po wycięciu zostałoby mniej niż 24 punkty, linia zostaje i zostaje pełna lista. Progi są dobrane tutaj i nazwane w `find.py`: odstęp pary co najmniej 40 pikseli, nachylenie co najwyżej 0,05, pas 8 pikseli wokół prostej, co najmniej 8 punktów, rozpiętość co najmniej 35% szerokości, trzy z sześciu sektorów, szukane wśród 40 najjaśniejszych. Generator syntetyczny lamp nie rysuje.

Pakiet wczytuje zdjęcie, przygotowuje piksele i zwraca listę punktów `(x, y, flux)`. Nie nazywa gwiazdy i nie liczy obrotu nieba. Backend go nie woła wprost. Woła `rozpoznaj_zdjecie` z katalogu `modul_ml`, a ta funkcja woła `load_image` i `analyze_frame`. Strony podglądu w tym module nie ma.

Znacznik `SPOZA` w kodzie oznacza, że dana linia przepisuje wzór ze specyfikacji albo z `model_architecture.md`, powtarza układ z prototypu w tym repozytorium, woła bibliotekę albo używa stałej podręcznikowej. Reszta pliku jest zapisana dla tego modułu. Wykaz jest na końcu.

Prototyp, od którego część detekcji jest zapożyczona, leży w `backend/src/analiza`. Ten pakiet go nie importuje i go nie zmienia.

## Wejście

Wejście zdjęcia to `load_image`, a potem `analyze_frame` w `analyze.py`. `load_image` przyjmuje ścieżkę, bajty całego pliku albo obiekt z metodą `read`. `analyze` łączy oba kroki i też rzuca `SourceError`, gdy krótszy bok ma mniej niż 32 piksele. Wynik `ModelAResult` niesie punkty, rozmiar kadru po orientacji, profil, macierz kamery albo `None`, statystykę progu i pole `refusal`. Pikseli w wyniku nie ma.

`to_text` zamienia wynik na kontrakt opisany niżej. `preview_jpeg` zwraca JPEG kadru po obrocie, bez bloku EXIF. `rozpoznaj_zdjecie` oddaje ten JPEG backendowi, bo współrzędne nakładki są w jego pikselach.

Wywołanie nie trzyma stanu między kadrami. Obiekt `Config` jest zamrożony. Domyślny obiekt `DEFAULT` wolno współdzielić między wątkami, bo detekcja nie zapisuje go z powrotem.

Obcy plik, którego nie da się otworzyć, oraz kadr o krótszym boku poniżej 32 px kończą się wyjątkiem `SourceError`. Obcy profil barwny nie jest błędem odczytu: wynik ma pustą listę punktów i `refusal` równe `profil`. W pliku tekstowym to pole nazywa się `odmowa`.

## Kolejność

`model_architecture.md`, sekcja 1.5, wymaga tej kolejności. Kod jej przestrzega. Samej listy kroków nie ma jako skopiowanego fragmentu.

1. Z pliku brane są tylko tag orientacji i ekwiwalent ogniskowej 35 mm. GPS, kompas, azymut, `XResolution` i `YResolution` nie są czytane. Ogniskowa fizyczna też nie: bez rozmiaru sensora nie daje pola widzenia. Poziomego pola widzenia z pliku kod nie czyta, choć procedura na nie pozwala, gdy wiadomo, że tag jest poziomy.
2. Piksele obraca `ImageOps.exif_transpose`. Układ po obrocie: `x` w prawo, `y` w dół. Plik HEIC i HEIF idzie tą samą drogą. Dekoder HEIF stosuje obrót zapisany w kontenerze (`irot`, `imir`) i oddaje kadr już w układzie wyświetlacza. Tag EXIF powtarza wtedy ten sam obrót i nie jest wykonywany drugi raz. Gdy kontener obrotu nie ma, obowiązuje sam tag, tak jak w JPEG.
3. Macierz `K` jest liczona na tym obróconym kadrze.
4. Kanały przechodzą na wartości 0–1 i przez odwrotną krzywą sRGB. Gdy profil na to nie pozwala, tablica liniowa zostaje pusta.
5. Dopiero `wykryj_na_liniowym` szuka punktów.

## Profil i linearyzacja

`assess_profile` patrzy najpierw na profil ICC, potem na kawałek sRGB, potem na gammę, na końcu na format.

| Sytuacja | Nazwa | Detekcja |
| --- | --- | --- |
| Opis ICC zawiera „display p3” albo „wide color sharing” | `display_p3` | tak, krzywa sRGB |
| Opis ICC zawiera „srgb” albo „iec61966” | `srgb` | tak, krzywa sRGB |
| Inny niepusty opis ICC | pierwszy wyraz opisu | nie, `odmowa: profil` |
| Profil ICC bez odczytanej nazwy | `icc` | nie, `odmowa: profil` |
| Brak ICC, jest kawałek sRGB (typowe PNG zbioru) | `srgb` | tak |
| Brak ICC i brak kawałka sRGB, gamma w okolicy 1,0 (±0,02) | `liniowy` | nie |
| JPEG, PNG, WebP, BMP, HEIF albo pusty format bez profilu | `brak` | tak, przyjęte jako sRGB |
| Inny format bez profilu | nazwa formatu | nie |

Nazwa z ICC nie pochodzi z parsera Little CMS ani Pillow. `opis_icc` czyta tablicę tagów: od bajtu 128 liczba tagów, potem rekordy po 12 bajtów (sygnatura, offset, rozmiar). Dla sygnatury `desc` `_tekst_mluc` czyta albo klasyczny typ `desc` (długość ASCII na bajtach 8–12), albo `mluc` (liczba rekordów, rekord 12 bajtów, tekst UTF-16BE). To jest układ z ICC.1, przepisany w `profil.py`.

Przed krzywą kod całkowity jest dzielony przez maksimum swojego typu. Dla 8 bitów jest to 255, tak jak w sekcji 1.3. Dla szerszego typu całkowitego dzielnik jest maksimum tego typu, nie na sztywno 255.

Krzywa, dla wartości `V` już w zakresie 0–1:

- gdy `V ≤ 0,04045`, wynik to `V / 12,92`,
- w przeciwnym razie `((V + 0,055) / 1,055) ^ 2,4`.

Stałe są z IEC 61966-2-1. Ta sama krzywa idzie na sRGB i na Display P3, bo tak każe sekcja 1.3. Osobnej krzywej P3 tu nie ma. Arytmetyka w `linearyzacja.py` jest zapisana na miejscu. Krótkie funkcje w colour-science i scikit-image wyglądają podobnie, bo wzór jest krótki. Ich plików tu nie ma.

## Macierz kamery

Gdy ekwiwalent 35 mm jest pusty, zerowy albo nie jest liczbą, `K` jest `None`. Detekcja i tak rusza. Brak skali nie jest odmową Modelu A.

Wzór pola, w radianach: `2 * atan(36 / (2 * f_35))`. Dalej `fx = (bok / 2) / tan(pole / 2)`, `fy = fx`, a punkt główny to środek kadru. Piksel jest przyjęty jako kwadratowy. Rozdzielczość druku (72 ppi) do tego wzoru nie wchodzi.

Sekcja 1.4 wiąże 36 mm z szerokością kadru. Ten moduł przypina 36 mm do dłuższego boku po orientacji. Inaczej obrót o 90° zmieniałby `fx`, choć ogniskowa w pikselach zostaje ta sama. Dla ekwiwalentu 24 mm i dłuższego boku 4032 px wychodzi `fx = fy = 2688`. To jest ten sam przykład co w procedurze (około 2690 przy szerokości 4032); różnica bierze się z dokładnego `tan`, nie z innej ogniskowej.

## Detekcja

`wykryj_na_liniowym` dostaje obraz liniowy oraz osobno kody z pliku. Kody służą tylko bitowi saturacji. Finder pracuje na liniowych zliczeniach.

### Mapa, tło, szerokość gwiazdy

Mapa jasności to `min(R, G, B)` każdego piksela. Taką mapę podaje sekcja 2.1 i funkcja `minimum_kanalow` w prototypie. Biała gwiazda zostaje jasna we wszystkich kanałach. Zieleń, słaba w niebieskim, spada.

Gdy `rozmycie_szumu` jest dodatnie (domyślnie 0,55), mapa przechodzi przez `GaussianBlur`. Tego rozmycia nie ma w procedurze ani w prototypie. Zdejmuje szum JPEG zanim tło i finder policzą szczyty.

Tło schodzi siatką `Background2D`: mediana w oczku, obcięcie sigma 3 przez pięć iteracji, filtr siatki 3, gdy oczek jest co najmniej trzy, inaczej 1. Gdy oczko nie mieści się ani razu, odejmowana jest mediana całego kadru. Oczko to `min(128, max(32, krótszy_bok // 24))`, potem jeszcze przycięte do połowy krótszego boku i do co najmniej 8 px. Samo wywołanie `Background2D` jest tym samym układem co `odejmij_tlo` w prototypie. Zakres oczka jest z pomiaru na zdjęciach telefonu. Prototyp brał oczko z krótszego boku podzielonego przez 3, z innym progiem i innym sufitem, i robił do dziesięciu iteracji obcięcia.

Reszta ujemna jest obcinana do zera. Prototyp jej nie obcinał.

FWHM jest medianą szerokości kilku jasnych, okrągłych szczytów. Szczyt musi być lokalnym maksimum w oknie 9 px i leżeć powyżej mediany plus 12 odchyleń. Z profilu poziomego i pionowego, po 8 px w każdą stronę, liczona jest szerokość połówkowa: idzie się od środka, aż wartość spadnie do połowy, a miejsce przejścia jest interpolowane liniowo. Zostają tylko pary, w których stosunek szerokości poziomej do pionowej mieści się w 0,5–2. Potrzeba co najmniej trzech takich szerokości. Inaczej zostaje 3,5 px. Wynik jest przycinany do 1,8–12.

Interpolacja połowy szczytu i szukanie lokalnych maksimów są wzięte z `oszacuj_fwhm` w `backend/src/analiza/detekcja/daostarfinder.py`. Prototyp używał okna 5 px, progu 8 odchyleń, zakresu 1,5–8 i domyślnej 3,0, oraz nie wymagał stosunku szerokości 0,5–2.

Odchylenie nieba w tym szacunku, i później odchylenie obrazu po splocie, liczy `median_and_deviation`: `sigma_clip` przy 3 sigma i pięciu iteracjach, potem mediana i odchylenie standardowe ocalałych próbek. To jest ten sam układ co w pierwszym prototypie, ze zmianą liczby iteracji z 10 na 5.

### Finder

Na reszcie po tle kładzione jest jądro `DAOStarFinder`. Splot liczy `cv2.filter2D`. Odchylenie `sigma` jest liczone poza brzegiem o szerokości połowy jądra, razem z chmurami: piksele chmur nie są wcześniej zerowane. Prototyp zerował maskę koloru i kształtu przed splotem. Tej maski tu nie ma.

`DAOStarFinder` mnoży próg podany w konstruktorze przez współczynnik jądra, zanim porówna go ze splotem. W photutils 3 ten współczynnik nazywa się `rel_err`, wcześniej `relerr`. Żeby cięcie na splocie wypadło przy `threshold_k * sigma`, do findera idzie `(threshold_k * sigma)` podzielone przez ten współczynnik. Ta poprawka i obcięcie brzegu są tym samym pomiarem co w pierwszym prototypie. Źródło photutils nie jest wklejone. Prototyp splot liczył przez `scipy.ndimage.convolve`.

Domyślne `threshold_k` to 5, wartość startowa z sekcji 2.1. Finder dostaje ostrość od 0,2 do 1,0, okrągłość ±1, `exclude_border=True` i pulę 12000 najjaśniejszych kandydatów. Photutils 3 bierze te granice jako `sharpness_range`, `roundness_range` i `n_brightest`. Starsze wydanie brało `sharplo`, `sharphi`, `roundlo`, `roundhi` i `brightest`. Środek gwiazdy w tabeli nazywa się `x_centroid` albo, wcześniej, `xcentroid`. Wartości 0,2, 1,0 i ±1 są domyślne. Węższe cięcie 0,3 i ±0,7 odrzucało gwiazdy na jasnym pasie chmury, zanim weszły do bramki sygnału. Pula 4000 zapełniała się szerokimi szczytami chmur, więc słabsza gwiazda o widocznym środku nie dochodziła do bramek. Samo poluzowanie kształtu na tej krótkiej liście wypychało gwiazdy na części kadrów, dlatego pula i cięcie kształtu idą razem. Algorytm wewnątrz klasy to DAOPHOT Stetsona z 1987 roku, w implementacji photutils. Równań z tamtej pracy tu nie ma.

Punkt ze strumieniem nieliczbowym albo niedodatnim odpada, jak w sekcji 2.2.

### Bramki, których procedura nie podaje

Sam próg `k = 5` na JPEG-u z telefonu wpuszczał szczyty chmur i szumu, bo szum nie jest gaussowski, a gładka chmura zaniża lokalne odchylenie. Dlatego po finderze zostają kolejne bramki. Ich liczby są regułą w `model_architecture.md`, sekcja 2.1, i w `config.py`. Ten dokument mówi, jak kod je wykonuje.

1. Stosunek do lokalnego odchylenia. Od splotu odjęta jest mediana z okna 5 px. Średnia wartość bezwzględna tej różnicy, w oknie `max(31, round(14 * FWHM))` zrobionym nieparzystym, jest mnożona przez 1,4826. To jest stała `1 / Φ⁻¹(0,75)`, którą odchylenie medianowe rozkładu normalnego przelicza się na sigma. Astropy trzyma dłuższą wartość `1.482602218505602`. Tu stoi zaokrąglenie 1,4826, nie kopia tamtej stałej. Lokalne odchylenie nie schodzi poniżej `sigma` całego nieba. Kandydat zostaje, gdy splot w jego pikselu jest co najmniej `local_k` razy większy od tego odniesienia. Domyślnie `local_k` to 25. Obniżenie tego progu dokłada detekcje bez widocznego środka. Gwiazdy z jasnego pasa odzyskuje cięcie kształtu findera i pula 12000, nie ten próg.
2. Barwa. W kole o promieniu 2 px średnia każdego kanału liniowego ma być wyższa od mediany pierścienia o promieniu 7–10 px. Najmniejszy z trzech nadmiarów ma być większy niż `stosunek_barwy` (0,35) razy największy nadmiar. Odpadają pomarańczowy kabel, brązowa chmura i szum jednego kanału. Jasna pomarańczowa gwiazda, która ma nadmiar we wszystkich kanałach, przechodzi.
3. Wydłużenie. Piksele powyżej połowy wysokości lokalnego szczytu dostają macierz kowariancji ważoną jasnością. Stosunek pierwiastków i długość większej osi biorą się z zamkniętego wzoru na pierwiastki macierzy 2×2: przy śladzie `s` i wyznaczniku pod pierwiastkiem `d` większy pierwiastek to `(s + d) / 2`. Wzór jest z wielomianu charakterystycznego. Progi są tutejsze: stosunek osi co najmniej 4 i dłuższa oś co najmniej `1,6 * FWHM` wyrzucają smugę i kabel. Krótka para gwiazd przy jednym FWHM zostaje, bo scalanie jest osobnym krokiem.

Maska zieleni i maska kształtu z `backend/src/analiza/przygotowanie/maska.py` nie zostały przeniesione. Biały top-hat i morfologiczna maska linii były próbowane przy strojeniu i do kodu nie weszły.

### Scalenie i sufit

Każda para bliższa niż jedno FWHM zostaje jednym punktem, tym o większym strumieniu. Porównanie jest ostre: odległość równa FWHM pary nie scala. Reguła jest z sekcji 2.3.

Grupy liczy struktura union-find z kompresją ścieżki. Ten sam szkielet jest w `_zostaw_najjasniejszy_w_skupisku` w prototypie. Prototyp scalał dopiero skupisko co najmniej trzech punktów w promieniu 12 px i zostawiał parę bez zmian. Sekcja 2.3 tę regułę zmienia, i ten moduł idzie za sekcją, nie za prototypem.

Po scaleniu odpada rząd lamp opisany na górze. Potem lista jest przycinana do `sufit` punktów, domyślnie 1000, już posortowana malejąco po `flux`, a przy remisie po `y` i `x`. Mniej niż trzy punkty jest poprawnym wynikiem Modelu A. Procedura mówi, że przy mniej niż trzech punktach nie startuje graf. Tę decyzję podejmuje późniejszy etap, nie ten pakiet.

### Bit saturacji

Dla każdego zostawionego punktu `saturacja` jest 1, gdy którykolwiek kanał pliku w zaokrąglonym centroidzie doszedł do maksimum kodu (255 przy 8 bitach). Znaczenie bitu jest z sekcji 3.1: strumień gwiazdy na suficie kodu jest obcięty i dalszy etap nie zobaczy już piksela. Wybór „którykolwiek kanał” oraz zaokrąglenie współrzędnej są zapisane w `_saturacja`. Wzoru magnitudy `−2,5 log10(flux)` ten pakiet nie liczy. Sekcja 3.1 zostawia go modelowi B.

## Tekst

`to_text` dopisuje do listy `(x, y, flux)` to, czego nie da się odtworzyć bez obrazu i bez EXIF: saturację oraz `K`. Etykiety linii zostają po polsku, bo to jest kontrakt pliku, nie nazwy w kodzie. Format linii jest umową tego modułu, nie fragmentem procedury. Procedura wymaga samych punktów.

Plik jest UTF-8 i kończy się znakiem nowej linii. Nagłówek:

```text
model_a 1
szerokosc: …
wysokosc: …
profil: …
linearyzacja: …
orientacja: …
kamera: fx fy cx cy
fwhm: …
k_progu: …
k_lokalne: …
sigma: …
prog: …
sufit: …
odmowa: …
liczba: …
punkty: x y flux saturacja
```

Pusta macierz to puste pole po `kamera:`. Każdy punkt to cztery liczby: `x` i `y` z czterema miejscami, `flux` w notacji naukowej, saturacja jako 0 albo 1.

## Parametry domyślne

| Pole | Wartość | Skąd |
| --- | --- | --- |
| `threshold_k` | 5 | sekcja 2.1, wartość startowa; w pliku tekstowym etykieta zostaje `k_progu` |
| `ceiling` | 1000 | sekcja 2.2; w pliku tekstowym etykieta zostaje `sufit` |
| `local_k` | 25 | pomiar na zdjęciach telefonu; niżej przybywają detekcje bez gwiazdy w środku. W pliku etykieta zostaje `k_lokalne` |
| `candidate_pool` | 12000 | lista przed bramkami; przy 4000 szczyty chmur wypychały słabsze gwiazdy |
| `noise_blur` | 0,55 | pomiar |
| `sharplo`, `sharphi` | 0,2 i 1,0 | domyślne photutils; węższe 0,3 gubiło gwiazdy na jasnym pasie |
| `roundness_limit` | 1,0 | domyślne photutils, jako ±1; węższe ±0,7 gubiło te same gwiazdy |
| `color_ratio` | 0,35 | pomiar; niżej odpadałaby też pomarańczowa gwiazda |
| `elongation` | 4 | pomiar |
| `fwhm_min`, `fwhm_max`, `fwhm_default` | 1,8, 12, 3,5 | ten sam pomysł co zakres w prototypie, inne liczby |

## Wykaz miejsc oznaczonych `SPOZA`

Linia w tabeli to linia komentarza. Oznaczona reguła stoi w tym komentarzu albo w najbliższej instrukcji pod nim.

### Przepisane ze specyfikacji albo z procedury

Wzór albo numer tagu został zapisany tutaj według źródła. Nie jest wklejką z cudzego pliku.

| Miejsce | Linia | Źródło | Co przeszło |
| --- | --- | --- | --- |
| `preprocess/linearize.py` | 10, 23 | IEC 61966-2-1, powtórzone w procedurze modelu, sekcja 1.3 | próg 0,04045 oraz oba ramiona odwrotnej krzywej sRGB |
| `preprocess/profile.py` | 25 | ICC.1, typy `desc` i `mluc` | układ bajtów nazwy profilu |
| `preprocess/profile.py` | 54 | ICC.1 | tablica tagów od bajtu 128, rekord 12 B |
| `preprocess/camera.py` | 22, 51 | procedura modelu, sekcja 1.4 | pole `2·atan(36/(2·f))` oraz `fx`, `fy`, środek kadru |
| `preprocess/load.py` | 20, 21 | EXIF 2.3 / CIPA DC-008 | numery tagów 274 i 41989 |
| `preprocess/load.py` | 142 | procedura modelu, sekcja 1.3 | przejście kodu na zakres 0–1 |
| `analyze.py` | 25 | procedura modelu, sekcja 1.3 | obcy profil albo obraz liniowy nie wchodzi do findera |
| `config.py` | 26, 28 | procedura modelu, sekcje 2.1 i 2.2 | `threshold_k = 5`, sufit 1000 |
| `detect/find.py` | 254 | procedura modelu, sekcja 2.1 | mapa `min(R, G, B)` |
| `detect/find.py` | 264, 288 | procedura modelu, sekcje 2.1 i 2.2 | próg `k` razy sigma po splocie; odrzut niedodatniego `flux` |
| `detect/find.py` | 314, 316 | procedura modelu, sekcje 2.3 i 2.2 | scalenie pary bliższej niż jedno FWHM, potem sufit |
| `detect/find.py` | 219 | procedura modelu, sekcja 3.1 | bit saturacji przy punkcie |
| `types.py` | 57 | procedura modelu, sekcja 3.1 | znaczenie pola `saturation` |

W `preprocess/camera.py` przy linii 51 jest też odchylenie od procedury: 36 mm jest przypięte do dłuższego boku, nie do aktualnej szerokości.

### Układ zapożyczony z prototypu w tym repozytorium

To nie jest kopia pliku. Sterowanie albo wzór pomiaru powtarza pierwszy prototyp w `backend/src/analiza`, z innymi progami. Opis funkcji nie wymaga otwierania tamtego katalogu: reguła jest w podpisie nad funkcją.

| Miejsce | Linia | Prototyp | Co się różni |
| --- | --- | --- | --- |
| `detect/sky.py` | 15 | `przygotowanie/maska.py`, `mediana_i_odchylenie` | tutaj pięć iteracji `sigma_clip`, tam dziesięć |
| `detect/background.py` | 40 | `przygotowanie/tlo.py`, `odejmij_tlo` | inne oczko; prototyp zwracał też mapę tła |
| `detect/fwhm.py` | 22 | `detekcja/daostarfinder.py`, `_szerokosc_polowy` | inne okno i dodatkowy filtr okrągłości |
| `detect/fwhm.py` | 64 | `detekcja/daostarfinder.py`, `oszacuj_fwhm` | okno 9 zamiast 5, próg 12σ zamiast 8σ |
| `detect/find.py` | 53 | `detekcja/daostarfinder.py`, `_zostaw_najjasniejszy_w_skupisku` | union-find ten sam; reguła odległości jest z sekcji 2.3, nie z progu 12 px i minimum trzech punktów |
| `detect/find.py` | 176, 264 | `detekcja/daostarfinder.py`, `_jadro`, `_sigma_po_splocie` | splot przez OpenCV, nie przez `scipy.ndimage` |
| `detect/find.py` | 254 | `przygotowanie/skalar.py`, `minimum_kanalow` | to samo `np.min` po kanale; wagi BT.709 z prototypu nie są używane |

### Wywołanie biblioteki albo stała podręcznikowa

Wołana jest publiczna funkcja. Jej źródło nie wchodzi do tego pakietu.

| Miejsce | Linia | Biblioteka | Co jest wołane |
| --- | --- | --- | --- |
| `preprocess/load.py` | 105 | Pillow | `ImageOps.exif_transpose`, osiem orientacji EXIF |
| `detect/background.py` | 40 | photutils, astropy | `Background2D`, `MedianBackground`, `SigmaClip` |
| `detect/sky.py` | 15 | astropy | `sigma_clip` |
| `detect/find.py` | 176, 266 | photutils | jądro i `DAOStarFinder`; algorytm w bibliotece to DAOPHOT (Stetson 1987) |
| `detect/find.py` | 208 | stała rozkładu normalnego | 1,4826, nie stała z kodu astropy |
| `detect/find.py` | 158 | algebra macierzy 2×2 | pierwiastki z wielomianu charakterystycznego; progi smugi są tutejsze |

`cv2.GaussianBlur`, `cv2.medianBlur`, `cv2.filter2D` i `scipy.ndimage.uniform_filter` są zwykłymi wywołaniami. Nie mają osobnego znacznika, bo nie przenoszą cudzej reguły detekcji.

## Czego w tym pakiecie nie ma

Nie ma wklejki z zewnętrznego repozytorium gita ani ze Stack Overflow. Nie ma źródeł Little CMS, sampleicc, DAOPHOT-a, colour-science ani scikit-image.

Z prototypu nie przeszły: skracanie dłuższego boku do 2048 px, limit 100 punktów, scalanie tylko skupisk co najmniej trzech punktów, maska zieleni, maska kształtu, wagowa luminancja BT.709 i zwracanie magnitudy z findera.

Z procedury nie są liczone w tym pakiecie: różnica magnitud, graf, promień piksela przez `K⁻¹` i odmowa przy mniej niż trzech punktach. `K` równe `None` nie zatrzymuje findera.
