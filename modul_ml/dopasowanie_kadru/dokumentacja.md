# Geometria kadru

Ten pakiet liczy promienie z pikseli, czyta katalog kresek i katalog gwiazd, trzyma indeks trójkątów i składa obrót Wahby. Obrót Wahby jest jedną macierzą obrotu złożoną z par kierunków. Rysunek nakładki, pakiet `nakladka`, importuje stąd te funkcje. Backend tego pakietu nie woła. Woła `rozpoznaj_zdjecie` z katalogu `modul_ml`.

Zdjęcie nie woła funkcji `match_frame`. Ta funkcja jest drugą drogą: czyta gotowy plik detekcji i gotowy plik list, szuka ogniskowej z trójkąta nawet wtedy, gdy plik nie ma macierzy kamery, zamyka pozę gwiazdami pola i zapisuje plik `nakladka 1`. Na zdjęciu ucznia ta droga nie idzie. Zostaje w kodzie, bo testy geometrii ją sprawdzają. Jej pełny opis, łącznie ze stroną podglądu na porcie 8770, jest w `dokumentacja_obsoleted.md` obok. Tej strony w tym module nie ma.

## Co rysunek stąd bierze

- `geometria.py` — promień z piksela, rzut kierunku z powrotem na piksel, skala ogniskowej, znak orientacji trójkąta, długości boków.
- `indeks.py` — zapytanie o trójkąt o tych samych stosunkach boków i o trójkąt o tych samych długościach boków.
- `katalog.py` — 88 figur zachodnich z `dane/figury_western.json` oraz gwiazdy jaśniejsze niż 6,5 wielkości widomej z `dane/hyg_v42.csv`. Wielkość widoma jest mniejsza dla jaśniejszej gwiazdy. Numer HIP jest numerem katalogu Hipparcosa.
- `obrot.py` — obrót Wahby i kąt między dwiema macierzami.
- `progi.py` — okno dwunastu minut łuku, okno dwudziestu minut na boku, okno stosunku boków, próg jednego stopnia między obrotami.
- `sciezki.py` — ścieżki do obu katalogów, liczone od korzenia repozytorium.

Układ pikseli jest układem po obrocie według EXIF (Exchangeable Image File Format, wymienny format metadanych zdjęcia). Oś x rośnie w prawo, oś y w dół. Promień piksela `(u, v)` przy macierzy `(fx, fy, cx, cy)` to `((u − cx) / fx, (v − cy) / fy, 1)`, potem wektor jednostkowy. Rzut z powrotem to `x = fx · X / Z + cx`, `y = fy · Y / Z + cy`. Gwiazda o `Z` niedodatnim jest za aparatem i nie jest rysowana.

## Testy

Z katalogu `modul_ml/dopasowanie_kadru`: `python -m pytest`. Test, który czyta kadr zbioru odbioru, jest pomijany, bo tych plików w tym module nie ma. Kadry uczące leżą w `modul_ml_testy/generator_syntetyczny/wyniki_uczenie`.
