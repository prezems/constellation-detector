"""Składa odpowiedź podglądu: listy kandydatów i nakładkę zgodnych figur.

Podgląd nie liczy drugiej sieci. Graf, gdy nie przyszedł gotowy, powstaje
funkcją `build_graph` z pakietu triangulacji. Zdjęcie przechodzi wcześniej
przez detektor punktów. Plik weryfikacji, jeśli jest, służy do pierścieni
prawdziwych wierzchołków. Jego etykiety nie są argumentem `recognize`.
Nakładka powstaje z list i z pliku punktów, po zgodności boków z katalogiem.
"""

import base64
import io
import json
import sys
from pathlib import Path

from model_b.loader import read_verification
from triangulacja import build_graph, read_model_a, render_json
from triangulacja.jasne import JASNE_PUNKTY

from rysunek import dopasuj_nakladke
from rozpoznawanie.odczyt import read_graph
from rozpoznawanie.wagi import load_rules
from rozpoznawanie.wniosek import recognize
from rozpoznawanie.zapis import render_pool


_CACHED = None
_NAMES = None


def zloz_ze_zdjecia(dane: bytes, nazwa: str = "zdjecie.jpg", model=None, rules=None) -> dict:
    """Wykrywa gwiazdy na zdjęciu, buduje graf i zwraca listy oraz kadr do rysunku.

    `dane` są bajtami pliku wybranego na stronie. Obrót według orientacji
    i detekcja są tym samym przebiegiem co model punktów. Z tekstu tej
    detekcji powstaje graf, więc strona nie przysyła triangulacji. Pole
    `obraz` jest kadrem po obrocie, zapisem JPEG bez bloku metadanych,
    w tym samym układzie pikseli co współrzędne punktów. Pole
    `odmowa_detekcji` jest puste, gdy detektor oddał punkty. Napis
    `profil` znaczy, że krzywa jasności pliku nie jest tą, której detektor
    używa, i listy wtedy nie powstają z gwiazd.
    """

    _ensure_model_a()
    from model_a import analyze_frame, load_image, to_text
    from model_a.preprocess.load import preview_jpeg

    image = load_image(io.BytesIO(dane))
    result = analyze_frame(image)
    view = zloz_podglad(punkty=to_text(result), nazwa=nazwa, model=model, rules=rules)
    view["obraz"] = base64.b64encode(preview_jpeg(image)).decode("ascii")
    view["odmowa_detekcji"] = result.refusal
    return view


def _ensure_model_a() -> None:
    """Dopisuje źródła detektora punktów, gdy proces podglądu ich jeszcze nie ma.

    Detektor leży w `modul_ml/model_a/src` i nazywa się pakietem
    `model_a`. Rozpoznawanie samo go nie wstawia, bo polecenie list czyta
    gotowy graf. Podgląd zdjęcia potrzebuje go dopiero tutaj.
    """

    from rozpoznawanie.sciezki import repo_root

    folder = str(repo_root() / "modul_ml" / "model_a" / "src")
    if folder not in sys.path:
        sys.path.insert(0, folder)


def zloz_podglad(
    punkty: str | None = None,
    graf: str | None = None,
    weryfikacja: str | None = None,
    nazwa: str = "pula.json",
    model=None,
    rules=None,
) -> dict:
    """Zwraca plik list oraz punkty do narysowania na płótnie.

    `punkty` jest tekstem listy detekcji. `graf` jest tekstem grafu po
    triangulacji. `weryfikacja` jest tekstem etykiet tego samego kadru.
    Wolno podać samą listę punktów: graf zostanie zbudowany, a pierścieni
    prawdy nie będzie. Wolno podać graf i weryfikację: współrzędne biorą
    się z weryfikacji, a sieć dostaje tylko graf. Liczba węzłów podanego
    grafu musi równać się liczbie punktów albo liczbie wierszy weryfikacji.
    Wynik niesie `tekst` do zapisania, prostokąt kadru, punkty z listą
    figur, które wzięły dany indeks, oraz figury o niepustej liście.
    Przy takiej figurze jest pełna nazwa z katalogu, na przykład Orion.
    Ta nazwa nie wchodzi do `tekst`. Kolejność `figury` zostaje kolejnością
    sieci. Strona może ułożyć przyciski inaczej i nie przepisuje pliku.
    """

    network, frozen = _network(model, rules)
    graph_text = _graph_text(punkty, graf)
    graph = read_graph(graph_text)
    drawing, width, height, truth = _drawing(punkty, weryfikacja)
    _same_count(graph, drawing, punkty is not None and graf is not None, weryfikacja is not None and punkty is None)
    if punkty is not None and weryfikacja is not None:
        _same_detections(punkty, weryfikacja)
    result = recognize(graph_text, network, frozen)
    membership = _membership(result, len(drawing))
    points = []
    for index, point in enumerate(drawing):
        points.append(
            {
                "x": point["x"],
                "y": point["y"],
                "flux": point["flux"],
                "saturacja": point["saturacja"],
                "kandydaci": membership[index],
                "prawdziwe": None if truth is None else list(truth[index]),
            }
        )
    admitted = [
        _preview_figure(figure, _figure_names())
        for figure in result.figures
        if figure.points
    ]
    overlay = []
    if punkty is not None and not result.refusal:
        overlay = dopasuj_nakladke(punkty, result)
    return {
        "tekst": render_pool(result),
        "nazwa": _pool_name(nazwa),
        "odmowa": result.refusal,
        "odmowa_detekcji": "",
        "obraz": None,
        "ma_weryfikacje": truth is not None,
        "szerokosc": width,
        "wysokosc": height,
        "liczba_punktow": len(points),
        "punkty": points,
        "figury": admitted,
        "nakladka": overlay,
    }


def _figure_names() -> dict[str, str]:
    """Zwraca pełną nazwę figury dla jej identyfikatora.

    Czyta pole `name` z katalogu western, raz na proces podglądu. Dla
    identyfikatora `CON western Ori` nazwą jest `Orion`. Ta nazwa służy
    tylko do podpisu i sortowania przycisków na stronie. Nie wchodzi do
    pliku list i nie zmienia kolejności osiemdziesięciu ośmiu figur w
    tamtym pliku. Brak nazwy zostawia sam identyfikator, żeby przycisk
    nadal miał podpis.
    """

    global _NAMES
    if _NAMES is None:
        from rozpoznawanie.sciezki import default_catalog_path

        data = json.loads(default_catalog_path().read_text(encoding="utf-8"))
        names = {}
        for figure in data["constellations"].values():
            identifier = str(figure["source_id"])
            name = str(figure.get("name") or "").strip()
            names[identifier] = name or identifier
        _NAMES = names
    return _NAMES


def _preview_figure(figure, names: dict[str, str]) -> dict:
    """Składa jeden wiersz bocznej listy podglądu.

    Bierze figurę, która ma niepustą listę punktów, i dopisuje pełną
    nazwę z katalogu. Kolejność kluczy jest kolejnością napisów na
    przycisku. Ta funkcja nie sortuje figur. Sortowanie przycisków robi
    strona, po nazwie albo w kolejności pliku, i nie przepisuje zapisu
    list.
    """

    return {
        "identyfikator": figure.identifier,
        "nazwa": names.get(figure.identifier, figure.identifier),
        "gwiazdy_katalogu": figure.catalog_stars,
        "dlugosc_listy": figure.list_length,
        "logistyczna_obecnosci": figure.presence,
        "prog_obecnosci": figure.threshold,
        "liczba_punktow": len(figure.points),
        "indeksy": [item.index for item in figure.points],
    }


def opis_wag() -> dict:
    """Zwraca epokę i progi pliku, z którego ten proces układa listy.

    To jest ten sam odczyt co przy pierwszym kadrze. Strona i start
    serwera pokazują więc plik, który naprawdę pójdzie do sieci, a nie
    osobną ścieżkę wpisaną tylko w podpisie. Brak pliku jest błędem.
    """

    from model_b.pula import presence_class
    from rozpoznawanie.sciezki import default_weights_path

    _model, rules = _network(None, None)
    thresholds = {}
    for stars, threshold in zip(rules.star_counts, rules.thresholds):
        thresholds[str(presence_class(stars))] = threshold
    return {
        "plik": str(default_weights_path()),
        "epoka": rules.epoch,
        "progi": thresholds,
    }


def _network(model, rules):
    """Zwraca podaną sieć albo wczytuje wagi raz na proces podglądu.

    Drugie wywołanie bez argumentów nie czyta pliku wag od nowa. Podgląd
    ogląda ten sam zamrożony stan przy każdym kadrze. Test może podać
    własną parę, a wtedy plik wag nie jest ruszany.
    """

    global _CACHED
    if model is not None or rules is not None:
        if model is None or rules is None:
            raise ValueError("Sieć i reguły wag podaje się razem albo wcale.")
        return model, rules
    if _CACHED is None:
        _CACHED = load_rules()
    return _CACHED


def _graph_text(punkty: str | None, graf: str | None) -> str:
    """Wybiera tekst grafu: podany plik albo graf zbudowany z listy punktów.

    Samą weryfikację odrzuca, bo nie ma w niej kątów krawędzi. Podany graf
    nie jest przeliczany, nawet gdy obok jest lista punktów. Sprawdzenie,
    czy ta lista ma tyle samo wierszy, robi dopiero porównanie liczby węzłów.
    """

    if graf is not None:
        return graf
    if punkty is None:
        raise ValueError(
            "Brakuje grafu po triangulacji albo listy punktów, z której da się go zbudować."
        )
    return render_json(build_graph(punkty))


def _drawing(punkty: str | None, weryfikacja: str | None):
    """Ustala współrzędne rysunku, prostokąt kadru i prawdziwe figury wierszy.

    Lista punktów wygrywa jako źródło pikseli, bo to ona jest detekcją.
    Weryfikacja wchodzi na jej miejsce tylko wtedy, gdy listy punktów nie
    podano. Prawdziwe figury są krotką identyfikatorów na wiersz albo brakiem
    wartości, gdy pliku weryfikacji nie ma. Brak obu plików zostawia graf
    bez miejsca na płótnie: sam graf nie niesie pikseli.
    """

    if punkty is not None:
        frame = read_model_a(punkty)
        rows = [
            {
                "x": point.x,
                "y": point.y,
                "flux": point.flux,
                "saturacja": int(point.saturation),
            }
            for point in frame.points
        ]
        header = _header(punkty)
    elif weryfikacja is not None:
        verification = read_verification(weryfikacja)
        rows = [
            {
                "x": point.x,
                "y": point.y,
                "flux": point.flux,
                "saturacja": int(point.saturation),
            }
            for point in verification.points
        ]
        header = _header(weryfikacja)
    else:
        raise ValueError(
            "Graf nie niesie współrzędnych pikseli. Do rysunku potrzebna jest "
            "lista punktów albo plik weryfikacji."
        )
    truth = None
    if weryfikacja is not None:
        verification = read_verification(weryfikacja)
        if len(verification.points) != len(rows):
            raise ValueError(
                f"Weryfikacja ma {len(verification.points)} wierszy, a rysunek {len(rows)}."
            )
        truth = tuple(point.figure_ids for point in verification.points)
    width, height = _frame_size(header, rows)
    return rows, width, height, truth


def _same_count(graph, drawing, both_files: bool, graph_with_verification_only: bool) -> None:
    """Porównuje liczbę węzłów z liczbą punktów, gdy użytkownik podał oba pliki.

    Graf zbudowany w tym module z tej samej listy nie jest drugim źródłem,
    więc różnica liczby cech przy odmowie złego strumienia nie jest błędem
    pary plików. Podany graf i podana lista albo podana weryfikacja muszą
    mieć tę samą liczbę wierszy. Inna liczba znaczy dwa różne kadry.
    """

    if not both_files and not graph_with_verification_only:
        return
    # Graf z tej samej listy ma albo wszystkie punkty, albo 80 najjaśniejszych.
    # Inna liczba znaczy dwa różne kadry, nie to cięcie.
    full = len(drawing)
    cut = min(JASNE_PUNKTY, full)
    nodes = len(graph.features)
    if nodes != full and nodes != cut:
        raise ValueError(
            f"Graf ma {nodes} węzłów, a rysunek {full} punktów."
        )
    if any(row < 0 or row >= full for row in graph.rows):
        raise ValueError(
            f"Graf wskazuje wiersz spoza rysunku o {full} punktach."
        )


def _same_detections(punkty: str, weryfikacja: str) -> None:
    """Sprawdza, że weryfikacja opisuje te same detekcje co lista punktów.

    Próg współrzędnej to jedna tysięczna piksela, a próg strumienia jest
    względny. To jest luz zapisu dziesiętnego, nie zgoda na zamianę gwiazd.
    Bit saturacji musi być ten sam. Etykieta figury do tego porównania nie
    wchodzi: wolno jej być różną, bo właśnie ją rysunek ma pokazać obok
    list sieci.
    """

    frame = read_model_a(punkty)
    verification = read_verification(weryfikacja)
    if len(frame.points) != len(verification.points):
        raise ValueError(
            f"Lista punktów ma {len(frame.points)} wierszy, "
            f"weryfikacja {len(verification.points)}."
        )
    for index, (point, row) in enumerate(zip(frame.points, verification.points)):
        if abs(point.x - row.x) > 1e-3 or abs(point.y - row.y) > 1e-3:
            raise ValueError(
                f"Wiersz {index}: piksel listy punktów i weryfikacji się różni."
            )
        scale = max(abs(point.flux), abs(row.flux), 1e-12)
        if abs(point.flux - row.flux) / scale > 1e-5:
            raise ValueError(f"Wiersz {index}: strumień listy punktów i weryfikacji się różni.")
        if int(point.saturation) != int(row.saturation):
            raise ValueError(f"Wiersz {index}: bit saturacji listy punktów i weryfikacji się różni.")


def _membership(result, count: int) -> list[list[str]]:
    """Zwraca dla każdego punktu nazwy figur, których lista go zawiera.

    Figura niewpuszczona ma pustą listę, więc do tego spisu nie wchodzi.
    Jeden punkt może należeć do kilku list, bo wyjścia figur nie wykluczają
    się nawzajem. Kolejność nazw jest kolejnością wyjść sieci.
    """

    found = [[] for _ in range(count)]
    for figure in result.figures:
        for point in figure.points:
            if point.index < 0 or point.index >= count:
                raise ValueError(
                    f"Lista figury {figure.identifier} ma indeks {point.index}, "
                    f"a punktów rysunku jest {count}."
                )
            found[point.index].append(figure.identifier)
    return found


def _header(text: str) -> dict[str, str]:
    """Czyta pary etykieta i wartość do linii rozpoczęcia punktów.

    Szerokość i wysokość leżą w tym nagłówku. Reszta pól do rysunku nie
    wchodzi. Powtórzona etykieta zostawia pierwszą wartość: pełną kontrolę
    nagłówka robi odczyt listy punktów albo odczyt weryfikacji, wołany
    osobno, i tam powtórzenie jest błędem.
    """

    header = {}
    lines = text.splitlines()
    for line in lines[1:]:
        if line.startswith("punkty:"):
            break
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        header.setdefault(key.strip(), value.strip())
    return header


def _frame_size(header: dict[str, str], rows: list[dict]) -> tuple[float, float]:
    """Zwraca szerokość i wysokość kadru w pikselach.

    Dodatnie pola nagłówka wygrywają, bo punkt przy brzegu ma leżeć na
    prostokącie zdjęcia, a nie na obwiedni samych gwiazd. Gdy pól nie ma,
    bok jest o jeden większy od najdalszej współrzędnej, a przy pustej
    liście zostaje jedynka, żeby płótno miało dodatni rozmiar.
    """

    width = _positive(header.get("szerokosc"))
    height = _positive(header.get("wysokosc"))
    if width is None:
        width = max((point["x"] for point in rows), default=0.0) + 1.0
    if height is None:
        height = max((point["y"] for point in rows), default=0.0) + 1.0
    return width, height


def _positive(value: str | None) -> float | None:
    """Zwraca dodatnią liczbę z tekstu nagłówka albo brak, gdy tekst się nie nadaje.

    Puste pole, tekst i liczba niedodatnia odpadają. Rysunek wtedy bierze
    obwiednię punktów zamiast udawać prostokąt o boku zero.
    """

    if value is None or value == "":
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if number <= 0.0:
        return None
    return number


def _pool_name(nazwa: str) -> str:
    """Zamienia nazwę pliku wejściowego na nazwę zapisu list, bez katalogu.

    `0001.json` i `0001.txt` stają się `0001.pula.json`. Pusta nazwa dostaje
    zapasowe `pula.json`, żeby przeglądarka miała co wpisać w pobieranie.
    """

    stem = Path(nazwa or "").name
    if not stem or stem in (".", ".."):
        return "pula.json"
    return Path(stem).stem + ".pula.json"
