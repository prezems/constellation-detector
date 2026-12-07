"""Odczyt grafu zapisanego przez triangulację.

Plik grafu jest tekstem w zapisie obiektów, w kontrakcie o nazwie
`model_b_graf 1`. Niesie cechę każdego węzła, skierowane krawędzie i cztery
kąty na każdej krawędzi. Współrzędnych piksela tu nie ma: zostały zużyte
przy budowie kierunków, zanim powstały kąty. Numeru katalogowego gwiazdy
też nie ma. Ten odczyt niczego nie liczy od nowa i nie uruchamia sieci.

Odmowa zapisana w pliku jest poprawnym wynikiem triangulacji. Ten moduł
ją oddaje dalej. Uszkodzony tekst, obca nazwa kontraktu albo krawędź
wskazująca poza listę węzłów kończy się błędem wartości, bo z takiego
zapisu nie da się złożyć tych samych tablic, które widział trening.
"""

import json
import math
from dataclasses import dataclass

import rozpoznawanie.sciezki  # noqa: F401  (dopisuje triangulację, zanim powstanie import jej nazw)
from triangulacja.graph import BAD_FLUX, DEGENERATE, GRAPH_FORMAT, NO_CAMERA, TOO_FEW


_REFUSALS = frozenset((TOO_FEW, NO_CAMERA, BAD_FLUX, DEGENERATE))


@dataclass(frozen=True)
class GraphRecord:
    """Jeden graf albo odmowa triangulacji, już sprawdzona co do kształtu.

    `refusal` jest pustym napisem, gdy krawędzie powstały. Inaczej jest jedną
    z czterech nazw, które triangulacja wpisuje do pola odmowy: za mało
    punktów, brak kamery, zły strumień albo siatka zdegenerowana.
    `features` to pary (różnica wielkości instrumentalnej wobec dziesiątego
    percentyla, bit saturacji), w kolejności węzłów. `rows` mówi, który
    wiersz pliku detekcji jest tym węzłem. Po cięciu do 80 najjaśniejszych
    nie jest to numer węzła. `edges` to pary (źródło wiadomości, cel
    wiadomości) i wskazują węzeł, nie wiersz detekcji. `angles` jest z nimi
    równoliczne i trzyma cztery kąty krawędzi, z wartownikiem minus jeden
    tam, gdzie drugiej ściany nie ma.
    """

    refusal: str
    features: tuple[tuple[float, int], ...]
    edges: tuple[tuple[int, int], ...]
    angles: tuple[tuple[float, float, float, float], ...]
    rows: tuple[int, ...]


def read_graph(text: str) -> GraphRecord:
    """Czyta tekst kontraktu `model_b_graf 1` i zwraca tablice do sieci.

    Najpierw zdejmuje znacznik porządku bajtów, który dopisują niektóre
    edytory, potem czyta zapis obiektów. Sprawdza nazwę kontraktu, zgodność
    liczby węzłów z listą cech, zgodność liczby krawędzi z listą kątów oraz
    to, że każdy koniec krawędzi wskazuje istniejący węzeł. Puste pole odmowy
    przy pustej liście krawędzi jest błędem pliku: triangulacja w takiej
    sytuacji wpisuje nazwę odmowy, a sieć bez krawędzi nie ma czego nieść.

    Nieznane klucze są pomijane. Brak klucza, który ten kontrakt wymienia,
    jest błędem. Funkcja nie buduje triangulacji drugi raz.
    """

    if text.startswith("\ufeff"):
        text = text[1:]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Plik grafu nie jest poprawnym zapisem obiektów: {error}.") from error
    if not isinstance(payload, dict):
        raise ValueError("Plik grafu ma być obiektem, a jest inną wartością.")
    if payload.get("format") != GRAPH_FORMAT:
        raise ValueError(
            f"Plik grafu ma mieć format {GRAPH_FORMAT}, a ma {payload.get('format')!r}."
        )
    refusal = _refusal(payload.get("odmowa"))
    features = _features(payload.get("cechy"))
    rows = _rows(payload.get("wiersze"), len(features))
    edges = _edges(payload.get("krawedzie"), len(features))
    angles = _angles(payload.get("katy"), len(edges))
    declared = payload.get("liczba_wezlow")
    if not isinstance(declared, int) or isinstance(declared, bool):
        raise ValueError("Pole liczba_wezlow ma być liczbą całkowitą.")
    if declared != len(features):
        raise ValueError(
            f"Pole liczba_wezlow mówi {declared}, a cech jest {len(features)}."
        )
    if refusal == "" and not edges:
        raise ValueError(
            "Graf bez odmowy nie ma krawędzi. Triangulacja w takiej sytuacji "
            "wpisuje powód odmowy, a sieć nie startuje na pustej liście wiadomości."
        )
    if refusal != "" and edges:
        raise ValueError(
            "Graf z odmową ma też krawędzie. Triangulacja przy odmowie zostawia "
            "listę krawędzi pustą."
        )
    return GraphRecord(refusal, features, edges, angles, rows)


def _refusal(value) -> str:
    """Zwraca pusty napis albo jedną z czterech nazw odmowy triangulacji.

    Inny tekst byłby powodem, którego ten etap nie umie powtórzyć. Zamiast
    zgadywać, czy sieć ma ruszyć, odczyt się zatrzymuje.
    """

    if not isinstance(value, str):
        raise ValueError("Pole odmowy ma być tekstem.")
    if value != "" and value not in _REFUSALS:
        raise ValueError(f"Nieznana odmowa triangulacji: {value}.")
    return value


def _rows(value, count: int) -> tuple[int, ...]:
    """Sprawdza pierwotne numery wierszy detekcji, po jednym na węzeł.

    Numer jest całkowity i nieujemny. Powtórzenie znaczyłoby, że dwie
    pozycje sieci są tą samą gwiazdą. Brak pola jest błędem: bez niego
    lista kandydatów wpisałaby numer węzła po cięciu, a solver szuka
    wiersza w pełnym pliku punktów.
    """

    if not isinstance(value, list):
        raise ValueError("Pole wiersze ma być listą.")
    if len(value) != count:
        raise ValueError("Pole wiersze ma mieć tyle numerów, ile węzłów.")
    rows: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError("Numer wiersza detekcji nie jest całkowity.")
        rows.append(item)
    if len(set(rows)) != len(rows):
        raise ValueError("Numer wiersza detekcji powtórzył się.")
    return tuple(rows)


def _features(value) -> tuple[tuple[float, int], ...]:
    """Sprawdza listę cech i zwraca pary różnicy wielkości oraz bitu.

    Każda cecha ma dwie liczby. Pierwsza jest skończoną różnicą wielkości
    instrumentalnej. Druga jest bitem saturacji, dokładnie zerem albo
    jedynką. Połówka znaczyłaby, że kolumna nie jest bitem z detekcji.
    """

    if not isinstance(value, list):
        raise ValueError("Pole cechy ma być listą.")
    rows = []
    for index, row in enumerate(value):
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"Cecha węzła {index} nie ma dwóch liczb.")
        gap = _finite(row[0], f"Różnica wielkości węzła {index}")
        if isinstance(row[1], bool) or not isinstance(row[1], (int, float)):
            raise ValueError(f"Bit saturacji węzła {index} nie jest liczbą.")
        if float(row[1]) not in (0.0, 1.0):
            raise ValueError(f"Bit saturacji węzła {index} ma być 0 albo 1.")
        rows.append((gap, int(row[1])))
    return tuple(rows)


def _edges(value, node_count: int) -> tuple[tuple[int, int], ...]:
    """Sprawdza listę krawędzi i zwraca pary indeksów źródła oraz celu.

    Oba końce muszą być całkowite i mieścić się w liczbie węzłów. Krawędź
    poza listą rozjechałaby sumę wiadomości: sieć dodałaby wektor do
    nieistniejącego wiersza albo czytałaby sąsiada, którego nie ma.
    """

    if not isinstance(value, list):
        raise ValueError("Pole krawedzie ma być listą.")
    rows = []
    for index, row in enumerate(value):
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"Krawędź {index} nie ma dwóch indeksów.")
        source = _index(row[0], node_count, f"Źródło krawędzi {index}")
        target = _index(row[1], node_count, f"Cel krawędzi {index}")
        rows.append((source, target))
    return tuple(rows)


def _angles(value, edge_count: int) -> tuple[tuple[float, float, float, float], ...]:
    """Sprawdza kąty i zwraca czwórki równoliczne z krawędziami.

    Każdy wiersz ma cztery skończone liczby. Wartownik minus jeden jest
    legalny: oznacza brak drugiej ściany przy krawędzi otoczki. Nieskończona
    wartość nie jest kątem i nie może wejść do sieci.
    """

    if not isinstance(value, list):
        raise ValueError("Pole katy ma być listą.")
    if len(value) != edge_count:
        raise ValueError(
            f"Kątów jest {len(value)}, a krawędzi {edge_count}."
        )
    rows = []
    for index, row in enumerate(value):
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError(f"Kąty krawędzi {index} nie mają czterech liczb.")
        rows.append(tuple(_finite(item, f"Kąt krawędzi {index}") for item in row))
    return tuple(rows)


def _finite(value, where: str) -> float:
    """Zwraca skończoną liczbę zmiennoprzecinkową albo zgłasza błąd miejsca.

    Wartość logiczna jest w tym zapisie osobnym typem i nie liczy się jako
    zero ani jedynka. Tekst i brak wartości też nie są liczbą kąta ani
    różnicy wielkości.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} nie jest liczbą.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{where} nie jest skończona.")
    return number


def _index(value, node_count: int, where: str) -> int:
    """Zwraca indeks węzła albo zgłasza błąd, gdy wskazuje poza listę.

    Liczba zmiennoprzecinkowa z częścią ułamkową nie jest indeksem wiersza.
    Indeks ujemny owijałby się na koniec listy przy części odczytów, więc
    tutaj jest odrzucany, a nie zamieniany na węzeł z drugiego końca.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where} nie jest liczbą całkowitą.")
    if value < 0 or value >= node_count:
        raise ValueError(
            f"{where} ma indeks {value}, a węzłów jest {node_count}."
        )
    return value
