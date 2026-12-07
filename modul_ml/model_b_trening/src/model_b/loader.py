"""Skleja wiersz grafu z wierszem weryfikacji po indeksie punktu.

Plik punktów `model_a 1` i plik `weryfikacja 1` opisują ten sam kadr.
Generator zapisuje punkty w obu w tej samej kolejności. Triangulacja
buduje graf bez przestawiania tej listy: węzeł i jest punktem i.
Etykieta węzła i jest wierszem detekcji zapisanym w polu `wiersze` grafu.
Po cięciu do 80 najjaśniejszych nie jest już wierszem i.
Innego klucza łączenia nie ma. HIP nie jest kluczem, bo szum HIP nie
ma, a ten sam HIP potrafi należeć do dwóch figur. Pozycja w pliku jest
jednoznaczna.

Do sieci jadą tylko cechy, krawędzie i kąty. Z weryfikacji jadą trzy
tensory etykiet: 88 figur, bit szumu, bit gwiazdy pola. Numer HIP,
rektascensja, deklinacja, wielkość katalogowa, macierz obrotu i pole
`cel` są czytane tylko o tyle, o ile trzeba je minąć albo sprawdzić,
że plik jest kompletny. Do tensora sieci nie wchodzą. `cel` jest figurą,
na którą generator wycelował kadr, a nie zbiorem figur, które na kadrze
wystąpiły. Sąsiad celu też jest jedynką, gdy jego HIP stoi w łamanej.

Wiersze `poza_zbiorem` nie są węzłami. To gwiazdy, których w pliku
punktów nie ma. Doklejenie ich do grafu zrobiłoby etykietę bez detekcji
i rozjechałoby indeksy z plikiem Modelu A.

Kolejność 88 głów jest kolejnością kluczy `constellations` w
`dane/figury_western.json`, polem `source_id`. Plik weryfikacji powtarza
tę listę w linii `figury:`. Różnica na którejkolwiek pozycji jest błędem
pary plików, nie okazją do przestawienia głowy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import math
import re

import torch
from torch import Tensor

import model_b.sciezki  # noqa: F401  (dopisuje src triangulacji, zanim powstanie graf)

from model_b.siec import FIGURE_COUNT, NODE_FEATURES


_POINT_FILE = re.compile(r"^(\d+)\.txt$")
_SCHEMA = "constellation_lab.constellation_lines.v1"
_POINT_HEADER = "punkty: x y flux saturacja hip ra_h dec_deg mag szum gwiazda_pola | figury"


@dataclass
class FrameSample:
    """Jeden kadr po sklejeniu, gotowy do straty albo do puli.

    `number` pochodzi z nazwy pliku, nie z pola `cel`. `name` jest rdzeniem
    nazwy (`0001`) i musi równać się polu `kadr` weryfikacji. `seed` jest
    ziarnem zapisanym w tym pliku. Pętla porównuje je z manifestem.

    `refusal` puste znaczy, że graf ma krawędzie i sieć może liczyć.
    Niepuste jest tekstem odmowy triangulacji (`za_malo_punktow`,
    `brak_kamery`, `zly_strumien`, `zdegenerowany`). Etykiety i tak są
    wypełnione, bo da się powiedzieć, czym punkty były. Strata ich nie
    bierze: bez krawędzi przekaz nie ma czego nieść.

    `features` ma kształt [N, 2], `source` i `target` kształt [E] i typ
    całkowity, `angles` kształt [E, 4]. `figures` ma kształt [N, 88]
    i wartości 0 albo 1. `noise` i `field` mają kształt [N].
    `figure_ids[k]` jest nazwą kolumny k w `figures`.
    """

    number: int
    name: str
    seed: int
    refusal: str
    features: Tensor
    source: Tensor
    target: Tensor
    angles: Tensor
    figures: Tensor
    noise: Tensor
    field: Tensor
    figure_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        """Sprawdza kształty tensorów sklejonego kadru, zanim wejdą do pętli.

        Numer kadru musi być dodatni. Etykieta figur ma 88 kolumn. Cechy
        mają dwie liczby na węzeł. Bity szumu i gwiazdy pola mają tyle
        pozycji, ile jest węzłów. Źródło i cel krawędzi mają tę samą długość.
        """

        if self.number < 1:
            raise ValueError(f"Numer kadru musi być dodatni, a jest {self.number}.")
        if len(self.figure_ids) != FIGURE_COUNT:
            raise ValueError(
                f"Etykieta ma {len(self.figure_ids)} figur, a głowa sieci ma {FIGURE_COUNT}."
            )
        nodes = self.features.shape[0]
        if self.features.ndim != 2 or self.features.shape[1] != NODE_FEATURES:
            raise ValueError("Cechy sklejonego kadru mają mieć kształt [N, 2].")
        if self.figures.shape != (nodes, FIGURE_COUNT):
            raise ValueError("Etykieta figur ma mieć kształt [N, 88] zgodny z liczbą węzłów.")
        if self.noise.shape != (nodes,) or self.field.shape != (nodes,):
            raise ValueError("Bity szumu i gwiazdy pola mają mieć kształt [N].")
        if self.source.ndim != 1 or self.target.shape != self.source.shape:
            raise ValueError("Źródło i cel krawędzi mają być listami tej samej długości.")
        if self.source.dtype != torch.long or self.target.dtype != torch.long:
            raise ValueError("Indeksy krawędzi mają być liczbami całkowitymi.")
        if self.angles.shape != (self.source.shape[0], 4):
            raise ValueError("Kąty mają mieć kształt [E, 4].")
        _binary("figury", self.figures)
        _binary("szum", self.noise)
        _binary("gwiazda_pola", self.field)
        if ((self.noise + self.field) > 1).any():
            raise ValueError("Węzeł ma jedynkę i przy szumie, i przy gwieździe pola.")
        if self.noise.numel() and self.figures[self.noise == 1].sum() != 0:
            raise ValueError("Węzeł szumu ma jedynkę figury.")
        if self.field.numel() and self.figures[self.field == 1].sum() != 0:
            raise ValueError("Gwiazda pola ma jedynkę figury.")
        vertex = (self.noise == 0) & (self.field == 0)
        if vertex.any() and (self.figures[vertex].sum(dim=1) < 1).any():
            raise ValueError("Wierzchołek nie ma żadnej jedynki figury.")


def figure_ids_from_catalog(path: Path | str) -> tuple[str, ...]:
    """Czyta `source_id` w kolejności kluczy kultury western.

    Kolejność kluczy obiektu JSON jest kolejnością głów. Plik nie jest
    listą, więc sortowanie alfabetyczne dałoby inną oś niż generator,
    który idzie po kluczach tak, jak leżą w tekście. Python od 3.7
    zachowuje tę kolejność przy `json.loads`.

    Funkcja nie sprawdza łamanych. To robi generator przy rysowaniu kadru.
    Tutaj wystarczy oś etykiety: 88 identyfikatorów, bez powtórzeń, ze
    schematem `constellation_lab.constellation_lines.v1`. Inny schemat
    byłby innym katalogiem kresek, a wagi są przywiązane do western.
    """

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != _SCHEMA:
        raise ValueError(
            "Katalog kresek ma być kulturą western (constellation_lines.v1). "
            f"Plik {path} ma schemat {data.get('schema')!r}."
        )
    raw = data.get("constellations")
    if not isinstance(raw, dict):
        raise ValueError("W katalogu western pole constellations jest obiektem, nie listą.")
    ids = []
    for key, figure in raw.items():
        source_id = figure.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            raise ValueError(f"{key}: brak source_id.")
        if source_id in ids:
            raise ValueError(f"Powtórzony source_id: {source_id}.")
        ids.append(source_id)
    if len(ids) != FIGURE_COUNT:
        raise ValueError(
            f"Katalog ma {len(ids)} figur, a sieć ma {FIGURE_COUNT} głów. "
            "Szerokości etykiety nie zmienia się w loaderze."
        )
    return tuple(ids)


def load_directory(directory: Path | str, figure_ids: tuple[str, ...]) -> tuple[FrameSample, ...]:
    """Wczytuje wszystkie pary `NNNN.txt` i `NNNN.weryfikacja.txt`.

    Innych plików w katalogu nie bierze. `manifest.txt` nie jest kadrem.
    Plik weryfikacji nie jest plikiem punktów, bo jego nazwa nie jest
    samymi cyframi przed `.txt`. Brak pary jest błędem: kadr bez etykiety
    nie ma straty, a ciche pominięcie zmniejszyłoby zbiór względem manifestu.

    Graf powstaje w tym wywołaniu, z tekstu punktów, przez triangulację.
    Osobnego JSON grafu trening nie wymaga. Drugi zapis tych samych kątów
    mógłby się rozjechać z kodem, który kąty liczy. Jedna funkcja
    `build_graph` zostaje źródłem wiersza grafu.

    Przy co najmniej 500 plikach wypisuje postęp co 500. Mniejszy katalog
    jest milczący, żeby test pary plików nie zaśmiecał wyjścia. Wczytanie
    kilku tysięcy kadrów liczy Delaunaya raz i trzyma tensory do końca
    pętli. Liczenie siatki od nowa w każdej epoce powtarzałoby ten sam
    koszt bez zmiany danych.
    """

    folder = Path(directory)
    if not folder.is_dir():
        raise ValueError(f"Nie ma katalogu kadrów: {folder}.")
    paths = sorted(path for path in folder.glob("*.txt") if _POINT_FILE.match(path.name))
    if not paths:
        raise ValueError(f"W {folder} nie ma plików kadrów o nazwie NNNN.txt.")
    samples = []
    total = len(paths)
    for index, path in enumerate(paths, start=1):
        verification = path.with_name(f"{path.stem}.weryfikacja.txt")
        if not verification.is_file():
            raise ValueError(f"Brak pliku weryfikacji dla {path.name}.")
        samples.append(load_pair(path, verification, figure_ids))
        if total >= 500 and (index % 500 == 0 or index == total):
            print(f"wczytano {index}/{total}", flush=True)
    numbers = [sample.number for sample in samples]
    if len(numbers) != len(set(numbers)):
        raise ValueError("Dwa pliki kadrów dają ten sam numer.")
    samples.sort(key=lambda sample: sample.number)
    return tuple(samples)


def load_pair(
    points_path: Path | str, verification_path: Path | str, figure_ids: tuple[str, ...]
) -> FrameSample:
    """Skleja jedną parę plików. Numer kadru bierze z nazwy, nie z treści.

    Rdzeń `0010` daje numer 10, czyli kadr progu obecności i długości listy.
    Pole `kadr` w weryfikacji musi być tym samym rdzeniem. Para o dwóch
    różnych nazwach jest złożeniem dwóch nieb, nawet gdy liczebność punktów
    przypadkiem się zgadza. Nazwa może mieć więcej niż cztery cyfry, gdy
    zestaw ma więcej niż 9999 kadrów.
    """

    points_file = Path(points_path)
    match = _POINT_FILE.match(points_file.name)
    if match is None:
        raise ValueError(f"Nazwa pliku punktów ma być numerem z rozszerzeniem .txt, a jest {points_file.name}.")
    text = points_file.read_text(encoding="utf-8")
    verification_text = Path(verification_path).read_text(encoding="utf-8")
    return join_texts(
        text,
        verification_text,
        figure_ids,
        number=int(match.group(1)),
        stem=points_file.stem,
    )


def join_texts(
    points_text: str,
    verification_text: str,
    figure_ids: tuple[str, ...],
    *,
    number: int,
    stem: str,
) -> FrameSample:
    """Buduje graf z tekstu punktów i dokleja etykiety z tekstu weryfikacji.

    Najpierw powstaje graf, potem parse obu list punktów. Porównanie
    współrzędnych idzie po parse, nie po surowym tekście: ten sam float
    zapisany z inną liczbą miejsc po przecinku nadal jest tym samym
    punktem. Próg jest ciaśniejszy niż piksel, więc zamiana dwóch gwiazd
    miejscami nie przejdzie. Szczegóły progów są w `join_frame`.
    """

    from triangulacja.graph import build_graph
    from triangulacja.read import read_model_a

    graph = build_graph(points_text)
    parsed = read_model_a(points_text)
    verification = read_verification(verification_text)
    if verification.name != stem:
        raise ValueError(
            f"Plik punktów {stem} ma weryfikację kadru {verification.name}. "
            "To nie jest ta sama para."
        )
    return join_frame(graph, verification, parsed, figure_ids, number)


def join_frame(graph, verification, points: FramePoints, figure_ids: tuple[str, ...], number: int) -> FrameSample:
    """Skleja gotowy graf z już odczytaną weryfikacją.

    Węzeł i grafu dostaje etykietę wiersza `rows[i]` pliku punktów. Po cięciu
    do 80 najjaśniejszych węzeł i nie jest już wierszem i. Sprawdzenia po drodze:

    - lista `figury` w nagłówku jest dokładnie listą `source_id` katalogu,
    - każdy numer wiersza wskazuje punkt, którego x, y, strumień i bit
      saturacji zgadzają się z weryfikacją,
    - bit saturacji w cesze grafu jest tym samym bitem,
    - szum, gwiazda pola i lista figur wykluczają się tak, jak w sekcji 3.3.

    HIP z wiersza jest sprawdzany tylko jako kolumna (`-` albo liczba)
    i odrzucany. Zostawienie go w `FrameSample` dawałoby pętli pokusę,
    żeby podać go sieci. Obiekt, który go nie ma, tej pomyłki nie uniesie.
    """

    if verification.figure_ids != tuple(figure_ids):
        _order_error(verification.figure_ids, tuple(figure_ids))
    if len(points.points) != len(verification.points):
        raise ValueError(
            f"{verification.name}: plik punktów ma {len(points.points)} wierszy, "
            f"weryfikacja {len(verification.points)}."
        )
    rows = tuple(int(index) for index in graph.rows)
    if len(rows) != len(graph.features):
        raise ValueError(
            f"{verification.name}: graf ma {len(graph.features)} węzłów "
            f"i {len(rows)} numerów wierszy."
        )
    if not rows and points.points:
        raise ValueError(
            f"{verification.name}: graf nie ma węzłów, a plik punktów ma {len(points.points)}."
        )
    kept_rows = []
    for node, index in enumerate(rows):
        if index < 0 or index >= len(points.points):
            raise ValueError(f"{verification.name}: węzeł {node} wskazuje wiersz {index}.")
        point = points.points[index]
        row = verification.points[index]
        if not math.isclose(point.x, row.x, rel_tol=0.0, abs_tol=1e-3):
            raise ValueError(
                f"{verification.name}, wiersz {index}: x punktów {point.x}, weryfikacji {row.x}."
            )
        if not math.isclose(point.y, row.y, rel_tol=0.0, abs_tol=1e-3):
            raise ValueError(
                f"{verification.name}, wiersz {index}: y punktów {point.y}, weryfikacji {row.y}."
            )
        if not math.isclose(point.flux, row.flux, rel_tol=1e-5, abs_tol=1e-12):
            raise ValueError(
                f"{verification.name}, wiersz {index}: strumień punktów {point.flux}, "
                f"weryfikacji {row.flux}."
            )
        if int(point.saturation) != row.saturation:
            raise ValueError(
                f"{verification.name}, wiersz {index}: saturacja punktów "
                f"{point.saturation}, weryfikacji {row.saturation}."
            )
        gap, bit = graph.features[node]
        if not math.isfinite(gap):
            raise ValueError(f"{verification.name}, wiersz {index}: cecha jasności nie jest skończona.")
        if int(bit) != row.saturation:
            raise ValueError(
                f"{verification.name}, wiersz {index}: bit w cesze grafu to {bit}, "
                f"a w weryfikacji {row.saturation}."
            )
        _check_label(verification.name, index, row)
        kept_rows.append(row)

    nodes = len(rows)
    figures = torch.zeros((nodes, FIGURE_COUNT), dtype=torch.float32)
    lookup = {figure_id: column for column, figure_id in enumerate(figure_ids)}
    for node, row in enumerate(kept_rows):
        for figure_id in row.figure_ids:
            figures[node, lookup[figure_id]] = 1.0
    features = torch.tensor(list(graph.features), dtype=torch.float32).reshape(nodes, NODE_FEATURES)
    source = torch.tensor([edge[0] for edge in graph.edges], dtype=torch.long)
    target = torch.tensor([edge[1] for edge in graph.edges], dtype=torch.long)
    if graph.angles:
        angles = torch.tensor(graph.angles, dtype=torch.float32)
    else:
        angles = torch.zeros((0, 4), dtype=torch.float32)
    return FrameSample(
        number=number,
        name=verification.name,
        seed=verification.seed,
        refusal=graph.refusal,
        features=features,
        source=source,
        target=target,
        angles=angles,
        figures=figures,
        noise=torch.tensor([row.noise for row in kept_rows], dtype=torch.float32),
        field=torch.tensor([row.field for row in kept_rows], dtype=torch.float32),
        figure_ids=tuple(figure_ids),
    )


@dataclass(frozen=True)
class VerificationPoint:
    """Jeden wiersz sekcji punktów weryfikacji, bez HIP i bez współrzędnych nieba.

    HIP był w pliku i został odrzucony przy parse. Zostają liczby potrzebne
    do sklejenia z grafem (x, y, strumień, saturacja) i etykieta sekcji 3.3.
    """

    x: float
    y: float
    flux: float
    saturation: int
    noise: int
    field: int
    figure_ids: tuple[str, ...]


@dataclass(frozen=True)
class Verification:
    """Nagłówek i punkty pliku `weryfikacja 1`.

    `figure_ids` jest linią `figury:` w kolejności pliku. Odcinki i sekcja
    `poza_zbiorem` nie wchodzą do tego obiektu. Odcinek mówi, które pary
    zostały narysowane w narzucie generatora. Przynależność węzła do figury
    jest listą przy punkcie, także wtedy, gdy drugi koniec odcinka wypadł
    z kadru i odcinka już nie ma.
    """

    name: str
    seed: int
    figure_ids: tuple[str, ...]
    points: tuple[VerificationPoint, ...]


def read_verification(text: str) -> Verification:
    """Czyta kontrakt `weryfikacja 1` do listy punktów w zapisanej kolejności.

    Nagłówek idzie do linii `punkty:`. Potem jest dokładnie tyle wierszy,
    ile mówi `liczba`, a następna treść musi zaczynać sekcję `odcinki:`.
    Dzięki temu wiersz z `poza_zbiorem`, który leży jeszcze dalej, nie
    staje się dodatkowym węzłem, nawet gdy ktoś zwiększy `liczba`.

    Lewa strona wiersza ma 10 kolumn. Kolumna HIP, rektascensji, deklinacji
    i wielkości katalogowej jest sprawdzana co do kształtu (`-` albo liczba),
    żeby przesunięcie kolumn nie wstawiło wielkości widomej w bit szumu.
    Wartości tych czterech kolumn nie są zwracane.
    """

    if text.startswith("\ufeff"):
        text = text[1:]
    lines = text.splitlines()
    if not lines or lines[0].strip() != "weryfikacja 1":
        raise ValueError("To nie jest plik weryfikacji w wersji 1.")
    header: dict[str, str] = {}
    body = lines[1:]
    start = None
    for index, line in enumerate(body):
        if line.startswith("punkty:"):
            if line.strip() != _POINT_HEADER:
                raise ValueError("Sekcja punktów weryfikacji ma inny układ kolumn niż kontrakt.")
            start = index + 1
            break
        header[_header_key(line, header)] = _header_value(line)
    if start is None:
        raise ValueError("Brak sekcji punktów w weryfikacji.")
    for key in ("kadr", "ziarno", "liczba", "figury"):
        if key not in header:
            raise ValueError(f"Weryfikacja nie ma pola {key}.")
    try:
        declared = int(header["liczba"])
        seed = int(header["ziarno"])
    except ValueError as error:
        raise ValueError("Pole liczba albo ziarno nie jest całkowite.") from error
    figure_ids = _split_figures(header["figury"], "nagłówek figur")
    if len(figure_ids) != FIGURE_COUNT:
        raise ValueError(
            f"Nagłówek figur ma {len(figure_ids)} pozycji, a sieć ma {FIGURE_COUNT} głów."
        )
    without_stars = header.get("bez_gwiazd")
    if without_stars is not None and without_stars not in ("tak", "nie"):
        raise ValueError("Pole bez_gwiazd ma być tak albo nie.")
    points = []
    cursor = start
    while cursor < len(body):
        line = body[cursor]
        cursor += 1
        if not line.strip():
            continue
        if line.startswith("odcinki:"):
            break
        points.append(_point_row(line, figure_ids, len(points)))
    else:
        raise ValueError("Po punktach weryfikacji nie ma sekcji odcinki.")
    if len(points) != declared:
        raise ValueError(
            f"Pole liczba mówi {declared}, a przed sekcją odcinków jest {len(points)} wierszy."
        )
    if without_stars == "tak" and any(point.noise != 1 for point in points):
        raise ValueError(
            "Kadr oznaczony bez_gwiazd: tak ma w pliku punktów gwiazdę katalogu. "
            "Zostaje sam szum, żeby głowa obecności dostała osiemdziesiąt osiem zer."
        )
    return Verification(header["kadr"].strip(), seed, figure_ids, tuple(points))


def _binary(name: str, tensor: Tensor) -> None:
    """Sprawdza, że tensor etykiety zawiera tylko 0 i 1.

    Wartość pośrednia nie jest miękką etykietą tej sieci. Procedura daje
    jedynkę albo zero. Połówka przeszłaby przez entropię jak pewność 1/2
    i rozjechała licznik jedynek, z którego bierze się waga.
    """

    if tensor.numel() and not torch.logical_or(tensor == 0, tensor == 1).all():
        raise ValueError(f"Tensor {name} ma wartość inną niż 0 albo 1.")


def _check_label(name: str, index: int, row: VerificationPoint) -> None:
    """Egzekwuje wykluczanie się trzech rodzajów węzła z sekcji 3.3.

    Wierzchołek ma co najmniej jedną figurę oraz zero przy szumie i przy
    gwieździe pola. Gwiazda pola ma jedynkę tylko przy gwieździe pola.
    Szum ma jedynkę tylko przy szumie. Oba bity naraz nie opisują żadnego
    z tych trzech przypadków. Wierzchołek bez figury też nie: samo zero
    na 88 głowach nie mówi, czy węzeł jest szumem, czy gwiazdą pola, i
    właśnie dlatego te dwie głowy istnieją jako osobne jedynki.
    """

    where = f"{name}, wiersz {index}"
    if row.noise not in (0, 1) or row.field not in (0, 1) or row.saturation not in (0, 1):
        raise ValueError(f"{where}: bit ma być 0 albo 1.")
    if row.noise == 1 and row.field == 1:
        raise ValueError(f"{where}: szum i gwiazda pola są ustawione razem.")
    if row.noise == 1 and row.figure_ids:
        raise ValueError(f"{where}: szum ma listę figur.")
    if row.field == 1 and row.figure_ids:
        raise ValueError(f"{where}: gwiazda pola ma listę figur.")
    if row.noise == 0 and row.field == 0 and not row.figure_ids:
        raise ValueError(f"{where}: wierzchołek nie wymienia figury.")


def _order_error(got: tuple[str, ...], expected: tuple[str, ...]) -> None:
    """Podnosi błąd na pierwszej pozycji, na której oś etykiety się różni."""

    if len(got) != len(expected):
        raise ValueError(
            f"Weryfikacja ma {len(got)} figur, katalog {len(expected)}."
        )
    for index, (left, right) in enumerate(zip(got, expected)):
        if left != right:
            raise ValueError(
                "Kolejność figur w weryfikacji różni się od figury_western.json "
                f"na pozycji {index}: plik ma {left}, katalog {right}."
            )
    raise ValueError("Listy figur różnią się, choć pozycja za pozycją wyglądają tak samo.")


def _header_key(line: str, header: dict[str, str]) -> str:
    """Zwraca etykietę przed pierwszym dwukropkiem.

    Dzielenie tylko na pierwszym dwukropku zostawia w wartości dwukropki,
    gdyby się pojawiły. Pusta albo powtórzona etykieta jest błędem: druga
    kopia cicho nadpisałaby listę figur.
    """

    if ":" not in line:
        raise ValueError("Linia nagłówka weryfikacji nie ma dwukropka.")
    key = line.split(":", 1)[0].strip()
    if not key:
        raise ValueError("Linia nagłówka weryfikacji nie ma etykiety.")
    if key in header:
        raise ValueError(f"Powtórzona etykieta weryfikacji: {key}.")
    return key


def _header_value(line: str) -> str:
    """Zwraca tekst za pierwszym dwukropkiem, bez spacji z brzegów."""

    return line.split(":", 1)[1].strip()


def _split_figures(text: str, where: str) -> tuple[str, ...]:
    """Dzieli listę identyfikatorów po średniku. Pusty składnik jest błędem.

    Średnik jest separatorem, bo identyfikator ma spacje (`CON western Ori`).
    Kreska w tym miejscu nie jest identyfikatorem. W nagłówku kreski być
    nie powinno. Przy punkcie kreska oznacza brak figur i jest obsługiwana
    osobno, zanim ta funkcja zostanie wywołana.
    """

    parts = tuple(part.strip() for part in text.split(";"))
    if any(not part or part == "-" for part in parts):
        raise ValueError(f"{where}: pusta pozycja na liście figur.")
    if len(parts) != len(set(parts)):
        raise ValueError(f"{where}: powtórzony identyfikator figury.")
    return parts


def _point_row(line: str, figure_ids: tuple[str, ...], index: int) -> VerificationPoint:
    """Czyta jeden wiersz punktu. Indeks w komunikacie jest numerem węzła.

    Rozdzielacz ` | ` odcina listę figur od liczb. Figury mają spacje
    w identyfikatorze, więc zwykły podział po białych znakach zlałby je
    z kolumnami. Brak rozdzielacza jest błędem układu, nie pustą listą.
    Pusta przynależność jest kreską po rozdzielaczu.
    """

    if " | " not in line:
        raise ValueError(f"Wiersz {index}: brak rozdzielacza ' | ' przed listą figur.")
    left, right = line.split(" | ", 1)
    tokens = left.split()
    if len(tokens) != 10:
        raise ValueError(f"Wiersz {index}: oczekiwano 10 kolumn liczbowych, jest {len(tokens)}.")
    try:
        x = float(tokens[0])
        y = float(tokens[1])
        flux = float(tokens[2])
        saturation = _bit(tokens[3], index, "saturacja")
        _hip_token(tokens[4], index)
        _optional_float(tokens[5], index, "ra")
        _optional_float(tokens[6], index, "dec")
        _optional_float(tokens[7], index, "mag")
        noise = _bit(tokens[8], index, "szum")
        field = _bit(tokens[9], index, "gwiazda_pola")
    except ValueError as error:
        raise ValueError(f"Wiersz {index}: {error}") from error
    listed = () if right.strip() == "-" else _split_figures(right.strip(), f"wiersz {index}")
    known = set(figure_ids)
    for figure_id in listed:
        if figure_id not in known:
            raise ValueError(f"Wiersz {index}: figura {figure_id} nie ma jej w nagłówku.")
    if not math.isfinite(x) or not math.isfinite(y) or not math.isfinite(flux):
        raise ValueError(f"Wiersz {index}: współrzędna albo strumień nie jest skończony.")
    return VerificationPoint(x, y, flux, saturation, noise, field, listed)


def _bit(token: str, _index: int, name: str) -> int:
    """Czyta bit 0 albo 1. Inna liczba nie jest stanem pośrednim.

    Numer wiersza dokleja wołający, razem z nazwą kadru. Tutaj zostaje
    tylko nazwa bitu, żeby komunikat nie powtarzał numeru dwa razy.
    """

    if token not in ("0", "1"):
        raise ValueError(f"{name} ma być 0 albo 1, a jest {token}.")
    return int(token)


def _hip_token(token: str, _index: int) -> None:
    """Sprawdza kolumnę HIP i nic nie zwraca.

    Kreska jest szumem albo gwiazdą bez numeru. Liczba całkowita jest
    numerem katalogowym. Tekst w tej kolumnie znaczy, że kolumny się
    przesunęły. Sam numer nie jest etykietą uczenia: lokalny „drugi
    wierzchołek figury” i pełny HIP należą do solvera, który umie odmówić.
    """

    if token == "-":
        return
    try:
        int(token)
    except ValueError as error:
        raise ValueError("HIP ma być liczbą albo kreską.") from error


def _optional_float(token: str, _index: int, name: str) -> None:
    """Sprawdza, że kolumna katalogowa jest kreską albo liczbą, i ją porzuca.

    Szum nie ma rektascensji. Kreska jest wtedy legalna. Liczba też jest
    legalna przy prawdziwej gwieździe. Ani jedna, ani druga nie wchodzi
    do cechy: wielkość z HYG na wejściu sieci nie występuje.
    """

    if token == "-":
        return
    try:
        value = float(token)
    except ValueError as error:
        raise ValueError(f"{name} ma być liczbą albo kreską.") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} nie jest skończone.")
