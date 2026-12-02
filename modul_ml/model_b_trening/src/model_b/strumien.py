"""Grafy zestawu na dysku, po jednym pliku na kadr.

Dwieście tysięcy kadrów z etykietą 88 kolumn nie mieści się w pamięci razem
z optymalizatorem. Triangulacja jest liczona raz. Wynik ląduje w katalogu
`grafy` obok wag, pod tą samą nazwą co plik punktów, z rozszerzeniem `.pt`.
Epoka potem czyta wsad po kilka plików. Indeks w tym katalogu pamięta, które
kadry już powstały, więc przerwane pierwsze przejście wznawia się od braku,
a nie od klatki numer 1.

Podział numerów jest ten sam co w `podzial.py`. Numer podzielny przez 10
zostaje przy progu. Reszta 1 zostaje przy wyborze epoki, także gdy graf
odmówił. Do wag idą pozostałe numery, które graf przyjęły. Odmowa na numerze
uczącym nie wchodzi ani do wagi klas, ani do kroku.
"""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import shutil

import torch

from model_b.loader import FrameSample, load_pair
from model_b.podzial import is_epoch_selection, is_threshold_frame


_POINT_FILE_SUFFIX = ".txt"


@dataclass(frozen=True)
class GraphSplit:
    """Ścieżki trzech ról, już bez trzymania tensorów.

    Kolejność w każdej krotce jest kolejnością numeru kadru. Ta sama
    kolejność stała przy liście w pamięci, więc tasowanie epoki ziarnem
    `ziarno + numer epoki` rozdaje te same wsady.
    """

    learn: tuple[Path, ...]
    select: tuple[Path, ...]
    validate: tuple[Path, ...]


def prepare_graphs(
    frames_dir: Path | str,
    figure_ids: tuple[str, ...],
    *,
    count: int,
    seed: int,
    cache_dir: Path | str,
) -> GraphSplit:
    """Zapisuje brakujące grafy i zwraca ścieżki trzech ról.

    Numeracja plików musi być dokładnie 1..`count`, a ziarno w każdym
    nowo czytanym pliku musi być ziarnem manifestu. Inny zestaw w tym
    samym katalogu grafów, poznany po ziarnie, liczebności albo kolejności
    figur, kasuje katalog i liczy siatkę od nowa. Plik, który już leży
    i jest w indeksie, nie jest liczony drugi raz.
    """

    folder = Path(frames_dir)
    cache = Path(cache_dir)
    points = _point_paths(folder, count)
    token = _figure_token(figure_ids)
    cache.mkdir(parents=True, exist_ok=True)
    index_path = cache / "indeks.txt"
    ok, flags = _read_index(index_path, seed, count, token)
    if not ok and index_path.exists():
        shutil.rmtree(cache)
        cache.mkdir(parents=True, exist_ok=True)
        flags = {}
    if not index_path.exists():
        _write_header(index_path, seed, count, token)
    pending = sum(
        1
        for path in points
        if path.stem not in flags or not (cache / f"{path.stem}.pt").is_file()
    )
    if pending == 0:
        print(f"grafy gotowe {count}", flush=True)
    else:
        print(f"grafy do zapisu {pending}/{count}", flush=True)
    total = len(points)
    with index_path.open("a", encoding="utf-8", newline="\n") as handle:
        for index, path in enumerate(points, start=1):
            stem = path.stem
            graph_path = cache / f"{stem}.pt"
            if stem in flags and graph_path.is_file():
                pass
            else:
                verification = path.with_name(f"{stem}.weryfikacja.txt")
                sample = load_pair(path, verification, figure_ids)
                if sample.seed != seed:
                    raise ValueError(
                        f"Kadr {sample.name} ma ziarno {sample.seed}, a manifest {seed}."
                    )
                if sample.figure_ids != tuple(figure_ids):
                    raise ValueError(f"Kadr {sample.name} ma inną kolejność figur niż katalog.")
                save_graph(graph_path, sample)
                flags[stem] = 1 if sample.refusal else 0
                handle.write(f"{stem} {flags[stem]}\n")
                handle.flush()
                del sample
            if total >= 500 and (index % 1000 == 0 or index == total):
                print(f"graf {index}/{total}", flush=True)
    return _split(points, flags, cache)


def save_graph(path: Path | str, sample: FrameSample) -> None:
    """Zapisuje tensory jednego kadru. Kolejność figur do pliku nie wchodzi.

    Jest jedna dla całego katalogu i dokleja się przy odczycie. Dzięki temu
    osiemdziesiąt osiem nazw nie powtarza się w dwustu tysiącach plików.
    """

    torch.save(
        {
            "number": sample.number,
            "name": sample.name,
            "seed": sample.seed,
            "refusal": sample.refusal,
            "features": sample.features,
            "source": sample.source,
            "target": sample.target,
            "angles": sample.angles,
            "figures": sample.figures,
            "noise": sample.noise,
            "field": sample.field,
        },
        Path(path),
    )


def load_graph(path: Path | str, figure_ids: tuple[str, ...]) -> FrameSample:
    """Czyta jeden plik grafu i dokleja oś figur z katalogu.

    Plik pochodzi z `save_graph`. Cudzego `.pt` tą funkcją się nie otwiera.
    `weights_only` jest wyłączone, bo obok tensorów leżą numer, nazwa i tekst
    odmowy. Oś figur jest argumentem, nie zawartością pliku: każdy kadr
    zestawu ma tę samą kolejność kolumn.
    """

    data = torch.load(Path(path), map_location="cpu", weights_only=False)
    return FrameSample(
        number=int(data["number"]),
        name=str(data["name"]),
        seed=int(data["seed"]),
        refusal=str(data["refusal"]),
        features=data["features"],
        source=data["source"],
        target=data["target"],
        angles=data["angles"],
        figures=data["figures"],
        noise=data["noise"],
        field=data["field"],
        figure_ids=tuple(figure_ids),
    )


def _point_paths(folder: Path, count: int) -> list[Path]:
    """Zwraca pliki punktów 1..count, posortowane numerem, każdy z weryfikacją.

    Plik weryfikacji ma w nazwie słowo `weryfikacja`, więc nie wchodzi do
    tej listy. Brak pary, dziura w numeracji albo numer spoza zakresu
    zatrzymuje trening, zanim powstanie pierwszy graf.
    """

    if not folder.is_dir():
        raise ValueError(f"Nie ma katalogu kadrów: {folder}.")
    by_number: dict[int, Path] = {}
    for path in folder.glob(f"*{_POINT_FILE_SUFFIX}"):
        stem = path.stem
        if not stem.isdigit():
            continue
        number = int(stem)
        if number in by_number:
            raise ValueError("Dwa pliki kadrów dają ten sam numer.")
        verification = path.with_name(f"{stem}.weryfikacja.txt")
        if not verification.is_file():
            raise ValueError(f"Brak pliku weryfikacji dla {path.name}.")
        by_number[number] = path
    expected = set(range(1, count + 1))
    got = set(by_number)
    if got != expected:
        missing = sorted(expected - got)[:5]
        extra = sorted(got - expected)[:5]
        raise ValueError(
            "Pliki kadrów nie pokrywają zakresu 1.."
            f"{count}. Brakujące przykłady: {missing}. "
            f"Numery spoza zakresu: {extra}."
        )
    return [by_number[number] for number in range(1, count + 1)]


def _figure_token(figure_ids: tuple[str, ...]) -> str:
    """Skrót kolejności figur. Zmiana katalogu unieważnia zapisane grafy."""

    text = "\n".join(figure_ids)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_header(path: Path, seed: int, count: int, token: str) -> None:
    """Zapisuje nagłówek indeksu, zanim powstanie pierwszy graf.

    Trzy linie mówią, dla jakiego zestawu są pliki pod spodem. Odczyt,
    który zobaczy inne ziarno, inną liczebność albo inny katalog figur,
    nie dopisze do tego indeksu kadrów z drugiego przebiegu.
    """

    path.write_text(
        f"# ziarno {seed}\n# liczba {count}\n# figury {token}\n",
        encoding="utf-8",
        newline="\n",
    )


def _read_index(path: Path, seed: int, count: int, token: str) -> tuple[bool, dict[str, int]]:
    """Czyta indeks. Pierwszy element jest fałszem, gdy plik opisuje inny zestaw.

    Ostatnia linia bez znaku nowej linii jest urwanym zapisem po przerwaniu
    i jest pomijana. Powtórzony rdzeń bierze ostatnią sztukę: tak wygląda
    dopisanie grafu, którego plik zginął między jednym uruchomieniem a drugim.
    """

    if not path.is_file():
        return False, {}
    raw = path.read_text(encoding="utf-8")
    if raw and not raw.endswith("\n"):
        cut = raw.rfind("\n")
        raw = "" if cut < 0 else raw[: cut + 1]
    seen_seed = None
    seen_count = None
    seen_token = None
    flags: dict[str, int] = {}
    for line in raw.split("\n"):
        if line == "":
            continue
        if line.startswith("# ziarno "):
            seen_seed = int(line.split()[-1])
            continue
        if line.startswith("# liczba "):
            seen_count = int(line.split()[-1])
            continue
        if line.startswith("# figury "):
            seen_token = line.split()[-1]
            continue
        if line.startswith("#"):
            continue
        stem, bit = line.split()
        flags[stem] = int(bit)
    if seen_seed != seed or seen_count != count or seen_token != token:
        return False, {}
    return True, flags


def _split(points: list[Path], flags: dict[str, int], cache: Path) -> GraphSplit:
    """Rozdziela ścieżki grafów na wagi, wybór epoki i próg.

    Kadr uczący z odmową grafu nie trafia do żadnej z trzech list. Nie ma
    wiadomości, więc nie wchodzi do wagi klas ani do kroku. Zostaje na
    dysku, bo plik punktów do zestawu należy, ale Adam go nie widzi.
    """

    learn = []
    select = []
    validate = []
    for path in points:
        number = int(path.stem)
        if path.stem not in flags:
            raise ValueError(f"Indeks grafów nie ma kadru {path.name}.")
        graph = cache / f"{path.stem}.pt"
        if not graph.is_file():
            raise ValueError(f"Brak grafu {graph.name}.")
        if is_epoch_selection(number):
            select.append(graph)
        elif is_threshold_frame(number):
            validate.append(graph)
        elif flags[path.stem] == 0:
            learn.append(graph)
    return GraphSplit(tuple(learn), tuple(select), tuple(validate))
