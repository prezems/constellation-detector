"""Zestaw kadrów, w którym figury western wychodzą równo często.

Jeden kadr celuje w jedną figurę. Gdyby środek nieba był jednostajny na
sferze, Hydra i Orion wpadałyby w pole o wiele częściej niż Mikroskop albo
Kompas. Sieć dostałaby wtedy dużo przykładów dużych figur i prawie wcale
małych. Dlatego najpierw rozdzielane są cele, a dopiero potem losowany jest
środek przy gwieździe tego celu.

Pliki lecą do katalogu `kadry`. Obok powstaje `manifest.txt` z udziałami
budżetu i z liczebnością celów. Ponowne uruchomienie do tego samego katalogu
kasuje poprzednie pliki `*.txt` w `kadry` i pisze manifest od nowa. Innych
plików w katalogu nadrzędnym nie rusza.
"""

import math
from pathlib import Path

import numpy as np

from generator_syntetyczny.files import (
    ManifestTally,
    format_manifest,
    render_frame_text,
    render_verification_text,
)
from generator_syntetyczny.frame import (
    FIELD_MAX_DEG,
    FIELD_MIN_DEG,
    check_field_bounds,
    make_frame,
)


def usable_targets(stars, figures):
    """Dzieli figury na te, które mają gwiazdę w załadowanym katalogu, i resztę.

    Przy limicie 6,5 mag lista pominiętych jest pusta: każdy wierzchołek
    western jest jaśniejszy. Przy ostrzejszym limicie figura bez ani jednej
    gwiazdy nie może być celem, bo nie ma w co wycelować. Zostaje w nagłówku
    `figury` pliku weryfikacji, na swojej pozycji, z samymi zerami. Wymiar
    etykiety nadal jest 88.
    """

    usable = []
    skipped = []
    for figure_id, hips in zip(figures.ids, figures.vertex_hips):
        if any(hip in stars.hip_row for hip in hips):
            usable.append(figure_id)
        else:
            skipped.append(figure_id)
    return usable, skipped


def spread_targets(figure_ids, count: int, rng) -> list:
    """Rozdaje cele tak, żeby liczebności różniły się co najwyżej o jeden.

    Najpierw każda figura dostaje tyle samo pełnych powtórzeń. Reszta kadrów,
    krótsza niż liczba figur, idzie do wylosowanych figur po jednej. Potem
    kolejność całego zestawu jest tasowana. Bez tego tasowania pliki szłyby
    seriami tej samej figury, w kolejności zależnej od pierwszego przetasowania
    listy, i podgląd pierwszych kadrów nie pokazywałby rozrzutu po niebie.

    Losowanie środka nie wyrównuje figur samo. Ta funkcja jest tym wyrównaniem.
    """

    if count < 1:
        raise ValueError("Liczba kadrów musi być dodatnia.")
    ids = list(figure_ids)
    if not ids:
        raise ValueError("Nie ma figury, w którą da się wycelować kadr.")
    rng.shuffle(ids)
    full = count // len(ids)
    extra = count % len(ids)
    picks = []
    for _ in range(full):
        picks.extend(ids)
    remainder_order = list(ids)
    rng.shuffle(remainder_order)
    picks.extend(remainder_order[:extra])
    rng.shuffle(picks)
    return picks


# Małe testy dostają obiekty kadrów z powrotem. Większy zestaw ich nie trzyma.
_KEEP_FRAMES = 1000


def frame_stem(number: int, count: int) -> str:
    """Nazwa kadru bez rozszerzenia: 0001, a przy większym zestawie z dłuższym zerem.

    Cztery znaki wystarczają do 9999. Powyżej dopisujemy pozycję, żeby nazwy
    sortowały się tak samo jak numery. Plik punktów i plik weryfikacji dostają
    ten sam rdzeń.
    """

    width = max(4, len(str(count)))
    return str(number).zfill(width)


def empty_frame_numbers(count: int, fraction: float, rng) -> set[int]:
    """Numery kadrów bez gwiazd katalogu, warstwowo w każdej reszcie modulo 10.

    Udział jest liczony od całej liczby kadrów. Wewnątrz każdej reszty
    (0, 1, …, 9) bierzemy podłogę tego samego udziału, a brakujące sztuki
    do zaokrąglenia całości dokładamy resztom z największą częścią ułamkową.
    Przy 16 000 i 0,15 każda reszta ma 1600 numerów i dokładnie 240 kadrów
    bez gwiazd, razem 2400. Losowanie wewnątrz reszty idzie ziarnem zestawu,
    które w tym momencie jest już po rozłożeniu kotwic. Udział zero nie woła
    generatora liczb, żeby odbiór z udziałem zero został bitowo taki sam
    jak przebieg sprzed tego pola.
    """

    if fraction < 0.0 or fraction > 1.0:
        raise ValueError(f"Udział kadrów bez gwiazd ma być od 0 do 1, a jest {fraction}.")
    if fraction == 0.0 or count < 1:
        return set()
    target = int(round(count * fraction))
    groups = []
    for residue in range(10):
        numbers = [number for number in range(1, count + 1) if number % 10 == residue]
        raw = len(numbers) * fraction
        base = int(math.floor(raw))
        groups.append([raw - base, residue, numbers, base])
    assigned = sum(item[3] for item in groups)
    order = sorted(range(10), key=lambda index: (-groups[index][0], groups[index][1]))
    cursor = 0
    while assigned < target:
        group = groups[order[cursor % 10]]
        if group[3] < len(group[2]):
            group[3] += 1
            assigned += 1
        cursor += 1
        if cursor > 10 * max(count, 1):
            break
    chosen: set[int] = set()
    for _fractional, _residue, numbers, take in groups:
        if take <= 0 or not numbers:
            continue
        take = min(take, len(numbers))
        picked = rng.choice(len(numbers), size=take, replace=False)
        for index in np.atleast_1d(picked):
            chosen.add(numbers[int(index)])
    return chosen


def generate_set(
    stars,
    figures,
    count: int,
    output,
    seed: int,
    progress=None,
    field_min_deg: float = FIELD_MIN_DEG,
    field_max_deg: float = FIELD_MAX_DEG,
    empty_fraction: float = 0.0,
) -> list:
    """Losuje `count` kadrów jednym ziarnem i zapisuje je na dysk.

    Ziarno zasila jeden generator liczb, najpierw rozdziałem celów, potem
    wyborem numerów bez gwiazd katalogu, potem kadrami po kolei. Kadr o
    numerze 2 zależy od tego, ile liczb zjadł kadr 1. Powtórzenie z tym
    samym ziarnem, tym samym HYG i tym samym kodem daje te same pliki.
    Zmiana katalogu gwiazd przesuwa ciąg i pliki się rozjadą.
    To nie jest wada ziarna. Ziarno nie obiecuje stabilności przy innym niebie.

    `empty_fraction` równe zero nie losuje żadnego numeru. Ciąg liczb zostaje
    taki, jak bez tego argumentu, i zapisany odbiór da się powtórzyć bitowo.

    `field_min_deg` i `field_max_deg` są poziomą szerokością kadru w stopniach.
    Każdy kadr losuje swoją wartość z tego przedziału, po logarytmie ogniskowej.
    Jednakowe granice dają stałą szerokość. Sprawdzenie granic jest przed
    skasowaniem poprzednich plików, żeby zła liczba nie wyczyściła katalogu.

    `progress`, jeśli podane, dostaje (numer, liczba, identyfikator celu)
    po każdym kadrze. Wiersz poleceń wypisuje co 25, a od tysiąca kadrów
    co tysiąc. Test może podać funkcję albo nic.

    Przy liczbie kadrów większej niż 1000 zwracana lista jest pusta. Pliki
    i manifest powstają tak samo. Liczniki manifestu rosną przy zapisie,
    a obiekt kadru jest puszczany, żeby dwieście tysięcy opisów punktów
    nie zostało w pamięci do końca zestawu. Testy biorą co najwyżej 88
    kadrów i nadal dostają listę.
    """

    if count < 1:
        raise ValueError("Liczba kadrów musi być dodatnia.")
    if empty_fraction < 0.0 or empty_fraction > 1.0:
        raise ValueError(f"Udział kadrów bez gwiazd ma być od 0 do 1, a jest {empty_fraction}.")
    field_min_deg, field_max_deg = check_field_bounds(field_min_deg, field_max_deg)
    output = Path(output)
    frames_dir = output / "kadry"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.txt"):
        old.unlink()

    rng = np.random.default_rng(seed)
    usable, skipped = usable_targets(stars, figures)
    targets = spread_targets(usable, count, rng)
    empty = empty_frame_numbers(count, empty_fraction, rng) if empty_fraction else set()
    tally = ManifestTally(figures.ids)
    frames = []
    keep_frames = count <= _KEEP_FRAMES
    for number, target_id in enumerate(targets, start=1):
        frame = make_frame(
            stars,
            figures,
            target_id,
            rng,
            number,
            seed,
            field_min_deg=field_min_deg,
            field_max_deg=field_max_deg,
            without_stars=number in empty,
        )
        tally.add(frame)
        stem = frame_stem(number, count)
        _write(frames_dir / f"{stem}.txt", render_frame_text(frame))
        _write(
            frames_dir / f"{stem}.weryfikacja.txt",
            render_verification_text(frame, figures, stem),
        )
        if keep_frames:
            frames.append(frame)
        if progress is not None:
            progress(number, count, target_id)
    _write(
        output / "manifest.txt",
        format_manifest(
            tally,
            seed,
            skipped,
            field_min_deg=field_min_deg,
            field_max_deg=field_max_deg,
            empty_fraction=empty_fraction,
        ),
    )
    return frames


def _write(path: Path, text: str) -> None:
    """Zapisuje UTF-8 z końcami linii LF, także na Windowsie.

    Kontrakt Modelu A kończy się znakiem nowej linii i nie używa CR.
    Tłumaczenie na CRLF rozjechałoby porównanie z `to_text`.
    """

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
