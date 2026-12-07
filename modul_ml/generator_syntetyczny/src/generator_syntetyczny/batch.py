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

from pathlib import Path

import numpy as np

from generator_syntetyczny.files import (
    render_frame_text,
    render_verification_text,
)
from generator_syntetyczny.frame import (
    FIELD_MAX_DEG,
    FIELD_MIN_DEG,
    check_field_bounds,
    make_frame,
)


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


def generate_set(
    stars,
    figures,
    count: int,
    output,
    seed: int,
    progress=None,
    field_min_deg: float = FIELD_MIN_DEG,
    field_max_deg: float = FIELD_MAX_DEG,
) -> list:
    """Losuje `count` kadrów jednym ziarnem i zapisuje je na dysk.

    Ziarno zasila jeden generator liczb, najpierw rozdziałem celów, potem
    kadrami po kolei. Kadr o numerze 2 zależy od tego, ile liczb zjadł kadr 1.
    Powtórzenie z tym samym ziarnem, tym samym HYG i tym samym kodem daje te
    same pliki. Zmiana katalogu gwiazd przesuwa ciąg i pliki się rozjadą.
    To nie jest wada ziarna. Ziarno nie obiecuje stabilności przy innym niebie.

    `field_min_deg` i `field_max_deg` są poziomą szerokością kadru w stopniach.
    Każdy kadr losuje swoją wartość z tego przedziału, po logarytmie ogniskowej.
    Jednakowe granice dają stałą szerokość. Sprawdzenie granic jest przed
    skasowaniem poprzednich plików, żeby zła liczba nie wyczyściła katalogu.

    `progress`, jeśli podane, dostaje (numer, liczba, identyfikator celu)
    po każdym kadrze. Wiersz poleceń wypisuje co 25, a od tysiąca kadrów
    co tysiąc. Test może podać funkcję albo nic.

    Przy liczbie kadrów większej niż 1000 zwracana lista jest pusta. Pliki
    powstają tak samo. Obiekt kadru jest puszczany, żeby duży zestaw opisów
    punktów nie został w pamięci do końca.
    """

    if count < 1:
        raise ValueError("Liczba kadrów musi być dodatnia.")
    field_min_deg, field_max_deg = check_field_bounds(field_min_deg, field_max_deg)
    output = Path(output)
    frames_dir = output / "kadry"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.txt"):
        old.unlink()

    rng = np.random.default_rng(seed)
    targets = spread_targets(figures.ids, count, rng)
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
        )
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
    return frames


def _write(path: Path, text: str) -> None:
    """Zapisuje UTF-8 z końcami linii LF, także na Windowsie.

    Kontrakt Modelu A kończy się znakiem nowej linii i nie używa CR.
    Tłumaczenie na CRLF rozjechałoby porównanie z `to_text`.
    """

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
