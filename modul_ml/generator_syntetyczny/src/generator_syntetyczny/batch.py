"""Zestaw kadrów, w którym figury western wychodzą równo często."""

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
    """Rozkłada cele tak, żeby liczebności różniły się co najwyżej o jeden."""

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
    """Nazwa kadru bez rozszerzenia: 0001, a przy większym zestawie z dłuższym zerem."""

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
    """Losuje `count` kadrów jednym ziarnem i zapisuje je na dysk."""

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
    """Zapisuje UTF-8"""

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
