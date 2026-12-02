"""Polecenie nakładki. Ścieżkę importu ustawia `uruchom.py`."""

import argparse
import sys
from pathlib import Path

from dopasowanie_kadru.dopasowanie import match_frame
from dopasowanie_kadru.katalog import load_catalog, load_visible_sky
from dopasowanie_kadru.sciezki import default_figures_path, default_star_catalog_path
from dopasowanie_kadru.zapis import render_overlay


def main(argv: list[str] | None = None) -> int:
    """Czyta detekcje i listy, liczy nakładkę i zapisuje tekst wyniku.

    Kod 0 znaczy, że plik powstał, także wtedy, gdy w środku jest odmowa.
    Kod 1 znaczy, że któregoś pliku nie da się przeczytać. Komunikat idzie
    na standardowe wyjście błędów.
    """

    parser = argparse.ArgumentParser(description="Nakładka figur z list modelu B i detekcji.")
    parser.add_argument("punkty", type=Path, help="Plik detekcji model_a 1.")
    parser.add_argument("listy", type=Path, help="Plik list model_b_pula 1.")
    parser.add_argument("-o", "--wyjscie", type=Path, default=None, help="Plik nakładki.")
    parser.add_argument("--figury", type=Path, default=None, help="Katalog kresek.")
    parser.add_argument("--gwiazdy", type=Path, default=None, help="Katalog gwiazd.")
    args = parser.parse_args(argv)
    destination = args.wyjscie if args.wyjscie is not None else _beside(args.listy)
    try:
        detections_text = args.punkty.read_text(encoding="utf-8")
        pool_text = args.listy.read_text(encoding="utf-8")
        stars = args.gwiazdy if args.gwiazdy is not None else default_star_catalog_path()
        catalog = load_catalog(
            args.figury if args.figury is not None else default_figures_path(),
            stars,
        )
        sky = load_visible_sky(stars)
        result = match_frame(detections_text, pool_text, catalog, sky)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(render_overlay(result), encoding="utf-8", newline="\n")
    except (ValueError, FileNotFoundError, OSError, UnicodeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"nakladka: {destination}")
    if result.refusal:
        print(f"odmowa: {result.refusal}")
    return 0


def _beside(source: Path) -> Path:
    """Buduje ścieżkę nakładki obok pliku list."""

    if not source.name or source.name in (".", ".."):
        return source.parent / "nakladka.json"
    if source.name.endswith(".pula.json"):
        stem = source.name[: -len(".pula.json")]
        return source.with_name(stem + ".nakladka.json")
    return source.with_name(source.stem + ".nakladka.json")


if __name__ == "__main__":
    raise SystemExit(main())
