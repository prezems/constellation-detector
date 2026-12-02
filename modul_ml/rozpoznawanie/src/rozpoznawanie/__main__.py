"""Polecenie list kandydatów. Ścieżkę importu ustawia `uruchom.py`."""

import argparse
import sys
from pathlib import Path

from rozpoznawanie.sciezki import default_catalog_path, default_weights_path
from rozpoznawanie.wagi import load_rules
from rozpoznawanie.wniosek import recognize
from rozpoznawanie.zapis import render_pool


def main(argv: list[str] | None = None) -> int:
    """Czyta jeden plik grafu, liczy listy i zapisuje tekst wyniku.

    Argumentem jest ścieżka grafu po triangulacji. Wynik bez flagi pliku
    wyjścia powstaje obok wejścia, z przyrostkiem `.pula.json`, żeby nie
    nadpisać grafu. Kod 0 znaczy, że plik powstał, także wtedy, gdy w środku
    jest odmowa triangulacji: puste listy są wtedy wynikiem procedury.
    Kod 1 znaczy, że grafu nie da się przeczytać, wag nie ma albo katalog
    kresek nie zgadza się z wagami. Komunikat idzie na standardowe wyjście
    błędów. Treść list na standardowe wyjście nie leci, tylko ścieżka pliku
    i, gdy jest, powód odmowy.
    """

    parser = argparse.ArgumentParser(
        description="Listy kandydatów modelu B z grafu po triangulacji."
    )
    parser.add_argument("graf", type=Path, help="Plik grafu model_b_graf 1.")
    parser.add_argument(
        "-o",
        "--wyjscie",
        type=Path,
        default=None,
        help="Plik list. Domyślnie nazwa grafu z przyrostkiem .pula.json.",
    )
    parser.add_argument(
        "--wagi",
        type=Path,
        default=None,
        help="Plik wag. Domyślnie wyniki/wagi.pt katalogu treningu.",
    )
    parser.add_argument(
        "--katalog",
        type=Path,
        default=None,
        help="Katalog kresek. Domyślnie dane/figury_western.json.",
    )
    args = parser.parse_args(argv)
    destination = args.wyjscie if args.wyjscie is not None else _beside(args.graf)
    try:
        graph_text = args.graf.read_text(encoding="utf-8")
        model, rules = load_rules(
            args.wagi if args.wagi is not None else default_weights_path(),
            args.katalog if args.katalog is not None else default_catalog_path(),
        )
        result = recognize(graph_text, model, rules)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(render_pool(result), encoding="utf-8", newline="\n")
    except (ValueError, FileNotFoundError, OSError, UnicodeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"listy: {destination}")
    if result.refusal:
        print(f"odmowa: {result.refusal}")
    return 0


def _beside(source: Path) -> Path:
    """Buduje ścieżkę wyniku obok grafu, bez nadpisywania tego grafu.

    `0001.json` staje się `0001.pula.json`. Plik bez nazwy dostaje zapasowe
    `pula.json` w tym samym katalogu. Przyrostek jest dopisywany do rdzenia,
    a nie dokładany za już istniejącym `.json`, żeby nie powstało
    `0001.json.pula.json`.
    """

    if not source.name or source.name in (".", ".."):
        return source.parent / "pula.json"
    return source.with_name(source.stem + ".pula.json")


if __name__ == "__main__":
    raise SystemExit(main())
