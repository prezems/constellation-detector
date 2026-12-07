"""Polecenie treningu. Ścieżkę importu ustawia `uruchom.py`."""

import argparse
import sys
from pathlib import Path

from model_b.konfiguracja import default_config_path
from model_b.petla import train


def main(argv: list[str] | None = None) -> int:
    """Czyta konfigurację, uczy wagi i zwraca kod wyjścia.

    Błąd danych kończy się kodem 1 oraz komunikatem na stderr.
    Kod 0 znaczy, że wagi są w pliku wskazanym na stdout.
    """

    parser = argparse.ArgumentParser(description="Trening modelu B na syntetyce.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Plik JSON przebiegu. Domyślnie konfiguracja_treningu.json obok uruchom.py.",
    )
    args = parser.parse_args(argv)
    path = args.config if args.config is not None else default_config_path()
    try:
        result = train(path)
    except (ValueError, FileNotFoundError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"wagi: {result.checkpoint}")
    print(f"opis: {result.sidecar}")
    print(f"epoka: {result.chosen_epoch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
