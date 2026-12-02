"""Wiersz poleceń triangulacji.

Z katalogu `serwisy/triangulacja`, przez `uruchom.py`, który dokłada
`src` do ścieżki importu:

    python uruchom.py wejscie.txt -o wyjscie.json

Bez `-o` plik JSON powstaje obok wejścia, z tą samą nazwą i przyrostkiem
`.json`. Odmowa grafu też zapisuje plik i kończy się kodem 0, bo pusty
graf jest wynikiem procedury. Kod 2 zostaje dla pliku, którego nie da
się przeczytać jako `model_a 1`, oraz dla błędu dysku.
"""

import argparse
import sys
from pathlib import Path

from triangulacja.graph import write_graph


def main(argv=None) -> int:
    """Czyta jeden plik punktów i zapisuje jeden graf.

    `argv` równe None bierze argumenty z procesu. Test podaje tu własną
    listę, żeby nie ruszać prawdziwego wiersza poleceń. Komunikat błędu
    idzie na stderr. Na stdout nie ma treści pliku: treść jest w JSON.
    """

    parser = argparse.ArgumentParser(
        description="Buduje graf modelu B z pliku punktów Modelu A."
    )
    parser.add_argument("wejscie", type=Path, help="Plik model_a 1.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Plik JSON. Domyślnie ta sama nazwa z przyrostkiem .json.",
    )
    args = parser.parse_args(argv)
    # with_suffix wymienia ostatni przyrostek, więc `0001.txt` staje się `0001.json`.
    destination = args.output if args.output is not None else args.wejscie.with_suffix(".json")
    try:
        write_graph(args.wejscie, destination)
    except (OSError, ValueError) as error:
        # ValueError: zły kontrakt Modelu A. OSError: brak pliku albo katalogu zapisu.
        print(error, file=sys.stderr)
        return 2
    return 0
