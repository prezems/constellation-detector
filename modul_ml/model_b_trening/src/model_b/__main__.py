"""Polecenie treningu. Ścieżkę importu ustawia `uruchom.py`."""

import argparse
import sys
from pathlib import Path

from model_b.konfiguracja import default_config_path
from model_b.petla import train


def main(argv: list[str] | None = None) -> int:
    """Czyta konfigurację, uczy wagi i zwraca kod wyjścia.

    Błąd danych i odmowa zbioru odbioru kończą się kodem 1 oraz komunikatem
    na stderr. Zapisane wagi bez progu, który utrzymał odzysk w granicy
    jednego punktu procentowego, kończą się kodem 2. To nie jest porażka
    zapisu. Jest informacją, że siatka progu nie spełniła warunku odzysku.
    Kod 0 znaczy, że i wagi, i próg są w plikach wskazanych na stdout.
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
    if result.thresholds:
        for item in result.thresholds:
            value = "brak" if item.chosen is None else f"{item.chosen}"
            print(f"prog_obecnosci_{item.star_class}: {value}")
    elif result.threshold is not None:
        print(f"prog_obecnosci: {result.threshold}")
    if not result.threshold_met or any(
        item.chosen is None for item in result.thresholds
    ):
        print(result.reason, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
