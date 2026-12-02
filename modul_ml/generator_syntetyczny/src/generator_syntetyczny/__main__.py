"""Wiersz poleceń generatora.

Z katalogu `serwisy/generator_syntetyczny`:

    python uruchom.py
    python uruchom.py --config konfiguracja_uczenia.json

Bez `--config` czytany jest `konfiguracja_odbioru.json`: 500 kadrów, ziarno 1,
katalog `wyniki`. To jest zbiór odbioru metryki, nie zbiór wag. Flaga podana
obok pliku wygrywa z liczbą z pliku. Budżet szumu z pliku musi być równy
stałym w kodzie, inaczej program kończy się przed losowaniem.
"""

from pathlib import Path
import argparse
import json

from generator_syntetyczny.batch import generate_set
from generator_syntetyczny.catalog import load_figures, load_visible_stars
from generator_syntetyczny.config import acceptance_config_path, load_run_config
from generator_syntetyczny.frame import check_field_bounds


def main(argv=None) -> int:
    """Czyta konfigurację i argumenty, ładuje katalogi i zapisuje zestaw.

    Plik konfiguracji daje liczbę kadrów, ziarno i katalog wyjścia. Domyślnie
    jest to zbiór odbioru. Figury biorą się z `dane/figury_western.json`.
    Limit magnitudy jest 6,5. Zaostrzenie go flagą pomija figury, które nie
    mają już żadnej gwiazdy, i wypisuje je na końcu. Nie obcina listy 88
    etykiet. `--field-min` i `--field-max` ograniczają poziomą szerokość
    kadru w stopniach, zanim cokolwiek zostanie zapisane. Zła para albo
    budżet inny niż w kodzie kończy program, zanim generator ruszy gwiazdy.
    """

    parser = argparse.ArgumentParser(
        description="Generuje kadry syntetyczne w formacie wyjścia Modelu A."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Plik JSON zestawu. Domyślnie konfiguracja_odbioru.json. "
            "Zestaw do wag: --config konfiguracja_uczenia.json."
        ),
    )
    parser.add_argument("--count", type=int, default=None, help="Ile kadrów zapisać.")
    parser.add_argument("--seed", type=int, default=None, help="Ziarno losowania.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Katalog na manifest i podkatalog kadry. Nadpisuje ścieżkę z pliku.",
    )
    parser.add_argument("--magnitude-limit", type=float, default=None)
    parser.add_argument(
        "--field-min",
        type=float,
        default=None,
        help="Najmniejsza pozioma szerokość kadru w stopniach.",
    )
    parser.add_argument(
        "--field-max",
        type=float,
        default=None,
        help="Największa pozioma szerokość kadru w stopniach.",
    )
    parser.add_argument("--hyg", type=Path, default=None)
    parser.add_argument(
        "--figures",
        type=Path,
        default=None,
        help="Katalog kresek. Domyślnie dane/figury_western.json.",
    )
    args = parser.parse_args(argv)
    config_path = args.config or acceptance_config_path()
    try:
        config = load_run_config(config_path)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))
    count = config.count if args.count is None else args.count
    seed = config.seed if args.seed is None else args.seed
    output = config.output if args.output is None else args.output
    magnitude_limit = (
        config.magnitude_limit if args.magnitude_limit is None else args.magnitude_limit
    )
    field_min = config.field_min_deg if args.field_min is None else args.field_min
    field_max = config.field_max_deg if args.field_max is None else args.field_max
    hyg_path = config.hyg if args.hyg is None else args.hyg
    figure_path = config.figures if args.figures is None else args.figures
    if count < 1:
        parser.error("Liczba kadrów musi być dodatnia.")
    if magnitude_limit <= -5:
        parser.error("Limit magnitudy jest jaśniejszy niż gwiazdy katalogu.")
    try:
        field_min_deg, field_max_deg = check_field_bounds(field_min, field_max)
    except ValueError as error:
        parser.error(str(error))

    print(f"konfiguracja {config_path}  rola {config.role}")
    print(f"czytam {hyg_path}")
    stars = load_visible_stars(hyg_path, magnitude_limit)
    figures = load_figures(figure_path)
    print(f"gwiazd jaśniejszych niż {magnitude_limit}: {len(stars.hip)}")

    def progress(number, count, target_id):
        """Wypisuje co dwudziesty piąty kadr i ostatni, razem z figurą celu.

        Mały zestaw wypisuje co dwudziesty piąty kadr. Od tysiąca kadrów
        wiersz idzie co tysiąc, żeby dwieście tysięcy nie zalało konsoli.
        Ostatni kadr jest wypisywany zawsze. Bez tego wiersza nie widać,
        czy liczenie idzie, ani która figura właśnie powstała.
        """

        step = 25 if count < 1000 else 1000
        if number == count or number % step == 0:
            print(f"kadr {number} / {count}  cel {target_id}", flush=True)

    generate_set(
        stars,
        figures,
        count,
        output,
        seed,
        progress=progress,
        field_min_deg=field_min_deg,
        field_max_deg=field_max_deg,
        empty_fraction=config.empty_fraction,
    )
    print(f"zapisane w {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
