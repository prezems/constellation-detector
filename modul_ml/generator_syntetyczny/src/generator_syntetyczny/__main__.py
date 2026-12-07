"""Wiersz poleceń generatora.

Z katalogu `modul_ml/generator_syntetyczny`:

    python uruchom.py
"""

from pathlib import Path
import argparse

from generator_syntetyczny.batch import generate_set
from generator_syntetyczny.catalog import NAKED_EYE_LIMIT, load_figures, load_visible_stars, repo_root
from generator_syntetyczny.frame import FIELD_MAX_DEG, FIELD_MIN_DEG, check_field_bounds


def main(argv=None) -> int:
    """Czyta argumenty, ładuje katalogi i zapisuje zestaw.

    Domyślnie jest 500 kadrów, ziarno 1 i katalog `wyniki`. Figury biorą się
    z `dane/figury_western.json`. Limit magnitudy jest 6,5. Zaostrzenie go
    flagą pomija figury, które nie mają już żadnej gwiazdy, i wypisuje je
    na końcu. Nie obcina listy 88 etykiet. `--field-min` i `--field-max`
    ograniczają poziomą szerokość kadru w stopniach, zanim cokolwiek zostanie
    zapisane. Zła para kończy program, zanim generator ruszy gwiazdy.
    """

    parser = argparse.ArgumentParser(
        description="Generuje kadry syntetyczne w formacie wyjścia Modelu A."
    )
    parser.add_argument("--count", type=int, default=500, help="Ile kadrów zapisać.")
    parser.add_argument("--seed", type=int, default=1, help="Ziarno losowania.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "wyniki",
        help="Katalog na podkatalog kadry.",
    )
    parser.add_argument("--magnitude-limit", type=float, default=NAKED_EYE_LIMIT)
    parser.add_argument(
        "--field-min",
        type=float,
        default=FIELD_MIN_DEG,
        help="Najmniejsza pozioma szerokość kadru w stopniach.",
    )
    parser.add_argument(
        "--field-max",
        type=float,
        default=FIELD_MAX_DEG,
        help="Największa pozioma szerokość kadru w stopniach.",
    )
    parser.add_argument(
        "--hyg",
        type=Path,
        default=repo_root() / "dane" / "hyg_v42.csv",
    )
    parser.add_argument(
        "--figures",
        type=Path,
        default=repo_root() / "dane" / "figury_western.json",
        help="Katalog kresek. Domyślnie dane/figury_western.json.",
    )
    args = parser.parse_args(argv)
    count = args.count
    seed = args.seed
    output = args.output
    magnitude_limit = args.magnitude_limit
    field_min = args.field_min
    field_max = args.field_max
    hyg_path = args.hyg
    figure_path = args.figures
    if count < 1:
        parser.error("Liczba kadrów musi być dodatnia.")
    if magnitude_limit <= -5:
        parser.error("Limit magnitudy jest jaśniejszy niż gwiazdy katalogu.")
    try:
        field_min_deg, field_max_deg = check_field_bounds(field_min, field_max)
    except ValueError as error:
        parser.error(str(error))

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
    )
    print(f"zapisane w {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
