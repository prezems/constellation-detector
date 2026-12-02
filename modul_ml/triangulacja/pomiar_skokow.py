"""Zapisuje pomiar skoków dla zbioru odbioru.

Z katalogu `serwisy/triangulacja`, gdy w generatorze leży zestaw ziarna 1:

    python pomiar_skokow.py

Plik ląduje w `pomiary/skoki_odcinka.json`. Innego zestawu ten skrypt nie
zapisuje: bramka trzech warstw ma być policzona na zbiorze odbioru, nie
na kadrach, na których potem uczą się wagi.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from triangulacja.pomiar import measure_frames, read_manifest, render_record


def main() -> int:
    """Mierzy skoki wzdłuż odcinka na zbiorze odbioru i zapisuje JSON.

    Czyta 500 kadrów o ziarnie 1. Inny manifest albo kadr bez grafu kończy
    się kodem 2. Zapis ląduje w `pomiary/skoki_odcinka.json`.
    """

    repo = Path(__file__).resolve().parents[2]
    frames = repo / "modul_ml" / "generator_syntetyczny" / "wyniki" / "kadry"
    manifest_path = frames.parent / "manifest.txt"
    manifest = read_manifest(manifest_path)
    if manifest["liczba_kadrow"] != 500 or manifest["ziarno"] != 1:
        print(
            "Pomiar bramki czyta tylko zbiór odbioru: 500 kadrów, ziarno 1.",
            file=sys.stderr,
        )
        return 2
    stats = measure_frames(frames)
    if stats["kadry"] != 500 or stats["kadry_z_grafem"] != 500:
        print("Nie każdy kadr odbioru dał graf.", file=sys.stderr)
        return 2
    destination = Path(__file__).resolve().parent / "pomiary" / "skoki_odcinka.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = render_record(stats, manifest)
    destination.write_text(text, encoding="utf-8", newline="\n")
    print(destination)
    print(
        f"odcinki {stats['odcinki']}  mediana {stats['mediana']}  "
        f"do 3 skoków {stats['udzial_do_3']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
