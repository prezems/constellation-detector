"""Uruchamia generator bez ręcznego ustawiania PYTHONPATH.

Z katalogu `serwisy/generator_syntetyczny`:

    python uruchom.py --count 88 --seed 1 --output wyniki
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from generator_syntetyczny.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main())
