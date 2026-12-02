"""Uruchamia dopasowanie kadru z detekcji i list kandydatów.

Z katalogu `serwisy/dopasowanie_kadru`:

    python uruchom.py punkty.txt listy.json -o nakladka.json
"""

import sys
from pathlib import Path


_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "src"))

from dopasowanie_kadru.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main())
