"""Graf modelu B z pliku punktów Modelu A.

Publiczne wejście to `build_graph` na tekście `model_a 1` oraz
`render_json` albo `write_graph`, gdy graf ma wylądować w pliku.
Wynik to cechy węzłów i triangulacja Delaunaya kierunków z kątami na
krawędziach. Sigmoidów, numerów HIP i nakładki tu nie ma.

Nazwy odmowy (`TOO_FEW`, `NO_CAMERA`, `BAD_FLUX`, `DEGENERATE`) są
tekstami pola `odmowa` w JSON. `GRAPH_FORMAT` jest wartością pola
`format`. Opis decyzji, wzorów i kolejności kroków jest w
`dokumentacja.md` obok tego pakietu.
"""

from triangulacja.graph import (
    BAD_FLUX,
    DEGENERATE,
    GRAPH_FORMAT,
    ModelBGraph,
    NO_CAMERA,
    TOO_FEW,
    build_graph,
    render_json,
    write_graph,
)
from triangulacja.read import read_model_a

__all__ = [
    "BAD_FLUX",
    "DEGENERATE",
    "GRAPH_FORMAT",
    "ModelBGraph",
    "NO_CAMERA",
    "TOO_FEW",
    "build_graph",
    "read_model_a",
    "render_json",
    "write_graph",
    "__version__",
]

__version__ = "1"
