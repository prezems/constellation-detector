"""Wczytanie zamrożonych wag i reguł listy kandydatów.

Plik wag jest słownikiem zapisanym przez pętlę treningu, w kontrakcie
`model_b_wagi 3`. Niesie stan sieci oraz opis: kolejność 88 figur, liczbę
gwiazd każdej figury w katalogu kresek, długość listy każdej figury i próg
obecności osobno dla czterech klas liczebności. Sam opis tekstowy obok
plików wag nie wystarcza do policzenia funkcji logistycznej, bo nie ma w
nim wag mnożeń. Plik jednej epoki pośredniej ma stan sieci, ale jeszcze
bez dopisanych progów, więc ten moduł go nie otwiera.

Sieć jest tą samą klasą co przy treningu. Drugiej kopii warstw tutaj nie
ma, żeby liczba wag nie rozjechała się z plikiem.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import rozpoznawanie.sciezki  # noqa: F401  (dopisuje źródła treningu i triangulacji)
from model_b.petla import load_checkpoint
from model_b.siec import FIGURE_COUNT, ModelB

from rozpoznawanie.sciezki import default_catalog_path, default_weights_path


@dataclass(frozen=True)
class FrozenRules:
    """Reguły listy, odczytane z opisu wag i sprawdzone z katalogiem kresek.

    `identifiers` jest kolejnością 88 wyjść, tą samą co klucze katalogu
    zachodniego. `star_counts` mówi, ile gwiazd figura ma w katalogu.
    `lengths` jest zamówioną długością listy tej figury. `thresholds` ma
    88 liczb: próg klasy, do której figura należy ze względu na tę
    liczebność. Dwie gwiazdy, trzy, cztery oraz pięć i więcej mają osobne
    progi. `epoch` jest numerem epoki wybranej przy treningu.
    """

    identifiers: tuple[str, ...]
    star_counts: tuple[int, ...]


def load_rules(
    weights_path: Path | str | None = None,
    catalog_path: Path | str | None = None,
) -> tuple[ModelB, FrozenRules]:
    """Wczytuje sieć w trybie oceny oraz reguły listy z tego samego pliku.

    Domyślna ścieżka wag to `modul_ml/model_b_trening/wyniki/wagi.pt`,
    czyli epoka wybrana na 200 000 kadrach. Plik z `serwisy/naprawa` ten
    odczyt pomija.
    Domyślny katalog kresek to `dane/figury_western.json`. Brak pliku wag
    kończy się błędem z tą ścieżką, bez podstawiania wag losowych: losowy
    start dawałby listy, które nie są wynikiem treningu. Sieć zostaje na
    procesorze, w trybie oceny, tak jak oddaje ją odczyt punktu kontrolnego.
    """

    weights = Path(weights_path) if weights_path is not None else default_weights_path()
    catalog = Path(catalog_path) if catalog_path is not None else default_catalog_path()
    if not weights.is_file():
        raise FileNotFoundError(
            f"Nie ma pliku wag {weights}. Do list kandydatów służy wagi.pt "
            "z opisanymi progami i długościami. Plik pojedynczej epoki tych "
            "progów jeszcze nie ma."
        )
    if not catalog.is_file():
        raise FileNotFoundError(f"Nie ma katalogu kresek {catalog}.")
    model, description = load_checkpoint(weights)
    rules = rules_from_description(description, catalog)
    return model, rules


def rules_from_description(description: dict, catalog: Path) -> FrozenRules:
    """Składa reguły listy z opisu wag i porównuje kolejność figur z katalogiem.

    Opis musi mieć 88 identyfikatorów w tej samej kolejności co katalog,
    88 długości, 88 liczebności gwiazd oraz cztery progi klas ze znacznikiem,
    że klasa utrzymała odzysk. Brak progu którejś klasy zatrzymuje odczyt.
    Podstawienie wtedy progu innej klasy wpuściłoby do list figury, dla
    których trening nie znalazł progu.

    Pole wspólne `wybrany` przy całym bloku progów jest progiem klasy pięciu
    i więcej gwiazd, zostawionym jako liczba tej jednej klasy. Ta funkcja go
    nie rozdaje wszystkim figurom. Każda figura dostaje próg swojej klasy.
    """

    if not isinstance(description, dict):
        raise ValueError("Opis wag ma być obiektem.")
    identifiers = _text_row(description.get("identyfikatory"), "identyfikatory")
    lengths_block = description.get("dlugosci")
    if isinstance(lengths_block, dict) and lengths_block.get("gwiazdy_katalogu") is not None:
        star_counts = _int_row(
            lengths_block.get("gwiazdy_katalogu"),
            "dlugosci.gwiazdy_katalogu",
            minimum=2,
        )
    else:
        raw = json.loads(Path(catalog).read_text(encoding="utf-8"))
        counts = {
            body["source_id"]: len(body["stars"])
            for body in raw["constellations"].values()
        }
        star_counts = tuple(counts[item] for item in identifiers)
    return FrozenRules(identifiers, star_counts)


def _text_row(value, where: str) -> tuple[str, ...]:
    """Zwraca 88 niepustych tekstów albo zgłasza błąd nazwy pola.

    Pusty identyfikator rozjechałby porównanie z katalogiem: dwie puste
    pozycje wyglądałyby jak zgodne, a oznaczałyby brak nazwy figury.
    """

    if not isinstance(value, list) or len(value) != FIGURE_COUNT:
        raise ValueError(f"Pole {where} ma mieć {FIGURE_COUNT} pozycji.")
    row = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise ValueError(f"Pole {where}, pozycja {index}, nie jest tekstem.")
        row.append(item)
    return tuple(row)


def _int_row(value, where: str, minimum: int) -> tuple[int, ...]:
    """Zwraca 88 liczb całkowitych nie mniejszych niż podane minimum.

    Wartość logiczna jest w języku całkowita, ale w opisie wag oznaczałaby
    prawdę albo fałsz, a nie liczebność. Jest odrzucana.
    """

    if not isinstance(value, list) or len(value) != FIGURE_COUNT:
        raise ValueError(f"Pole {where} ma mieć {FIGURE_COUNT} pozycji.")
    row = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"Pole {where}, pozycja {index}, nie jest liczbą całkowitą.")
        if item < minimum:
            raise ValueError(
                f"Pole {where}, pozycja {index}, ma wartość {item}, "
                f"a minimum wynosi {minimum}."
            )
        row.append(item)
    return tuple(row)
