"""Odczyt konfiguracji treningu.

Plik `konfiguracja_treningu.json` mówi, ile epok, jakim krokiem i na którym
urządzeniu liczyć, oraz wskazuje katalog kadrów, katalog kresek i katalog wag.
"""

from dataclasses import dataclass
from pathlib import Path
import json

import model_b.sciezki  # noqa: F401  (dopisuje src generatora i triangulacji)


FORMAT = "model_b_trening 1"


@dataclass(frozen=True)
class TrainingConfig:
    """Parametry przebiegu, już sprawdzone co do kształtu pliku.

    Ścieżki są bezwzględne. `epochs`, `batch_size` i `learning_rate` nie są
    liczbami z procedury. Procedura ich nie podaje. Stoją w pliku, żeby
    przebieg miał koniec, wsad i krok, i żeby dało się je przeczytać obok
    wag. Zmiana którejkolwiek z nich nie zmienia liczby warstw ani wzoru wagi.
    """

    frames_dir: Path
    catalog: Path
    epochs: int
    batch_size: int
    learning_rate: float
    seed: int
    device: str
    output_dir: Path


def default_config_path() -> Path:
    """Plik obok `uruchom.py`. Bez flagi pętla czyta właśnie jego.

    Położenie jest liczone od tego modułu, dwa katalogi w górę od pakietu:
    `src`, potem katalog serwisu. Dzięki temu przeniesienie serwisu obok
    pozostałych nie zostawia ścieżki do starego katalogu `moduły`.
    """

    return Path(__file__).resolve().parents[2] / "konfiguracja_treningu.json"


def load_training_config(path: Path | str) -> TrainingConfig:
    """Czyta JSON treningu. Nie otwiera jeszcze kadrów.

    Ścieżki względne liczą się od korzenia repozytorium, nie od katalogu,
    z którego odpalono polecenie. Inaczej ten sam plik wskazywałby inny
    zbiór w zależności od miejsca startu. Format pliku musi być
    `model_b_trening 1`. Inny format byłby innym kontraktem pól.
    """

    source = Path(path)
    raw = source.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"Konfiguracja treningu nie jest poprawnym JSON: {error}.") from error
    if data.get("format") != FORMAT:
        raise ValueError(
            f"Konfiguracja treningu ma mieć format {FORMAT}, a ma {data.get('format')!r}."
        )
    epochs = _positive_int(data, "epoki")
    batch_size = _positive_int(data, "rozmiar_wsadu")
    learning_rate = float(data["krok_uczenia"])
    if not learning_rate > 0:
        raise ValueError("Krok uczenia musi być dodatni.")
    seed = int(data["ziarno"])
    if seed < 0:
        raise ValueError("Ziarno przebiegu nie może być ujemne.")
    device = str(data["urzadzenie"])
    if device not in ("cpu", "cuda"):
        raise ValueError("Urządzenie ma być cpu albo cuda.")
    return TrainingConfig(
        frames_dir=_under_repo(data["katalog_kadrow"]),
        catalog=_under_repo(data["katalog_kresek"]),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        device=device,
        output_dir=_under_repo(data["katalog_wyjscia"]),
    )


def _positive_int(data: dict, key: str) -> int:
    """Czyta dodatnią liczbę całkowitą. Zero epok albo zero wsadu nie jest przebiegiem."""

    try:
        value = int(data[key])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Pole {key} ma być dodatnią liczbą całkowitą.") from error
    if value < 1:
        raise ValueError(f"Pole {key} ma być dodatnią liczbą całkowitą.")
    return value


def _under_repo(value) -> Path:
    """Dokleja ścieżkę względną do korzenia repozytorium."""

    path = Path(str(value))
    if path.is_absolute():
        return path
    # Ten plik leży w `modul_ml/model_b_trening/src/model_b`. `parents[4]`
    # to korzeń repozytorium.
    return Path(__file__).resolve().parents[4] / path
