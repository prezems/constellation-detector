"""Odczyt konfiguracji treningu i odmowa zbiorów, na których wag nie wolno uczyć.

Plik `konfiguracja_treningu.json` mówi, ile epok, jakim krokiem i na którym
urządzeniu liczyć, oraz wskazuje plik generatora i plik pomiaru skoków.
Nie niesie własnych procentów szumu. Budżet kadru zostaje w konfiguracji
generatora, a tę sprawdza loader generatora wobec stałych w `frame.py`.
Druga kopia tych liczb tutaj rozjechałaby się przy pierwszej poprawce.

Ziarno 1 i katalog `serwisy/generator_syntetyczny/wyniki` są zbiorem
odbioru. Pętla ich nie czyta. Metryk 80% i 95% ten moduł w ogóle nie
liczy, więc nie ma gdzie ich ogłosić na złym składzie. Sam zakaz ścieżki
zostaje, bo wczytanie tych kadrów do entropii już byłoby treningiem na
zbiorze, który ma wymiarować przedział ufności.

Brak pliku pomiaru albo mediana większa niż 3 zatrzymuje start. Odbiór
wag bez zapisu mediany jest nieważny. Mediana większa niż 3 nie uprawnia
do czwartej warstwy. Uprawnia do skrócenia grafu w nowej wersji specyfikacji,
której ten kod nie wymyśla w locie.
"""

from dataclasses import dataclass
from pathlib import Path
import json

import model_b.sciezki  # noqa: F401  (dopisuje src generatora i triangulacji)
from generator_syntetyczny.catalog import repo_root
from generator_syntetyczny.config import RunConfig, load_run_config, service_root


FORMAT = "model_b_trening 1"
_FORBIDDEN = (
    "constellation datasest",
    "constellation dataset",
    "constellation_datasest",
    "zdjecia_ucznia",
    "zdjęcia_ucznia",
    "zdjecia ucznia",
    "zdjęcia ucznia",
)


@dataclass(frozen=True)
class TrainingConfig:
    """Parametry przebiegu, już sprawdzone co do kształtu pliku.

    Ścieżki są bezwzględne. `epochs`, `batch_size` i `learning_rate` nie są
    liczbami z procedury. Procedura ich nie podaje. Stoją w pliku, żeby
    przebieg miał koniec, wsad i krok, i żeby dało się je przeczytać obok
    wag. Zmiana którejkolwiek z nich nie zmienia liczby warstw ani wzoru wagi.
    """

    generator_config: Path
    measurement: Path
    epochs: int
    batch_size: int
    learning_rate: float
    seed: int
    device: str
    output_dir: Path
    positive_weight_cap: float = 50.0


@dataclass(frozen=True)
class TrainingInputs:
    """Konfiguracja generatora, pomiar i katalog kadrów po przejściu zakazów.

    `run` jest wynikiem loadera generatora, więc budżet szumu jest już
    porównany ze stałymi kodu. `frames_dir` leży pod `run.output` i nie
    jest katalogiem zbioru odbioru. `measurement` jest treścią pliku
    `pomiar_skokow 1` dopuszczającego trzy warstwy.
    """

    config: TrainingConfig
    run: RunConfig
    frames_dir: Path
    measurement: dict


def default_config_path() -> Path:
    """Plik obok `uruchom.py`. Bez flagi pętla czyta właśnie jego.

    Położenie jest liczone od tego modułu, dwa katalogi w górę od pakietu:
    `src`, potem katalog serwisu. Dzięki temu przeniesienie serwisu obok
    pozostałych nie zostawia ścieżki do starego katalogu `moduły`.
    """

    return Path(__file__).resolve().parents[2] / "konfiguracja_treningu.json"


def load_training_config(path: Path | str) -> TrainingConfig:
    """Czyta JSON treningu. Nie otwiera jeszcze kadrów ani pomiaru.

    Ścieżki względne liczą się od korzenia repozytorium, nie od katalogu,
    z którego odpalono polecenie. Inaczej ten sam plik wskazywałby inny
    zbiór w zależności od miejsca startu. Format pliku musi być
    `model_b_trening 1`. Inny format byłby innym kontraktem pól.

    Tekst pliku nie może zawierać ścieżki do zdjęć ucznia ani do zbioru
    `Constellation Datasest`. Wymaganie sprawdza samą konfigurację, nie
    tylko katalog, który ostatecznie został otwarty. Szukanie idzie po
    małych literach, także w wariancie z polskimi znakami i bez nich.
    """

    source = Path(path)
    raw = source.read_text(encoding="utf-8")
    _reject_forbidden(raw, f"konfiguracja treningu {source}")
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
    cap = float(data.get("sufit_wagi_jedynki", 50))
    if not cap > 0:
        raise ValueError("Sufit wagi jedynki musi być dodatni.")
    return TrainingConfig(
        generator_config=_under_repo(data["konfiguracja_generatora"]),
        measurement=_under_repo(data["pomiar_skokow"]),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        device=device,
        output_dir=_under_repo(data["katalog_wyjscia"]),
        positive_weight_cap=cap,
    )


def require_training_set(config: TrainingConfig) -> TrainingInputs:
    """Odmawia startu, gdy zestaw jest zbiorem odbioru albo pomiar nie puszcza.

    Kolejność jest istotna. Najpierw rola, ziarno i katalog generatora,
    potem pomiar, potem manifest. Dzięki temu plik odbioru odpada zanim
    kod zacznie szukać kadrów, których i tak nie wolno czytać. Loader
    generatora po drodze odrzuca budżet szumu inny niż stałe `frame.py`.

    Zdanie `walidacja` musi wspominać dziesiątkę. Pętla nie parsuje tego
    zdania, ale odmawia, gdy plik już go nie niesie. Inaczej kod trzymałby
    co dziesiąty kadr na próg obecności, a opis zestawu mówiłby co innego.
    Reszta 1 jest w tym samym zdaniu, po stronie wyboru epoki.
    """

    _reject_forbidden(str(config.generator_config), "ścieżka konfiguracji generatora")
    _reject_forbidden(str(config.measurement), "ścieżka pomiaru")
    _reject_forbidden(str(config.output_dir), "katalog wyjścia treningu")
    run = load_run_config(config.generator_config)
    if run.role != "uczenie":
        raise ValueError(
            "Trening czyta konfigurację generatora o roli uczenie. "
            "Plik odbioru opisuje 500 kadrów ziarna 1. Na nich nie powstają wagi ani próg obecności."
        )
    if run.seed == 1:
        raise ValueError(
            "Ziarno 1 jest ziarnem zbioru odbioru. Ten sam ciąg kadrów nie może "
            "równocześnie uczyć wag i wymiarować przedziału 95%."
        )
    acceptance = (service_root() / "wyniki").resolve()
    if run.output.resolve() == acceptance or _is_inside(run.output, acceptance):
        raise ValueError(
            "Katalog kadrów generatora jest katalogiem zbioru odbioru (wyniki). "
            "Trening go nie czyta. Osobny katalog jest po to, żeby uruchomienie "
            "uczenia nie kasowało odbioru i żeby wagi nie powstały na tych kadrach."
        )
    if _is_inside(config.output_dir, acceptance):
        raise ValueError("Katalog wag nie może leżeć wewnątrz zbioru odbioru.")
    if not run.validation or "10" not in run.validation:
        raise ValueError(
            "Konfiguracja uczenia nie opisuje walidacji co dziesiąty kadr. "
            "Pętla dzieli numerem podzielnym przez 10 i nie startuje, gdy plik tego nie mówi."
        )
    measurement = require_measurement(config.measurement)
    frames_dir = run.output / "kadry"
    if not frames_dir.is_dir():
        raise ValueError(
            f"Nie ma katalogu kadrów {frames_dir}. "
            "Zestaw uczący tworzy generator z konfiguracja_uczenia.json. "
            "Ten moduł kadrów nie generuje i zbioru odbioru nie kopiuje."
        )
    manifest_path = run.output / "manifest.txt"
    if not manifest_path.is_file():
        raise ValueError(f"Brak manifestu zestawu: {manifest_path}.")
    manifest = _read_manifest(manifest_path)
    try:
        count = int(manifest["liczba_kadrow"])
        seed = int(manifest["ziarno"])
    except (KeyError, ValueError) as error:
        raise ValueError("Manifest nie ma całkowitej liczby kadrów i ziarna.") from error
    if count != run.count or seed != run.seed:
        raise ValueError(
            f"Manifest ma {count} kadrów i ziarno {seed}, "
            f"a konfiguracja generatora {run.count} i ziarno {run.seed}."
        )
    if seed == 1:
        raise ValueError("Manifest ma ziarno 1. To jest ziarno zbioru odbioru.")
    return TrainingInputs(config, run, frames_dir, measurement)


def require_measurement(path: Path | str) -> dict:
    """Czyta pomiar skoków i puszcza tylko architekturę trzech warstw.

    Plik ma być policzony na zbiorze odbioru: 500 kadrów, ziarno 1, katalog
    western. Mediana większa niż 3, puste pole warstw albo `skrocenie_grafu`
    równe true znaczą, że tej sieci nie wolno uczyć. Brak pliku znaczy to
    samo co brak zgody na odbiór wag.
    """

    source = Path(path)
    if not source.is_file():
        raise ValueError(
            f"Brak pliku pomiaru skoków: {source}. "
            "Bez zapisu mediany odbiór wag jest nieważny, więc trening nie startuje."
        )
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Pomiar skoków nie jest poprawnym JSON: {error}.") from error
    if data.get("format") != "pomiar_skokow 1":
        raise ValueError("Pomiar skoków nie jest w formacie pomiar_skokow 1.")
    try:
        median = float(data["wynik"]["mediana"])
        decision = data["decyzja"]
        setup = data["zestaw"]
    except (KeyError, TypeError) as error:
        raise ValueError("Pomiar skoków nie ma zestawu, wyniku i decyzji.") from error
    catalog = str(setup.get("katalog_kresek", ""))
    if not catalog.endswith("figury_western.json"):
        raise ValueError("Pomiar skoków nie jest policzony na katalogu figury_western.json.")
    if int(setup.get("liczba_kadrow", -1)) != 500 or int(setup.get("ziarno", -1)) != 1:
        raise ValueError("Pomiar skoków ma być policzony na zbiorze odbioru: 500 kadrów, ziarno 1.")
    if (
        median > 3
        or decision.get("warstwy") != 3
        or decision.get("skrocenie_grafu") is not False
        or decision.get("szerokosc_stanu") != 64
        or decision.get("agregacja") != "suma"
    ):
        raise ValueError(
            "Pomiar skoków nie dopuszcza tej sieci (trzy warstwy, stan 64, suma). "
            "Medianę większą niż 3 rozwiązuje skrócenie grafu opisane w nowej wersji "
            "specyfikacji, a nie głębszy model. Trening nie startuje."
        )
    return data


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
    return repo_root() / path


def _reject_forbidden(text: str, where: str) -> None:
    """Odmawia tekstu, w którym widać zdjęcia ucznia albo nazwany zbiór spoza syntetyki.

    Porównanie jest po małych literach i dotyczy zapisu w konfiguracji.
    Samo istnienie takiego katalogu gdzieś na dysku nie jest błędem.
    Błędem jest wpisanie go do przebiegu, który ma zostać wyłącznie na
    syntetyce ze znaną rotacją i znanym K.
    """

    folded = text.casefold()
    for token in _FORBIDDEN:
        if token.casefold() in folded:
            raise ValueError(
                f"{where} zawiera niedozwoloną ścieżkę ({token}). "
                "Trening jest tylko na syntetyce. Zdjęcie ucznia i zbiór "
                "Constellation Datasest do wag nie wchodzą."
            )


def _read_manifest(path: Path) -> dict[str, str]:
    """Czyta nagłówek manifestu do pierwszej sekcji wielowierszowej.

    Dalsze liczebności figur nie są tu potrzebne. Potrzebne są liczba
    kadrów i ziarno, czyli to, co odróżnia zestaw od zbioru odbioru.
    """

    text = path.read_text(encoding="utf-8")
    if text.startswith("\ufeff"):
        text = text[1:]
    header: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("figury_w_kadrach:"):
            break
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        header[key.strip()] = value.strip()
    return header


def _is_inside(path: Path, parent: Path) -> bool:
    """Mówi, czy ścieżka leży w katalogu albo jest tym katalogiem.

    `relative_to` rzuca ValueError, gdy ścieżka jest poza rodzicem.
    To jest odpowiedź „nie”, a nie błąd konfiguracji.
    """

    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True
