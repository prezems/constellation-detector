"""Odczyt pliku konfiguracji zestawu kadrów.

Obok `uruchom.py` leżą dwa pliki. `konfiguracja_odbioru.json` jest zapisem
ustawień, którymi powstał zestaw 500 kadrów w `wyniki`. Na nim liczy się
metrykę. `konfiguracja_uczenia.json` opisuje osobny, większy zestaw do wag.

Budżet szumu i geometria kadru są w obu plikach takie same jak stałe w
`frame.py`. Loader odmawia startu, gdy któraś liczba się różni. Inaczej
plik obiecywałby inny szum, niż naprawdę liczy kod, a metryka 80% i 95%
byłaby liczona na cichym składzie. Różnić się mogą rola, opis, liczba
kadrów, ziarno, katalog wyjścia i zdanie o walidacji.
"""

from dataclasses import dataclass
from pathlib import Path
import json
import math

from generator_syntetyczny.catalog import NAKED_EYE_LIMIT, repo_root
from generator_syntetyczny.frame import (
    ANCHOR_DISK_FRACTION,
    ASPECTS,
    BARREL_K1_MAX,
    BARREL_K1_MIN,
    BARREL_PROBABILITY,
    CENTROID_SIGMA_PX,
    FALSE_POINT_FRACTION,
    FIELD_MAX_DEG,
    FIELD_MIN_DEG,
    FOCAL_SCALE_HALF_WIDTH,
    MAGNITUDE_SIGMA,
    FWHM_CLEAN_MAX_PX,
    FWHM_CLEAN_MIN_PX,
    FWHM_PHONE_MAX_PX,
    FWHM_PHONE_MIN_PX,
    FWHM_PHONE_PROBABILITY,
    NOMINAL_FWHM_PX,
    POINT_CEILING,
    PORTRAIT_PROBABILITY,
    REMOVAL_FRACTION,
    SATURATION_BRIGHTER_THAN,
    SATURATION_PROBABILITY,
    WIDTH_MAX_PX,
    WIDTH_MIN_PX,
)


def service_root() -> Path:
    """Katalog `serwisy/generator_syntetyczny`, ten z `uruchom.py`."""

    return Path(__file__).resolve().parents[2]


def acceptance_config_path() -> Path:
    """Plik ustawień zbioru odbioru. Domyślne uruchomienie czyta właśnie jego."""

    return service_root() / "konfiguracja_odbioru.json"


@dataclass(frozen=True)
class RunConfig:
    """Parametry jednego uruchomienia, już sprawdzone wobec kodu.

    `output`, `hyg` i `figures` są ścieżkami bezwzględnymi. `validation`
    jest zdaniem dla pętli uczącej. Generator nie dzieli plików sam:
    zapisuje cały zestaw, a podział jest regułą czytania.
    """

    role: str
    description: str
    count: int
    seed: int
    output: Path
    magnitude_limit: float
    field_min_deg: float
    field_max_deg: float
    hyg: Path
    figures: Path
    validation: str | None
    empty_fraction: float = 0.0


def load_run_config(path: Path) -> RunConfig:
    """Czyta JSON i odrzuca plik, którego budżet nie jest budżetem kodu.

    Ścieżka `output` jest liczona od katalogu serwisu, a `hyg` i `figures`
    od korzenia repozytorium. Dzięki temu uruchomienie z innego katalogu
    roboczego trafia w te same pliki. Katalog kresek ma być
    `figury_western.json`: etykiety sieci są przywiązane do kolejności
    tego pliku.
    """

    source = Path(path)
    data = json.loads(source.read_text(encoding="utf-8"))
    _reject_foreign_budget(data)
    role = str(data["rola"])
    if role not in ("odbior", "uczenie"):
        raise ValueError("Rola konfiguracji ma być odbior albo uczenie.")
    count = int(data["count"])
    seed = int(data["seed"])
    if count < 1:
        raise ValueError("Liczba kadrów musi być dodatnia.")
    output = _under(service_root(), data["output"])
    hyg = _under(repo_root(), data["hyg"])
    figures = _under(repo_root(), data["figures"])
    if figures.name != "figury_western.json":
        raise ValueError("Katalog kresek w konfiguracji ma być dane/figury_western.json.")
    geometry = data["geometria"]
    validation = data.get("walidacja")
    if validation is not None:
        validation = str(validation)
    empty_fraction = float(data.get("udzial_kadrow_bez_gwiazd", 0.0))
    if not 0.0 <= empty_fraction <= 1.0:
        raise ValueError(
            f"Udział kadrów bez gwiazd ma być od 0 do 1, a jest {empty_fraction}."
        )
    return RunConfig(
        role=role,
        description=str(data.get("opis", "")),
        count=count,
        seed=seed,
        output=output,
        magnitude_limit=float(data["magnitude_limit"]),
        field_min_deg=float(geometry["field_min_deg"]),
        field_max_deg=float(geometry["field_max_deg"]),
        hyg=hyg,
        figures=figures,
        validation=validation,
        empty_fraction=empty_fraction,
    )


def _reject_foreign_budget(data: dict) -> None:
    """Porównuje liczby pliku ze stałymi, których naprawdę używa kadr.

    Pole widzenia i limit magnitudy są tu razem z szumem, choć loader
    potem je przekazuje. Gdyby plik miał inne, a kod i tak wziął stałą,
    manifest kłamałby o składzie zbioru. Dlatego różnica jest błędem,
    a nie cichym ignorowaniem.
    """

    _same("magnitude_limit", data["magnitude_limit"], NAKED_EYE_LIMIT)
    geometry = data["geometria"]
    expected_geometry = {
        "field_min_deg": FIELD_MIN_DEG,
        "field_max_deg": FIELD_MAX_DEG,
        "width_min_px": WIDTH_MIN_PX,
        "width_max_px": WIDTH_MAX_PX,
        "portrait_probability": PORTRAIT_PROBABILITY,
        "anchor_disk_fraction": ANCHOR_DISK_FRACTION,
        "nominal_fwhm_px": NOMINAL_FWHM_PX,
        "fwhm_clean_min_px": FWHM_CLEAN_MIN_PX,
        "fwhm_clean_max_px": FWHM_CLEAN_MAX_PX,
        "fwhm_phone_min_px": FWHM_PHONE_MIN_PX,
        "fwhm_phone_max_px": FWHM_PHONE_MAX_PX,
        "fwhm_phone_probability": FWHM_PHONE_PROBABILITY,
    }
    for key, expected in expected_geometry.items():
        _same(f"geometria.{key}", geometry[key], expected)
    got_aspects = tuple(tuple(int(item) for item in pair) for pair in geometry["aspects"])
    if got_aspects != tuple(tuple(pair) for pair in ASPECTS):
        raise ValueError("geometria.aspects różni się od proporcji zapisanych w kodzie.")
    noise = data["szum"]
    expected_noise = {
        "centroid_sigma_px": CENTROID_SIGMA_PX,
        "removal_fraction": REMOVAL_FRACTION,
        "false_point_fraction": FALSE_POINT_FRACTION,
        "saturation_brighter_than": SATURATION_BRIGHTER_THAN,
        "saturation_probability": SATURATION_PROBABILITY,
        "focal_scale_half_width": FOCAL_SCALE_HALF_WIDTH,
        "point_ceiling": POINT_CEILING,
        "barrel_probability": BARREL_PROBABILITY,
        "barrel_k1_min": BARREL_K1_MIN,
        "barrel_k1_max": BARREL_K1_MAX,
        "magnitude_sigma": MAGNITUDE_SIGMA,
    }
    for key, expected in expected_noise.items():
        _same(f"szum.{key}", noise[key], expected)


def _same(label: str, got, expected) -> None:
    """Podnosi błąd, gdy liczba z pliku nie jest liczbą z kodu."""

    if isinstance(expected, int) and not isinstance(expected, bool):
        if int(got) != int(expected):
            raise ValueError(f"{label}: plik ma {got}, kod ma {expected}.")
        return
    if not math.isclose(float(got), float(expected), rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"{label}: plik ma {got}, kod ma {expected}. "
            "Udziału szumu ani geometrii kadru nie zmienia się samym plikiem."
        )


def _under(root: Path, value) -> Path:
    """Dokleja ścieżkę względną do korzenia. Bezwzględną zostawia."""

    path = Path(str(value))
    if path.is_absolute():
        return path
    return root / path
