"""Budowanie małego kadru o znanym obrocie, bez sieci i bez pełnego katalogu.

Kierunki figur są ustawiane tak, żeby zadany obrót rzucał je na zadane
promienie kamery. Dzięki temu test wie, który piksel jest prawdziwy, zanim
solver cokolwiek policzy. Liczby w pikselach biorą się z tej samej macierzy,
którą potem dostaje plik detekcji.
"""

import json
import math

import numpy as np

from dopasowanie_kadru.katalog import Catalog, Figure, star_from_direction


def rays_from_offsets(offsets: list[tuple[float, float]]) -> np.ndarray:
    """Zamienia przesunięcia w stopniach na promienie kamery.

    Pierwsza liczba jest kątem w prawo od osi widzenia, druga w dół.
    Promień jest normalizowany. Trzecia składowa zostaje dodatnia, więc
    gwiazda jest przed aparatem.
    """

    rows = []
    for x_degrees, y_degrees in offsets:
        vector = np.array(
            [
                math.tan(math.radians(x_degrees)),
                math.tan(math.radians(y_degrees)),
                1.0,
            ],
            dtype=np.float64,
        )
        rows.append(vector / np.linalg.norm(vector))
    return np.stack(rows)


def pixels_of(rays: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Rzuca promienie kamery na piksele tą samą macierzą co plik detekcji."""

    x = fx * rays[:, 0] / rays[:, 2] + cx
    y = fy * rays[:, 1] / rays[:, 2] + cy
    return np.column_stack((x, y))


def make_catalog(groups: list[dict]) -> Catalog:
    """Składa katalog z grup, których kierunki są obrotem promieni kamery.

    Każda grupa ma identyfikator, nazwę, numery, promienie w układzie kamery,
    wielkości widome, łamane i opcjonalny obrót. Kierunek katalogowy jest
    takim wektorem, który ten obrót przeprowadza z powrotem na promień.
    Domyślny obrót jest identycznością.
    """

    figures: list[Figure] = []
    directions: dict[int, np.ndarray] = {}
    for group in groups:
        rotation = np.asarray(group.get("rotation", np.eye(3)), dtype=np.float64)
        stars = []
        for hip, ray, magnitude in zip(
            group["hips"], group["rays"], group["magnitudes"], strict=True
        ):
            direction = rotation.T @ np.asarray(ray, dtype=np.float64)
            star = star_from_direction(int(hip), direction, magnitude)
            stars.append(star)
            directions[star.hip] = star.direction
        figure = Figure(
            identifier=group["identifier"],
            name=group["name"],
            stars=tuple(stars),
            polylines=tuple(tuple(hips) for hips in group["polylines"]),
        )
        figures.append(figure)
    return Catalog(
        figures=tuple(figures),
        by_identifier={figure.identifier: figure for figure in figures},
        directions=directions,
    )


def frame_text(
    rows: list[tuple[float, float, float, int]],
    width: int = 1200,
    height: int = 1000,
    camera: tuple[float, float, float, float] | None = (1400.0, 1400.0, 600.0, 500.0),
) -> str:
    """Składa minimalny plik detekcji o znanym prostokącie i macierzy."""

    if camera is None:
        camera_text = ""
    else:
        camera_text = f"{camera[0]:.4f} {camera[1]:.4f} {camera[2]:.4f} {camera[3]:.4f}"
    lines = [
        "model_a 1",
        f"szerokosc: {width}",
        f"wysokosc: {height}",
        "profil: srgb",
        "linearyzacja: srgb",
        "orientacja: 1",
        f"kamera: {camera_text}",
        "fwhm: 2.0000",
        "k_progu: 5.0000",
        "k_lokalne: 25.0000",
        "sigma: 0.00000000e+00",
        "prog: 0.00000000e+00",
        "sufit: 1000",
        "odmowa: ",
        f"liczba: {len(rows)}",
        "punkty: x y flux saturacja",
    ]
    for x, y, flux, saturation in rows:
        lines.append(f"{x:.6f} {y:.6f} {flux:.8e} {int(saturation)}")
    return "\n".join(lines) + "\n"


def pool_text(
    entries: list[tuple[str, bool, list[int]]],
    refusal: str = "",
) -> str:
    """Składa plik list z podanymi indeksami, bez uruchamiania sieci."""

    figures = []
    for identifier, admitted, indices in entries:
        figures.append(
            {
                "identyfikator": identifier,
                "gwiazdy_katalogu": max(len(indices), 2),
                "dlugosc_listy": len(indices),
                "logistyczna_obecnosci": None if refusal else 0.9,
                "prog_obecnosci": 0.14,
                "wpuszczona": admitted,
                "punkty": [{"indeks": index, "logistyczna": 0.5} for index in indices],
            }
        )
    payload = {"format": "model_b_pula 1", "odmowa": refusal, "figury": figures}
    return json.dumps(payload, ensure_ascii=True, indent=2) + "\n"


def rows_from_pixels(
    pixels: np.ndarray,
    flux: float = 10.0,
    saturation: int = 0,
    saturations: list[int] | None = None,
    fluxes: list[float] | None = None,
) -> list[tuple[float, float, float, int]]:
    """Zamienia piksele na wiersze detekcji o zadanym strumieniu i saturacji."""

    rows = []
    for index, (x, y) in enumerate(pixels):
        row_flux = fluxes[index] if fluxes is not None else flux
        row_saturation = saturations[index] if saturations is not None else saturation
        rows.append((float(x), float(y), float(row_flux), int(row_saturation)))
    return rows
