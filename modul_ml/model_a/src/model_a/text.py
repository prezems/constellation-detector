"""Tekstowy zapis wyniku. Jedna ramka tekstu, bez JSON-a.

Etykiety linii zostają po polsku, bo to jest kontrakt pliku oddawanego
dalej, a nie nazwy w kodzie. Obraz i metadane już nie jadą razem z punktami,
więc w nagłówku jest saturacja i macierz kamery.
"""

from model_a.types import ModelAResult


def to_text(result: ModelAResult) -> str:
    """Składa wynik w tekst UTF-8 zakończony znakiem nowej linii.

    Nagłówek podaje rozmiar kadru po obrocie, profil, sposób linearyzacji,
    tag orientacji EXIF, macierz kamery albo puste pole, szerokość połówkową,
    progi, odchylenie nieba, sufit, odmowę i liczbę punktów. Potem każda
    gwiazda jest jedną linią: `x`, `y`, strumień i bit saturacji.
    Punkty są już posortowane malejąco po strumieniu.
    Pusta macierz to puste pole po słowie `kamera:`.
    """
    if result.camera is None:
        camera = ""
    else:
        camera = (
            f"{result.camera.fx:.4f} {result.camera.fy:.4f} "
            f"{result.camera.cx:.4f} {result.camera.cy:.4f}"
        )
    lines = [
        "model_a 1",
        f"szerokosc: {result.width}",
        f"wysokosc: {result.height}",
        f"profil: {result.profile}",
        f"linearyzacja: {result.linearization}",
        f"orientacja: {result.orientation}",
        f"kamera: {camera}",
        f"fwhm: {result.fwhm:.4f}",
        f"k_progu: {result.threshold_k:.4f}",
        f"k_lokalne: {result.local_k:.4f}",
        f"sigma: {result.sigma:.8e}",
        f"prog: {result.threshold:.8e}",
        f"sufit: {result.ceiling}",
        f"odmowa: {result.refusal}",
        f"liczba: {len(result.points)}",
        "punkty: x y flux saturacja",
    ]
    for point in result.points:
        lines.append(
            f"{point.x:.4f} {point.y:.4f} {point.flux:.8e} {int(point.saturation)}"
        )
    return "\n".join(lines) + "\n"
