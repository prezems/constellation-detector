"""Tekstowy zapis wyniku."""

from model_a.types import ModelAResult


def to_text(result: ModelAResult) -> str:
    """Składa wynik w tekst UTF-8 zakończony znakiem nowej linii."""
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
        f"kamera: {camera}",
        f"liczba: {len(result.points)}",
        "punkty: x y flux saturacja",
    ]
    for point in result.points:
        lines.append(
            f"{point.x:.4f} {point.y:.4f} {point.flux:.8e} {int(point.saturation)}"
        )
    return "\n".join(lines) + "\n"
