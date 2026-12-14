"""Wejście biblioteki: plik albo bajty wchodzą, tabela punktów wychodzi."""

from model_a.detect.find import detect_on_linear
from model_a.preprocess.load import load_image
from model_a.types import InputImage, ModelAResult, SourceError


def analyze_frame(image: InputImage) -> ModelAResult:
    """Szuka gwiazd na kadrze już wczytanym przez `load_image`."""
    points = detect_on_linear(image.encoded)
    return ModelAResult(
        points=points,
        width=image.width,
        height=image.height,
        camera=image.camera,
        refusal="",
    )


def analyze(source) -> ModelAResult:
    """Wczytuje zdjęcie i zwraca punkty gwiazd."""
    image = load_image(source)
    if min(image.height, image.width) < 32:
        raise SourceError("Kadr jest za mały.")
    return analyze_frame(image)
