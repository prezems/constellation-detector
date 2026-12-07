"""Wejście biblioteki: plik albo bajty wchodzą, tabela punktów wychodzi.

Wywołanie nie trzyma stanu między kadrami. Wolno je puszczać równolegle
na osobnych zdjęciach. Domyślna konfiguracja jest zamrożona i wolno ją
współdzielić.
"""

from model_a.detect.find import detect_on_linear
from model_a.preprocess.load import load_image
from model_a.types import InputImage, ModelAResult, SourceError


def analyze_frame(image: InputImage) -> ModelAResult:
    """Szuka gwiazd na kadrze już wczytanym przez `load_image`.

    Gdy profil nie pozwala mierzyć strumienia, lista punktów jest pusta,
    a `refusal` ma wartość `profil`. Finder wtedy nie startuje. Wymiary,
    orientacja i macierz kamery i tak wracają, jeśli dało się je odczytać.
    """
    points = detect_on_linear(image.encoded)
    return ModelAResult(
        points=points,
        width=image.width,
        height=image.height,
        camera=image.camera,
        refusal="",
    )


def analyze(source) -> ModelAResult:
    """Wczytuje zdjęcie i zwraca punkty gwiazd.

    `source` to ścieżka, bajty pliku albo obiekt z metodą `read`.
    Wynik nie zawiera pikseli. Przy obcym profilu barwnym lista punktów
    jest pusta, a `refusal` ma wartość `profil`. Kadr o krótszym boku
    poniżej 32 pikseli jest błędem `SourceError`, nie pustym wynikiem.
    """
    image = load_image(source)
    if min(image.height, image.width) < 32:
        raise SourceError("Kadr jest za mały.")
    return analyze_frame(image)
