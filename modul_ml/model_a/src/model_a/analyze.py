"""Wejście biblioteki: plik albo bajty wchodzą, tabela punktów wychodzi.

Wywołanie nie trzyma stanu między kadrami. Wolno je puszczać równolegle
na osobnych zdjęciach. Domyślna konfiguracja jest zamrożona i wolno ją
współdzielić.
"""

from model_a.config import Config
from model_a.detect.find import detect_on_linear
from model_a.preprocess.load import load_image
from model_a.types import InputImage, ModelAResult, SourceError

DEFAULT = Config()


def analyze_frame(image: InputImage, config: Config | None = None) -> ModelAResult:
    """Szuka gwiazd na kadrze już wczytanym przez `load_image`.

    Gdy profil nie pozwala mierzyć strumienia, lista punktów jest pusta,
    a `refusal` ma wartość `profil`. Finder wtedy nie startuje. Wymiary,
    orientacja i macierz kamery i tak wracają, jeśli dało się je odczytać.
    """
    settings = config or DEFAULT
    settings.validate()
    # SPOZA: procedura modelu, sekcja 1.3. Obcy profil albo obraz już liniowy nie wchodzi do findera.
    if image.refusal or image.linear is None:
        return ModelAResult(
            points=[],
            width=image.width,
            height=image.height,
            profile=image.profile.name,
            linearization=image.profile.linearization,
            orientation=image.orientation,
            camera=image.camera,
            fwhm=0.0,
            threshold_k=settings.threshold_k,
            local_k=settings.local_k,
            sigma=0.0,
            threshold=0.0,
            ceiling=settings.ceiling,
            refusal=image.refusal or "profil",
        )
    points, stats = detect_on_linear(
        image.linear,
        image.encoded,
        image.code_max,
        settings,
    )
    return ModelAResult(
        points=points,
        width=image.width,
        height=image.height,
        profile=image.profile.name,
        linearization=image.profile.linearization,
        orientation=image.orientation,
        camera=image.camera,
        fwhm=stats.fwhm,
        threshold_k=settings.threshold_k,
        local_k=settings.local_k,
        sigma=stats.sigma,
        threshold=stats.threshold,
        ceiling=settings.ceiling,
        refusal="",
    )


def analyze(source, config: Config | None = None) -> ModelAResult:
    """Wczytuje zdjęcie i zwraca punkty gwiazd.

    `source` to ścieżka, bajty pliku albo obiekt z metodą `read`.
    Wynik nie zawiera pikseli. Przy obcym profilu barwnym lista punktów
    jest pusta, a `refusal` ma wartość `profil`. Kadr o krótszym boku
    poniżej 32 pikseli jest błędem `SourceError`, nie pustym wynikiem.
    """
    image = load_image(source)
    if min(image.height, image.width) < 32:
        raise SourceError("Kadr jest za mały.")
    return analyze_frame(image, config)
