"""Zapis nakładki do tekstu `nakladka 1`.

Kolejność kluczy jest częścią kontraktu. Plik niesie tylko to, co ma
narysować późniejszy obraz: identyfikator figury, piksele wierzchołków,
numer katalogu Hipparcosa, znacznik punktu domniemanego i odcinki jako
pary indeksów. Nazwa figury, strumień i wartość funkcji logistycznej do
tego pliku nie wchodzą.
"""

import json

from dopasowanie_kadru.dopasowanie import Overlay, OverlayFigure, OverlayPoint


OVERLAY_FORMAT = "nakladka 1"


def render_overlay(result: Overlay) -> str:
    """Składa wynik jednego kadru w tekst zakończony znakiem nowej linii.

    Zapis jest wcięty dwoma spacjami. Znaki spoza podstawowego alfabetu
    łacińskiego idą sekwencją ucieczki, tak jak plik list kandydatów.
    Identyfikatory figur i nazwy odmowy mieszczą się w tym alfabecie.
    Liczba nieskończona jest błędem wołającego: taki tekst udawałby piksel.
    Przy odmowie lista figur jest pusta, a szerokość i wysokość zostają,
    żeby było widać, którego kadru dotyczy odmowa.
    """

    payload = {
        "format": OVERLAY_FORMAT,
        "odmowa": result.refusal,
        "szerokosc": result.width,
        "wysokosc": result.height,
        "figury": [_figure(item) for item in result.figures],
    }
    return json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False) + "\n"


def _figure(item: OverlayFigure) -> dict:
    """Zamienia jedną figurę nakładki na obiekt o stałej kolejności kluczy.

    Najpierw identyfikator, potem punkty, potem odcinki. Pusta lista
    punktów albo odcinków jest zapisywana jako pusta lista, nie jako brak
    klucza. Nazwa figury nie jest kluczem tego obiektu.
    """

    return {
        "identyfikator": item.identifier,
        "punkty": [_point(point) for point in item.points],
        "odcinki": [list(segment) for segment in item.segments],
    }


def _point(point: OverlayPoint) -> dict:
    """Zamienia jeden wierzchołek na obiekt piksela, numeru i znacznika.

    `wnioskowany` jest prawdą, gdy piksel pochodzi z rzutowania, a nie z
    detekcji. Współrzędne są zwykłymi liczbami, nie tablicą rachunku.
    """

    return {
        "x": float(point.x),
        "y": float(point.y),
        "hip": int(point.hip),
        "wnioskowany": bool(point.inferred),
    }
