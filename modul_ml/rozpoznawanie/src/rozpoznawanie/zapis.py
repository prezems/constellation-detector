"""Zapis list kandydatów do tekstu `model_b_pula 1`.

Kolejność kluczy jest częścią kontraktu, tak jak w pliku grafu. Późniejszy
etap dopasowania płytki czyta identyfikator figury i indeksy węzłów. Wartość
funkcji logistycznej jedzie obok indeksu, bo nią ustawiono kolejność, ale
nie jest progiem rysowania i nie nadaje gwieździe numeru katalogowego.
"""

import json

from rozpoznawanie.wniosek import PoolResult


POOL_FORMAT = "model_b_pula 1"


def render_pool(result: PoolResult) -> str:
    """Składa wynik jednego kadru w tekst zakończony znakiem nowej linii.

    Zapis jest wcięty dwoma spacjami, ze znakami Unicode dopuszczonymi tylko
    jako sekwencje ucieczki, tak jak plik grafu. Dzięki temu porównanie
    bajtów nie zależy od tego, czy narzędzie dopisze polskie znaki w
    identyfikatorze. Wartość, której nie liczono, jest pusta, a nie zerem.
    Liczba nieskończona jest błędem wołającego: taki tekst udawałby ocenę
    sieci.
    """

    payload = {
        "format": POOL_FORMAT,
        "odmowa": result.refusal,
        "figury": [_figure(item) for item in result.figures],
    }
    return json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False) + "\n"


def _figure(item) -> dict:
    """Zamienia jedną listę figury na obiekt o stałej kolejności kluczy.

    Klucze idą od nazwy figury, przez regułę długości i progu, do punktów.
    Pusta lista punktów przy figurze niewpuszczonej jest zapisywana jako
    pusta lista, nie jako brak klucza. Brak klucza wyglądałby jak ucięty plik.
    """

    return {
        "identyfikator": item.identifier,
        "gwiazdy_katalogu": item.catalog_stars,
        "dlugosc_listy": item.list_length,
        "logistyczna_obecnosci": item.presence,
        "prog_obecnosci": item.threshold,
        "wpuszczona": item.admitted,
        "punkty": [
            {"indeks": point.index, "logistyczna": point.logistic}
            for point in item.points
        ],
    }
