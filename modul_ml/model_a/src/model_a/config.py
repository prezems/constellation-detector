"""Parametry detektora gwiazd. Obiekt jest zamrożony i wolno go współdzielić.

`threshold_k` to wartość startowa z procedury modelu: próg findera wynosi
pięć odchyleń nieba po splocie z jądrem gwiazdy. Na zdjęciach z telefonu
sam ten próg wpuszczał tysiące szczytów szumu, bo szum JPEG-a nie jest
gaussowski. `local_k` równe 25 zostało zmierzone na zdjęciach przykładowych:
przy tej krotności detekcje bez widocznego środka znikają, a gwiazdy o
kontraście widocznym na kadrze zostają. Poniżej 25 przybywają puste detekcje.

Cięcie kształtu jest domyślnym ustawieniem biblioteki photutils: ostrość od
0,2 i okrągłość w zakresie ±1. Węższe 0,3 i ±0,7 wyrzucało gwiazdy leżące na
jasnym pasie chmury, zanim doszły do bramki sygnału. Pula 12000 najjaśniejszych
kandydatów wpuszcza słabszą gwiazdę o widocznym środku. Przy 4000 szerokie
szczyty chmur zajmowały listę wcześniej. Samo poluzowanie kształtu na tej
krótkiej liście wypychało gwiazdy na części kadrów.

Sufit 1000 i scalanie par bliższych niż jedna szerokość połówkowa gwiazdy
pochodzą z procedury modelu, nie z tego pomiaru.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    threshold_k: float = 5.0  # SPOZA: wartość startowa z procedury modelu, sekcja 2.1.
    local_k: float = 25.0
    ceiling: int = 1000  # SPOZA: limit liczby punktów z procedury modelu, sekcja 2.2.
    candidate_pool: int = 12000  # Lista przed bramkami. Przy 4000 szczyty chmur wypychały słabsze gwiazdy.
    noise_blur: float = 0.55
    sharplo: float = 0.2  # Domyślne photutils. Węższe 0,3 gubiło gwiazdy na jasnym pasie.
    sharphi: float = 1.0
    roundness_limit: float = 1.0  # Domyślne photutils, jako ±1. Węższe ±0,7 gubiło te same gwiazdy.
    color_ratio: float = 0.35
    elongation: float = 4.0
    fwhm_min: float = 1.8
    fwhm_max: float = 12.0
    fwhm_default: float = 3.5

    def validate(self) -> None:
        """Odrzuca zestaw, przy którym detektor nie ma określonego cięcia."""
        if self.threshold_k <= 0 or self.local_k <= 0:
            raise ValueError("Krotność progu musi być dodatnia.")
        if self.ceiling <= 0 or self.candidate_pool <= 0:
            raise ValueError("Liczba punktów musi być dodatnia.")
        if self.color_ratio <= 0 or self.color_ratio > 1:
            raise ValueError("Stosunek barwy musi leżeć w (0, 1].")
        if self.fwhm_min <= 0 or self.fwhm_max < self.fwhm_min:
            raise ValueError("Zakres FWHM jest niespójny.")
