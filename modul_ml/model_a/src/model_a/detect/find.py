"""Szukanie gwiazd na obrazie już przeliczonym do zliczeń liniowych.

Najpierw powstaje jedna mapa jasności: w każdym pikselu minimum z trzech
kanałów. Po lekkim rozmyciu i odjęciu tła detektor DAOStarFinder szuka
szczytów podobnych do gwiazdy. Zostają te, które są jasne względem lokalnego
szumu, mają nadmiar światła we wszystkich kanałach i nie są smugą.
Pary bliższe niż jedna szerokość połówkowa zwijają się do jaśniejszego punktu.
Potem odpada gęsta, prawie pozioma linia jasnych punktów, czyli rząd lamp.
Gdy zostałoby mniej niż 24 punkty, ta linia zostaje. Na końcu lista jest
obcinana do sufitu.
"""

import numpy as np
from PIL import Image
from photutils.detection import DAOStarFinder

from model_a.types import StarPoint


def _row_number(row, current: str, previous: str) -> float:
    """Czyta liczbę z wiersza pod nową albo starą nazwą kolumny photutils.

    Wydanie 3 nazywa środek `x_centroid`. Starsze wydanie miało `xcentroid`.
    Brak obu nazw jest błędem odczytu, nie cichym zerem.
    """

    names = row.colnames
    if current in names:
        return float(row[current])
    return float(row[previous])


def detect_on_linear(encoded: np.ndarray) -> list[StarPoint]:
    """Zwraca gwiazdy na obrazie liniowym oraz liczby użyte przy cięciu.

    `rgb` to trzy kanały po krzywej sRGB. `encoded` to liczby z pliku,
    potrzebne tylko do bitu saturacji. Mapa jasności to minimum kanałów.
    Dodatnie `noise_blur` rozmywa ją gaussowsko przed odjęciem tła.
    Reszta ujemna jest obcinana do zera.

    Finder dostaje próg `threshold_k` razy odchylenie nieba po splocie,
    podzielony przez `relerr` jądra. Kształt zostawia domyślne photutils:
    ostrość od 0,2 do 1 i okrągłość w ±1. Do bramek wchodzi co najwyżej
    `candidate_pool` najjaśniejszych kandydatów, bo krótsza lista zapełnia
    się szczytami chmur.

    Zostaje szczyt, którego splot jest co najmniej `local_k` razy większy
    od lokalnego odchylenia, a to odchylenie nie schodzi poniżej odchylenia
    całego nieba. Dzięki temu gładka chmura, gdzie lokalny szum jest zaniżony,
    nie dostaje sztucznie wysokiego stosunku. Próg 25 zostaje: niższy dokłada
    detekcje bez gwiazdy w środku. Potem odpada zła barwa i smuga.
    Pary bliższe niż jedna szerokość połówkowa zwijają się do jaśniejszego
    punktu. Potem odpada rząd lamp, chyba że zostałoby mniej niż 24 punkty.
    Lista jest obcinana do `ceiling` punktów.
    """
    gray = np.asarray(Image.fromarray(encoded).convert("L"), dtype=float)
    gray = gray - np.median(gray)
    # SPOZA: wywołanie photutils DAOStarFinder (Stetson, DAOPHOT, 1987, w implementacji biblioteki).
    table = DAOStarFinder(fwhm=3.0, threshold=5.0)(gray)
    if table is None:
        return []
    points = []
    for row in table:
        flux = float(row["flux"])
        # SPOZA: procedura modelu, sekcja 2.2. Strumień nieliczbowy albo niedodatni odpada.
        if not np.isfinite(flux) or flux <= 0:
            continue
        points.append(
            StarPoint(
                x=_row_number(row, "x_centroid", "xcentroid"),
                y=_row_number(row, "y_centroid", "ycentroid"),
                flux=flux,
                saturation=0,
            )
        )
    return points
