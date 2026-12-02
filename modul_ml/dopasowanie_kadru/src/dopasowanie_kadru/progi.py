"""Progi dopasowania kadru.

Jednostką kąta w rachunku jest radian. Krótka figura nie jest mierzona
licznikiem większym niż liczba jej gwiazd. Połowa katalogu w kadrze jest
osobnym warunkiem i nie zastępuje okna dwunastu minut.
"""

import math


# Jedna minuta łuku. Pełny obrót ma 360 stopni, a stopień ma 60 minut.
ARC_MINUTE = math.pi / (180.0 * 60.0)

# Błąd położenia środka gwiazdy, dzielony później przez najdłuższy bok.
RATIO_TOLERANCE = 4.0 * ARC_MINUTE

# Druga droga trójki: każdy bok może różnić się o co najwyżej tyle.
ABSOLUTE_SIDE_TOLERANCE = 20.0 * ARC_MINUTE

# Poniżej tej różnicy kolejność boków jednego trójkąta nie jest pewna.
SIDE_ORDER_LIMIT = 2.0 * ARC_MINUTE

# Gwiazda katalogu po rotacji musi leżeć co najwyżej tyle od detekcji.
INLIER_RADIUS = 12.0 * ARC_MINUTE

# Trójkąt cieńszy niż jeden stopień nie wyznacza stabilnej rotacji.
MINIMUM_CORNER = math.pi / 180.0

# Dwie przyjęte rotacje dalej od siebie niż jeden stopień nie są jedną pozą.
ROTATION_TOLERANCE = math.pi / 180.0

# „Jaśniejsza niż 3” znaczy, że liczba wielkości widomej jest mniejsza niż 3.
BRIGHT_LIMIT = 3.0

# Ułamek najjaśniejszych detekcji według strumienia, do testu jasnych gwiazd.
BRIGHT_FRACTION = 0.1

# Figura o co najmniej tylu gwiazdach w kadrze potrzebuje tylu trafień.
SEED_HITS = 5
SEED_OUTSIDE = 2

# Krótka figura ma w kadrze co najwyżej tyle gwiazd i nie ma szóstej.
SHORT_FIGURE_LIMIT = 4

# Poza zostaje, gdy co najmniej tyle wierzchołków katalogu w kadrze jest trafieniami.
FRAME_MATCH_FRACTION = 0.5

# Najpierw ogniskowa z pliku, potem błąd syntetyki, na końcu próba telefonu.
FOCAL_SCALES = (1.0, 0.95, 1.05, 0.9, 1.1)
# Zapisana ogniskowa kadru syntetycznego myli się o co najwyżej tyle.
# Podgląd dodaje ten błąd do okna, którym odróżnia gwiazdę katalogu od szumu,
# bo poza zostaje przy pierwszej skali, która przeszła próg figury.
FOCAL_RECORD_SLACK = 0.05
FOCAL_NEAR = (0.95, 1.05)
FOCAL_WIDE = (0.9, 1.1)

# Mniej niż trzy detekcje nie dają ani jednego trójkąta.
MINIMUM_DETECTIONS = 3

# Pole w poziomie, ten sam przedział co generator syntetyczny (10°–78°).
# Siatka jest logarytmiczna, bo generator losuje ogniskową na logarytmie.
FIELD_MIN_DEG = 10.0
FIELD_MAX_DEG = 78.0
# Krok zgrubny, potem siatka gęstsza między sąsiadami minimum.
# Zapytanie o listy używa gęstszej siatki, żeby połowa kroku na długim
# boku zmieściła się w czterdziestu minutach. Próg przyjęcia boku zostaje
# przy dwudziestu minutach. Luz czterdziestu minut tylko wpuszcza kandydata
# do doprecyzowania.
FIELD_GRID_COARSE = 31
FIELD_GRID_FINE = 17
FIELD_GRID_QUERY = 61
FIELD_COARSE_SIDE = 40.0 * ARC_MINUTE

# Okno trafienia gwiazdy pola w pikselach: cztery odchylenia szumu
# centroidu 1,5 px z generatora. Okno nie rośnie w rogu kadru.
FIELD_WINDOW_PX = 6.0

# Najsilniejsza beczka generatora (`k1` = −0,18). Gwiazda, którą takie
# zakrzywienie przesuwa o więcej niż okno, nie wchodzi do licznika
# ani do mianownika. Inaczej róg dałby się zaliczyć przypadkiem.
FIELD_BARREL_K1 = -0.18

# Zostaje co najmniej tyle trafień. Cztery jest powyżej przypadku przy
# oknie sześciu pikseli i gęstości gwiazd jaśniejszych niż 6,5 wielkości.
FIELD_MIN_HITS = 4

# Ułamek gwiazd pola w oknie, które muszą paść na detekcję.
# Generator zdejmuje 20% gwiazd, więc zostaje około 80%. Trzydzieści
# procent zostawia zapas na szum centroidu, scalenie i brzeg beczki.
FIELD_HIT_FRACTION = 0.30

# Trafień ma być więcej niż oczekiwana liczba trafień przy równomiernym
# rozrzucie detekcji, razy ten mnożnik.
FIELD_CHANCE_MARGIN = 5.0

# Prostokąt trafień ma objąć co najmniej tyle szerokości i tyle wysokości.
# Zbita grupa przy jednej gwieździe tego nie spełnia.
FIELD_SPREAD_FRACTION = 0.10

# Trzeci punkt trójki bierze ten sam zbiór co graf. Liczba 80 jest nazwana
# w triangulacja.jasne, raz dla obu pakietów.
import sys
from pathlib import Path

_JASNE = Path(__file__).resolve().parents[3] / "triangulacja" / "src"
if str(_JASNE) not in sys.path:
    sys.path.insert(0, str(_JASNE))
from triangulacja.jasne import JASNE_PUNKTY as BRIGHT_POINT_LIMIT  # noqa: E402
from triangulacja.jasne import wybrane_wiersze  # noqa: E402

REFUSAL_TOO_FEW = "za_malo_punktow"
REFUSAL_NO_CAMERA = "brak_kamery"
REFUSAL_NO_TRIANGLE = "brak_trojki"
REFUSAL_NO_POSE = "brak_pozy"
REFUSAL_CONFLICT = "konflikt_rotacji"
