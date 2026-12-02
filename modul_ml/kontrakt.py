"""Pola, które backend dostaje z powrotem po oddaniu całego pliku zdjęcia.

Układ pikseli jest układem kadru po zastosowaniu orientacji z wymiennego
formatu pliku obrazu (EXIF, znacznik 274). Oś x rośnie w prawo, oś y w dół,
początek jest w lewym górnym rogu. Numer `hip` jest numerem gwiazdy
w katalogu Hipparcosa. Punkt wnioskowany jest rzutem katalogu, a nie
środkiem detekcji. Odcinek wskazuje pozycje w liście punktów tej samej
figury. Linia jest przerywana, gdy choć jeden koniec jest wnioskowany.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PunktNakladki:
    """Jeden wierzchołek figury w pikselach kadru po obrocie.

    `indeks` jest numerem wiersza detekcji, od zera. Przy punkcie
    wnioskowanym jest pusty, bo tego piksela nie zmierzył detektor.
    """

    x: float
    y: float
    hip: int
    wnioskowany: bool
    indeks: int | None


@dataclass(frozen=True)
class OdcinekNakladki:
    """Jeden odcinek łamanej figury.

    `indeks_a` i `indeks_b` są pozycjami w `punkty` tej samej figury,
    nie numerami Hipparcosa i nie numerami wierszy detekcji.
    `przerywany` jest prawdą, gdy choć jeden koniec jest wnioskowany.
    """

    indeks_a: int
    indeks_b: int
    przerywany: bool


@dataclass(frozen=True)
class FiguraNakladki:
    """Jedna figura, którą backend ma narysować na kadrze.

    `identyfikator` ma postać `CON western Ori`. `nazwa` jest podpisem
    czytelnym dla człowieka, na przykład `Orion`. Kolejność punktów jest
    kolejnością gwiazd figury w katalogu kresek, z pominięciem gwiazd
    poza prostokątem kadru.
    """

    identyfikator: str
    nazwa: str
    punkty: tuple[PunktNakladki, ...]
    odcinki: tuple[OdcinekNakladki, ...]


@dataclass(frozen=True)
class WynikRozpoznania:
    """Odpowiedź funkcji `rozpoznaj_zdjecie`.

    `szerokosc` i `wysokosc` są rozmiarem kadru po obrocie. `kadr_jpeg`
    jest tym kadrem zapisanym jako JPEG bez metadanych. Współrzędne
    punktów odnoszą się do pikseli tego JPEG-a, nie do surowego pliku
    z aparatu. Przy narysowanych figurach `nakladka_pusta` jest fałszem,
    a `kod` jest pusty. Przy pustej nakładce `figury` jest pustą krotką,
    a `kod` jest jednym z napisów: `UNREADABLE_IMAGE`, `BAD_PROFILE`,
    `NO_CAMERA`, `TOO_FEW_POINTS`, `NO_POSE`, `POSE_CONFLICT`.
    """

    szerokosc: int
    wysokosc: int
    kadr_jpeg: bytes
    nakladka_pusta: bool
    kod: str | None
    figury: tuple[FiguraNakladki, ...]
