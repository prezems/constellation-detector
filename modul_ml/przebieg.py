"""Przebieg od całej treści pliku zdjęcia do opisu figur na nakładce.

Backend podaje bajty całego pliku: nagłówek, blok EXIF i piksele.
Funkcja nie otwiera ścieżki na dysku. Wewnątrz idzie ta sama droga co
dawna strona podglądu na porcie 8772: detekcja punktów, graf co najwyżej
osiemdziesięciu najjaśniejszych, listy sieci, potem rysunek po zgodności
boków z katalogiem. Plików pośrednich backend nie składa i nie czyta.
"""

import io

from modul_ml.kontrakt import (
    FiguraNakladki,
    OdcinekNakladki,
    PunktNakladki,
    WynikRozpoznania,
)
from modul_ml.zrodla import dolacz_zrodla

dolacz_zrodla()

from model_a import SourceError, analyze_frame, load_image, preview_jpeg, to_text
from model_a.types import InputImage
from rozpoznawanie.wagi import load_rules
from rozpoznawanie.wniosek import recognize
from rysunek import dopasuj_z_kodem
from triangulacja import BAD_FLUX, DEGENERATE, NO_CAMERA, TOO_FEW, build_graph, render_json


_GRAPH_CODES = {
    NO_CAMERA: "NO_CAMERA",
    TOO_FEW: "TOO_FEW_POINTS",
    BAD_FLUX: "NO_POSE",
    DEGENERATE: "NO_POSE",
}

_CACHED = None


def rozpoznaj_zdjecie(bajty_zdjecia: bytes) -> WynikRozpoznania:
    """Rozpoznaje figury na całym pliku zdjęcia i mówi, jak je narysować.

    `bajty_zdjecia` to kompletna treść pliku JPEG, PNG, WebP, BMP, TIFF
    albo HEIC/HEIF, trzymana w pamięci. Wynik niesie kadr JPEG po obrocie
    według orientacji EXIF oraz figury w pikselach tego kadru. Pusta
    nakładka ma ustawiony `kod` i pustą listę figur. Reguły rysunku są
    regułami dawnej strony na porcie 8772: skala ogniskowej z pliku
    w przedziale 0,94–1,06, co najmniej połowa wierzchołków na detekcjach
    i jedna poza kadru.
    """

    try:
        image = load_image(io.BytesIO(bajty_zdjecia))
    except (SourceError, OSError, ValueError):
        return _pusty("UNREADABLE_IMAGE")
    detected = analyze_frame(image)
    frame = preview_jpeg(image)
    if detected.refusal == "profil":
        return _pusty("BAD_PROFILE", detected.width, detected.height, frame)
    graph = build_graph(to_text(detected))
    if graph.refusal:
        return _pusty(
            _GRAPH_CODES.get(graph.refusal, "NO_POSE"),
            detected.width,
            detected.height,
            frame,
        )
    network, rules = _siec()
    listed = recognize(render_json(graph), network, rules)
    if listed.refusal:
        return _pusty(
            _GRAPH_CODES.get(listed.refusal, "NO_POSE"),
            detected.width,
            detected.height,
            frame,
        )
    drawn, code = dopasuj_z_kodem(to_text(detected), listed)
    if code or not drawn:
        return _pusty(code or "NO_POSE", detected.width, detected.height, frame)
    return WynikRozpoznania(
        szerokosc=detected.width,
        wysokosc=detected.height,
        kadr_jpeg=frame,
        nakladka_pusta=False,
        kod=None,
        figury=figury_z_rysunku(drawn),
    )


def figury_z_rysunku(rysunek: list[dict]) -> tuple[FiguraNakladki, ...]:
    """Zamienia słowniki rysunku na figury z odcinkami po indeksach punktów.

    Słownik rysunku łączy odcinek parą numerów Hipparcosa. Tutaj ta para
    staje się pozycjami w liście punktów tej figury. Odcinek, którego
    końca nie ma wśród punktów, odpada. Flaga linii przerywanej zostaje
    taka, jaką policzył rysunek.
    """

    figures = []
    for item in rysunek:
        points = tuple(_punkt(point) for point in item["punkty"])
        by_hip = {point.hip: index for index, point in enumerate(points)}
        segments = []
        for segment in item["odcinki"]:
            left = by_hip.get(int(segment["hip_a"]))
            right = by_hip.get(int(segment["hip_b"]))
            if left is None or right is None:
                continue
            segments.append(
                OdcinekNakladki(
                    indeks_a=left,
                    indeks_b=right,
                    przerywany=bool(segment["przerywany"]),
                )
            )
        figures.append(
            FiguraNakladki(
                identyfikator=str(item["identyfikator"]),
                nazwa=str(item["nazwa"]),
                punkty=points,
                odcinki=tuple(segments),
            )
        )
    return tuple(figures)


def _siec():
    """Wczytuje wagi epoki 9 raz na proces i zwraca sieć oraz reguły list.

    Drugie zdjęcie nie czyta pliku wag od nowa. Plik jest
    `model_b_trening/wyniki/wagi.pt` w tym module.
    """

    global _CACHED
    if _CACHED is None:
        _CACHED = load_rules()
    return _CACHED


def _pusty(
    kod: str,
    szerokosc: int = 0,
    wysokosc: int = 0,
    kadr: bytes = b"",
) -> WynikRozpoznania:
    """Składa pustą nakładkę z kodem powodu i, gdy się da, z kadrem JPEG.

    Przy pliku, którego nie da się odczytać, szerokość, wysokość i kadr
    zostają puste. Przy odmowie już po wczytaniu zdjęcia kadr wraca,
    żeby backend mógł pokazać fotografię bez linii.
    """

    return WynikRozpoznania(
        szerokosc=szerokosc,
        wysokosc=wysokosc,
        kadr_jpeg=kadr,
        nakladka_pusta=True,
        kod=kod,
        figury=(),
    )


def _punkt(point: dict) -> PunktNakladki:
    """Przepisuje jeden słownik wierzchołka na zamrożony punkt nakładki.

    Brak numeru wiersza detekcji zostaje wartością `None`, nie zerem,
    bo zero byłoby pierwszym wykrytym punktem.
    """

    raw_index = point["indeks"]
    return PunktNakladki(
        x=float(point["x"]),
        y=float(point["y"]),
        hip=int(point["hip"]),
        wnioskowany=bool(point["wnioskowany"]),
        indeks=None if raw_index is None else int(raw_index),
    )
