"""Kontrakt funkcji, którą backend woła ze zdjęciem."""

import io
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modul_ml import rozpoznaj_zdjecie
from modul_ml.przebieg import figury_z_rysunku


def _png_bez_ogniskowej(width: int = 64, height: int = 48) -> bytes:
    """Składa mały plik PNG o stałej jasności, bez bloku EXIF i bez ogniskowej."""

    image = Image.new("RGB", (width, height), (8, 8, 12))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_male_zdjecie_bez_ogniskowej_daje_pusta_nakladke():
    """Mały plik bez ogniskowej nie rysuje figur i podaje kod pustki.

    Kadr da się odczytać, więc wraca JPEG po obrocie. Lista figur jest pusta.
    Kod jest albo brakiem punktów do trójkąta, albo brakiem ogniskowej,
    zależnie od tego, czy detektor zostawił mniej niż trzy punkty.
    """

    result = rozpoznaj_zdjecie(_png_bez_ogniskowej())
    assert result.nakladka_pusta is True
    assert result.figury == ()
    assert result.kod in {"TOO_FEW_POINTS", "NO_CAMERA"}
    assert result.szerokosc == 64
    assert result.wysokosc == 48
    assert result.kadr_jpeg[:2] == b"\xff\xd8"


def test_nieczytelne_bajty_daja_kod_pliku():
    """Treść, która nie jest obrazem, nie jest udawana pustym niebem."""

    result = rozpoznaj_zdjecie(b"to nie jest zdjecie")
    assert result.kod == "UNREADABLE_IMAGE"
    assert result.nakladka_pusta is True
    assert result.figury == ()
    assert result.kadr_jpeg == b""
    assert result.szerokosc == 0
    assert result.wysokosc == 0


def test_odcinek_wskazuje_indeks_punktu_figury():
    """Para numerów Hipparcosa ze słownika rysunku staje się pozycją w punktach.

    Linia zostaje przerywana, gdy rysunek tak ją oznaczył. Koniec, którego
    nie ma na liście punktów, nie tworzy odcinka.
    """

    figures = figury_z_rysunku(
        [
            {
                "identyfikator": "CON western Ori",
                "nazwa": "Orion",
                "punkty": [
                    {"x": 10.0, "y": 20.0, "hip": 27989, "wnioskowany": False, "indeks": 3},
                    {"x": 40.0, "y": 50.0, "hip": 26727, "wnioskowany": True, "indeks": None},
                ],
                "odcinki": [
                    {"hip_a": 27989, "hip_b": 26727, "przerywany": True},
                    {"hip_a": 27989, "hip_b": 1, "przerywany": False},
                ],
            }
        ]
    )
    assert len(figures) == 1
    figure = figures[0]
    assert figure.identyfikator == "CON western Ori"
    assert figure.nazwa == "Orion"
    assert figure.punkty[1].wnioskowany is True
    assert figure.punkty[1].indeks is None
    assert len(figure.odcinki) == 1
    segment = figure.odcinki[0]
    assert (segment.indeks_a, segment.indeks_b) == (0, 1)
    assert segment.przerywany is True
