"""Wspólne kadry testowe: kwadrat czterech punktów i oś 88 figur."""

from pathlib import Path

import pytest

from model_b.loader import figure_ids_from_catalog, join_texts


REPO = Path(__file__).resolve().parents[3]
SQUARE_POINTS = (
    (0.0, 0.0, 1000.0, 0),
    (3.0, 0.0, 100.0, 1),
    (3.0, 3.0, 10.0, 0),
    (0.0, 3.0, 1.0, 0),
)


@pytest.fixture(scope="session")
def figure_ids():
    """Kolejność głów z pliku western. Testy etykiet nie wymyślają własnej osi."""

    return figure_ids_from_catalog(REPO / "dane" / "figury_western.json")


def model_a_text(points, camera="100.0000 100.0000 1.5000 1.5000") -> str:
    """Składa minimalny plik `model_a 1` z tą samą precyzją, co weryfikacja.

    Wspólny format sprawia, że porównanie x, y i strumienia w loaderze
    widzi te same liczby, a nie dwa różne zaokrąglenia jednego floata.
    """

    lines = [
        "model_a 1",
        "szerokosc: 4000",
        "wysokosc: 4000",
        "profil: srgb",
        "linearyzacja: srgb",
        "orientacja: 1",
        f"kamera: {camera}",
        "fwhm: 2.0000",
        "k_progu: 5.0000",
        "k_lokalne: 25.0000",
        "sigma: 0.00000000e+00",
        "prog: 0.00000000e+00",
        "sufit: 1000",
        "odmowa: ",
        f"liczba: {len(points)}",
        "punkty: x y flux saturacja",
    ]
    for x, y, flux, saturation in points:
        lines.append(f"{x:.4f} {y:.4f} {flux:.8e} {int(saturation)}")
    return "\n".join(lines) + "\n"


def verification_text(points, labels, figure_ids, *, name, seed, target) -> str:
    """Składa weryfikację o tej samej kolejności punktów co plik Modelu A.

    `labels` to trójki (szum, gwiazda pola, krotka identyfikatorów).
    Po odcinkach jest jeden wiersz `poza_zbiorem`, żeby test mógł sprawdzić,
    że nie stał się piątym węzłem.
    """

    lines = [
        "weryfikacja 1",
        f"kadr: {name}",
        f"ziarno: {seed}",
        f"cel: {target}",
        "figury: " + ";".join(figure_ids),
        f"liczba: {len(points)}",
        "liczba_odcinkow: 0",
        "liczba_poza: 1",
        "punkty: x y flux saturacja hip ra_h dec_deg mag szum gwiazda_pola | figury",
    ]
    for (x, y, flux, saturation), (noise, field, figures) in zip(points, labels):
        if noise:
            hip, ra, dec, mag = "-", "-", "-", "-"
        else:
            hip, ra, dec, mag = "677", "1.00000000", "2.00000000", "3.0000"
        listed = "-" if not figures else ";".join(figures)
        lines.append(
            f"{x:.4f} {y:.4f} {flux:.8e} {int(saturation)} "
            f"{hip} {ra} {dec} {mag} {int(noise)} {int(field)} | {listed}"
        )
    lines.append("odcinki: indeks_figury punkt_a punkt_b")
    lines.append("poza_zbiorem: x y hip ra_h dec_deg mag powod | figury")
    lines.append("9.0000 9.0000 1 1.00000000 2.00000000 6.0000 usunieta | -")
    return "\n".join(lines) + "\n"


@pytest.fixture
def square_sample(figure_ids):
    """Cztery punkty: wierzchołek dwóch figur, szum, gwiazda pola, inna figura.

    `cel` wskazuje siódmą figurę osi. Żaden punkt jej nie niesie. Test
    sprawdza, że loader nie zamienia celu kadru na jedynkę.
    """

    labels = (
        (0, 0, (figure_ids[0], figure_ids[1])),
        (1, 0, ()),
        (0, 1, ()),
        (0, 0, (figure_ids[4],)),
    )
    return join_texts(
        model_a_text(SQUARE_POINTS),
        verification_text(
            SQUARE_POINTS,
            labels,
            figure_ids,
            name="0001",
            seed=2,
            target=figure_ids[7],
        ),
        figure_ids,
        number=1,
        stem="0001",
    )
