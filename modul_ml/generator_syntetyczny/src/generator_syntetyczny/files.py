"""Zapis i odczyt pliku punktów oraz pliku weryfikacji.

Układ pliku punktów jest układem `to_text` z pakietu `model_a`
(`serwisy/model_a/src/model_a/text.py`): te same etykiety po polsku, ta sama
kolejność, UTF-8 i znak nowej linii na końcu. To jest kontrakt oddawany
dalej, nie nazwy zmiennych. Generator nie importuje detektora, żeby nie
wciągać OpenCV do rysowania tekstu. Test porównuje oba zapisy linia po linii.

Plik weryfikacji jest osobny. Model A nie nazywa gwiazdy ani figury, więc
dopisanie HIP do pierwszego pliku łamałoby REQ-CD-A-FUN-01. Etykiety stoją
obok, w tej samej kolejności punktów.

Klucze plików są bez polskich znaków, tak jak `szerokosc` w kontrakcie
detektora. Wartości figur mają spacje (`CON western Ori`), więc lista figur
przy punkcie jest oddzielona od liczb ciągiem ` | `, a kolejne figury
średnikiem. Średnika w identyfikatorze nie ma.
"""

from generator_syntetyczny.frame import POINT_CEILING


def render_frame_text(frame) -> str:
    """Składa kadr w tekst, który czyta się tak samo jak wyjście Modelu A.

    W nagłówku jest rozmiar, profil sRGB, linearyzacja sRGB i orientacja 1.
    Kadr syntetyczny nie ma pliku JPEG. Te trzy pola mówią, że lista jest
    z tej ścieżki, którą detektor oddaje, gdy profil wolno zmierzyć i piksele
    są już w układzie x w prawo, y w dół. Puste `odmowa` znaczy, że punktów
    nie skreślono z powodu profilu.

    `k_progu` i `k_lokalne` są nominalnymi stałymi detektora (5 i 25), a
    `sigma` i `prog` są zerami. Finder na pikselach tu nie stał, więc nie ma
    pomiaru tła. Zera nie udają pomiaru. Dalszy etap bierze z tego pliku
    punkty, saturację i macierz, nie próg findera.

    Macierz jest tą z błędem ogniskowej: fx i fy pomnożone przez skalę,
    środek bez zmiany. Prawdziwa ogniskowa jest tylko w pliku weryfikacji.
    Punkty są już posortowane. Każdy ma x, y, strumień i bit 0 albo 1.
    """

    camera = (
        f"{frame.reported_fx:.4f} {frame.reported_fy:.4f} "
        f"{frame.sensor.cx:.4f} {frame.sensor.cy:.4f}"
    )
    lines = [
        "model_a 1",
        f"szerokosc: {frame.sensor.width}",
        f"wysokosc: {frame.sensor.height}",
        "profil: srgb",
        "linearyzacja: srgb",
        "orientacja: 1",
        f"kamera: {camera}",
        f"fwhm: {frame.fwhm:.4f}",
        f"k_progu: {5.0:.4f}",
        f"k_lokalne: {25.0:.4f}",
        f"sigma: {0.0:.8e}",
        f"prog: {0.0:.8e}",
        f"sufit: {POINT_CEILING}",
        "odmowa: ",
        f"liczba: {len(frame.points)}",
        "punkty: x y flux saturacja",
    ]
    for point in frame.points:
        lines.append(
            f"{point.x:.4f} {point.y:.4f} {point.flux:.8e} {int(point.saturation)}"
        )
    return "\n".join(lines) + "\n"


def render_verification_text(frame, figures, stem: str) -> str:
    """Składa etykiety, prawdziwą kamerę i gwiazdy, które do pliku punktów nie weszły.

    Sekcja `punkty` ma tyle wierszy, ile plik Modelu A, w tej samej kolejności.
    Przy wierszu jest HIP, położenie katalogowe, wielkość widoma, bit szumu,
    bit gwiazdy pola i lista figur. Wierzchołek ma jedynkę przy każdej figurze
    ze swojej listy i zera przy szumie oraz przy gwieździe pola. Gwiazda pola
    ma jedynkę tylko przy gwieździe pola. Szum ma jedynkę tylko przy szumie.
    Wielkość przy gwieździe nasyconej zostaje katalogowa. Obcięty jest strumień,
    nie ta liczba.

    `odcinki` łączą indeksy tej listy. Rysuje się tylko odcinek katalogu,
    którego oba końce zostały.

    `macierz` jest obrotem z katalogu do kamery, wiersz po wierszu. `kamera_prawdziwa`
    rzutowała gwiazdy. `kamera_zapisana` jest tą z pliku punktów.
    `nazwy` idzie w tej samej kolejności co `figury` i niesie pełną nazwę
    (`Antlia`), której podgląd używa zamiast skrótu z identyfikatora.
    """

    rotation = frame.pose.rotation.reshape(-1)
    matrix = " ".join(f"{value:.10f}" for value in rotation)
    true_camera = _camera_text(
        frame.sensor.fx, frame.sensor.fy, frame.sensor.cx, frame.sensor.cy
    )
    reported = _camera_text(
        frame.reported_fx, frame.reported_fy, frame.sensor.cx, frame.sensor.cy
    )
    lines = [
        "weryfikacja 1",
        f"kadr: {stem}",
        f"ziarno: {frame.seed}",
        f"cel: {frame.pose.target_id}",
        f"hip_kotwicy: {frame.pose.anchor_hip}",
        f"szerokosc: {frame.sensor.width}",
        f"wysokosc: {frame.sensor.height}",
        f"pole_poziome_rad: {frame.sensor.field_radians:.10f}",
        f"ekwiwalent_mm: {frame.sensor.equivalent_mm:.6f}",
        f"srodek_ra_h: {frame.pose.ra_hours:.8f}",
        f"srodek_dec_deg: {frame.pose.dec_degrees:.8f}",
        f"obrot_rad: {frame.pose.roll_radians:.10f}",
        f"macierz: {matrix}",
        f"kamera_prawdziwa: {true_camera}",
        f"kamera_zapisana: {reported}",
        f"limit_mag: {frame.magnitude_limit:.4f}",
        f"fwhm: {frame.fwhm:.4f}",
        "figury: " + ";".join(figures.ids),
        "nazwy: " + ";".join(figures.names),
        f"liczba: {len(frame.points)}",
        f"liczba_odcinkow: {len(frame.segments)}",
        "punkty: x y flux saturacja hip ra_h dec_deg mag szum gwiazda_pola | figury",
    ]
    for point in frame.points:
        lines.append(_point_line(point))
    lines.append("odcinki: indeks_figury punkt_a punkt_b")
    for figure_index, start, end in frame.segments:
        lines.append(f"{figure_index} {start} {end}")
    return "\n".join(lines) + "\n"


def _camera_text(fx, fy, cx, cy) -> str:
    """Cztery liczby macierzy w tej samej kolejności co linia `kamera` Modelu A."""

    return f"{fx:.4f} {fy:.4f} {cx:.4f} {cy:.4f}"


def _token(value, pattern: str) -> str:
    """Wypisuje liczbę albo kreskę, gdy wartości katalogowej nie ma (szum)."""

    if value is None:
        return "-"
    return format(value, pattern)


def _figures_field(figure_ids) -> str:
    """Skleja identyfikatory średnikiem. Pusta przynależność to kreska, nie pusty napis."""

    if not figure_ids:
        return "-"
    return ";".join(figure_ids)


def _field_flag(point) -> int:
    """Jedynka tylko wtedy, gdy punkt jest prawdziwą gwiazdą spoza każdej łamanej."""

    if point.noise or point.figure_ids:
        return 0
    return 1


def _point_line(point) -> str:
    """Jeden wiersz sekcji punktów. Kolejność pól jest w nagłówku tej sekcji."""

    hip = str(point.hip) if point.hip >= 0 else "-"
    left = " ".join(
        (
            f"{point.x:.4f}",
            f"{point.y:.4f}",
            f"{point.flux:.8e}",
            str(int(point.saturation)),
            hip,
            _token(point.ra_hours, ".8f"),
            _token(point.dec_degrees, ".8f"),
            _token(point.magnitude, ".4f"),
            str(int(point.noise)),
            str(_field_flag(point)),
        )
    )
    return f"{left} | {_figures_field(point.figure_ids)}"
