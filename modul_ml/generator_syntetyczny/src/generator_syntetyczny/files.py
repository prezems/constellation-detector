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

import math

from generator_syntetyczny.frame import (
    BARREL_K1_MAX,
    BARREL_K1_MIN,
    BARREL_PROBABILITY,
    CENTROID_SIGMA_PX,
    FALSE_POINT_FRACTION,
    FIELD_MAX_DEG,
    FIELD_MIN_DEG,
    FOCAL_SCALE_HALF_WIDTH,
    FWHM_CLEAN_MAX_PX,
    FWHM_CLEAN_MIN_PX,
    FWHM_PHONE_MAX_PX,
    FWHM_PHONE_MIN_PX,
    FWHM_PHONE_PROBABILITY,
    MAGNITUDE_SIGMA,
    POINT_CEILING,
    REMOVAL_FRACTION,
    SATURATION_BRIGHTER_THAN,
    SATURATION_PROBABILITY,
    WIDTH_MAX_PX,
    WIDTH_MIN_PX,
)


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
    którego oba końce zostały. `poza_zbiorem` wymienia prawdziwe gwiazdy
    z pola, których w pliku punktów nie ma, razem z powodem. Tych wierszy
    nie wolno doklejać do grafu. Są po to, żeby dało się sprawdzić budżet
    i nie zgubić statusu gwiazdy usuniętej z detekcji.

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
    counts = frame.counts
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
        f"skala_ogniskowej: {frame.focal_scale:.10f}",
        f"k1: {frame.radial_k1:.10f}",
        f"limit_mag: {frame.magnitude_limit:.4f}",
        f"fwhm: {frame.fwhm:.4f}",
        f"w_kadrze: {counts.in_frame}",
        f"usuniete: {counts.removed}",
        f"falszywe: {counts.false_points}",
        f"nasycenie_kandydaci: {counts.saturation_candidates}",
        f"nasycenie: {counts.saturated}",
        f"poza_kadrem: {counts.left_frame}",
        f"scalone: {counts.merged_away}",
        f"po_scalaniu: {counts.after_merge}",
        f"sciete_sufitem: {counts.cut_by_ceiling}",
        f"bez_gwiazd: {'tak' if frame.without_stars else 'nie'}",
        "figury: " + ";".join(figures.ids),
        "nazwy: " + ";".join(figures.names),
        f"liczba: {len(frame.points)}",
        f"liczba_odcinkow: {len(frame.segments)}",
        f"liczba_poza: {len(frame.omitted)}",
        "punkty: x y flux saturacja hip ra_h dec_deg mag szum gwiazda_pola | figury",
    ]
    for point in frame.points:
        lines.append(_point_line(point))
    lines.append("odcinki: indeks_figury punkt_a punkt_b")
    for figure_index, start, end in frame.segments:
        lines.append(f"{figure_index} {start} {end}")
    lines.append("poza_zbiorem: x y hip ra_h dec_deg mag powod | figury")
    for star in frame.omitted:
        lines.append(_omitted_line(star))
    return "\n".join(lines) + "\n"


class ManifestTally:
    """Liczniki manifestu zbierane kadr po kadrze.

    Trzyma sumy, minima i maksima, a nie listę kadrów. Przy dwustu tysiącach
    kadrów lista obiektów z punktami nie mieści się obok zapisu plików.
    Tekst manifestu jest ten sam, co przy zebraniu tych liczników na końcu
    z pełnej listy: te same pola, ta sama kolejność linii, to samo formatowanie
    liczb.
    """

    def __init__(self, figure_ids) -> None:
        """Zeruje liczniki w kolejności identyfikatorów katalogu.

        Ta kolejność jest potem kolejnością sekcji `cele` i `obecne`.
        Figura, której nie ma na tej liście, nie dostaje wiersza.
        """

        self.figure_ids = tuple(figure_ids)
        self.count = 0
        self.magnitude_limit = None
        self.target_counts = {figure_id: 0 for figure_id in self.figure_ids}
        self.present_counts = {figure_id: 0 for figure_id in self.figure_ids}
        self.totals = {
            "w_kadrze": 0,
            "usuniete": 0,
            "falszywe": 0,
            "nasycenie_kandydaci": 0,
            "nasycenie": 0,
            "poza_kadrem": 0,
            "scalone": 0,
            "sciete_sufitem": 0,
            "punkty": 0,
        }
        self.scale_min = None
        self.scale_max = None
        self.fwhm_min = None
        self.fwhm_max = None
        self.field_min = None
        self.field_max = None
        self.figure_tally = {}
        self.empty_count = 0
        self.barrel_count = 0

    def add(self, frame) -> None:
        """Dolicza jeden kadr i nie zatrzymuje jego punktów.

        Szum nie wnosi figury do `obecne` ani do histogramu `figury_w_kadrach`.
        Beczka jest liczona, gdy k1 jest różne od zera. Kadr bez gwiazd
        katalogu jest osobnym licznikiem, nie wnioskiem z pustego histogramu.
        """

        if self.count == 0:
            self.magnitude_limit = frame.magnitude_limit
        self.count += 1
        self.target_counts[frame.pose.target_id] += 1
        self.totals["w_kadrze"] += frame.counts.in_frame
        self.totals["usuniete"] += frame.counts.removed
        self.totals["falszywe"] += frame.counts.false_points
        self.totals["nasycenie_kandydaci"] += frame.counts.saturation_candidates
        self.totals["nasycenie"] += frame.counts.saturated
        self.totals["poza_kadrem"] += frame.counts.left_frame
        self.totals["scalone"] += frame.counts.merged_away
        self.totals["sciete_sufitem"] += frame.counts.cut_by_ceiling
        self.totals["punkty"] += len(frame.points)
        self.scale_min, self.scale_max = _wider(self.scale_min, self.scale_max, frame.focal_scale)
        self.fwhm_min, self.fwhm_max = _wider(self.fwhm_min, self.fwhm_max, frame.fwhm)
        degrees = math.degrees(frame.sensor.field_radians)
        self.field_min, self.field_max = _wider(self.field_min, self.field_max, degrees)
        if frame.without_stars:
            self.empty_count += 1
        if frame.radial_k1 != 0.0:
            self.barrel_count += 1
        seen = set()
        for point in frame.points:
            if point.noise:
                continue
            seen.update(point.figure_ids)
        for figure_id in seen:
            self.present_counts[figure_id] += 1
        self.figure_tally[len(seen)] = self.figure_tally.get(len(seen), 0) + 1


def _wider(low, high, value):
    """Rozsuwa zapisane minimum i maksimum o jedną nową wartość.

    Pusta para na początku bierze tę wartość z obu stron. Dalej zostaje
    zwykłe porównanie, to samo co `min` i `max` po zebraniu całej listy.
    """

    if low is None:
        return value, value
    return min(low, value), max(high, value)


def format_manifest(
    tally: ManifestTally,
    seed: int,
    skipped_ids,
    field_min_deg: float = FIELD_MIN_DEG,
    field_max_deg: float = FIELD_MAX_DEG,
    empty_fraction: float = 0.0,
) -> str:
    """Składa tekst manifestu z liczników, bez drugiej pętli po kadrach.

    Kolejność linii i format liczb są te same co przy przejściu po liście
    kadrów. Pusty tally, którego ta funkcja normalnie nie dostaje, wypisuje
    kreskę przy polu i przy szerokości połówkowej oraz skalę ogniskowej 1.
    """

    if tally.scale_min is None:
        scale_min = 1.0
        scale_max = 1.0
    else:
        scale_min = tally.scale_min
        scale_max = tally.scale_max
    skipped = ";".join(skipped_ids) if skipped_ids else "-"
    if tally.count:
        limit_line = f"limit_mag: {tally.magnitude_limit:.4f}"
    else:
        limit_line = "limit_mag: -"
    if tally.field_min is None:
        field_line = "pole_w_zestawie_stopnie: -"
    else:
        field_line = f"pole_w_zestawie_stopnie: {tally.field_min:.2f} {tally.field_max:.2f}"
    if tally.fwhm_min is None:
        fwhm_line = "fwhm_w_zestawie_px: -"
    else:
        fwhm_line = f"fwhm_w_zestawie_px: {tally.fwhm_min:.3f} {tally.fwhm_max:.3f}"
    lines = [
        "zestaw 1",
        f"liczba_kadrow: {tally.count}",
        f"ziarno: {seed}",
        "format_kadru: model_a 1",
        limit_line,
        f"pole_stopnie: {float(field_min_deg):.1f} {float(field_max_deg):.1f}",
        "rozklad_pola: log_ogniskowa",
        field_line,
        f"piksele_szerokosci: {WIDTH_MIN_PX} {WIDTH_MAX_PX}",
        f"szum_centroidu_px: {CENTROID_SIGMA_PX:.1f}",
        f"usuniete_udzial: {REMOVAL_FRACTION:.2f}",
        f"falszywe_udzial: {FALSE_POINT_FRACTION:.2f}",
        f"saturacja_mag: {SATURATION_BRIGHTER_THAN:.1f}",
        f"saturacja_prawdopodobienstwo: {SATURATION_PROBABILITY:.2f}",
        f"blad_ogniskowej: {FOCAL_SCALE_HALF_WIDTH:.2f}",
        f"beczka_udzial: {BARREL_PROBABILITY:.2f}",
        f"beczka_k1: {BARREL_K1_MIN:.2f} {BARREL_K1_MAX:.2f}",
        f"szum_magnitudy: {MAGNITUDE_SIGMA:.2f}",
        f"kadry_z_beczka: {tally.barrel_count}",
        f"fwhm_zbior_px: {FWHM_CLEAN_MIN_PX:.3f} {FWHM_CLEAN_MAX_PX:.3f}",
        f"fwhm_telefon_px: {FWHM_PHONE_MIN_PX:.3f} {FWHM_PHONE_MAX_PX:.3f}",
        f"fwhm_telefon_udzial: {FWHM_PHONE_PROBABILITY:.2f}",
        fwhm_line,
        f"sufit: {POINT_CEILING}",
        f"pominiete_figury: {skipped}",
        f"kadry_bez_gwiazd: {tally.empty_count}",
        f"udzial_kadrow_bez_gwiazd: {float(empty_fraction):.2f}",
        "figury_w_kadrach:",
    ]
    for figure_count in sorted(tally.figure_tally):
        lines.append(f"{figure_count} {tally.figure_tally[figure_count]}")
    lines.extend([
        f"w_kadrze: {tally.totals['w_kadrze']}",
        f"usuniete: {tally.totals['usuniete']}",
        f"falszywe: {tally.totals['falszywe']}",
        f"nasycenie_kandydaci: {tally.totals['nasycenie_kandydaci']}",
        f"nasycenie: {tally.totals['nasycenie']}",
        f"poza_kadrem: {tally.totals['poza_kadrem']}",
        f"scalone: {tally.totals['scalone']}",
        f"sciete_sufitem: {tally.totals['sciete_sufitem']}",
        f"punkty: {tally.totals['punkty']}",
        f"skala_ogniskowej_min: {scale_min:.10f}",
        f"skala_ogniskowej_max: {scale_max:.10f}",
        "cele:",
    ])
    for figure_id in tally.figure_ids:
        lines.append(f"{figure_id} {tally.target_counts[figure_id]}")
    lines.append("obecne:")
    for figure_id in tally.figure_ids:
        lines.append(f"{figure_id} {tally.present_counts[figure_id]}")
    return "\n".join(lines) + "\n"


def render_manifest(
    frames,
    figures,
    seed: int,
    skipped_ids,
    field_min_deg: float = FIELD_MIN_DEG,
    field_max_deg: float = FIELD_MAX_DEG,
    empty_fraction: float = 0.0,
) -> str:
    """Zbiera parametry zestawu i liczebność figur.

    Na górze są udziały z budżetu, takie jakie każe REQ-CD-B-FUN-10, oraz
    zakres pola i pikseli. `pole_stopnie` jest zakresem podanym przy
    uruchomieniu, `rozklad_pola` mówi, że kąt wyszedł z logarytmu ogniskowej.
    `pole_w_zestawie_stopnie` jest najwęższym i najszerszym kadrem, który
    naprawdę powstał. `fwhm_zbior_px` i `fwhm_telefon_px` są przedziałami
    z pomiaru Modelu A, `fwhm_telefon_udzial` jest szansą drugiego z nich,
    a `fwhm_w_zestawie_px` jest najmniejszą i największą szerokością wpisaną
    do kadrów.     `figury_w_kadrach` liczy, ile różnych figur ma jeszcze
    wierzchołek w pliku punktów po budżecie szumu: wiersz `2 40` znaczy,
    że czterdzieści kadrów ma w pliku dokładnie dwie figury. Wąski kadr
    ląduje przy 1 i 2, szeroki przy większych liczbach. Kadr bez gwiazd
    katalogu ląduje przy zerze: w pliku zostały same punkty szumu.

    `kadry_bez_gwiazd` jest liczbą takich kadrów. `udzial_kadrow_bez_gwiazd`
    jest udziałem z konfiguracji, nie udziałem po zaokrągleniu do sztuk.
    Przy udziale zero obie liczby są zerem i zestaw ma ten sam skład co
    przed tym polem.

    Niżej są sumy z rzeczywistych kadrów: ile gwiazd weszło w prostokąt,
    ile zdjęto, ile dołożono. Przy małych kadrach zaokrąglenie udziału do
    liczby sztuk sprawia, że suma nie jest idealnym procentem. Manifest
    podaje i regułę, i sumę.

    `cele` liczy, na którą figurę kadr był nastawiony. Te liczebności różnią
    się co najwyżej o jeden.     `obecne` liczy, na ilu kadrach figura ma choć
    jeden wierzchołek w pliku punktów. To drugie nie jest równomierne: szerokie
    pole zabiera sąsiadów, a ważone 20% zdejmuje przede wszystkim słabe
    wierzchołki. Równany jest cel, nie przypadek sąsiedztwa.
    """

    tally = ManifestTally(figures.ids)
    for frame in frames:
        tally.add(frame)
    return format_manifest(
        tally,
        seed,
        skipped_ids,
        field_min_deg=field_min_deg,
        field_max_deg=field_max_deg,
        empty_fraction=empty_fraction,
    )



def parse_frame_text(text: str):
    """Czyta plik punktów i oddaje nagłówek oraz listę czwórek.

    Nagłówek to słownik etykieta → wartość, bez linii `model_a 1` i bez
    linii rozpoczynającej punkty. Pusta odmowa zostaje pustym napisem.
    Punkt to x, y, strumień i bit nasycenia. Funkcja nie liczy nieba.
    Służy do sprawdzenia, że zapis da się wczytać tym samym podziałem,
    którego użyje dalszy etap i strona podglądu.
    """

    lines = _lines(text)
    if not lines or lines[0] != "model_a 1":
        raise ValueError("To nie jest plik modelu A w wersji 1.")
    header = {}
    points = []
    reading_points = False
    for line in lines[1:]:
        if line.startswith("punkty:"):
            reading_points = True
            continue
        if not reading_points:
            key, value = line.split(":", 1)
            header[key.strip()] = value.strip()
            continue
        if not line.strip():
            continue
        x_text, y_text, flux_text, saturation_text = line.split()
        points.append(
            {
                "x": float(x_text),
                "y": float(y_text),
                "flux": float(flux_text),
                "saturation": int(saturation_text),
            }
        )
    if int(header["liczba"]) != len(points):
        raise ValueError("Pole liczba nie zgadza się z liczbą wierszy punktów.")
    return header, points


def parse_verification_text(text: str):
    """Czyta plik weryfikacji: nagłówek, punkty, odcinki i gwiazdy poza zbiorem.

    Rozpoznaje trzy sekcje po linii zaczynającej się od `punkty:`, `odcinki:`
    albo `poza_zbiorem:`. Wiersz punktu jest dzielony na ` | `. Po lewej jest
    dziesięć pól, po prawej lista figur albo kreska. Brak którejś sekcji jest
    błędem: plik bez odcinków ma ich liczbę zero, ale nagłówek sekcji zostaje.
    """

    lines = _lines(text)
    if not lines or lines[0] != "weryfikacja 1":
        raise ValueError("To nie jest plik weryfikacji w wersji 1.")
    header = {}
    points = []
    segments = []
    omitted = []
    mode = "header"
    for line in lines[1:]:
        if line.startswith("punkty:"):
            mode = "points"
            continue
        if line.startswith("odcinki:"):
            mode = "segments"
            continue
        if line.startswith("poza_zbiorem:"):
            mode = "omitted"
            continue
        if mode == "header":
            key, value = line.split(":", 1)
            header[key.strip()] = value.strip()
            continue
        if not line.strip():
            continue
        if mode == "points":
            points.append(_parse_point_line(line))
        elif mode == "segments":
            figure_index, start, end = line.split()
            segments.append((int(figure_index), int(start), int(end)))
        else:
            omitted.append(_parse_omitted_line(line))
    if int(header["liczba"]) != len(points):
        raise ValueError("Pole liczba nie zgadza się z punktami weryfikacji.")
    if int(header["liczba_odcinkow"]) != len(segments):
        raise ValueError("Pole liczba_odcinkow nie zgadza się z odcinkami.")
    if int(header["liczba_poza"]) != len(omitted):
        raise ValueError("Pole liczba_poza nie zgadza się z listą poza zbiorem.")
    return header, points, segments, omitted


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


def _omitted_line(star) -> str:
    """Jeden wiersz gwiazdy, której nie ma w pliku punktów, z powodem po magnitudzie."""

    hip = str(star.hip) if star.hip >= 0 else "-"
    left = " ".join(
        (
            f"{star.x:.4f}",
            f"{star.y:.4f}",
            hip,
            f"{star.ra_hours:.8f}",
            f"{star.dec_degrees:.8f}",
            f"{star.magnitude:.4f}",
            star.reason,
        )
    )
    return f"{left} | {_figures_field(star.figure_ids)}"


def _parse_point_line(line: str) -> dict:
    """Rozbija wiersz punktu na liczby i krotkę figur."""

    left, separator, right = line.partition(" | ")
    if separator != " | ":
        raise ValueError("Wiersz punktu nie ma rozdzielenia listy figur.")
    tokens = left.split()
    if len(tokens) != 10:
        raise ValueError("Wiersz punktu nie ma dziesięciu pól przed listą figur.")
    return {
        "x": float(tokens[0]),
        "y": float(tokens[1]),
        "flux": float(tokens[2]),
        "saturation": int(tokens[3]),
        "hip": None if tokens[4] == "-" else int(tokens[4]),
        "ra_hours": None if tokens[5] == "-" else float(tokens[5]),
        "dec_degrees": None if tokens[6] == "-" else float(tokens[6]),
        "magnitude": None if tokens[7] == "-" else float(tokens[7]),
        "noise": int(tokens[8]),
        "field": int(tokens[9]),
        "figures": () if right == "-" else tuple(right.split(";")),
    }


def _parse_omitted_line(line: str) -> dict:
    """Rozbija wiersz gwiazdy spoza zbioru punktów."""

    left, separator, right = line.partition(" | ")
    if separator != " | ":
        raise ValueError("Wiersz gwiazdy poza zbiorem nie ma listy figur.")
    tokens = left.split()
    if len(tokens) != 7:
        raise ValueError("Wiersz gwiazdy poza zbiorem nie ma siedmiu pól.")
    return {
        "x": float(tokens[0]),
        "y": float(tokens[1]),
        "hip": None if tokens[2] == "-" else int(tokens[2]),
        "ra_hours": float(tokens[3]),
        "dec_degrees": float(tokens[4]),
        "magnitude": float(tokens[5]),
        "reason": tokens[6],
        "figures": () if right == "-" else tuple(right.split(";")),
    }


def _lines(text: str) -> list:
    """Dzieli tekst na linie i zdejmuje końcową pustą linię dodaną przy zapisie."""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if normalized.startswith("\ufeff"):
        normalized = normalized[1:]
    lines = normalized.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines
