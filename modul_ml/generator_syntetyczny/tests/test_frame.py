"""Kontrakt jednego kadru: format Modelu A, etykiety, budżet, brak bliskich par."""

import math

import numpy as np
import pytest

from generator_syntetyczny.batch import empty_frame_numbers, frame_stem, generate_set, spread_targets
from generator_syntetyczny.catalog import directions_from_radec
from generator_syntetyczny.files import parse_frame_text, parse_verification_text
from generator_syntetyczny.frame import (
    FWHM_CLEAN_MAX_PX,
    FWHM_CLEAN_MIN_PX,
    FWHM_PHONE_MAX_PX,
    FWHM_PHONE_MIN_PX,
    NOMINAL_FWHM_PX,
    POINT_CEILING,
    PointRecord,
    build_segments,
    choose_sensor,
    faint_removal_weights,
    flux_from_magnitude,
    merge_records,
    sample_fwhm,
    share_count,
)
from generator_syntetyczny.sky import (
    apply_barrel,
    camera_rotation,
    project_directions,
    rays_from_pixels,
    remove_barrel,
)
from model_a.text import to_text
from model_a.types import CameraMatrix, ModelAResult, StarPoint


def _record(x, y, flux, hip=1, noise=0, figures=()):
    """Składa jeden punkt kadru syntetycznego o podanym pikselu, strumieniu i numerze.

    Reszta pól, których dany test nie rusza, dostaje stałe wartości."""
    return PointRecord(
        x=x,
        y=y,
        flux=flux,
        saturation=0,
        hip=hip,
        ra_hours=0.0,
        dec_degrees=0.0,
        magnitude=1.0,
        noise=noise,
        figure_ids=tuple(figures),
    )


def test_merge_keeps_the_brighter_and_does_not_merge_at_exact_fwhm():
    """Sprawdza, że scalenie zostawia jaśniejszy punkt i nie rusza pary w odległości szerokości połówkowej.

    Szerokość połówkowa jest szerokością obrazu gwiazdy w połowie jej wysokości.
    Para bliższa niż ta szerokość schodzi do jednego punktu."""
    brighter = _record(0.0, 0.0, 5.0, hip=10)
    fainter = _record(NOMINAL_FWHM_PX - 1e-4, 0.0, 1.0, hip=11)
    kept, gone = merge_records([brighter, fainter], NOMINAL_FWHM_PX)
    assert len(kept) == 1
    assert kept[0].hip == 10
    assert [star.hip for star in gone] == [11]

    apart = _record(NOMINAL_FWHM_PX, 0.0, 1.0, hip=12)
    kept, gone = merge_records([brighter, apart], NOMINAL_FWHM_PX)
    assert len(kept) == 2
    assert gone == []


def test_equal_flux_prefers_the_real_star_over_noise():
    """Przy równym strumieniu scalenie zostawia gwiazdę katalogu, a nie punkt szumu."""
    star = _record(0.0, 0.0, 2.0, hip=7, noise=0)
    noise = _record(0.1, 0.0, 2.0, hip=-1, noise=1)
    kept, gone = merge_records([noise, star], NOMINAL_FWHM_PX)
    assert len(kept) == 1
    assert kept[0].noise == 0
    assert gone == []


def test_repeated_hip_in_a_line_does_not_make_a_zero_segment():
    """Powtórzony numer Hipparcosa w łamanej nie daje odcinka o długości zero.

    Numer Hipparcosa jest numerem gwiazdy w katalogu."""
    class Figures:
        ids = ("A",)
        lines = (((1, 1, 2),),)

    points = [_record(0.0, 0.0, 3.0, hip=1), _record(10.0, 0.0, 2.0, hip=2)]
    segments = build_segments(points, Figures())
    assert segments == [(0, 0, 1)]


def test_share_rounds_half_up_and_does_not_drop_the_only_star():
    """Ułamek gwiazd do usunięcia zaokrągla połowę w górę i nie zdejmuje jedynej gwiazdy poniżej progu."""
    assert share_count(10, 0.2) == 2
    assert share_count(1, 0.2) == 0
    assert share_count(5, 0.1) == 1
    assert share_count(3, 0.2) == 1


def test_zero_barrel_keeps_the_pinhole_pixel_and_negative_k1_pulls_inward():
    """Zero nie rusza piksela. Ujemne k1 ściąga róg ku środkowi kadru."""

    x = np.array([100.0, 3900.0])
    y = np.array([100.0, 2900.0])
    same_x, same_y = apply_barrel(x, y, 2000.0, 2000.0, 2000.0, 1500.0, 0.0)
    assert same_x == pytest.approx(x)
    assert same_y == pytest.approx(y)
    pulled_x, pulled_y = apply_barrel(x, y, 2000.0, 2000.0, 2000.0, 1500.0, -0.12)
    corner = 1
    assert abs(pulled_x[corner] - 2000.0) < abs(x[corner] - 2000.0)
    assert abs(pulled_y[corner] - 1500.0) < abs(y[corner] - 1500.0)
    back_x, back_y = remove_barrel(pulled_x, pulled_y, 2000.0, 2000.0, 2000.0, 1500.0, -0.12)
    assert back_x == pytest.approx(x, abs=1e-2)
    assert back_y == pytest.approx(y, abs=1e-2)


def test_flux_inverts_the_instrumental_magnitude():
    """Strumień policzony z wielkości instrumentalnej wraca do tej samej wielkości.

    Wzór to m = −2,5 log10(strumień)."""
    flux = flux_from_magnitude(2.5)
    assert -2.5 * math.log10(flux) == pytest.approx(2.5)


def test_spread_differs_by_at_most_one():
    """Losowanie celów figur rozkłada 90 kadrów na 88 figur tak, że liczniki różnią się co najwyżej o jeden."""
    rng = np.random.default_rng(0)
    ids = [f"F{i}" for i in range(88)]
    picks = spread_targets(ids, 90, rng)
    counts = {name: picks.count(name) for name in ids}
    assert min(counts.values()) == 1
    assert max(counts.values()) == 2
    assert sum(counts.values()) == 90


def test_generated_frame_matches_model_a_text_and_labels(catalogs, tmp_path):
    """Plik punktów wygenerowanego kadru jest równy tekstowi detektora i niesie etykiety w pliku weryfikacji."""
    stars, figures = catalogs
    frames = generate_set(stars, figures, count=2, output=tmp_path, seed=11)
    frame = frames[0]
    stem = frame_stem(1, 2)
    model_text = (tmp_path / "kadry" / f"{stem}.txt").read_text(encoding="utf-8")
    check_text = (tmp_path / "kadry" / f"{stem}.weryfikacja.txt").read_text(encoding="utf-8")

    expected = to_text(
        ModelAResult(
            points=[
                StarPoint(
                    x=point.x,
                    y=point.y,
                    flux=point.flux,
                    saturation=int(point.saturation),
                )
                for point in frame.points
            ],
            width=frame.sensor.width,
            height=frame.sensor.height,
            profile="srgb",
            linearization="srgb",
            orientation=1,
            camera=CameraMatrix(
                fx=frame.reported_fx,
                fy=frame.reported_fy,
                cx=frame.sensor.cx,
                cy=frame.sensor.cy,
            ),
            fwhm=frame.fwhm,
            threshold_k=5.0,
            local_k=25.0,
            sigma=0.0,
            threshold=0.0,
            ceiling=POINT_CEILING,
            refusal="",
        )
    )
    assert model_text == expected
    assert "CON western" not in model_text
    assert "k1:" not in model_text
    assert len(frame.points) <= POINT_CEILING
    assert frame.radial_k1 == 0.0 or -0.18 <= frame.radial_k1 <= -0.06
    assert 0.95 <= frame.focal_scale < 1.05
    assert frame.reported_fx == pytest.approx(frame.sensor.fx * frame.focal_scale)

    header, points = parse_frame_text(model_text)
    assert int(header["szerokosc"]) == frame.sensor.width
    assert header["odmowa"] == ""
    assert len(points) == len(frame.points)

    v_header, v_points, segments, omitted = parse_verification_text(check_text)
    assert float(v_header["k1"]) == pytest.approx(frame.radial_k1)
    assert v_header["cel"] == frame.pose.target_id
    assert v_header["nazwy"].split(";") == list(figures.names)
    assert len(v_points) == len(points)
    for left, right, original in zip(points, v_points, frame.points):
        assert left["x"] == pytest.approx(right["x"])
        assert left["flux"] == pytest.approx(right["flux"])
        assert left["saturation"] == right["saturation"]
        assert right["figures"] == original.figure_ids
        assert right["noise"] == original.noise
        if original.noise:
            continue
        # Piksel był liczony prawdziwą ogniskową, potem beczką i szumem 1,5 px.
        # Cofnięcie beczki i odczyt promienia tą samą ogniskową ma wrócić blisko
        # katalogu. Macierz z pliku punktów jest celowo rozjechana o kilka procent
        # i tu nie służy. Plik punktów nie niesie k1.
        plain_x, plain_y = remove_barrel(
            [original.x],
            [original.y],
            frame.sensor.fx,
            frame.sensor.fy,
            frame.sensor.cx,
            frame.sensor.cy,
            frame.radial_k1,
        )
        catalog = directions_from_radec([original.ra_hours], [original.dec_degrees])[0]
        ray = rays_from_pixels(
            plain_x,
            plain_y,
            frame.sensor.fx,
            frame.sensor.fy,
            frame.sensor.cx,
            frame.sensor.cy,
        )[0]
        recovered = ray @ frame.pose.rotation
        dot = float(np.clip(np.dot(recovered, catalog), -1.0, 1.0))
        assert math.acos(dot) < math.radians(1.0)

    anchor_places = [point.hip for point in frame.points] + [star.hip for star in frame.omitted]
    assert frame.pose.anchor_hip in anchor_places

    for point in frame.points:
        if point.noise:
            assert point.figure_ids == ()
            assert point.hip < 0
        else:
            assert point.figure_ids == figures.members.get(point.hip, ())
            if point.saturation == 0:
                instrumental = -2.5 * math.log10(point.flux)
                assert abs(instrumental - point.magnitude) < 2.5
            else:
                assert point.magnitude < 2.0
                assert point.flux <= flux_from_magnitude(2.0) + 1e-12

    limit = frame.fwhm * frame.fwhm
    for i, first in enumerate(frame.points):
        for second in frame.points[i + 1 :]:
            distance = (first.x - second.x) ** 2 + (first.y - second.y) ** 2
            assert distance >= limit

    for figure_index, start, end in segments:
        figure_id = figures.ids[figure_index]
        assert figure_id in v_points[start]["figures"]
        assert figure_id in v_points[end]["figures"]
        assert start != end

    reasons = {star.reason for star in frame.omitted}
    assert reasons <= {"usunieta", "poza_kadrem", "scalona", "sufit"}
    assert len(omitted) == len(frame.omitted)
    assert frame.counts.removed == share_count(frame.counts.in_frame, 0.20)
    assert frame.counts.false_points == share_count(frame.counts.in_frame, 0.10)


def test_same_seed_writes_the_same_bytes(catalogs, tmp_path):
    """To samo ziarno generatora liczb losowych zapisuje te same bajty plików."""
    stars, figures = catalogs
    first = tmp_path / "a"
    second = tmp_path / "b"
    generate_set(stars, figures, count=2, output=first, seed=5)
    generate_set(stars, figures, count=2, output=second, seed=5)
    for name in ("0001.txt", "0001.weryfikacja.txt", "0002.txt"):
        assert (first / "kadry" / name).read_bytes() == (second / "kadry" / name).read_bytes()
    assert (first / "manifest.txt").read_bytes() == (second / "manifest.txt").read_bytes()


def test_orion_with_north_up_puts_north_above_and_east_to_the_left(catalogs):
    # Obrót zero: wyższa deklinacja ma mniejszy y, większa rektascensja mniejszy x.
    # Orion leży z dala od godziny 24, więc porównanie rektascensji nie przekracza cięcia.
    """Przy obrocie zero północ Oriona jest wyżej na kadrze, a wschód jest w lewo."""
    stars, figures = catalogs
    index = figures.ids.index("CON western Ori")
    rows = [stars.hip_row[hip] for hip in figures.vertex_hips[index]]
    mean = stars.direction[rows].mean(axis=0)
    mean = mean / np.linalg.norm(mean)
    rotation = camera_rotation(mean, 0.0)
    x, y, in_front = project_directions(stars.direction[rows], rotation, 2000.0, 2000.0, 2000.0, 1500.0)
    assert bool(np.all(in_front))
    dec = stars.dec_degrees[rows]
    ra = stars.ra_hours[rows]
    assert y[int(np.argmax(dec))] < y[int(np.argmin(dec))]
    assert x[int(np.argmax(ra))] < x[int(np.argmin(ra))]


def _figures_still_in_file(frame) -> int:
    """Ile różnych figur ma w pliku punktów choć jeden wierzchołek."""

    seen = set()
    for point in frame.points:
        if point.noise:
            continue
        seen.update(point.figure_ids)
    return len(seen)


def test_default_field_spans_a_tight_frame_and_a_wide_one(catalogs, tmp_path):
    # Domyślne 10°–78° na logarytmie ogniskowej. Wąski koniec zostawia jedną
    # albo dwie figury, szeroki bierze ich kilka.
    """Domyślne pole od 10 do 78 stopni daje w jednym zestawie i ciasny, i szeroki kadr."""
    stars, figures = catalogs
    frames = generate_set(stars, figures, count=88, output=tmp_path, seed=2)
    fields = [math.degrees(frame.sensor.field_radians) for frame in frames]
    assert min(fields) < 18.0
    assert max(fields) > 50.0
    present = [_figures_still_in_file(frame) for frame in frames]
    assert min(present) <= 2
    assert max(present) >= 6
    text = (tmp_path / "manifest.txt").read_text(encoding="utf-8")
    assert "pole_stopnie: 10.0 78.0" in text
    assert "rozklad_pola: log_ogniskowa" in text
    assert "figury_w_kadrach:" in text
    assert "fwhm_zbior_px: 2.147 3.092" in text
    assert "fwhm_telefon_px: 4.742 5.787" in text
    for frame in frames:
        value = frame.fwhm
        in_clean = FWHM_CLEAN_MIN_PX <= value <= FWHM_CLEAN_MAX_PX
        in_phone = FWHM_PHONE_MIN_PX <= value <= FWHM_PHONE_MAX_PX
        assert in_clean or in_phone


def test_requested_field_width_is_kept_and_changes_how_many_figures_fit(catalogs, tmp_path):
    """Wymuszona szerokość pola zostaje w pliku i zmienia liczbę figur, które mieszczą się w kadrze."""
    stars, figures = catalogs
    rng = np.random.default_rng(3)
    for _ in range(30):
        sensor = choose_sensor(rng, 12.0, 16.0)
        assert 12.0 < math.degrees(sensor.field_radians) <= 16.0
    fixed = choose_sensor(rng, 25.0, 25.0)
    assert math.degrees(fixed.field_radians) == pytest.approx(25.0)

    narrow = generate_set(
        stars, figures, count=24, output=tmp_path / "waski", seed=7,
        field_min_deg=10.0, field_max_deg=14.0,
    )
    wide = generate_set(
        stars, figures, count=16, output=tmp_path / "szeroki", seed=8,
        field_min_deg=60.0, field_max_deg=78.0,
    )
    narrow_counts = [_figures_still_in_file(frame) for frame in narrow]
    wide_counts = [_figures_still_in_file(frame) for frame in wide]
    assert sum(count <= 2 for count in narrow_counts) >= 20
    assert min(wide_counts) >= 4
    with pytest.raises(ValueError):
        generate_set(
            stars, figures, count=1, output=tmp_path / "zly", seed=1,
            field_min_deg=40.0, field_max_deg=10.0,
        )
    assert not (tmp_path / "zly" / "kadry").exists()


def test_faint_stars_fall_out_and_fwhm_stays_in_a_measured_interval():
    # Pomiar: jasny koniec zostaje, FWHM jest albo ze zbioru 86, albo z telefonu.
    """Słabe gwiazdy wypadają z kadru, a szerokość połówkowa zostaje w przedziale zmierzonym na zdjęciach."""
    bright = _record(0.0, 0.0, flux_from_magnitude(0.0), hip=1)
    faint = [_record(float(index), 0.0, flux_from_magnitude(6.0), hip=10 + index) for index in range(1, 20)]
    records = [bright, *faint]
    weights = faint_removal_weights(records)
    assert weights[0] < weights[1]
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(300):
        picked = rng.choice(len(records), size=4, replace=False, p=weights)
        if 0 in {int(index) for index in picked}:
            hits += 1
    assert hits <= 3

    rng = np.random.default_rng(1)
    seen_clean = False
    seen_phone = False
    for _ in range(80):
        value = sample_fwhm(rng)
        if FWHM_CLEAN_MIN_PX <= value <= FWHM_CLEAN_MAX_PX:
            seen_clean = True
        elif FWHM_PHONE_MIN_PX <= value <= FWHM_PHONE_MAX_PX:
            seen_phone = True
        else:
            raise AssertionError(value)
    assert seen_clean and seen_phone


def test_manifest_tallies_match_the_saved_frames(catalogs, tmp_path):
    """Liczniki dopisywane przy zapisie dają manifest zgodny z sumą kadrów.

    Przy małym zestawie funkcja nadal zwraca kadry. Manifest nie jest
    składany z tej listy drugi raz: powstaje z liczników zbieranych w trakcie
    zapisu. Ten test porównuje plik z sumą zwróconych obiektów.
    """

    stars, figures = catalogs
    frames = generate_set(
        stars, figures, count=20, output=tmp_path, seed=3, empty_fraction=0.15,
    )
    text = (tmp_path / "manifest.txt").read_text(encoding="utf-8")
    assert f"liczba_kadrow: {len(frames)}" in text
    assert "ziarno: 3" in text
    empty = sum(1 for frame in frames if frame.without_stars)
    points = sum(len(frame.points) for frame in frames)
    barrel = sum(1 for frame in frames if frame.radial_k1 != 0.0)
    assert f"kadry_bez_gwiazd: {empty}" in text
    assert f"punkty: {points}" in text
    assert f"kadry_z_beczka: {barrel}" in text
    assert "udzial_kadrow_bez_gwiazd: 0.15" in text


def test_targets_are_uniform_across_the_eighty_eight_figures(catalogs, tmp_path):
    """Osiemdziesiąt osiem kadrów dostaje po jednym celu, po jednej figurze na kadr."""
    stars, figures = catalogs
    generate_set(stars, figures, count=88, output=tmp_path, seed=2)
    text = (tmp_path / "manifest.txt").read_text(encoding="utf-8")
    assert "usuniete_udzial: 0.20" in text
    assert "falszywe_udzial: 0.10" in text
    assert "szum_centroidu_px: 1.5" in text
    assert "blad_ogniskowej: 0.05" in text
    assert "beczka_udzial: 0.80" in text
    assert "beczka_k1: -0.18 -0.06" in text
    assert "szum_magnitudy: 0.30" in text
    assert "pominiete_figury: -" in text
    body = text.split("cele:\n", 1)[1].split("obecne:\n", 1)[0]
    counts = [int(line.split()[-1]) for line in body.splitlines() if line.strip()]
    assert counts == [1] * 88


def test_catalog_covers_every_figure_and_known_shared_hip(catalogs):
    """Katalog pokrywa każdą figurę, a znany wspólny numer Hipparcosa należy do dwóch figur."""
    stars, figures = catalogs
    assert len(figures.ids) == 88
    assert figures.members[677] == ("CON western And", "CON western Peg")
    assert figures.members[25428] == ("CON western Aur", "CON western Tau")
    assert figures.members[39953] == ("CON western Vel",)
    missing = []
    for hips in figures.vertex_hips:
        for hip in hips:
            if hip not in stars.hip_row:
                missing.append(hip)
    assert missing == []
    assert 1 not in stars.hip_row  # HIP 1 ma około 9 mag, poniżej granicy gołego oka
    sirius = stars.hip_row[32349]
    assert stars.magnitude[sirius] < 0.0
    assert stars.magnitude.max() <= 6.5
    assert not np.any(stars.magnitude < -2.0)


def test_empty_fraction_is_stratified_and_zero_does_not_draw():
    """15% z 16 000 to 240 numerów w każdej reszcie modulo 10.

    Udział zero nie przesuwa generatora liczb. Inaczej odbiór z udziałem
    zero rozjechałby się z zapisanym zestawem, choć skład kadrów miał zostać.
    """

    chosen = empty_frame_numbers(16000, 0.15, np.random.default_rng(2))
    assert len(chosen) == 2400
    for residue in range(10):
        assert sum(1 for number in chosen if number % 10 == residue) == 240
    rng = np.random.default_rng(1)
    first = rng.random()
    rng = np.random.default_rng(1)
    assert empty_frame_numbers(100, 0.0, rng) == set()
    assert rng.random() == first


def test_frame_without_catalog_stars_keeps_at_least_three_noise_points(catalogs):
    """Kadr bez gwiazd ma sam szum, co najmniej trzy punkty i linię bez_gwiazd.

    Geometria i kotwica powstają po staremu. Po fałszywych punktach każda
    gwiazda katalogu schodzi z powodem kadr_bez_gwiazd. Plik punktów nie
    niesie wtedy ani jednej figury, więc etykieta obecności jest zerem
    na wszystkich 88 kolumnach.
    """

    from generator_syntetyczny.files import render_verification_text
    from generator_syntetyczny.frame import make_frame

    stars, figures = catalogs
    rng = np.random.default_rng(4)
    frame = make_frame(
        stars,
        figures,
        figures.ids[0],
        rng,
        number=10,
        seed=4,
        without_stars=True,
    )
    assert frame.without_stars is True
    assert len(frame.points) >= 3
    assert all(point.noise == 1 for point in frame.points)
    assert any(star.reason == "kadr_bez_gwiazd" for star in frame.omitted)
    text = render_verification_text(frame, figures, "0010")
    assert "bez_gwiazd: tak" in text
    header, points, _segments, _omitted = parse_verification_text(text)
    assert header["bez_gwiazd"] == "tak"
    assert all(point["noise"] == 1 for point in points)
