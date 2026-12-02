"""Krótka figura, połowa katalogu w kadrze i skala ogniskowej.

Kadr z prawdziwymi wierzchołkami, beczką i gwiazdami pola jest w
`test_solver.py`. Ta dawna droga nie dostaje nieba do 6,5 wielkości,
więc zamyka pozę połową wierzchołków figur.
"""

from dopasowanie_kadru.dopasowanie import match_frame
from dopasowanie_kadru.progi import REFUSAL_NO_POSE
from scena import frame_text, make_catalog, pixels_of, pool_text, rays_from_offsets, rows_from_pixels


IDENTIFIER = "CON western Test"
SECOND = "CON western Druga"
FX = 1400.0
FY = 1400.0
CX = 600.0
CY = 500.0
CAMERA = (FX, FY, CX, CY)

PATTERN = [
    (0.0, 0.0),
    (8.0, 1.0),
    (-6.0, 5.0),
    (4.0, -7.0),
    (-5.0, -4.0),
    (9.0, 6.0),
    (2.0, 8.0),
]
SHORT_HIPS = [101, 102, 103, 104]
SHORT_MAGNITUDES = [4.2, 4.5, 4.8, 5.1]
FIVE_HIPS = [101, 102, 103, 104, 105]
FIVE_MAGNITUDES = [1.0, 1.2, 4.0, 4.2, 4.4]
REST_OFFSETS = [
    (14.0, 6.0),
    (17.0, 6.0),
    (19.0, 8.0),
    (15.0, 9.0),
    (18.0, 11.0),
    (16.0, 13.0),
]


def test_short_figure_without_a_bright_star_freezes_the_pose():
    """Cztery gwiazdy słabsze niż 3 wielkości zamrażają pozę, gdy każda jest trafieniem."""

    rays = rays_from_offsets(PATTERN[:4])
    catalog = make_catalog(
        [
            {
                "identifier": IDENTIFIER,
                "name": "Test",
                "hips": SHORT_HIPS,
                "rays": rays,
                "magnitudes": SHORT_MAGNITUDES,
                "polylines": (tuple(SHORT_HIPS),),
            }
        ]
    )
    result = match_frame(
        frame_text(rows_from_pixels(pixels_of(rays, FX, FY, CX, CY)), camera=CAMERA),
        pool_text([(IDENTIFIER, True, list(range(4)))]),
        catalog,
    )
    assert result.refusal == ""
    assert [figure.identifier for figure in result.figures] == [IDENTIFIER]
    points = {point.hip: point for point in result.figures[0].points}
    assert set(points) == set(SHORT_HIPS)
    assert all(point.inferred is False for point in points.values())


def test_five_stars_with_a_bright_saturated_star_freeze_the_pose():
    """Pięć gwiazd z dwiema jasnymi i nasyconymi zamraża pozę przy pełnym katalogu w kadrze."""

    rays = rays_from_offsets(PATTERN[:5])
    catalog = make_catalog(
        [
            {
                "identifier": IDENTIFIER,
                "name": "Test",
                "hips": FIVE_HIPS,
                "rays": rays,
                "magnitudes": FIVE_MAGNITUDES,
                "polylines": (tuple(FIVE_HIPS),),
            }
        ]
    )
    result = match_frame(
        frame_text(
            rows_from_pixels(
                pixels_of(rays, FX, FY, CX, CY),
                saturations=[1, 1, 0, 0, 0],
            ),
            camera=CAMERA,
        ),
        pool_text([(IDENTIFIER, True, list(range(5)))]),
        catalog,
    )
    assert result.refusal == ""
    points = {point.hip: point for point in result.figures[0].points}
    assert set(points) == set(FIVE_HIPS)
    assert all(point.inferred is False for point in points.values())


def test_five_faint_stars_freeze_when_every_catalog_star_in_frame_is_a_hit():
    """Pięć gwiazd słabszych niż 3 wielkości zamraża pozę przy pięciu trafieniach i połowie kadru."""

    rays = rays_from_offsets(PATTERN[:5])
    hips = FIVE_HIPS
    magnitudes = [4.1, 4.3, 4.5, 4.7, 4.9]
    catalog = make_catalog(
        [
            {
                "identifier": IDENTIFIER,
                "name": "Test",
                "hips": hips,
                "rays": rays,
                "magnitudes": magnitudes,
                "polylines": (tuple(hips),),
            }
        ]
    )
    result = match_frame(
        frame_text(rows_from_pixels(pixels_of(rays, FX, FY, CX, CY)), camera=CAMERA),
        pool_text([(IDENTIFIER, True, list(range(5)))]),
        catalog,
    )
    assert result.refusal == ""
    points = {point.hip: point for point in result.figures[0].points}
    assert set(points) == set(hips)
    assert all(point.inferred is False for point in points.values())


def test_five_stars_without_the_rest_of_the_catalog_refuse():
    """Pięć trafień jednej figury nie zamraża pozy, gdy reszta katalogu w kadrze leży obok punktów."""

    main = rays_from_offsets(PATTERN[:5])
    rest = rays_from_offsets(REST_OFFSETS)
    rest_hips = [201, 202, 203, 204, 205, 206]
    catalog = make_catalog(
        [
            {
                "identifier": IDENTIFIER,
                "name": "Test",
                "hips": FIVE_HIPS,
                "rays": main,
                "magnitudes": FIVE_MAGNITUDES,
                "polylines": (tuple(FIVE_HIPS),),
            },
            {
                "identifier": SECOND,
                "name": "Druga",
                "hips": rest_hips,
                "rays": rest,
                "magnitudes": [4.5] * len(rest_hips),
                "polylines": (tuple(rest_hips),),
            },
        ]
    )
    result = match_frame(
        frame_text(
            rows_from_pixels(
                pixels_of(main, FX, FY, CX, CY),
                saturations=[1, 1, 0, 0, 0],
            ),
            camera=CAMERA,
        ),
        pool_text([(IDENTIFIER, True, list(range(5))), (SECOND, False, [])]),
        catalog,
    )
    assert result.refusal == REFUSAL_NO_POSE
    assert result.figures == ()


def test_near_focal_scale_recovers_a_short_figure():
    """Skala 0,95 łapie krótką figurę, której ogniskowa z pliku rozjechała boki poza dwanaście minut."""

    rays = rays_from_offsets(PATTERN[:4])
    catalog = make_catalog(
        [
            {
                "identifier": IDENTIFIER,
                "name": "Test",
                "hips": SHORT_HIPS,
                "rays": rays,
                "magnitudes": SHORT_MAGNITUDES,
                "polylines": (tuple(SHORT_HIPS),),
            }
        ]
    )
    recorded = CAMERA
    true_fx = FX * 0.95
    true_fy = FY * 0.95
    result = match_frame(
        frame_text(
            rows_from_pixels(pixels_of(rays, true_fx, true_fy, CX, CY)),
            camera=recorded,
        ),
        pool_text([(IDENTIFIER, True, list(range(4)))]),
        catalog,
    )
    assert result.refusal == ""
    points = {point.hip: point for point in result.figures[0].points}
    assert set(points) == set(SHORT_HIPS)
    assert all(point.inferred is False for point in points.values())


def test_wide_focal_scale_recovers_a_short_figure():
    """Skale 0,9 i 1,1 łapią krótką figurę, gdy bliższe skale zostawiają ją poza dwunastoma minutami."""

    offsets = [(0.0, 0.0), (15.0, 2.0), (-12.0, 8.0), (10.0, -10.0)]
    rays = rays_from_offsets(offsets)
    catalog = make_catalog(
        [
            {
                "identifier": IDENTIFIER,
                "name": "Test",
                "hips": SHORT_HIPS,
                "rays": rays,
                "magnitudes": SHORT_MAGNITUDES,
                "polylines": (tuple(SHORT_HIPS),),
            }
        ]
    )
    for factor in (0.9, 1.1):
        result = match_frame(
            frame_text(
                rows_from_pixels(pixels_of(rays, FX * factor, FY * factor, CX, CY)),
                camera=CAMERA,
            ),
            pool_text([(IDENTIFIER, True, list(range(4)))]),
            catalog,
        )
        assert result.refusal == "", factor
        points = {point.hip: point for point in result.figures[0].points}
        assert set(points) == set(SHORT_HIPS)
        assert all(point.inferred is False for point in points.values())
