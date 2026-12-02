import math

from model_a.preprocess.camera import camera_matrix, full_frame_horizontal_fov


def test_24_mm_on_the_longer_side_4032():
    """Ogniskowa 24 mm na dłuższym boku 4032 pikseli daje pole około 73,7 stopnia i fx 2688.

    Środek kadru po obrocie, przy szerokości 3024, jest w (1512, 2016)."""
    field = full_frame_horizontal_fov(24.0)
    assert abs(math.degrees(field) - 73.73979529168806) < 1e-6
    camera = camera_matrix(3024, 4032, 24)
    assert camera is not None
    assert abs(camera.fx - 2688.0) < 1e-6
    assert camera.fy == camera.fx
    assert camera.cx == 1512
    assert camera.cy == 2016


def test_missing_equivalent_gives_empty_matrix():
    """Brak ogniskowej ekwiwalentnej 35 mm albo wartość zero nie tworzą macierzy kamery."""
    assert camera_matrix(1000, 800, None) is None
    assert camera_matrix(1000, 800, 0) is None
