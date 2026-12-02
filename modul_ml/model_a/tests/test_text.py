from model_a.text import to_text
from model_a.types import CameraMatrix, ModelAResult, StarPoint


def _result() -> ModelAResult:
    """Składa przykładowy wynik detekcji z dwoma punktami i macierzą kamery."""
    return ModelAResult(
        points=[
            StarPoint(x=10.5, y=20.25, flux=1.5, saturation=0),
            StarPoint(x=3, y=4, flux=0.25, saturation=1),
        ],
        width=3024,
        height=4032,
        profile="display_p3",
        linearization="srgb",
        orientation=6,
        camera=CameraMatrix(fx=2688, fy=2688, cx=1512, cy=2016),
        fwhm=4.5,
        threshold_k=5,
        local_k=25,
        sigma=1e-4,
        threshold=2e-4,
        ceiling=1000,
        refusal="",
    )


def test_text_contains_points_and_camera():
    """Tekst kontraktu model_a 1 niesie nagłówek, macierz kamery i oba punkty."""
    text = to_text(_result())
    assert text.startswith("model_a 1\n")
    assert "kamera: 2688.0000 2688.0000 1512.0000 2016.0000\n" in text
    assert "punkty: x y flux saturacja\n" in text
    assert "10.5000 20.2500 1.50000000e+00 0\n" in text
    assert "3.0000 4.0000 2.50000000e-01 1\n" in text
    assert text.endswith("\n")


def test_profile_refusal_adds_no_points():
    """Odmowa profilu zapisuje pustą listę punktów i powód profil."""
    result = _result()
    empty = ModelAResult(
        points=[],
        width=result.width,
        height=result.height,
        profile="adobe",
        linearization="",
        orientation=1,
        camera=None,
        fwhm=0,
        threshold_k=5,
        local_k=25,
        sigma=0,
        threshold=0,
        ceiling=1000,
        refusal="profil",
    )
    text = to_text(empty)
    assert "odmowa: profil\n" in text
    assert "liczba: 0\n" in text
    assert "kamera: \n" in text
    assert text.strip().endswith("punkty: x y flux saturacja")
