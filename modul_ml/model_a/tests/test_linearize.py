import numpy as np

from model_a.preprocess.linearize import srgb_to_linear


def test_inverse_srgb_curve():
    """Odwrotność krzywej sRGB zostawia zero i jedynkę, a środek podnosi wykładnikiem 2,4."""
    values = np.array([0.0, 0.04, 0.5, 1.0], dtype=np.float32)
    result = srgb_to_linear(values)
    assert result[0] == 0
    assert abs(float(result[1]) - 0.04 / 12.92) < 1e-6
    expected = ((0.5 + 0.055) / 1.055) ** 2.4
    assert abs(float(result[2]) - expected) < 1e-5
    assert abs(float(result[3]) - 1.0) < 1e-6
