import numpy as np

from csbdeep.utils.utils import normalize


def test_normalize_half_precision():
    image = np.array([[42, 42, 42], [0, 32768, 65535]], dtype=np.uint16)
    result = normalize(image, 0, 100, axis=1, dtype=np.float16)
    assert result.dtype == np.float16
    np.testing.assert_array_equal(result, [[0, 0, 0], [0, 0.5, 1]])
