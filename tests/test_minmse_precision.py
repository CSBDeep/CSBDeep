import numpy as np

from csbdeep.utils.utils import normalize_minmse


def test_minmse_centering():
    image = np.array([2048, 2050], dtype=np.float16)
    target = np.array([0, 1], dtype=np.float16)
    np.testing.assert_allclose(normalize_minmse(image, target), target, atol=1e-6)
