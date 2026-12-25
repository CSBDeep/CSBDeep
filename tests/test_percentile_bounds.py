import numpy as np

from csbdeep.data import PercentileNormalizer
from csbdeep.utils import normalize, normalize_mi_ma


def test_joint_percentiles_per_channel():
    rng = np.random.RandomState(7)
    for axes, shape in (("YX", (32, 48)), ("ZYXC", (4, 32, 48, 3))):
        image = rng.randint(0, 4096, size=shape).astype(np.uint16)
        axis = tuple(i for i, a in enumerate(axes) if a != "C")
        lo, hi = [np.percentile(image, p, axis=axis, keepdims=True) for p in (2, 99.8)]
        expected = normalize_mi_ma(image, lo, hi)
        normalizer = PercentileNormalizer()
        actual = normalizer.before(image, axes)
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(normalize(image, pmin=2, axis=axis), expected)
        restored, _ = normalizer.after(actual, None, axes)
        np.testing.assert_allclose(restored, image, atol=0.001)
