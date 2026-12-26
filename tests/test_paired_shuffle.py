import numpy as np

from csbdeep.data.generate import shuffle_inplace


def test_paired_shuffle():
    x = np.arange(6)
    with np.testing.assert_raises(ValueError):
        shuffle_inplace(x, np.arange(5), seed=3)
    np.testing.assert_array_equal(x, np.arange(6))
    y = x + 10
    shuffle_inplace(x, y, seed=3)
    np.testing.assert_array_equal(y, x + 10)
