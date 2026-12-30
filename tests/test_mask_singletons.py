import numpy as np

from csbdeep.data.transform import permute_axes


def test_mask_singletons():
    image = np.arange(6).reshape(2, 3)
    mask = image > 2
    original = (image, image + 1, "YX", mask)
    sample = next(permute_axes("CXY").generator([original]))
    np.testing.assert_array_equal(sample[3], mask.T[None])
    restored = next(permute_axes("YX").generator([sample]))
    for index in (0, 1, 3):
        np.testing.assert_array_equal(restored[index], original[index])
