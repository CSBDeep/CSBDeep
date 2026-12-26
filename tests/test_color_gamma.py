import numpy as np

from csbdeep.utils.plot_utils import to_color


def test_color_gamma():
    image = np.array([[0., 0.5], [0.5, 1.]])
    linear = to_color(image, pmin=0, pmax=100)
    corrected = to_color(image, pmin=0, pmax=100, gamma=2)
    np.testing.assert_allclose(linear[..., 1], image)
    np.testing.assert_allclose(corrected[..., 1], image ** 2)
