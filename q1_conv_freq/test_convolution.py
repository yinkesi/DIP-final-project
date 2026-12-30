"""独立检验核翻转、边界、方向和数值精度。"""
import unittest
import cv2
import numpy as np
from convolution import direct, separable, gaussian, SMOOTH, DIFF


class TestConvolution(unittest.TestCase):
    def test_asymmetric_impulse(self):
        im = np.zeros((7, 9))
        im[3, 4] = 1
        kernel = np.arange(15).reshape(3, 5)
        np.testing.assert_array_equal(direct(im, kernel, "constant")[2:5, 2:7], kernel)

    def test_ramp(self):
        y, x = np.indices((9, 13))
        for im, dx, dy in ((x, 8, 0), (y, 0, 8)):
            for v, u, expected in ((SMOOTH, DIFF, dx), (DIFF, SMOOTH, dy)):
                got = separable(im, v, u, "edge")
                np.testing.assert_equal(got[1:-1, 1:-1], expected)

    def test_boundary(self):
        im = np.full((5, 7), 9.)
        g = np.ones(3)/3
        for mode, corner in (("edge", 9), ("constant", 4)):
            self.assertAlmostEqual(separable(im, g, g, mode)[0, 0], corner)

    def test_reference(self):
        im = np.random.default_rng(42).uniform(0, 255, (40, 53))
        kernels = [(SMOOTH, DIFF), (DIFF, SMOOTH)]
        for k in (5, 15, 31):
            g, kernel = gaussian(k)
            self.assertAlmostEqual(kernel.sum(), 1)
            kernels.append((g, g))
        for mode, border in (("constant", cv2.BORDER_CONSTANT), ("edge", cv2.BORDER_REPLICATE)):
            for v, u in kernels:
                kernel = np.outer(v, u)
                # OpenCV 仅供独立核验。其接口做互相关，先翻转核。
                ref = cv2.filter2D(im, -1, kernel[::-1, ::-1], borderType=border)
                for result in (direct(im, kernel, mode), separable(im, v, u, mode)):
                    np.testing.assert_allclose(result, ref, rtol=0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
