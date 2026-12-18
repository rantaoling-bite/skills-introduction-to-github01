"""Tests for the evaluation metrics."""

from __future__ import annotations

import unittest

import numpy as np

from qenc.metrics import (
    adjacent_correlation,
    chi2_survival,
    chi_square_uniform,
    nist_tests,
    npcr_uaci,
    psnr,
    shannon_entropy,
    ssim,
)


class TestMetrics(unittest.TestCase):
    def test_entropy_of_uniform_histogram(self) -> None:
        channel = np.tile(np.arange(256, dtype=np.uint8), 256)
        self.assertAlmostEqual(shannon_entropy(channel), 8.0, places=12)

    def test_entropy_of_constant_channel(self) -> None:
        self.assertEqual(shannon_entropy(np.zeros(256, dtype=np.uint8)), 0.0)

    def test_npcr_and_uaci(self) -> None:
        first = np.zeros((8, 8, 3), dtype=np.uint8)
        second = np.full((8, 8, 3), 255, dtype=np.uint8)
        self.assertEqual(npcr_uaci(first, second), (100.0, 100.0))
        npcr, uaci = npcr_uaci(first, first)
        self.assertEqual((npcr, uaci), (0.0, 0.0))

    def test_psnr(self) -> None:
        image = np.full((8, 8, 3), 10, dtype=np.uint8)
        self.assertEqual(psnr(image, image), float("inf"))
        altered = image.copy()
        altered[0, 0, 0] = 11
        expected = 10.0 * np.log10(255.0**2 / (1.0 / altered.size))
        self.assertAlmostEqual(psnr(image, altered), expected, places=10)

    def test_chi_square_survival(self) -> None:
        # For two degrees of freedom the survival function is exp(-x/2).
        self.assertAlmostEqual(chi2_survival(2.0 * np.log(2.0), 2.0), 0.5, places=12)
        self.assertGreater(chi2_survival(255.0, 255.0), 0.48)
        self.assertLess(chi2_survival(255.0, 255.0), 0.50)
        self.assertGreater(chi2_survival(293.25, 255.0), 0.03)
        self.assertLess(chi2_survival(293.25, 255.0), 0.07)

    def test_chi_square_uniform_detects_bias(self) -> None:
        uniform = np.tile(np.arange(256, dtype=np.uint8), 256)
        statistic, p_value = chi_square_uniform(uniform)
        self.assertAlmostEqual(statistic, 0.0, places=10)
        self.assertGreater(p_value, 0.999)
        biased = np.zeros(65536, dtype=np.uint8)
        statistic, p_value = chi_square_uniform(biased)
        self.assertGreater(statistic, 1000.0)
        self.assertLess(p_value, 1e-100)

    def test_ssim(self) -> None:
        rng = np.random.default_rng(0)
        image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        self.assertAlmostEqual(ssim(image, image), 1.0, places=9)
        self.assertLess(ssim(image, np.flip(image, axis=1)), 0.5)

    def test_adjacent_correlation(self) -> None:
        ramp = np.tile(np.arange(64, dtype=np.uint8), (64, 1))
        image = np.stack([ramp, ramp, ramp], axis=-1)
        values = adjacent_correlation(image, "h", pairs=1000, seed=0)
        np.testing.assert_allclose(values, [1.0, 1.0, 1.0], atol=1e-12)
        with self.assertRaises(ValueError):
            adjacent_correlation(image, "x")

    def test_nist_tests_keys(self) -> None:
        rng = np.random.default_rng(0)
        image = rng.integers(0, 256, (128, 128), dtype=np.uint8)
        values = nist_tests(image)
        self.assertEqual(
            set(values), {"frequency", "runs", "block_frequency", "approx_entropy"}
        )
        self.assertTrue(all(0.0 <= value <= 1.0 for value in values.values()))
        self.assertTrue(all(value > 0.01 for value in values.values()))


if __name__ == "__main__":
    unittest.main()
