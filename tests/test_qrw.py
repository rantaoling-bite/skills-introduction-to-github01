"""Tests for the discrete-time quantum random walk."""

from __future__ import annotations

import unittest

import numpy as np

from qenc.qrw import qrw_distribution


class TestQRW(unittest.TestCase):
    def test_distribution_is_normalised(self) -> None:
        probability = qrw_distribution(256, 0.73, 0.91, 1.12, 40)
        self.assertEqual(probability.shape, (256,))
        self.assertTrue(np.all(probability >= 0.0))
        self.assertAlmostEqual(float(probability.sum()), 1.0, places=12)

    def test_deterministic(self) -> None:
        first = qrw_distribution(128, 0.51, 1.05, 0.89, 30)
        second = qrw_distribution(128, 0.51, 1.05, 0.89, 30)
        np.testing.assert_array_equal(first, second)

    def test_support_is_bounded_before_wrapping(self) -> None:
        steps = 20
        probability = qrw_distribution(512, 0.73, 0.91, 1.12, steps)
        self.assertLessEqual(int(np.count_nonzero(probability)), steps + 1)

    def test_zero_steps_returns_initial_position(self) -> None:
        probability = qrw_distribution(64, 0.3, 0.4, 0.5, 0)
        self.assertEqual(int(np.argmax(probability)), 32)
        self.assertAlmostEqual(float(probability[32]), 1.0, places=12)

    def test_reject_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            qrw_distribution(1, 0.1, 0.2, 0.3, 4)
        with self.assertRaises(ValueError):
            qrw_distribution(8, 0.1, 0.2, 0.3, -1)
        with self.assertRaises(ValueError):
            qrw_distribution(8, 0.1, np.pi / 2, 0.0, 4)


if __name__ == "__main__":
    unittest.main()
