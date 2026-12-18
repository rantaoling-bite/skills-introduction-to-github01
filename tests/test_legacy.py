"""Tests for the legacy plaintext-as-mask construction."""

from __future__ import annotations

import unittest

import numpy as np

from qenc.legacy import build_counterexample


class TestLegacy(unittest.TestCase):
    def test_counterexample_exists(self) -> None:
        example = build_counterexample()
        self.assertTrue(example.distinct_plaintexts)
        self.assertTrue(example.same_ciphertext)
        self.assertEqual(example.free_bits, 96)
        self.assertEqual(example.permutation.tolist(), [1, 0, 2, 3])

    def test_manuscript_affine_identity(self) -> None:
        from qenc.dna import pair_substitution

        swap = np.array([0, 2, 1, 3], dtype=np.uint8)
        np.testing.assert_array_equal(
            (swap ^ 2).astype(np.uint8), pair_substitution(1, 4)
        )


if __name__ == "__main__":
    unittest.main()
