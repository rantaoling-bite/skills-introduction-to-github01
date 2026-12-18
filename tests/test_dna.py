"""Tests for the DNA coding layer."""

from __future__ import annotations

import unittest

import numpy as np

from qenc.dna import DNA_RULES, dna_byte_transform, pair_substitution


class TestDNA(unittest.TestCase):
    def test_eight_rules_are_permutations(self) -> None:
        self.assertEqual(set(DNA_RULES), set(range(1, 9)))
        for rule, table in DNA_RULES.items():
            self.assertEqual(sorted(table), [0, 1, 2, 3], msg=f"rule {rule}")

    def test_rule_1_to_8_is_pairwise_complement(self) -> None:
        np.testing.assert_array_equal(pair_substitution(1, 8), [3, 2, 1, 0])
        values = np.arange(256, dtype=np.uint8)
        transformed = dna_byte_transform(values, pair_substitution(1, 8))
        np.testing.assert_array_equal(transformed, np.bitwise_not(values))

    def test_rule_1_to_4_is_affine(self) -> None:
        np.testing.assert_array_equal(pair_substitution(1, 4), [2, 0, 3, 1])
        swap = np.array([0, 2, 1, 3], dtype=np.uint8)
        np.testing.assert_array_equal((swap ^ 2).astype(np.uint8), pair_substitution(1, 4))

    def test_identity_substitution(self) -> None:
        image = np.random.default_rng(0).integers(0, 256, (8, 8, 3), dtype=np.uint8)
        np.testing.assert_array_equal(
            dna_byte_transform(image, np.arange(4, dtype=np.uint8)), image
        )

    def test_substitution_and_inverse_round_trip(self) -> None:
        image = np.random.default_rng(1).integers(0, 256, (16, 16, 3), dtype=np.uint8)
        for encoding in range(1, 9):
            for decoding in range(1, 9):
                transformed = dna_byte_transform(image, pair_substitution(encoding, decoding))
                restored = dna_byte_transform(
                    transformed, pair_substitution(decoding, encoding)
                )
                np.testing.assert_array_equal(restored, image)

    def test_reject_invalid_inputs(self) -> None:
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            pair_substitution(0, 1)
        with self.assertRaises(ValueError):
            pair_substitution(1, 9)
        with self.assertRaises(ValueError):
            dna_byte_transform(image, np.array([0, 1, 2], dtype=np.uint8))
        with self.assertRaises(ValueError):
            dna_byte_transform(image, np.array([0, 1, 2, 2], dtype=np.uint8))
        with self.assertRaises(TypeError):
            dna_byte_transform(image.astype(np.float64), np.arange(4, dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
