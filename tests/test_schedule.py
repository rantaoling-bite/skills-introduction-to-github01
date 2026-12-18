"""Tests for the deterministic key schedule."""

from __future__ import annotations

import unittest

import numpy as np

from qenc.schedule import derive_schedule, keyed_permutation


class TestSchedule(unittest.TestCase):
    def test_keyed_permutation_is_a_bijection(self) -> None:
        for size in (1, 2, 7, 64, 1024):
            permutation = keyed_permutation(b"seed", size)
            np.testing.assert_array_equal(
                np.sort(permutation), np.arange(size, dtype=np.int64)
            )

    def test_schedule_arrays_are_read_only(self) -> None:
        schedule = derive_schedule(bytes(range(16)), bytes(32), 6, 2)
        with self.assertRaises(ValueError):
            schedule.permutation[0] = 3

    def test_schedule_is_deterministic(self) -> None:
        key = bytes(range(16))
        iv = bytes([7]) * 32
        first = derive_schedule(key, iv, 6, 2)
        second = derive_schedule(key, iv, 6, 2)
        self.assertEqual(first.rules, second.rules)
        self.assertEqual(first.steps, second.steps)
        np.testing.assert_array_equal(first.permutation, second.permutation)
        np.testing.assert_array_equal(first.distribution, second.distribution)
        np.testing.assert_array_equal(first.key_image, second.key_image)

    def test_schedule_depends_on_key_and_iv(self) -> None:
        key = bytes(range(16))
        iv = bytes([7]) * 32
        base = derive_schedule(key, iv, 6, 2)
        other_iv = derive_schedule(key, bytes([8]) * 32, 6, 2)
        other_key = derive_schedule(bytes(range(1, 17)), iv, 6, 2)
        self.assertNotEqual(base.rules, other_iv.rules)
        self.assertFalse(np.array_equal(base.permutation, other_iv.permutation))
        self.assertFalse(np.array_equal(base.key_image, other_key.key_image))

    def test_schedule_shapes_and_ranges(self) -> None:
        schedule = derive_schedule(bytes(range(16)), bytes(32), 6, 2)
        self.assertEqual(schedule.key_image.shape, (64, 64, 3))
        self.assertEqual(schedule.permutation.shape, (256,))
        self.assertEqual(len(schedule.rules), 6)
        self.assertTrue(all(1 <= rule <= 8 for rule in schedule.rules))
        self.assertEqual(len(schedule.rule_pairs), 3)
        self.assertEqual(schedule.distribution.shape, (256,))

    def test_rejects_invalid_lengths(self) -> None:
        with self.assertRaises(ValueError):
            derive_schedule(b"short", bytes(32), 6, 2)
        with self.assertRaises(ValueError):
            derive_schedule(bytes(16), b"short", 6, 2)
        with self.assertRaises(ValueError):
            derive_schedule(bytes(16), bytes(32), 4, 4)


if __name__ == "__main__":
    unittest.main()
