"""End-to-end tests for the corrected cipher."""

from __future__ import annotations

import unittest

import numpy as np

from qenc.cipher import IntegrityError, block_permute, decrypt, encrypt
from qenc.config import CipherConfig


class TestCipher(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = CipherConfig(w=2)
        cls.key = bytes(range(16))
        rng = np.random.default_rng(0)
        cls.image = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        cls.result = encrypt(cls.image, cls.key, config=cls.config)
        cls.ciphertext = cls.result.ciphertext
        cls.iv = cls.result.iv

    def test_round_trip(self) -> None:
        recovered = decrypt(self.ciphertext, self.key, self.iv, config=self.config)
        np.testing.assert_array_equal(recovered, self.image)

    def test_round_trip_with_other_block_width(self) -> None:
        config = CipherConfig(w=1)
        result = encrypt(self.image, self.key, config=config)
        recovered = decrypt(result.ciphertext, self.key, result.iv, config=config)
        np.testing.assert_array_equal(recovered, self.image)

    def test_deterministic(self) -> None:
        second = encrypt(self.image, self.key, config=self.config)
        np.testing.assert_array_equal(second.ciphertext, self.ciphertext)
        self.assertEqual(second.iv, self.iv)
        self.assertEqual(second.schedule.rules, self.result.schedule.rules)

    def test_iv_is_plaintext_digest(self) -> None:
        import hashlib

        self.assertEqual(self.iv, hashlib.sha256(self.image.tobytes()).digest())

    def test_fixed_iv_confines_plaintext_difference(self) -> None:
        altered = self.image.copy()
        altered[0, 0, 0] ^= 1
        altered_cipher = encrypt(
            altered, self.key, iv=self.iv, config=self.config
        ).ciphertext
        difference = np.count_nonzero(altered_cipher != self.ciphertext)
        self.assertGreater(difference, 0)
        self.assertLess(difference, 10)

    def test_digest_bound_iv_gives_plaintext_sensitivity(self) -> None:
        altered = self.image.copy()
        altered[0, 0, 0] ^= 1
        altered_cipher = encrypt(altered, self.key, config=self.config).ciphertext
        npcr = 100.0 * np.mean(altered_cipher != self.ciphertext)
        self.assertGreater(npcr, 90.0)

    def test_key_sensitivity(self) -> None:
        altered_key = bytearray(self.key)
        altered_key[3] ^= 0x01
        altered = encrypt(self.image, bytes(altered_key), iv=self.iv, config=self.config)
        npcr = 100.0 * np.mean(altered.ciphertext != self.ciphertext)
        self.assertGreater(npcr, 90.0)

    def test_wrong_key_fails_verification(self) -> None:
        altered_key = bytearray(self.key)
        altered_key[-1] ^= 0x01
        with self.assertRaises(IntegrityError):
            decrypt(self.ciphertext, bytes(altered_key), self.iv, config=self.config)
        wrong = decrypt(
            self.ciphertext,
            bytes(altered_key),
            self.iv,
            config=self.config,
            verify=False,
        )
        self.assertFalse(np.array_equal(wrong, self.image))

    def test_tampered_ciphertext_fails_verification(self) -> None:
        tampered = self.ciphertext.copy()
        tampered[0, 0, 0] ^= 0x01
        with self.assertRaises(IntegrityError):
            decrypt(tampered, self.key, self.iv, config=self.config)
        recovered = decrypt(
            tampered, self.key, self.iv, config=self.config, verify=False
        )
        self.assertEqual(recovered.shape, self.image.shape)

    def test_block_permutation_inverse(self) -> None:
        rng = np.random.default_rng(4)
        configuration = CipherConfig(w=1)
        q = configuration.resolve_q(32, 32)
        permutation = rng.permutation(1 << (2 * (q - configuration.w)))
        image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        scrambled = block_permute(image, permutation, q, configuration.w)
        restored = block_permute(
            scrambled, permutation, q, configuration.w, inverse=True
        )
        np.testing.assert_array_equal(restored, image)

    def test_rejects_invalid_images(self) -> None:
        with self.assertRaises(ValueError):
            encrypt(np.zeros((64, 32, 3), dtype=np.uint8), self.key)
        with self.assertRaises(ValueError):
            encrypt(np.zeros((48, 48, 3), dtype=np.uint8), self.key)
        with self.assertRaises(ValueError):
            encrypt(np.zeros((64, 64), dtype=np.uint8), self.key)
        with self.assertRaises(TypeError):
            encrypt(np.zeros((64, 64, 3), dtype=np.float64), self.key)

    def test_rejects_invalid_key_and_iv(self) -> None:
        with self.assertRaises(ValueError):
            encrypt(self.image, b"short")
        with self.assertRaises(ValueError):
            encrypt(self.image, self.key, iv=b"short")


if __name__ == "__main__":
    unittest.main()
