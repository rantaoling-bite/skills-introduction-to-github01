"""Tests for the command-line interface."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qenc.cli import main
from qenc.io import load_image, save_image


class TestCLI(unittest.TestCase):
    def test_encrypt_decrypt_round_trip(self) -> None:
        key = bytes(range(16))
        rng = np.random.default_rng(2)
        image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "plain.png"
            cipher = root / "cipher.png"
            recovered = root / "recovered.png"
            save_image(source, image)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main(
                        [
                            "encrypt",
                            str(source),
                            str(cipher),
                            "--key-hex",
                            key.hex(),
                        ]
                    ),
                    0,
                )
            metadata = cipher.with_suffix(".json")
            self.assertTrue(metadata.exists())
            self.assertTrue(cipher.exists())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main(
                        [
                            "decrypt",
                            str(cipher),
                            str(recovered),
                            "--key-hex",
                            key.hex(),
                        ]
                    ),
                    0,
                )
            np.testing.assert_array_equal(load_image(recovered), image)

    def test_wrong_key_is_rejected(self) -> None:
        key = bytes(range(16))
        rng = np.random.default_rng(3)
        image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "plain.png"
            cipher = root / "cipher.png"
            recovered = root / "recovered.png"
            save_image(source, image)
            with contextlib.redirect_stdout(io.StringIO()):
                main(["encrypt", str(source), str(cipher), "--key-hex", key.hex()])
            wrong_key = bytes([key[0] ^ 1]) + key[1:]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
                self.assertEqual(
                    main(
                        [
                            "decrypt",
                            str(cipher),
                            str(recovered),
                            "--key-hex",
                            wrong_key.hex(),
                        ]
                    ),
                    1,
                )

    def test_counterexample_command(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["demo-noninvertibility"]), 0)


if __name__ == "__main__":
    unittest.main()
