"""Encryption and decryption for the corrected NEQR / DNA / QRW scheme."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .config import CipherConfig, as_rgb_uint8, validate_iv, validate_key
from .dna import dna_byte_transform, pair_substitution
from .schedule import Schedule, derive_schedule


class IntegrityError(ValueError):
    """Raised when a decrypted image does not match the transmitted IV."""


@dataclass(frozen=True, slots=True)
class EncryptionResult:
    """Ciphertext together with the public IV and the derived schedule."""

    ciphertext: np.ndarray
    iv: bytes
    schedule: Schedule


def block_permute(
    image: np.ndarray,
    permutation: np.ndarray,
    q: int,
    w: int,
    *,
    inverse: bool = False,
) -> np.ndarray:
    """Apply the block permutation to an image or key image.

    ``permutation`` is a source-to-destination map.  Writing the ciphertext
    blocks as ``y`` and the input blocks as ``x``, encryption computes
    ``y[permutation[i]] = x[i]``; the inverse computes ``x[i] = y[permutation[i]]``.
    Intra-block coordinates (the low ``w`` bits) are unchanged.
    """
    height, width, channels = image.shape
    block_side = 1 << w
    blocks_per_side = 1 << (q - w)
    if height != 1 << q or width != 1 << q:
        raise ValueError("image dimensions do not match q")
    if permutation.shape != (blocks_per_side * blocks_per_side,):
        raise ValueError("permutation length does not match the number of blocks")

    blocks = (
        image.reshape(blocks_per_side, block_side, blocks_per_side, block_side, channels)
        .transpose(0, 2, 1, 3, 4)
        .reshape(blocks_per_side * blocks_per_side, block_side, block_side, channels)
    )
    if inverse:
        reordered = blocks[permutation]
    else:
        reordered = np.empty_like(blocks)
        reordered[permutation] = blocks

    return (
        reordered.reshape(blocks_per_side, blocks_per_side, block_side, block_side, channels)
        .transpose(0, 2, 1, 3, 4)
        .reshape(height, width, channels)
    )


def _permuted_mask(schedule: Schedule, q: int, w: int) -> np.ndarray:
    """Return ``S_Pi(A_{r3,r4}(K_img))``, the diffusion mask."""
    r3, r4 = schedule.rules[2], schedule.rules[3]
    transformed = dna_byte_transform(schedule.key_image, pair_substitution(r3, r4))
    return block_permute(transformed, schedule.permutation, q, w)


def encrypt(
    image: np.ndarray,
    key: bytes,
    *,
    iv: bytes | None = None,
    config: CipherConfig = CipherConfig(),
) -> EncryptionResult:
    """Encrypt an RGB image.

    If ``iv`` is omitted, the public IV is ``SHA256(image)``.  Supplying an IV
    explicitly is intended for analyses that hold the IV fixed; ordinary
    encryption should leave it as ``None`` so that the ciphertext is bound to
    the plaintext digest.
    """
    plaintext = as_rgb_uint8(image)
    q = config.resolve_q(plaintext.shape[0], plaintext.shape[1])
    key = validate_key(key)
    iv = hashlib.sha256(plaintext.tobytes()).digest() if iv is None else validate_iv(iv)

    schedule = derive_schedule(key, iv, q, config.w)
    r1, r2, r3, r4, r5, r6 = schedule.rules

    transformed = dna_byte_transform(plaintext, pair_substitution(r1, r2))
    scrambled = block_permute(transformed, schedule.permutation, q, config.w)
    diffused = scrambled ^ _permuted_mask(schedule, q, config.w)
    ciphertext = dna_byte_transform(diffused, pair_substitution(r5, r6))

    return EncryptionResult(ciphertext=ciphertext, iv=iv, schedule=schedule)


def decrypt(
    ciphertext: np.ndarray,
    key: bytes,
    iv: bytes,
    *,
    config: CipherConfig = CipherConfig(),
    verify: bool = True,
) -> np.ndarray:
    """Recover an RGB image and, by default, verify its plaintext digest.

    Set ``verify=False`` only when inspecting a deliberately corrupted
    ciphertext (for example in noise-robustness experiments).
    """
    cipher = as_rgb_uint8(ciphertext)
    q = config.resolve_q(cipher.shape[0], cipher.shape[1])
    key = validate_key(key)
    iv = validate_iv(iv)

    schedule = derive_schedule(key, iv, q, config.w)
    r1, r2, r3, r4, r5, r6 = schedule.rules

    diffused = dna_byte_transform(cipher, pair_substitution(r6, r5))
    scrambled = diffused ^ _permuted_mask(schedule, q, config.w)
    transformed = block_permute(
        scrambled, schedule.permutation, q, config.w, inverse=True
    )
    plaintext = dna_byte_transform(transformed, pair_substitution(r2, r1))

    if verify and hashlib.sha256(plaintext.tobytes()).digest() != iv:
        raise IntegrityError("decrypted image does not match the transmitted IV")
    return plaintext


__all__ = [
    "EncryptionResult",
    "IntegrityError",
    "block_permute",
    "decrypt",
    "encrypt",
]
