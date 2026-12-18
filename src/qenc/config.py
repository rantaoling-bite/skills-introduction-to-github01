"""Validation helpers and immutable cipher parameters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CHANNELS = 3
KEY_BYTES = 16
IV_BYTES = 32


@dataclass(frozen=True, slots=True)
class CipherConfig:
    """Public algorithm parameters.

    Attributes:
        w: Side length of a block is ``2**w``; must satisfy ``0 <= w < q``.
        q: Optional coordinate width. When omitted, it is inferred from the image.
    """

    w: int = 2
    q: int | None = None

    def resolve_q(self, height: int, width: int) -> int:
        """Validate the image geometry and return the coordinate width ``q``."""
        if height != width:
            raise ValueError("the scheme expects a square image")
        if height < 4 or height & (height - 1):
            raise ValueError("image side length must be a power of two and at least 4")
        q = height.bit_length() - 1
        if self.q is not None and self.q != q:
            raise ValueError(f"image implies q={q}, but configuration specifies q={self.q}")
        if self.w < 0 or self.w >= q:
            raise ValueError(f"block width w={self.w} must satisfy 0 <= w < q={q}")
        return q


def as_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Return a validated contiguous RGB ``uint8`` array."""
    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise TypeError(f"image must have dtype uint8, got {array.dtype}")
    if array.ndim != 3 or array.shape[2] != CHANNELS:
        raise ValueError(f"image must have shape (H, W, {CHANNELS}), got {array.shape}")
    return np.ascontiguousarray(array)


def validate_key(key: bytes) -> bytes:
    """Validate the 128-bit secret key."""
    if not isinstance(key, (bytes, bytearray, memoryview)):
        raise TypeError("key must be a bytes-like object")
    value = bytes(key)
    if len(value) != KEY_BYTES:
        raise ValueError(f"key must be exactly {KEY_BYTES} bytes, got {len(value)}")
    return value


def validate_iv(iv: bytes) -> bytes:
    """Validate the 256-bit plaintext digest used as the public IV."""
    if not isinstance(iv, (bytes, bytearray, memoryview)):
        raise TypeError("iv must be a bytes-like object")
    value = bytes(iv)
    if len(value) != IV_BYTES:
        raise ValueError(f"iv must be exactly {IV_BYTES} bytes, got {len(value)}")
    return value
