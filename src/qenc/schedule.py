"""Deterministic key schedule for the corrected NEQR / DNA / QRW cipher.

Every secret-dependent object is derived from ``K || IV``:

* four real-valued walk parameters and a walk length,
* a block permutation obtained by a keyed Fisher-Yates shuffle seeded with the
  exact IEEE-754 big-endian byte image of the walk distribution,
* six DNA rule indices,
* a key image expanded with SHAKE-256.

All integer tags below are ASCII strings.  Serialising the distribution with
``astype(">f8")`` makes the permutation identical on every IEEE-754 platform.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .config import IV_BYTES, KEY_BYTES
from .qrw import qrw_distribution

_PI = np.pi
_TWO_PI = 2.0 * np.pi
_HALF_PI = np.pi / 2.0
_U64 = 1 << 64


@dataclass(frozen=True, slots=True)
class Schedule:
    """All public and secret-dependent material derived from ``(K, IV)``."""

    theta: float
    phi: float
    lam: float
    steps: int
    rules: tuple[int, int, int, int, int, int]
    permutation: np.ndarray
    distribution: np.ndarray
    key_image: np.ndarray

    @property
    def rule_pairs(self) -> tuple[tuple[int, int], ...]:
        """Pair rules as ``(r1, r2), (r3, r4), (r5, r6)``."""
        rules = self.rules
        return ((rules[0], rules[1]), (rules[2], rules[3]), (rules[4], rules[5]))


class _WordStream:
    """Deterministic 64-bit word stream with rejection sampling.

    The stream is SHAKE-256(seed || counter) in 4096-byte blocks.  A fixed
    construction is needed because a plain SHAKE object would repeat its
    output if ``digest`` were called twice.
    """

    def __init__(self, seed: bytes) -> None:
        self._seed = bytes(seed)
        self._buffer = bytearray()
        self._position = 0
        self._counter = 0

    def _refill(self) -> None:
        self._buffer = self._buffer[self._position :]
        self._position = 0
        block = hashlib.shake_256(self._seed + self._counter.to_bytes(8, "big")).digest(4096)
        self._buffer.extend(block)
        self._counter += 1

    def _next_u64(self) -> int:
        if len(self._buffer) - self._position < 8:
            self._refill()
        start = self._position
        self._position += 8
        return int.from_bytes(self._buffer[start : start + 8], "big")

    def below(self, bound: int) -> int:
        """Return a uniform integer in ``[0, bound)`` by rejection sampling."""
        if bound <= 0:
            raise ValueError("bound must be positive")
        limit = (_U64 // bound) * bound
        while True:
            value = self._next_u64()
            if value < limit:
                return value % bound


def keyed_permutation(seed: bytes, size: int) -> np.ndarray:
    """Return a Fisher-Yates permutation of ``0..size-1``.

    The returned array is interpreted as a source-to-destination map:
    source block ``i`` is moved to block ``perm[i]``.
    """
    if size < 1:
        raise ValueError("permutation size must be positive")
    permutation = np.arange(size, dtype=np.int64)
    stream = _WordStream(seed)
    for i in range(size - 1, 0, -1):
        j = stream.below(i + 1)
        permutation[i], permutation[j] = permutation[j], permutation[i]
    return permutation


def _hash(material: bytes, tag: bytes) -> bytes:
    return hashlib.sha256(material + tag).digest()


def _u64(material: bytes, tag: bytes) -> int:
    return int.from_bytes(_hash(material, tag)[:8], "big")


def derive_schedule(key: bytes, iv: bytes, q: int, w: int) -> Schedule:
    """Derive the complete schedule from a 128-bit key and 256-bit IV."""
    if len(key) != KEY_BYTES:
        raise ValueError(f"key must be exactly {KEY_BYTES} bytes")
    if len(iv) != IV_BYTES:
        raise ValueError(f"iv must be exactly {IV_BYTES} bytes")
    if q < 2 or w < 0 or w >= q:
        raise ValueError("require q >= 2 and 0 <= w < q")

    material = bytes(key) + bytes(iv)
    theta = _TWO_PI * _u64(material, b"theta") / _U64
    phi = _HALF_PI * _u64(material, b"phi") / _U64
    lam = _HALF_PI * _u64(material, b"lambda") / _U64

    blocks_per_side = 1 << (q - w)
    lattice_sites = blocks_per_side * blocks_per_side
    steps = max(20 + (_u64(material, b"T") % 200), blocks_per_side + 10)

    distribution = qrw_distribution(lattice_sites, theta, phi, lam, steps)
    # Big-endian encoding fixes the byte image of each double across platforms.
    distribution_bytes = distribution.astype(">f8", copy=False).tobytes(order="C")
    permutation = keyed_permutation(
        material + b"perm" + distribution_bytes,
        lattice_sites,
    )

    rule_bytes = _hash(material, b"r")
    rules = (
        1 + (rule_bytes[0] % 8),
        1 + (rule_bytes[1] % 8),
        1 + (rule_bytes[2] % 8),
        1 + (rule_bytes[3] % 8),
        1 + (rule_bytes[4] % 8),
        1 + (rule_bytes[5] % 8),
    )

    side = 1 << q
    key_image = np.frombuffer(
        hashlib.shake_256(material + b"kimg").digest(side * side * 3),
        dtype=np.uint8,
    ).reshape(side, side, 3).copy()

    for array in (distribution, permutation, key_image):
        array.setflags(write=False)

    return Schedule(
        theta=float(theta),
        phi=float(phi),
        lam=float(lam),
        steps=int(steps),
        rules=rules,
        permutation=permutation,
        distribution=distribution,
        key_image=key_image,
    )


__all__ = ["Schedule", "derive_schedule", "keyed_permutation"]
