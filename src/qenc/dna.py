"""DNA coding rules and the induced 2-bit substitution.

Table 1 of the manuscript maps each two-bit value to a nucleotide.  Values are
ordered ``00, 01, 10, 11`` and bases are encoded as ``A=0, C=1, G=2, T=3``.
Encoding one byte with rule ``a`` and decoding it with rule ``b`` therefore
applies a permutation of the four two-bit values to each of the four pairs.
"""

from __future__ import annotations

import numpy as np

# Each tuple gives the base (A=0, C=1, G=2, T=3) assigned to pair values 00..11.
DNA_RULES: dict[int, tuple[int, int, int, int]] = {
    1: (0, 1, 2, 3),
    2: (0, 2, 1, 3),
    3: (1, 0, 3, 2),
    4: (1, 3, 0, 2),
    5: (2, 0, 3, 1),
    6: (2, 3, 0, 1),
    7: (3, 1, 2, 0),
    8: (3, 2, 1, 0),
}

_RULE_INVERSE: dict[int, tuple[int, int, int, int]] = {}
for _number, _table in DNA_RULES.items():
    _inverse = [0] * 4
    for _value, _base in enumerate(_table):
        _inverse[_base] = _value
    _RULE_INVERSE[_number] = tuple(_inverse)


def _check_rule(rule: int) -> None:
    if rule not in DNA_RULES:
        raise ValueError(f"DNA rule must be in 1..8, got {rule}")


def pair_substitution(encode_rule: int, decode_rule: int) -> np.ndarray:
    """Return ``sigma[a,b]``, the 4-element map on two-bit values.

    The returned array maps a value ``v`` to ``pi_b^{-1}(pi_a(v))``.
    """
    _check_rule(encode_rule)
    _check_rule(decode_rule)
    encoded = np.asarray(DNA_RULES[encode_rule], dtype=np.uint8)
    decoded = np.asarray(_RULE_INVERSE[decode_rule], dtype=np.uint8)
    return decoded[encoded]


def dna_byte_transform(image: np.ndarray, substitution: np.ndarray) -> np.ndarray:
    """Apply a two-bit substitution to every pair of every byte.

    The high-order pair is transformed first conceptually; all four pairs are
    independent, so the order is immaterial.  ``substitution`` must be a
    permutation of ``{0, 1, 2, 3}`` for the transform to be invertible.
    """
    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise TypeError(f"image must have dtype uint8, got {array.dtype}")
    sub = np.asarray(substitution, dtype=np.uint8)
    if sub.shape != (4,):
        raise ValueError("substitution must contain four values")
    if not np.array_equal(np.sort(sub), np.arange(4, dtype=np.uint8)):
        raise ValueError("substitution must be a permutation of 0..3")

    # Precompute the 256-entry byte table once per call; the actual image
    # transform is then a single gather instead of four pair-wise gathers.
    values = np.arange(256, dtype=np.uint8)
    high = sub[(values >> 6) & 0x3]
    upper = sub[(values >> 4) & 0x3]
    lower = sub[(values >> 2) & 0x3]
    low = sub[values & 0x3]
    table = ((high << 6) | (upper << 4) | (lower << 2) | low).astype(np.uint8)
    return table[array]


__all__ = ["DNA_RULES", "dna_byte_transform", "pair_substitution"]
