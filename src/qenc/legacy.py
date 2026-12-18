"""The legacy plaintext-as-mask pipeline and its non-injectivity witness.

The original construction encrypts as

    C = A_{1,8}( P XOR S_Pi(A_{1,4}(P)) ),

where the diffusion mask is a permutation of the plaintext itself.  If ``Pi``
contains a two-cycle and ``A_{1,4}`` is affine, the map is not injective.  This
module keeps the construction for the counterexample in the manuscript; it is
not a usable cipher.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cipher import block_permute
from .config import CipherConfig, as_rgb_uint8
from .dna import dna_byte_transform, pair_substitution


def legacy_encrypt(
    image: np.ndarray,
    permutation: np.ndarray,
    *,
    config: CipherConfig = CipherConfig(w=1),
) -> np.ndarray:
    """Encrypt with the original plaintext-as-mask pipeline."""
    plaintext = as_rgb_uint8(image)
    q = config.resolve_q(plaintext.shape[0], plaintext.shape[1])

    transformed = dna_byte_transform(plaintext, pair_substitution(1, 4))
    scrambled = block_permute(transformed, permutation, q, config.w)
    diffused = plaintext ^ scrambled
    return dna_byte_transform(diffused, pair_substitution(1, 8))


@dataclass(frozen=True, slots=True)
class Counterexample:
    """Two distinct plaintexts with the same legacy ciphertext."""

    plaintext: np.ndarray
    alternative: np.ndarray
    ciphertext: np.ndarray
    alternative_ciphertext: np.ndarray
    permutation: np.ndarray
    free_bits: int

    @property
    def same_ciphertext(self) -> bool:
        return bool(np.array_equal(self.ciphertext, self.alternative_ciphertext))

    @property
    def distinct_plaintexts(self) -> bool:
        return not bool(np.array_equal(self.plaintext, self.alternative))


def _blocks(image: np.ndarray, q: int, w: int) -> np.ndarray:
    """Return a view shaped ``(G, G, 2**w, 2**w, 3)``."""
    side = 1 << q
    block_side = 1 << w
    blocks_per_side = 1 << (q - w)
    return image.reshape(blocks_per_side, block_side, blocks_per_side, block_side, 3).transpose(
        0, 2, 1, 3, 4
    )


def _unblocks(blocks: np.ndarray, q: int, w: int) -> np.ndarray:
    side = 1 << q
    block_side = 1 << w
    blocks_per_side = 1 << (q - w)
    return np.ascontiguousarray(
        blocks.transpose(0, 2, 1, 3, 4).reshape(side, side, 3)
    )


def build_counterexample(seed: int = 7, *, q: int = 2, w: int = 1) -> Counterexample:
    """Construct and verify the 4x4 counterexample of the manuscript.

    The two blocks of the top row form a two-cycle.  An alternative preimage is
    obtained by choosing the first block freely and solving the affine
    permutation for the second.
    """
    if q != 2 or w != 1:
        raise ValueError("the published 4x4 counterexample fixes q=2 and w=1")
    rng = np.random.default_rng(seed)
    side = 1 << q
    plaintext = rng.integers(0, 256, (side, side, 3), dtype=np.uint8)
    # Flat block indices 0 and 1 are adjacent blocks of the top row.
    permutation = np.array([1, 0, 2, 3], dtype=np.int64)

    ciphertext = legacy_encrypt(plaintext, permutation, config=CipherConfig(w=w, q=q))
    # Undo the public final Step 5 (Rule 1 -> Rule 8 is bit complementation).
    unmasked = dna_byte_transform(ciphertext, pair_substitution(8, 1))

    original_blocks = _blocks(plaintext, q, w)
    cipher_blocks = _blocks(unmasked, q, w)
    first_plain = original_blocks[0, 0]
    alternative_first = first_plain ^ np.uint8(0x80)
    # A_{1,4} is affine, hence v' = A_{1,4}^{-1}(c0 XOR u') is a second solution.
    alternative_second = dna_byte_transform(
        cipher_blocks[0, 0] ^ alternative_first,
        pair_substitution(4, 1),
    )

    alternative_blocks = original_blocks.copy()
    alternative_blocks[0, 0] = alternative_first
    alternative_blocks[0, 1] = alternative_second
    alternative = _unblocks(alternative_blocks, q, w)
    alternative_ciphertext = legacy_encrypt(
        alternative, permutation, config=CipherConfig(w=w, q=q)
    )

    free_bits = 8 * int(first_plain.size)  # 48 free 2-bit pairs -> 96 bits
    return Counterexample(
        plaintext=plaintext,
        alternative=alternative,
        ciphertext=ciphertext,
        alternative_ciphertext=alternative_ciphertext,
        permutation=permutation,
        free_bits=free_bits,
    )


__all__ = ["Counterexample", "build_counterexample", "legacy_encrypt"]
