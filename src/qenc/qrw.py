"""Classical simulation of a discrete-time quantum walk on a cycle.

The walk follows Eqs. (3)-(7) of the revised manuscript: the coin is
``[[cos(theta), sin(theta)], [sin(theta), -cos(theta)]]`` and the conditional
shift moves coin state ``|0>`` to ``x - 1`` and ``|1>`` to ``x + 1`` with
periodic boundary conditions.
"""

from __future__ import annotations

import numpy as np


def qrw_distribution(
    sites: int,
    theta: float,
    phi: float,
    lam: float,
    steps: int,
) -> np.ndarray:
    """Return the position probability distribution of a QRW on a ring.

    Args:
        sites: Number of lattice sites (at least 2).
        theta: Coin angle in radians.
        phi: First initial-coin angle in radians.
        lam: Second initial-coin angle in radians.
        steps: Number of walk steps.

    Returns:
        A ``float64`` vector of length ``sites`` whose entries sum to one.
    """
    if sites < 2:
        raise ValueError("a walk requires at least two lattice sites")
    if steps < 0:
        raise ValueError("steps must be non-negative")

    numerator = np.hypot(np.cos(phi), np.sin(lam))
    if numerator < 1e-15:
        raise ValueError("degenerate initial coin state")

    psi = np.zeros((2, sites), dtype=np.complex128)
    origin = sites // 2
    psi[0, origin] = np.cos(phi) / numerator
    psi[1, origin] = np.sin(lam) / numerator

    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    for _ in range(steps):
        coin_0, coin_1 = psi
        after_coin_0 = cos_theta * coin_0 + sin_theta * coin_1
        after_coin_1 = sin_theta * coin_0 - cos_theta * coin_1
        # |0> moves to x - 1; |1> moves to x + 1, indices taken modulo sites.
        psi[0] = np.roll(after_coin_0, -1)
        psi[1] = np.roll(after_coin_1, 1)

    return np.abs(psi[0]) ** 2 + np.abs(psi[1]) ** 2


__all__ = ["qrw_distribution"]
