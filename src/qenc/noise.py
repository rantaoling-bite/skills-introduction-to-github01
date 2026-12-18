"""Noise models used by the robustness experiments."""

from __future__ import annotations

import math

import numpy as np


def add_gaussian_noise(image: np.ndarray, variance: float, rng: np.random.Generator) -> np.ndarray:
    """Add zero-mean Gaussian noise whose variance is a fraction of ``255**2``."""
    if not 0.0 <= variance <= 1.0:
        raise ValueError("variance must be a fraction in [0, 1]")
    sigma = math.sqrt(variance) * 255.0
    noise = rng.normal(0.0, sigma, np.asarray(image).shape)
    noisy = np.asarray(image, dtype=np.float64) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_and_pepper(
    image: np.ndarray,
    density: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Replace a fraction of pixels by 0 or 255 (same mask on all channels)."""
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must be in [0, 1]")
    noisy = np.asarray(image, dtype=np.uint8).copy()
    selected = rng.random(noisy.shape[:2]) < density
    salt = rng.random(noisy.shape[:2]) < 0.5
    for channel in range(noisy.shape[2]):
        noisy[..., channel][selected & salt] = 0
        noisy[..., channel][selected & ~salt] = 255
    return noisy


__all__ = ["add_gaussian_noise", "add_salt_and_pepper"]
