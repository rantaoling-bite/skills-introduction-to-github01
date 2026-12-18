"""Image-encryption metrics used by the manuscript experiments.

All functions are deterministic for a fixed random seed.  The SSIM
implementation is pure NumPy (kernel 11, sigma 1.5, reflect-101 padding), so
the evaluation has no OpenCV dependency.
"""

from __future__ import annotations

import math

import numpy as np


def shannon_entropy(channel: np.ndarray) -> float:
    """Shannon entropy (bits) of an 8-bit channel."""
    values = np.asarray(channel, dtype=np.uint8).ravel()
    if values.size == 0:
        raise ValueError("empty channel")
    counts = np.unique(values, return_counts=True)[1].astype(np.float64)
    probabilities = counts / values.size
    return float(-(probabilities * np.log2(probabilities)).sum())


def adjacent_correlation(
    image: np.ndarray,
    direction: str,
    *,
    pairs: int = 10_000,
    seed: int = 0,
) -> list[float]:
    """Pearson correlation of adjacent pixels, one value per RGB channel."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("image must have shape (H, W, 3)")
    if direction not in {"h", "v", "d"}:
        raise ValueError("direction must be 'h', 'v' or 'd'")

    generator = np.random.default_rng(seed)
    height, width, _ = array.shape
    if direction == "h":
        ys = generator.integers(0, height, pairs)
        xs = generator.integers(0, width - 1, pairs)
        ys2, xs2 = ys, xs + 1
    elif direction == "v":
        ys = generator.integers(0, height - 1, pairs)
        xs = generator.integers(0, width, pairs)
        ys2, xs2 = ys + 1, xs
    else:
        ys = generator.integers(0, height - 1, pairs)
        xs = generator.integers(0, width - 1, pairs)
        ys2, xs2 = ys + 1, xs + 1

    first = array[ys, xs].astype(np.float64)
    second = array[ys2, xs2].astype(np.float64)
    return [float(np.corrcoef(first[:, c], second[:, c])[0, 1]) for c in range(3)]


def npcr_uaci(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """Normalised pixel change rate and unified average changing intensity (%)."""
    a = np.asarray(first, dtype=np.int64)
    b = np.asarray(second, dtype=np.int64)
    if a.shape != b.shape:
        raise ValueError("images must have the same shape")
    npcr = float(np.mean(a != b) * 100.0)
    uaci = float(np.mean(np.abs(a - b)) / 255.0 * 100.0)
    return npcr, uaci


def psnr(reference: np.ndarray, tested: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB (infinite for identical images)."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(tested, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("images must have the same shape")
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0.0 else float(10.0 * math.log10(255.0**2 / mse))


def _gaussian_blur(image: np.ndarray, size: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Separable Gaussian blur with reflect-101 padding."""
    offsets = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    kernel = np.exp(-(offsets**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    radius = size // 2
    padded = np.pad(image, radius, mode="reflect")
    rows = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0)
    filtered = np.tensordot(rows, kernel, axes=([-1], [0]))
    columns = np.lib.stride_tricks.sliding_window_view(filtered, size, axis=1)
    return np.tensordot(columns, kernel, axes=([-1], [0]))


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float64)
    if array.ndim == 2:
        return array
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("image must be 2-D or RGB")
    return np.rint(array @ np.array([0.299, 0.587, 0.114]))


def ssim(reference: np.ndarray, tested: np.ndarray) -> float:
    """Structural similarity index (grayscale, kernel 11, sigma 1.5)."""
    a = _to_grayscale(reference)
    b = _to_grayscale(tested)
    if a.shape != b.shape:
        raise ValueError("images must have the same shape")

    mu_a = _gaussian_blur(a)
    mu_b = _gaussian_blur(b)
    var_a = _gaussian_blur(a * a) - mu_a**2
    var_b = _gaussian_blur(b * b) - mu_b**2
    covariance = _gaussian_blur(a * b) - mu_a * mu_b

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    numerator = (2.0 * mu_a * mu_b + c1) * (2.0 * covariance + c2)
    denominator = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    return float(np.mean(numerator / denominator))


def _gser(a: float, x: float) -> float:
    """Lower regularised incomplete gamma series (Numerical Recipes)."""
    log_gamma = math.lgamma(a)
    term = 1.0 / a
    total = term
    ap = a
    for _ in range(1000):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-15:
            break
    return total * math.exp(-x + a * math.log(x) - log_gamma)


def _gcf(a: float, x: float) -> float:
    """Upper regularised incomplete gamma continued fraction."""
    log_gamma = math.lgamma(a)
    b = x + 1.0 - a
    c = 1e300
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - log_gamma) * h


def chi2_survival(statistic: float, degrees_of_freedom: float) -> float:
    """Upper-tail probability ``P(Chi2_df > statistic)``."""
    if statistic < 0.0 or degrees_of_freedom <= 0.0:
        raise ValueError("statistic must be non-negative and degrees_of_freedom positive")
    a = degrees_of_freedom / 2.0
    x = statistic / 2.0
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        return 1.0 - _gser(a, x)
    return _gcf(a, x)


def chi_square_uniform(channel: np.ndarray) -> tuple[float, float]:
    """Histogram chi-square statistic and p-value for a uniform 8-bit channel."""
    values = np.asarray(channel, dtype=np.uint8).ravel()
    counts = np.bincount(values, minlength=256).astype(np.float64)
    expected = values.size / 256.0
    statistic = float(((counts - expected) ** 2 / expected).sum())
    return statistic, chi2_survival(statistic, 255.0)


def bit_stream(image: np.ndarray) -> np.ndarray:
    """Return the complete big-endian bit stream of a ``uint8`` image."""
    array = np.ascontiguousarray(image, dtype=np.uint8)
    return np.unpackbits(array.reshape(-1))


def nist_tests(image: np.ndarray) -> dict[str, float]:
    """Four NIST SP 800-22 tests: frequency, runs, block frequency, ApEn."""
    bits = bit_stream(image)
    length = bits.size
    results: dict[str, float] = {}

    ones = int(bits.sum())
    s_obs = 2 * ones - length
    results["frequency"] = math.erfc(abs(s_obs) / math.sqrt(length) / math.sqrt(2.0))

    pi = ones / length
    if abs(pi - 0.5) < 2.0 / math.sqrt(length):
        transitions = int(np.count_nonzero(bits[1:] != bits[:-1])) + 1
        numerator = abs(transitions - 2 * length * pi * (1 - pi))
        denominator = 2 * math.sqrt(2 * length) * pi * (1 - pi)
        results["runs"] = math.erfc(numerator / denominator)
    else:
        results["runs"] = 0.0

    block_size = 128
    block_count = length // block_size
    blocks = bits[: block_count * block_size].reshape(block_count, block_size)
    proportions = blocks.mean(axis=1)
    chi_square = 4.0 * block_size * float(((proportions - 0.5) ** 2).sum())
    results["block_frequency"] = chi2_survival(chi_square, float(block_count))

    pattern_two = bits[:-1] * 2 + bits[1:]
    counts_two = np.bincount(pattern_two, minlength=4) / (length - 1)
    phi_two = float((counts_two[counts_two > 0] * np.log(counts_two[counts_two > 0])).sum())
    pattern_three = bits[:-2] * 4 + bits[1:-1] * 2 + bits[2:]
    counts_three = np.bincount(pattern_three, minlength=8) / (length - 2)
    phi_three = float(
        (counts_three[counts_three > 0] * np.log(counts_three[counts_three > 0])).sum()
    )
    approximate_entropy = phi_two - phi_three
    chi_square = 2.0 * length * (math.log(2.0) - approximate_entropy)
    # NIST SP 800-22, approximate entropy: p = igamc(2**(m-1), chi2/2), m = 2.
    results["approx_entropy"] = chi2_survival(chi_square, 4.0)

    return results


__all__ = [
    "adjacent_correlation",
    "bit_stream",
    "chi2_survival",
    "chi_square_uniform",
    "nist_tests",
    "npcr_uaci",
    "psnr",
    "shannon_entropy",
    "ssim",
]
