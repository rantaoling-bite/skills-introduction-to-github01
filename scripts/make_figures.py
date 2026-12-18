"""Regenerate the manuscript figures from the reference implementation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qenc import CipherConfig, decrypt, encrypt, load_image  # noqa: E402
from qenc.noise import add_gaussian_noise, add_salt_and_pepper  # noqa: E402

IMAGES = (
    ("Baboon", "baboon.png"),
    ("Peppers", "peppers.png"),
    ("Lena", "lena_color_512.tif"),
)


def _save(fig: plt.Figure, directory: Path, name: str) -> None:
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(directory / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=ROOT / "data")
    parser.add_argument("--output-dir", default=ROOT / "results" / "figures")
    parser.add_argument("--key-hex", default="000102030405060708090a0b0c0d0e0f")
    parser.add_argument("--block-width", type=int, default=2)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    key = bytes.fromhex(args.key_hex)
    config = CipherConfig(w=args.block_width)

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "figure.dpi": 200})
    plaintexts = {
        name: load_image(data_dir / filename) for name, filename in IMAGES
    }
    ciphertexts = {}
    ivs = {}
    schedules = {}
    for name, _ in IMAGES:
        result = encrypt(plaintexts[name], key, config=config)
        ciphertexts[name] = result.ciphertext
        ivs[name] = result.iv
        schedules[name] = result.schedule
        if not np.array_equal(
            decrypt(result.ciphertext, key, result.iv, config=config), plaintexts[name]
        ):
            raise AssertionError(f"round-trip failed for {name}")

    # Encryption / decryption result.
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.4))
    for row, (name, _) in enumerate(IMAGES):
        recovered = decrypt(ciphertexts[name], key, ivs[name], config=config)
        panels = (
            (plaintexts[name], "plaintext"),
            (ciphertexts[name], "ciphertext"),
            (recovered, "decrypted"),
        )
        for column, (image, title) in enumerate(panels):
            axes[row, column].imshow(image)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            if row == 0:
                axes[row, column].set_title(title)
        axes[row, 0].set_ylabel(name, fontsize=9)
    fig.tight_layout()
    _save(fig, output_dir, "fig_results")

    # QRW distribution and the derived keyed permutation.
    schedule = schedules["Baboon"]
    probability = schedule.distribution
    permutation = schedule.permutation
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    center = int(np.argmax(probability))
    low, high = max(0, center - 400), min(probability.size, center + 400)
    axes[0].plot(np.arange(low, high), probability[low:high], lw=0.9)
    axes[0].set_xlabel("lattice position $x$")
    axes[0].set_ylabel("$P(x)$")
    axes[0].set_title(
        f"QRW distribution ($T={schedule.steps}$, support $T+1$ sites)"
    )
    axes[1].scatter(np.arange(permutation.size), permutation, s=0.4)
    axes[1].set_xlabel("block index $i$")
    axes[1].set_ylabel("$\\Pi(i)$")
    axes[1].set_title("keyed Fisher-Yates permutation")
    fig.tight_layout()
    _save(fig, output_dir, "fig_qrw")

    # Plaintext and ciphertext histograms.
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 5.6))
    colours = ["#d62728", "#2ca02c", "#1f77b4"]
    for row, (name, _) in enumerate(IMAGES):
        for column, (image, title) in enumerate(
            ((plaintexts[name], "plaintext"), (ciphertexts[name], "ciphertext"))
        ):
            for channel in range(3):
                axes[row, column].hist(
                    image[..., channel].ravel(),
                    bins=256,
                    range=(0, 255),
                    color=colours[channel],
                    alpha=0.55,
                    label="RGB"[channel] if row == 0 and column == 0 else None,
                )
            axes[row, column].set_xlim(0, 255)
            axes[row, column].set_yticks([])
            if row == 0:
                axes[row, column].set_title(title)
            if column == 0:
                axes[row, column].set_ylabel(name)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    _save(fig, output_dir, "fig_hist")

    # Adjacent-pixel correlation.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    rng = np.random.default_rng(0)
    ys = rng.integers(0, 511, 4000)
    xs = rng.integers(0, 511, 4000)
    for column, (image, title) in enumerate(
        ((plaintexts["Baboon"], "plaintext"), (ciphertexts["Baboon"], "ciphertext"))
    ):
        first = image[ys, xs, 0]
        second = image[ys, xs + 1, 0]
        axes[column].scatter(first, second, s=1.2, alpha=0.35)
        coefficient = float(np.corrcoef(first, second)[0, 1])
        axes[column].set_title(f"{title}, $r={coefficient:.4f}$")
        axes[column].set_xlabel("$p_{i,j}$")
        axes[column].set_ylabel("$p_{i,j+1}$")
        axes[column].set_xlim(0, 255)
        axes[column].set_ylim(0, 255)
    fig.tight_layout()
    _save(fig, output_dir, "fig_corr")

    # Noise robustness.
    rng = np.random.default_rng(3)
    clean = ciphertexts["Peppers"]
    variants = (
        (add_gaussian_noise(clean, 0.01, rng), "Gaussian, var 0.010"),
        (add_gaussian_noise(clean, 0.02, rng), "Gaussian, var 0.020"),
        (add_salt_and_pepper(clean, 0.10, rng), "salt \\& pepper, 0.10"),
        (add_salt_and_pepper(clean, 0.20, rng), "salt \\& pepper, 0.20"),
    )
    fig, axes = plt.subplots(1, 5, figsize=(7.6, 2.0))
    axes[0].imshow(decrypt(clean, key, ivs["Peppers"], config=config))
    axes[0].set_title("no noise", fontsize=8)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    for index, (noisy, title) in enumerate(variants, start=1):
        axes[index].imshow(
            decrypt(noisy, key, ivs["Peppers"], config=config, verify=False)
        )
        axes[index].set_title(title, fontsize=7)
        axes[index].set_xticks([])
        axes[index].set_yticks([])
    fig.tight_layout()
    _save(fig, output_dir, "fig_noise")

    print(f"figures written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
