"""Reproducible evaluation of the corrected cipher on the test images."""

from __future__ import annotations

import math
import platform
import time
from pathlib import Path

import numpy as np
import PIL

from .cipher import IntegrityError, block_permute, decrypt, encrypt
from .config import CipherConfig
from .dna import dna_byte_transform, pair_substitution
from .io import image_digest, load_image
from .metrics import (
    adjacent_correlation,
    chi_square_uniform,
    nist_tests,
    npcr_uaci,
    psnr,
    shannon_entropy,
    ssim,
)
from .noise import add_gaussian_noise, add_salt_and_pepper

DEFAULT_IMAGES: tuple[tuple[str, str], ...] = (
    ("Baboon", "baboon.png"),
    ("Peppers", "peppers.png"),
    ("Lena", "lena_color_512.tif"),
)


def _mean_entropy(image: np.ndarray) -> float:
    return float(np.mean([shannon_entropy(image[..., c]) for c in range(3)]))


def _mean_abs_correlation(image: np.ndarray) -> float:
    values = [
        abs(value)
        for direction in ("h", "v", "d")
        for value in adjacent_correlation(image, direction)
    ]
    return float(np.mean(values))


def _ablation_stats(image: np.ndarray, altered: np.ndarray) -> dict[str, float]:
    npcr, uaci = npcr_uaci(image, altered)
    return {
        "entropy": _mean_entropy(image),
        "npcr": npcr,
        "uaci": uaci,
        "corr": _mean_abs_correlation(image),
    }


def run_evaluation(
    data_dir: str | Path,
    key: bytes,
    *,
    block_width: int = 2,
    image_size: int = 512,
    repeats: int = 5,
    trials: int = 200,
    seed: int = 1,
) -> dict:
    """Return the complete experimental record of the manuscript."""
    data_dir = Path(data_dir)
    config = CipherConfig(w=block_width)
    q = int(math.log2(image_size))
    results: dict = {
        "config": {
            "key": key.hex(),
            "w": block_width,
            "q": q,
            "size": image_size,
            "iv": "SHA256(plaintext)",
            "repeats": repeats,
            "trials": trials,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": PIL.__version__,
        },
        "images": {},
    }

    plaintexts: dict[str, np.ndarray] = {}
    ciphertexts: dict[str, np.ndarray] = {}
    encrypt_times: list[float] = []
    decrypt_times: list[float] = []
    ablation = {
        "Permutation only (QRW)": [],
        "DNA + keystream only": [],
        "Full scheme": [],
    }

    for name, filename in DEFAULT_IMAGES:
        plaintext = load_image(data_dir / filename, size=image_size)
        plaintexts[name] = plaintext
        iv = image_digest(plaintext)

        start = time.perf_counter()
        result = encrypt(plaintext, key, config=config)
        encrypt_seconds = time.perf_counter() - start
        ciphertext = result.ciphertext
        ciphertexts[name] = ciphertext

        start = time.perf_counter()
        recovered = decrypt(ciphertext, key, iv, config=config)
        decrypt_seconds = time.perf_counter() - start
        if not np.array_equal(plaintext, recovered):
            raise AssertionError(f"round-trip failed for {name}")

        encryption_runs: list[float] = []
        decryption_runs: list[float] = []
        for _ in range(repeats):
            start = time.perf_counter()
            encrypt(plaintext, key, config=config)
            encryption_runs.append(time.perf_counter() - start)
            start = time.perf_counter()
            decrypt(ciphertext, key, iv, config=config)
            decryption_runs.append(time.perf_counter() - start)
        encrypt_times.append(min(encryption_runs))
        decrypt_times.append(min(decryption_runs))

        schedule = result.schedule
        record: dict = {
            "shape": list(plaintext.shape),
            "iv": iv.hex(),
            "schedule": {
                "theta": schedule.theta,
                "phi": schedule.phi,
                "lam": schedule.lam,
                "steps": schedule.steps,
                "rules": list(schedule.rules),
            },
            "entropy": {
                "plain": [shannon_entropy(plaintext[..., c]) for c in range(3)],
                "cipher": [shannon_entropy(ciphertext[..., c]) for c in range(3)],
            },
            "corr_plain": {
                direction: adjacent_correlation(plaintext, direction)
                for direction in ("h", "v", "d")
            },
            "corr_cipher": {
                direction: adjacent_correlation(ciphertext, direction)
                for direction in ("h", "v", "d")
            },
            "psnr_plain_cipher": psnr(plaintext, ciphertext),
            "ssim_plain_cipher": ssim(plaintext, ciphertext),
            "chi2": [chi_square_uniform(ciphertext[..., c]) for c in range(3)],
            "nist": nist_tests(ciphertext),
            "enc_time": encrypt_seconds,
            "dec_time": decrypt_seconds,
        }

        altered_plaintext = plaintext.copy()
        altered_plaintext[0, 0, 0] ^= 1

        # Plaintext sensitivity with the digest-derived IV.
        altered = encrypt(altered_plaintext, key, config=config).ciphertext
        npcr, uaci = npcr_uaci(ciphertext, altered)
        record["differential"] = {"npcr": npcr, "uaci": uaci}

        # Plaintext sensitivity with the IV held fixed, isolating the diffusion.
        altered_fixed_iv = encrypt(
            altered_plaintext, key, iv=iv, config=config
        ).ciphertext
        npcr, uaci = npcr_uaci(ciphertext, altered_fixed_iv)
        record["differential_fixed_iv"] = {"npcr": npcr, "uaci": uaci}

        # Key sensitivity with one bit of the key flipped.
        altered_key = bytearray(key)
        altered_key[3] ^= 0x01
        altered_key = bytes(altered_key)
        key_cipher = encrypt(plaintext, altered_key, iv=iv, config=config).ciphertext
        npcr, uaci = npcr_uaci(ciphertext, key_cipher)
        record["key_sensitivity"] = {"npcr": npcr, "uaci": uaci}
        wrong = decrypt(ciphertext, altered_key, iv, config=config, verify=False)
        record["wrong_key_diff_rate"] = float(np.mean(wrong != plaintext) * 100.0)
        wrong_psnr = psnr(plaintext, wrong)
        record["wrong_key_psnr"] = None if math.isinf(wrong_psnr) else wrong_psnr

        rng = np.random.default_rng(seed)
        noise_psnr: dict[str, float] = {}
        for variance in (0.005, 0.01, 0.02):
            noisy = add_gaussian_noise(ciphertext, variance, rng)
            noise_psnr[f"gauss_{variance}"] = psnr(
                plaintext, decrypt(noisy, key, iv, config=config, verify=False)
            )
        for density in (0.05, 0.10, 0.20):
            noisy = add_salt_and_pepper(ciphertext, density, rng)
            noise_psnr[f"sp_{density}"] = psnr(
                plaintext, decrypt(noisy, key, iv, config=config, verify=False)
            )
        record["noise_psnr"] = noise_psnr

        rng_tamper = np.random.default_rng(5)
        detected = 0
        for _ in range(50):
            tampered = ciphertext.copy()
            y = int(rng_tamper.integers(0, tampered.shape[0]))
            x = int(rng_tamper.integers(0, tampered.shape[1]))
            channel = int(rng_tamper.integers(0, 3))
            tampered[y, x, channel] ^= 1 << int(rng_tamper.integers(0, 8))
            try:
                decrypt(tampered, key, iv, config=config)
            except IntegrityError:
                detected += 1
        record["tamper_detected"] = [detected, 50]

        # Ablation: one QRW permutation, DNA plus key stream without the
        # permutation, and the full scheme.
        permutation = result.schedule.permutation
        permutation_only = block_permute(plaintext, permutation, q, block_width)
        altered_schedule = encrypt(altered_plaintext, key, config=config).schedule
        altered_permutation_only = block_permute(
            altered_plaintext, altered_schedule.permutation, q, block_width
        )
        ablation["Permutation only (QRW)"].append(
            _ablation_stats(permutation_only, altered_permutation_only)
        )

        r1, r2, r3, r4, _, _ = schedule.rules
        dna_key_stream = dna_byte_transform(
            plaintext, pair_substitution(r1, r2)
        ) ^ dna_byte_transform(
            schedule.key_image, pair_substitution(r3, r4)
        )
        ar1, ar2, ar3, ar4, _, _ = altered_schedule.rules
        altered_dna_key_stream = dna_byte_transform(
            altered_plaintext, pair_substitution(ar1, ar2)
        ) ^ dna_byte_transform(
            altered_schedule.key_image, pair_substitution(ar3, ar4)
        )
        ablation["DNA + keystream only"].append(
            _ablation_stats(dna_key_stream, altered_dna_key_stream)
        )
        ablation["Full scheme"].append(_ablation_stats(ciphertext, altered))

        results["images"][name] = record
        print(
            f"[{name}] entropy={np.mean(record['entropy']['cipher']):.4f} "
            f"NPCR={record['differential']['npcr']:.2f} "
            f"UACI={record['differential']['uaci']:.2f} "
            f"keyNPCR={record['key_sensitivity']['npcr']:.2f} "
            f"enc={record['enc_time'] * 1000:.0f}ms"
        )

    results["runtime"] = {
        "enc_mean": float(np.mean(encrypt_times)),
        "dec_mean": float(np.mean(decrypt_times)),
        "throughput_MBps": float(
            3 * image_size * image_size / np.mean(encrypt_times) / 1e6
        ),
    }
    results["ablation"] = ablation

    rng = np.random.default_rng(11)
    exact = 0
    for _ in range(trials):
        image = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        random_key = rng.integers(0, 256, 16, dtype=np.uint8).tobytes()
        result = encrypt(image, random_key, config=CipherConfig(w=1))
        if np.array_equal(
            decrypt(result.ciphertext, random_key, result.iv, config=CipherConfig(w=1)),
            image,
        ):
            exact += 1
    results["invertibility_trials"] = {"n": trials, "exact": exact}
    print(f"invertibility {exact}/{trials}")
    print("runtime", results["runtime"])
    return results
