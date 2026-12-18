# NEQR–QRW Image Encryption

Reference implementation of the NEQR / DNA-coding / quantum-random-walk colour-image
cipher. The package provides a small, dependency-light core (NumPy and Pillow), a
command-line interface, deterministic key derivation, a full evaluation pipeline,
and the legacy construction used for the non-injectivity counterexample.

This is **not** a quantum-circuit simulator. Following the manuscript, the scheme is
evaluated as a classical simulation of the quantum-inspired stages: NEQR provides the
data model, the DNA codec and XOR act on colour registers, and the QRW supplies
key-controlled bit material for the block permutation and the key image.

## What is implemented

* The **corrected, provably invertible scheme** of the revised manuscript:
  * six DNA rule indices derived from `SHA256(K || IV)`,
  * a key image expanded with `SHAKE-256(K || IV || "kimg")`,
  * a block permutation obtained by a keyed Fisher–Yates shuffle seeded with the
    exact IEEE-754 big-endian byte image of the QRW distribution,
  * decryption with an optional `SHA256(plaintext) == IV` integrity check.
* The **legacy plaintext-as-mask pipeline** and the explicit 4×4 counterexample with
  `2^96` preimages (`qenc.legacy`).
* Image-encryption metrics: entropy, adjacent-pixel correlation, NPCR/UACI, PSNR,
  SSIM, histogram χ², and four NIST SP 800-22 tests.
* Reproducible scripts that regenerate `results/results.json`, LaTeX tables, and
  manuscript figures.

> **Design note.** The earlier *Revision (3)* text uses a key-only mask obtained by an
> unspecified “deterministic thresholding” of `P(k)` and fixed DNA rule pairs. Both the
> bit-level extraction rule and the origin of the reported plaintext-differential NPCR
> are underspecified. This repository therefore follows the corrected, fully specified
> scheme in the current revision, where the mask is a key image bound to the public
> plaintext digest and the DNA rules are key-dependent. The non-injective legacy
> pipeline is retained exactly because the manuscript uses it as a negative example.

## Installation

Python 3.10+ is required.

```bash
python -m pip install -e ".[dev,figures]"
```

or, for the minimal runtime dependencies:

```bash
python -m pip install -e .
```

The core needs only `numpy` and `Pillow`; `matplotlib` is needed only by
`scripts/make_figures.py`.

## Quick start

```python
import numpy as np
from qenc import CipherConfig, decrypt, encrypt, load_image

image = load_image("data/peppers.png")
key = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
config = CipherConfig(w=2)

result = encrypt(image, key, config=config)
ciphertext = result.ciphertext
iv = result.iv

recovered = decrypt(ciphertext, key, iv, config=config)
assert np.array_equal(recovered, image)
```

The image must be a square RGB `uint8` array with power-of-two side length. `q` is
inferred from the image; the block side length is `2**w`.

### Command line

```bash
# Encrypt: writes cipher.png and cipher.json (the public IV and parameters)
qenc encrypt data/peppers.png cipher.png \
  --key-hex 000102030405060708090a0b0c0d0e0f

# Decrypt using the sidecar metadata
qenc decrypt cipher.png recovered.png \
  --key-hex 000102030405060708090a0b0c0d0e0f

# Verify the legacy counterexample
qenc demo-noninvertibility
```

Encryption writes a JSON sidecar with the IV, `q`, `w`, walk parameters, DNA rules,
and a ciphertext digest. The key is never written. Decryption verifies
`SHA256(recovered) == IV` by default; use `--no-verify` only when inspecting a
deliberately corrupted ciphertext.

## Reproducing the results

```bash
python scripts/evaluate.py          # results/results.json
python scripts/make_tables.py       # results/tables/*.tex
python scripts/make_figures.py      # results/figures/*
python -m unittest discover -s tests -v
```

The evaluation uses the three 512×512 images in `data/`, the fixed key
`000102...0f`, and `w=2`. It reports plaintext and ciphertext statistics, fixed-IV
versus digest-bound IV differential tests, key sensitivity, noise robustness,
tamper detection, ablation, runtime, and 200 randomised invertibility trials.

A representative run (current source tree) gives ciphertext entropy `7.9993` bits per
channel, mean NPCR `99.6127%`, mean UACI `33.4613%`, 200/200 exact decryptions, and
50/50 tamper detections. Exact numbers are regenerated into `results/`; timings are
machine-dependent.

## Determinism and parameters

Every secret-dependent quantity is computed from `K || IV`:

| Quantity | Construction |
| --- | --- |
| walk angles and length | big-endian 64-bit integers from `SHA256(K || IV || tag)` |
| permutation | rejection-sampled Fisher–Yates from `SHAKE-256(seed)` |
| permutation seed | `K || IV || "perm" || P.astype(">f8").tobytes()` |
| DNA rules | bytes of `SHA256(K || IV || "r")`, mapped to `1..8` |
| key image | `SHAKE-256(K || IV || "kimg")`, reshaped to `(2**q, 2**q, 3)` |
| IV | `SHA256(plaintext)` unless an explicit IV is supplied |

The QRW convention is the one in the revised manuscript: coin
`[[cos θ, sin θ], [sin θ, -cos θ]]`, with coin `|0>` shifting to `x-1` and coin `|1>`
to `x+1` on a cycle. Serialising the distribution as big-endian doubles makes the
derived permutation bit-for-bit reproducible on IEEE-754 platforms.

## Repository layout

```text
src/qenc/        cipher, schedule, DNA, QRW, metrics, noise, I/O, CLI, evaluation
scripts/         evaluate.py, make_figures.py, make_tables.py
tests/           unittest suite (43 tests)
data/            Baboon, Peppers, Lena test images
results/         results.json, generated tables, generated figures
docs/            algorithm and implementation notes
```

## Security scope

The construction is a hybrid substitution–permutation cipher. The 128-bit key is the
only secret; the IV is public. Its security relies on the key derivation and the
pseudorandom mask rather than on a quantum advantage. The QRW is a deterministic
source of key-controlled bit material, and the classical simulation is not a circuit
implementation. See `docs/algorithm.md` for the explicit limitations and for the
non-injectivity proof of the legacy pipeline.

## Citation

If this implementation is useful, please cite the accompanying manuscript:

> T.-L. Ran, J.-Y. Yang, C.-G. Liao, *A Provably Invertible Quantum Image Encryption
> Scheme Based on NEQR Representation, Key-Dependent DNA Coding and Quantum-Random-Walk
> Key Streams*.

## License

MIT. See [LICENSE](LICENSE).
