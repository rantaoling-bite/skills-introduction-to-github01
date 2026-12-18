"""Command-line interface for encryption, decryption and the counterexample."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import __version__
from .cipher import IntegrityError, decrypt, encrypt
from .config import CipherConfig, validate_key
from .io import load_image, parse_hex, save_image
from .legacy import build_counterexample


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qenc",
        description="NEQR / DNA / quantum-random-walk colour-image cipher.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    encrypt_parser = subparsers.add_parser("encrypt", help="encrypt an RGB image")
    encrypt_parser.add_argument("input", help="plaintext image (PNG/TIFF)")
    encrypt_parser.add_argument("output", help="ciphertext image (use PNG)")
    encrypt_parser.add_argument("--key-hex", required=True, help="128-bit key in hex")
    encrypt_parser.add_argument("--iv-hex", help="fixed 256-bit IV (advanced use)")
    encrypt_parser.add_argument("--block-width", type=int, default=2, help="w in 2**w blocks")
    encrypt_parser.add_argument("--metadata", help="metadata JSON path")
    encrypt_parser.set_defaults(handler=_run_encrypt)

    decrypt_parser = subparsers.add_parser("decrypt", help="decrypt a ciphertext image")
    decrypt_parser.add_argument("input", help="ciphertext image")
    decrypt_parser.add_argument("output", help="recovered image")
    decrypt_parser.add_argument("--key-hex", required=True, help="128-bit key in hex")
    decrypt_parser.add_argument("--iv-hex", help="256-bit IV in hex")
    decrypt_parser.add_argument("--block-width", type=int, help="w in 2**w blocks")
    decrypt_parser.add_argument("--metadata", help="metadata JSON path")
    decrypt_parser.add_argument(
        "--no-verify",
        action="store_true",
        help="skip the plaintext digest check (for corrupted-ciphertext analysis)",
    )
    decrypt_parser.set_defaults(handler=_run_decrypt)

    demo_parser = subparsers.add_parser(
        "demo-noninvertibility",
        help="verify the 4x4 counterexample to the legacy pipeline",
    )
    demo_parser.set_defaults(handler=_run_demo)
    return parser


def _metadata_path(explicit: str | None, image_path: str) -> Path:
    return Path(explicit) if explicit else Path(image_path).with_suffix(".json")


def _run_encrypt(args: argparse.Namespace) -> int:
    key = validate_key(parse_hex(args.key_hex))
    iv = parse_hex(args.iv_hex) if args.iv_hex else None
    image = load_image(args.input)
    result = encrypt(image, key, iv=iv, config=CipherConfig(w=args.block_width))
    save_image(args.output, result.ciphertext)

    schedule = result.schedule
    metadata = {
        "format": "neqr-qrw-cipher/1",
        "q": image.shape[0].bit_length() - 1,
        "w": args.block_width,
        "iv": result.iv.hex(),
        "iv_source": "provided" if args.iv_hex else "plaintext-sha256",
        "theta": schedule.theta,
        "phi": schedule.phi,
        "lambda": schedule.lam,
        "steps": schedule.steps,
        "rules": list(schedule.rules),
        "key_bits": 128,
        "ciphertext_sha256": hashlib.sha256(result.ciphertext.tobytes()).hexdigest(),
    }
    path = _metadata_path(args.metadata, args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"ciphertext: {args.output}")
    print(f"iv:         {result.iv.hex()}")
    print(f"metadata:   {path}")
    return 0


def _read_metadata(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _run_decrypt(args: argparse.Namespace) -> int:
    key = validate_key(parse_hex(args.key_hex))
    ciphertext = load_image(args.input)
    metadata = _read_metadata(_metadata_path(args.metadata, args.input))

    iv_hex = args.iv_hex or (metadata or {}).get("iv")
    if not iv_hex:
        print("error: supply --iv-hex or a metadata file containing 'iv'", file=sys.stderr)
        return 2
    iv = parse_hex(iv_hex)

    block_width = args.block_width
    if block_width is None:
        block_width = int((metadata or {}).get("w", 2))
    q = ciphertext.shape[0].bit_length() - 1
    if metadata and "q" in metadata and int(metadata["q"]) != q:
        print("error: metadata q does not match the ciphertext dimensions", file=sys.stderr)
        return 2

    try:
        recovered = decrypt(
            ciphertext,
            key,
            iv,
            config=CipherConfig(w=block_width),
            verify=not args.no_verify,
        )
    except IntegrityError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    save_image(args.output, recovered)
    print(f"recovered: {args.output}")
    return 0


def _run_demo(_: argparse.Namespace) -> int:
    example = build_counterexample()
    print(f"distinct plaintexts: {example.distinct_plaintexts}")
    print(f"identical ciphertexts: {example.same_ciphertext}")
    print(f"free bits in the two-cycle: {example.free_bits}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ValueError, TypeError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


__all__ = ["main"]
