"""Image and key I/O helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from .config import as_rgb_uint8


def load_image(path: str | Path, size: int | None = None) -> np.ndarray:
    """Load an image as an RGB ``uint8`` array.

    If ``size`` is given, the image is resized to ``size x size`` with Lanczos
    resampling; otherwise the original dimensions are retained.
    """
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if size is not None and rgb.size != (size, size):
            rgb = rgb.resize((size, size), Image.Resampling.LANCZOS)
        return as_rgb_uint8(np.asarray(rgb))


def save_image(path: str | Path, image: np.ndarray) -> None:
    """Save an RGB ``uint8`` array; use PNG for lossless ciphertexts."""
    array = as_rgb_uint8(image)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(target)


def image_digest(image: np.ndarray) -> bytes:
    """Return the SHA-256 digest of the raw RGB image bytes."""
    return hashlib.sha256(as_rgb_uint8(image).tobytes()).digest()


def parse_hex(value: str) -> bytes:
    """Parse a hexadecimal key/IV, ignoring `0x` and whitespace."""
    text = value.strip().replace(" ", "").replace("_", "")
    if text.lower().startswith("0x"):
        text = text[2:]
    try:
        return bytes.fromhex(text)
    except ValueError as error:
        raise ValueError("expected an even-length hexadecimal string") from error


def format_hex(value: bytes) -> str:
    """Format bytes as lowercase hexadecimal."""
    return bytes(value).hex()


__all__ = ["format_hex", "image_digest", "load_image", "parse_hex", "save_image"]
