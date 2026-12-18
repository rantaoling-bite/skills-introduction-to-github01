"""Reference implementation of the corrected NEQR / DNA / QRW image cipher."""

from .cipher import EncryptionResult, IntegrityError, decrypt, encrypt
from .config import CipherConfig
from .dna import DNA_RULES, dna_byte_transform, pair_substitution
from .io import format_hex, image_digest, load_image, parse_hex, save_image
from .legacy import Counterexample, build_counterexample, legacy_encrypt
from .qrw import qrw_distribution
from .schedule import Schedule, derive_schedule, keyed_permutation

__version__ = "1.0.0"

__all__ = [
    "CipherConfig",
    "Counterexample",
    "DNA_RULES",
    "EncryptionResult",
    "IntegrityError",
    "Schedule",
    "build_counterexample",
    "decrypt",
    "derive_schedule",
    "dna_byte_transform",
    "encrypt",
    "format_hex",
    "image_digest",
    "keyed_permutation",
    "legacy_encrypt",
    "load_image",
    "pair_substitution",
    "parse_hex",
    "qrw_distribution",
    "save_image",
]
