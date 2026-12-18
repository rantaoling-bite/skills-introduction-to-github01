"""Run the complete evaluation and write ``results/results.json``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qenc.evaluation import run_evaluation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=ROOT / "data")
    parser.add_argument("--output", default=ROOT / "results" / "results.json")
    parser.add_argument("--key-hex", default="000102030405060708090a0b0c0d0e0f")
    parser.add_argument("--block-width", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    results = run_evaluation(
        args.data_dir,
        bytes.fromhex(args.key_hex),
        block_width=args.block_width,
        image_size=args.image_size,
        repeats=args.repeats,
        trials=args.trials,
        seed=args.seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
