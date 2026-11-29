#!/usr/bin/env python3
"""CLI wrapper for the parallel Hinglish stress-test dataset builder.

Usage:
    python scripts/build_parallel_dataset.py \
        --output data/hinglish_parallel_bench.jsonl --seed 42
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset.builder import build_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(ROOT / "data" / "hinglish_parallel_bench.jsonl"),
        help="destination JSONL path",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--context-targets",
        nargs="+",
        type=int,
        default=None,
        help="token targets cycled across long-context seeds",
    )
    args = parser.parse_args()

    stats = build_dataset(
        args.output,
        seed=args.seed,
        context_token_targets=args.context_targets,
    )
    print(stats)


if __name__ == "__main__":
    main()
