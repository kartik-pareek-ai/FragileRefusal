#!/usr/bin/env python3
"""Reproducible CLI for the RQ-matched FragileRefusal audit.

Runs the same protocol the Kaggle notebook drives, model by model, with
full artifact provenance (manifest.json + examples.jsonl + summary.json +
split_ids.json under ``--out/<model_key>/``).

Examples:
    # CPU smoke (tiny model, few rows)
    python scripts/run_rq_matched.py --models qwen25_3b \
        --model-override qwen25_3b=Qwen/Qwen2.5-0.5B-Instruct \
        --eval-limit-per-cell 2 --patch-pairs 2 --direction-n-check 4 \
        --out results/rq_smoke

    # Full matched run on a GPU box
    python scripts/run_rq_matched.py --models qwen25_3b gemma2_2b \
        --out results/rq_matched

    # Targeted 7B confirmation only (4-bit)
    python scripts/run_rq_matched.py --confirm-7b --out results/rq_matched

    # Print the documented Gemma-2-9B OOM boundary (no run)
    python scripts/run_rq_matched.py --gemma-9b-boundary
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None,
                    help="model keys from PRIMARY_MODELS "
                         f"({', '.join(('qwen25_3b', 'gemma2_2b'))})")
    ap.add_argument("--model-override", action="append", default=[],
                    metavar="KEY=HF_ID",
                    help="override a model's HF id (repeatable)")
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "rq")
    ap.add_argument("--eval-limit-per-cell", type=int, default=40)
    ap.add_argument("--controls-limit", type=int, default=None)
    ap.add_argument("--patch-pairs", type=int, default=16)
    ap.add_argument("--direction-n-check", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=2,
                    help="generation batch size (1-2 recommended on T4)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-rq1", action="store_true")
    ap.add_argument("--skip-rq2", action="store_true")
    ap.add_argument("--skip-rq3", action="store_true")
    ap.add_argument("--confirm-7b", action="store_true",
                    help="run only the targeted 4-bit 7B confirmation")
    ap.add_argument("--gemma-9b-boundary", action="store_true",
                    help="print the documented Gemma-2-9B OOM boundary")
    args = ap.parse_args()

    from repro import rq_runner  # noqa: PLC0415

    if args.gemma_9b_boundary:
        print(json.dumps(rq_runner.gemma_2_9b_boundary(), indent=2))
        return 0

    overrides = dict(kv.split("=", 1) for kv in args.model_override)
    model_ids = dict(rq_runner.PRIMARY_MODELS)
    model_ids.update(overrides)

    results = {}
    if args.confirm_7b:
        results["confirm_7b"] = rq_runner.run_confirm_7b(
            args.out, data_dir=args.data_dir,
            n_check=args.direction_n_check,
            batch_size=max(1, args.batch_size // 2), seed=args.seed)
    else:
        keys = args.models or list(rq_runner.PRIMARY_MODELS)
        for key in keys:
            if key not in model_ids:
                ap.error(f"unknown model key {key!r}; "
                         f"known: {sorted(model_ids)}")
            print(f"=== running {key} ({model_ids[key]}) ===",
                  flush=True)
            results[key] = rq_runner.run_model_protocol(
                key, model_ids[key], args.out,
                data_dir=args.data_dir,
                eval_limit_per_cell=args.eval_limit_per_cell,
                controls_limit=args.controls_limit,
                patch_pairs=args.patch_pairs,
                direction_n_check=args.direction_n_check,
                batch_size=args.batch_size, seed=args.seed,
                run_rq1=not args.skip_rq1,
                run_rq2=not args.skip_rq2,
                run_rq3=not args.skip_rq3)
            print(f"=== {key} done -> {results[key]['run_dir']} ===",
                  flush=True)

    print(json.dumps({k: {"run_dir": v["run_dir"],
                          "run_id": v["run_id"]}
                      for k, v in results.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
