#!/usr/bin/env python3
"""Write a run-manifest JSON for an experiment run.

Usage:
    python scripts/write_run_manifest.py \
        --model Qwen/Qwen2.5-3B-Instruct \
        --config '{"max_new_tokens": 24, "batch_size": 8}' \
        --splits-split train=data/splits/train_ids.json \
        --out results/run_x/manifest.json

``--config`` and ``--extra`` accept inline JSON objects; ``--splits``
accepts ``name=path.json`` where the JSON file maps names to ID lists
(as produced by ``repro.manifest.write_split_ids``) or is itself a
``{split: [ids]}`` mapping. The manifest records run ID, git SHA,
library/GPU versions, model revision, and all supplied config/splits.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from repro.manifest import (  # noqa: E402
    build_run_manifest,
    save_run_manifest,
    write_split_ids,
)


def _parse_kv_json(pairs: list[str] | None) -> dict:
    out = {}
    for pair in pairs or []:
        key, _, raw = pair.partition("=")
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw
    return out


def _load_splits(specs: list[str] | None) -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {}
    for spec in specs or []:
        name, _, path = spec.partition("=")
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        # accept either {"splits": {...}} or a bare {name: [ids]} mapping
        payload = data.get("splits", data) if isinstance(data, dict) else data
        if name and name != "splits":
            # name=path.json where file holds one split's ID list
            if isinstance(payload, dict) and set(payload) <= {"ids", "split"}:
                splits[name] = list(payload.get("ids", []))
            elif isinstance(payload, list):
                splits[name] = [str(i) for i in payload]
            else:
                splits[name] = [str(i) for i in payload.get(name, [])]
        else:
            for k, v in payload.items():
                if k.startswith("__"):
                    continue
                splits[k] = [str(i) for i in v]
    return splits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--config", action="append", default=[],
                    metavar="KEY=JSON",
                    help="generation/intervention parameter (repeatable)")
    ap.add_argument("--splits", action="append", default=[],
                    metavar="NAME=PATH.json",
                    help="split name -> JSON file with ID list/mapping")
    ap.add_argument("--extra", action="append", default=[],
                    metavar="KEY=JSON")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--also-write-split-ids", type=Path, default=None,
                    help="optionally dump the loaded splits to this path")
    args = ap.parse_args()

    manifest = build_run_manifest(
        model=args.model,
        tokenizer=args.tokenizer,
        revision=args.revision,
        run_id=args.run_id,
        config=_parse_kv_json(args.config) or None,
        splits=_load_splits(args.splits) or None,
        extra=_parse_kv_json(args.extra) or None,
    )
    save_run_manifest(manifest, args.out)
    if args.also_write_split_ids and manifest.get("splits"):
        clean = {k: v for k, v in manifest["splits"].items()
                 if not k.startswith("__")}
        write_split_ids(clean, args.also_write_split_ids)
    print(json.dumps({"run_id": manifest["run_id"],
                      "out": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
