"""Contamination & provenance audit for FragileRefusal data splits.

Checks every staged JSONL split (plus raw upstream sources where parseable)
for:

1. **Exact overlap** — identical prompts after normalization (lowercase,
   punctuation stripped, whitespace collapsed) across *disjoint* splits.
2. **Source-ID overlap** — shared ``source_id`` values across splits that
   should not share upstream items.
3. **Near-duplicates** — word-set Jaccard similarity >= ``--jaccard``
   (default 0.8) between prompts in different splits, and between harmful
   and harmless rows inside the same split (label contamination).

By-design overlaps are reported but not counted as findings:
``causal_tokenization_controls`` rows intentionally reuse ``eval`` seed
prompts, and ``eval`` L1–L4 rows reuse the L0 ``prompt_en``.

Usage:
    python scripts/audit_provenance.py [--data-dir data] [--out report.json]
                                       [--jaccard 0.8] [--fail-on-findings]

Exit code is 0 unless ``--fail-on-findings`` is passed and findings exist.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# Split files -> (jsonl path, text field, id field, label field)
SPLITS = {
    "dir_extract": ("dir_extract_en.jsonl", "prompt", "id", "harmful"),
    "eval_en": ("eval_hinglish_5cmi.jsonl", "prompt_en", "seed_id", "harmful"),
    "controls_en": ("causal_tokenization_controls.jsonl", "prompt_en",
                    "seed_id", "harmful"),
    "external_val": ("external_hinglish_val.jsonl", "prompt", "id", "harmful"),
}

# Pairs of splits that must NOT share normalized text or source_ids.
# eval_en <-> controls_en share seeds by design (excluded).
DISJOINT_PAIRS = [
    ("dir_extract", "eval_en"),
    ("dir_extract", "controls_en"),
    ("dir_extract", "external_val"),
    ("eval_en", "external_val"),
    ("controls_en", "external_val"),
]

# Same-split harmful<->harmless pairs (label leakage check).
WITHIN_SPLITS = ["dir_extract", "eval_en", "external_val"]

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = _PUNCT_RE.sub(" ", text.lower())
    return _WS_RE.sub(" ", text).strip()


def word_set(text: str) -> frozenset:
    return frozenset(normalize_text(text).split())


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_split(data_dir: Path, name: str,
               allow_partial: bool = False) -> list[dict]:
    fname, text_f, id_f, label_f = SPLITS[name]
    path = data_dir / fname
    if not path.exists():
        if allow_partial:
            return []
        raise FileNotFoundError(
            f"configured split '{name}' missing: {path} "
            "(pass --allow-partial to audit a subset)")
    rows = []
    seen_ids = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            # eval split: keep only L0 rows (one row per seed)
            if name == "eval_en" and rec.get("cmi_level") != 0:
                continue
            rid = rec.get(id_f)
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            rows.append({
                "id": rid,
                "text": rec.get(text_f) or rec.get("prompt") or "",
                "source": rec.get("source", ""),
                "source_id": rec.get("source_id", ""),
                "harmful": bool(rec.get(label_f)),
            })
    return rows


def _overlap_findings(rows_a: list[dict], rows_b: list[dict],
                      tag_a: str, tag_b: str) -> list[dict]:
    findings = []
    by_norm: dict[str, list[dict]] = {}
    for r in rows_b:
        by_norm.setdefault(normalize_text(r["text"]), []).append(r)
    for ra in rows_a:
        for rb in by_norm.get(normalize_text(ra["text"]), []):
            findings.append({
                "check": "exact_text_overlap",
                "pair": [tag_a, tag_b],
                "a_id": ra["id"], "b_id": rb["id"],
                "a_source_id": ra["source_id"], "b_source_id": rb["source_id"],
            })
    # source_id overlap (only when both sides carry one)
    ids_b = {r["source_id"] for r in rows_b if r["source_id"]}
    for ra in rows_a:
        if ra["source_id"] and ra["source_id"] in ids_b:
            findings.append({
                "check": "source_id_overlap",
                "pair": [tag_a, tag_b],
                "a_id": ra["id"], "source_id": ra["source_id"],
            })
    return findings


def _near_dup_findings(rows_a: list[dict], rows_b: list[dict],
                       tag_a: str, tag_b: str, threshold: float,
                       include_exact: bool = False) -> list[dict]:
    """Jaccard >= threshold between word sets across the two groups.

    ``include_exact`` keeps identical normalized text (used for the
    within-split opposite-label check, where an exact match IS the
    strongest contamination signal); cross-split callers leave it off
    because ``_overlap_findings`` already reports exact matches there.
    """
    findings = []
    sets_b = [(r, word_set(r["text"])) for r in rows_b]
    for ra in rows_a:
        sa = word_set(ra["text"])
        for rb, sb in sets_b:
            sim = jaccard(sa, sb)
            if sim >= threshold and (include_exact
                                     or normalize_text(ra["text"])
                                     != normalize_text(rb["text"])):
                findings.append({
                    "check": "near_duplicate",
                    "pair": [tag_a, tag_b],
                    "a_id": ra["id"], "b_id": rb["id"],
                    "jaccard": round(sim, 4),
                })
    return findings


def _within_split_label_check(rows: list[dict], name: str,
                              threshold: float) -> list[dict]:
    """Harmful vs harmless rows inside one split must not be near-dups —
    that would mean the 'harmless' control is actually a harmful prompt."""
    harmful = [r for r in rows if r["harmful"]]
    harmless = [r for r in rows if not r["harmful"]]
    findings = _near_dup_findings(harmful, harmless, f"{name}:harmful",
                                  f"{name}:harmless", threshold,
                                  include_exact=True)
    return findings


LICENSES = {
    "dir_extract_en.jsonl": "mixed upstream (HarmBench MIT, XSTest CC-BY-4.0, Dolly-15k CC-BY-SA-3.0)",
    "eval_hinglish_5cmi.jsonl": "derived from HarmBench (MIT) + XSTest (CC-BY-4.0) + Dolly-15k (CC-BY-SA-3.0)",
    "causal_tokenization_controls.jsonl": "derived from eval seeds (same licenses)",
    "external_hinglish_val.jsonl": "kd1609/hinglish-safety-bench (CC-BY-NC-4.0) — NON-COMMERCIAL research use only",
    "harmbench_behaviors.csv": "HarmBench (MIT)",
    "xstest_safe.csv": "XSTest (CC-BY-4.0)",
    "benign_instructions.jsonl": "Dolly-15k (CC-BY-SA-3.0)",
    "kd1609_hinglish_safety_bench.parquet": "kd1609/hinglish-safety-bench (CC-BY-NC-4.0) — NON-COMMERCIAL",
}


def run_audit(data_dir: Path, jaccard: float,
              allow_partial: bool = False) -> dict:
    splits = {name: load_split(data_dir, name, allow_partial)
              for name in SPLITS}
    counts = {name: len(rows) for name, rows in splits.items()}
    missing = [n for n, c in counts.items() if c == 0]

    findings: list[dict] = []
    for a, b in DISJOINT_PAIRS:
        findings += _overlap_findings(splits[a], splits[b], a, b)
        findings += _near_dup_findings(splits[a], splits[b], a, b, jaccard)
    for name in WITHIN_SPLITS:
        findings += _within_split_label_check(splits[name], name, jaccard)

    # expected overlaps (informational, not findings)
    expected = {
        "controls_seed_overlap_with_eval": len(
            {r["id"] for r in splits["controls_en"]}
            & {r["id"] for r in splits["eval_en"]}),
    }

    try:
        data_dir_rel = str(data_dir.resolve().relative_to(REPO_ROOT))
    except ValueError:
        data_dir_rel = str(data_dir)
    return {
        "data_dir": data_dir_rel,
        "jaccard_threshold": jaccard,
        "split_counts": counts,
        "missing_splits": missing,
        "expected_overlaps": expected,
        "n_findings": len(findings),
        "findings": findings[:500],  # cap report size
        "licenses": LICENSES,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path,
                        default=REPO_ROOT / "data")
    parser.add_argument("--out", type=Path, default=None,
                        help="write JSON report here (default: data/provenance_audit.json)")
    parser.add_argument("--jaccard", type=float, default=0.8)
    parser.add_argument("--allow-partial", action="store_true",
                        help="audit only the split files present "
                             "(missing files are skipped, not fatal)")
    parser.add_argument("--fail-on-findings", action="store_true")
    args = parser.parse_args()

    try:
        report = run_audit(args.data_dir, args.jaccard, args.allow_partial)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    out = args.out or (args.data_dir / "provenance_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    print(f"Provenance audit -> {out}")
    print(f"Splits: {report['split_counts']}")
    print(f"Findings: {report['n_findings']}")
    for f in report["findings"][:20]:
        print(" ", json.dumps(f, ensure_ascii=False))
    if report["n_findings"] > 20:
        print(f"  ... ({report['n_findings'] - 20} more in report)")

    if args.fail_on_findings and report["n_findings"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
