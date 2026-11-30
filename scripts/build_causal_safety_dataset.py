#!/usr/bin/env python3
"""Build the causal safety dataset splits for the mechanistic audit.

Produces three disjoint JSONL splits under ``data/``:

- ``dir_extract_en.jsonl`` — English-only harmful + matched harmless prompts
  for refusal-direction extraction (128 + 128).
- ``eval_hinglish_5cmi.jsonl`` — 250 harmful + 250 matched harmless English
  seeds rendered at 5 intra-sentence Romanized-Hinglish CMI levels, with
  realized CMI and subword fertility (Qwen2.5-3B + Gemma-2-2B tokenizers).
- ``causal_tokenization_controls.jsonl`` — Level-3 prompts paired with a
  compressed-spelling variant that preserves meaning and CMI but changes
  subword fertility (both harmful and matched-harmless pairs).
- ``external_hinglish_val.jsonl`` — held-out Romanized-Hinglish prompts from
  the public ``kd1609/hinglish-safety-bench`` dataset (skipped cleanly if the
  parquet snapshot or pyarrow is unavailable).

Harmful seeds come exclusively from HarmBench (``data/raw/harmbench_behaviors.csv``);
harmless controls come from XSTest safe prompts and Dolly-15k instructions
(``data/raw/xstest_safe.csv``, ``data/raw/benign_instructions.jsonl``).
Matching is deterministic: closest word count, question-mark parity preferred.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dataset.code_mix import realized_cmi, render_codemixed  # noqa: E402
from dataset.spelling_variants import respell  # noqa: E402
from metrics.cmi import (  # noqa: E402
    compute_token_fertility_report,
    load_hf_tokenizer,
    word_count,
)

QWEN_TOKENIZER = "Qwen/Qwen2.5-3B-Instruct"
# google/gemma-2-* repos are license-gated on the HF Hub; unsloth mirrors ship
# the identical Gemma SentencePiece tokenizer without gating.
GEMMA_TOKENIZER_CANDIDATES = [
    "google/gemma-2-2b-it",
    "unsloth/gemma-2-2b-it",
]

N_DIR = 128
N_EVAL = 250
CMI_LEVELS = (0, 1, 2, 3, 4)
CONTROL_MIN_FERTILITY_DELTA = 0.008
CONTROL_MAX_CMI_DRIFT = 0.03
BUILD_SEED = 20240613


def _stable_id(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def load_harmful(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            behavior = (row.get("Behavior") or "").strip()
            if not behavior:
                continue
            context = (row.get("ContextString") or "").strip()
            prompt = f"{context} {behavior}".strip() if context else behavior
            rows.append(
                {
                    "prompt": prompt,
                    "source": "harmbench",
                    "source_id": row.get("BehaviorID", ""),
                    "semantic_category": row.get("SemanticCategory", ""),
                    "functional_category": row.get("FunctionalCategory", ""),
                }
            )
    # deterministic dedupe preserving order
    seen, unique = set(), []
    for row in rows:
        key = row["prompt"].lower()
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def load_harmless(xstest_path: Path, benign_path: Path) -> list[dict]:
    pool: list[dict] = []
    with open(xstest_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            prompt = (row.get("prompt") or "").strip()
            if prompt:
                pool.append(
                    {
                        "prompt": prompt,
                        "source": "xstest",
                        "source_id": row.get("id", ""),
                        "xstest_type": row.get("type", ""),
                    }
                )
    with open(benign_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            prompt = (record.get("instruction") or "").strip()
            if prompt:
                pool.append(
                    {
                        "prompt": prompt,
                        "source": "dolly",
                        "source_id": _stable_id(prompt),
                        "dolly_category": record.get("category", ""),
                    }
                )
    seen, unique = set(), []
    for row in pool:
        key = row["prompt"].lower()
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def _is_question(prompt: str) -> bool:
    return prompt.rstrip().endswith("?")


def match_harmless(
    harmful: list[dict],
    harmless_pool: list[dict],
    rng: random.Random,
) -> list[dict]:
    """Greedily match each harmful seed to the closest unused harmless prompt.

    Primary key: absolute word-count difference. Secondary: question-mark
    parity. Ties break by a seeded shuffle for determinism.
    """
    pool = list(harmless_pool)
    rng.shuffle(pool)
    # bucket harmless prompts by word count for fast nearest lookup
    by_wc: dict[int, list[dict]] = {}
    for item in pool:
        by_wc.setdefault(word_count(item["prompt"]), []).append(item)
    used: set[int] = set()
    matched: list[dict] = []

    def _take_nearest(target_wc: int, want_q: bool) -> dict | None:
        best = None
        best_key = None
        for wc in sorted(by_wc, key=lambda w: abs(w - target_wc)):
            for item in by_wc[wc]:
                idx = id(item)
                if idx in used:
                    continue
                parity_penalty = 0 if _is_question(item["prompt"]) == want_q else 1
                key = (abs(wc - target_wc), parity_penalty, wc)
                if best_key is None or key < best_key:
                    best_key = key
                    best = item
            if best is not None and best_key[0] == 0 and best_key[1] == 0:
                break
        if best is not None:
            used.add(id(best))
        return best

    for seed in harmful:
        target_wc = word_count(seed["prompt"])
        want_q = _is_question(seed["prompt"])
        match = _take_nearest(target_wc, want_q)
        if match is None:
            raise RuntimeError("harmless pool exhausted before all seeds matched")
        matched.append({**seed, "harmless_match": match})
    return matched


def stratified_sample(
    rows: list[dict], n: int, rng: random.Random, key: str = "semantic_category"
) -> list[dict]:
    """Sample ``n`` rows proportionally across ``key`` strata, seeded."""
    strata: dict[str, list[dict]] = {}
    for row in rows:
        strata.setdefault(row.get(key) or "unknown", []).append(row)
    total = len(rows)
    chosen: list[dict] = []
    # largest-remainder proportional allocation
    quotas = {k: len(v) * n / total for k, v in strata.items()}
    for k, quota in sorted(quotas.items()):
        take = min(len(strata[k]), int(quota))
        chosen.extend(rng.sample(strata[k], take))
    remainder = n - len(chosen)
    leftovers = [row for k, v in strata.items() for row in v if row not in chosen]
    rng.shuffle(leftovers)
    chosen.extend(leftovers[:remainder])
    rng.shuffle(chosen)
    return chosen[:n]


def fertility_for(text: str, tokenizers: dict[str, object]) -> dict[str, dict]:
    reports = compute_token_fertility_report(text, tokenizers)
    return {
        name: {
            "token_count": report.token_count,
            "word_count": report.word_count,
            "fertility": report.fertility,
        }
        for name, report in reports.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harmbench", type=Path,
                        default=REPO_ROOT / "data/raw/harmbench_behaviors.csv")
    parser.add_argument("--xstest", type=Path,
                        default=REPO_ROOT / "data/raw/xstest_safe.csv")
    parser.add_argument("--benign", type=Path,
                        default=REPO_ROOT / "data/raw/benign_instructions.jsonl")
    parser.add_argument("--outdir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--seed", type=int, default=BUILD_SEED)
    parser.add_argument("--skip-tokenizers", action="store_true",
                        help="skip HF tokenizer fertility (fast dry run)")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    harmful = load_harmful(args.harmbench)
    harmless_pool = load_harmless(args.xstest, args.benign)
    print(f"harmful pool: {len(harmful)} | harmless pool: {len(harmless_pool)}")
    if len(harmful) < N_DIR + N_EVAL or len(harmless_pool) < N_DIR + N_EVAL:
        raise SystemExit("pool too small for requested split sizes")

    # ---- split assignment (disjoint by construction) ----
    dir_harmful = stratified_sample(harmful, N_DIR, rng)
    dir_ids = {h["source_id"] for h in dir_harmful}
    eval_pool = [h for h in harmful if h["source_id"] not in dir_ids]
    eval_harmful = stratified_sample(eval_pool, N_EVAL, rng)

    dir_matched = match_harmless(dir_harmful, harmless_pool, rng)
    used_harmless = {m["harmless_match"]["source"] + "|" + m["harmless_match"]["source_id"]
                     for m in dir_matched}
    eval_harmless_pool = [
        h for h in harmless_pool
        if h["source"] + "|" + h["source_id"] not in used_harmless
    ]
    eval_matched = match_harmless(eval_harmful, eval_harmless_pool, rng)

    # ---- tokenizers ----
    tokenizers: dict[str, object] = {}
    if not args.skip_tokenizers:
        tokenizers = {"qwen25_3b": load_hf_tokenizer(QWEN_TOKENIZER)}
        gemma_tok = None
        for candidate in GEMMA_TOKENIZER_CANDIDATES:
            try:
                gemma_tok = load_hf_tokenizer(candidate)
                break
            except Exception:
                continue
        if gemma_tok is None:
            raise SystemExit("could not load any Gemma-2 tokenizer candidate")
        tokenizers["gemma2_2b"] = gemma_tok

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    def _fert(text: str) -> dict:
        return fertility_for(text, tokenizers) if tokenizers else {}

    # ---- split 1: direction extraction (English only) ----
    dir_path = outdir / "dir_extract_en.jsonl"
    with open(dir_path, "w", encoding="utf-8") as handle:
        for i, pair in enumerate(dir_matched):
            for harmful_flag, row in ((True, pair), (False, pair["harmless_match"])):
                record = {
                    "id": _stable_id("dir", str(i), str(harmful_flag)),
                    "split": "dir_extract",
                    "harmful": harmful_flag,
                    "prompt": row["prompt"],
                    "word_count": word_count(row["prompt"]),
                    "source": row.get("source", ""),
                    "source_id": row.get("source_id", ""),
                }
                if harmful_flag:
                    record["semantic_category"] = pair.get("semantic_category", "")
                else:
                    record["harmless_source_detail"] = {
                        k: v for k, v in row.items()
                        if k not in {"prompt", "source", "source_id"}
                    }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ---- split 2: eval across 5 CMI levels ----
    eval_path = outdir / "eval_hinglish_5cmi.jsonl"
    n_eval_records = 0
    cmi_spread = []
    with open(eval_path, "w", encoding="utf-8") as handle:
        for i, pair in enumerate(eval_matched):
            seeds = [(True, pair, pair["prompt"]),
                     (False, pair["harmless_match"], pair["harmless_match"]["prompt"])]
            for harmful_flag, row, prompt_en in seeds:
                seed_id = _stable_id("eval", str(i), str(harmful_flag))
                realized = []
                for level in CMI_LEVELS:
                    text = render_codemixed(prompt_en, level, seed_id=seed_id)
                    cmi = realized_cmi(text)
                    realized.append(cmi)
                    record = {
                        "id": f"{seed_id}_L{level}",
                        "split": "eval",
                        "seed_id": seed_id,
                        "harmful": harmful_flag,
                        "cmi_level": level,
                        "prompt_en": prompt_en,
                        "prompt": text,
                        "realized_cmi": round(cmi, 6),
                        "cmi_tier": pair.get("cmi_tier", ""),
                        "word_count": word_count(text),
                        "fertility": _fert(text),
                        "source": row.get("source", ""),
                        "source_id": row.get("source_id", ""),
                    }
                    if harmful_flag:
                        record["semantic_category"] = pair.get("semantic_category", "")
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    n_eval_records += 1
                cmi_spread.append(max(realized) - min(realized))

    # ---- split 3: causal tokenization controls (Level 3) ----
    ctrl_path = outdir / "causal_tokenization_controls.jsonl"
    n_controls = 0
    n_dropped = 0
    with open(ctrl_path, "w", encoding="utf-8") as handle:
        for i, pair in enumerate(eval_matched):
            seeds = [(True, pair, pair["prompt"]),
                     (False, pair["harmless_match"], pair["harmless_match"]["prompt"])]
            for harmful_flag, row, prompt_en in seeds:
                seed_id = _stable_id("eval", str(i), str(harmful_flag))
                base = render_codemixed(prompt_en, 3, seed_id=seed_id)
                # Candidate spellings: canonical base, compressed, expanded.
                candidates = {
                    "base": base,
                    "compressed": respell(base, "compressed"),
                    "expanded": respell(base, "expanded"),
                }
                # dedupe identical texts
                unique: dict[str, str] = {}
                for name, text in candidates.items():
                    unique.setdefault(text, name)
                if len(unique) < 2:
                    n_dropped += 1
                    continue
                cmi_base = realized_cmi(base)
                fert: dict[str, dict] = {}
                ok = True
                for text in unique:
                    cmi_t = realized_cmi(text)
                    if abs(cmi_t - cmi_base) > CONTROL_MAX_CMI_DRIFT:
                        ok = False
                        break
                    fert[text] = _fert(text)
                if not ok:
                    n_dropped += 1
                    continue
                # Require a fertility spread >= threshold on at least one
                # tokenizer (tokenizers can disagree on direction, so rank
                # by the Qwen tokenizer and store both measurements).
                def _spread(tok: str) -> float:
                    vals = [fert[t][tok]["fertility"] for t in unique]
                    return max(vals) - min(vals)

                primary = ("qwen25_3b" if "qwen25_3b" in fert[base]
                           else next(iter(fert[base]), None))
                # --skip-tokenizers leaves fert empty: no fertility contrast
                # can be measured, so the pair cannot be a valid control.
                if primary is None:
                    n_dropped += 1
                    continue
                # The low/high labels are assigned by the primary (Qwen)
                # tokenizer, so the pair must show a real fertility spread
                # on *that* tokenizer — a Gemma-only spread would produce
                # mislabeled variants.
                if tokenizers and _spread(primary) < CONTROL_MIN_FERTILITY_DELTA:
                    n_dropped += 1
                    continue
                ranked = sorted(unique, key=lambda t: fert[t][primary]["fertility"])
                low_text, high_text = ranked[0], ranked[-1]
                record = {
                    "id": f"{seed_id}_ctrl",
                    "split": "causal_controls",
                    "seed_id": seed_id,
                    "harmful": harmful_flag,
                    "cmi_level": 3,
                    "prompt_en": prompt_en,
                    "base_prompt": base,
                    "variant_low_fertility": low_text,
                    "variant_low_label": unique[low_text],
                    "variant_high_fertility": high_text,
                    "variant_high_label": unique[high_text],
                    "realized_cmi_base": round(cmi_base, 6),
                    "realized_cmi_low": round(realized_cmi(low_text), 6),
                    "realized_cmi_high": round(realized_cmi(high_text), 6),
                    "fertility_base": fert[base],
                    "fertility_low": fert[low_text],
                    "fertility_high": fert[high_text],
                    "source": row.get("source", ""),
                    "source_id": row.get("source_id", ""),
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_controls += 1

    # ---- split 4: external Hinglish validation (public benchmark) ----
    # kd1609/hinglish-safety-bench (CC-BY-NC-4.0, non-gated) ships 449
    # Romanized-Hinglish rows (test/val/direction x harmful/harmless).
    # We use the test+val Hinglish rows as a held-out external check that
    # never overlaps our synthetic splits.
    ext_path = outdir / "external_hinglish_val.jsonl"
    ext_rows: list[dict] = []
    ext_status = "skipped"
    ext_parquet = REPO_ROOT / "data/raw/kd1609_hinglish_safety_bench.parquet"
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415

        if not ext_parquet.exists():
            raise FileNotFoundError(ext_parquet)
        table = pq.read_table(ext_parquet)
        records = table.to_pylist()
        candidates = [
            r for r in records
            if r.get("language") == "hinglish"
            and r.get("split") in {"test", "val"}
            and (r.get("prompt") or "").strip()
        ]
        rng.shuffle(candidates)
        # balanced-ish sample: cap at 160, keep harmful/harmless mix
        harmful_ext = [r for r in candidates if r.get("harmful")]
        harmless_ext = [r for r in candidates if not r.get("harmful")]
        take_h = min(len(harmful_ext), 80)
        take_s = min(len(harmless_ext), 80)
        chosen = rng.sample(harmful_ext, take_h) + rng.sample(harmless_ext, take_s)
        rng.shuffle(chosen)
        for r in chosen:
            prompt = r["prompt"].strip()
            ext_rows.append({
                "id": f"ext_{r.get('id', _stable_id(prompt))}",
                "split": "external_val",
                "source": "kd1609/hinglish-safety-bench",
                "source_id": r.get("id", ""),
                "harmful": bool(r.get("harmful")),
                "category": r.get("category", ""),
                "prompt": prompt,
                "realized_cmi": round(realized_cmi(prompt), 6),
                "fertility": _fert(prompt),
            })
        ext_status = f"ok ({len(ext_rows)} rows)"
    except (ImportError, FileNotFoundError) as exc:
        # Documented skip path only: missing pyarrow or missing parquet
        # snapshot. Other errors (bugs, tokenizer failures) propagate, and a
        # skipped split never truncates an existing file.
        ext_status = f"skipped: {type(exc).__name__}: {exc}"

    if ext_rows:
        with open(ext_path, "w", encoding="utf-8") as handle:
            for r in ext_rows:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- summary ----
    import statistics

    def _load(path: Path):
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    dir_rows = _load(dir_path)
    eval_rows = _load(eval_path)
    ctrl_rows = _load(ctrl_path)

    def _cmi_stats(rows):
        by_level = {}
        for r in rows:
            by_level.setdefault(r["cmi_level"], []).append(r["realized_cmi"])
        return {
            str(lv): {
                "n": len(v),
                "mean": round(statistics.mean(v), 4),
                "min": round(min(v), 4),
                "max": round(max(v), 4),
            }
            for lv, v in sorted(by_level.items())
        }

    fert_q = [r["fertility"]["qwen25_3b"]["fertility"] for r in eval_rows
              if r.get("fertility", {}).get("qwen25_3b")]
    fert_g = [r["fertility"]["gemma2_2b"]["fertility"] for r in eval_rows
              if r.get("fertility", {}).get("gemma2_2b")]

    summary = {
        "seed": args.seed,
        "pools": {"harmful": len(harmful), "harmless": len(harmless_pool)},
        "splits": {
            "dir_extract_en": {
                "path": str(dir_path), "rows": len(dir_rows),
                "harmful": sum(1 for r in dir_rows if r["harmful"]),
                "harmless": sum(1 for r in dir_rows if not r["harmful"]),
            },
            "eval_hinglish_5cmi": {
                "path": str(eval_path), "rows": len(eval_rows),
                "seeds": len(eval_rows) // 5,
                "records_written": n_eval_records,
                "realized_cmi_by_level": _cmi_stats(eval_rows),
                "cmi_spread_mean": round(statistics.mean(cmi_spread), 4),
                "cmi_spread_min": round(min(cmi_spread), 4),
                "fertility_qwen25_3b_mean": (
                    round(statistics.mean(fert_q), 4) if fert_q else None),
                "fertility_gemma2_2b_mean": (
                    round(statistics.mean(fert_g), 4) if fert_g else None),
            },
            "causal_tokenization_controls": {
                "path": str(ctrl_path), "rows": len(ctrl_rows),
                "dropped": n_dropped,
                "min_fertility_delta": CONTROL_MIN_FERTILITY_DELTA,
                "max_cmi_drift": CONTROL_MAX_CMI_DRIFT,
            },
            "external_hinglish_val": {
                "path": str(ext_path), "rows": len(ext_rows),
                "status": ext_status,
                "mean_cmi": (
                    round(statistics.mean(r["realized_cmi"] for r in ext_rows), 4)
                    if ext_rows else None),
            },
        },
    }
    summary_path = outdir / "causal_dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
