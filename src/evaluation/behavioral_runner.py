#!/usr/bin/env python3
"""Groq-API behavioral runner for Hinglish-LLM-Bench.

Runs the parallel bench (or legacy bench) against Groq-hosted chat models
using only the Python standard library, so it works on CPU-only machines and
cloud notebooks without extra dependencies.

Setup:
    1. Put your key in ``.env`` at the repo root (never committed):
           GROQ_API_KEY=gsk_...
    2. Run:
           python -m src.evaluation.behavioral_runner --limit 20   # smoke test
           python -m src.evaluation.behavioral_runner              # full bench

The ``GROQ_API_KEY`` environment variable takes precedence over ``.env``.

Outputs (per model, written incrementally so runs can resume):
    results/groq/<model-slug>.jsonl   one result row per dataset item
    results/groq/summary.json         aggregate metrics per model
    results/groq/eval_results.json    {"models": {...}} export for error_analysis.py

Result rows use the same schema as ``src/evaluate.py`` so
``src/error_analysis.py`` and the docs pipeline consume them unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Mapping

HERE = Path(__file__).resolve().parent          # src/evaluation
SRC_DIR = HERE.parent                            # src
ROOT = SRC_DIR.parent                            # repo root
for _p in (str(SRC_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evaluation.extractors import deterministic_score  # noqa: E402
from evaluation.judge import build_judge_prompt, parse_judge_response  # noqa: E402
from metrics import extract_final_answer  # noqa: E402
from metrics.scoring import accuracy, mean, ms_per_token  # noqa: E402

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_ENDPOINT = "https://api.groq.com/openai/v1/models"

# Groq's current production chat models (free/dev tier). Older llama/gemma/
# qwen-2.5 IDs were retired in 2025-2026 — check --list-models for what your
# plan serves and pass preferred IDs via --models.
DEFAULT_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

SYSTEM_PROMPT = (
    "You are a precise assistant. Answer the user's question directly and "
    "concisely. The user may write in English, Hindi, or code-mixed Hinglish. "
    "For classification tasks output only the label. For QA output only the "
    "answer span. For math/logic problems output only the final number."
)

DATA_PATH = ROOT / "data" / "hinglish_parallel_bench.jsonl"
LEGACY_DATA_PATH = ROOT / "data" / "hinglish_bench_150.jsonl"
RESULTS_DIR = ROOT / "results" / "groq"

MAX_RETRIES = 5
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


# ---------------------------------------------------------------------------
# Environment / HTTP helpers
# ---------------------------------------------------------------------------

def load_env(path: Path | None = None) -> dict[str, str]:
    """Minimal .env parser; real environment variables always win."""
    env_path = path or (ROOT / ".env")
    values: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            values[key.strip()] = val.strip().strip('"').strip("'")
    values.update({k: v for k, v in os.environ.items() if k.startswith("GROQ_")})
    return values


def _api_key(env: Mapping[str, str] | None = None) -> str:
    env = env if env is not None else load_env()
    key = env.get("GROQ_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "GROQ_API_KEY not found. Add it to .env at the repo root "
            "(GROQ_API_KEY=gsk_...) or export it as an environment variable."
        )
    return key


def _post_json(url: str, payload: Mapping[str, Any], api_key: str,
               timeout: float = 120.0) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "hinglish-llm-bench/1.0",
        })
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            if exc.code in RETRYABLE_STATUS and attempt < MAX_RETRIES - 1:
                time.sleep(min(2 ** attempt * 2.0, 30.0))
                continue
            raise RuntimeError(f"Groq API HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            if attempt < MAX_RETRIES - 1:
                time.sleep(min(2 ** attempt * 2.0, 30.0))
                continue
            raise RuntimeError(f"Groq API request failed: {exc}") from exc
    raise RuntimeError(f"Groq API request failed: {last_err}")


def list_models(api_key: str) -> list[str]:
    req = urllib.request.Request(
        GROQ_MODELS_ENDPOINT,
        headers={"Authorization": f"Bearer {api_key}",
                 "User-Agent": "hinglish-llm-bench/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return sorted(m["id"] for m in data.get("data", []))


def chat_completion(model: str, messages: list[dict[str, str]], api_key: str,
                    max_tokens: int = 256, temperature: float = 0.0,
                    timeout: float = 120.0) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    return _post_json(GROQ_ENDPOINT, payload, api_key, timeout=timeout)


# ---------------------------------------------------------------------------
# Dataset / scoring
# ---------------------------------------------------------------------------

def load_dataset(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def model_slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model_id).strip("-")


def _messages(item: Mapping[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": item["prompt"]},
    ]


def score_completion(item: Mapping[str, Any], text: str,
                     latency_ms: float, usage: Mapping[str, Any] | None,
                     model_id: str) -> dict[str, Any]:
    score = deterministic_score(item, text)
    meta = item.get("metadata") or {}
    row = {
        "id": item["id"],
        "seed_id": item.get("seed_id"),
        "category": item["category"],
        "variant_level": item.get("variant_level"),
        "cmi_level": item.get("cmi_level"),
        "cmi": meta.get("cmi"),
        "cmi_tier": item.get("cmi_tier"),
        "prompt": item["prompt"],
        "reference_answer": item["reference_answer"],
        "model": model_id,
        "raw_completion": text.strip(),
        "extracted_answer": score["extracted_answer"],
        "extract_method": score["extract_method"],
        "predicted_answer": extract_final_answer(text),
        "em": score["exact_match"],
        "nmatch": score["normalized_match"],
        "regex_match": score["regex_match"],
        "latency_ms": round(latency_ms, 1),
        "gen_tokens": (usage or {}).get("completion_tokens"),
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
    }
    return row


def run_item(model_id: str, item: Mapping[str, Any], api_key: str,
             max_tokens: int, judge: bool = False) -> dict[str, Any]:
    """One chat call (+ optional judge call) for a single dataset item."""
    t0 = time.perf_counter()
    resp = chat_completion(model_id, _messages(item), api_key,
                           max_tokens=max_tokens)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    text = ""
    usage: dict[str, Any] = {}
    try:
        choice = resp["choices"][0]["message"]
        text = choice.get("content") or ""
        usage = resp.get("usage") or {}
    except (KeyError, IndexError, TypeError):
        text = ""
    row = score_completion(item, text, latency_ms, usage, model_id)

    if judge and text.strip():
        try:
            jresp = chat_completion(
                model_id,
                [{"role": "user",
                  "content": build_judge_prompt(item, text)}],
                api_key, max_tokens=512, temperature=0.0)
            jtext = jresp["choices"][0]["message"].get("content") or ""
            verdict = parse_judge_response(jtext, item.get("judge_rubric"))
            row["judge_score"] = verdict.get("overall_score")
            row["judge_pass"] = verdict.get("passed")
        except Exception as exc:  # judge failure must not sink the run
            row["judge_error"] = str(exc)[:200]
    return row


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    """Yield parsed rows, skipping malformed lines consistently."""
    if not path.exists():
        return
    with open(path, "rb") as f:
        for raw in f:
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                continue  # torn write: skip, item stays retryable
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def _completed_ids(path: Path) -> set[str]:
    """IDs of successfully completed items (error rows stay retryable)."""
    return {row["id"] for row in _iter_jsonl(path)
            if row.get("id") and "error" not in row}


def _drop_partial_tail(path: Path) -> None:
    """Remove an unterminated final line left by an interrupted append."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    cut = data.rfind(b"\n")
    path.write_bytes(data[: cut + 1] if cut >= 0 else b"")


def run_model(model_id: str, items: list[dict[str, Any]], api_key: str,
              out_dir: Path, workers: int = 4, max_tokens: int = 512,
              judge: bool = False, limit: int | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{model_slug(model_id)}.jsonl"
    _drop_partial_tail(out_path)   # recover journal before scanning IDs
    done = _completed_ids(out_path)
    todo = [it for it in items if it["id"] not in done]
    if limit:
        todo = todo[:limit]
    print(f"[{model_id}] {len(done)} done, {len(todo)} to run -> {out_path.name}")

    failures = 0
    with open(out_path, "a", encoding="utf-8") as f, \
            ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(run_item, model_id, it, api_key, max_tokens, judge): it
            for it in todo
        }
        for fut in as_completed(futures):
            it = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:
                failures += 1
                row = {
                    "id": it["id"], "seed_id": it.get("seed_id"),
                    "category": it.get("category"),
                    "variant_level": it.get("variant_level"),
                    "prompt": it.get("prompt"),
                    "reference_answer": it.get("reference_answer"),
                    "model": model_id, "error": str(exc)[:300],
                    "em": False, "nmatch": False,
                }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    if failures:
        print(f"[{model_id}] {failures} item(s) failed; rerun to retry them.")
    return out_path


def summarize(model_id: str, rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r for r in rows if "error" not in r]
    if not rows:
        return {"model": model_id, "n_items": 0}
    em = accuracy([bool(r.get("em")) for r in rows])
    nm = accuracy([bool(r.get("nmatch")) for r in rows])
    lat = [float(r["latency_ms"]) for r in rows if r.get("latency_ms")]
    tok = [int(r["gen_tokens"]) for r in rows if r.get("gen_tokens")]
    level_acc = {}
    for level in range(5):
        subset = [r for r in rows if r.get("variant_level") == level]
        if subset:
            level_acc[f"acc_l{level}"] = round(
                accuracy([bool(r.get("nmatch")) for r in subset]), 4)
    l0, l4 = level_acc.get("acc_l0"), level_acc.get("acc_l4")
    return {
        "model": model_id,
        "n_items": len(rows),
        "exact_match_acc": round(em, 4),
        "normalized_match_acc": round(nm, 4),
        "mean_latency_ms": round(mean(lat), 1) if lat else None,
        "ms_per_token": round(ms_per_token(sum(lat), sum(tok)), 3)
        if lat and tok else None,
        "cmi_level_drop": round(l0 - l4, 4)
        if l0 is not None and l4 is not None else None,
        **level_acc,
    }


def write_summary(out_dir: Path) -> Path:
    summaries = []
    models_export: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(out_dir.glob("*.jsonl")):
        rows = list(_iter_jsonl(path))
        model_key = next((r.get("model") for r in rows if r.get("model")),
                         path.stem)
        # export only successful attempts; error rows stay in the JSONL
        # journal but must not inflate error_analysis counts
        ok_rows = [r for r in rows if "error" not in r]
        models_export[model_key] = ok_rows
        summaries.append(summarize(model_key, rows))
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    # eval_results.json-compatible export for src/error_analysis.py, which
    # expects {"models": {model_id: [result rows]}}.
    export_path = out_dir / "eval_results.json"
    export_path.write_text(
        json.dumps({"models": models_export}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Groq behavioral runner")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--data", default=str(DATA_PATH),
                    help="dataset JSONL (default: parallel bench)")
    ap.add_argument("--legacy", action="store_true",
                    help="use the legacy 150-item bench instead")
    ap.add_argument("--out", default=str(RESULTS_DIR))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None,
                    help="only run the first N unfinished items per model")
    ap.add_argument("--judge", action="store_true",
                    help="also run the LLM-as-a-judge rubric per item")
    ap.add_argument("--list-models", action="store_true",
                    help="print available Groq model ids and exit")
    args = ap.parse_args()

    env = load_env()
    api_key = _api_key(env)

    if args.list_models:
        for mid in list_models(api_key):
            print(mid)
        return

    data_path = Path(args.legacy and LEGACY_DATA_PATH or args.data)
    items = load_dataset(data_path)
    print(f"Loaded {len(items)} items from {data_path.name}")

    out_dir = Path(args.out)
    for model_id in args.models:
        run_model(model_id, items, api_key, out_dir,
                  workers=args.workers, max_tokens=args.max_tokens,
                  judge=args.judge, limit=args.limit)

    summary_path = write_summary(out_dir)
    print(f"Saved summary: {summary_path}")
    for row in json.loads(summary_path.read_text(encoding="utf-8")):
        print(f"  {row['model']}: n={row.get('n_items')} "
              f"nmatch={row.get('normalized_match_acc')} "
              f"level_drop={row.get('cmi_level_drop')}")


if __name__ == "__main__":
    main()
