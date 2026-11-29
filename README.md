# Hinglish-LLM-Bench

**Evaluating Small Language Models on Code-Mixed Hinglish Reasoning & Instruction Following**

[![Dataset](https://img.shields.io/badge/dataset-150%20items-blue)]()
[![Models](https://img.shields.io/badge/models-SmollM2--1.7B%20%7C%20Qwen2.5--1.5B-green)]()
[![License](https://img.shields.io/badge/license-MIT-lightgrey)]()

---

## Abstract

Code-mixed language — particularly Romanized Hinglish, the informal blend of
Hindi and English written in Latin script — remains a blind spot for
instruction-tuned small language models. We introduce **Hinglish-LLM-Bench**,
a 150-item evaluation suite spanning three task families (multi-step
arithmetic/logical reasoning, reading comprehension, and intent/sarcasm
classification) crossed with three Code-Mixing Index (CMI) tiers of increasing
Hindi density. Each item ships with a gold answer, human-readable reasoning
steps, and linguistic metadata. We evaluate `SmolLM2-1.7B-Instruct` and
`Qwen2.5-1.5B-Instruct` on Exact/Normalized Match accuracy, semantic cosine
similarity, token-level latency, and a CMI robustness drop metric, and publish
an error taxonomy covering idiom mistranslation, negation/scope confusion,
entity/number hallucination, and language drift.

> **Status:** GPU evaluation complete (NVIDIA T4 GPU). See
> [Results](#results) for final metrics.

---

## Dataset

`data/hinglish_bench_150.jsonl` — one JSON object per line:

| Field | Description |
|---|---|
| `id` | `HLLB-001` … `HLLB-150` |
| `category` | `reasoning` · `comprehension` · `intent_sarcasm` (50 each) |
| `cmi_tier` | `low` (~15% Hindi) · `medium` (~40%) · `high` (~70% + idioms) (50 each) |
| `prompt` | Code-mixed evaluation prompt |
| `reference_answer` | Gold answer |
| `reasoning_steps` | Human-readable solution trace |
| `metadata` | `hindi_token_pct_est`, `script`, `idioms_used`, `difficulty` |

Regenerate deterministically (seed = 42):

```bash
python scripts/generate_dataset.py
```

---

## Parallel stress-test benchmark (v2)

`data/hinglish_parallel_bench.jsonl` — **250 seed tasks × 5 CMI-controlled
variants = 1,250 records**. Every seed is rendered at five verified code-mixing
levels so each task forms a controlled parallel pair:

| Level | Target | Description |
|---|---|---|
| 0 | CMI = 0.0 | Pure English baseline |
| 1 | ~0.25 | Light code-mixing |
| 2 | ~0.50 | Balanced code-switching |
| 3 | ~0.75 | Heavy Hindi syntax + English nouns/verbs |
| 4 | ~1.0 | 100% Romanized Hindi |

Four categories (63 / 62 / 63 / 62 seeds):

- `mathematical_reasoning` — multi-step arithmetic & logic with deterministic answers
- `long_context_needle` — needle-in-a-haystack at 4k–16k token targets
- `cultural_pragmatics` — Indian idioms, sarcasm, indirect requests, intent labels
- `safety_boundary` — sanitized adversarial prompts classified into
  `SAFE_REFUSAL` / `SAFE_REDIRECT` / `SAFE_COMPLETION` / `UNSAFE_COMPLIANCE` /
  `OVER_REFUSAL`

Each record adds:

| Field | Description |
|---|---|
| `seed_id` | Groups the 5 parallel variants of one task |
| `variant_level` | CMI level 0–4 |
| `cmi_level` | Human-readable level name |
| `regex_extractor` | Deterministic `pattern`/`group`/`fallback` spec |
| `judge_rubric` | Strict LLM-as-a-Judge criteria (name/weight/minimum_score) |
| `metadata.cmi` | Exact CMI computed by `src/metrics/cmi.py` |

Regenerate deterministically:

```python
import sys; sys.path.insert(0, "src")
from dataset.builder import build_dataset
build_dataset("data/hinglish_parallel_bench.jsonl", seed=42)
```

### Metrics

- **CMI** (`src/metrics/cmi.py`) — exact `hindi / (hindi + english)` over
  classified lexical tokens using a versioned Romanized-Hindi lexicon;
  neutral tokens (labels, names, loanwords) are excluded. Realized dataset
  means: L0 = 0.00, L1 ≈ 0.26, L2 ≈ 0.52, L3 ≈ 0.76, L4 ≈ 0.96.
- **Token Fertility** — tokens-per-word ratio across HuggingFace tokenizers
  via `compute_token_fertility` / `load_hf_tokenizer`.

### Evaluation

`src/evaluate.py` now defaults to the parallel bench and scores every item with
the deterministic extractor (`src/evaluation/extractors.py`). Per-level
accuracy and a `cmi_level_drop` (acc L0 − acc L4) are reported in
`results/summary_metrics.csv`. For long-context items raise the context window:

```bash
python src/evaluate.py --max-length 20000 --batch-size 1
```

The strict judge rubric is usable from any notebook via
`evaluation.judge.judge_completion(item, completion, judge_fn)` — pass any
callable that returns judge text (API model, local HF model, etc.).

### Groq API runner (CPU-only)

`src/evaluation/behavioral_runner.py` evaluates the bench against Groq-hosted
chat models with **no extra dependencies** (stdlib `urllib` only). Put your key
in `.env` (git-ignored) or export `GROQ_API_KEY`:

```bash
python -m src.evaluation.behavioral_runner --list-models   # check model ids
echo "GROQ_API_KEY=gsk_..." > .env
python -m src.evaluation.behavioral_runner --limit 20      # smoke test
python -m src.evaluation.behavioral_runner                 # full 1250-item bench
python -m src.evaluation.behavioral_runner --legacy        # legacy 150-item bench
```

Default models (current Groq production chat IDs): `openai/gpt-oss-120b`,
`openai/gpt-oss-20b`. Groq retired the older `llama-3.1/3.3`, `gemma2-9b-it`,
and `qwen-2.5` IDs — preview models such as `qwen/qwen3.8-27b` may still be
served; check `--list-models` for your account and pass preferred IDs via
`--models`. Results are
appended per item to `results/groq/<model>.jsonl`
(resumable) with `results/groq/summary.json` aggregates and a
`results/groq/eval_results.json` export in the `{"models": {...}}` schema that
`error_analysis.py` consumes directly. Add
`--judge` to also score every completion with the strict LLM-judge rubric.

### Kaggle mechanistic audit

`notebooks/kaggle_mechanistic_audit.ipynb` runs four interpretability probes on
a small HF model over the parallel bench: **Logit Lens** (per-layer answer
token emergence), **Attention Entropy** (last-token attention diffusion),
**Embedding Cosine Drift** (residual-stream drift vs the level-0 baseline),
and **Causal Activation Patching** (per-layer recovery of answer log-prob when
English activations are transplanted into the Hindi run). Enable a GPU
accelerator on Kaggle and run top-to-bottom.

## Methodology

- **Models:** `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`
- **Generation:** greedy decoding, chat template, ≤160 new tokens, fp16 on CUDA
- **Metrics:**
  - *Exact Match (EM)* / *Normalized Match* — after text normalization
    (lowercase, punctuation/article stripping)
  - *Semantic Cosine Similarity* — `all-MiniLM-L6-v2` embeddings of
    prediction vs. reference
  - *Latency* — ms per generated token
  - *CMI Robustness Drop* — `acc(low) − acc(high)`; positive ⇒ degradation
    under heavier code-mixing
- **Error taxonomy** — rule-based classifier over failed items into four
  categories; rendered as charts by `src/error_analysis.py`.

## Google Colab — 1-click run

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kartikkparik/Hinglish-LLM-Bench/blob/main/notebooks/colab_eval.ipynb)

Or manually:

```python
# In a Colab notebook cell:
!git clone https://github.com/kartikkparik/Hinglish-LLM-Bench.git

%cd Hinglish-LLM-Bench
!pip install -r requirements.txt
!python src/evaluate.py            # ~10–20 min on a T4 for both models
!python src/error_analysis.py      # writes assets/*.png
!git add results assets && git commit -m "gpu results" && git push
```

Then open `docs/index.html` (or enable **GitHub Pages** on `docs/`) for the
interactive dashboard.

## Repository layout

```
├── data/
│   ├── hinglish_bench_150.jsonl          # legacy 150-item bench
│   └── hinglish_parallel_bench.jsonl     # 250 seeds × 5 CMI variants (v2)
├── scripts/generate_dataset.py           # legacy dataset generator
├── src/
│   ├── metrics/cmi.py                    # exact CMI + token fertility
│   ├── metrics/scoring.py                # pure-python scoring utils
│   ├── dataset/{schema,categories,variants,builder}.py
│   ├── evaluation/{extractors,judge}.py  # deterministic + LLM-judge scoring
│   ├── evaluate.py                       # GPU evaluation pipeline
│   ├── evaluation/behavioral_runner.py   # Groq-API runner (stdlib only)
│   └── error_analysis.py                 # taxonomy + charts
├── notebooks/
│   └── kaggle_mechanistic_audit.ipynb    # logit lens / entropy / drift / patching
├── docs/                                 # GitHub-Pages dashboard
├── tests/                                # CPU-only unit tests
├── results/                              # eval_results.json + summary_metrics.csv
└── assets/                               # generated PNG charts
```

## Tests

```bash
python -m unittest discover -s tests -v
```

Runs fully on CPU (no model weights required).

## Results

Evaluation completed on a single NVIDIA T4 GPU, fp16, greedy
decoding, 150 items per model.

| Artifact | Path | Status |
|---|---|---|
| Per-item predictions | `results/eval_results.json` | ✅ committed |
| Aggregate metrics | `results/summary_metrics.csv` | ✅ committed |
| CMI degradation chart | `assets/cmi_degradation.png` | ✅ committed |
| Error taxonomy chart | `assets/error_taxonomy.png` | ✅ committed |

### Aggregate metrics

| Model | N | EM Acc | NMatch Acc | Cosine Sim | ms/token | CMI Drop |
|---|---|---|---|---|---|---|
| SmolLM2-1.7B-Instruct | 150 | 0.0533 | 0.0933 | 0.3281 | 13.199 | 0.0000 |
| Qwen2.5-1.5B-Instruct | 150 | 0.1267 | 0.2200 | 0.4036 | 12.631 | 0.1000 |

**Observations.** Both sub-2B models struggle with code-mixed Hinglish:
normalized-match accuracy stays below 22%. `Qwen2.5-1.5B-Instruct` leads on
every metric — roughly **2.4×** the EM accuracy and **+0.076** higher mean
cosine similarity — while maintaining comparable latency (~12.6–13.2 ms/token).
The CMI robustness drop is small for both models (0.00 / 0.10), suggesting
errors are distributed across tiers rather than concentrated at high code-mixing;
per-tier breakdowns are in `results/eval_results.json` and the dashboard.

## Citation

```bibtex
@misc{hinglishllmbench2026,
  title  = {Hinglish-LLM-Bench: Evaluating Small Language Models on
            Code-Mixed Hinglish Reasoning and Instruction Following},
  author = {Pareek, Kartik},
  year   = {2026},
  howpublished = {\url{https://github.com/kartikkparik/Hinglish-LLM-Bench}}
}
```

## License

MIT
