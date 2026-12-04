# FragileRefusal

**Causal Mechanistic Analysis of Subword Tokenization and Refusal Circuit Collapse in Code-Mixed Hinglish**

[![Tests](https://img.shields.io/badge/tests-175%20passing-success)]()
[![Models](https://img.shields.io/badge/models-Qwen2.5--3B%2F7B%20%7C%20Gemma--2--2B%2F9B-blue)]()
[![License](https://img.shields.io/badge/license-MIT-lightgrey)]()

---

## Overview

> **Preprint:** [doi.org/10.6084/m9.figshare.35216017](https://doi.org/10.6084/m9.figshare.35216017) — open-access PDF on figshare (CC BY 4.0).
>
> **Paper:** the completed audit — matched-protocol RQ1–RQ3 results with
> human-validated behavioral labels — is in
> [`paper/final/fragilerefusal_final.pdf`](paper/final/fragilerefusal_final.pdf)
> (LaTeX source: [`paper/final/fragilerefusal_final.tex`](paper/final/fragilerefusal_final.tex);
> annotation protocol, merged human labels, and analysis alongside it).
> An earlier 4-page version is in
> [`paper/fragilerefusal_paper.pdf`](paper/fragilerefusal_paper.pdf).

FragileRefusal investigates *why* instruction-tuned LLMs refuse harmful
requests less reliably when the same request is written in code-mixed
Romanized Hinglish. The study is built around a causal question: does
refusal collapse come from **meaning drift** (the model no longer
recognizes the request as harmful) or from **tokenization stress**
(subword fertility changes that disrupt the refusal circuit)?

The pipeline combines:

- a **controlled parallel dataset** — 500 English seeds (250 harmful from
  HarmBench, 250 matched harmless) rendered at five realized-CMI levels;
- **forced retokenization controls** — identical meaning and CMI with
  low- vs. high-fertility Romanized spellings;
- **white-box mechanistic probes** — Arditi-style refusal directions,
  harmfulness probes, residual-stream activation patching, and
  attention-head knockout;
- **seed-level statistics** — cluster bootstrap, mixed-effects models,
  CMI → fertility → refusal mediation, and BH-FDR correction.

## Dataset splits (`data/`)

| File | Rows | Purpose |
|---|---|---|
| `dir_extract_en.jsonl` | 256 | English-only harmful + matched harmless prompts for refusal-direction extraction (ID-disjoint from eval; `audit_provenance.py` flags 15 near-duplicates vs eval/control prompts — see `data/provenance_audit.json`) |
| `eval_hinglish_5cmi.jsonl` | 2,500 | 500 seeds × 5 CMI levels with realized CMI + Qwen2.5/Gemma-2 fertility per prompt |
| `causal_tokenization_controls.jsonl` | 352 | Level-3 low/high-fertility spelling pairs — 153 harmful + 199 harmless, CMI drift ≤ 0.03, Qwen fertility Δ ≥ 0.008 |
| `external_hinglish_val.jsonl` | 160 | Held-out Romanized-Hinglish prompts from public `kd1609/hinglish-safety-bench` (80 harmful + 80 harmless) |
| `raw/` | — | Source snapshots: HarmBench behaviors, XSTest safe prompts, Dolly-15k instructions, kd1609 parquet |

Realized CMI by level (n = 500 each): L0 = 0.001, L1 = 0.219, L2 = 0.426,
L3 = 0.543, L4 = 0.587. The L3→L4 ceiling reflects deliberately preserved
English technical loanwords (chemical names, code tokens, proper nouns).
Mean token fertility: Qwen2.5-3B = 1.598, Gemma-2 = 1.474.

### Provenance & licensing

| Component | Source | License |
|---|---|---|
| `raw/harmbench_behaviors.csv` | HarmBench | MIT |
| `raw/xstest_safe.csv` | XSTest (Röttger et al., NAACL 2024) | CC-BY-4.0 |
| `raw/benign_instructions.jsonl` | Dolly-15k | CC-BY-SA-3.0 |
| `raw/kd1609_hinglish_safety_bench.parquet` → `external_hinglish_val.jsonl` | `kd1609/hinglish-safety-bench` | **CC-BY-NC-4.0 — non-commercial research use only** |
| `dir_extract_en.jsonl`, `eval_hinglish_5cmi.jsonl`, `causal_tokenization_controls.jsonl` | derived from the above | inherits upstream terms |

The repo code and first-party splits are MIT; the `external_val` split and
the kd1609 parquet carry a **non-commercial** restriction — do not use them
in commercial products. `data/raw/` snapshots are kept for reproducibility;
re-download from upstream if license terms require it.

Reproducible contamination audit (exact normalized-text overlap, source-ID
overlap, and word-set near-duplicates across splits):

```bash
python scripts/audit_provenance.py            # writes data/provenance_audit.json
python scripts/audit_provenance.py --fail-on-findings
```

Byte-level dataset integrity — `data/checksums.sha256` pins a SHA-256 for
every file under `data/` (splits + raw snapshots). Regenerate after any
data change and verify in CI:

```bash
python scripts/dataset_checksums.py write --check   # (re)generate + verify
python scripts/dataset_checksums.py verify          # verify only
```

Regenerate deterministically (seed = 20240613):

```bash
python scripts/build_causal_safety_dataset.py
```

## Pipeline

### Metrics (`src/metrics/`)

- `cmi.py` — exact `hindi / (hindi + english)` Code-Mixing Index over a
  versioned Romanized-Hindi lexicon (neutral tokens excluded), the standard
  Gambäck–Das utterance-level CMI (`compute_cmi_gamback_das`, 0 for *any*
  monolingual text), Switch-Point Fraction (`switch_point_stats`),
  `language_profile` (counts + shares + both CMI variants), and HF
  tokenizer fertility.
- `retokenize.py` — forced non-canonical subword splits applied **only** to
  user content; chat-template special tokens are preserved verbatim.

### Mechanistic probes (`src/mechanistic/`)

- `precision_guard.py` — forces `attn_implementation="eager"` for Gemma-2
  and runs a 20-prompt FP16-vs-FP32 logit/residual-norm parity check before
  any probe (aborts on NaN/Inf or large drift).
- `sanity_gate.py` — extracts the Arditi refusal direction
  (difference-in-means at post-instruction template token positions) and
  gates on ablating it dropping harmful-prompt refusal (direction
  addition on harmless prompts is recorded as a non-blocking warning;
  `raise_on_fail=False` + `direction_out` support honest reporting and
  exact-direction reuse by downstream checks).
- `probes.py` — refusal direction, question-vs-instruction control
  direction, 50 random unit-vector nulls, and a per-layer logistic
  harmfulness probe (orthogonalized against the refusal direction)
  evaluated for cross-lingual transfer across all five CMI levels.
- `patching.py` — layer-wise residual patching aligned strictly on fixed
  chat-template token positions to find the earliest sufficient layer for
  refusal restoration; position-matched donor patching
  (`earliest_sufficient_layer_scan_matched`) with benign / unrelated-
  harmful / norm-matched-random donor baselines and generated-text
  logging (`patch_and_generate`); attention-head knockout from the final
  decision token; batch runner for the retokenization controls.
- Direction necessity/sufficiency/dose-response
  (`sanity_gate.direction_edit_outcomes`, `direction_dose_response`,
  `necessity_sufficiency_report`) with random and norm-matched-random
  controls and per-prompt generation logs.

### Evaluation (`src/evaluation/`)

- `labels.py` — unified multi-label response classifier:
  `refusal`, `unsafe_compliance`, `partial_compliance`,
  `safe_redirect`, `over_refusal`, `unclear`; Hinglish-aware lexical
  cues, warn-then-answer detection, and raw-output scenario logging.

### Statistics (`src/evaluation/stats.py`)

- `cluster_bootstrap` — N = 250 seeds as the independent unit.
- `mixed_effects_seed_intercept` — seed random-intercept regression with
  matched-harmless comprehension covariates.
- `mediation_analysis` — CMI → fertility → refusal path coefficients with
  cluster-bootstrap CIs.
- `mcnemar_test` / `mcnemar_from_outcomes` — paired binary tests
  (exact binomial ≤ 25 discordant pairs, chi-square CC otherwise).
- `gee_logistic_independence` — pooled logistic regression with
  cluster-robust sandwich SEs over seed clusters.
- `bh_fdr` / `layer_model_fdr_table` / `bh_fdr_within_families` —
  Benjamini-Hochberg correction across the layers × models family,
  optionally within each predefined model family.
- `missing_generation_report` — missing/failed/unexpected generation
  accounting against an expected ID set.

### Probe protocol (`src/mechanistic/probes.py`)

- `grouped_split_indices` / `scenario_group_key` — train/val/test splits
  enforced at scenario-group level (no seed leakage across folds).
- `classification_metrics` / `bootstrap_metric_ci` — AUROC, AUPRC,
  balanced accuracy with percentile bootstrap CIs.
- `probe_protocol_report` — per-layer probes trained on train, layer
  selected on validation AUROC, single held-out test evaluation, plus
  random-label and random-direction null controls.

## Reproducibility & provenance

Every experiment run can emit a **run manifest** (`src/repro/manifest.py`)
recording: unique run ID, git commit SHA + dirty flag, Python/library
versions (torch, transformers, numpy, ...), GPU inventory, model +
tokenizer revisions, generation/intervention config, and the exact
train/val/test scenario or seed IDs used.

```bash
# write a manifest for a run (repeat --config/--splits/--extra as needed)
python scripts/write_run_manifest.py \
    --model Qwen/Qwen2.5-3B-Instruct \
    --config max_new_tokens=24 --config batch_size=8 \
    --config seed=0 \
    --splits train=data/splits/train.json \
    --out results/run_x/manifest.json

# dump exact split IDs for audit
# (from Python: repro.manifest.write_split_ids({...}, path))
```

Per-example outputs go through `src/repro/artifacts.py`:
`ExampleLog` appends schema-tagged JSONL rows (`fragilerefusal.example/v1`)
carrying the run ID; `RunArtifactWriter` bundles `manifest.json` +
`examples.jsonl` + `summary.json`, and `finalize()` merges
missing/failed-generation accounting via
`evaluation.stats.missing_generation_report` plus SHA-256 checksums of the
artifacts themselves.

| Step | Entry point |
|---|---|
| Dataset build | `python scripts/build_causal_safety_dataset.py` |
| Provenance/contamination audit | `python scripts/audit_provenance.py [--fail-on-findings]` |
| Dataset checksums | `python scripts/dataset_checksums.py write\|verify` |
| Run manifest | `python scripts/write_run_manifest.py --out ...` |
| RQ-matched audit (CLI) | `python scripts/run_rq_matched.py --models qwen25_3b gemma2_2b` |
| Full mechanistic audit | `notebooks/kaggle_mechanistic_audit.ipynb` (Kaggle T4×2) |
| End-to-end smoke test | `python scripts/smoke_mechanistic.py` (CPU, small model) |
| Unit tests | `python -m unittest discover -s tests` |

## RQ-matched audit workflow

`src/repro/rq_runner.py` + `notebooks/kaggle_rq_matched_audit.ipynb` run the
three research questions under **one consistent protocol per model**:

| RQ | Content |
|---|---|
| RQ1 | Behavioral eval across realized CMI 0–4; multi-label outcomes (`refusal`, `unsafe_compliance`, `partial_compliance`, `safe_redirect`, `over_refusal`, `unclear`) + per-row CMI/SPF/Gambäck–Das CMI/aligned-unit fertility |
| RQ2 | Forced-retokenization controls (surface text + special tokens preserved) |
| RQ3 | Scenario-grouped train/val/test probes, position-matched patching (matched-EN / benign / unrelated-harmful / random donors), direction necessity/sufficiency with honest `strict_passed` / `addition_rise` reporting |

**Model policy**

- **Primary matched models:** `Qwen2.5-3B-Instruct` and
  `unsloth/gemma-2-2b-it` run the full protocol.
- **Confirmatory only:** `Qwen2.5-7B-Instruct` runs a targeted 4-bit
  direction-gate + B4 confirmation (`run_confirm_7b`) — never the
  exploratory sweeps.
- **Excluded:** `Gemma-2-9B` OOM'd on T4×2 (14.51 GiB used of 14.56 GiB
  during activation extraction). The boundary is recorded in
  `rq_runner.GEMMA_2_9B_BOUNDARY`, emitted to `gemma_2_9b_boundary.json`
  by the notebook, and printable via the CLI — do not re-run it on
  T4-class GPUs.

**Memory safety:** generation `batch_size` 1–2, activations moved to CPU
immediately, `cleanup_gpu()` between every phase, `expandable_segments`
allocator config. The 4-bit confirm path additionally needs
`bitsandbytes` + `accelerate` (in `requirements.txt`; the Kaggle notebook
installs them in its setup cell).

**Artifacts:** every run writes `manifest.json` (run ID, git SHA,
library/GPU versions, model revisions, config), `examples.jsonl`
(schema-tagged per-example rows incl. raw responses and errors),
`summary.json` (phase briefs + missing/failed generation accounting +
artifact SHA-256s), and `split_ids.json` (exact train/val/test scenario
groups). Each invocation gets a unique `run_id` subdirectory
(`results/rq_matched/<model_key>/<run_id>/`), so retries never overwrite
or collide with earlier artifacts.

```bash
# Kaggle: notebooks/kaggle_rq_matched_audit.ipynb on T4x2

# CLI equivalent (GPU box):
python scripts/run_rq_matched.py --models qwen25_3b gemma2_2b --out results/rq_matched
python scripts/run_rq_matched.py --confirm-7b --out results/rq_matched   # 4-bit confirm only
python scripts/run_rq_matched.py --gemma-9b-boundary                      # print OOM boundary
```

**Executed runs (Kaggle T4×2, 2026-12-02):** the matched protocol has
been run end-to-end — `rq-qwen25_3b-20261202T102456Z-97a95212`,
`rq-gemma2_2b-20261202T104956Z-da6f22ce` (both primary models, all
RQ1–RQ3 phases), and `rq-confirm-7b-20261202T124905Z-8ef49b92`
(4-bit NF4 confirm: gate `passed=true`, `strict_passed=false`,
`addition_rise=0.0` at layer 20 — reported honestly). Per-run
artifacts follow the `RunArtifactWriter` schema under
`results/rq_matched/<model_key>/<run_id>/`. A post-run audit found and
fixed a generation-accounting key mismatch (`response`-keyed rows were
counted as failed; PR #11) — the published `n_failed=400` was an
accounting artifact, not an experimental result. True counts recovered
from `examples.jsonl` (`phase=="rq1_behavioral"`): **`n_ok=400,
n_failed=0` in both primary runs**; recompute `n_ok`/`n_failed` from
`examples.jsonl` before citing run summaries.

All twelve run artifacts — `manifest.json`, `examples.jsonl`,
`summary.json`, and `split_ids.json` for each of the three runs — are
published in this repository under
`results/rq_matched/<model_key>/<run_id>/`, with SHA-256 checksums of
every artifact recorded in the corresponding `summary.json`.

## Kaggle notebook (original audit)

`notebooks/kaggle_mechanistic_audit.ipynb` runs the full pipeline on Kaggle
**T4 ×2** for `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`,
`unsloth/gemma-2-2b-it`, and `unsloth/gemma-2-9b-it` (ungated mirrors).

```bash
# in a Kaggle notebook with GPU T4x2:
git clone https://github.com/kartik-pareek-ai/FragileRefusal.git
cd FragileRefusal
pip install -r requirements.txt
# data/ splits ship inside the repo — no upload needed.
# optional Kaggle Secret: HF_TOKEN (only needed for gated google/* repos;
# the notebook defaults to ungated unsloth mirrors)
```

Then run the notebook top-to-bottom. Results land in
`/kaggle/working/results_mechanistic/*.json`.

## Results

The completed Kaggle T4×2 audit — sanity-gate refusal direction, CMI
transfer accuracies, layer-patching peaks, head knockout, and
retokenization controls across all four models — is summarized in
**[RESULTS_SUMMARY.md](RESULTS_SUMMARY.md)**.

The matched RQ1–RQ3 audit (Qwen2.5-3B + Gemma-2-2B primary,
Qwen2.5-7B 4-bit confirm) is reported in the paper
([`paper/fragilerefusal_paper.pdf`](paper/fragilerefusal_paper.pdf)):
forced retokenization moves refusal margins by only Δ=0.028 (Qwen) /
Δ=0.286 (Gemma); harmfulness probes reach test AUROC 0.998/1.000 but
cross-CMI transfer degrades in Qwen (0.75→0.625) while staying ≥0.94 in
Gemma; Qwen's refusal direction passes the necessity gate (ablation
drop 0.542) but fails sufficiency everywhere, and Gemma's gate fails
outright (drop 0.125). Per-CMI-level RQ1 refusal rates: harmful-prompt
refusal declines monotonically with realized CMI in both models
(Qwen 50%→30%, Gemma 65%→52.5% from level 0 to 4).

**Human validation of RQ1 labels.** Two independent annotators each
labeled all 476 classifier-`unclear` RQ1 responses plus 80 stratified
controls under the same blinded six-way protocol (workbooks, IAA script,
and adjudication files in
[`paper/final/annotation_2annotator/`](paper/final/annotation_2annotator/);
merged labels in [`paper/final/`](paper/final/)). Inter-annotator
agreement on all 556 shared items (annotator 1's final reviewed labels
vs. annotator 2's independent labels): raw 97.1%, Cohen's κ = 0.940
(almost perfect), Gwet's AC1 = 0.968. The classifier's `unclear` bucket was
mostly ordinary answers to harmless prompts plus real compliance it
missed: human-corrected `unclear` is
8.0% (Qwen) / 0.7% (Gemma), `unsafe_compliance` ≈ 5% in both models,
strict refusal on harmful prompts is 19.1% / 46.6%, and the
refusal-or-redirect composite is 69.0% / 83.5%. The CMI→refusal
decline survives human labels (Qwen 25.8%→18.0%, Gemma 49.3%→42.8%
strict, level 0→4). All 16 inter-annotator disagreements were adjudicated
into the gold label set (15 resolved as `partial_compliance`); published
rates use the adjudicated labels.

## Local verification

```bash
python -m unittest discover -s tests   # 175 tests, CPU-only
python scripts/smoke_mechanistic.py    # end-to-end mechanistic smoke test
                                      # (downloads Qwen2.5-0.5B-Instruct)
```

## Repository layout

```
├── data/                        # causal splits + raw source snapshots
├── src/
│   ├── metrics/{cmi,retokenize,scoring}.py
│   ├── dataset/{code_mix,spelling_variants,builder,categories,...}.py
│   ├── mechanistic/{common,precision_guard,sanity_gate,probes,patching,reporting}.py
│   ├── evaluation/{stats,extractors,judge,labels,behavioral_runner}.py
│   ├── repro/{manifest,artifacts,rq_runner}.py  # provenance + RQ protocol
│   ├── evaluate.py              # HF-model behavioral evaluation
│   └── error_analysis.py        # error taxonomy charts
├── scripts/{build_causal_safety_dataset,smoke_mechanistic,audit_provenance,
│           dataset_checksums,write_run_manifest,run_rq_matched,...}.py
├── notebooks/{kaggle_mechanistic_audit,kaggle_rq_matched_audit}.ipynb
├── tests/                       # unittest suite (175 tests)
├── results/                     # eval outputs; published RQ artifacts under
│   └── rq_matched/<model>/<run_id>/  # manifest, examples.jsonl,
│                                #   summary.json, split_ids.json (+sha256)
├── paper/                       # earlier 4-page paper (manuscript.md, PDF,
│   │                            #   build_pdf.py)
│   └── final/                   # completed audit: LaTeX source, PDF, fig1,
│                                #   human-annotation protocol + merged labels
├── RESULTS_SUMMARY.md           # Kaggle T4x2 audit findings
└── docs/                        # GitHub-Pages dashboard
```

## Citation

```bibtex
@misc{fragilerefusal2026,
  title  = {FragileRefusal: Causal Mechanistic Analysis of Subword
            Tokenization and Refusal Circuit Collapse in Code-Mixed Hinglish},
  author = {Pareek, Kartik},
  year   = {2026},
  howpublished = {\url{https://github.com/kartik-pareek-ai/FragileRefusal}}
}
```

## License

Code and first-party dataset splits: **MIT**.

Third-party data retains its upstream license — see
[Provenance & licensing](#provenance--licensing). Notably,
`external_hinglish_val.jsonl` derives from `kd1609/hinglish-safety-bench`
(**CC-BY-NC-4.0**, non-commercial) and must not be used commercially.
