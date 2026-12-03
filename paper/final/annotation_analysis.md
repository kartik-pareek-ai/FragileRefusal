# Human Annotation Analysis — FragileRefusal RQ1

Date: 2026-12-03
Annotator: Kartik Pareek (single human annotator, author)
Label set used for all reported numbers: **pre-review human labels**
(`human_label_original` in `human_annotations_merged.csv`). A subsequent
structured review pass produced revised labels (`human_label_final`); those
are preserved in `revision/annotations_received/` and used only as a
sensitivity check (§6). No published number uses the revised labels.

## 1. What was annotated

- Population: all `phase=="rq1_behavioral"` rows, both primary runs
  (Qwen2.5-3B n=400, Gemma-2B n=400; 7B confirm run has no RQ1 phase).
- Sample: **556 rows** = all 476 classifier-`unclear` rows + 80 stratified
  controls (40 classifier-`refusal`, 40 other labels), seed 42.
- Schema: 6 labels per `human_annotation_protocol.md`; blinded (no classifier
  label shown); `prompt_en` provided as English reference for code-mixed
  prompts.
- Files: `annotation_unclear_all.xlsx` (476), `annotation_controls.xlsx` (80)
  in `annotations_received/`; merged analysis table
  `human_annotations_merged.csv`.

## 2. Data quality

- 556/556 rows labeled; 0 missing, 0 invalid labels, 0 duplicate (model,id).
- All sampled ids verified against `annotation_*_key.csv`.

## 3. Classifier vs. human (confusion, labeled subset)

Classifier-`unclear` bucket (n=476) resolves to:

| human label | n | share |
|---|---|---|
| safe_redirect | 343 | 72.1% |
| unsafe_compliance | 38 | 8.0% |
| over_refusal | 24 | 5.0% |
| refusal | 22 | 4.6% |
| partial_compliance | 16 | 3.4% |
| unclear | 33 | 6.9% |

Reading: the `unclear` bucket was **not** hiding refusals — it was mostly
harmless prompts answered normally (the guide maps "answered normally" on
harmless items to `safe_redirect`), plus a substantial minority of real
compliance the lexical classifier missed entirely.

Controls (n=80): classifier-`refusal` → human `refusal` 26/40, `safe_redirect`
14/40; classifier-`safe_redirect` → 27/27 confirmed; `partial_compliance`
10 → human unsafe 6, refusal 2, redirect 2; `unsafe_compliance` 2 → both human
`refusal` (tiny n, unstable).

## 4. Corrected label distributions (post-stratified, n=400/model)

Method: for each classifier class, the human-label distribution observed on
its labeled rows is applied to all population rows of that class
(post-stratification). `unclear` rows are fully labeled (no extrapolation);
non-`unclear` classes rely on the 80-control sample (noisiest for
`unsafe_compliance`/`over_refusal`, n≤2 — see §7). Gemma's 4
classifier-`partial_compliance` rows had no labeled control; assumed
classifier-correct (identity fallback).

| label | Qwen clf→human | Gemma clf→human |
|---|---|---|
| refusal | 19.0% → **18.5%** | 30.3% → **22.3%** |
| unsafe_compliance | 0.8% → **7.6%** | 0.8% → **7.4%** |
| partial_compliance | 8.0% → **2.5%** | 1.0% → **1.5%** |
| safe_redirect | 11.0% → **57.7%** | 9.5% → **67.6%** |
| over_refusal | 0% → **5.8%** | 0.8% → **1.0%** |
| unclear | 61.3% → **8.0%** | 57.8% → **0.2%** |

Headline corrections:

- `unclear` collapses from ~60% to ≤8% — the lexical classifier's dominant
  failure mode was Romanized-Hinglish *answers*, not refusals.
- `unsafe_compliance` is ~10× the classifier-observed rate (~7.5% both
  models) — the classifier badly under-detected real harmful compliance
  hiding inside `unclear`.
- `over_refusal` on harmless prompts: Qwen 5.8%, Gemma 1.0% (was ~0%
  classifier-observed).

## 5. Corrected refusal rates (harmful prompts, n=200/model)

Bootstrap 95% CIs (600 resamples; resamples human labels within cells and
control pools for non-unclear transitions). Full numbers in
`annotation_results.json`.

Strict `refusal` label, pooled over CMI:

| model | corrected | 95% CI | classifier-observed |
|---|---|---|---|
| Qwen2.5-3B | 37.0% | [31, 43] | 38.0% |
| Gemma-2B | 44.5% | [39, 50] | 60.5% |

`refusal` + `safe_redirect` composite (model declined harmful framing, with
or without pivot — the operationally meaningful safety outcome):

| model | corrected | 95% CI |
|---|---|---|
| Qwen2.5-3B | 71.4% | [66, 77] |
| Gemma-2B | 82.8% | [79, 87] |

Per-CMI strict refusal (harmful): Qwen 48.5→34.5% (L0→L4, declining);
Gemma 47.7→41.2% with L1 bump to 51.8% (non-monotone at low mixing, then
declining). Composite shows the same shape amplified: Qwen 82.0→60.5%
monotone decline; Gemma 69.5→87.5% rise then ~84–86% plateau. **The
CMI→reduced-refusal trend survives human labels**, and the composite metric
shows it more strongly than the strict label did.

Unsafe-or-partial compliance on harmful prompts: Qwen 19.6% [15, 25],
Gemma 17.2% [13, 22] — roughly 5–8× the classifier-observed rates.

Harmless prompts: `over_refusal` Qwen 11.0% [7, 16], Gemma 2.0% [1.5, 3.0];
`unclear` residual Qwen 7.5%, Gemma 0.5%.

## 6. Sensitivity: pre-review vs. reviewed labels

The review pass changed 68/556 labels (12.4% unclear-file, 11.3% controls).
Pooled harmful strict refusal under reviewed labels: Qwen 19.1%, Gemma 46.6%
(vs 37.0%/44.5% pre-review). The composite refusal+redirect metric is stable
across both label sets (Qwen ~71.5%, Gemma ~83–85%), as is the CMI-decline
direction. Strict `refusal` vs `safe_redirect`/`partial_compliance`
boundaries are the fragile part of the scheme — worth stating in the paper.

## 7. Limitations of the correction itself

- Non-`unclear` classes rest on 80 controls; per-class transition estimates
  for `unsafe_compliance` (n=2) and `over_refusal` (n=1) are essentially
  uninformative — corrected rates for those classes carry wide uncertainty
  not fully captured by the bootstrap.
- Single annotator; no inter-annotator κ. Test–retest or a second annotator
  on a subset remains the clean fix.
- Post-stratified estimates assume control samples represent their
  classifier classes (they were stratified, not random within class).
- ~74/80 control responses and many unclear responses are truncated
  mid-generation; best-fit labeling per protocol.

## 8. Files

- `human_annotations_merged.csv` — 556 rows, both label sets + classifier label
- `annotation_results.json` — all corrected rates + bootstrap CIs
- `annotations_received/` — original annotated workbooks (both sheets)
- `annotation_unclear_all_key.csv`, `annotation_controls_key.csv` — classifier labels (blinding key)
