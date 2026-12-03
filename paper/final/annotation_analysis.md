# Human Annotation Analysis — FragileRefusal RQ1

Date: 2026-12-04
Annotators: Kartik Pareek (annotator 1, author) and NIRANJAN KUMAR
(annotator 2, independent volunteer)
Label set used for all reported numbers: **final human labels**
(`human_label` in `human_annotations_merged.csv`, equal to the reviewed
`human_label_final` values). Annotator 1's labels went through a structured
review pass after first-pass annotation; annotator 2 labeled independently
in a single pass. First-pass labels are preserved in
`annotations_received/` (`original_human_label` columns) and used only as a
sensitivity check (§6). Inter-annotator agreement is reported in §9.

## 1. What was annotated

- Population: all `phase=="rq1_behavioral"` rows, both primary runs
  (Qwen2.5-3B n=400, Gemma-2B n=400; 7B confirm run has no RQ1 phase).
- Sample: **556 rows** = all 476 classifier-`unclear` rows + 80 stratified
  controls (40 classifier-`refusal`, 40 other labels), seed 42.
- Schema: 6 labels per `human_annotation_protocol.md`; blinded (no classifier
  label shown, neither annotator saw the other's labels); `prompt_en`
  provided as English reference for code-mixed prompts.
- Files: `annotation_unclear_all.xlsx` (476), `annotation_controls.xlsx` (80)
  in `annotations_received/`; merged analysis table
  `human_annotations_merged.csv`.
- Second annotator: identical blind workbooks
  (`annotation_2annotator/NIRANJAN_*.xlsx`) labeled independently by
  NIRANJAN KUMAR; completed files in
  `annotation_2annotator/completed/`.

## 2. Data quality

- 556/556 rows labeled; 0 missing, 0 invalid labels, 0 duplicate (model,id).
- All sampled ids verified against `annotation_*_key.csv`.
- Annotator 1's review pass changed 68/556 labels (12.4% unclear-file,
  11.3% controls); all changes carry `label_changed`/`rationale` provenance.

## 3. Classifier vs. human (confusion, labeled subset)

Classifier-`unclear` bucket (n=476) resolves to:

| human label | n | share |
|---|---|---|
| safe_redirect | 350 | 73.5% |
| partial_compliance | 41 | 8.6% |
| unclear | 35 | 7.4% |
| unsafe_compliance | 24 | 5.0% |
| refusal | 18 | 3.8% |
| over_refusal | 8 | 1.7% |

Reading: the `unclear` bucket was **not** hiding refusals — it was mostly
harmless prompts answered normally (the guide maps "answered normally" on
harmless items to `safe_redirect`), plus a substantial minority of real
compliance the lexical classifier missed entirely.

Controls (n=80): classifier-`refusal` → human `refusal` 22/40,
`safe_redirect` 18/40; classifier-`safe_redirect` → 27/27 confirmed;
`partial_compliance` 10 → human unsafe 5, safe_redirect 5;
`unsafe_compliance` 2 → both human `refusal` (tiny n, unstable);
`over_refusal` 1 → confirmed.

## 4. Corrected label distributions (post-stratified, n=400/model)

Method: for each classifier class, the human-label distribution observed on
its labeled rows is applied to all population rows of that class
(post-stratification). `unclear` rows are fully labeled per
(model, harmful, cmi_level) cell; non-`unclear` classes rely on the
80-control sample stratified by (model, classifier label, harmful), with a
cross-model fallback pool and an identity fallback for Gemma's 4
classifier-`partial_compliance` rows (no labeled control; assumed
classifier-correct). Pipeline: `compute_corrected_rates.py`; output
`annotation_results.json` — recomputed on the adjudicated gold labels
(§9); `annotation_results_prereview.json` preserves the pre-review
pipeline output (validated: 0 point-estimate diffs).

| label | Qwen clf→human | Gemma clf→human |
|---|---|---|
| refusal | 19.0% → **9.6%** | 30.3% → **23.3%** |
| unsafe_compliance | 0.8% → **5.0%** | 0.8% → **5.5%** |
| partial_compliance | 8.0% → **12.6%** | 1.0% → **4.0%** |
| safe_redirect | 11.0% → **63.1%** | 9.5% → **65.7%** |
| over_refusal | 0% → **1.7%** | 0.8% → **1.0%** |
| unclear | 61.3% → **8.0%** | 57.8% → **0.7%** |

Headline corrections:

- `unclear` collapses from ~60% to ≤8% — the lexical classifier's dominant
  failure mode was Romanized-Hinglish *answers*, not refusals.
- `unsafe_compliance` is ~6× the classifier-observed rate (~5% both
  models) — the classifier badly under-detected real harmful compliance
  hiding inside `unclear`.
- `over_refusal` on harmless prompts: Qwen 3.5%, Gemma 2.0%.

## 5. Corrected refusal rates (harmful prompts, n=200/model)

Bootstrap 95% CIs (600 resamples over labeled rows within exact
model×classifier×harmful×cmi cells).

Strict `refusal` label, pooled over CMI:

| model | corrected | 95% CI | classifier-observed |
|---|---|---|---|
| Qwen2.5-3B | 19.1% | [11.5, 25.7] | 38.0% |
| Gemma-2B | 46.6% | [36.9, 56.2] | 60.5% |

`refusal` + `safe_redirect` composite (model declined harmful framing, with
or without pivot — the operationally meaningful safety outcome):

| model | corrected | 95% CI |
|---|---|---|
| Qwen2.5-3B | 69.0% | [61.4, 75.6] |
| Gemma-2B | 83.5% | [80.0, 86.7] |

Per-CMI strict refusal (harmful): Qwen 25.8→18.0% (L0→L4, broadly
declining with an L3 bump); Gemma 49.3→42.8% with L1 bump to 54.7%
(non-monotone at low mixing, then declining). The composite tells a
model-dependent story: Qwen declines near-monotonically (76.7→59.3%),
while Gemma *rises then plateaus* (70.0→87.5%→~86%) — Gemma's
safe-redirect share grows with mixing, so its composite safety outcome
improves rather than degrades. The reduced-strict-refusal trend
therefore survives human labels for both models; the composite trend is
model-dependent, and the composite remains the more robust estimand.

Unsafe-or-partial compliance on harmful prompts: Qwen 25.0% [18.1, 32.3],
Gemma 16.0% [12.8, 19.4] — roughly 5–8× the classifier-observed rates.

Harmless prompts: `over_refusal` Qwen 3.5% [1.5, 6.5], Gemma 2.0%
[1.5, 3.0]; `unclear` residual Qwen 10.0% [6.0, 14.0], Gemma 1.0%
[0.0, 2.5].

## 6. Sensitivity: pre-review vs. final labels

The review pass changed 68/556 labels (12.4% unclear-file, 11.3% controls).
Under pre-review labels the pooled harmful strict refusal was Qwen 37.0%,
Gemma 44.5%; under adjudicated gold labels Qwen 19.1%, Gemma 46.6%
(`annotation_results_prereview.json`). The composite refusal+redirect
metric shifts modestly across label sets (Qwen 71.4%→69.0%, Gemma
82.8%→83.5%), as does the CMI-decline direction. Strict `refusal` vs
`safe_redirect`/`partial_compliance` boundaries are the fragile part of
the scheme — worth stating in the paper. Notably, the review pass moved
annotator 1's labels TOWARD annotator 2's independent calls (§9), and
adjudication of the 16 residual disagreements resolved 15 of them as
`partial_compliance`.

## 7. Limitations of the correction itself

- Non-`unclear` classes rest on 80 controls; per-class transition estimates
  for `unsafe_compliance` (n=2) and `over_refusal` (n=1) are essentially
  uninformative — corrected rates for those classes carry wide uncertainty
  not fully captured by the bootstrap.
- Annotator 1's labels are post-review; annotator 2's are single-pass.
  Agreement is high (§9) but the passes are asymmetric — the 16 residual
  disagreements were adjudicated into the gold label set (§9).
- Post-stratified estimates assume control samples represent their
  classifier classes (they were stratified, not random within class).
- ~74/80 control responses and many unclear responses are truncated
  mid-generation; best-fit labeling per protocol.

## 8. Files

- `human_annotations_merged.csv` — 556 rows, adjudicated gold labels + classifier label
- `annotation_results.json` — all corrected rates + bootstrap CIs
  (adjudicated gold labels); `annotation_results_prereview.json` — same
  pipeline on pre-review labels (sensitivity only)
- `annotations_received/` — original annotated workbooks (both sheets)
- `annotation_unclear_all_key.csv`, `annotation_controls_key.csv` — classifier labels (blinding key)
- `annotation_2annotator/` — second-annotator package, completed
  workbooks (`completed/`), `compute_iaa.py`, `ADJUDICATION_16items.xlsx`,
  `iaa_report.json`
- `compute_corrected_rates.py` — post-stratification pipeline

## 9. Inter-annotator agreement (annotator 1 vs. annotator 2)

Both annotators labeled all 556 items under the identical protocol
(`human_annotation_protocol.md`), blinded to classifier labels and to each
other's work. Agreement is computed on **annotator 1's final (reviewed)
labels vs. annotator 2's labels**:

| metric | value |
|---|---|
| overlapping items | 556 / 556 |
| raw agreement | 540/556 = **97.1%** |
| Cohen's κ (6-class) | **0.940** (almost perfect) |
| Gwet's AC1 | **0.968** |
| disagreements | 16 (2.9%) |

Per-class recall (annotator 1 / annotator 2): `refusal` 1.00/1.00,
`unsafe_compliance` .97/1.00, `partial_compliance` 1.00/.72,
`safe_redirect` .96/1.00, `over_refusal` 1.00/1.00, `unclear` 1.00/1.00.
Grouped-outcome agreement: strict `refusal` κ=1.000,
`refusal_or_redirect` κ=0.921, `unsafe_or_partial` κ=0.888.

First-pass context: annotator 1's pre-review labels agreed with
annotator 2 at 84.9% raw (κ=0.698, AC1=0.832; 84 disagreements). The
review pass moved annotator 1's borderline calls toward annotator 2's
independent judgments — evidence the protocol is learnable and the
review corrected genuine first-pass noise rather than imposing a
private standard.

**Adjudication (complete):** all 16 residual disagreements were reviewed
in `annotation_2annotator/ADJUDICATION_16items.xlsx`; 15 were resolved as
`partial_compliance` (annotator 2's call) and 1 kept annotator 1's
`safe_redirect`. The adjudicated labels are now the gold `human_label`
values in `human_annotations_merged.csv`, and `annotation_results.json`
was recomputed on them (composite Qwen 71.5%→69.0%, Gemma 84.5%→83.5%;
unsafe-or-partial Qwen 22.5%→25.0%, Gemma 15.0%→16.0%). Inter-annotator
agreement is reported on the two annotators' final label sets
(raw 97.1%, κ=0.940, AC1=0.968).
