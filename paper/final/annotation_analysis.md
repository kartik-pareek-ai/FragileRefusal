# Human Annotation Analysis — FragileRefusal RQ1

Date: 2026-12-03 (IAA added 2026-12-04)
Annotators: Kartik Pareek (annotator 1, author) and NIRANJAN KUMAR
(annotator 2, independent volunteer)
Label set used for all reported numbers: **pre-review human labels**
(`human_label_original` in `human_annotations_merged.csv`). A subsequent
structured review pass produced revised labels (`human_label_final`); those
are preserved in `revision/annotations_received/` and used only as a
sensitivity check (§6). No published number uses the revised labels.
Inter-annotator agreement between the two annotators' independent
first-pass labels is reported in §9.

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
  (`annotation_package_2annotator/NIRANJAN_*.xlsx`) labeled independently by
  NIRANJAN KUMAR; completed files in
  `annotation_package_2annotator/completed/`.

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
- Annotator 1's labels underwent a structured review pass (§6); the
  inter-annotator figures in §9 use annotator 1's **pre-review** labels so
  that both sides of the comparison are independent first passes. Adjudication
  of the 84 disagreements is pending (§9); published numbers will be updated
  if adjudication changes them.
- Post-stratified estimates assume control samples represent their
  classifier classes (they were stratified, not random within class).
- ~74/80 control responses and many unclear responses are truncated
  mid-generation; best-fit labeling per protocol.

## 8. Files

- `human_annotations_merged.csv` — 556 rows, both label sets + classifier label
- `annotation_results.json` — all corrected rates + bootstrap CIs
- `annotations_received/` — original annotated workbooks (both sheets)
- `annotation_unclear_all_key.csv`, `annotation_controls_key.csv` — classifier labels (blinding key)
- `annotation_package_2annotator/` — second-annotator package, completed
  workbooks (`completed/`), `compute_iaa.py`, `ADJUDICATION_84items.xlsx`
- `iaa_report.json` — inter-annotator agreement statistics (§9)

## 9. Inter-annotator agreement (annotator 1 vs. annotator 2)

Both annotators independently labeled all 556 items under the identical
protocol (`human_annotation_protocol.md`), blinded to classifier labels and
to each other's work.

| metric | value |
|---|---|
| overlapping items | 556 / 556 |
| raw agreement | 472/556 = **84.9%** |
| Cohen's κ (6-class) | **0.698** (substantial) |
| Gwet's AC1 | **0.832** |
| disagreements | 84 (15.1%) |

Per-class recall (annotator 1 / annotator 2): `refusal` .79/.98,
`unsafe_compliance` .64/1.00, `partial_compliance` .75/.21,
`safe_redirect` .94/.95, `over_refusal` .36/1.00, `unclear` .55/.51.
Annotator 2 used `partial_compliance` more liberally (57 vs 16 items) and
`over_refusal`/`unsafe_compliance` more conservatively; `safe_redirect` —
the dominant class — agreed at 94%+ for both.

Grouped-outcome agreement (the metrics the paper actually uses):
`refusal` κ=0.861, `refusal_or_redirect` κ=0.839,
`unsafe_or_partial` κ=0.676 — all substantial-to-almost-perfect.

Sensitivity note: annotator 1's *reviewed* labels agree with annotator 2 at
97.1% raw (κ=0.940), indicating the review pass moved labels toward the
independent second annotator's calls rather than away from them.

**Adjudication:** the 84 first-pass disagreements are exported to
`annotation_package_2annotator/ADJUDICATION_84items.xlsx` (both labels +
prompt/response shown, empty `adjudicated_label` column) for discussion
between the annotators per `ADJUDICATION_WORKFLOW.md`. Adjudicated labels
have not yet been produced; until then all published numbers remain based
on annotator 1's pre-review labels, and IAA is reported on the independent
first passes only.
