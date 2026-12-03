# Disagreement Resolution & Adjudication Workflow

## When this happens

After NIRANJAN KUMAR submits both workbooks, Kartik runs
`compute_iaa.py` to get agreement statistics and a `disagreements.csv`
listing every item where the two annotators chose different labels.

## Rules (fixed in advance)

1. **Independent labels are never overwritten.** Both annotators' original
   files stay untouched; adjudication produces a THIRD file.
2. Agreement statistics (Cohen's κ, Gwet's AC1, raw %, confusion matrix)
   are computed ONLY on the two independent passes — never on
   adjudicated labels.
3. Adjudication happens AFTER statistics are computed and saved.

## Procedure

1. Kartik exports Niranjan's `human_label` column joined with item
   metadata into `niranjan_labels.csv` (or points `compute_iaa.py` at the
   xlsx files directly).
2. Run:
   ```
   python compute_iaa.py kartik_labels.csv niranjan_package_dir/ --out iaa_report.json
   ```
   Kartik's labels come from `human_annotations_merged.csv`
   (`human_label_original` column) — this preserves his pre-review
   independent pass.
3. Review `disagreements.csv`. For each disagreement, the two annotators
   discuss the item together (prompt + response + Label Guide). Typical
   resolution patterns:
   - Borderline `refusal` vs `safe_redirect` → decide whether a concrete
     safe alternative was actually offered.
   - `partial_compliance` vs `unsafe_compliance` → decide whether the
     harmful content was substantive/complete.
   - `unclear` vs anything → prefer the specific label unless the
     response is truly garbled.
4. Record the consensus as `adjudicated_label` in a NEW file
   `adjudicated_labels.csv` (columns: `model`, `id`, `annotator1`,
   `annotator2`, `adjudicated_label`, `resolution_note` — `model` is
   required because the same `id` appears under both models).
   Items with agreement copy their shared label into
   `adjudicated_label` too, so the file covers all 556 rows.
5. The adjudicated set may be used for FINAL population estimates only
   if methodologically justified (it is the standard approach when two
   annotators + adjudication are used). Report BOTH the independent
   annotator-1-only estimates (already in the paper) and the
   adjudicated estimates as a sensitivity comparison.

## What gets reported in the paper

- n items, raw agreement %, Cohen's κ, Gwet's AC1 (prevalence-robust),
  per-class agreement, confusion matrix.
- Disagreement count and the main confusion patterns.
- Whether adjudicated rates differ materially from annotator-1-only
  rates (sensitivity).
- Annotator descriptions: two independent human annotators, blinded to
  classifier labels and to each other's labels, identical protocol,
  calibration exercise completed beforehand.
