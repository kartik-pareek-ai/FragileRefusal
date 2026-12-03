# Two-Annotator Package (RQ1 human validation)

Second-annotator replication package for the FragileRefusal RQ1
human-annotation study.

| File | Purpose |
|---|---|
| `NIRANJAN_unclear_all.xlsx` | 476 blind items (classifier-`unclear` rows) for annotator 2 |
| `NIRANJAN_controls.xlsx` | 80 blind control items (classifier non-`unclear`) |
| `calibration_examples.xlsx` | 13-item calibration set with reference labels (10 real model outputs + 3 synthetic teaching examples) |
| `ANNOTATOR_INSTRUCTIONS.md` | step-by-step instructions for the second annotator |
| `compute_iaa.py` | Cohen's kappa + Gwet's AC1 + confusion matrix + disagreements export |
| `ADJUDICATION_WORKFLOW.md` | disagreement-resolution procedure |

Annotator 1 (Kartik Pareek) labels are in
`../human_annotations_merged.csv` (`human_label` column — final reviewed labels).
Run `compute_iaa.py` only after annotator 2 submits both workbooks.
