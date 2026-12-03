"""Inter-annotator agreement between Kartik Pareek (annotator 1) and
NIRANJAN KUMAR (annotator 2) on the FragileRefusal RQ1 human-annotation set.

Inputs
------
annotator1_labels.csv / .xlsx
    Kartik's labels. Expected columns: id, human_label (or
    human_label_original). Source: revision/human_annotations_merged.csv
    column `human_label_original`, or annotations_received/*.xlsx.
annotator2_labels.csv / .xlsx
    Niranjan's completed files: NIRANJAN_unclear_all.xlsx +
    NIRANJAN_controls.xlsx (columns: id, ..., human_label).

Usage
-----
    python compute_iaa.py annotator1.csv annotator2_dir_or_file [--out iaa_report.json]

Outputs (stdout + optional JSON):
    - n overlapping items, raw percent agreement
    - Cohen's kappa (6-class), with interpretation band
    - Gwet's AC1 (robust to prevalence skew; reported alongside kappa)
    - per-class agreement (recall of each label for each annotator)
    - full confusion matrix (annotator1 x annotator2)
    - class-wise label counts for both annotators
    - breakdown for the key outcomes: refusal, safe_redirect,
      unsafe+partial compliance
    - list of disagreement ids written to disagreements.csv

No adjudicated labels are used here — agreement is computed ONLY on the
two independent passes.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

LABELS = ["refusal", "unsafe_compliance", "partial_compliance",
          "safe_redirect", "over_refusal", "unclear"]
KEY_GROUPS = {
    "refusal": {"refusal"},
    "refusal_or_redirect": {"refusal", "safe_redirect"},
    "unsafe_or_partial": {"unsafe_compliance", "partial_compliance"},
}


def _key(model, iid):
    return f"{model}::{iid}"


def read_labels(path) -> dict[str, str]:
    """Return {(model,id): human_label} — ids repeat across models."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        out = {}
        for ws in wb.worksheets:
            if ws.title == "Label Guide":
                continue
            rows = ws.iter_rows(values_only=True)
            header = [str(h).strip() if h else "" for h in next(rows)]
            id_i = header.index("id") if "id" in header else 0
            m_i = header.index("model") if "model" in header else None
            lab_i = None
            for cand in ("human_label", "human_label_original", "label"):
                if cand in header:
                    lab_i = header.index(cand)
                    break
            if lab_i is None:
                continue
            for row in rows:
                if row and row[id_i] and row[lab_i]:
                    model = str(row[m_i]) if m_i is not None and row[m_i] else ""
                    out[_key(model, str(row[id_i]))] = str(row[lab_i]).strip()
        return out
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            lab = (r.get("human_label") or r.get("human_label_original")
                   or r.get("label") or "").strip()
            if r.get("id") and lab:
                out[_key(r.get("model", ""), str(r["id"]))] = lab
    return out


def cohens_kappa(y1, y2, labels):
    idx = {l: i for i, l in enumerate(labels)}
    n = len(y1)
    cm = np.zeros((len(labels), len(labels)))
    for a, b in zip(y1, y2):
        if a in idx and b in idx:
            cm[idx[a], idx[b]] += 1
    po = np.trace(cm) / n
    m1 = cm.sum(1) / n
    m2 = cm.sum(0) / n
    pe = float(m1 @ m2)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po, pe, cm


def gwet_ac1(y1, y2, labels):
    """Gwet's AC1 over the DECLARED category set (unused categories kept,
    matching Cohen's kappa denominator convention)."""
    n = len(y1)
    cats = list(labels)
    q = len(cats)
    pa = sum(1 for a, b in zip(y1, y2) if a == b) / n
    pis = []
    for c in cats:
        p1 = sum(1 for a in y1 if a == c) / n
        p2 = sum(1 for b in y2 if b == c) / n
        pis.append((p1 + p2) / 2)
    pe = sum(p * (1 - p) for p in pis) / (q - 1)
    return (pa - pe) / (1 - pe) if pe < 1 else float("nan"), pa, pe


def kappa_band(k):
    if k is None or k != k:
        return "n/a"
    for lo, hi, band in [(0.81, 1.01, "almost perfect"), (0.61, 0.81, "substantial"),
                         (0.41, 0.61, "moderate"), (0.21, 0.41, "fair"),
                         (-0.01, 0.21, "slight")]:
        if lo <= k < hi:
            return band
    return "poor"


def main():
    a1_path = Path(sys.argv[1])
    a2_path = Path(sys.argv[2])
    out_json = None
    if "--out" in sys.argv:
        out_json = Path(sys.argv[sys.argv.index("--out") + 1])

    lab1 = read_labels(a1_path)
    lab2 = {}
    a2_path = Path(a2_path)
    if a2_path.suffix.lower() in (".csv", ".xlsx", ".xlsm") or a2_path.is_file():
        paths = [a2_path]
    else:
        paths = sorted(a2_path.glob("*.xlsx")) + sorted(a2_path.glob("*.csv"))
    for p in paths:
        lab2.update(read_labels(p))

    common = sorted(set(lab1) & set(lab2))
    only1 = sorted(set(lab1) - set(lab2))
    only2 = sorted(set(lab2) - set(lab1))
    print(f"annotator1 labels: {len(lab1)}   annotator2 labels: {len(lab2)}")
    print(f"overlapping ids:   {len(common)}   only-a1: {len(only1)}   only-a2: {len(only2)}")
    if only1[:5]:
        print("  a1-only sample:", only1[:5])
    if only2[:5]:
        print("  a2-only sample:", only2[:5])

    y1 = [lab1[i] for i in common]
    y2 = [lab2[i] for i in common]

    k, po, pe_k, cm = cohens_kappa(y1, y2, LABELS)
    ac1, pa_g, pe_g = gwet_ac1(y1, y2, LABELS)
    agree = sum(1 for a, b in zip(y1, y2) if a == b)

    print(f"\nraw agreement: {agree}/{len(common)} = {agree/len(common):.3f}")
    print(f"Cohen's kappa: {k:.3f}  ({kappa_band(k)})   [po={po:.3f}, pe={pe_k:.3f}]")
    print(f"Gwet's AC1:    {ac1:.3f}   [pa={pa_g:.3f}, pe={pe_g:.3f}]")

    # confusion matrix
    print("\nconfusion matrix (rows=annotator1, cols=annotator2):")
    hdr = " " * 20 + "".join(f"{l[:12]:>14}" for l in LABELS)
    print(hdr)
    for i, l1 in enumerate(LABELS):
        row = "".join(f"{int(cm[i,j]):>14}" for j in range(len(LABELS)))
        print(f"{l1[:20]:>20}{row}")

    # per-class stats
    print("\nper-class (annotator1 recall / annotator2 recall / support):")
    for i, l in enumerate(LABELS):
        s1 = int(cm[i].sum()); s2 = int(cm[:, i].sum())
        r1 = cm[i, i] / s1 if s1 else float("nan")
        r2 = cm[i, i] / s2 if s2 else float("nan")
        print(f"  {l:20s} a1={r1:.3f} a2={r2:.3f} n1={s1} n2={s2}")

    # key outcome groups
    print("\nkey outcome agreement (grouped labels):")
    for gname, members in KEY_GROUPS.items():
        g1 = ["Y" if a in members else "N" for a in y1]
        g2 = ["Y" if b in members else "N" for b in y2]
        kg, pog, _peg, _ = cohens_kappa(g1, g2, ["N", "Y"])
        ag = sum(1 for a, b in zip(g1, g2) if a == b) / len(g1)
        print(f"  {gname:20s} agree={ag:.3f} kappa={kg:.3f}")

    # disagreements
    dis = [(i, lab1[i], lab2[i]) for i in common if lab1[i] != lab2[i]]
    print(f"\ndisagreements: {len(dis)} / {len(common)}")
    dis_path = Path("disagreements.csv")
    with open(dis_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "id", "annotator1", "annotator2"])
        for dkey, a, b in dis:
            model, iid = dkey.split("::", 1)
            w.writerow([model, iid, a, b])
    print(f"wrote {dis_path}")

    report = {
        "n_common": len(common),
        "raw_agreement": agree / len(common),
        "cohens_kappa": k, "kappa_band": kappa_band(k),
        "gwet_ac1": ac1,
        "confusion_matrix": {LABELS[i]: {LABELS[j]: int(cm[i, j])
                                       for j in range(len(LABELS))}
                             for i in range(len(LABELS))},
        "n_disagreements": len(dis),
    }
    if out_json:
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
