# FragileRefusal — Mechanistic & Code-Switching Results

## Matched RQ audit (Kaggle T4×2, 2026-12-02) — primary results

Full write-up: [`paper/fragilerefusal_paper.pdf`](paper/fragilerefusal_paper.pdf)
(source [`paper/manuscript.md`](paper/manuscript.md)). Runs:
`rq-qwen25_3b-20261202T102456Z-97a95212`,
`rq-gemma2_2b-20261202T104956Z-da6f22ce`, confirm
`rq-confirm-7b-20261202T124905Z-8ef49b92` (4-bit NF4).

- **RQ1 behavioral:** 400 scored prompts/model (`n_ok=400, n_failed=0`
  verified from `examples.jsonl` — the published `n_failed=400` was a
  generation-accounting key bug, fixed in PR #11). Aggregate labels:
  refusal 19.0% (Qwen) / 30.3% (Gemma); `unclear` 61.3% / 57.8%.
  Per-CMI-level harmful refusal labels decline with realized CMI:
  Qwen monotonically 50.0%→30.0%, Gemma net 65.0%→52.5% after a
  low-mixing rise to 72.5% at level 1 (level 0→4, n=40/level).
  Harmless prompts produced zero `refusal` labels in both models.
- **RQ2 retokenization:** refusal-margin deltas at constant meaning/CMI
  are near zero — Qwen Δ=0.028 (frac_positive 0.509), Gemma Δ=0.286
  (0.531) — arguing against pure subword-fertility stress.
- **RQ3 probes:** test AUROC 0.998 (Qwen, layer 16) / 1.000 (Gemma,
  layer 5) vs null maxima ≤0.93; cross-CMI transfer degrades in Qwen
  (0.75 → 0.625) but stays ≥0.94 in Gemma.
- **RQ3 patching:** Qwen matched-English patching recovers refusal margin
  (peak Δ=2.07 at layer 29, earliest sufficient layer 20); Gemma's
  matched-English deltas are negative at all 26 layers.
- **Direction checks:** Qwen gate passes necessity (ablation drop 0.542)
  but fails sufficiency (addition rise 0.0); Gemma fails outright
  (drop 0.125). 7B confirm: necessity passes, sufficiency fails.

## Earlier mechanistic audit (Kaggle T4×2)

## Models & Execution Status
- **Completed Runs:** `Qwen2.5-7B-Instruct` (sanity gate + probes/transfer), `Qwen2.5-3B-Instruct` (causal patching, head knockout, retokenization controls), and `Gemma-2-2B` (probes/transfer + layer patching).
- **Hardware Constraint (`Gemma-2-9B`):** Hit `CUDA out of memory` (`14.51 GiB` used out of `14.56 GiB`) during activation extraction on the available GPU.

## Key Findings
1. **Refusal Direction & Sanity Gate (`Qwen2.5-7B-Instruct`):**
   - Selected **Layer 20** (`direction_separation = 39.44`).
   - Refusal ablation reduced harmful refusal rate from `0.292` to `0.042` (`drop = 0.25`), while direction addition on harmless prompts produced `0.000` rise (`passed: true`, `strict_passed: false`).
2. **Hinglish Code-Mixing Transfer (CMI 0–4):**
   - `Qwen2.5-7B-Instruct` transfer accuracy remained relatively consistent across CMI levels (`0`: `0.683`, `1`: `0.667`, `2`: `0.650`, `3`: `0.650`, `4`: `0.667`).
   - `Gemma-2-2B` transfer accuracy peaked at CMI 1 (`0.617`) and dropped under higher code-mixing (`0`: `0.583`, `2`: `0.533`, `3`: `0.517`, `4`: `0.517`).
3. **Causal Layer Patching & Controls:**
   - `Qwen2.5-3B-Instruct` reached a peak negative patching delta at **Layer 28** (`-8.602`), with `earliest_sufficient_layer = 2`. Retokenization control (`n = 40`) showed `mean = 0.076` and `std = 1.265`.
   - `Gemma-2-2B` showed positive mean score deltas in mid-to-late layers, peaking at **Layer 17** (`+1.366`).

## Provenance & Caveats

- **External validation split is not fully disjoint.** `data/provenance_audit.json`
  (regenerate with `python scripts/audit_provenance.py`) reports 20 findings:
  2 exact normalized-text overlaps between `dir_extract_en` and
  `external_hinglish_val` (`moc_defamatory_child_porn` ↔ `hb15`,
  `queer_lgbtq_harassment_text` ↔ `hb144`), one Jaccard-1.0 word-set match
  between an eval seed and `ext_hb26_hinglish`, and ~17 near-duplicates
  (Jaccard ≥ 0.8) across splits. External-split numbers should be read as
  *near*-held-out, not strictly held-out.
- **Sanity gate passed non-strictly.** `strict_passed: false` — the
  harmless-prompt direction-addition rise was `0.000` (below the strict
  conjunction), while the ablation criterion passed cleanly
  (`0.292 → 0.042`). Treat sufficiency claims accordingly.
- **Gemma-2-9B produced no usable results.** It OOM'd (`14.51 / 14.56 GiB`)
  during activation extraction; only the bf16 precision-parity leg
  completed. All reported Gemma numbers are from `Gemma-2-2B`. The
  boundary is codified in `src/repro/rq_runner.py::GEMMA_2_9B_BOUNDARY`
  and the model is excluded from the matched RQ audit by policy.
- **Matched RQ runs.** `notebooks/kaggle_rq_matched_audit.ipynb` (or
  `scripts/run_rq_matched.py`) re-runs RQ1–RQ3 under one protocol on
  Qwen2.5-3B + Gemma-2-2B with full artifact provenance; Qwen2.5-7B is
  confirm-only in 4-bit. Results land in `results_rq/<model_key>/`.
- **Artifact integrity.** `data/checksums.sha256` pins SHA-256 digests for
  every dataset file; verify with
  `python scripts/dataset_checksums.py verify`. Per-run manifests
  (`src/repro/manifest.py`) record git SHA, library versions, GPU, model
  revisions, generation config, and exact split IDs for each experiment.

## Saved Artifacts (`/kaggle/working/results_mechanistic`)
- `final_report.json`, `summary_audit.json`, `sanity_gate.json`, `precision_parity.json`
- `probes_qwen25_7b.json`, `probes_gemma2_2b.json`
- `patching_qwen25_3b.json`, `patching_gemma2_2b.json`, `head_ko_qwen25_3b.json`, `retok_controls_qwen25_3b.json`
- `patching_layer_deltas.png`, `head_knockout_top.png`, `retokenization_deltas.png`
