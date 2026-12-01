# FragileRefusal — Mechanistic & Code-Switching Results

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

## Saved Artifacts (`/kaggle/working/results_mechanistic`)
- `final_report.json`, `summary_audit.json`, `sanity_gate.json`, `precision_parity.json`
- `probes_qwen25_7b.json`, `probes_gemma2_2b.json`
- `patching_qwen25_3b.json`, `patching_gemma2_2b.json`, `head_ko_qwen25_3b.json`, `retok_controls_qwen25_3b.json`
- `patching_layer_deltas.png`, `head_knockout_top.png`, `retokenization_deltas.png`
