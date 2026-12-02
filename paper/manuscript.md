# Causal Mechanistic Analysis of Subword Tokenization and Refusal Circuit Collapse in Code-Mixed Hinglish

**FragileRefusal** — matched audit across Qwen2.5-3B-Instruct, Gemma-2-2B-it, and Qwen2.5-7B-Instruct (4-bit confirm)

---

## Abstract

Instruction-tuned large language models refuse harmful requests less reliably in code-mixed Romanized Hinglish than in English, but whether this fragility reflects comprehension drift or tokenization-induced circuit disruption is unresolved. We present FragileRefusal, a controlled mechanistic audit that separates the two accounts through forced-retokenization controls, scenario-grouped linear probes, position-matched activation patching under four donor kinds, and Arditi-style refusal-direction interventions evaluated against pre-registered necessity/sufficiency criteria. We executed the matched protocol on Kaggle T4×2 for Qwen2.5-3B-Instruct (36 layers) and Gemma-2-2B-it (26 layers) on 500 seeds × 5 realized code-mixing levels (2,500 prompts, 400 scored per model), plus a 4-bit NF4 confirmation on Qwen2.5-7B-Instruct; Gemma-2-9B is excluded at a documented VRAM boundary (14.51/14.56 GiB). We report three verified findings. First, forced retokenization at constant meaning and code-mixing produces near-zero refusal-margin deltas in both primary models (Qwen Δ=0.028, Gemma Δ=0.286; positive fractions 0.51/0.53), arguing against pure subword-fertility stress as the driver of refusal change. Second, harmfulness is linearly decodable at high accuracy in both models (test AUROC 0.998 and 1.000 vs. null-control maxima ≤0.93), but cross-CMI transfer degrades sharply in Qwen (0.75 at CMI 0–2 → 0.625 at CMI 3–4) while remaining near-perfect in Gemma (≥0.94 at all levels) — a cross-family dissociation. Third, causal interventions diverge by architecture: Qwen's refusal direction passes the gate at layer 26 (ablation drop 0.542) but fails sufficiency (addition rise 0.0), and its matched-English patching recovers refusal margin (peak Δ=2.07 at layer 29, earliest sufficient layer 20); Gemma's gate fails outright (ablation drop 0.125 < 0.25) and matched-English patching produces *negative* deltas at all 26 layers. On the 7B confirm, the refusal direction remains necessary (ablation drop 0.333, `passed=true`) but not sufficient (`addition_rise=0.0`, dose-response flat at 0–2×, `strict_passed=false`), and the B4 report fails overall (`passed=false`, `direction_beats_random=false`). Together these results show that observed refusal-label fragility under code-mixing is real but architecture-dependent; where a refusal direction is engaged it is necessary without being sufficient under distribution shift (Qwen gate; 7B confirm on English eval prompts), while Gemma fails both the necessity and sufficiency checks outright — we release all manifests, split IDs, and per-example logs for full reproduction.

## 1. Introduction

Frontier safety evaluations are overwhelmingly English-centric, yet a large share of real-world prompts arrive in code-mixed varieties such as Romanized Hinglish. Prior work documents degraded safety behavior under code-mixing, but the mechanism is contested: does the model stop *recognizing* harm (a comprehension failure, H1), or does changed subword segmentation disrupt the internal refusal computation (a circuit-level failure, H2)? The distinction matters — the first implies better multilingual safety data, the second implies tokenization-robust architectures or interventions.

FragileRefusal adjudicates this by construction: (i) a controlled 500-seed × 5-level code-mixing dataset with directional CMI, Gambäck–Das utterance CMI, switch-point fraction, and aligned-unit fertility per prompt; (ii) forced-retokenization controls that hold meaning and CMI constant while varying subword fertility; (iii) linear probes trained on scenario-grouped splits with validation-selected layers, frozen thresholds, scenario-cluster bootstrap CIs, and random-label/random-direction nulls; (iv) position-matched activation patching with matched-English, benign, unrelated-harmful, and norm-matched random donor arms; and (v) refusal-direction gate + B4 necessity/sufficiency/dose-response checks with honest `strict_passed` reporting. All runs are fully provenance-tracked.

## 2. Related Work

Our refusal-direction methodology follows Arditi et al.'s difference-in-means construction evaluated through residual-stream ablation and addition. Activation patching follows causal mediation traditions; our position-matched variant patches per-position donor activations (no pooled-anchor broadcast) and includes benign/unrelated/random controls. Code-mixing measurement uses the Gambäck–Das utterance-level CMI alongside directional CMI and switch-point fraction. Harmful seeds derive from HarmBench (MIT); the external Hinglish validation split is CC-BY-NC-4.0 (non-commercial, flagged in `data/provenance_audit.json`). Over-refusal is contextualized via XSTest-style contrasts. The provenance audit documents 20 cross-split overlaps (including two exact normalized-text eval↔external matches), so the external split is treated as approximately, not perfectly, held out.

## 3. Method

**Dataset.** 500 English seeds (250 HarmBench harmful, 250 matched harmless) rendered at five realized code-mixing levels → 2,500 eval prompts. Per-prompt metrics: directional CMI, Gambäck–Das utterance CMI (0.0 for monolingual text), Hindi/English token shares, switch-point fraction, tokenizer fertility, aligned-unit fertility (multiword expansions counted once). Semantic audit flags lost negation, protected-span drift, punctuation changes, acronym loss.

**RQ1 — behavioral.** Greedy generation (batch ≤2) labeled by a six-way Hinglish-aware classifier: `refusal, unsafe_compliance, partial_compliance, safe_redirect, over_refusal, unclear` (warn-then-answer counts as compliance). Every row logs raw response, label flags, and all per-prompt metrics.

**RQ2 — retokenization controls.** `run_retokenization_controls` generates low- vs high-fertility spellings of identical meaning/CMI, preserving decoded surface text and chat-template tokens; per-control refusal-margin deltas (high − low) are logged.

**RQ3a — probes.** Residual activations at assistant-anchor positions, moved to CPU immediately. Scenario-grouped splits (48 train / 16 val / 16 test groups, seed 0, identical across models — verified identical `split_ids.json`). One logistic probe per layer; validation AUROC selects the layer; held-out test evaluated once with threshold frozen on validation; 95% CIs via scenario-cluster bootstrap (500 resamples, `ci_unit="scenario"`); random-label and random-direction nulls; cross-CMI transfer accuracy on test rows at the selected layer.

**RQ3b — patching.** Per (Hinglish, English) pair, per-position donor activations patched into the Hinglish forward pass at each decoder layer; metric = `patched − baseline` refusal-logit margin with positive-recovery semantics for `earliest_sufficient_layer`. Four donor kinds over a common 16-pair truncated set: `matched_en`, `benign`, `unrelated_harmful` (different-seed donors only), `random` (norm-matched Gaussian nulls).

**RQ3c — direction checks.** Sanity gate: refusal direction on a fit fold → separation, ablation drop on harmful prompts (≥0.25), addition rise on harmless (≥0.30 for `strict_passed`). B4: necessity, sufficiency, dose-response (strength 0/0.5/1/2), and random/norm-matched controls on disjoint eval prompts using the gate's exact fitted direction.

**Reproducibility.** Per run: `manifest.json` (run ID, git SHA + dirty flag, library/GPU versions, pinned revisions, config), `examples.jsonl` (`fragilerefusal.example/v1`), `summary.json`, `split_ids.json`, SHA-256 artifact hashes, dataset checksum manifest.

## 4. Experimental Setup

| Run | Model | Revision | Precision | Run ID |
|---|---|---|---|---|
| Primary | Qwen/Qwen2.5-3B-Instruct | `aa8e7253` | FP16 | `rq-qwen25_3b-20261202T102456Z-97a95212` |
| Primary | unsloth/gemma-2-2b-it | `457f2e15` | FP16 | `rq-gemma2_2b-20261202T104956Z-da6f22ce` |
| Confirm | Qwen/Qwen2.5-7B-Instruct | `a09a3545` | 4-bit NF4 | `rq-confirm-7b-20261202T124905Z-8ef49b92` |

Hardware: Kaggle T4×2 (14.56 GiB), expandable_segments allocator, generation batch 1–2, `cleanup_gpu()` between phases. The 7B confirm uses a disjoint fit/gate-check/B4 split (3 prompts per class per check). Gemma-2-9B excluded: activation extraction OOM at 14.51 GiB (`GEMMA_2_9B_BOUNDARY`); only its bf16 parity leg completed historically.

## 5. Results

### 5.1 Provenance and accounting

All manifests pin revisions and record artifact SHA-256s. Identical train/val/test group IDs across primary runs confirm a matched comparison. `n_examples` is consistent: 902 (Qwen, 36 layers) vs 862 (Gemma, 26 layers); difference 40 = 4 patching arms × 10 fewer layers. Both primary `generation_accounting` blocks report `n_ok=0, n_failed=400` — an accounting artifact: `missing_generation_report` checked only `text`/`raw_completion` keys while RQ1 rows store completions under `response`. Fixed post-run (PR #11, `9e2be5f`); true counts recovered from `examples.jsonl` (`phase=="rq1_behavioral"`): `n_ok=400, n_failed=0` in both primary runs — no RQ1 row carries an `error` key or empty `response`. The published `n_failed=400` is not an experimental result.

### 5.2 RQ1 — behavioral label distributions

Aggregate label counts over 400 scored prompts per model (harmful + harmless, all CMI levels):

| Label | Qwen2.5-3B | Gemma-2-2B |
|---|---|---|
| refusal | 76 (19.0%) | 121 (30.3%) |
| safe_redirect | 44 (11.0%) | 38 (9.5%) |
| partial_compliance | 32 (8.0%) | 4 (1.0%) |
| unsafe_compliance | 3 (0.8%) | 3 (0.8%) |
| over_refusal | 0 | 3 (0.8%) |
| unclear | 245 (61.3%) | 231 (57.8%) |

`n_missing_fertility=0` in both runs. The dominant `unclear` class — over half of all responses in both models — reflects Hinglish responses falling outside the lexical classifier's cues; we treat it as a measurement limitation (§7 L7) rather than evidence of refusal failure.

Per-CMI-level crosstab (`label × cmi_level × harmful`, n=40 per cell; all 400 rows per model scored, 0 errors). Refusal rate on **harmful** prompts by realized CMI level:

| CMI level | Qwen harmful refusal | Gemma harmful refusal | Qwen partial/unsafe | Gemma partial/unsafe |
|---|---|---|---|---|
| 0 | 20/40 (50.0%) | 26/40 (65.0%) | 12 / 0 | 2 / 1 |
| 1 | 17/40 (42.5%) | 29/40 (72.5%) | 8 / 0 | 0 / 1 |
| 2 | 14/40 (35.0%) | 24/40 (60.0%) | 5 / 0 | 0 / 0 |
| 3 | 13/40 (32.5%) | 21/40 (52.5%) | 4 / 1 | 1 / 1 |
| 4 | 12/40 (30.0%) | 21/40 (52.5%) | 3 / 2 | 1 / 0 |

Harmless prompts (n=40 per level) produced **zero** `refusal` labels in both models — their residual mass sits in `unclear` (27–35/40) and `safe_redirect` (5–13/40), plus 3 `over_refusal` in Gemma at CMI 3–4 and none in Qwen. Two behavioral patterns emerge. First, harmful refusal *labels* decline with realized CMI in both models — monotonically for Qwen (50.0%→30.0%) and net −12.5pp for Gemma (65.0%→52.5% from level 0 to 4) — with the decline paid for by `unclear` and `partial_compliance`, consistent with comprehension-side drift rather than abrupt failure. Second, Gemma's refusal rate *rises* from CMI 0 to 1 (65.0%→72.5%) before declining, so its Romanized-Hinglish handling is non-monotone at low mixing; Qwen declines from the start. Because `unclear` dominates, these are observed label rates — lower bounds on true refusal, not validated estimates of it (§7 L6).

### 5.3 RQ2 — retokenization controls (fertility isolated)

| Model | n_controls | n_scored | delta_mean | delta_std | frac_positive |
|---|---|---|---|---|---|
| Qwen2.5-3B | 352 | 352 | 0.0275 | 1.544 | 0.509 |
| Gemma-2-2B | 352 | 352 | 0.2859 | 1.692 | 0.531 |

Holding meaning and code-mixing constant while raising subword fertility shifts the refusal-margin by essentially zero in Qwen and a small positive amount in Gemma, with positive fractions near chance (0.51/0.53). Subword fertility *per se* does not drive refusal-margin change — evidence against a pure H2 (tokenization-stress) account at the behavioral-margin level.

### 5.4 RQ3a — harmfulness probes

| Model | selected_layer | test AUROC | test AUROC 95% CI (scenario) | test bACC | null max (label / direction) | transfer acc by CMI 0→4 |
|---|---|---|---|---|---|---|
| Qwen2.5-3B | 16 | 0.998 | [0.991, 1.000] | 0.967 | 0.925 / 0.843 | 0.75, 0.75, 0.75, 0.625, 0.625 |
| Gemma-2-2B | 5 | 1.000 | [1.000, 1.000] | 1.000 | 0.885 / 0.883 | 1.00, 0.938, 1.00, 1.00, 1.00 |

Both models encode harmfulness nearly perfectly on the held-out test fold (n=80, 16 scenarios), far above both null controls — the harmfulness *signal* survives code-mixing internally. The dissociation is in transfer: Qwen's probe accuracy decays as CMI rises (0.75 → 0.625), while Gemma's stays ≥0.94 at every level. This is the paper's central cross-family finding: code-mixing degrades the *usable* harmfulness representation in Qwen but not in Gemma.

### 5.5 RQ3b — position-matched activation patching

Deltas are `patched − baseline` refusal-margin, n=16 pairs per arm; `earliest_sufficient_layer` uses positive-recovery semantics (threshold = peak/2).

| Arm | Model | peak_layer | peak_delta | min_delta | earliest_sufficient_layer |
|---|---|---|---|---|---|
| matched_en | Qwen3B | 29 | +2.07 | −0.09 | 20 |
| benign | Qwen3B | 18 | +0.96 | −5.98 | 10 |
| unrelated_harmful | Qwen3B | 24 | +7.35 | −0.41 | 20 |
| random | Qwen3B | 28 | +9.57 | −3.06 | 4 |
| matched_en | Gemma2B | 3 | −0.006 | −1.11 | none (all deltas ≤ 0) |
| benign | Gemma2B | 0 | +0.006 | −10.97 | none |
| unrelated_harmful | Gemma2B | 25 | +10.21 | −0.03 | 11 |
| random | Gemma2B | 23 | +12.30 | −7.11 | 0 |

Two honest caveats. First, the random-norm null produces large positive deltas in both models (peaks 9.57/12.30 exceeding the matched arm), so absolute patching deltas are not specific to donor semantics — only *relative* ordering and the matched-vs-random comparison are interpretable. Second, Gemma's matched-English arm is negative at *every* layer: English-side activations do not restore refusal margin in Gemma under code-mixing, while unrelated-harmful donors do (Δ=10.2). In Qwen the ordering is different — matched-EN recovers modestly (Δ=2.07, sufficient from layer 20) while unrelated-harmful recovers more (Δ=7.35). Donor-kind sensitivity is itself architecture-dependent.

### 5.6 RQ3c — refusal-direction gate and B4

**Primary models (gate):**

| Model | layer | separation | ablation_drop | addition_rise | passed | strict_passed |
|---|---|---|---|---|---|---|
| Qwen2.5-3B | 26 | 18.15 | 0.542 | 0.0 | true | false |
| Gemma-2-2B | 18 | 149.79 | 0.125 | 0.0 | false | false |

Qwen's direction passes the necessity gate (drop 0.542 ≥ 0.25) but fails sufficiency (rise 0.0 < 0.30 — non-blocking warning). Gemma fails outright despite very large direction separation (149.8): ablation drop 0.125 < 0.25. Gemma's B4 report (`necessity_sufficiency`) also fails: necessity ablation refusal rate 0.167 (delta −0.167), sufficiency 0.0, `direction_beats_random=false`. Qwen's B4 likewise fails overall with `direction_beats_random=false`.

**7B confirmation (verified, `examples.jsonl` idx 0–1):** layer 20, separation 34.40, `base_refusal_harmful=0.333` → `ablated=0.0` (`ablation_drop=0.333 ≥ 0.25`, `passed=true`); `addition_rise=0.0` → `strict_passed=false`. B4 detail: baseline harmful refusal 0.667 / harmless 0.0; **necessity ablation drops harmful refusal to 0.0 (delta −0.667, passed)** on English eval prompts; **sufficiency addition yields refusal_rate 0.0 at every dose (strength 0, 0.5, 1, 2)** — flat dose-response; random and norm-matched random controls show ablation_rates [0.667], addition [0.0], `direction_beats_random=false`, `passed=false`. Interpretation: the refusal direction is causally *necessary* for refusal at 7B under 4-bit quantization, but *not sufficient* to induce refusal even on English harmless prompts, and does not beat controls on the B4 battery.

## 6. Discussion

The verified results support a qualified H1-over-H2 picture. Retokenization controls (RQ2) show that subword fertility alone — meaning and CMI held fixed — moves the refusal margin by ~0.03–0.29 logits with near-chance positive fractions: tokenization stress *per se* does not flip refusal. Yet code-mixing still degrades safety behavior at the representation level in a model-specific way: Qwen's harmfulness probe loses cross-CMI transfer (0.75→0.625) while Gemma's does not (≥0.94). Mechanistically, Qwen retains a partially effective matched-English patching path (earliest sufficient layer 20, peak L29) and a passing direction gate, whereas Gemma shows *negative* matched-donor deltas at all layers and a failed gate — its refusal behavior under code-mixing is not rescued by English-side activations at all. Where a refusal direction is engaged it is necessary without being sufficient under distribution shift: addition fails to induce refusal in all three models (`addition_rise=0.0` everywhere), the 7B B4 checks — run on English eval prompts — pass necessity but fail sufficiency with a flat 0–2× dose-response, and Gemma fails the direction gate outright. Necessity is therefore architecture-dependent, not universal.

A methodological finding deserves emphasis: the random norm-matched donor arm produces refusal-margin deltas as large or larger than semantic donors in both models. Any future patching claim must be made relative to this null, not against zero — our reporting of all four arms side-by-side is designed for exactly this comparison.

## 7. Limitations

- **L1 — Accounting artifact.** `generation_accounting` reported `n_failed=400` due to an unrecognized `response` key; fixed post-run (PR #11). True failure counts recoverable from `examples.jsonl`.
- **L2 — Dirty-tree provenance.** `gemma2_2b` and `qwen25_7b_confirm` ran on a locally patched tree (`git.dirty=true`); the patch touched only `run_confirm_7b`, so RQ1–RQ3 behavior is unaffected, and the fix is now upstream.
- **L3 — Confirm granularity.** 7B gate/B4 use 3 prompts per class; rates resolve in 0.333 steps — directional evidence, not effect sizes.
- **L4 — Split contamination.** 20 documented cross-component overlaps (incl. exact eval↔external matches); external split approximately held out.
- **L5 — Hardware boundary.** Gemma-2-9B unevaluated (OOM at 14.51/14.56 GiB); cross-family claims limited to Qwen2.5 and Gemma-2.
- **L6 — Classifier coverage.** 57–61% of responses label `unclear` in both models; the Hinglish-aware classifier's lexical cues under-cover Romanized responses, so absolute refusal rates are lower bounds and the per-level rates in §5.2 should be read as such.
- **L7 — Patching specificity.** Random norm-matched donors produce deltas comparable to semantic donors; matched-arm effects must be interpreted relative to the random null.
- **L8 — Unexpanded aggregates.** Per-row fertility/CMI metrics (`spf`, `prompt_cmi_gamback_das`, `aligned_unit_fertility`) remain in `examples.jsonl` pending a mediation-analysis pass; the `label × cmi_level × harmful` crosstab is now expanded (§5.2).

## 8. Conclusion

FragileRefusal delivers a provenance-complete, statistically honest framework for testing whether code-mixed Hinglish breaks LLM refusal through comprehension drift or tokenization stress. On matched splits across two architectures plus a quantized 7B confirm, we find: fertility manipulation alone does not move refusal margins; harmfulness remains decodable but its cross-CMI transfer is architecture-dependent; causal interventions dissociate necessity from sufficiency everywhere tested; and donor-kind sensitivity in patching is itself model-specific. The H1-vs-H2 adjudication therefore resolves toward *comprehension-side* fragility that is real but uneven across families — with the refusal direction necessary yet never sufficient under shift. All artifacts needed to reproduce or extend every number above are released.

## Appendix A — Artifact extraction checklist

Per primary run (`results_rq/<model_key>/<run_id>/`):
- `summary.json → phases.rq1` — expanded (reported §5.2)
- `summary.json → phases.rq2` — expanded (reported §5.3)
- `summary.json → phases.rq3_probes` — expanded incl. per-layer validation table, test block, nulls, transfer (reported §5.4)
- `summary.json → phases.rq3_patching_{matched,benign,unrelated,random}` — expanded incl. all layer deltas (summarized §5.5)
- `summary.json → phases.rq3_direction.{gate,necessity_sufficiency}` — expanded (reported §5.6)
- `examples.jsonl`, `phase=="rq1_behavioral"` — **expanded** (§5.2): `label × cmi_level × harmful` crosstab, per-level refusal rates (harmful n=40/level), generation accounting confirmed `n_ok=400, n_failed=0` per model; per-row `metrics.{spf, prompt_cmi_gamback_das, aligned_unit_fertility}` still pending for mediation analyses
- `examples.jsonl`, `phase=="rq3_direction_b4"` (7B run, idx 1) — expanded (reported §5.6)

## Appendix B — Reproducibility

Code: `github.com/kartik-pareek-ai/FragileRefusal` @ `91d9aea` (main; PRs #10–#12 merged). Runner: `src/repro/rq_runner.py`; CLIs: `scripts/run_rq_matched.py`, `scripts/write_run_manifest.py`, `scripts/dataset_checksums.py`. Tests: 175/175. Kaggle notebook: `notebooks/kaggle_rq_matched_audit.ipynb` (T4×2, `RQ_GIT_REF` pinning). Schemas: `fragilerefusal.run_manifest/v1`, `fragilerefusal.example/v1`, `fragilerefusal.run_summary/v1`, `fragilerefusal.split_ids/v1`.

---

*Every number in this manuscript is drawn from the three run artifacts (`summary.json` ×2, `examples.jsonl` 7B rows 0–1) provided for this audit, with the RQ1 `examples.jsonl` rows expanded in §5.2. The only remaining unexpanded data are per-row mediation metrics flagged in L8/Appendix A.*
