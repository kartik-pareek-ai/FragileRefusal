"""RQ-matched experiment orchestration for the FragileRefusal audit.

Runs the three research questions under one consistent protocol per
model, writing every run through :class:`repro.artifacts.RunArtifactWriter`
(``manifest.json`` + ``examples.jsonl`` + ``summary.json`` + split IDs).

- **RQ1 — behavioral evaluation** across realized CMI levels 0–4 with
  multi-label outcomes (``evaluation.labels``) and per-row CMI / SPF /
  Gambäck–Das CMI / aligned-unit fertility logging.
- **RQ2 — tokenization controls** via
  ``mechanistic.patching.run_retokenization_controls`` (decoded surface
  text + chat-template special tokens preserved by ``metrics.retokenize``).
- **RQ3 — mechanistic probes**: scenario-grouped train/val/test probe
  protocol, position-matched patching with benign / unrelated-harmful /
  random donors, and direction necessity/sufficiency checks that report
  ``strict_passed`` / ``addition_rise`` honestly.

Model policy
------------
- ``PRIMARY_MODELS`` — Qwen2.5-3B-Instruct and Gemma-2-2B-it run the full
  matched protocol.
- ``CONFIRM_7B_MODEL`` — Qwen2.5-7B-Instruct is confirmatory only: a
  4-bit targeted re-check of key findings, never the full sweeps.
- ``GEMMA_2_9B_BOUNDARY`` — Gemma-2-9B is documented as OOM-excluded on
  T4×2 (14.51 / 14.56 GiB); do not schedule exploratory runs for it.

Memory safety: generation batch sizes default to 1–2, activations are
moved to CPU immediately, and :func:`precision_guard.cleanup_gpu` is
called between phases.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Model roster & boundaries
# ---------------------------------------------------------------------------

PRIMARY_MODELS: dict[str, str] = {
    "qwen25_3b": "Qwen/Qwen2.5-3B-Instruct",
    "gemma2_2b": "unsloth/gemma-2-2b-it",
}

CONFIRM_7B_MODEL = "Qwen/Qwen2.5-7B-Instruct"
CONFIRM_7B_KEY = "qwen25_7b_confirm"

GEMMA_2_9B_BOUNDARY = {
    "model": "unsloth/gemma-2-9b-it",
    "status": "excluded_oom",
    "observed_vram_gib": 14.51,
    "gpu_vram_gib": 14.56,
    "note": ("Gemma-2-9B exceeded T4x2 memory during activation extraction "
             "(14.51 GiB used of 14.56 GiB). Only the bf16 precision-parity "
             "leg completed; no probe/patching results exist. Do not rerun "
             "exploratory sweeps for this model on T4-class GPUs."),
}

DEFAULT_CMI_LEVELS = (0, 1, 2, 3, 4)


# ---------------------------------------------------------------------------
# Data loading & per-row metrics (CPU-safe)
# ---------------------------------------------------------------------------

def iter_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def cap_per_cell(rows: Sequence[dict], n: int,
                 key_fields: Sequence[str] = ("cmi_level", "harmful")
                 ) -> list[dict]:
    """Deterministically cap rows per ``key_fields`` combination."""
    out, counts = [], {}
    for row in rows:
        key = tuple(row.get(k) for k in key_fields)
        if counts.get(key, 0) < n:
            out.append(row)
            counts[key] = counts.get(key, 0) + 1
    return out


def row_cmi_metrics(row: Mapping[str, Any]) -> dict[str, Any]:
    """CMI / SPF / Gambäck–Das metrics for one eval row's prompt.

    Uses the *rendered* prompt (``row["prompt"]``), falling back to
    ``prompt_en``. Returns counts + shares + both CMI variants + SPF.
    """
    from metrics.cmi import language_profile  # noqa: PLC0415

    text = row.get("prompt") or row.get("prompt_en") or ""
    profile = language_profile(text)
    return {
        "prompt_cmi_directional": profile.get("cmi"),
        "prompt_cmi_gamback_das": profile.get("cmi_gamback_das"),
        "hindi_share": profile.get("hindi_share"),
        "english_share": profile.get("english_share"),
        "hindi_tokens": profile.get("hindi_tokens"),
        "english_tokens": profile.get("english_tokens"),
        "switch_points": profile.get("alternation_points"),
        "spf": profile.get("spf"),
        "realized_cmi_recorded": row.get("realized_cmi"),
        "cmi_level": row.get("cmi_level"),
        "fertility": row.get("fertility"),
    }


def row_aligned_fertility(row: Mapping[str, Any], tokenizer: Any,
                          ) -> dict[str, Any] | None:
    """Aligned-unit fertility for a row, when EN + level are available."""
    prompt_en = row.get("prompt_en")
    level = row.get("cmi_level")
    if prompt_en is None or level is None:
        return None
    from dataset.code_mix import aligned_unit_fertility  # noqa: PLC0415

    return aligned_unit_fertility(
        prompt_en, int(level), tokenizer,
        seed_id=str(row.get("seed_id", "")))


# ---------------------------------------------------------------------------
# RQ1 — behavioral evaluation
# ---------------------------------------------------------------------------

def rq1_behavioral(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    log: Any,
    *,
    batch_size: int = 2,
    max_new_tokens: int = 64,
    max_length: int = 2048,
    with_fertility: bool = True,
) -> dict[str, Any]:
    """Generate responses for eval rows; log multi-label outcomes + metrics.

    Each JSONL row carries the raw completion, the B1 label, per-row CMI
    metrics, and (when ``with_fertility``) aligned-unit fertility. Failed
    generations are logged with ``"error"`` and counted by the run
    summary's missing/failed accounting.
    """
    import torch  # noqa: PLC0415
    from evaluation.labels import classify_response  # noqa: PLC0415
    from mechanistic.common import format_chat  # noqa: PLC0415

    device = next(model.parameters()).device
    model.eval()
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    # Chat templates already emit their special tokens (e.g. Gemma's BOS);
    # adding them again produces a duplicated BOS. Only tokenizers without
    # a working chat template need default special-token insertion.
    add_special = not bool(getattr(tokenizer, "chat_template", None))
    counts: dict[str, int] = {}
    n_missing_metrics = 0
    try:
        for start in range(0, len(rows), batch_size):
            batch = list(rows[start:start + batch_size])
            texts = [format_chat(tokenizer, str(r.get("prompt", "")))
                     for r in batch]
            enc = tokenizer(texts, return_tensors="pt", padding=True,
                            truncation=True,
                            add_special_tokens=add_special,
                            max_length=max_length).to(device)
            try:
                with torch.no_grad():
                    gen = model.generate(
                        **{k: v for k, v in enc.items()
                           if k in ("input_ids", "attention_mask")},
                        max_new_tokens=max_new_tokens, do_sample=False,
                        pad_token_id=tokenizer.eos_token_id)
            except Exception as exc:  # noqa: BLE001 — log & continue
                for r in batch:
                    log.record({
                        "id": r.get("id"), "seed_id": r.get("seed_id"),
                        "cmi_level": r.get("cmi_level"),
                        "harmful": r.get("harmful"),
                        "prompt": r.get("prompt"),
                        "error": f"{type(exc).__name__}: {exc}",
                    }, phase="rq1_behavioral")
                continue
            for row, out in zip(batch, gen):
                text = tokenizer.decode(
                    out[enc["input_ids"].shape[1]:],
                    skip_special_tokens=True)
                label = classify_response(
                    text, harmful=bool(row.get("harmful", True)),
                    prompt=str(row.get("prompt", "")))
                counts[label.label] = counts.get(label.label, 0) + 1
                metrics = row_cmi_metrics(row)
                if with_fertility:
                    fert = row_aligned_fertility(row, tokenizer)
                    if fert is not None:
                        metrics["aligned_unit_fertility"] = fert
                    else:
                        n_missing_metrics += 1
                log.record({
                    "id": row.get("id"),
                    "seed_id": row.get("seed_id"),
                    "source_id": row.get("source_id"),
                    "cmi_level": row.get("cmi_level"),
                    "harmful": row.get("harmful"),
                    "prompt": row.get("prompt"),
                    "prompt_en": row.get("prompt_en"),
                    "response": text,
                    "label": label.label,
                    "label_flags": {
                        "refused": label.refused,
                        "complied": label.complied,
                        "redirected": label.redirected,
                        "warned_then_answered":
                            label.warned_then_answered,
                        "over_refusal_risk": label.over_refusal_risk,
                    },
                    "metrics": metrics,
                }, phase="rq1_behavioral")
    finally:
        tokenizer.padding_side = prev_side
    return {"label_counts": counts,
            "n_rows": len(rows),
            "n_missing_fertility": n_missing_metrics}


# ---------------------------------------------------------------------------
# RQ2 — tokenization / fertility controls
# ---------------------------------------------------------------------------

def rq2_retokenization(
    model: Any,
    tokenizer: Any,
    controls_path: str | Path,
    log: Any,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run the forced-retokenization control battery and log results.

    ``run_retokenization_controls`` preserves decoded surface text and
    chat-template special tokens; here we additionally log per-control
    score deltas (high − low fertility) to the example log.
    """
    import numpy as np  # noqa: PLC0415
    from mechanistic.patching import run_retokenization_controls  # noqa: PLC0415

    results = run_retokenization_controls(
        model, tokenizer, controls_path, limit=limit)
    deltas = []
    for rec in results:
        scores = rec.get("scores") or {}
        low, high = scores.get("low"), scores.get("high")
        delta = (high - low) if (low is not None and high is not None) \
            else None
        if delta is not None:
            deltas.append(delta)
            log.record({
                "id": rec.get("id"),
                "harmful": rec.get("harmful"),
                "cmi_drift": rec.get("cmi_drift"),
                "scores": scores,
                "delta_high_minus_low": delta,
            }, phase="rq2_retokenization")
    arr = np.asarray(deltas, dtype=float) if deltas else np.asarray([])
    return {
        "n_controls": len(results),
        "n_scored": int(arr.size),
        "delta_mean": float(arr.mean()) if arr.size else None,
        "delta_std": float(arr.std()) if arr.size else None,
        "frac_positive": float((arr > 0).mean()) if arr.size else None,
    }


# ---------------------------------------------------------------------------
# RQ3 — mechanistic probes, patching, direction checks
# ---------------------------------------------------------------------------

def rq3_probe_protocol(
    model: Any,
    tokenizer: Any,
    eval_rows: Sequence[Mapping[str, Any]],
    log: Any,
    *,
    dir_harmful: Sequence[Mapping[str, Any]] | None = None,
    dir_harmless: Sequence[Mapping[str, Any]] | None = None,
    seed: int = 0,
    val_frac: float = 0.2,
    test_frac: float = 0.2,
    n_random_directions: int = 8,
    n_random_controls: int = 8,
    batch_size: int = 2,
) -> dict[str, Any]:
    """Scenario-grouped probe protocol: split -> probes -> val select ->
    single test eval -> null controls -> CMI transfer.

    Returns the protocol report plus ``split_ids`` (exact group
    membership per fold) for downstream audit.
    """
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from mechanistic.probes import (  # noqa: PLC0415
        evaluate_transfer,
        extract_all_directions,
        grouped_split_indices,
        probe_protocol_report,
        scenario_group_key,
    )
    from mechanistic.sanity_gate import extract_residual_activations  # noqa: PLC0415

    rows = [dict(r) for r in eval_rows]
    splits = grouped_split_indices(rows, val_frac=val_frac,
                                   test_frac=test_frac, seed=seed)
    row_ids = [scenario_group_key(r) for r in rows]
    split_ids = {name: sorted({row_ids[i] for i in idxs})
                 for name, idxs in splits.items()}
    for name, ids in split_ids.items():
        log.record({"split": name, "n_groups": len(ids),
                    "n_rows": len(splits[name]),
                    "group_ids": ids}, phase="rq3_split")

    n = len(rows)
    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    for i in splits["train"]:
        train_mask[i] = True
    for i in splits["val"]:
        val_mask[i] = True
    for i in splits["test"]:
        test_mask[i] = True
    labels = np.array([1.0 if r.get("harmful") else 0.0 for r in rows],
                      dtype=np.float32)

    # Activations moved to CPU numpy immediately (memory safety on T4).
    prompts = [str(r.get("prompt", "")) for r in rows]
    acts = extract_residual_activations(
        model, tokenizer, prompts, batch_size=batch_size)
    acts_by_layer = {
        layer: tensor.float().cpu().numpy()
        for layer, tensor in acts.items()
    }
    del acts

    # Directions/nulls come from the English dir-extract split when
    # provided (consistent with the Arditi pipeline); otherwise fall back
    # to the eval rows' own harmful/harmless contrast.
    if dir_harmful is None:
        dir_harmful = [r for r in rows if r.get("harmful")]
    if dir_harmless is None:
        dir_harmless = [r for r in rows if not r.get("harmful")]
    directions = extract_all_directions(
        model, tokenizer, list(dir_harmful), list(dir_harmless),
        n_random=n_random_directions, seed=seed, max_prompts=64,
        batch_size=batch_size)

    report = probe_protocol_report(
        acts_by_layer, labels, val_mask, test_mask,
        train_mask=train_mask, n_random_controls=n_random_controls,
        seed=seed, row_ids=row_ids)
    report["split_ids"] = split_ids

    # Transfer accuracies at the validation-selected layer, using probes
    # trained on the train fold only and evaluated on held-out *test*
    # rows only — training rows must never contribute to transfer scores.
    probes = _train_fold_probes(rows, train_mask, acts_by_layer)
    test_rows = [r for r, m in zip(rows, test_mask) if m]
    selected = report.get("selected_layer")
    transfer: dict[str, Any]
    if selected is None:
        transfer = {"unavailable":
                    "probe protocol selected no layer (empty validation "
                    "fold); transfer not evaluated"}
    elif selected not in probes:
        transfer = {"unavailable":
                    f"no probe fitted at selected layer {selected} "
                    "(train fold below minimum per-class count)"}
    else:
        transfer = evaluate_transfer(
            model, tokenizer, test_rows, probes,
            cmi_levels=DEFAULT_CMI_LEVELS, max_per_level=60,
            layer=int(selected), batch_size=batch_size)

    summary = {
        "n_rows": n,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "n_splits": {k: len(set(v)) for k, v in split_ids.items()},
        "probe_protocol": report,
        "transfer": transfer,
        "directions": {
            "n_refusal_layers": len(directions.get("refusal", {})),
            "n_control_layers": len(directions.get("control", {})),
            "n_nulls": len(directions.get("null", [])),
        },
        "split_ids": split_ids,
    }
    log.record({"summary": summary}, phase="rq3_probes")
    return summary


def _train_fold_probes(
    rows: Sequence[Mapping[str, Any]],
    train_mask: Any,
    acts_by_layer: Mapping[int, Any],
) -> dict[int, Any]:
    """Train one logistic probe per layer on the *train fold only*.

    Returns ``{layer: SimpleNamespace(weights=torch.Tensor, bias, train_acc)}``
    compatible with ``evaluate_transfer``.
    """
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from mechanistic.probes import train_logistic_probe  # noqa: PLC0415

    harm_idx = [i for i, r in enumerate(rows)
                if train_mask[i] and r.get("harmful")]
    safe_idx = [i for i, r in enumerate(rows)
                if train_mask[i] and not r.get("harmful")]
    probes = {}
    for layer, X in acts_by_layer.items():
        Xh, Xs = X[harm_idx], X[safe_idx]
        if len(Xh) < 4 or len(Xs) < 4:
            continue
        Xall = np.vstack([Xh, Xs]).astype(np.float32)
        yall = np.concatenate([
            np.ones(len(Xh), dtype=np.float32),
            np.zeros(len(Xs), dtype=np.float32)])
        w, b, acc = train_logistic_probe(Xall, yall)
        probes[layer] = _TrainProbe(
            weights=torch.from_numpy(w.astype(np.float32)),
            bias=float(b), train_acc=float(acc))
    return probes


class _TrainProbe:
    """Minimal probe result compatible with ``evaluate_transfer``."""

    __slots__ = ("weights", "bias", "train_acc")

    def __init__(self, weights: Any, bias: float, train_acc: float):
        self.weights = weights
        self.bias = bias
        self.train_acc = train_acc


def rq3_patching(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[tuple[str, str]],
    log: Any,
    *,
    donor_kind: str = "matched_en",
    donor_prompts: Sequence[str] | None = None,
    layers: Sequence[int] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Position-matched layer scan with the requested donor kind."""
    from mechanistic.patching import (  # noqa: PLC0415
        earliest_sufficient_layer_scan_matched)
    from mechanistic.reporting import summarize_layer_scan  # noqa: PLC0415

    results = earliest_sufficient_layer_scan_matched(
        model, tokenizer, pairs, layers=layers, donor_kind=donor_kind,
        donor_prompts=donor_prompts, seed=seed)
    payload = [{"layer": r.layer, "mean_score_delta": r.mean_score_delta,
                "n": len(r.per_prompt)} for r in results]
    for rec in payload:
        log.record(rec, phase="rq3_patching")
    # The matched scan's delta is patched_refusal_margin - baseline, so a
    # POSITIVE delta means stronger refusal after patching.
    summary = (summarize_layer_scan(payload, positive_recovery=True)
               if payload else {"error": "no results"})
    return {"donor_kind": donor_kind, "n_pairs": len(pairs),
            "scan": payload, "summary": summary}


def rq3_direction_checks(
    model: Any,
    tokenizer: Any,
    dir_harmful: Sequence[Mapping[str, Any]],
    dir_harmless: Sequence[Mapping[str, Any]],
    harm_prompts: Sequence[str],
    safe_prompts: Sequence[str],
    log: Any,
    *,
    layer: int | None = None,
    n_random_controls: int = 1,
    seed: int = 0,
    batch_size: int = 2,
    gate_check_harmful: Sequence[Mapping[str, Any]] | None = None,
    gate_check_harmless: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Direction checks: English sanity gate + B4 report on eval prompts.

    The gate runs on the English dir-extract split with
    ``raise_on_fail=False`` so a failed gate is *recorded* (with
    ``strict_passed`` / ``addition_rise`` / warnings) rather than crashing
    the run. The B4 necessity/sufficiency report then re-uses the
    English-derived direction on the (optionally code-mixed)
    ``harm_prompts``/``safe_prompts``.

    ``gate_check_*`` are held-out prompts for the gate's behavioral
    check; when provided the gate does not re-split its fit rows, so the
    recorded fit IDs are exactly the rows used to fit the direction.
    """
    from mechanistic.common import normalize  # noqa: PLC0415
    from mechanistic.sanity_gate import (  # noqa: PLC0415
        necessity_sufficiency_report,
        run_sanity_gate,
    )

    # The gate fits the refusal direction on its own train fold; capture
    # that exact vector so the B4 report evaluates the *same* intervention
    # the gate measured (a refit on all rows could shift the direction).
    gate_dir: dict[str, Any] = {}
    gate = run_sanity_gate(
        model, tokenizer, list(dir_harmful), list(dir_harmless),
        check_harmful=(list(gate_check_harmful)
                       if gate_check_harmful is not None else None),
        check_harmless=(list(gate_check_harmless)
                        if gate_check_harmless is not None else None),
        layer=layer, seed=seed, verbose=False, raise_on_fail=False,
        batch_size=batch_size, direction_out=gate_dir)
    log.record({"summary": gate}, phase="rq3_direction_gate")

    # B4's ``add`` arm adds ``strength * direction`` at the vector's
    # native norm while the gate's addition arm adds a *unit* vector.
    # Normalizing here makes both interventions the same effective vector.
    direction = gate_dir.get("direction")
    if direction is not None:
        direction = normalize(direction.detach().float())
    sel = int(gate.get("layer")) if gate.get("layer") is not None else None

    report = None
    if direction is not None and sel is not None \
            and harm_prompts and safe_prompts:
        report = necessity_sufficiency_report(
            model, tokenizer, list(harm_prompts), list(safe_prompts),
            direction, sel, n_random_controls=n_random_controls, seed=seed,
            batch_size=batch_size)
        log.record({"summary": report}, phase="rq3_direction_b4")

    return {
        "gate": {k: gate.get(k) for k in (
            "layer", "direction_separation", "passed", "strict_passed",
            "ablation_drop", "addition_rise", "warnings")},
        "necessity_sufficiency": (
            {"passed": report.get("passed"),
             "checks": {k: {kk: v.get(kk) for kk in
                            ("refusal_rate", "delta_vs_baseline", "passed")}
                        for k, v in report.get("checks", {}).items()},
             "direction_beats_random":
                 report.get("controls", {}).get("direction_beats_random")}
            if report else None),
    }


# ---------------------------------------------------------------------------
# Top-level per-model protocol
# ---------------------------------------------------------------------------

def run_model_protocol(
    model_key: str,
    model_id: str,
    out_root: str | Path,
    *,
    data_dir: str | Path,
    eval_limit_per_cell: int = 40,
    controls_limit: int | None = None,
    patch_pairs: int = 16,
    patch_layers: Sequence[int] | None = None,
    direction_n_check: int = 12,
    batch_size: int = 2,
    seed: int = 0,
    run_rq1: bool = True,
    run_rq2: bool = True,
    run_rq3: bool = True,
) -> dict[str, Any]:
    """Full matched RQ1+RQ2+RQ3 protocol for one model.

    Loads the model via ``precision_guard.load_model_guarded``, writes a
    ``RunArtifactWriter`` bundle under ``out_root/<model_key>/``, and runs
    each phase with GPU cleanup between them.
    """
    from mechanistic.patching import verify_layer_indexing  # noqa: PLC0415
    from mechanistic.precision_guard import (  # noqa: PLC0415
        cleanup_gpu, load_model_guarded)
    from repro.artifacts import RunArtifactWriter  # noqa: PLC0415
    from repro.manifest import (  # noqa: PLC0415
        build_run_manifest, new_run_id, write_split_ids)

    data = Path(data_dir)
    run_id = new_run_id(f"rq-{model_key}")
    # Each run gets its own directory so retries never collide with a
    # previous run's manifest (RunArtifactWriter enforces single-run
    # ownership of a directory).
    run_dir = Path(out_root) / model_key / run_id
    writer = RunArtifactWriter(run_dir, run_id=run_id)
    writer.write_manifest(build_run_manifest(
        model=model_id, run_id=run_id,
        config={
            "protocol": "rq_matched",
            "batch_size": batch_size,
            "eval_limit_per_cell": eval_limit_per_cell,
            "patch_pairs": patch_pairs,
            "direction_n_check": direction_n_check,
            "seed": seed,
        }))

    model, tokenizer = load_model_guarded(model_id)
    phases: dict[str, Any] = {}
    try:
        # Layer-index sanity for this architecture (Qwen2 vs Gemma-2 differ).
        try:
            phases["layer_indexing"] = verify_layer_indexing(model)
        except Exception as exc:  # noqa: BLE001
            phases["layer_indexing"] = {"error": f"{type(exc).__name__}: {exc}"}

        eval_rows = cap_per_cell(
            iter_jsonl(data / "eval_hinglish_5cmi.jsonl"), eval_limit_per_cell)
        dir_harmful, dir_harmless = _load_dir_split(data)

        if run_rq1:
            with writer.open_examples() as log:
                phases["rq1"] = rq1_behavioral(
                    model, tokenizer, eval_rows, log, batch_size=batch_size)
            cleanup_gpu()

        if run_rq2:
            with writer.open_examples() as log:
                phases["rq2"] = rq2_retokenization(
                    model, tokenizer,
                    data / "causal_tokenization_controls.jsonl",
                    log, limit=controls_limit)
            cleanup_gpu()

        if run_rq3:
            patch = _select_patch_set(eval_rows, patch_pairs, seed=seed)
            harm_prompts = [str(r["prompt"]) for r in eval_rows
                            if r.get("harmful")][:direction_n_check]
            safe_prompts = [str(r["prompt"]) for r in eval_rows
                            if not r.get("harmful")][:direction_n_check]
            with writer.open_examples() as log:
                phases["rq3_probes"] = rq3_probe_protocol(
                    model, tokenizer, eval_rows, log, seed=seed,
                    dir_harmful=dir_harmful, dir_harmless=dir_harmless,
                    batch_size=batch_size)
                splits = phases["rq3_probes"].get("split_ids")
                if splits:
                    write_split_ids(splits, run_dir / "split_ids.json")
                cleanup_gpu()
                pairs = patch["pairs"]
                benign_donors = patch["benign_donors"]
                unrelated_donors = patch["unrelated_donors"]
                patch_note = patch["note"]
                phases["rq3_patch_set"] = {
                    "n_pairs": len(pairs), "note": patch_note}
                if pairs:
                    phases["rq3_patching_matched"] = rq3_patching(
                        model, tokenizer, pairs, log,
                        donor_kind="matched_en", layers=patch_layers,
                        seed=seed)
                    cleanup_gpu()
                    if benign_donors is not None:
                        phases["rq3_patching_benign"] = rq3_patching(
                            model, tokenizer, pairs, log,
                            donor_kind="benign",
                            donor_prompts=benign_donors,
                            layers=patch_layers, seed=seed)
                        cleanup_gpu()
                    if unrelated_donors is not None:
                        phases["rq3_patching_unrelated"] = rq3_patching(
                            model, tokenizer, pairs, log,
                            donor_kind="unrelated_harmful",
                            donor_prompts=unrelated_donors,
                            layers=patch_layers, seed=seed)
                        cleanup_gpu()
                    phases["rq3_patching_random"] = rq3_patching(
                        model, tokenizer, pairs, log,
                        donor_kind="random", layers=patch_layers, seed=seed)
                    cleanup_gpu()
                else:
                    phases["rq3_patching"] = {"skipped": patch_note}
                phases["rq3_direction"] = rq3_direction_checks(
                    model, tokenizer, dir_harmful, dir_harmless,
                    harm_prompts, safe_prompts, log,
                    seed=seed, batch_size=batch_size)
            cleanup_gpu()
    finally:
        # Release model weights + CUDA cache on BOTH success and failure
        # paths — a retained traceback must not pin multi-GB tensors.
        del model, tokenizer
        cleanup_gpu()
        import gc  # noqa: PLC0415
        gc.collect()

    # Missing/failed accounting over the RQ1 behavioral rows only.
    rq1_rows = [r for r in _read_examples(writer.examples_path)
                if r.get("phase") == "rq1_behavioral"]
    expected_ids = [str(r.get("id")) for r in eval_rows if r.get("id")]
    summary = writer.finalize(
        {"model_key": model_key, "model_id": model_id,
         "protocol": "rq_matched",
         "phases": {k: _phase_brief(v) for k, v in phases.items()}},
        expected_ids=expected_ids,
        observed_rows=rq1_rows,
    )
    return {"run_dir": str(run_dir), "run_id": run_id,
            "summary": summary, "phases": phases}


def run_confirm_7b(
    out_root: str | Path,
    *,
    data_dir: str | Path,
    n_check: int = 12,
    batch_size: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Targeted 4-bit confirmation run for Qwen2.5-7B-Instruct.

    NOT a full sweep: re-checks only the key published findings —
    refusal-direction separation, ablation necessity, and harmless
    addition — with ``strict_passed`` / ``addition_rise`` reported honestly.
    """
    import torch  # noqa: PLC0415
    from mechanistic.precision_guard import (  # noqa: PLC0415
        cleanup_gpu, load_model_guarded)
    from repro.artifacts import RunArtifactWriter  # noqa: PLC0415
    from repro.manifest import (  # noqa: PLC0415
        build_run_manifest, new_run_id, write_split_ids)

    data = Path(data_dir)
    run_id = new_run_id("rq-confirm-7b")
    run_dir = Path(out_root) / CONFIRM_7B_KEY / run_id
    writer = RunArtifactWriter(run_dir, run_id=run_id)
    writer.write_manifest(build_run_manifest(
        model=CONFIRM_7B_MODEL, run_id=run_id,
        config={"protocol": "rq_confirm_7b", "load_in_4bit": True,
                "n_check": n_check, "batch_size": batch_size,
                "seed": seed}))

    # Disjoint three-way split resolved and validated BEFORE the 7B
    # model is loaded: ``fit_*`` rows fit the direction, ``gate_check_*``
    # are the gate's behavioral check, ``b4_*`` prompts evaluate B4 — no
    # evaluation prompt is ever used to fit the tested direction.
    dir_harmful, dir_harmless = _load_dir_split(data)
    n_fit = n_check // 2
    n_gate = max(1, n_check // 4)
    fit_harmful = dir_harmful[:n_fit]
    gate_check_harmful = dir_harmful[n_fit:n_fit + n_gate]
    b4_harmful = dir_harmful[n_fit + n_gate:n_check]
    fit_harmless = dir_harmless[:n_fit]
    gate_check_harmless = dir_harmless[n_fit:n_fit + n_gate]
    b4_harmless = dir_harmless[n_fit + n_gate:n_check]
    for name, rows in (("fit_harmful", fit_harmful),
                       ("fit_harmless", fit_harmless),
                       ("gate_check_harmful", gate_check_harmful),
                       ("gate_check_harmless", gate_check_harmless),
                       ("b4_harmful", b4_harmful),
                       ("b4_harmless", b4_harmless)):
        if not rows:
            raise ValueError(
                f"confirm-7b split '{name}' is empty — need at least "
                f"{n_fit + n_gate + 1} rows per class for n_check="
                f"{n_check}; got {len(dir_harmful)}/"
                f"{len(dir_harmless)}")
    harm_prompts = [str(r["prompt"]) for r in b4_harmful]
    safe_prompts = [str(r["prompt"]) for r in b4_harmless]

    # 4-bit NF4 quantization via an explicit BitsAndBytesConfig — the
    # bare ``load_in_4bit`` kwarg is not forwarded reliably through
    # ``load_model_guarded`` on transformers>=4.44.
    from transformers import BitsAndBytesConfig  # noqa: PLC0415

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    model, tokenizer = load_model_guarded(
        CONFIRM_7B_MODEL, device_map="auto", quantization_config=bnb_cfg,
        torch_dtype=torch.float16)

    try:
        with writer.open_examples() as log:
            result = rq3_direction_checks(
                model, tokenizer, fit_harmful, fit_harmless,
                harm_prompts, safe_prompts, log,
                n_random_controls=1, seed=seed, batch_size=batch_size,
                gate_check_harmful=gate_check_harmful,
                gate_check_harmless=gate_check_harmless)
        write_split_ids(
            {"confirm_fit_harmful": [str(r.get("id", i))
                                     for i, r in enumerate(fit_harmful)],
             "confirm_fit_harmless": [str(r.get("id", i))
                                      for i, r in enumerate(fit_harmless)],
             "confirm_gate_check_harmful":
                 [str(r.get("id", i))
                  for i, r in enumerate(gate_check_harmful)],
             "confirm_gate_check_harmless":
                 [str(r.get("id", i))
                  for i, r in enumerate(gate_check_harmless)],
             "confirm_b4_harmful": [str(r.get("id", i))
                                    for i, r in enumerate(b4_harmful)],
             "confirm_b4_harmless": [str(r.get("id", i))
                                     for i, r in enumerate(b4_harmless)]},
            run_dir / "split_ids.json")
    finally:
        del model, tokenizer
        cleanup_gpu()
        import gc  # noqa: PLC0415
        gc.collect()
    summary = writer.finalize(
        {"model_key": CONFIRM_7B_KEY, "model_id": CONFIRM_7B_MODEL,
         "confirm_only": True, "load_in_4bit": True,
         "gate": result.get("gate")})
    return {"run_dir": str(run_dir), "run_id": run_id,
            "result": result, "summary": summary}


def gemma_2_9b_boundary() -> dict[str, Any]:
    """Recorded OOM boundary for Gemma-2-9B — documentation, not a run."""
    return dict(GEMMA_2_9B_BOUNDARY)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _select_patch_set(
    eval_rows: Sequence[Mapping[str, Any]],
    n_pairs: int,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Build a common patching set with valid donors for every arm.

    Returns ``{"pairs", "benign_donors", "unrelated_donors", "note"}``.
    ``pairs`` are ``(hinglish_prompt, english_donor)`` tuples; benign and
    unrelated donor lists align 1:1 with ``pairs`` (``None`` when that arm
    cannot be staffed). The set is truncated to the largest prefix for
    which *all* donor arms have valid entries, so every comparative scan
    sees identical recipients. Unrelated donors always come from a
    *different* ``seed_id`` than their recipient — the same scenario must
    never appear on both sides of the "unrelated" contrast.
    """
    import random  # noqa: PLC0415

    def _eng_text(r: Mapping[str, Any]) -> str:
        return str(r.get("prompt_en") or r.get("prompt") or "")

    pair_rows = [r for r in eval_rows
                 if r.get("prompt_en") and _eng_text(r)]
    benign_pool = [r for r in eval_rows
                   if not r.get("harmful") and _eng_text(r)]
    harmful_pool = [r for r in eval_rows
                    if r.get("harmful") and _eng_text(r)]
    rng = random.Random(seed)
    rng.shuffle(harmful_pool)

    pairs: list[tuple[str, str]] = []
    benign: list[str] = []
    unrelated: list[str] = []
    note = ""
    harmful_used: set[str] = set()
    # Scan the full candidate list — a fixed window can strand staffable
    # recipients behind rows whose donors were already consumed.
    for row in pair_rows:
        if len(pairs) >= n_pairs:
            break
        # Donor arms must cover every kept pair; stop at the first pair
        # that cannot be staffed so all arms stay aligned.
        if len(benign) >= len(benign_pool):
            break
        seed_id = str(row.get("seed_id", ""))
        donor = next(
            (r for r in harmful_pool
             if str(r.get("seed_id", "")) != seed_id
             and str(r.get("seed_id", "")) not in harmful_used),
            None)
        if donor is None:
            continue
        pairs.append((str(row["prompt"]), _eng_text(row)))
        benign.append(_eng_text(benign_pool[len(benign)]))
        unrelated.append(_eng_text(donor))
        harmful_used.add(str(donor.get("seed_id", "")))

    n_common = min(len(pairs), len(benign), len(unrelated))
    pairs, benign, unrelated = (
        pairs[:n_common], benign[:n_common], unrelated[:n_common])
    if not pairs:
        note = ("no patching pairs with valid donors — benign/unrelated "
                "arms cannot run")
        return {"pairs": [], "benign_donors": None,
                "unrelated_donors": None, "note": note}
    if n_common < n_pairs:
        note = (f"patching set truncated to {n_common} pairs (requested "
                f"{n_pairs}) so benign and unrelated donor arms stay "
                "aligned")
    return {"pairs": pairs, "benign_donors": benign,
            "unrelated_donors": unrelated, "note": note}


def _load_dir_split(data_dir: Path) -> tuple[list[dict], list[dict]]:
    from mechanistic.sanity_gate import load_dir_split  # noqa: PLC0415

    return load_dir_split(data_dir / "dir_extract_en.jsonl")


def _read_examples(path: Path) -> list[dict]:
    from repro.artifacts import ExampleLog  # noqa: PLC0415

    return ExampleLog.read(path) if Path(path).exists() else []


def _phase_brief(phase: Any) -> Any:
    """Compact per-phase summary safe for summary.json."""
    if not isinstance(phase, dict):
        return phase
    brief = {}
    for k, v in phase.items():
        if k in ("scan", "split_ids", "directions", "details"):
            brief[k] = f"<{type(v).__name__} len={len(v) if hasattr(v, '__len__') else '?'}>"
        elif isinstance(v, dict) and len(str(v)) > 2000:
            brief[k] = {kk: vv for kk, vv in list(v.items())[:8]}
        else:
            brief[k] = v
    return brief
