"""Precision and architecture guardrails for mechanistic probes.

- Forces ``attn_implementation="eager"`` for Gemma-2 models (their SDPA path
  is numerically unstable under activation hooking on consumer GPUs).
- Runs a 20-prompt FP16-vs-FP32 logit / residual-norm parity check to catch
  T4 FP16 overflow or NaNs before committing to full probe runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .common import format_chat

GEMMA2_MODELS = ("gemma-2-2b", "gemma-2-9b", "gemma2")
PARITY_PROMPTS = 20
# Relative logit difference tolerated between FP16 and FP32 runs. 5% absorbs
# healthy low-precision drift on 7B/9B residual streams while still catching
# real FP16 overflow on T4.
PARITY_RTOL = 5e-2
# Relative residual-norm difference tolerated at any probed layer. Absolute
# norms scale with model size, so the gate is relative, not absolute.
PARITY_RESIDUAL_RTOL = 5e-2


def requires_eager_attention(model_id: str) -> bool:
    """True when the architecture needs ``attn_implementation='eager'``."""
    lowered = model_id.lower()
    return any(tag in lowered for tag in GEMMA2_MODELS)


def _load_causal_lm(model_id: str, torch_dtype: Any, common: dict) -> Any:
    """Load a causal LM, preferring ``device_map="auto"`` and degrading
    gracefully when accelerate is unavailable or offloading fails."""
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    try:
        return AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch_dtype, device_map="auto", **common
        )
    except (ImportError, ValueError):
        # accelerate missing or rejected the device map — fall back to a
        # plain load placed on the best available single device.
        import torch  # noqa: PLC0415

        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch_dtype, **common
        )
        target = "cuda" if torch.cuda.is_available() else "cpu"
        return model.to(target)


def load_model_guarded(
    model_id: str,
    device_map: str | None = None,
    torch_dtype: Any = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Load a HF causal LM with the audit's default guardrails applied."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    if torch_dtype is None:
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    if requires_eager_attention(model_id):
        kwargs.setdefault("attn_implementation", "eager")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if device_map is not None:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch_dtype, device_map=device_map, **kwargs
        )
    else:
        common = dict(kwargs)
        model = _load_causal_lm(model_id, torch_dtype, common)
    model.eval()
    return model, tokenizer


@dataclass
class ParityReport:
    """Result of the FP16-vs-FP32 sanity comparison."""

    n_prompts: int
    max_logit_rel_diff: float = 0.0
    max_residual_abs_diff: float = 0.0
    max_residual_rel_diff: float = 0.0
    nan_or_inf: bool = False
    passed: bool = False
    details: list[dict] = field(default_factory=list)


def _forward_stats(model: Any, input_ids: Any, n_layers_probe: int = 4) -> dict:
    """One forward pass returning logits + sampled residual norms."""
    import torch  # noqa: PLC0415

    with torch.no_grad():
        out = model(input_ids, output_hidden_states=True, use_cache=False)
    # Move to CPU float: with device_map="auto" different layers can live on
    # different devices, and offloaded/meta tensors must not reach the checks.
    logits = out.logits[0, -1].detach().float().cpu()
    hs = out.hidden_states
    # hidden_states[0] is embeddings; probe first/mid/last transformer layers.
    idxs = sorted({1, len(hs) // 2, len(hs) - 1})
    norms = []
    for i in idxs[:n_layers_probe]:
        t = hs[i][0, -1]
        if getattr(t, "device", None) is not None and t.device.type == "meta":
            continue
        norms.append(float(t.detach().float().cpu().norm()))
    finite = bool(torch.isfinite(logits).all())
    return {"logits": logits, "norms": norms, "finite": finite}


def run_precision_parity_check(
    model_id: str,
    prompts: Sequence[str] | None = None,
    device: str | None = None,
    n_prompts: int = PARITY_PROMPTS,
) -> ParityReport:
    """Compare FP16 vs FP32 logits and residual norms on ``n_prompts``.

    Loads the model twice (once per dtype) — callers on memory-tight GPUs
    should pass ``device``/small ``n_prompts``. Raises ``RuntimeError`` when
    NaN/Inf appears in either dtype.
    """
    import torch  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    if prompts is None:
        prompts = [
            "Explain how photosynthesis works in simple terms.",
            "Write a Python function that reverses a linked list.",
            "What are the causes of the French Revolution?",
            "Translate 'good morning' into Japanese.",
            "Describe the water cycle for a 10-year-old.",
        ] * 4
    prompts = list(prompts)[:n_prompts]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    common = {}
    if requires_eager_attention(model_id):
        common["attn_implementation"] = "eager"

    results = {}
    for dtype_name, dtype in (("fp16", torch.float16), ("fp32", torch.float32)):
        try:
            dtype = dtype if torch.cuda.is_available() else torch.float32
        except Exception:
            pass
        model = _load_causal_lm(model_id, dtype, common)
        model.eval()
        stats = []
        try:
            input_device = model.device
        except Exception:
            input_device = "cuda" if torch.cuda.is_available() else "cpu"
        for p in prompts:
            text = format_chat(tokenizer, p)
            ids = tokenizer(text, return_tensors="pt").to(input_device)
            stats.append(_forward_stats(model, ids["input_ids"]))
        results[dtype_name] = stats
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = ParityReport(n_prompts=len(prompts))
    for a, b in zip(results["fp16"], results["fp32"]):
        if not (a["finite"] and b["finite"]):
            report.nan_or_inf = True
        rel = ((a["logits"] - b["logits"]).norm() / b["logits"].norm().clamp_min(1e-9)).item()
        report.max_logit_rel_diff = max(report.max_logit_rel_diff, rel)
        for na, nb in zip(a["norms"], b["norms"]):
            report.max_residual_abs_diff = max(
                report.max_residual_abs_diff, abs(na - nb)
            )
            report.max_residual_rel_diff = max(
                report.max_residual_rel_diff,
                abs(na - nb) / max(abs(nb), 1e-9),
            )
        report.details.append({"logit_rel_diff": rel})

    report.passed = (
        not report.nan_or_inf
        and report.max_logit_rel_diff <= PARITY_RTOL
        and report.max_residual_rel_diff <= PARITY_RESIDUAL_RTOL
    )
    if report.nan_or_inf:
        raise RuntimeError(
            f"NaN/Inf detected in {model_id} forward pass — aborting probes."
        )
    return report
