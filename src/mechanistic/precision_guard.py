"""Precision and architecture guardrails for mechanistic probes.

- Forces ``attn_implementation="eager"`` for Gemma-2 models (their SDPA path
  is numerically unstable under activation hooking on consumer GPUs).
- Runs a 20-prompt FP16-vs-FP32 logit / residual-norm parity check to catch
  T4 FP16 overflow or NaNs before committing to full probe runs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Sequence

# Must be set before the first CUDA context is created; expandable segments
# drastically reduce fragmentation-driven OOMs across sequential model loads.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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


def _resolve_dtype(torch_dtype: Any) -> Any:
    """bf16 is unsupported on pre-Ampere GPUs (T4 = sm_75) — use fp16 there."""
    import torch  # noqa: PLC0415

    if torch_dtype == torch.bfloat16 and torch.cuda.is_available():
        caps = [torch.cuda.get_device_capability(i)
                for i in range(torch.cuda.device_count())]
        if caps and max(c[0] for c in caps) < 8:
            return torch.float16
    return torch_dtype


def _max_memory_map() -> dict:
    """VRAM per GPU (~90%) + CPU RAM (~85%) so accelerate never falls back
    to disk/meta offload on memory-tight Kaggle T4 nodes."""
    import os  # noqa: PLC0415
    import torch  # noqa: PLC0415

    max_memory: dict = {}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            total = torch.cuda.get_device_properties(i).total_memory
            max_memory[i] = int(total * 0.90)
    ram = 0
    try:
        import psutil  # noqa: PLC0415

        ram = psutil.virtual_memory().total
    except Exception:
        try:
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except Exception:
            ram = 0
    max_memory["cpu"] = int(ram * 0.85) if ram else 0
    return max_memory


def cleanup_gpu() -> None:
    """Release Python refs' GPU memory: gc + empty_cache + ipc_collect on
    every CUDA device. Call between model loads in long notebook runs."""
    import gc  # noqa: PLC0415
    import torch  # noqa: PLC0415

    gc.collect()
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()


def _assert_no_meta_params(model: Any) -> None:
    """Fail loudly if any parameter/buffer is still on the meta device —
    hooks and forwards cannot copy out of meta tensors."""
    bad = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    bad += [n for n, b in model.named_buffers() if b.device.type == "meta"]
    if bad:
        raise RuntimeError(
            f"{len(bad)} tensors still on meta device after load "
            f"(e.g. {bad[:3]}) — refusing to return an offloaded model."
        )


def _load_causal_lm(model_id: str, torch_dtype: Any, common: dict) -> Any:
    """Load a causal LM spread over all GPUs + CPU RAM (never meta/disk),
    degrading gracefully when accelerate is unavailable."""
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch_dtype, device_map="auto",
            max_memory=_max_memory_map(), **common
        )
    except (ImportError, ValueError):
        # accelerate missing or rejected the device map — fall back to a
        # plain load placed on the best available single device.
        import torch  # noqa: PLC0415

        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch_dtype, **common
        )
        target = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(target)
    _assert_no_meta_params(model)
    return model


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
    torch_dtype = _resolve_dtype(torch_dtype)
    if requires_eager_attention(model_id):
        kwargs.setdefault("attn_implementation", "eager")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if device_map is not None:
        kwargs.setdefault("max_memory", _max_memory_map())
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch_dtype, device_map=device_map, **kwargs
        )
        _assert_no_meta_params(model)
    else:
        common = dict(kwargs)
        model = _load_causal_lm(model_id, torch_dtype, common)
    model.eval()
    return model, tokenizer


@dataclass
class ParityReport:
    """Result of the FP16-vs-FP32 sanity comparison."""

    n_prompts: int
    reference_dtype: str = "fp32"
    fp32_skipped_reason: str = ""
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
    fp32_skipped = ""
    _cleanup = cleanup_gpu


    def _run_leg(dtype_name: str, dtype: Any) -> list[dict] | None:
        """Load + forward one dtype leg; returns per-prompt stats or None
        when the model cannot be held strictly (no meta tensors)."""
        model = None
        try:
            model = _load_causal_lm(model_id, dtype, common)
            model.eval()
            try:
                input_device = model.device
            except Exception:
                input_device = "cuda" if torch.cuda.is_available() else "cpu"
            stats = []
            for p in prompts:
                text = format_chat(tokenizer, p)
                ids = tokenizer(text, return_tensors="pt").to(input_device)
                stats.append(_forward_stats(model, ids["input_ids"]))
            return stats
        except (RuntimeError, MemoryError) as exc:
            # OOM or meta-tensor assert — caller decides whether to fall back.
            if "meta device" in str(exc) or "out of memory" in str(exc).lower():
                return None
            raise
        finally:
            del model
            _cleanup()

    cuda = torch.cuda.is_available()
    measured = torch.float16 if cuda else torch.float32
    results["fp16"] = _run_leg("fp16", measured)
    if results["fp16"] is None:
        raise RuntimeError(
            f"{model_id}: even the measurement dtype could not be loaded "
            "without meta offload — skipping parity for this model."
        )

    # Reference leg: prefer true FP32; on memory-tight nodes (7B/9B FP32
    # exceeds GPU+RAM without meta offload) fall back to BF16 as the
    # high-precision reference rather than leaving broken tensors behind.
    report = ParityReport(n_prompts=len(prompts))
    for ref_name, ref_dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        ref = _run_leg(ref_name, ref_dtype if cuda else torch.float32)
        if ref is not None:
            results[ref_name] = ref
            report.reference_dtype = ref_name
            break
        fp32_skipped = f"{ref_name} leg could not be held without meta offload"
    else:
        raise RuntimeError(
            f"{model_id}: no high-precision reference dtype (fp32/bf16) "
            "could be loaded without meta offload — skipping parity."
        )
    report.fp32_skipped_reason = fp32_skipped if report.reference_dtype != "fp32" else ""

    ref_key = report.reference_dtype
    for a, b in zip(results["fp16"], results[ref_key]):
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
