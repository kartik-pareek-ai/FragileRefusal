"""Mechanistic-interpretability probes for the causal refusal audit.

Modules:
- ``precision_guard``: dtype/attention-implementation guardrails and a
  FP16-vs-FP32 parity check run before any full probe.
- ``sanity_gate``: Arditi-style refusal-direction sanity check that must
  pass before downstream experiments are trusted.
- ``probes``: refusal / control / random-null directions and a per-layer
  harmfulness probe with cross-lingual transfer evaluation.
- ``patching``: residual-stream activation patching aligned on fixed
  chat-template token positions, plus attention-head knockout.
"""

from . import patching, precision_guard, probes, reporting, sanity_gate  # noqa: F401
