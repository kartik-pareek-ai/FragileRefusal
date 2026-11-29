"""Re-export scoring and CMI utilities for the ``metrics`` import path."""

from .cmi import (  # noqa: F401
    compute_cmi,
    compute_cmi_report,
    compute_token_fertility,
    compute_token_fertility_report,
    load_hf_tokenizer,
    tokenize_language,
    word_count,
)
from .scoring import (  # noqa: F401
    accuracy,
    cosine_similarity,
    cmi_robustness_drop,
    exact_match,
    extract_final_answer,
    mean,
    ms_per_token,
    normalize_text,
    normalized_match,
)
