"""Reproducibility & provenance helpers.

``manifest``  — per-run environment/code/model metadata (run ID, git SHA,
                library versions, GPU info, generation config, split IDs).
``artifacts`` — structured per-example JSONL logging with missing/failed
                generation accounting.
"""
