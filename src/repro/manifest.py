"""Run-manifest provenance: one JSON record per experiment run.

Every mechanistic/behavioral run should start by building a manifest via
:func:`build_run_manifest` and saving it next to the run outputs. The
manifest pins the code state (git SHA + dirty flag), the environment
(library versions, GPU), the model/tokenizer revisions, the generation
config, and the exact scenario/seed IDs used — enough to reproduce or
audit the run later.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "fragilerefusal.run_manifest/v1"

#: Libraries whose versions are recorded for provenance.
_TRACKED_PACKAGES = (
    "torch",
    "transformers",
    "numpy",
    "scikit-learn",
    "pandas",
    "sentence-transformers",
    "matplotlib",
    "tqdm",
)


def new_run_id(prefix: str = "run", *, seed: int | None = None) -> str:
    """Unique run identifier: UTC timestamp + short random suffix."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if seed is not None:
        rng = __import__("random").Random(seed)
        suffix = f"{rng.getrandbits(32):08x}"
    else:
        suffix = uuid.uuid4().hex[:8]
    return f"{prefix}-{stamp}-{suffix}"


def git_info(cwd: str | os.PathLike | None = None) -> dict[str, Any]:
    """Git commit SHA + dirty flag for the repo containing ``cwd``.

    Returns ``{"commit": None, "dirty": None}`` outside a git checkout or
    when git is unavailable — never raises.
    """
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd,
            capture_output=True, text=True, timeout=10,
        )
        if sha.returncode != 0:
            return {"commit": None, "dirty": None}
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd,
            capture_output=True, text=True, timeout=10,
        )
        return {
            "commit": sha.stdout.strip(),
            "dirty": bool(dirty.stdout.strip()),
        }
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def library_versions() -> dict[str, str | None]:
    """Installed versions of tracked packages (``None`` if absent)."""
    out: dict[str, str | None] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    out["python"] = platform.python_version()
    return out


def gpu_info() -> list[dict[str, Any]] | None:
    """CUDA device inventory, or ``None`` on CPU-only machines."""
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return []
    return [
        {
            "index": i,
            "name": torch.cuda.get_device_name(i),
            "capability": list(torch.cuda.get_device_capability(i)),
            "vram_gib": round(
                torch.cuda.get_device_properties(i).total_memory / 2**30, 2),
        }
        for i in range(torch.cuda.device_count())
    ]


def model_revision(model: str | None,
                   revision: str | None = None) -> str | None:
    """Resolve a HF repo id to its pinned commit SHA.

    ``revision`` short-circuits the lookup (use when the caller already
    knows the exact revision, e.g. a local path or tag). Returns ``None``
    for local paths or when the hub is unreachable — never raises.
    """
    if revision:
        return revision
    if not model:
        return None
    # Local path heuristics: absolute/prefixed paths or anything that
    # exists on disk — HF repo ids never start with these prefixes.
    if (model.startswith(("/", "./", "../", "~", ".\\", "..\\"))
            or "\\" in model or os.path.exists(model)):
        return f"local:{model}"
    try:
        from huggingface_hub import model_info  # noqa: PLC0415
        return model_info(model).sha
    except Exception:  # noqa: BLE001 — provenance must never crash a run
        return None


def build_run_manifest(
    *,
    model: str | None = None,
    tokenizer: str | None = None,
    revision: str | None = None,
    run_id: str | None = None,
    config: Mapping[str, Any] | None = None,
    splits: Mapping[str, Sequence[str]] | None = None,
    extra: Mapping[str, Any] | None = None,
    cwd: str | os.PathLike | None = None,
) -> dict[str, Any]:
    """Assemble the run manifest dict (not yet written to disk).

    ``config`` holds generation/intervention parameters (max_new_tokens,
    batch size, strengths, layer, seed, ...); ``splits`` maps split names
    to the exact scenario/seed IDs used (``{"train": [...], "test": [...]}``).
    """
    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "run_id": run_id or new_run_id(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info(cwd),
        "environment": {
            "platform": platform.platform(),
            "libraries": library_versions(),
            "gpu": gpu_info(),
        },
        "model": {
            "name": model,
            "tokenizer": tokenizer or model,
            "revision": model_revision(model, revision),
        },
    }
    if config:
        manifest["config"] = dict(config)
    if splits:
        manifest["splits"] = {
            name: [str(i) for i in ids] for name, ids in splits.items()
        }
        manifest["splits"]["__counts__"] = {
            name: len(ids) for name, ids in splits.items()
        }
    if extra:
        manifest["extra"] = dict(extra)
    return manifest


def save_run_manifest(manifest: Mapping[str, Any],
                      path: str | os.PathLike) -> Path:
    """Write a manifest dict to ``path`` as indented JSON; returns the path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False,
                            default=str),
                 encoding="utf-8")
    return p


def write_split_ids(splits: Mapping[str, Sequence[str]],
                    path: str | os.PathLike) -> Path:
    """Save exact train/val/test scenario or seed IDs for audit."""
    payload = {
        "schema": "fragilerefusal.split_ids/v1",
        "splits": {name: [str(i) for i in ids]
                   for name, ids in splits.items()},
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                 encoding="utf-8")
    return p


def sha256_file(path: str | os.PathLike,
                chunk_size: int = 1 << 20) -> str:
    """Streaming SHA-256 hex digest of a file."""
    import hashlib  # noqa: PLC0415

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()
