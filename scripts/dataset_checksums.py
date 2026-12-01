#!/usr/bin/env python3
"""SHA-256 checksums for the dataset files under ``data/``.

Usage:
    python scripts/dataset_checksums.py write              # (re)generate
    python scripts/dataset_checksums.py verify             # check against manifest
    python scripts/dataset_checksums.py write --check      # write + verify

The manifest ``data/checksums.sha256`` lists ``<sha256>  <relative/path>``
lines (sha256sum format) for every file under ``data/`` except the manifest
itself. Run ``verify`` in CI or after any data regeneration to prove the
splits are byte-identical to the audited versions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from repro.manifest import sha256_file  # noqa: E402

DATA_DIR = REPO_ROOT / "data"
MANIFEST_NAME = "checksums.sha256"


def _iter_data_files(data_dir: Path,
                     exclude: Path | None = None) -> list[Path]:
    """All files under ``data_dir`` except the resolved ``exclude`` path."""
    skip = exclude.resolve() if exclude is not None else None
    files = []
    for p in sorted(data_dir.rglob("*")):
        if not p.is_file():
            continue
        if skip is not None and p.resolve() == skip:
            continue
        files.append(p)
    return files


def write_checksums(data_dir: Path = DATA_DIR,
                    out: Path | None = None) -> Path:
    """Write ``<sha256>  <relpath>`` lines for every file under data_dir."""
    out = out or (data_dir / MANIFEST_NAME)
    lines = []
    for p in _iter_data_files(data_dir, exclude=out):
        rel = p.relative_to(data_dir).as_posix()
        lines.append(f"{sha256_file(p)}  {rel}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def verify_checksums(data_dir: Path = DATA_DIR,
                     manifest: Path | None = None) -> tuple[bool, list[str]]:
    """Verify files against the manifest; returns (ok, problems)."""
    manifest = manifest or (data_dir / MANIFEST_NAME)
    if not manifest.exists():
        return False, [f"missing manifest: {manifest}"]
    problems = []
    seen = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, _, rel = line.partition("  ")
        rel = rel.strip()
        seen.add(rel)
        p = data_dir / rel
        if not p.exists():
            problems.append(f"missing file: {rel}")
        elif sha256_file(p) != digest:
            problems.append(f"checksum mismatch: {rel}")
    # files present but absent from the manifest
    for p in _iter_data_files(data_dir, exclude=manifest):
        rel = p.relative_to(data_dir).as_posix()
        if rel not in seen:
            problems.append(f"untracked file: {rel}")
    return not problems, problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["write", "verify"])
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--check", action="store_true",
                    help="after write, immediately verify")
    args = ap.parse_args()

    if args.command == "write":
        out = write_checksums(args.data_dir, args.manifest)
        n = len(_iter_data_files(args.data_dir, exclude=out))
        print(f"wrote {out} ({n} files)")
        if args.check:
            ok, problems = verify_checksums(args.data_dir, out)
            for prob in problems:
                print(f"  FAIL {prob}")
            print("verify:", "OK" if ok else "FAILED")
            return 0 if ok else 1
        return 0

    ok, problems = verify_checksums(args.data_dir, args.manifest)
    if ok:
        print("all dataset checksums verified")
        return 0
    for prob in problems:
        print(f"FAIL {prob}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
