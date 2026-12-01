"""Structured per-example run artifacts.

:class:`ExampleLog` appends one JSON object per generated example to a
JSONL file — every row carries the run ID and a schema tag so artifacts
from different runs can be merged/audited unambiguously.

:class:`RunArtifactWriter` bundles the standard outputs of one run into
a directory::

    <run_dir>/
        manifest.json     # build_run_manifest() output
        examples.jsonl    # one row per example (optional)
        summary.json      # counters + aggregates written by finalize()

``finalize`` computes missing/failed generation accounting against an
expected ID set via :func:`evaluation.stats.missing_generation_report`,
so failed generations are always visible in the summary rather than
silently dropped.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .manifest import save_run_manifest, sha256_file

EXAMPLE_SCHEMA = "fragilerefusal.example/v1"
SUMMARY_SCHEMA = "fragilerefusal.run_summary/v1"


class ExampleLog:
    """Append-only JSONL log of per-example records for one run."""

    def __init__(self, path: str | Path, run_id: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self._fh = open(self.path, "a", encoding="utf-8")
        self.n_written = 0

    def record(self, record: Mapping[str, Any], *, idx: int | None = None,
               **extra: Any) -> dict[str, Any]:
        """Append ``record`` as one JSONL row; returns the stored row."""
        # run_id/schema/idx are authoritative — user fields cannot override
        # the logger's provenance.
        row = {
            **dict(record),
            **extra,
            "schema": EXAMPLE_SCHEMA,
            "run_id": self.run_id,
            "idx": self.n_written if idx is None else idx,
        }
        self._fh.write(json.dumps(row, ensure_ascii=False, default=str)
                       + "\n")
        self._fh.flush()
        self.n_written += 1
        return row

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "ExampleLog":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @staticmethod
    def read(path: str | Path) -> list[dict[str, Any]]:
        """Read a JSONL example log back into a list of dicts."""
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows


class RunArtifactWriter:
    """Standard per-run artifact bundle (manifest + examples + summary)."""

    def __init__(self, run_dir: str | Path, *, run_id: str):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.manifest_path = self.run_dir / "manifest.json"
        self.examples_path = self.run_dir / "examples.jsonl"
        self.summary_path = self.run_dir / "summary.json"
        self._log: ExampleLog | None = None

    # -- run-dir ownership -------------------------------------------------

    def _artifact_owner(self, path: Path) -> str | None:
        """run_id recorded in a JSON artifact, or None if unreadable."""
        try:
            return json.loads(path.read_text(encoding="utf-8")).get("run_id")
        except (OSError, json.JSONDecodeError, AttributeError):
            return None

    def _check_ownership(self) -> None:
        """Reject reuse of a run directory owned by a different run_id.

        Ownership is taken from whichever artifacts already exist —
        manifest.json, the first examples.jsonl row, or summary.json —
        so summary-only runs are protected too.
        """
        owners = set()
        for p in (self.manifest_path, self.summary_path):
            if p.exists():
                owner = self._artifact_owner(p)
                if owner:
                    owners.add(owner)
        if self.examples_path.exists():
            try:
                with open(self.examples_path, encoding="utf-8") as fh:
                    first = json.loads(fh.readline())
                owner = first.get("run_id")
            except (OSError, json.JSONDecodeError):
                owner = None
            if owner:
                owners.add(owner)
        foreign = owners - {self.run_id}
        if foreign:
            raise ValueError(
                f"run_dir {self.run_dir} already contains artifacts for "
                f"run_id {sorted(foreign)[0]!r}; refusing to mix runs")

    # -- manifest ---------------------------------------------------------

    def write_manifest(self, manifest: Mapping[str, Any]) -> Path:
        """Save the manifest, requiring its run_id to match this writer."""
        if manifest.get("run_id") != self.run_id:
            raise ValueError(
                f"manifest run_id {manifest.get('run_id')!r} does not match "
                f"artifact writer run_id {self.run_id!r} — build the "
                "manifest with run_id=self.run_id so all artifacts "
                "identify one run")
        self._check_ownership()
        return save_run_manifest(manifest, self.manifest_path)

    # -- examples ---------------------------------------------------------

    def open_examples(self) -> ExampleLog:
        """Open (append-mode) the per-example JSONL log."""
        self._check_ownership()
        self._log = ExampleLog(self.examples_path, self.run_id)
        return self._log

    @property
    def examples(self) -> ExampleLog:
        if self._log is None:
            raise RuntimeError("call open_examples() first")
        return self._log

    def close(self) -> None:
        if self._log is not None:
            self._log.close()
            self._log = None

    # -- summary ----------------------------------------------------------

    def finalize(self,
                 summary: Mapping[str, Any] | None = None,
                 *,
                 expected_ids: Sequence[str] | None = None,
                 observed_rows: Sequence[Mapping[str, Any]] | None = None,
                 id_key: str = "id") -> dict[str, Any]:
        """Write ``summary.json`` and return the payload.

        When ``expected_ids``/``observed_rows`` are given, missing and
        failed generation counts are computed via
        :func:`evaluation.stats.missing_generation_report` and merged in.
        """
        self._check_ownership()
        self.close()
        n_examples = 0
        if self.examples_path.exists():
            with open(self.examples_path, encoding="utf-8") as fh:
                n_examples = sum(1 for line in fh if line.strip())
        payload: dict[str, Any] = {
            "schema": SUMMARY_SCHEMA,
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "n_examples": n_examples,
        }
        if summary:
            payload.update(dict(summary))
        # Reserved provenance fields are authoritative — caller metrics
        # cannot relabel the run or overwrite the computed counts.
        payload.update({
            "schema": SUMMARY_SCHEMA,
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "n_examples": n_examples,
        })
        if expected_ids is not None or observed_rows is not None:
            from evaluation.stats import missing_generation_report  # noqa: PLC0415

            payload["generation_accounting"] = missing_generation_report(
                list(expected_ids or []),
                list(observed_rows or []),
                id_key=id_key,
            )
        # summary.json is excluded — hashing it here would embed a stale
        # digest of a previous summary inside the new one.
        checksums = {}
        for p in (self.manifest_path, self.examples_path):
            if p.exists():
                checksums[p.name] = sha256_file(p)
        payload["artifact_sha256"] = checksums
        self.summary_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8")
        return payload

    def __enter__(self) -> "RunArtifactWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
