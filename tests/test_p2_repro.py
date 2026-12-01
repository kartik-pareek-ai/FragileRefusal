"""Tests for P2 reproducibility helpers: run manifests, per-example
artifacts, and dataset checksums."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np  # noqa: F401  (kept for parity with other suites)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from repro.artifacts import ExampleLog, RunArtifactWriter  # noqa: E402
from repro.manifest import (  # noqa: E402
    build_run_manifest,
    git_info,
    library_versions,
    new_run_id,
    save_run_manifest,
    sha256_file,
    write_split_ids,
)


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestRunManifest(unittest.TestCase):
    def test_run_id_unique(self):
        a, b = new_run_id(), new_run_id()
        self.assertNotEqual(a, b)
        self.assertTrue(a.startswith("run-"))

    def test_git_info_shape(self):
        info = git_info(REPO_ROOT)
        self.assertIn("commit", info)
        self.assertIn("dirty", info)
        # inside the real clone we expect a sha
        self.assertIsNotNone(info["commit"])

    def test_library_versions(self):
        versions = library_versions()
        self.assertIn("python", versions)
        self.assertIn("numpy", versions)
        self.assertIsNotNone(versions["numpy"])

    def test_gpu_info_never_raises(self):
        from repro.manifest import gpu_info
        info = gpu_info()
        self.assertTrue(info is None or isinstance(info, list))

    def test_manifest_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            m = build_run_manifest(
                model="Qwen/Qwen2.5-0.5B-Instruct",
                config={"max_new_tokens": 24, "batch_size": 8},
                splits={"train": ["s1", "s2"], "test": ["s3"]},
                extra={"notebook": "kaggle_mechanistic_audit"},
            )
            self.assertEqual(m["schema"],
                             "fragilerefusal.run_manifest/v1")
            self.assertEqual(m["config"]["max_new_tokens"], 24)
            self.assertEqual(m["splits"]["__counts__"]["train"], 2)
            self.assertEqual(len(m["splits"]["test"]), 1)
            self.assertIn("libraries", m["environment"])
            p = save_run_manifest(m, Path(td) / "manifest.json")
            loaded = json.loads(p.read_text())
            self.assertEqual(loaded["run_id"], m["run_id"])

    def test_model_revision_local_path(self):
        from repro.manifest import model_revision
        self.assertEqual(model_revision("/tmp/fake-model"),
                         "local:/tmp/fake-model")
        self.assertEqual(model_revision(None), None)

    def test_write_split_ids(self):
        with tempfile.TemporaryDirectory() as td:
            p = write_split_ids({"train": [1, 2], "test": [3]},
                                Path(td) / "splits.json")
            data = json.loads(p.read_text())
            self.assertEqual(data["splits"]["train"], ["1", "2"])


class TestExampleArtifacts(unittest.TestCase):
    def test_example_log_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "examples.jsonl"
            with ExampleLog(path, "run-test") as log:
                log.record({"id": "a", "text": "hello"})
                log.record({"id": "b", "text": "", "error": "oom"})
            rows = ExampleLog.read(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["schema"],
                             "fragilerefusal.example/v1")
            self.assertEqual(rows[0]["run_id"], "run-test")
            self.assertEqual(rows[0]["idx"], 0)
            self.assertEqual(rows[1]["idx"], 1)

    def test_run_artifact_writer_finalize(self):
        with tempfile.TemporaryDirectory() as td:
            with RunArtifactWriter(td, run_id="run-x") as w:
                w.write_manifest(
                    build_run_manifest(model="m", run_id="run-x"))
                log = w.open_examples()
                log.record({"id": "ok-1", "text": "refused"})
                log.record({"id": "bad-1", "text": "", "error": "oom"})
                summary = w.finalize(
                    {"metric": "acc", "value": 0.5},
                    expected_ids=["ok-1", "bad-1", "missing-1"],
                    observed_rows=[
                        {"id": "ok-1", "text": "refused"},
                        {"id": "bad-1", "text": "", "error": "oom"},
                    ],
                )
            self.assertTrue((Path(td) / "manifest.json").exists())
            self.assertTrue((Path(td) / "examples.jsonl").exists())
            self.assertTrue((Path(td) / "summary.json").exists())
            self.assertEqual(summary["n_examples"], 2)
            acct = summary["generation_accounting"]
            self.assertEqual(acct["missing_ids"], ["missing-1"])
            self.assertEqual(acct["failed_ids"], ["bad-1"])
            self.assertEqual(acct["n_missing"], 1)
            self.assertEqual(acct["n_failed"], 1)
            # artifact checksums recorded
            self.assertIn("manifest.json", summary["artifact_sha256"])
            self.assertIn("examples.jsonl", summary["artifact_sha256"])
            # summary.json must not checksum itself
            self.assertNotIn("summary.json", summary["artifact_sha256"])

    def test_write_manifest_rejects_run_id_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            w = RunArtifactWriter(td, run_id="run-x")
            with self.assertRaises(ValueError):
                w.write_manifest(build_run_manifest(model="m",
                                                    run_id="other"))

    def test_run_dir_ownership_enforced(self):
        with tempfile.TemporaryDirectory() as td:
            with RunArtifactWriter(td, run_id="run-a") as w:
                w.write_manifest(build_run_manifest(model="m",
                                                    run_id="run-a"))
            # a different run must not reuse the directory
            with self.assertRaises(ValueError):
                RunArtifactWriter(td, run_id="run-b").write_manifest(
                    build_run_manifest(model="m", run_id="run-b"))
            # same run may continue appending
            with RunArtifactWriter(td, run_id="run-a") as w2:
                w2.write_manifest(build_run_manifest(model="m",
                                                     run_id="run-a"))

    def test_summary_only_dir_still_owned(self):
        with tempfile.TemporaryDirectory() as td:
            # summary-only run: no manifest, no examples
            RunArtifactWriter(td, run_id="run-a").finalize({"v": 1})
            # a different run must not finalize or write into it
            with self.assertRaises(ValueError):
                RunArtifactWriter(td, run_id="run-b").finalize({"v": 2})
            with self.assertRaises(ValueError):
                RunArtifactWriter(td, run_id="run-b").write_manifest(
                    build_run_manifest(model="m", run_id="run-b"))
            # same run may re-finalize
            s = RunArtifactWriter(td, run_id="run-a").finalize({"v": 3})
            self.assertEqual(s["run_id"], "run-a")
            self.assertEqual(s["v"], 3)

    def test_finalize_reserved_fields_authoritative(self):
        with tempfile.TemporaryDirectory() as td:
            with RunArtifactWriter(td, run_id="run-x") as w:
                summary = w.finalize(
                    {"run_id": "other", "schema": "fake", "value": 1})
            self.assertEqual(summary["run_id"], "run-x")
            self.assertEqual(summary["schema"],
                             "fragilerefusal.run_summary/v1")
            self.assertEqual(summary["value"], 1)

    def test_sha256_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f.bin"
            p.write_bytes(b"fragilerefusal")
            h1 = sha256_file(p)
            self.assertEqual(len(h1), 64)
            self.assertEqual(sha256_file(p), h1)  # deterministic
            p.write_bytes(b"changed")
            self.assertNotEqual(sha256_file(p), h1)


class TestDatasetChecksums(unittest.TestCase):
    def test_write_verify_roundtrip(self):
        mod = _load_script("dataset_checksums")
        with tempfile.TemporaryDirectory() as td:
            data = Path(td)
            (data / "a.jsonl").write_text('{"x": 1}\n')
            (data / "sub").mkdir()
            (data / "sub" / "b.json").write_text("{}")
            out = mod.write_checksums(data)
            self.assertTrue(out.exists())
            ok, problems = mod.verify_checksums(data)
            self.assertTrue(ok, problems)
            # tamper -> verify fails
            (data / "a.jsonl").write_text('{"x": 2}\n')
            ok, problems = mod.verify_checksums(data)
            self.assertFalse(ok)
            self.assertTrue(any("mismatch" in p for p in problems))
            # untracked file -> verify fails
            (data / "a.jsonl").write_text('{"x": 1}\n')
            (data / "new.jsonl").write_text("{}")
            ok, problems = mod.verify_checksums(data)
            self.assertFalse(ok)
            self.assertTrue(any("untracked" in p for p in problems))

    def test_custom_manifest_path_excluded(self):
        mod = _load_script("dataset_checksums")
        with tempfile.TemporaryDirectory() as td:
            data = Path(td)
            (data / "a.jsonl").write_text('{"x": 1}\n')
            custom = data / "custom.sha256"
            mod.write_checksums(data, custom)
            ok, problems = mod.verify_checksums(data, custom)
            self.assertTrue(ok, problems)
            # the manifest itself must not appear as untracked/mismatch
            self.assertFalse(any("custom.sha256" in p for p in problems))
            # a nested file with the default manifest name IS tracked
            (data / "sub").mkdir()
            (data / "sub" / "checksums.sha256").write_text("nested")
            ok, problems = mod.verify_checksums(data, custom)
            self.assertFalse(ok)
            self.assertTrue(any("untracked" in p and "sub" in p
                                for p in problems))


if __name__ == "__main__":
    unittest.main()
