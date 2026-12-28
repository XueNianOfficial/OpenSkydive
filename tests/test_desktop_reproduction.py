"""Ephemeral synthetic receipts only. No model, corpus, GPU or external process."""

from contextlib import nullcontext, redirect_stdout
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ENTRY = Path(__file__).resolve().parents[1] / "tools/desktop_reproduction/suite.py"
SPEC = importlib.util.spec_from_file_location("desktop_suite_test", ENTRY)
suite = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(suite)


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write(path, value):
    path.write_bytes(suite.encode(value))


def fake_training(root, spec, source, run):
    """Write a tiny fixture, never a loadable model or any historical artifact."""
    key = run["key"]
    folder = root / "policy" / key
    folder.mkdir()
    mixed = run["mode"] == "mixed"
    parameters = spec["parameters"][run["size"]]
    settings = {k: run[k] for k in ("size", "mode", "seed")}
    order = sha(f"synthetic-{run['seed']}")
    video_order = sha(f"video-{run['seed']}") if mixed else None
    config = dict(synthetic=True, arguments=dict(**settings, **spec["training"], device="cuda:0"),
                  precision="autocast bfloat16 with FP32 weights", classes=spec["classes"],
                  parameters=parameters, source=source, proofs=spec["proofs"],
                  agent={"sidecar": spec["sidecars"]["agentnet"]}, agent_order=order,
                  video={"sidecar": spec["sidecars"]["video"]} if mixed else None,
                  video_order=video_order, unique_agent=10, unique_video=5 if mixed else 0,
                  agent_pairs=4, agent_change_targets=5)
    write(folder / "run.json", config)
    manifest = suite.digest(folder / "run.json")
    curve = [dict(phase="init", manifest=manifest, parameters=parameters, **settings,
                  agent_order=order, video_order=video_order)]
    checkpoints = []
    for step in (1, *range(100, 3001, 100)):
        curve.append(dict(phase="train", step=step, parameters_with_grad=parameters,
                          agent_examples=32 * step, video_examples=16 * step if mixed else 0,
                          update_ms=1.0, peak_allocated_mib=1, peak_reserved_mib=2,
                          loss=1.0, gradient_norm=1.0, accuracy=0.0, hit05=0.0, change_mae=0.1))
        if step in (100, 1000, 2000, 3000):
            file = folder / f"step-{step:06d}.pt"
            file.write_bytes(f"synthetic text {key} {step}".encode())
            checkpoints.append(dict(step=step, file=file.name, bytes=file.stat().st_size,
                                    sha256=suite.digest(file)))
            curve.append(dict(phase="saved", **checkpoints[-1]))
    log = folder / "curve.jsonl"
    log.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in curve))
    result = dict(synthetic=True, complete=True, stop_reason=None, manifest=manifest,
                  model_hashes=checkpoints, parameters_with_grad=parameters,
                  curve_sha256=suite.digest(log), update_s=3.0)
    write(folder / "result.json", result)


class Sandbox(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.policy = self.root / "policy"
        self.report = self.policy / "report-v1.json"
        self.enterContext(redirect_stdout(io.StringIO()))
        suite.main(["init", str(self.root)])
        self.spec, self.source = suite.check_methods(self.root)
        self.first = self.spec["runs"][0]
        self.key = self.first["key"]
        self.first_path = self.policy / self.key
        self.until = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()

    def fake_invoke(self, module, *args):
        self.assertEqual(module, "openskydive.desktop_policy.train")
        options = dict(zip(args[::2], args[1::2], strict=True))
        self.assertEqual(options["--root"], self.root)
        self.assertEqual(options["--lock"], self.policy / "source-v1.json")
        self.assertEqual(options["--device"], "cuda:0")
        self.assertEqual(options["--steps"], 3000)
        run = suite.find_run(self.spec, options["--out"].name)
        self.assertEqual(options["--out"], self.policy / run["key"])
        fake_training(self.root, self.spec, self.source, run)

    def fixtures(self, limit=12):
        with patch.object(suite, "invoke", side_effect=self.fake_invoke):
            for run in self.spec["runs"][:limit]:
                suite.train(self.root, self.spec, run, self.until)

    def complete(self):
        self.fixtures()
        suite.main(["report", str(self.root)])
        return suite.digest(self.report)


class RegistrationTests(Sandbox):
    def test_input_and_runner_locks_and_no_overwrite(self):
        self.assertEqual(suite.digest(self.policy / "source-v1.json"), suite.SOURCE)
        self.assertEqual(suite.digest(self.policy / "formal-v1.json"), suite.FORMAL)
        with self.assertRaises(FileExistsError):
            suite.initialize(self.root)
        stamp = self.policy / "reproduction.json"
        stamp.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "different reproduction runner"):
            suite.check_methods(self.root)
        (self.policy / "formal-v1.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "registration mismatch"):
            suite.check_methods(self.root)

    def test_verified_imports_reject_changed_and_unregistered_code(self):
        frozen = suite.project_files(self.spec, self.source, paired=True)
        suite.verify_sources(frozen)
        with self.assertRaisesRegex(ValueError, "outside the source lock"):
            suite.LockedProject(frozen).find_spec("tools.untrusted")
        changed = self.root / "changed.py"
        changed.write_bytes(b"raise AssertionError\n")
        with self.assertRaisesRegex(ValueError, "source or registration"):
            suite.LockedLoader("changed", changed, sha("original")).get_code("changed")
        with self.assertRaisesRegex(ValueError, "source or registration"):
            suite.verify_sources({"changed.py": sha("original")}, self.root)

    def test_rejects_path_escape_and_linked_files(self):
        for path in ("../outside", "/absolute", "x/../y", "drive:ads", r"bad\path"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                suite.under(self.root, path)
        with self.assertRaises(ValueError):
            suite.private_root(suite.REPO)
        for network in ("//host/share", r"\\host\share", r"\/host/share"):
            with self.assertRaisesRegex(ValueError, "local study directory"):
                suite.private_root(network)
        target = self.root / "sample"
        target.write_bytes(b"test")
        os.link(target, self.policy / "linked")
        with self.assertRaisesRegex(ValueError, "linked"):
            suite.under(self.root, "policy/linked")

    def test_train_rejects_unregistered_names_and_module_failure_has_no_receipt(self):
        with self.assertRaises(ValueError):
            suite.find_run(self.spec, "../escape")
        with patch.object(suite, "invoke", side_effect=RuntimeError("synthetic interruption")):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                suite.train(self.root, self.spec, self.first, self.until)
        self.assertFalse((self.policy / (self.key + ".exit.json")).exists())

    def test_train_preserves_first_return(self):
        self.fixtures(1)
        path = self.policy / (self.key + ".exit.json")
        before = path.read_bytes()
        self.assertEqual(json.loads(before)["completion"], "module-return")
        with self.assertRaisesRegex(ValueError, "existing training"):
            suite.train(self.root, self.spec, self.first, self.until)
        self.assertEqual(path.read_bytes(), before)

    def test_registration_copies_only_locked_protocol_and_appendix(self):
        metadata = {"synthetic": True}
        history = b"synthetic history"
        repo = self.root / "source"
        (repo / "research").mkdir(parents=True)
        (repo / "research/DESKTOP_EVAL_HISTORY_v1.json").write_bytes(history)
        protocol = SimpleNamespace(registered=lambda root: metadata, write=write)
        with patch.object(suite, "REPO", repo), patch.object(suite, "HISTORY", hashlib.sha256(history).hexdigest()):
            with patch.object(suite.importlib, "import_module", return_value=protocol):
                with self.assertRaisesRegex(ValueError, "different evaluation registration"):
                    suite.register(self.root)
                self.assertFalse((self.root / "eval").exists())
                with patch.object(suite, "PROTOCOL", hashlib.sha256(suite.encode(metadata)).hexdigest()):
                    with patch.object(suite, "invoke") as invoke:
                        suite.register(self.root)
                        invoke.assert_called_once_with("tools.desktop_eval", "lock", self.root)
                        self.assertEqual(suite.load(self.root / "eval/desktop-v1.json"), metadata)
                        self.assertEqual((self.root / "eval/desktop-history-v1.json").read_bytes(), history)
                        with self.assertRaisesRegex(ValueError, "fresh eval"):
                            suite.register(self.root)


class AuditTests(Sandbox):
    def test_all_12_last_steps_recompute_and_preserve_report(self):
        pin = self.complete()
        suite.main(["verify", str(self.root), "--report-sha256", pin.upper()])
        data = suite.load(self.report)
        self.assertEqual(data["origin"], suite.ORIGIN)
        self.assertEqual(data["total_agent_examples"], 12 * 96000)
        self.assertEqual(data["total_video_examples"], 6 * 48000)
        self.assertEqual([r["key"] for r in data["runs"]], [r["key"] for r in self.spec["runs"]])
        for r in data["runs"]:
            self.assertEqual(r["file"], "step-003000.pt")
            self.assertEqual(r["step"], 3000)
            self.assertNotIn("synthetic", r)
        with self.assertRaisesRegex(ValueError, "existing report"):
            suite.main(["report", str(self.root)])
        self.assertEqual(suite.digest(self.report), pin)

    def test_incomplete_group_cannot_write_a_report(self):
        self.fixtures(1)
        with self.assertRaises(FileNotFoundError):
            suite.main(["report", str(self.root)])
        self.assertFalse(self.report.exists())

    def test_rejects_relabelled_module_return_and_tampered_source(self):
        self.fixtures(1)
        exit_file = self.policy / (self.key + ".exit.json")
        receipt = suite.load(exit_file)
        write(exit_file, {**receipt, "completion": "historical-worker"})
        with self.assertRaisesRegex(ValueError, "training completion"):
            suite.audit_run(self.root, self.spec, self.source, self.first)
        write(exit_file, receipt)
        manifest = self.first_path / "run.json"
        write(manifest, {**suite.load(manifest), "source": {}})
        with self.assertRaisesRegex(ValueError, "training provenance"):
            suite.audit_run(self.root, self.spec, self.source, self.first)

    def test_each_checkpoint_is_verified(self):
        self.fixtures(1)
        for step in (100, 1000, 2000, 3000):
            weight = self.first_path / f"step-{step:06d}.pt"
            original = weight.read_bytes()
            weight.write_bytes(b"x" * len(original))
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "checkpoint integrity"):
                suite.audit_run(self.root, self.spec, self.source, self.first)
            weight.write_bytes(original)

    def test_wrong_budget_even_when_log_digest_is_refreshed(self):
        self.fixtures(1)
        log = self.first_path / "curve.jsonl"
        lines = log.read_bytes().splitlines()
        lines[1] = json.dumps({**json.loads(lines[1]), "agent_examples": 999}).encode()
        log.write_bytes(b"\n".join(lines) + b"\n")
        path = self.first_path / "result.json"
        write(path, {**suite.load(path), "curve_sha256": suite.digest(log)})
        with self.assertRaisesRegex(ValueError, "training budget"):
            suite.audit_run(self.root, self.spec, self.source, self.first)

    def test_paired_schedule_mismatch_rejected(self):
        self.fixtures()
        audit = suite.audit_run

        def changed(root, spec, source, run):
            row = audit(root, spec, source, run)
            if run == self.first:
                row["agent_order"] = sha("different order")
            return row

        with patch.object(suite, "audit_run", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "different supervised"):
                suite.report_bytes(self.root, self.spec, self.source)

    def test_rejects_unverified_or_redirected_report_before_dispatch(self):
        pin = self.complete()
        report = suite.load(self.report)
        with patch.object(suite, "invoke") as invoke:
            with self.assertRaisesRegex(ValueError, "registration mismatch"):
                suite.main(["bench", str(self.root), "--device", "cpu", "--report-sha256", "0" * 64])
            for field in ("key", "file"):
                bad = json.loads(json.dumps(report))
                bad["runs"][0][field] = "../outside"
                write(self.report, bad)
                with self.assertRaises(ValueError):
                    suite.checked_report(self.root, self.spec, suite.digest(self.report))
            invoke.assert_not_called()
            self.assertNotEqual(suite.digest(self.report), pin)

    def test_benchmark_and_dev_use_only_fixed_modules_and_local_outputs(self):
        pin = self.complete()
        common = [str(self.root), "--device", "cpu", "--report-sha256", pin]
        with patch.object(suite, "imports", return_value=nullcontext()), patch.object(suite, "invoke") as invoke:
            suite.main(["bench", *common])
            invoke.assert_called_once_with("openskydive.desktop_policy.bench", "--root", self.root,
                                           "--report", self.report, "--device", "cpu", "--count", 96,
                                           "--out", self.policy / "bench-cpu")
            with self.assertRaisesRegex(ValueError, "unregistered run"):
                suite.main(["dev", *common, "--key", "../outside"])
            invoke.assert_called_once()
            (self.first_path / "step-003000.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checkpoint integrity"):
                suite.main(["dev", *common, "--key", self.key])
            with self.assertRaisesRegex(ValueError, "checkpoint integrity"):
                suite.main(["bench", *common])
            invoke.assert_called_once()

    def test_dev_scores_and_pairing_are_tied_to_the_verified_training_report(self):
        pin = self.complete()
        report = suite.checked_report(self.root, self.spec, pin)

        def score(module, *args):
            self.assertEqual(module, "openskydive.desktop_policy.dev")
            options = dict(zip(args[::2], args[1::2], strict=True))
            target = options["--out"]
            self.assertEqual(target.parent, self.policy / "dev")
            target.mkdir(parents=True)
            archive = target / "predictions.npz"
            archive.write_bytes(b"tiny synthetic placeholder")
            write(target / "scores.json", dict(script=self.spec["evaluation_code"]["dev.py"],
                  batch=64, split="dev", device="cpu", checkpoint=suite.digest(options["--checkpoint"]),
                  outputs=suite.digest(archive)))

        with patch.object(suite, "invoke", side_effect=score):
            for row in report["runs"]:
                suite.development(self.root, self.spec, report, pin, row["key"], "cpu")
        with self.assertRaisesRegex(ValueError, "development receipt"):
            suite.paired_dev(self.root, self.spec, report, sha("wrong report"))
        predictions = self.policy / "dev" / self.key / "predictions.npz"
        previous = predictions.read_bytes()
        predictions.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "incorrect development input"):
            suite.paired_dev(self.root, self.spec, report, pin)
        predictions.write_bytes(previous)
        stub = SimpleNamespace(aggregate=lambda *args: {"synthetic": True})
        with patch.object(suite.importlib, "import_module", return_value=stub):
            suite.paired_dev(self.root, self.spec, report, pin)
        self.assertEqual(suite.load(self.policy / "dev-pairs.json"), {"synthetic": True})

    def test_recount_rejects_changed_destination_list(self):
        folder = self.root / "eval"
        run = folder / "desktop-v1"
        (run / "scores").mkdir(parents=True)
        pin = sha("synthetic report")
        (folder / "desktop-history-v1.json").write_bytes(b"history")
        (folder / "desktop-v1.json").write_bytes(b"protocol")
        write(run / "seal.json", dict(report=pin, formal=suite.FORMAL, registration=sha("protocol")))
        write(run / "scores/checksums.json", {"../outside": "never read"})
        with patch.object(suite, "PROTOCOL", sha("protocol")), patch.object(suite, "HISTORY", sha("history")):
            with patch.object(suite, "invoke") as invoke:
                with self.assertRaisesRegex(ValueError, "invalid recount paths"):
                    suite.evaluation(self.root, "recount", pin)
                invoke.assert_not_called()

    def test_seal_and_score_are_distinct_explicit_calls_with_one_reviewed_digest(self):
        base = self.root / "eval"
        base.mkdir()
        pin = sha("synthetic report")
        (base / "desktop-history-v1.json").write_bytes(b"history")
        (base / "desktop-v1.json").write_bytes(b"protocol")
        with patch.object(suite, "PROTOCOL", sha("protocol")), patch.object(suite, "HISTORY", sha("history")):
            with patch.object(suite, "invoke") as invoke:
                suite.evaluation(self.root, "seal", pin)
                invoke.assert_called_once_with("tools.desktop_eval", "seal", self.root, "--report-sha256", pin)
                run = base / "desktop-v1"
                run.mkdir()
                write(run / "seal.json", dict(report=pin, formal=suite.FORMAL, registration=sha("protocol")))
                with self.assertRaisesRegex(ValueError, "changed evaluation seal"):
                    suite.evaluation(self.root, "score", sha("wrong"))
                invoke.assert_called_once()
                suite.evaluation(self.root, "score", pin)
                self.assertEqual(invoke.call_count, 2)
                invoke.assert_called_with("tools.desktop_eval", "score", self.root)


if __name__ == "__main__":
    unittest.main()
