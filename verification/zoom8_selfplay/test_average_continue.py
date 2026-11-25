import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import average_continue as controller


class ContinuationProtectionTests(unittest.TestCase):
    def test_protection_boundaries_and_explicit_stop(self):
        boundary = 64*controller.GIB
        self.assertIsNone(controller.protection_reason(boundary, boundary))
        self.assertEqual(controller.protection_reason(boundary-1, 0), "C_free_below64GiB")
        self.assertEqual(controller.protection_reason(boundary, boundary+1),
                         "new_unique_logical_bytes_above64GiB")
        self.assertEqual(controller.protection_reason(boundary, 0, True), "stop_requested")

    def test_hardlinked_export_alias_is_counted_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"average.bin").write_bytes(b"model"*100)
            os.link(root/"average.bin", root/"alias.bin")
            (root/"separate").write_bytes(b"123")
            self.assertEqual(controller.unique_bytes(root), 503)

    def test_prior_compute_budget_cannot_be_reset_by_new_output_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, new = root/"old", root/"new"
            old.mkdir()
            new.mkdir()
            (old/"old.result.json").write_text(json.dumps({"wall_seconds": 6400}))
            (new/"new.result.json").write_text(json.dumps({"wall_seconds": 201}))
            with patch.object(controller, "OLD_LOGS", old), patch.object(controller, "LOGS", new):
                self.assertEqual(controller.spent(), 7201)
                with patch.object(controller.jobs, "job", side_effect=AssertionError("must not spawn")):
                    result = controller.run("blocked", ["not-a-program"], 600)
                self.assertEqual(result["stop_reason"], "shared_compute_budget_exhausted")

    def test_orphan_job_evidence_blocks_any_later_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            old, new = Path(directory)/"old", Path(directory)/"new"
            old.mkdir()
            new.mkdir()
            with patch.object(controller, "OLD_LOGS", old), patch.object(controller, "LOGS", new):
                for folder in (old, new):
                    for suffix in ("stdout.log", "stderr.log", "resources.jsonl"):
                        orphan = folder/f"lost.{suffix}"
                        orphan.touch()
                        with self.assertRaisesRegex(RuntimeError, "lost"):
                            controller.run("different-job", ["never-spawn"], 60)
                        orphan.unlink()

    def test_monitor_gets_shutdown_margin_when_budget_is_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(controller, "LOGS", Path(directory)),
                patch.object(controller, "spent", return_value=7150),
                patch.object(controller, "guard", return_value=None),
                patch.object(controller.jobs, "LOGS", Path(directory)),
                patch.object(controller.jobs, "job") as job,
            ):
                controller.run("budget", ["unused"], 600)
                self.assertGreater(job.call_args.args[2], 0)
                self.assertLessEqual(job.call_args.args[2], 45)

    def test_model_selection_and_evaluation_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child, parent = root/"child", root/"parent"
            buckets = {"meta.txt": "fixture"}
            frozen = {"seeds": [11, 22, 33], "parents": {}, "bucket_sha256": buckets}
            for stage in (50000, 75000, 100000):
                for seed in frozen["seeds"]:
                    run = (parent if stage == 50000 else child)/f"seed-{seed}"
                    config_sha = f"seed-{seed}"
                    file = run/f"average-{stage}.bin"
                    complete = run/f"checkpoint-{stage}/complete.json"
                    complete.parent.mkdir(parents=True)
                    file.write_bytes(f"{seed}/{stage}".encode())
                    model_sha = controller.sha(file)
                    side = file.with_suffix(".bin.meta.json")
                    controller.write_new(side, dict(iteration=stage, model_sha256=model_sha,
                        config_sha256=config_sha, bucket_sha256=buckets, inference_only=True))
                    files = {"average.bin": model_sha, "average.bin.meta.json": controller.sha(side)}
                    controller.write_new(complete, dict(boundary=stage, bucket_sha256=buckets,
                        config_sha256=config_sha, files=files))
                    if stage == 50000:
                        frozen["parents"][str(seed)] = dict(path=str(run), files=files,
                            config_sha256=config_sha, manifest_sha256=controller.sha(complete))
            with patch.object(controller, "ROOT", child), patch.object(controller, "PARENT", parent):
                for common, deck, stages in [(75000,512,[50000,75000]), (75000,2048,[50000,75000]),
                                             (100000,512,[50000,75000,100000]), (100000,2048,[50000,100000])]:
                    models = controller.judge_models(frozen, common, deck)
                    self.assertEqual([(p.parent.name, p.name) for p in models],
                         [(f"seed-{s}", f"average-{t}.bin") for t in stages for s in frozen["seeds"]])
                for path in [parent/"seed-11/average-50000.bin", child/"seed-22/average-75000.bin.meta.json",
                             child/"seed-33/average-100000.bin"]:
                    previous = path.read_bytes()
                    path.write_bytes(b"replacement")
                    with self.assertRaises((ValueError, RuntimeError)):
                        controller.judge_models(frozen, 100000, 512)
                    path.write_bytes(previous)

    def test_changed_judge_or_bucket_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            judge = root/"evaluate.exe"
            judge.write_bytes(b"native")
            controller.write_new(root/"pilot-native-judge.result.json", {"executable_sha256": controller.sha(judge)})
            expected = {}
            for name in ("meta.txt","flop.u16","turn.u16","river.u16"):
                (root/name).write_bytes(name.encode())
                expected[name] = controller.sha(root/name)
            with (
                patch.object(controller, "OLD_LOGS", root),
                patch.object(controller, "JUDGE", judge),
                patch.object(controller, "BUCKETS", root),
            ):
                self.assertEqual(controller.prior_judge_sha(), controller.sha(judge))
                self.assertEqual(controller.verify_buckets(expected), expected)
                judge.write_bytes(b"changed")
                (root/"flop.u16").write_bytes(b"changed")
                with self.assertRaises(RuntimeError):
                    controller.prior_judge_sha()
                with self.assertRaises(RuntimeError):
                    controller.verify_buckets(expected)

    def test_completed_job_name_is_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"done.result.json").write_text("{}")
            with patch.object(controller, "LOGS", root):
                with self.assertRaises(FileExistsError):
                    controller.run("done", ["not-a-program"], 60)


if __name__ == "__main__":
    unittest.main()
