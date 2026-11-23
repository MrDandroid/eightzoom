"""Resource accounting regression checks; no training or synthetic strength claims."""
import unittest
import gzip
import json
import hashlib
import importlib.util
from pathlib import Path
import tempfile
from neural_multiway.report import sessions, read, discover_json, collect, ROOT


class SessionAccountingTests(unittest.TestCase):
    def test_gzip_keeps_original_byte_hash_and_records_compressed_hash(self):
        original = b'{ "observed": [1, 2] }\n'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"development-test.json.gz"
            path.write_bytes(gzip.compress(original, mtime=0))
            provenance = []
            self.assertEqual(read(path, provenance), {"observed": [1, 2]})
            self.assertEqual(provenance[0]["sha256"], hashlib.sha256(original).hexdigest())
            self.assertEqual(provenance[0]["artifact_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(provenance[0]["compression"], "gzip")
            self.assertEqual(read(Path(folder)/"development-test.json", []), {"observed": [1, 2]})

    def test_discovery_prefers_plain_and_uses_gzip_when_plain_absent(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            plain = folder/"development-test.json"
            compressed = folder/"development-test.json.gz"
            plain.write_bytes(b'{}\n')
            compressed.write_bytes(gzip.compress(plain.read_bytes(), mtime=0))
            self.assertEqual(discover_json(folder), [plain])
            plain.unlink()
            self.assertEqual(discover_json(folder), [compressed])

    def test_comparator_gzip_matches_original_hash_semantics(self):
        spec = importlib.util.spec_from_file_location("ablation_report", ROOT/"experiments/neural-multiway-v1/compare_ablations.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original = b'{"measured":true}\n'
        with tempfile.TemporaryDirectory() as folder:
            plain = Path(folder)/"evaluation.json"
            compressed = Path(str(plain)+".gz")
            plain.write_bytes(original)
            compressed.write_bytes(gzip.compress(original, mtime=0))
            self.assertEqual(module.artifact(plain)[0], module.artifact(compressed)[0])
            self.assertEqual(module.sha(plain), module.sha(compressed))
            self.assertEqual(module.sha(compressed), hashlib.sha256(original).hexdigest())

    def test_ledger_collects_one_evaluation_with_plain_and_gzip(self):
        document = {"format":"zoom8-neural-independent-evaluation-v1", "completed":True,
                    "inputs":{"phase":"dev","checkpoints":[]}}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            original = folder/"development-fixture.json"
            raw = (json.dumps(document, indent=2)+"\n").encode()
            original.write_bytes(raw)
            Path(str(original)+".gz").write_bytes(gzip.compress(raw, mtime=0))
            budget = folder/"budget.json"
            budget.write_text('{"maximum_wall_hours":72}', encoding="utf-8")
            ledger = collect(folder, folder, budget)
            self.assertEqual(len(ledger["evaluations"]), 1)
            self.assertEqual(ledger["evaluations"][0]["path"], str(original.resolve()))
            original.unlink()
            compressed_ledger = collect(folder, folder, budget)
            self.assertEqual(len(compressed_ledger["evaluations"]), 1)
            self.assertEqual(compressed_ledger["provenance"][0]["sha256"], hashlib.sha256(raw).hexdigest())

    def test_resume_adds_wall_but_keeps_sampler_cpu_cumulative(self):
        rows = [{"stage": 100, "wall_seconds": 10, "sampler_cpu_seconds": 3},
                {"stage": 200, "wall_seconds": 6, "sampler_cpu_seconds": 5}]
        result = sessions(rows, [{"stage": 100, "wall_seconds": 11, "python_cpu_seconds": 2}])
        self.assertEqual(sum(r["wall_seconds"] for r in result), 17)
        self.assertEqual(result[-1]["last_cumulative_sampler_cpu_seconds"], 5)
        self.assertIsNone(result[-1]["python_cpu_seconds"])

    def test_resource_endpoint_splits_even_when_resume_wall_is_larger(self):
        rows = [{"stage": 100, "wall_seconds": 10}, {"stage": 200, "wall_seconds": 20}]
        result = sessions(rows, [{"stage": 100, "wall_seconds": 12}])
        self.assertEqual(len(result), 2)
        self.assertEqual(sum(r["wall_seconds"] for r in result), 32)

    def test_resource_snapshot_without_progress_is_preserved(self):
        result = sessions([], [{"stage": 0, "wall_seconds": 4, "python_cpu_seconds": 1}])
        self.assertEqual(result[0]["wall_seconds"], 4)
        self.assertEqual(result[0]["status"], "resource_without_matching_progress_endpoint")


if __name__ == "__main__":
    unittest.main()
