import json
import tempfile
import unittest
from pathlib import Path

from growing_trace import EVENT, STREETS, WORKERS, Trace, digest, verify


class FrozenTraceOracle(unittest.TestCase):
    def test_shared_row_saturates_and_recovery_drift_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            operands = [[], [(17,2,1,0,0,2**31-1), (23,1,0,2,255,0)],
                        [(17,2,1,0,0,1)], *([] for _ in range(WORKERS-3))]
            hashes = []
            for i, stream in enumerate(operands):
                path = root / f"worker-{i:02}.bin"
                path.write_bytes(b"".join(EVENT.pack(*event) for event in stream))
                hashes.append(digest(path))
            stats = {s:dict(new_rows=0,repeat_visits=0,repeat_rows=0,updated_rows=0,seen_once=0)
                     for s in STREETS}
            stats["preflop"].update(new_rows=1, repeat_visits=1, repeat_rows=1, updated_rows=1)
            stats["turn"].update(new_rows=1, seen_once=1)
            (root/"manifest.json").write_text(json.dumps(dict(schema="seed11-growing-row-io-1",
                workers=WORKERS,visits=3,distinct=2,counts=list(map(len,operands)),
                worker_sha256=hashes,street_counts=stats)),encoding="utf8")
            self.assertEqual(list(Trace(root).partition(1)),
                             [(17,2,True,0,2**31-1),(23,1,False,None,0)])
            rows = [(23,1,False,(0,)), (17,2,True,(2**31-1,0,0,0))]
            self.assertEqual(verify(root,rows)["verified_cells"], 5)
            with self.assertRaisesRegex(ValueError,"Missing restored"):
                verify(root,rows[:1])
            with self.assertRaisesRegex(ValueError,"Restored row differs"):
                verify(root,[(23,1,False,(1,))])
            (root/"worker-02.bin").write_bytes(EVENT.pack(17,2,1,0,0,2))
            with self.assertRaisesRegex(ValueError,"Changed worker"):
                verify(root,rows)
