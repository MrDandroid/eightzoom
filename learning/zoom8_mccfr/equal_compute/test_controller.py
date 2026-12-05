"""Control-plane and OS accounting checks. These tests never execute the poker program."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from controller import Campaign, Incomparable, ORDER, ProgressLog, UserStop, save, validate_end


PLAN=dict(jobs=ORDER,cpu_budget_seconds=72000,cpu_tolerance_seconds=360,threads=20,store_gb=9.5,
          min_available_ram_gib=4,min_free_disk_gib=50,iteration_ceiling=100000000)


class BoundaryTests(unittest.TestCase):
    def test_budget_and_hard_stops(self):
        base=dict(reason="cpu_budget",cpu_at_boundary_seconds=72000.1,cpu_budget_seconds=72000,
                  store_full=False,resource_halt=False)
        self.assertEqual(validate_end(base,PLAN),72000.1)
        for update in [dict(reason="stop_file"),dict(reason="target"),dict(reason="store_capacity"),
                       dict(cpu_at_boundary_seconds=71999.99),dict(cpu_at_boundary_seconds=72360.1),
                       dict(cpu_at_boundary_seconds=float("nan")),dict(store_full=True)]:
            with self.subTest(update=update),self.assertRaises(Incomparable):
                validate_end(base | update,PLAN)

    def test_incremental_logs(self):
        with tempfile.TemporaryDirectory() as td:
            log=Path(td)/"native.log"
            log.write_bytes(b'{"progress":256}\n{"pro')
            p=ProgressLog(log)
            p.read()
            self.assertEqual(p.iteration,256)
            with log.open("ab") as f:
                f.write(b'gress":1024,"snapshot_count":1}\n{"finished_at":1024}\r\n')
            p.read()
            self.assertEqual((p.iteration,p.snapshots,p.final),(1024,1,{"finished_at":1024}))


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        save(self.root/"protocol.json",PLAN,exclusive=True)
        self.session=Campaign(self.root)

    def test_status_and_init_have_no_write_or_training_side_effects(self):
        self.assertEqual(self.session.idle()["state"],"idle")
        self.assertEqual([p.name for p in self.root.iterdir()],["protocol.json"])

    def test_protected_stop_prevents_judging_and_retains_run_claim(self):
        with patch.object(self.session,"preflight"),patch.object(self.session,"guarded") as judge:
            with patch.object(self.session,"run_job",side_effect=Incomparable("store limit")) as job:
                self.session.run()
            self.assertEqual(job.call_count,1)
            judge.assert_not_called()
            self.assertEqual(self.session.state["state"],"inconclusive")
            self.assertTrue((self.session.runtime/"started.json").is_file())
            with self.assertRaises(FileExistsError):
                self.session.run()

    def test_all_jobs_finish_before_one_judge(self):
        def result(*args,**kwargs):
            (self.root/"evaluation").mkdir()
            save(self.root/"evaluation/result.json",{"status":"INCONCLUSIVE"},exclusive=True)
        with patch.object(self.session,"preflight"),patch.object(self.session,"run_job",
                 return_value={"cpu_at_boundary_seconds":72000.2}) as job:
            with patch.object(self.session,"guarded",side_effect=result) as judge:
                self.session.run()
        self.assertEqual([x.args[0] for x in job.call_args_list],ORDER)
        self.assertEqual(judge.call_count,1)
        self.assertEqual(self.session.state["jobs_completed"],6)
        self.assertEqual(self.session.state["state"],"complete")

    @unittest.skipUnless(os.name=="nt","Windows native process control")
    def test_windows_supervises_nontraining_child_with_exact_cpu_accounting(self):
        self.session.runtime.mkdir()
        stats=self.session.guarded([sys.executable,"-c","print(sum(range(1000000)))"],self.root/"child.log")
        self.assertGreaterEqual(stats["job_process_count"],1)
        self.assertGreater(stats["child_cpu_seconds"],0)
        self.assertEqual((self.root/"child.log").read_text().strip(),"499999500000")
        self.session.user_stop.touch()
        with self.assertRaises(UserStop):
            self.session.guarded([sys.executable,"-c","print(0)"],self.root/"another.log")
        self.assertFalse((self.root/"another.log").exists())


if __name__=="__main__":
    unittest.main()
