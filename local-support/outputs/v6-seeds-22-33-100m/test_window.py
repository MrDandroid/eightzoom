"""Exercise the queue, continuity and end hook with simulated native side effects only."""
from pathlib import Path
import tempfile
from unittest.mock import patch
import subprocess
import time
import v6_two_seed_window as w

def run_case(stop=False, pressure=False):
    with tempfile.TemporaryDirectory(dir=w.HERE,prefix=".window-test-") as tmp, patch.object(w,"RUN",Path(tmp)):
        root = Path(tmp)
        job=w.Campaign(root)
        d=dict(state="starting", planned=w.END, seeds=list(w.SEEDS),store_gb=9.5,threads=20,
               seed=22,completed_seeds=0,token="test")
        w.desktop._save(job.state_file,d)
        phases=[]
        evals=[]

        def fake_train(a):
            a_plan=w.mixed_run.host_plan(a)
            if stop and len(phases)==1:
                (a.run.parent/"STOP").touch()
                return
            assert a_plan["threads"]==20
            phases.append((a.seed,a.target,a.store_gb))
            ck=a.run/"checkpoints"/f"checkpoint-{a.target}"
            ck.mkdir(parents=True)
            marker={"iteration":a.target,"seed":a.seed,"config_sha256":w.desktop._sha(a.run/"setup.json"),"rules":"zoom8-mixed-depth-v6"}
            for name,key in w.CHECKFILES.items():
                (ck/name).write_bytes(name.encode())
                marker[key]=w.desktop._sha(ck/name)
            w.desktop._save(ck/"complete.json",marker)
            if a.target==w.END:
                # Complete-marker rotation before a later operator resume.
                w.shutil.rmtree(a.run/"checkpoints"/f"checkpoint-{w.EARLY}")

        def fake_export(instance, seedpath, ck, target):
            m=w.desktop._json(ck/"complete.json")
            assert m["iteration"]==target
            folder=seedpath/"exports"/str(target)
            folder.mkdir(exist_ok=True,parents=True)
            (folder/"policy.bin.export.json").write_text("{}")

        class VirtualRam:
            count=0
            def __call__(self):
                self.count+=1
                return w.SimpleNamespace(available=(22 if pressure and self.count<4 else 26)*2**30)

        vr=VirtualRam()
        def fake_eval(command, **kwargs):
            assert command[-2:]==["--run-root",str(root)]
            evals.append(command)
            return subprocess.CompletedProcess(command,0)
        with patch.object(w.mixed_run,"train",fake_train), patch.object(w.desktop.Campaign,"_export",fake_export), \
             patch.object(w.psutil,"virtual_memory",vr), patch.object(w.subprocess,"run",fake_eval), \
             patch.object(w.time,"sleep",lambda _:None):
            job.worker("test")
            if stop:
                assert job._read()["state"]=="stopped" and not evals and len(phases)==1
                assert not (root/"seed-33").exists()
            else:
                assert job._read()["state"]=="complete" and len(evals)==1
                assert phases==[(s,t,b) for s in (22,33) for t,b in ((w.FIRST,9.5),(w.EARLY,9.5),(w.END,9.3))]
                for s in w.SEEDS:
                    j=root/f"seed-{s}"
                    assert not (j/"checkpoints"/f"checkpoint-{w.EARLY}").exists()
                    assert (j/"audit-checkpoints"/f"checkpoint-{w.EARLY}"/"complete.json").is_file()
                    job._train(job._read(),j,s,w.EARLY)
                    job._export(j,j/"checkpoints"/f"checkpoint-{w.EARLY}",w.EARLY)
        return phases
if __name__=="__main__":
    print("queued stages with initial RAM wait:",run_case(pressure=True))
    print("manual stop before next stage:",run_case(stop=True))
