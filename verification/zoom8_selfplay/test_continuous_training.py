"""Controller recovery loop with tiny fake native receipts; never trains."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json

from . import live_training as live


class ContinuousControllerTests(TestCase):
    def test_two_autosaves_continue_without_final_target_until_manual_stop(self):
        with TemporaryDirectory(dir=live.OUTPUTS/'zoom8-validation-tmp') as tmp:
            outputs=Path(tmp).resolve();root=outputs/'zoom8-live-training-test';root.mkdir()
            base=outputs/'source';base.mkdir();(base/'config.json').write_text('{}')
            exe=outputs/'trainer.exe';exe.write_bytes(b'test fixture, never executed')
            game=live.read(live.REPO/'configs/zoom8-selfplay-current.json')
            source=dict(format='zoom8-lazy-growth-v1',seed=11,completed_boundary=1000000,
                        game=game,runtime_allocation_slots=1<<26)
            live.atomic(base/'manifest.json',source)
            capacity=dict(allocation_slots=1<<26,index_max_infosets=100,index_capacity=142)
            live.atomic(root/'source.json',dict(manifest=str(base/'manifest.json'),workers=20,
                requested_threads=0,continuous=True,rss_limit_bytes=20*live.GIB,capacity_plan=capacity))
            live.atomic(root/'status.json',dict(requested_workers=20,started=1))
            commands=[]

            def fake_native(command,**kwargs):
                commands.append(command)
                target=int(command[command.index('--target')+1])
                model=root/'model';m=live.read(model/'manifest.json')
                m['completed_boundary']=target;live.atomic(model/'manifest.json',m)
                kwargs['stderr'].write((json.dumps(dict(event='growth-boundary',boundary=target,seconds=1))+'\n').encode())
                kwargs['stderr'].flush()
                kwargs['stdout'].write((json.dumps(dict(status='completed',boundary=target,live_stop_reason=None))+'\n').encode())
                kwargs['stdout'].flush()
                if len(commands)==2:(root/'STOP').touch()
                return SimpleNamespace(pid=123,returncode=0,poll=lambda:0)

            tree=SimpleNamespace(sample=lambda:dict(rss=live.GIB,cpu_seconds=1),stop=lambda:None)
            with patch.object(live,'OUTPUTS',outputs),patch.object(live,'CURRENT',outputs/'current.json'), \
                    patch.object(live,'EXE',exe),patch.object(live,'controller_lock',return_value=nullcontext()), \
                    patch.object(live,'plan_from_manifest',return_value=capacity), \
                    patch.object(live,'checkpoint_disk_reserve',return_value=live.GIB), \
                    patch('verification.zoom8_selfplay.resource_estimator.host_info',return_value=SimpleNamespace(bucket_bytes=1)), \
                    patch.object(live.psutil,'virtual_memory',return_value=SimpleNamespace(available=8*live.GIB)), \
                    patch.object(live.shutil,'disk_usage',return_value=SimpleNamespace(free=200*live.GIB)), \
                    patch.object(live.subprocess,'Popen',side_effect=fake_native), \
                    patch.object(live,'ProcessTree',return_value=tree):
                live.run(root)
            state=live.read(root/'status.json');config=live.read(root/'run-config.json')
            self.assertNotEqual(state['state'],'failed',state)
            self.assertEqual([int(c[c.index('--target')+1]) for c in commands],[1050000,1100000])
            self.assertEqual(state['sessions'],2)
            self.assertEqual(state['last_saved_iteration'],1100000)
            self.assertEqual(state['stop_reason'],'user_stop')
            self.assertIsNone(config['target_iteration']);self.assertIsNone(config['deadline'])
            self.assertIsNone(config['rss_limit']);self.assertEqual(config['disk_floor'],50*live.GIB)

    def test_next_checkpoint_reserves_raw_and_sums_even_on_first_legacy_resume(self):
        with TemporaryDirectory(dir=live.OUTPUTS/'zoom8-validation-tmp') as tmp:
            files=[]
            for name,n in [('raw',16),('average',16),('sums',8)]:
                p=Path(tmp)/name;p.write_bytes(bytes(n));files.append(str(p))
            m=dict(completed_boundary=1000,raw_proofs={'1000':dict(path=files[0])},
                   post_model=dict(path=files[1]),post_sums=dict(path=files[2]))
            self.assertEqual(live.checkpoint_disk_reserve(m),30+live.GIB)
