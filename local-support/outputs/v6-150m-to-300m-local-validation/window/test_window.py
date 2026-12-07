"""Disjoint, tiny subprocess fixtures exercise the manual queue, restart and auto-evaluation."""
from pathlib import Path
import json, sys, tempfile, unittest
from unittest.mock import patch
from start import Session, ui, guards, SEEDS, FIRST, START, END, STAGES, THREADS, PROTOCOL, FILES, PY, HERE, result_message

FAKE_NATIVE = """
import hashlib, json, sys
from pathlib import Path
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,obj):p.write_text(json.dumps(obj),encoding="utf8")
if sys.argv[1]=="train-extension":
    job=Path(sys.argv[2]);target=int(sys.argv[3]);seed=int(job.name.split('-')[-1]);ck=job/f'checkpoint-{target}';ck.mkdir()
    with (job.parent.parent/"operations").open('a') as f: print(seed,target,file=f)
    start=job/"checkpoint-150000000";p=json.loads((start/"complete.json").read_bytes())
    p.update(iteration=target,snapshot_count=84 if target==151032000 else 169,last_snapshot_iteration=151032000 if target==151032000 else 298592000)
    for name,tag in [('blueprint.bin','checkpoint_sha256'),('snapshots.sum','snapshot_sha256'),('preflop-fill.bin','preflop_fill_sha256')]:
        (ck/name).write_bytes(f'{target}-{seed}-{name}'.encode());p[tag]=sha(ck/name)
    put(ck/"complete.json",p)
    print(json.dumps({"iteration":target}))
elif sys.argv[1]=="export-average":
    ck=Path(sys.argv[2]);out=Path(sys.argv[3]);m=json.loads((ck/'complete.json').read_bytes())
    out.write_bytes((ck/'blueprint.bin').read_bytes());put(Path(str(out)+'.export.json'),dict(m,policy_sha256=sha(out),mode='average_or_uniform'))
else:raise SystemExit(2)
"""
FAKE_EVAL = """
import sys,json
from pathlib import Path
r=Path(__file__).resolve().parent.parent
assert sys.argv[1:]==['final']
for s in [11,22,33]:
 for n in [151032000,300000000]:
  assert json.loads((r/'exports'/str(s)/str(n)/'validated.json').read_bytes())['iteration']==n
out=r/'evaluation/final';out.mkdir()
metric={'point':0.15,'ci95':[-0.1,0.4]}
verdict={'status':'INCONCLUSIVE','recommend_paid_bounded_only':False,'protocol_sha256':'FROZEN_FOR_TEST','whole_gain':metric,'joint_gain':metric,'tail_change':metric}
(out/'verdict.json').write_text(json.dumps(verdict));(out/'验收结果.txt').write_text('测试验收',encoding='utf8')
"""

class Fixture(Session):
    def preflight(self):return {}
    def check_evaluator(self):return
    def guarded(self,data,args,log,**kw):
        return super().guarded(data,[PY,self.root/'fake_native.py',*args[1:]],log,**kw)

class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=HERE)
        self.root=Path(self.tmp.name)
        self.s=Fixture(self.root)
        for seed in SEEDS:
            job=self.s.job(seed);source=job/f'checkpoint-{START}';source.mkdir(parents=True)
            ui._save(job/'config.json',{'seed':seed});ui._save(job/'extension.json',{'end':END})
            ui._save(source/'complete.json',dict(iteration=START,seed=seed,rules=guards.PROFILES['v6'],collisions=0,
                runtime_threads=THREADS,full=False,config_sha256=ui._sha(job/'config.json'),extension_sha256=ui._sha(job/'extension.json')))
        self.s.eval.parent.mkdir()
        (self.root/'fake_native.py').write_text(FAKE_NATIVE,'utf8');self.s.eval.write_text(FAKE_EVAL.replace('FROZEN_FOR_TEST',PROTOCOL),'utf8')
    def tearDown(self):self.tmp.cleanup()
    def test_queue_and_reopen(self):
        # Opening/status must never start the worker or create a fresh training checkpoint.
        self.assertEqual(self.s.status()['state'],'idle');self.assertFalse((self.root/'operations').exists())
        d=self.s.initial()
        self.s.train_stage(d,11,FIRST);self.s.verify_stage(d,11,FIRST)
        self.s.stop.touch();self.s.run_queue(d)
        self.assertEqual(self.s.journal()['state'],'stopped')
        self.s.stop.unlink()
        self.s.run_queue(self.s.journal())
        self.assertEqual(self.s.journal()['state'],'complete')
        message = self.s.journal()['message']
        for label in ('本轮不建议租服务器','原本都有打法的局面','整手扣抽水收益','最差 10% 平均收益','+0.15 BB/手'):
            self.assertIn(label,message)
        self.assertEqual((self.root/'operations').read_text().splitlines(),[f'{s} {n}' for s in SEEDS for n in STAGES])
        self.assertTrue((self.s.final/'verdict.json').exists())
        for s in SEEDS:
            for n,(count,last) in STAGES.items():
                r=ui._json(self.s.export(s,n)/'validated.json')
                self.assertEqual((r['snapshot_count'],r['last_snapshot_iteration'],r['protocol_sha256']),(count,last,PROTOCOL))
        (self.s.export(33,END)/'policy.bin').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):self.s.verify_stage(d,33,END)
    def test_wrong_threads(self):
        with self.assertRaises(ValueError):self.s.launch(1)
    def test_manual_window_controls_render_without_starting(self):
        import tkinter as tk
        from tkinter import ttk
        import start
        top=tk.Tk(); top.withdraw()
        def inspect():
            pane=next(x for x in top.winfo_children() if isinstance(x,ttk.Frame))
            self.assertFalse(pane.start_button.instate(['disabled']))
            self.assertEqual(pane.start_button.cget('text'),'开始续训')
            self.assertTrue(pane.thread_entry.instate(['disabled']))
            self.assertEqual(pane.threads.get(),'20')
            self.assertEqual(pane.last_status['iteration'],START)
            self.assertEqual(pane.progress.cget('value'),0.0)
            self.assertIn('1.5 亿次续到 3 亿次',pane.target_text.get())
            self.assertIn('150,000,000',pane.iterations_text.get())
            self.assertFalse((self.root/'operations').exists())
        try:
            with patch('tkinter.Tk',return_value=top),patch('start.Session',return_value=self.s),patch.object(top,'mainloop',inspect):
                start.gui()
        finally: top.destroy()
    def test_refuse_unverified_final(self):
        d=self.s.initial();self.s.train_stage(d,11,FIRST)
        m=self.s.job(11)/f'checkpoint-{FIRST}'/'complete.json'
        ui._save(m,ui._json(m)|{'snapshot_count':83})
        with self.assertRaises(ValueError):self.s.verify_stage(d,11,FIRST)
        self.assertFalse(self.s.export(11,FIRST).exists())
    def test_result_identity_and_direction(self):
        metric={'point':3.2,'ci95':[0.1,6.3]}
        v=dict(status='PASS',recommend_paid_bounded_only=True,protocol_sha256=PROTOCOL,
               joint_gain=metric,whole_gain=metric,tail_change=dict(point=-.1,ci95=[-.3,.1]))
        self.assertIn('值得考虑一次有预算上限',result_message(v))
        self.assertIn('-0.10 BB/手',result_message(v))
        with self.assertRaises(ValueError):result_message(v|dict(protocol_sha256='other'))
        with self.assertRaises(ValueError):result_message(v|dict(recommend_paid_bounded_only=False))
    def test_frozen_evaluator_files_required(self):
        Session().check_evaluator()
        with self.assertRaises(ValueError):
            Session.check_evaluator(self.s)
if __name__=='__main__':unittest.main()

