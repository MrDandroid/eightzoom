"""V6 local extension controller. Opening this file only displays the manual Start button."""
import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUNDLE = Path("E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台")
sys.path.insert(0, str(BUNDLE))
from verification.zoom8_selfplay import fixed_campaign as ui, mixed_run as guards

PROTOCOL = "de95415bb94f7e22cd89643a33e4a7d1d7c2c874b85cc3a06c92af26def7b0e4"
EVALUATION_FILES = {
    "evaluate.py": "53c34c05549c16c8b162ebd6649576bc723a8c9ea170526af4f6c5970f71a6cc",
    "v6_extension_evaluate.exe": "7040ae80c99a07c0aace65bac4b87f0864c364f7473d14a0fea5addf7f76345f",
    "scoring.py": "be87c3a45ead2fdd84e9f9d2330a78b2f2b9708a675a79a4d83b972220162d7e",
    "qa_equal/qa.json": "c36e98b2fef160f2737e1af0587a8efa67aa79e8142cb2d6330591335bd25afa",
    "qa_historical/qa.json": "b8e66cbba8a0a91dd1e85a2d6cf50cd138722f322ab162b43437fb4a6d013e5c",
}
SEEDS = (11, 22, 33)
START, FIRST, END = 150_000_000, 151_032_000, 300_000_000
STAGES = {FIRST: (84, FIRST), END: (169, 298_592_000)}
THREADS = 20
PY = Path("E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe")
BUCKETS = BUNDLE / "buckets"
FILES = {"blueprint.bin":"checkpoint_sha256", "snapshots.sum":"snapshot_sha256",
         "preflop-fill.bin":"preflop_fill_sha256"}
read, digest, write = ui._json, ui._sha, ui._save


def result_message(verdict):
    status = verdict["status"]
    if verdict["protocol_sha256"] != PROTOCOL or status not in ("PASS", "FAIL", "INCONCLUSIVE"):
        raise ValueError("验收结果与本轮冻结方案不符")
    approved = verdict["recommend_paid_bounded_only"]
    if approved is not (status == "PASS"):
        raise ValueError("验收结论与服务器建议不一致")
    lines = [f"{status} · " + ("值得考虑一次有预算上限的服务器验证" if approved else "本轮不建议租服务器")]
    for field, name, unit in (("joint_gain", "原本都有打法的局面", "BB/100"),
                              ("whole_gain", "整手扣抽水收益", "BB/100"),
                              ("tail_change", "最差 10% 平均收益", "BB/手")):
        metric = verdict[field]
        point = metric["point"]
        low, high = metric["ci95"]
        if not all(math.isfinite(x) for x in (point, low, high)) or not low <= point <= high:
            raise ValueError(f"{name}的验收数值异常")
        lines.append(f"{name}变化  {point:+.2f} {unit}  （95% 区间 {low:+.2f} 至 {high:+.2f}）")
    return "\n".join(lines)


class Session:
    def __init__(self, root=ROOT):
        self.root = root
        self.runtime = root/"window"/"runtime"
        self.runtime.mkdir(exist_ok=True, parents=True)
        self.state = self.runtime/"status.json"
        self.stop = self.runtime/"STOP"
        self.native = root/"bin"/"zoom8_mccfr.exe"
        self.eval = root/"evaluation"/"evaluate.py"
        self.final = root/"evaluation"/"final"
        self._speed_stage = None
        self._speed_samples = deque()
        self._disk = None

    def initial(self):
        return dict(state="idle", seed=11, completed_seeds=0, threads=THREADS,
                    planned=END, seeds=list(SEEDS), message="三个 1.5 亿次存档已准备。点击“开始续训”后依次运行。")

    def job(self, seed):
        return self.root/"jobs"/f"seed-{seed}"

    def export(self, seed, target):
        return self.root/"exports"/str(seed)/str(target)

    def journal(self):
        return read(self.state) if self.state.is_file() else self.initial()

    def update(self, data, **kw):
        data.update(kw)
        write(self.state, data)

    def active(self, data):
        for pid, stamp in (("pid","created"), ("child_pid","child_created")):
            if data.get(pid) and ui._alive(data[pid], data.get(stamp)):
                return True
        if data.get("state") in ("starting","training","saving"):
            destinations={str(self.job(s)).casefold() for s in SEEDS}
            for proc in psutil.process_iter(["cmdline"]):
                words={str(x).casefold() for x in proc.info.get("cmdline") or []}
                if (str(self.native).casefold() in words and "train-extension" in words and destinations & words
                    or str(self.eval).casefold() in words and "final" in words):
                    return True
        return False

    def status(self):
        d = self.journal()
        active = self.active(d)
        if d["state"] in ("training","saving","starting") and not active:
            d.update(state="stopped",message="后台进程已结束，可从最近完整存档继续。")
        job = self.job(d["seed"])
        saved,_ = guards.latest(job, guards.PROFILES["v6"])
        iteration = saved
        if active and d["state"] in ("training","saving"):
            iteration = max(saved, ui._native_iteration(job, d.get("stage_start_ns",time.time_ns())))
        now=time.monotonic()
        rate,wait=ui.Campaign._training_speed(self,d,active,now,iteration)
        if self._disk is None or now-self._disk[0] > 5:
            self._disk = now, sum(ui._disk_usage(self.root/x) for x in ("jobs","exports","evaluation") if (self.root/x).is_dir())
        if self.stop.exists() and active and d.get("phase")=="native":
            d.update(state="saving",message="正在保存；停止后可从最近完整存档继续。")
        return dict(d,active=active,iteration=iteration,saved_iteration=saved,speed=rate,progress_wait_seconds=wait,
                    disk_bytes=self._disk[1],disk_free_bytes=shutil.disk_usage(self.root).free)

    def preflight(self):
        if digest(self.root/"protocol.json")!=PROTOCOL:
            raise ValueError("冻结方案校验失败")
        verified=read(self.root/"preflight.json")
        if verified.get("ready") is not True or verified.get("protocol_sha256")!=PROTOCOL or verified.get("trainer_sha256")!=digest(self.native):
            raise ValueError("缺少匹配当前训练器的三个存档的启动前验证")
        if not PY.is_file():
            raise ValueError("本机 Python 不可用")
        self.check_evaluator()
        for s in SEEDS:
            job=self.job(s)
            cfg=guards.validated_config(job/"config.json",guards.PROFILES["v6"])
            last,marker=guards.latest(job,guards.PROFILES["v6"])
            if cfg["seed"]!=s or not START<=last<=END or not (job/"extension.json").is_file() or marker["seed"]!=s:
                raise ValueError(f"种子 {s} 的续训目录或完整存档不符")
        return verified

    def launch(self, threads):
        if threads != THREADS:
            raise ValueError("本轮固定使用 20 个线程")
        with ui._commands(self.runtime):
            d=self.journal()
            if self.active(d) or d["state"]=="complete":
                return
            self.preflight()
            if guards.available_workers()<THREADS:
                raise ValueError("本机可用逻辑处理器不足 20 个")
            if guards.pressure(psutil.virtual_memory().available,shutil.disk_usage(self.root).free)!="ok":
                raise ValueError("当前内存或磁盘已接近保护线")
            self.stop.unlink(missing_ok=True)
            token=uuid.uuid4().hex
            with (self.runtime/"worker.log").open("ab") as log:
                p=subprocess.Popen([str(PY),"-X","utf8",str(Path(__file__).resolve()),"--worker",token],
                                   cwd=HERE,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                   creationflags=ui.HIDDEN)
            ui.CHILDREN[p.pid]=p
            self.update(d,state="starting",phase="checking",token=token,pid=p.pid,created=psutil.Process(p.pid).create_time(),
                        child_pid=None,child_created=None,message="正在复核续训存档。")

    def request_stop(self):
        with ui._commands(self.runtime):
            d=self.journal()
            if self.active(d) and d.get("phase")!="evaluation":
                self.stop.touch(exist_ok=True)

    def guarded(self,data,args,log,*,native=False,env=None):
        ram=psutil.virtual_memory().available
        free=shutil.disk_usage(self.root).free
        if guards.pressure(ram,free)!="ok":
            raise RuntimeError("可用内存或磁盘接近保护线。")
        samples={"seconds":0,"peak_rss":0,"min_ram":ram,"min_disk":free}
        begin=time.monotonic()
        with log.open("xb") as out,subprocess.Popen(list(map(str,args)),cwd=HERE,stdout=out,stderr=subprocess.STDOUT,
                env=env,stdin=subprocess.DEVNULL,creationflags=ui.HIDDEN) as p:
            try:
                watch=psutil.Process(p.pid)
                self.update(data,child_pid=p.pid,child_created=watch.create_time())
                while p.poll() is None:
                    ram=psutil.virtual_memory().available
                    free=shutil.disk_usage(self.root).free
                    samples["min_ram"]=min(samples["min_ram"],ram)
                    samples["min_disk"]=min(samples["min_disk"],free)
                    try:
                        samples["peak_rss"]=max(samples["peak_rss"],watch.memory_info().rss)
                    except psutil.NoSuchProcess:
                        pass
                    pressure=guards.pressure(ram,free)
                    if pressure=="hard_stop":
                        raise RuntimeError("已到 4 GiB 内存或 50 GiB 磁盘硬保护线。")
                    if pressure=="save":
                        self.stop.touch(exist_ok=True)
                    time.sleep(.35)
                if p.returncode:
                    error=ui._tail(log,1600)
                    raise RuntimeError(f"程序退出码 {p.returncode}；详见 {log.name}。"+(error[-1].decode("utf-8","replace")[:220] if error else ""))
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
                samples.update(seconds=round(time.monotonic()-begin,3),exitcode=p.returncode)
                write(log.with_suffix(".json"),samples)
                self.update(data,child_pid=None,child_created=None)
        return samples

    def train_stage(self,data,seed,target):
        job=self.job(seed)
        last,_=guards.latest(job,guards.PROFILES["v6"])
        if last>=target:
            return
        budget=guards.capacity(psutil.virtual_memory().available,shutil.disk_usage(self.root).free,
                               guards.available_workers(),THREADS,None)["store_gb"]
        # Select only runtime allocation; the absolute training and averaging schedule stays frozen.
        store=min(9.3,round(budget-.2,1))
        guards.capacity(psutil.virtual_memory().available,shutil.disk_usage(self.root).free,
                        guards.available_workers(),THREADS,store)
        env=guards.child_environment(BUCKETS,self.stop,THREADS,store)
        now=time.time_ns()
        log=job/f"native-{now}.log"
        self.update(data,state="training",phase="native",stage_start_ns=now,stage_target=target,
                    message=f"种子 {seed} · 20 线程 · 本段目标 {target:,} 次")
        self.guarded(data,[self.native,"train-extension",job,target,315360000],log,native=True,env=env)
        last,marker=guards.latest(job,guards.PROFILES["v6"])
        if not self.stop.exists() and (last!=target or marker.get("full") or marker.get("resource_halt")):
            raise RuntimeError(f"种子 {seed} 未完成目标 {target:,}，最近完整存档 {last:,}。")

    def check_export(self, seed,target,folder):
        job=self.job(seed)
        mark=read(folder/"checkpoint.json")
        side=read(folder/"policy.bin.export.json")
        expected_count,last=STAGES[target]
        cpath=job/"config.json"
        expected=dict(seed=seed,iteration=target,snapshot_count=expected_count,last_snapshot_iteration=last,
                      config_sha256=digest(cpath),extension_sha256=digest(job/"extension.json"))
        if any(mark.get(k)!=v for k,v in expected.items()) or mark["runtime_threads"]!=20 or mark["full"] or mark["collisions"]:
            raise ValueError(f"种子 {seed} 第 {target} 次存档的身份、快照或训练状态异常")
        if side["mode"]!="average_or_uniform" or side["rules"]!=guards.PROFILES["v6"]:
            raise ValueError("平均策略导出模式不符")
        for k in ("seed","iteration","config_sha256","extension_sha256","checkpoint_sha256","snapshot_sha256","preflop_fill_sha256"):
            if side.get(k)!=mark[k]:
                raise ValueError(f"种子 {seed} 的平均策略与原始存档不符：{k}")
        h=digest(folder/"policy.bin")
        if side["policy_sha256"]!=h:
            raise ValueError("导出的策略哈希不符")
        return expected|{key:mark[key] for key in FILES.values()}|dict(policy_sha256=h,protocol_sha256=PROTOCOL)

    def verify_stage(self,data,seed,target):
        folder=self.export(seed,target)
        if folder.exists():
            if self.check_export(seed,target,folder)!=read(folder/"validated.json"):
                raise ValueError("先前保存的验证凭据与策略不符")
            return
        ck=self.job(seed)/f"checkpoint-{target}"
        mark=read(ck/"complete.json")
        for name,key in FILES.items():
            if digest(ck/name)!=mark[key]:
                raise ValueError(f"种子 {seed} 的 {name} 校验失败")
        folder.parent.mkdir(parents=True,exist_ok=True)
        now=time.time_ns()
        with tempfile.TemporaryDirectory(dir=folder.parent,prefix=".export-") as tmp:
            stage=Path(tmp)/"publish"
            stage.mkdir()
            shutil.copyfile(ck/"complete.json",stage/"checkpoint.json")
            self.guarded(data,[self.native,"export-average",ck,stage/"policy.bin"],self.runtime/f"export-{seed}-{now}.log")
            details=self.check_export(seed,target,stage)
            write(stage/"validated.json",details)
            stage.rename(folder)

    def evaluate(self,data):
        self.check_evaluator()
        self.update(data,state="saving",phase="evaluation",message="三个种子已保存。正在运行冻结的新牌序验收。")
        now=time.time_ns()
        with (self.runtime/f"evaluation-{now}.log").open("xb") as out:
            with subprocess.Popen([str(PY),"-X","utf8",str(self.eval),"final"],cwd=self.eval.parent,
                    stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=ui.HIDDEN) as p:
                self.update(data,child_pid=p.pid,child_created=psutil.Process(p.pid).create_time())
                rc=p.wait()
            self.update(data,child_pid=None,child_created=None)
        if rc: raise RuntimeError("训练模型已保存。冻结验收未完成，详见 evaluation 日志。")
        result=(self.final/"验收结果.txt").read_text("utf-8-sig")
        if not result.strip() or not (self.final/"verdict.json").is_file():
            raise ValueError("验收返回但缺少最终报告或判定")
        self.update(data,state="complete",phase="final",message=result_message(read(self.final/"verdict.json")))

    def check_evaluator(self):
        for name, expected in EVALUATION_FILES.items():
            path = self.eval.parent / name
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f"本轮验收程序或测试凭据校验失败 · {name}")

    def run_queue(self,data):
        self.preflight()
        for index,seed in enumerate(SEEDS):
            if self.stop.exists():break
            self.update(data,state="starting",seed=seed,completed_seeds=index,phase="checking",message=f"核对种子 {seed} 的完整存档。")
            for target in STAGES:
                if self.stop.exists():break
                if self.export(seed,target).is_dir():
                    self.verify_stage(data,seed,target)
                    continue
                self.train_stage(data,seed,target)
                if self.stop.exists():break
                self.update(data,state="saving",phase="export",message=f"重新打开第 {target:,} 次存档，核对快照并导出策略。")
                self.verify_stage(data,seed,target)
            if not self.stop.exists():self.update(data,completed_seeds=index+1)
        if self.stop.exists():
            self.update(data,state="stopped",phase="stopped",message="已停止，可从最近的完整存档继续。")
        else:
            self.evaluate(data)

    def worker(self,token):
        with ui._commands(self.runtime):
            data=self.journal()
            if data.get("token")!=token: return
        try:
            self.run_queue(data)
        except Exception as e:
            self.update(data,state="error",phase="error",message=str(e))
            raise


def gui():
    import tkinter as tk
    from tkinter import ttk
    from verification.zoom8_selfplay.fixed_campaign_ui import FixedCampaignPane
    from verification.zoom8_selfplay.resource_estimator_ui import configure_window
    class Pane(FixedCampaignPane):
        def refresh(self):
            super().refresh()
            d=self.last_status
            if not d:return
            self.thread_entry.state(["disabled"])
            self.target_text.set("种子 11 → 22 → 33  ·  每个从 1.5 亿次续到 3 亿次  ·  20 线程")
            self.seed_text.set(f"当前种子 {d['seed']}    ·    已完成 {d['completed_seeds']} / 3 个种子")
            value=max(0,min(END-START,d['iteration']-START))
            pct=100*value/(END-START)
            self.iterations_text.set(f"本种子本轮新增  {value:,} / {END-START:,} （{pct:.2f}%）    ·    累计 {d['iteration']:,} 次")
            self.progress.configure(value=pct)
            if d["state"]=="idle":self.start_button.configure(text="开始续训")
            if d.get("phase")=="evaluation":
                self.state_text.set("正在独立验收")
                self.speed_text.set("训练已结束，正在比较完整牌局收益与最差 10%。")
                self.stop_button.state(["disabled"])
            if d["state"]=="complete":
                self.state_text.set("训练与验收均已完成")
                self.start_button.configure(text="验收已完成")
    root=tk.Tk()
    configure_window(root)
    root.title("eightzoom · V6 本机续训 · 1.5 亿 → 3 亿 · 三种子")
    session=Session()
    pane=Pane(root,session,threads=20,title="50–300BB 混合筹码自我对弈训练 · V6",
              rake_text="翻前结束免抽水，翻后抽 5%，每手封顶 5BB")
    ttk.Label(pane,text="每个种子的第一份新快照会重新打开并核对。三个种子全部完成后自动验收。").pack(before=pane.target_label,anchor="w")
    def show_result():
        p=session.final/"验收结果.txt"
        if p.is_file():os.startfile(p)
        else:pane.feedback.set("验收完成后可打开最终报告。")
    ttk.Button(pane,text="查看验收报告",command=show_result).pack(anchor="w",pady=5)
    pane.pack(fill="both",expand=True)
    root.after(200,root.lift)
    root.mainloop()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--status",action="store_true")
    args=parser.parse_args()
    if args.worker:Session().worker(args.worker)
    elif args.status:print(json.dumps(Session().status(),ensure_ascii=False))
    else:gui()

