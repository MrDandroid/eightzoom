"""Desktop controller for three serial fixed-200BB compact self-play trajectories."""
import argparse
from collections import deque
from contextlib import contextmanager
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import uuid

import psutil
from . import live_training, mixed_run


ROOT = Path(__file__).resolve().parents[2]
GENERATED = ROOT / "experiments/generated"
EXE = GENERATED / "zoom8-fixed200-compact-build-v1/release/zoom8_mccfr.exe"
INPUTS = ROOT / "experiments/zoom8-fixed200-compact-training-v1/inputs.json"
BUCKETS = ROOT.parent.parent / "data/eightzoom-real-v1-20261124/buckets-200"
PROFILE = mixed_run.PROFILES["fixed200"]
MODULE = "verification.zoom8_selfplay.fixed_campaign"
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CHILDREN = {}
SPEED_WINDOW_SECONDS = 12
PROGRESS_STALE_SECONDS = 15


def _json(path):
    return json.loads(path.read_bytes())


def _sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _save(path, value):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(12):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(.025)


@contextmanager
def _commands(root):
    """Serialize GUI commands across windows. The OS releases the lock on process exit."""
    with (root / "controller.lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            if not f.seek(0, 2):
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def _alive(pid, created):
    try:
        return abs(psutil.Process(pid).create_time() - created) < .01
    except (psutil.Error, ValueError, TypeError):
        return False


def _tail(path, n=24_576):
    with path.open("rb") as f:
        f.seek(max(0, f.seek(0, 2)-n))
        return f.read().splitlines()


def _native_iteration(job, started_ns):
    logs = [p for p in job.glob("native-*.log") if p.stat().st_mtime_ns >= started_ns]
    if logs:
        for line in reversed(_tail(max(logs, key=lambda p: p.stat().st_mtime_ns))):
            try:
                record = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            for key in ("progress", "iteration"):
                if isinstance(record.get(key), int):
                    return record[key]
    return 0


def _disk_usage(root):
    total = 0
    for directory, _, names in os.walk(root):
        for name in names:
            try:
                total += (Path(directory)/name).stat().st_size
            except FileNotFoundError:
                pass
    return total


def _reason(session):
    """Explain the guard that actually fired using measurements from this invocation."""
    kind=session.get("stop_reason")
    if kind in ("resource_floor","save_before_resource_floor"):
        reasons=[]
        ram=session["min_available_ram_bytes"]
        disk=session["min_free_disk_bytes"]
        if ram<=mixed_run.MIN_RAM+mixed_run.GIB:
            reasons.append(f"系统可用内存降至 {ram/mixed_run.GIB:.2f} GiB，保护线 4 GiB")
        if disk<=mixed_run.MIN_DISK+2*mixed_run.GIB:
            reasons.append(f"磁盘可用空间降至 {disk/mixed_run.GIB:.2f} GiB，保护线 50 GiB")
        return "；".join(reasons) or "训练已触发系统资源保护"
    if kind=="trainer_capacity":
        return "原生训练器已触及策略表容量或内部资源保护线"
    return f"原生训练异常结束（{kind or '未记录原因'}，退出码 {session.get('exitcode')}）"


class Campaign:
    module = MODULE
    profile_name = "fixed200"
    trainer = EXE
    buckets = BUCKETS

    def _valid_budget(self, planned):
        return planned >= 64 and planned % 4 == 0

    def __init__(self, root, planned=100_000_000, seeds=(11,22,33), store_gb=6.0):
        self.root = Path(root).resolve()
        self.seeds = tuple(seeds)
        self.planned = planned
        self.store = store_gb
        if (not self.root.is_relative_to(GENERATED.resolve()) or self.root == GENERATED.resolve()
            or not self._valid_budget(planned) or not self.seeds or len(set(seeds)) != len(seeds)
            or any(not 0 <= seed < 2**64 for seed in seeds)):
            raise ValueError("训练目录、总迭代数或随机种子设置无效")
        self.state_file = self.root/"controller.json"
        self._disk = None
        self._speed_stage = None
        self._speed_samples = deque()

    def _plan(self, threads):
        return mixed_run.host_plan(SimpleNamespace(run=self.root, threads=threads, store_gb=self.store))

    def _targets(self):
        return (self.planned//4, self.planned//2, self.planned)

    def _training_horizon(self):
        return self.planned

    def _prepare_job(self, job, seed):
        job.mkdir(exist_ok=True)

    def _inputs(self):
        manifest = _json(INPUTS)
        return manifest["trainer_sha256"], manifest["bucket_hashes"]

    def _saved(self, job, seed):
        # Windows can briefly deny reads when the trainer publishes a marker.
        # Keep checksum/format errors visible and only retry temporary file locks.
        for attempt in range(5):
            try:
                saved, _ = mixed_run.latest(job/"checkpoints", mixed_run.PROFILES[self.profile_name])
                return saved
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(.025)

    def _read(self):
        if not self.state_file.exists():
            return dict(state="idle", seed=self.seeds[0], completed_seeds=0, threads=0, message="")
        data = _json(self.state_file)
        if (data["planned"], data["seeds"], data["store_gb"]) != (self.planned, list(self.seeds), self.store):
            raise ValueError("该目录已有不同日程，请使用原来的训练配置")
        return data

    def _operator(self, data):
        if _alive(data.get("child_pid"), data.get("child_created")):
            return True
        # A coordinator can disappear between spawning a guarded trainer and recording its PID.
        paths = {str(self.root/f"seed-{s}").casefold() for s in self.seeds}
        for proc in psutil.process_iter(["cmdline"]):
            args = proc.info["cmdline"] or []
            argset={str(x).casefold() for x in args}
            native=bool(args and Path(args[0]).name.lower()==self.trainer.name.lower())
            if (self.module in args and data.get("token") in args and str(self.root) in args
                or "verification.zoom8_selfplay.mixed_run" in args and paths & argset
                or native and "train" in args and any(str(Path(p)/"checkpoints").casefold() in argset for p in paths)):
                return True
        return False

    def _training_speed(self, data, active, now, iteration):
        samples = self._speed_samples
        if not active or data["state"] != "training":
            self._speed_stage = None
            samples.clear()
            return None, None

        stage = (data.get("pid"), data.get("created"), data["seed"], data.get("stage_start_ns"))
        if stage != self._speed_stage or (samples and iteration < samples[-1][1]):
            samples.clear()
            self._speed_stage = stage

        if not samples or iteration > samples[-1][1]:
            if samples and now - samples[-1][0] >= PROGRESS_STALE_SECONDS:
                samples.clear()
            samples.append((now, iteration))
            # Keep the sample at or just before the start of the rolling window.
            while len(samples) > 1 and samples[1][0] <= now - SPEED_WINDOW_SECONDS:
                samples.popleft()

        last_time, last_iteration = samples[-1]
        age = now - last_time
        if age >= PROGRESS_STALE_SECONDS:
            return None, int(age)
        first_time, first_iteration = samples[0]
        elapsed = last_time - first_time
        # At attachment the first poll may be just before a progress message.
        if elapsed < 3:
            return None, None
        return (last_iteration - first_iteration) / elapsed, None

    def status(self):
        for pid, process in list(CHILDREN.items()):
            if process.poll() is not None:
                CHILDREN.pop(pid, None)
        data = self._read().copy()
        active = bool(data.get("pid") and _alive(data["pid"],data.get("created")))
        if not active and data["state"] in ("starting", "training", "saving"):
            active = self._operator(data)
            data.update(state="saving" if active else "stopped",
                        message="后台训练仍在运行" if active else "上一次进程已结束，可从完整存档继续")
        job = self.root / f"seed-{data['seed']}"
        saved = self._saved(job, data["seed"])
        iteration = saved
        if active and data["state"] in ("training","saving"):
            iteration = max(saved, _native_iteration(job, data.get("stage_start_ns", 0)))
            if (self.root/"STOP").exists():
                data.update(state="saving", message="已请求停止，正在等待完整存档")
        now = time.monotonic()
        speed, wait_seconds = self._training_speed(data, active, now, iteration)
        if not self._disk or now-self._disk[0]>=4 or not active:
            self._disk=(now,_disk_usage(self.root))
        disk_root = GENERATED if GENERATED.exists() else ROOT
        return dict(**data, active=active, iteration=iteration, saved_iteration=saved,
                    disk_bytes=self._disk[1], disk_free_bytes=shutil.disk_usage(disk_root).free,
                    speed=speed, progress_wait_seconds=wait_seconds) | {"planned":self.planned, "seeds":list(self.seeds)}

    def launch(self, threads=0):
        if live_training.active_run():
            raise ValueError("旧版训练正在运行。请先保存并停止旧任务。")
        if self.root.exists() and not self.state_file.exists() and any(
                path.name not in ("controller.lock","controller.log") for path in self.root.iterdir()):
            raise ValueError("该目录已有其他实验文件，必须使用独立的训练目录")
        self.root.mkdir(parents=True, exist_ok=True)
        with _commands(self.root):
            current = self.status()
            if current["active"] or current["state"]=="complete":
                return
            plan = self._plan(threads)
            (self.root/"STOP").unlink(missing_ok=True)
            for seed in self.seeds:
                (self.root/f"seed-{seed}"/"STOP").unlink(missing_ok=True)
            token = uuid.uuid4().hex
            args = [sys.executable,"-u","-m",self.module,"--worker",str(self.root),"--token",token,"--planned",str(self.planned),
                    "--seeds",",".join(map(str,self.seeds)),"--store",str(self.store)]
            with (self.root/"controller.log").open("ab") as log:
                p=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                   creationflags=HIDDEN)
            CHILDREN[p.pid]=p
            _save(self.state_file, dict(state="starting",planned=self.planned,seeds=list(self.seeds),
                  store_gb=self.store,threads=plan["threads"],token=token,pid=p.pid,created=psutil.Process(p.pid).create_time(),
                  seed=current["seed"],completed_seeds=current["completed_seeds"],message="正在核对训练器和真实桶表"))

    def request_stop(self):
        if not self.root.is_dir():
            return
        with _commands(self.root):
            if not self.status()["active"]:
                return
            (self.root/"STOP").touch()
            for seed in self.seeds:
                job=self.root/f"seed-{seed}"
                if job.is_dir():
                    (job/"STOP").touch()

    def _train(self, data, job, seed, target):
        self._plan(data["threads"])
        args=[sys.executable,"-u","-m","verification.zoom8_selfplay.mixed_run","train","--run",str(job),
              "--profile",self.profile_name,"--trainer",str(self.trainer),"--buckets",str(self.buckets),"--seed",str(seed),
              "--planned",str(self._training_horizon()),"--target",str(target),"--threads",str(data["threads"]),
              "--store-gb",str(self.store)]
        data.update(state="training",stage_start_ns=time.time_ns(),message="")
        _save(self.state_file,data)
        with subprocess.Popen(args, cwd=ROOT, creationflags=HIDDEN) as proc:
            data.update(child_pid=proc.pid,child_created=psutil.Process(proc.pid).create_time())
            _save(self.state_file,data)
            code=proc.wait()
        if code:
            sessions=[p for p in job.glob("session-*.json") if p.stat().st_mtime_ns>=data["stage_start_ns"]]
            if sessions:
                record=_json(max(sessions,key=lambda p:p.stat().st_mtime_ns))
                if record["stop_reason"] not in ("user_interrupt","user_stop"):
                    raise RuntimeError(_reason(record))
            if not (self.root/"STOP").exists():
                # Preflight and invalid setup errors can precede creation of the native session log.
                lines=_tail(self.root/"controller.log")
                last=lines[-1].decode("utf-8",errors="replace") if lines else ""
                raise RuntimeError(f"训练器退出码 {code}。{last}")

    def _export(self, job, checkpoint, target):
        directory = job/"exports"
        directory.mkdir(exist_ok=True)
        final = directory/str(target)
        policy = final/"policy.bin"
        def validate(path):
            side = _json(Path(str(path)+".export.json"))
            mark = _json(checkpoint/"complete.json")
            if (side["rules"]!=mixed_run.PROFILES[self.profile_name] or side["mode"]!="average_or_uniform"
                or side["iteration"]!=target or side["seed"]!=mark["seed"]
                or mark.get("preflop_fill_sha256")!=side.get("preflop_fill_sha256")
                or (mark.get("mixed_depth") or {}).get("preflop_fill") and not mark.get("preflop_fill_sha256")
                or side["checkpoint_sha256"]!=mark["checkpoint_sha256"] or side["policy_sha256"]!=_sha(path)):
                raise ValueError("导出策略与该完整训练存档不匹配")
        if final.exists():
            validate(policy)
            return
        free = shutil.disk_usage(directory).free
        reserve = 2*(checkpoint/"blueprint.bin").stat().st_size
        if free-reserve<=mixed_run.MIN_DISK or mixed_run.pressure(psutil.virtual_memory().available,free)!="ok":
            raise ValueError("导出空间或系统内存不足，完整训练存档已保留")
        with tempfile.TemporaryDirectory(dir=directory,prefix=".export-") as tmp:
            stage=Path(tmp)/"publish"
            stage.mkdir()
            output=stage/"policy.bin"
            with subprocess.Popen([self.trainer,"export-average",checkpoint,output],creationflags=HIDDEN) as p:
                while p.poll() is None:
                    if mixed_run.pressure(psutil.virtual_memory().available,shutil.disk_usage(directory).free)=="hard_stop":
                        p.kill()
                        p.wait()
                        raise ValueError("导出达到资源保护线，完整训练存档已保留")
                    time.sleep(.15)
                if p.returncode:
                    raise RuntimeError("原生策略导出失败，完整训练存档已保留")
            validate(output)
            stage.rename(final)

    def worker(self, token):
        with _commands(self.root):
            data=self._read()
            # A Windows virtual environment can spawn the actual interpreter under a launcher PID.
            if data.get("token")!=token:
                return
        try:
            trainer_sha, buckets_sha = self._inputs()
            if _sha(self.trainer)!=trainer_sha or any(_sha(self.buckets/name)!=value
                        for name,value in buckets_sha.items()):
                raise ValueError("训练器或真实桶表校验失败")
            stop=self.root/"STOP"
            for index,seed in enumerate(self.seeds):
                if stop.exists():
                    break
                job=self.root/f"seed-{seed}"
                if index < data["completed_seeds"]:
                    for target in self._targets():
                        if not (job/"exports"/str(target)/"policy.bin.export.json").is_file():
                            raise ValueError("已完成种子的平均策略导出缺失")
                    continue
                data.update(seed=seed, completed_seeds=index, state="starting",message="")
                _save(self.state_file,data)
                self._prepare_job(job, seed)
                for target in self._targets():
                    if stop.exists():
                        break
                    ck=job/"checkpoints"/f"checkpoint-{target}"
                    if not (ck/"complete.json").is_file():
                        self._train(data,job,seed,target)
                    if stop.exists():
                        break
                    data.update(state="saving", message=f"正在导出第 {target:,} 次的平均策略")
                    _save(self.state_file,data)
                    self._export(job,ck,target)
                if not (job/"exports"/str(self.planned)/"policy.bin.export.json").is_file():
                    break
                data["completed_seeds"]=index+1
            finished=data["completed_seeds"]==len(self.seeds)
            data.update(state="complete" if finished else "stopped", message="所有策略已导出" if finished else "已停止，可从完整存档继续")
        except Exception as error:
            data.update(state="error",message=str(error))
        _save(self.state_file,data)


DEFAULT = Campaign(GENERATED/"zoom8-fixed200-compact-desktop-100m-v1")


def launch(threads=0):
    DEFAULT.launch(threads)


def request_stop():
    DEFAULT.request_stop()


def status():
    return DEFAULT.status()


def run_worker(campaign_class):
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",required=True,type=Path)
    parser.add_argument("--token",required=True)
    parser.add_argument("--planned",required=True,type=int)
    parser.add_argument("--seeds",required=True)
    parser.add_argument("--store",required=True,type=float)
    args=parser.parse_args()
    campaign_class(args.worker,args.planned,tuple(map(int,args.seeds.split(","))),args.store).worker(args.token)


if __name__=="__main__":
    run_worker(Campaign)
