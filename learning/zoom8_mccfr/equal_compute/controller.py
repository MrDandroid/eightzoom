"""Explicit, one-shot local training queue. Preflight and status never launch a trainer."""
import argparse
from contextlib import closing
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import psutil
if __package__:
    from .checkpoint_payload import verify_encoded_checkpoint
else:
    from checkpoint_payload import verify_encoded_checkpoint

try:
    from windows_jobs import JobObject  # Frozen bundle copy.
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from verification.sharingan_large.guard import JobObject


GIB = 2**30
ORDER = ["v6-11", "v7-11", "v7-22", "v6-22", "v6-33", "v7-33"]
CHECKPOINT_FILES = {
    "blueprint.bin": "checkpoint_sha256",
    "snapshots.sum": "snapshot_sha256",
    "preflop-fill.bin": "preflop_fill_sha256",
}


class Incomparable(Exception):
    """A protected stop or incomplete compute arm invalidates the comparison."""


class UserStop(Exception):
    pass


def require(value, message):
    if not value:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, content, *, exclusive=False):
    raw = json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if exclusive:
        with path.open("x", encoding="utf8") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(raw, encoding="utf8")
        for attempt in range(10):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:  # Windows can briefly lock a reader's open handle.
                if attempt == 9:
                    raise
                time.sleep(.025)


def validate_end(row, protocol):
    if row.get("reason") != "cpu_budget" or row.get("resource_halt") or row.get("store_full"):
        raise Incomparable(f"训练结束原因 {row.get('reason')}，未取得等算力终点；本轮停止。")
    target = protocol["cpu_budget_seconds"]
    used = row["cpu_at_boundary_seconds"]
    if row["cpu_budget_seconds"] != target or not math.isfinite(used) or not target <= used <= target + protocol["cpu_tolerance_seconds"]:
        raise Incomparable(f"批次边界 CPU 实耗 {used} 秒，超过预定误差范围。")
    return used


def cpu_threads():
    try:
        return len(psutil.Process().cpu_affinity())
    except (AttributeError, NotImplementedError):
        return psutil.cpu_count(logical=True) or 0


def total_process_cpu(child):
    # Popen owns a valid handle even after wait(), unlike reopening a completed PID.
    times = [wintypes.FILETIME() for _ in range(4)]
    query = ctypes.WinDLL("kernel32", use_last_error=True).GetProcessTimes
    query.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)]*4)]
    if not query(wintypes.HANDLE(child._handle), *(ctypes.byref(t) for t in times)):
        raise ctypes.WinError(ctypes.get_last_error())
    return sum((t.dwHighDateTime<<32) + t.dwLowDateTime for t in times[2:])/1e7


class ProgressLog:
    """Consume only complete JSON lines, including progress written during the final poll."""
    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.pending = b""
        self.iteration = 0
        self.snapshots = 0
        self.final = {}
        self.street_stats = None

    def read(self):
        with self.path.open("rb") as f:
            f.seek(self.offset)
            lines = (self.pending + f.read()).split(b"\n")
            self.offset = f.tell()
        self.pending = lines.pop()
        for line in lines:
            if not line.startswith(b"{"):
                continue
            row = json.loads(line)
            self.iteration = max(self.iteration, row.get("iteration", 0), row.get("progress", 0))
            self.snapshots = max(self.snapshots, row.get("snapshot_count", 0))
            if isinstance(row.get("street_stats"), dict):
                self.street_stats = row["street_stats"]
            if "finished_at" in row:
                self.final = row


class Campaign:
    def __init__(self, root):
        self.root = root.resolve()
        self.runtime = self.root / "runtime"
        self.jobs = self.root / "jobs"
        self.state_path = self.runtime / "status.json"
        self.user_stop = self.runtime / "stop.request"
        self.native = self.root / "bin/zoom8_mccfr.exe"
        self.judge = self.root / "code/judge.py"
        self.plan = load(self.root / "protocol.json")
        self.frozen = ""
        self.state = self.idle()

    def idle(self):
        return dict(state="idle", phase="waiting", total_jobs=6, jobs_completed=0,
                    current_seed=11, version="V6", threads=20, iteration=0,
                    training_cpu_seconds=0, target_cpu_seconds=self.plan["cpu_budget_seconds"],
                    message="等待手动点击开始。")

    def update(self, **fields):
        self.state.update(fields, updated_at=datetime.now(timezone.utc).isoformat(),
                          worker_pid=os.getpid())
        save(self.state_path, self.state)

    def check_resources(self, *, before_training=False):
        available = psutil.virtual_memory().available
        free = shutil.disk_usage(self.root).free
        min_ram = self.plan["min_available_ram_gib"] * GIB
        if available <= min_ram or free <= self.plan["min_free_disk_gib"] * GIB:
            raise Incomparable("系统已到可用内存 4 GiB 或磁盘余量 50 GiB 保护线。")
        if before_training and available - min_ram < self.plan["store_gb"] * 1e9:
            raise Incomparable("启动时的可用内存不足以同时容纳冻结策略表和系统保护余量。")
        return available, free

    def preflight(self, *, fresh=True):
        p = self.plan
        require(p["jobs"] == ORDER and p["threads"] == 20 and p["store_gb"] == 9.5,
                "任务顺序、线程或策略表容量不符")
        require((p["cpu_budget_seconds"], p["cpu_tolerance_seconds"], p["iteration_ceiling"],
                 p["min_available_ram_gib"], p["min_free_disk_gib"]) == (72000,360,100000000,4,50),
                "算力或资源保护预算不符")
        require(cpu_threads() >= p["threads"], "本进程可用的逻辑处理器不足 20 个")
        self.check_resources(before_training=True)
        manifest = load(self.root/"manifest.json")
        self.frozen = digest(self.root/"protocol.json")
        require(self.frozen == manifest["protocol_sha256"], "协议哈希不符")
        files = manifest["files"]
        required = {"bin/zoom8_mccfr.exe", "bin/history_match.exe", "code/controller.py", "code/judge.py",
                    "code/windows_jobs.py"}
        required.update(f"profiles/{job}.json" for job in ORDER)
        require(required <= files.keys(), "冻结清单缺少必要程序或配置")
        for name, expected in files.items():
            source = (self.root/name).resolve()
            require(source.is_relative_to(self.root) and digest(source)==expected, f"冻结文件校验失败 {name}")
        profiles = {}
        for job in ORDER:
            v, s = job.split("-")
            cfg = load(self.root/f"profiles/{job}.json")
            require((cfg["format"],cfg["seed"],cfg["threads"],cfg["memory_gb"],cfg["planned_iterations"])
                    == (f"zoom8-mixed-depth-{v}",int(s),20,9.5,p["iteration_ceiling"]),
                    f"{job} 配置身份不符")
            profiles[job] = cfg
        canonical = profiles["v6-11"]
        for job,cfg in profiles.items():
            comparable = dict(cfg)
            comparable.update(format=canonical["format"], seed=11, mixed_depth=dict(cfg["mixed_depth"]))
            comparable["mixed_depth"]["representation"] = canonical["mixed_depth"]["representation"]
            require(comparable==canonical, f"{job} 存在表示方式和种子以外的配置差异")
        require(canonical["mixed_depth"]["representation"]!=profiles["v7-11"]["mixed_depth"]["representation"],
                "两版本配置信息键相同")
        buckets = Path(canonical["buckets"])
        for name, h in canonical["bucket_hashes"].items():
            require(digest(buckets/name)==h, f"桶表与冻结配置不符 {name}")
        for seed in p["seeds"]:
            frozen = p["evaluation"]["opponents"][str(seed)]
            policy = Path(frozen["path"])
            require(frozen["seed"] == seed and frozen["stage"] == 150000000
                    and digest(policy) == frozen["sha256"]
                    and digest(Path(frozen["config"])) == frozen["config_sha256"]
                    and digest(Path(str(policy)+".export.json")) == frozen["sidecar_sha256"],
                    f"验收对手种子 {seed} 的冻结模型、配置或导出记录不一致")
        if fresh:
            require(not (self.runtime/"started.json").exists() and not self.user_stop.exists(),
                    "本轮已启动或停止，不会从头重跑。")
            require(not any((self.jobs/job).exists() for job in ORDER), "任务目录已有内容，无法作为空表开局。")
        return dict(ready=True, protocol_sha256=self.frozen, logical_processors=cpu_threads())

    def interrupt_check(self):
        if self.user_stop.exists():
            raise UserStop("用户停止。本轮不自动重启；已产生的完整存档保留。")

    def guarded(self, args, log, *, env=None, tracker=None, native_stop=None):
        self.interrupt_check()
        self.check_resources()
        reason = None
        stats = dict(peak_rss_bytes=0, min_ram_bytes=psutil.virtual_memory().available,
                     min_disk_free_bytes=shutil.disk_usage(self.root).free, process_cpu_seconds_sampled=0.)
        start = time.monotonic()
        # All descendants are assigned to a kill-on-close Windows job before any can execute.
        with closing(JobObject()) as job, log.open("xb") as f, subprocess.Popen(
                [str(a) for a in args],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                cwd=self.root,env=env,creationflags=subprocess.CREATE_NO_WINDOW | 0x00000004) as child:
            try:
                job.assign(child)
                proc = psutil.Process(child.pid)
                job.resume(child)
                self.update(child_pid=child.pid)
                while child.poll() is None:
                    available, free = self.check_resources()
                    stats["min_ram_bytes"]=min(stats["min_ram_bytes"],available)
                    stats["min_disk_free_bytes"]=min(stats["min_disk_free_bytes"],free)
                    try:
                        cpu=proc.cpu_times()
                        stats["process_cpu_seconds_sampled"]=cpu.user + cpu.system
                        stats["peak_rss_bytes"]=max(stats["peak_rss_bytes"],proc.memory_info().rss)
                    except psutil.NoSuchProcess:
                        break
                    if self.user_stop.exists():
                        reason = UserStop("用户停止，已结束本轮对照。")
                    elif available < 5*GIB or free < 52*GIB:
                        reason = Incomparable("接近 4 GiB 内存或 50 GiB 磁盘保护线，提前请求保存。")
                    if reason and native_stop is None:
                        raise reason
                    if reason and not native_stop.exists():
                        native_stop.touch()
                    if tracker is not None:
                        tracker.read()
                        cpu_used=stats["process_cpu_seconds_sampled"]
                        self.update(iteration=tracker.iteration, snapshots=tracker.snapshots,
                                    training_cpu_seconds=cpu_used, wall_seconds=time.monotonic()-start,
                                    available_ram_gib=available/GIB, free_disk_gib=free/GIB,
                                    state="saving" if reason or cpu_used>=self.plan["cpu_budget_seconds"] else "training")
                    time.sleep(.4)
                if reason:
                    raise reason
                self.interrupt_check()
                require(child.wait()==0, f"程序退出码 {child.returncode}；日志 {log}")
            finally:
                if child.poll() is None:
                    job.kill()
                    child.kill()
                    child.wait()
                stats.update(job.accounting())
                stats["native_user_kernel_cpu_seconds_final"] = total_process_cpu(child)
                stats.update(wall_seconds=time.monotonic()-start,exitcode=child.returncode)
                save(log.with_suffix(".resources.json"),stats,exclusive=True)
                self.update(child_pid=None)
        if tracker is not None:
            tracker.read()
        return stats

    def run_job(self, job):
        self.interrupt_check()
        self.check_resources(before_training=True)
        version, s = job.split("-")
        seed=int(s)
        jobdir=self.jobs/job
        jobdir.mkdir(exist_ok=False, parents=True)
        config=self.root/f"profiles/{job}.json"
        cfg=load(config)
        train=jobdir/"training"
        st=jobdir/"STOP"
        log=jobdir/"training.log"
        tracker=ProgressLog(log)
        env={k:v for k,v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
        env.update(ZOOM8_THREADS="20", ZOOM8_STORE_GB=str(self.plan["store_gb"]),ZOOM8_STOP_FILE=str(st),
                   ZOOM8_BUCKETS=cfg["buckets"],ZOOM8_CPU_BUDGET_SECONDS=str(self.plan["cpu_budget_seconds"]))
        self.update(state="training",phase="native",version=version.upper(),current_seed=seed,iteration=0,
                    training_cpu_seconds=0,wall_seconds=0,snapshots=0,message=f"{version.upper()} 种子 {s} 从空表开始。")
        stats=self.guarded([self.native,"train",config,train,self.plan["iteration_ceiling"],315360000],
                           log,env=env,tracker=tracker,native_stop=st)
        used=validate_end(tracker.final,self.plan)
        require(used <= stats["native_user_kernel_cpu_seconds_final"] + .05,
                "系统进程的 CPU 总时长与训练器读数不一致")
        iteration=tracker.final["finished_at"]
        require(0<iteration<self.plan["iteration_ceiling"], "完整算力终点迭代数异常")
        ck=train/f"checkpoint-{iteration}"
        marker=load(ck/"complete.json")
        require(marker["iteration"]==iteration and marker["stage_iterations"]==iteration and
                marker["seed"]==seed and marker["rules"]==cfg["format"] and marker["runtime_threads"]==20
                and marker["runtime_store_budget_gb"]==self.plan["store_gb"] and marker["mixed_depth"]==cfg["mixed_depth"]
                and marker["bucket_hashes"]==cfg["bucket_hashes"] and not marker["full"]
                and not marker["teacher_used"] and marker["collisions"]==0,
                "终点存档与从零训练身份不符")
        spacing,first=cfg["snapshot_every"],cfg["schedule"]["avg_after"]
        if iteration<first or not marker["snapshot_count"]:
            raise Incomparable("预算终点前未形成翻后平均策略快照。")
        require(first % spacing == 0 and marker["snapshot_count"]==1+(iteration-first)//spacing
                and marker["last_snapshot_iteration"]==iteration//spacing*spacing, "缺少应有的平均策略快照")
        require(marker["config_sha256"]==digest(train/"config.json")==digest(config),"训练配置校验失败")
        self.update(state="saving",phase="export",iteration=iteration,training_cpu_seconds=used,
                    message=f"核对 {version.upper()} 种子 {s} 的完整存档并导出平均策略。")
        checked = verify_encoded_checkpoint(ck, marker, self.native)
        for file,key in CHECKPOINT_FILES.items():
            require(isinstance(marker.get(key), str) and (checked or digest(ck/file)==marker[key]),
                    f"终点存档哈希错误 {file}")
        export=jobdir/"export"
        export.mkdir()
        policy=export/"policy.bin"
        self.guarded([self.native,"export-average",ck,policy], jobdir/"export.log", env=env)
        side=load(export/"policy.bin.export.json")
        h=digest(policy)
        require(side["mode"]=="average_or_uniform" and side["policy_sha256"]==h and
                all(side[k]==marker[k] for k in ("seed","iteration","rules","config_sha256","mixed_depth",
                    "bucket_hashes",*CHECKPOINT_FILES.values())),"策略导出身份或内容校验错误")
        receipt=dict(version=version,seed=seed,iteration=iteration,budget_met=True,
                     config=str(config),policy_sha256=h,config_sha256=marker["config_sha256"],
                     checkpoint_sha256=marker["checkpoint_sha256"],snapshot_count=marker["snapshot_count"],
                     cpu_at_boundary_seconds=used,cpu_budget_seconds=self.plan["cpu_budget_seconds"],
                     protocol_sha256=self.frozen,resources=stats)
        save(jobdir/"receipt.json",receipt,exclusive=True)
        return receipt

    def run(self):
        # This exclusive run claim survives crashes and disallows any silent restart/resume.
        self.preflight()
        self.runtime.mkdir(exist_ok=True,parents=True)
        save(self.runtime/"started.json",dict(pid=os.getpid(),protocol_sha256=self.frozen,
             started_at=datetime.now(timezone.utc).isoformat()),exclusive=True)
        receipts={}
        try:
            for idx,job in enumerate(self.plan["jobs"]):
                receipts[job]=self.run_job(job)
                self.update(jobs_completed=idx+1)
            for seed in (11,22,33):
                b,a=(receipts[f"{v}-{seed}"]["cpu_at_boundary_seconds"] for v in ("v7","v6"))
                if abs(b-a)>self.plan["cpu_tolerance_seconds"]:
                    raise Incomparable("两版本实际算力差异超过配对容差。")
            self.interrupt_check()
            self.update(state="evaluating",phase="judge",message="六组模型已核对，正在执行一次冻结验收。")
            self.guarded([sys.executable,"-B","-X","utf8",self.judge,"--root",self.root],self.runtime/"judge.log")
            result=load(self.root/"evaluation/result.json")
            self.update(state="complete",phase="final",message="完整对照已完成，可查看验收结果。")
            return result
        except (UserStop, Incomparable) as e:
            self.update(state="stopped" if isinstance(e,UserStop) else "inconclusive",phase="end",message=str(e))
        except Exception as e:
            self.update(state="error",phase="end",message=str(e))
            raise


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("command",choices=("run","preflight","status"))
    args=cli.parse_args()
    campaign=Campaign(args.root)
    if args.command=="run":
        campaign.run()
    elif args.command=="preflight":
        print(json.dumps(campaign.preflight(),ensure_ascii=False))
    else:
        print(json.dumps(load(campaign.state_path) if campaign.state_path.exists() else campaign.idle(),ensure_ascii=False))


if __name__=="__main__":
    main()
