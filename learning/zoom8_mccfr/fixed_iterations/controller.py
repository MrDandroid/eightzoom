"""V7 fixed-iteration Windows queue. Only the explicit run command trains."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import msvcrt
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import psutil

try:
    import shared_controller as shared
except ModuleNotFoundError as exc:
    if exc.name != "shared_controller":
        raise
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from learning.zoom8_mccfr.equal_compute import controller as shared

digest, load, save, require = shared.digest, shared.load, shared.save, shared.require
JOBS = ["v7-11", "v7-22", "v7-33"]
STAGES = [6975000, 7000000, 100000000, 100688000, 150000000, 151032000, 300000000]
STORE = {
    "11": [9.5, 9.5, 9.3, 8.7, 8.7, 9.0, 9.0],
    "22": [9.5, 9.5, 9.3, 8.8, 8.8, 9.0, 9.0],
    "33": [9.5, 9.5, 9.3, 9.0, 9.1, 9.0, 9.0],
}
GIB = 2**30


@contextmanager
def claim(path):
    """A Windows byte-range lock releases on process death; a PID file alone cannot do this."""
    with path.open("a+b") as file:
        if file.seek(0, os.SEEK_END) == 0:
            file.write(b" ")
            file.flush()
        file.seek(0)
        try:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("本机队列已在运行。") from exc
        try:
            yield
        finally:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


def snapshot(iteration):
    count = max(0, 1 + (iteration - 6944000) // 1736000)
    return count, 6944000 + (count-1)*1736000 if count else None


def latest(run):
    return max((int(p.parent.name[11:]) for p in run.glob("checkpoint-*/complete.json")
                if p.parent.name[11:].isdecimal()), default=0)


def checkpoint(run, iteration, cfg, config_hash, store=None, *, native=None):
    ck = run/f"checkpoint-{iteration}"
    mark = load(ck/"complete.json")
    expected = dict(seed=cfg["seed"], rules=cfg["format"], iteration=iteration, mixed_depth=cfg["mixed_depth"],
                    bucket_hashes=cfg["bucket_hashes"], config_sha256=config_hash, runtime_threads=20,
                    teacher_used=False, collisions=0, full=False)
    if store is not None:
        expected["runtime_store_budget_gb"] = store
    require(all(mark.get(k)==v for k,v in expected.items()) and not mark.get("resource_halt"),
            f"存档身份、规则、容量或训练状态错误 {ck}")
    n,last = snapshot(iteration)
    require((mark["snapshot_count"],mark["last_snapshot_iteration"])==(n,last), f"平均策略日程不符 {ck}")
    require(digest(run/"config.json")==config_hash, f"运行配置与冻结配置不匹配 {run}")
    checked = shared.verify_encoded_checkpoint(ck, mark, native)
    for name,key in shared.CHECKPOINT_FILES.items():
        if name=="snapshots.sum" and not n:
            require(not (ck/name).exists() and mark[key] is None, "未到策略累计时间却带有快照")
        else:
            require(isinstance(mark.get(key), str) and (checked or digest(ck/name)==mark[key]),
                    f"存档内容哈希不符 {ck/name}")
    street_file = ck / "v7-street-stats.bin"
    if street_file.exists() or {"v7_checkpoint_schema", "street_stats_sha256", "street_stats", "capacity_guard"} & mark.keys():
        require(mark.get("v7_checkpoint_schema") == 1 and isinstance(mark.get("capacity_guard"), dict)
                and street_file.is_file() and isinstance(mark.get("street_stats"), dict)
                and (checked or digest(street_file) == mark.get("street_stats_sha256")), f"分街统计存档不完整或校验失败 {ck}")
    return mark


def native_args(native, profile, run, target):
    if target <= 100000000:
        return [native, "train", profile, run, target, 315360000]
    return [native, "train-extension", run, target, 315360000]


def training_env(buckets, stop, store):
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
    return env | dict(ZOOM8_THREADS="20", ZOOM8_STORE_GB=str(store), ZOOM8_BUCKETS=str(buckets),
                      ZOOM8_STOP_FILE=str(stop))


def verify_model(entry, seed, iteration):
    require(entry["seed"]==seed and entry["stage"]==iteration, "V6 冻结模型身份错误")
    file = Path(entry["path"])
    for path,key in ((file,"sha256"),(file.with_name("policy.bin.export.json"),"sidecar_sha256"),
                     (file.with_name("validated.json"),"validated_sha256"),(Path(entry["config"]),"config_sha256")):
        require(digest(path)==entry[key], f"V6 冻结文件校验失败 {path}")
    side = load(file.with_name("policy.bin.export.json"))
    require((side["rules"],side["seed"],side["iteration"],side["policy_sha256"],side["config_sha256"],side["mode"])==
            ("zoom8-mixed-depth-v6",seed,iteration,entry["sha256"],entry["config_sha256"],"average_or_uniform"),
            "V6 冻结文件和真实导出身份不符")


class CapacityEnd(Exception):
    pass


class Campaign(shared.Campaign):
    def __init__(self, root):
        super().__init__(root)
        self.owner_ctime = psutil.Process().create_time()
        self.live_tracker = None
        self.recent = 0.
        self.judge_claim = self.runtime/"evaluation-claimed.json"

    @property
    def seed11_capacity(self):
        return self.plan.get("run_mode") == "seed11_capacity"

    def idle(self):
        message = ("等待手动开始。种子 11 将在容量保护线或 3 亿次目标处存档停止。" if self.seed11_capacity else
                   "等待手动开始。三个种子各训练至 3 亿次。")
        return dict(state="idle", phase="waiting", total_jobs=1 if self.seed11_capacity else 3,
                    jobs_completed=0, current_seed=11, version="V7",
                    threads=20, iteration=0,target_iterations=300000000,stage_target=STAGES[0],
                    message=message,resumable=False)

    def status(self):
        if not self.state_path.is_file():
            return self.idle()
        state = load(self.state_path)
        if state["state"] in ("checking","training","saving","evaluating"):
            try:
                owner = psutil.Process(state["worker_pid"])
                live = owner.create_time()==state["worker_create_time"] and owner.is_running()
            except (psutil.NoSuchProcess,KeyError):
                live = False
            if not live:
                resumable = not self.judge_claim.exists()
                return state | dict(state="stopped" if resumable else "error",phase="interrupted",
                       resumable=resumable, message="工作进程已退出。可手动恢复最近完整训练存档。" if resumable
                       else "验收已启动。工作进程已退出，请检查验收记录。")
        return state

    def update(self, **fields):
        fields["worker_create_time"]=self.owner_ctime
        super().update(**fields)

    def check_resources(self, *, before_training=False):
        available = psutil.virtual_memory().available
        free = shutil.disk_usage(self.root).free
        if available<=4*GIB or free<=50*GIB:
            raise shared.Incomparable("已触及 4 GiB 内存或 50 GiB 磁盘保护线。")
        if before_training and available-4*GIB < 9.5e9:
            raise shared.Incomparable("启动时可用内存不足，等待空闲后可手动恢复。")
        if self.live_tracker is not None and self.live_tracker.path.exists() and time.monotonic()-self.recent>=1.0:
            self.recent=time.monotonic()
            self.live_tracker.read()
            self.update(iteration=max(self.state["iteration"],self.live_tracker.iteration),
                        street_stats=self.live_tracker.street_stats,
                        available_ram_gib=available/GIB,free_disk_gib=free/GIB)
        return available,free

    def log(self, name, folder=None):
        return (folder or self.runtime)/f"{name}-{time.time_ns()}.log"

    def preflight(self):
        p = self.plan
        require(p.get("run_mode") in (None, "seed11_capacity"), "无法识别冻结任务类型")
        seeds = [11] if self.seed11_capacity else [11,22,33]
        jobs = [f"v7-{seed}" for seed in seeds]
        if self.seed11_capacity:
            require(p.get("seeds") == seeds and p.get("order") == jobs and p.get("jobs") == jobs
                    and p.get("evaluation", {}).get("enabled") is False, "容量观测只允许运行种子 11，须关闭对战验收")
        require(p["jobs"]==jobs and p["seeds"]==seeds and p["stages"]==STAGES
                and p["runtime_store_gb_by_seed"]=={str(seed):STORE[str(seed)] for seed in seeds}
                and (p["target_iterations"], p["threads"],p["min_available_ram_gib"],p["min_free_disk_gib"])==
                (300000000,20,4,50), "任务、阶段、容量或资源保护未与 V6 实际日程配对")
        require(shared.cpu_threads()>=20,"本机可用逻辑处理器不足 20 个")
        ram,free = self.check_resources(before_training=True)
        manifest=load(self.root/"manifest.json")
        self.frozen=digest(self.root/"protocol.json")
        require(self.frozen==manifest["protocol_sha256"],"冻结协议校验失败")
        files=manifest["files"]
        required=set(["bin/zoom8_mccfr.exe","bin/history_match.exe","code/judge.py","code/controller.py",
                      "code/shared_controller.py","code/windows_jobs.py"]+[f"profiles/{j}.json" for j in jobs])
        if self.seed11_capacity:
            required.add("code/capacity_report.py")
        require(required<=set(files),"清单缺少必要程序或配置")
        for name,h in files.items():
            path=(self.root/name).resolve()
            require(path.is_relative_to(self.root) and digest(path)==h,f"冻结文件校验失败 {name}")
        for seed in p["seeds"]:
            a=p["evaluation"]["baselines"][str(seed)]
            verify_model(a,seed,300000000)
            verify_model(p["evaluation"]["opponents"][str(seed)],seed,150000000)
            actual=load(self.root/f"profiles/v7-{seed}.json")
            ref=load(Path(a["config"]))
            require(actual["format"]=="zoom8-mixed-depth-v7" and ref["format"]=="zoom8-mixed-depth-v6"
                    and ref["seed"]==actual["seed"]==seed and actual["planned_iterations"]==100000000
                    and actual["schedule"]["avg_after"]==6944000 and actual["snapshot_every"]==1736000
                    and actual["mixed_depth"]["representation"]!=ref["mixed_depth"]["representation"],
                    "训练身份或绝对累计日程不符")
            paired=actual | {"format":ref["format"],"mixed_depth":actual["mixed_depth"]|{
                "representation":ref["mixed_depth"]["representation"]}}
            require(paired==ref,"配置差异超出公开下注历史表示")
        for name,h in actual["bucket_hashes"].items():
            require(digest(Path(actual["buckets"])/name)==h,f"牌桶变更 {name}")
        if (self.runtime/"started.json").exists():
            require(load(self.runtime/"started.json")["protocol_sha256"]==self.frozen,"已有运行来自其他协议")
        else:
            require(not self.jobs.exists(),"没有已认证开局记录，但发现训练数据；拒绝导入")
        return dict(ready=True,protocol_sha256=self.frozen,seeds=p["seeds"],target_iterations=STAGES[-1],
                    logical_processors=shared.cpu_threads(),available_ram_gib=ram/GIB,free_disk_gib=free/GIB)

    def verify_lineage(self, run, cfg_hash, seed, parent, start, end):
        if parent is None:
            require(not (run/"extension.json").exists(),"初始训练混入扩展")
            return None
        ext=load(run/"extension.json")
        tag, archive = ("zoom8-v7-horizon-extension-v1",None) if start==100000000 else (
            "zoom8-v7-chained-horizon-v2",digest(parent/"extension.json"))
        require((ext["format"],ext["seed"],ext["config_sha256"],ext["from_iteration"],ext["target_iteration"],
                 ext["parent_marker_sha256"],ext.get("parent_extension_sha256"))==
                (tag,seed,cfg_hash,start,end,digest(parent/f"checkpoint-{start}/complete.json"),archive),
                "V7 扩展未连接到本种子上一个真实终点")
        if archive:
            require(digest(run/"parent-extension.json")==archive,"父扩展归档损坏")
        return digest(run/"extension.json")

    def write_capacity_report(self, cfg, ck, mark):
        try:
            if __package__:
                from .capacity_report import write_report
            else:
                from capacity_report import write_report
            write_report(self.root, cfg, ck, mark)
        except Exception as exc:
            # A reporting failure cannot invalidate a verified training checkpoint.
            self.update(report_error=str(exc))

    def train_seed(self, seed):
        seed_dir=self.jobs/f"v7-{seed}"
        seed_dir.mkdir(parents=True,exist_ok=True)
        stage_dir=seed_dir/"stages"
        stage_dir.mkdir(exist_ok=True)
        cfgfile=self.root/f"profiles/v7-{seed}.json"
        cfg=load(cfgfile)
        cfg_hash=digest(cfgfile)
        self.update(current_seed=seed,version="V7",state="checking",phase="seed",iteration=0,street_stats=None,
                    message=f"检查 V7 种子 {seed} 的阶段和完整存档。")
        previous_hash=None
        for index,target in enumerate(STAGES):
            self.interrupt_check()
            end=100000000 if index<3 else (150000000 if index<5 else 300000000)
            start=0 if end==100000000 else (100000000 if end==150000000 else 150000000)
            run=seed_dir/f"run-{end}"
            parent=seed_dir/f"run-{start}" if start else None
            store=STORE[str(seed)][index]
            row_path=stage_dir/f"{target}.json"
            if parent is not None and not run.exists():
                self.update(phase="extension",state="saving",message=f"核验并延续种子 {seed} 的 {start:,} 次存档。")
                self.guarded([self.native,"prepare-extension",parent/f"checkpoint-{start}",run,end],
                             self.log("extension",seed_dir))
            ext_hash=self.verify_lineage(run,cfg_hash,seed,parent,start,end)
            if row_path.is_file():
                row=load(row_path)
                require((row["protocol_sha256"],row["seed"],row["iteration"],row["config_sha256"],row["extension_sha256"],
                         row["previous_stage_sha256"],row["store_gb"])==(self.frozen,seed,target,cfg_hash,ext_hash,
                         previous_hash,store), "已完成阶段与冻结链不一致")
                require(latest(run)>=target, "已完成阶段缺少续训存档")
            else:
                head=latest(run)
                require(head<=target,"存在超过本阶段但无完成记录的存档")
                if head:
                    mark=checkpoint(run,head,cfg,cfg_hash,native=self.native)
                    if head>start:
                        require(mark.get("extension_sha256")==ext_hash,"中断存档属于其他训练链")
                if head<target:
                    log=self.log("native",seed_dir)
                    self.update(state="training",phase="native",stage_target=target,iteration=head,
                                message=f"V7 种子 {seed}：本段终点 {target:,}；最终 300,000,000 次。")
                    self.live_tracker=shared.ProgressLog(log)
                    try:
                        self.guarded(native_args(self.native,cfgfile,run,target),log,
                                     env=training_env(Path(cfg["buckets"]),self.user_stop,store),native_stop=self.user_stop)
                        self.live_tracker.read()
                        terminal=self.live_tracker.final
                        soft_pause = terminal.get("reason") == "capacity_checkpoint"
                        recoverable_hard_stop = terminal.get("reason") == "store_capacity" and terminal.get("resumable") is True
                        if soft_pause or recoverable_hard_stop:
                            finished = terminal.get("finished_at")
                            require(isinstance(finished, int) and head <= finished < target
                                    and terminal.get("target") == target and latest(run) == finished
                                    and terminal.get("resumable") is True and (not soft_pause or not terminal.get("resource_halt")),
                                    "容量暂停缺少对应的完整批次存档")
                            # The guard may fire before any new work on a resumed checkpoint.
                            mark = checkpoint(run, finished, cfg, cfg_hash, native=self.native)
                            require((mark.get("street_stats") is not None or finished == head and head > 0)
                                    and (finished == start or mark.get("extension_sha256") == ext_hash),
                                    "容量存档缺少分街统计或不属于本次训练")
                            ck = run / f"checkpoint-{finished}"
                            message = (f"策略表接近容量上限，已核验第 {finished:,} 次的完整存档。" if soft_pause else
                                       f"本批未完成，已保留上一次完整存档，可从第 {finished:,} 次恢复。")
                            self.update(state="stopped", phase="capacity", resumable=True, iteration=finished,
                                        checkpoint_path=str(ck), street_stats=mark.get("street_stats"),
                                        capacity_guard=terminal.get("capacity_guard"),
                                        message=message + "本队列容量固定；增加策略表容量后，可从此存档续跑。")
                            if self.seed11_capacity:
                                self.write_capacity_report(cfg,ck,mark)
                            return False
                        if terminal.get("reason") in ("store_capacity","average_count_capacity") or terminal.get("store_full") or terminal.get("resource_halt"):
                            raise CapacityEnd("冻结策略表或平均策略容量已到上限；无法完成同迭代对照。")
                        require((terminal.get("reason"),terminal.get("finished_at"),terminal.get("target"))==
                                ("target",target,target),"原生程序未到达指定阶段迭代数")
                    finally:
                        self.live_tracker=None
                mark=checkpoint(run,target,cfg,cfg_hash,store,native=self.native)
                require(mark.get("extension_sha256")==ext_hash,"阶段终点扩展身份错误")
                save(row_path,dict(protocol_sha256=self.frozen,seed=seed,iteration=target,config_sha256=cfg_hash,
                                   extension_sha256=ext_hash,previous_stage_sha256=previous_hash,store_gb=store,
                                   checkpoint_sha256=mark["checkpoint_sha256"],
                                   marker_sha256=digest(run/f"checkpoint-{target}/complete.json"),
                                   snapshot_count=mark["snapshot_count"]),exclusive=True)
            previous_hash=digest(row_path)
            self.update(iteration=target,stage_target=target)
        mark=checkpoint(run,STAGES[-1],cfg,cfg_hash,store,native=self.native)
        self.publish(seed_dir,seed,run,cfgfile,mark,ext_hash)
        if self.seed11_capacity:
            ck=run/f"checkpoint-{STAGES[-1]}"
            self.update(checkpoint_path=str(ck),street_stats=mark.get("street_stats"))
            self.write_capacity_report(cfg,ck,mark)
        return True

    def publish(self, seed_dir, seed, run, cfgfile, mark, ext_hash):
        self.update(state="saving",phase="export",message=f"正在校验并导出 V7 种子 {seed} 的 3 亿次平均策略。")
        self.interrupt_check()
        out=seed_dir/"export"
        ck=run/f"checkpoint-{STAGES[-1]}"
        if not out.is_dir():
            with tempfile.TemporaryDirectory(dir=seed_dir,prefix=".export-") as staging:
                stage=Path(staging)/"publish"
                stage.mkdir()
                self.guarded([self.native,"export-average",ck,stage/"policy.bin"],self.log("export",seed_dir))
                self.check_export(stage,mark,ext_hash)
                stage.rename(out)
        policy,h=self.check_export(out,mark,ext_hash)
        times=[load(p) for p in seed_dir.glob("native-*.resources.json")]
        require(times and all(t["wall_seconds"]>=0 and t["native_user_kernel_cpu_seconds_final"]>=0 for t in times),
                "缺少原生训练进程耗时凭据")
        wall=sum(t["wall_seconds"] for t in times)
        cpu=sum(t["native_user_kernel_cpu_seconds_final"] for t in times)
        lost=[p.name for p in seed_dir.glob("native-*.log") if not p.with_suffix(".resources.json").exists()]
        receipt=dict(seed=seed,version="v7",iteration=STAGES[-1],config=str(cfgfile),
                     config_sha256=mark["config_sha256"],policy_path=str(policy),policy_sha256=h,
                     checkpoint_sha256=mark["checkpoint_sha256"],snapshot_count=mark["snapshot_count"],
                     extension_sha256=ext_hash,protocol_sha256=self.frozen,wall_seconds=wall,cpu_seconds=cpu,
                     resources=dict(native_training_wall_seconds=wall,native_training_cpu_seconds=cpu,
                                    interrupted_calls_without_totals=lost,complete_accounting=not lost),
                     stage_receipts={str(t):digest(seed_dir/f"stages/{t}.json") for t in STAGES})
        dest=seed_dir/"receipt.json"
        if dest.exists():
            require(load(dest)==receipt,"冻结模型导出凭据已变更")
        else:
            save(dest,receipt,exclusive=True)

    @staticmethod
    def check_export(out,mark,ext_hash):
        policy=out/"policy.bin"
        side=load(out/"policy.bin.export.json")
        h=digest(policy)
        require(side["mode"]=="average_or_uniform" and side["policy_sha256"]==h and side["extension_sha256"]==ext_hash
                and all(side[k]==mark[k] for k in ("seed","iteration","rules","config_sha256","bucket_hashes",
                        "mixed_depth",*shared.CHECKPOINT_FILES.values())),"平均策略导出或来源不符")
        return policy,h

    def run(self):
        self.runtime.mkdir(exist_ok=True)
        with claim(self.runtime/"worker.lock"):
            state=self.status()
            if state["state"]=="complete":
                return
            if state.get("phase") == "capacity" and state["state"] == "stopped":
                return
            if self.judge_claim.exists():
                raise ValueError("正式验收已经启动，不重复运行")
            if state["state"] in ("error","inconclusive"):
                raise ValueError("本轮已因不可恢复的问题停止，请查看日志")
            self.state=state
            self.user_stop.unlink(missing_ok=True)
            message = ("正在核验种子 11 的配置、容量保护和存档日程。" if self.seed11_capacity else
                       "正在核验版本、三个 V6 终点与对照日程。")
            self.update(state="checking",phase="checking",resumable=False,message=message)
            try:
                self.preflight()
                started=self.runtime/"started.json"
                if not started.exists():
                    save(started,dict(protocol_sha256=self.frozen,started_at=datetime.now(timezone.utc).isoformat()),exclusive=True)
                for i,seed in enumerate(self.plan["seeds"]):
                    self.update(jobs_completed=i)
                    if not self.train_seed(seed):
                        return
                    self.update(jobs_completed=i+1)
                if self.seed11_capacity:
                    self.update(state="complete",phase="final",resumable=False,message="种子 11 已达到 3 亿次并完成存档。")
                    return
                self.interrupt_check()
                self.check_resources()
                save(self.judge_claim,dict(protocol_sha256=self.frozen,started_at=datetime.now(timezone.utc).isoformat()),exclusive=True)
                self.update(state="evaluating",phase="judge",message="三个 V7 存档已核验，正在进行一次冻结同牌换座验收。")
                self.guarded([sys.executable,"-E","-s","-B","-X","utf8",self.judge,"--root",self.root], self.log("judge"))
                result=load(self.root/"evaluation/result.json")
                self.update(state="complete",phase="final",message="三亿次对照已完成，可查看验收结果。")
                return result
            except (shared.Incomparable,shared.UserStop) as exc:
                can_resume=not self.judge_claim.exists()
                self.update(state="stopped" if can_resume else "inconclusive",phase="end",resumable=can_resume,message=str(exc))
            except CapacityEnd as exc:
                self.update(state="inconclusive",phase="end",resumable=False,message=str(exc))
            except Exception as exc:
                self.update(state="error",phase="end",resumable=False,message=str(exc))
                raise


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("command",choices=("run","preflight","status"))
    args=cli.parse_args()
    job=Campaign(args.root)
    if args.command=="run":
        job.run()
    else:
        print(json.dumps(job.status() if args.command=="status" else job.preflight(),ensure_ascii=False))


if __name__=="__main__":
    main()
