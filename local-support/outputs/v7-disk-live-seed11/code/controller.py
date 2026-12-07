"""Manually started Windows supervisor for one V7 disk-training lineage."""
from contextlib import closing, contextmanager
from dataclasses import dataclass
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import psutil

HERE = Path(__file__).resolve().parent
if (HERE / "windows_jobs.py").exists():
    from windows_jobs import JobObject
else:
    sys.path.insert(0, str(HERE.parents[2]))
    sys.path.insert(0, str(HERE.parents[2] / "experiments/v7-disk-storage"))
    from verification.sharingan_large.guard import JobObject
from windows_metrics import _size

START = 760237
TARGET = 300000000
RULES = "zoom8-mixed-depth-v7"
GIB = 2**30
INTERVAL = 0.4
ACTIVE = {"starting", "training", "saving"}
NATIVE_STOP = {
    "ram_floor":"系统可用内存达到 4 GiB 保护线",
    "disk_save_reserve":"E 盘已到存档预留线：为完整存档和 50 GiB 磁盘余量提前停止",
    "resource_meter_error":"无法可靠读取系统内存或 E 盘余量，已触发资源保护",
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf8")
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(.015)
    finally:
        tmp.unlink(missing_ok=True)


def allocated(directory):
    """Exclusive on-volume allocation, including temporary files, excluding the frozen source."""
    size = 0
    links = {}
    for base, _, names in os.walk(directory):
        for name in names:
            p = Path(base) / name
            try:
                info = p.stat()
                if info.st_nlink > 1:
                    identity = (info.st_dev, info.st_ino)
                    if identity not in links:
                        links[identity] = [info.st_nlink, 0, _size(p)[1]]
                    links[identity][1] += 1
                else:
                    size += _size(p)[1]
            except FileNotFoundError:
                continue
    # If a path still has a link outside the run, removing all run files would not free it.
    return size + sum(count_bytes for total, inside, count_bytes in links.values() if inside == total)


def available(directory):
    return psutil.virtual_memory().available, shutil.disk_usage(directory).free


def guard_reason(ram, disk):
    if ram <= 4*GIB:
        return "系统可用内存达到 4 GiB 保护线"
    if disk <= 50*GIB:
        return "E 盘剩余磁盘空间达到 50 GiB 保护线"
    return None


@contextmanager
def watch_resources(directory, stop_file):
    """Keep polling the protection lines even when a file-tree measurement takes time."""
    done = threading.Event()
    reasons = []

    def watch():
        while not done.is_set():
            try:
                reason = guard_reason(*available(directory))
            except OSError as exc:
                reason = f"资源监控中断（{exc}）"
            if reason or stop_file.exists():
                if not reasons:
                    reasons.append(reason or "用户请求停止")
                try:
                    stop_file.touch(exist_ok=True)
                except OSError:
                    # The native process also checks the same limits before admitting a batch.
                    pass
                else:
                    return
            done.wait(INTERVAL)
    thread = threading.Thread(target=watch, name="v7-resource-monitor", daemon=True)
    thread.start()
    try:
        yield reasons
    finally:
        done.set()
        thread.join()


@contextmanager
def claim(path):
    with path.open("a+b") as f:
        if f.seek(0, os.SEEK_END) == 0:
            f.write(b" ")
            f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("本轮控制器已在运行。") from exc
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


@dataclass(frozen=True)
class Point:
    iteration: int
    rows: int
    disk: int


class Growth:
    def __init__(self, baseline, session=None):
        self.baseline = baseline
        self.anchor = self.current = session or baseline
        self.last = None

    def observe(self, point):
        if point.iteration < self.current.iteration or point.rows < self.current.rows:
            raise ValueError("进度或累计局面数倒退。")
        self.current = point
        if point.iteration - self.anchor.iteration >= 1_000_000:
            self.last = (self.anchor, point)
            self.anchor = point

    def metrics(self):
        start, end = self.last or (self.anchor, self.current)
        span = end.iteration - start.iteration
        return dict(
            span=span, start=start.iteration, end=end.iteration,
            rows_per_million=(end.rows - start.rows)*1e6/span if span else None,
            bytes_per_million=(end.disk - start.disk)*1e6/span if span else None,
            complete_interval=self.last is not None,
            disk_delta=self.current.disk - self.baseline.disk,
            rows_delta=self.current.rows - self.baseline.rows,
            allocated=self.current.disk,
        )


class Campaign:
    def __init__(self, root):
        self.root = root.resolve(strict=True)
        self.runtime = self.root / "runtime"
        self.run = self.root / "run"
        self.exe = self.root / "bin/zoom8_mccfr.exe"
        self.stop_file = self.runtime / "stop.request"
        self.status_file = self.runtime / "status.json"
        self.protocol = read(self.root / "protocol-ui.json")
        source_marker = (Path(self.protocol["source_checkpoint"]) / "complete.json").read_bytes()
        self.source_hash = hashlib.sha256(source_marker).hexdigest()
        self.source = json.loads(source_marker)
        if (self.source["iteration"], self.source["seed"], self.source["rules"]) != (START, 11, RULES):
            raise ValueError("原始存档与种子 11 的 760,237 次存档不符。")

    def durable(self):
        paths = [path for path in self.run.glob("checkpoint-*/complete.json")
                 if path.parent.name[11:].isdecimal()]
        if not paths:
            raise ValueError("等待磁盘版生成完整存档。")
        path = max(paths, key=lambda p: int(p.parent.name[11:]))
        mark = read(path)
        if (mark.get("rules"), mark.get("seed"), mark.get("iteration")) != (
                RULES, 11, int(path.parent.name[11:])):
            raise ValueError(f"磁盘存档标记身份不符：{path}")
        if not START <= mark["iteration"] <= TARGET or mark["infosets"] < self.source["infosets"]:
            raise ValueError("磁盘存档计数无效。")
        if mark["iteration"] == START and self.source["infosets"] != mark["infosets"]:
            raise ValueError("恢复的局面数与原存档不同。")
        return mark

    def ready(self):
        receipt = read(self.root / "restore-verification.json")
        if (receipt.get("passed") is not True or receipt.get("seed") != 11 or receipt.get("iteration") != START):
            raise ValueError("等待原存档恢复核验通过。")
        expected = dict(source_complete_sha256=self.source_hash, source_sha256=self.source["checkpoint_sha256"],
                        verified_keys=self.source["infosets"], verified_i32_counters=self.source["slots"],
                        street_totals_match=True, threads=20, training_iterations=0)
        if any(receipt.get(key) != value for key,value in expected.items()):
            raise ValueError("全表恢复核验与原始存档不一致。")
        cfg = read(self.run / "config.json")
        if (cfg.get("seed"), cfg.get("format"), cfg.get("threads")) != (11, RULES, 20):
            raise ValueError("续训配置身份无效。")
        if not self.exe.is_file():
            raise ValueError("缺少磁盘版训练程序。")
        return self.durable()

    def status(self):
        state = read(self.status_file) if self.status_file.exists() else dict(state="idle")
        if state["state"] in ACTIVE:
            try:
                live = psutil.Process(state["pid"]).create_time() == state["birth"]
            except psutil.NoSuchProcess:
                live = False
            if live:
                return state | dict(ready=False)
            state = {"state":"stopped", "message":"上次控制器已退出，可从最近完整存档手动恢复。"}
        try:
            mark = self.ready()
        except (OSError, ValueError, KeyError) as exc:
            return dict(state="waiting", ready=False, iteration=START, rows=self.source["infosets"],
                        message=f"等待恢复核验完成。{exc}")
        if mark["iteration"] == TARGET:
            state.update(state="complete", message="已达到 3 亿次，完整存档已就绪。")
        return state | dict(ready=mark["iteration"] < TARGET,
                            iteration=mark["iteration"], rows=mark["infosets"])

    def command(self):
        return [str(self.exe), "train-v7-disk", str(self.run), str(TARGET)]

    def launch(self):
        if not self.status()["ready"]:
            raise ValueError("当前无法开始或已有训练在运行。")
        self.runtime.mkdir(exist_ok=True)
        python = Path(sys.executable).with_name("python.exe")
        with (self.runtime / "controller.log").open("ab") as log:
            return subprocess.Popen([str(python), "-B", "-X", "utf8", str(Path(__file__)), str(self.root)],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    cwd=self.root, creationflags=subprocess.CREATE_NO_WINDOW)

    def stop(self):
        if self.status()["state"] in ACTIVE:
            self.stop_file.touch()

    def train(self):
        self.runtime.mkdir(exist_ok=True)
        with claim(self.runtime / "worker.lock"):
            try:
                self._train()
            except Exception as exc:
                write(self.status_file, dict(state="error", message=str(exc)))
                raise

    def _train(self):
        mark = self.ready()
        if mark["iteration"] == TARGET:
            return
        ram, disk = available(self.root)
        reason = guard_reason(ram, disk)
        if reason:
            write(self.status_file, dict(state="stopped", message=f"{reason}。可用资源恢复后可手动开始。"))
            return
        self.stop_file.unlink(missing_ok=True)
        point = Point(mark["iteration"], mark["infosets"], allocated(self.run))
        base_file = self.runtime / "growth-baseline.json"
        if not base_file.exists():
            if point.iteration != START:
                raise ValueError("缺少初始磁盘用量记录，不能还原增长统计。")
            write(base_file, vars(point))
        baseline = Point(**read(base_file))
        growth = Growth(baseline, point)
        restored = False
        next_disk_sample = 0.0
        fields = dict(pid=os.getpid(), birth=psutil.Process().create_time(), iteration=point.iteration,
                      rows=point.rows, growth=growth.metrics(), state="starting", message="正在恢复磁盘训练存档。")
        write(self.status_file, fields)
        log = self.runtime / f"train-{time.time_ns()}.log"
        env = {k:v for k,v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
        env.update(ZOOM8_THREADS="20", ZOOM8_STOP_FILE=str(self.stop_file), ZOOM8_BUCKETS=self.protocol["buckets"])
        final = None
        with (watch_resources(self.root,self.stop_file) as reasons, closing(JobObject()) as job,
              log.open("xb") as out, log.open("rb") as reader):
            child = subprocess.Popen(self.command(), cwd=self.root, stdout=out, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, env=env, creationflags=subprocess.CREATE_NO_WINDOW | 4)
            try:
                job.assign(child)
                job.resume(child)
                partial = b""
                while True:
                    exitcode = child.poll()
                    chunk = partial + reader.read()
                    lines = chunk.split(b"\n")
                    partial = lines.pop()
                    if exitcode is not None and partial:
                        lines.append(partial)
                        partial = b""
                    changed = False
                    observed = False
                    for line in lines:
                        if not line.lstrip().startswith(b"{"):
                            continue
                        event = json.loads(line)
                        if "finished_at" in event:
                            final = event
                        it = event.get("progress",event.get("iteration"))
                        if isinstance(it,int) and isinstance(event.get("infosets"),int):
                            fields.update(iteration=it, rows=event["infosets"])
                            changed = True
                            phase = event.get("phase")
                            if phase == "restoring":
                                continue
                            if phase == "restored":
                                disk_at_restore = allocated(self.run)
                                growth = Growth(baseline, Point(it, event["infosets"], disk_at_restore))
                                fields["growth"] = growth.metrics()
                                next_disk_sample = time.monotonic() + 10
                                restored = True
                            if phase == "saving":
                                reason = NATIVE_STOP.get(event.get("reason"), reason)
                                fields.update(state="saving", stop_pending=bool(reason),
                                              message=(f"{reason}，正在写入完整存档。" if reason else
                                                       f"正在保存第 {it:,} 次的完整存档。"))
                            elif restored and not reason and not reasons:
                                fields.update(state="training", stop_pending=False,
                                              message="正在用 20 线程训练种子 11。")
                            observed = restored
                    crossed = fields["iteration"] - growth.anchor.iteration >= 1_000_000
                    if observed and exitcode is None and (crossed or time.monotonic() >= next_disk_sample):
                        growth.observe(Point(fields["iteration"], fields["rows"], allocated(self.run)))
                        fields["growth"] = growth.metrics()
                        if crossed:
                            with (self.runtime/"growth.jsonl").open("a",encoding="utf8") as history:
                                history.write(json.dumps(dict(session=log.name, **fields["growth"])) + "\n")
                        next_disk_sample = time.monotonic() + 10
                    if exitcode is not None:
                        break
                    if reason is None and reasons:
                        reason = reasons[0]
                        fields.update(state="saving", stop_pending=True, message=f"{reason}。正在等待当前批次结束并保存。")
                        changed = True
                    if changed:
                        write(self.status_file,fields)
                    time.sleep(INTERVAL)
            finally:
                if child.poll() is None:
                    job.kill()
                child.wait()
        if reasons and not reason:
            reason = reasons[0]
        if exitcode != 0 or final is None:
            tail = log.open("rb")
            try:
                tail.seek(max(0, log.stat().st_size-1536))
                last_line = tail.read().decode("utf8","replace").strip().splitlines()[-1:]
            finally:
                tail.close()
            raise RuntimeError(f"训练程序退出码 {exitcode}，请查看 {log.name}。{' '.join(last_line)[:160]}")
        mark = self.durable()
        if final["finished_at"] != mark["iteration"]:
            raise ValueError("训练结束进度与磁盘完整存档不一致。")
        # Working files can disappear on clean exit. Preserve the last live interval
        # and report the final durable directory footprint separately.
        end_bytes = allocated(self.run)
        metrics = growth.metrics() | dict(allocated=end_bytes, disk_delta=end_bytes-baseline.disk,
                                          rows_delta=mark["infosets"]-baseline.rows)
        complete = mark["iteration"] == TARGET
        native_reason = final.get("reason", "")
        if not complete and not reason and native_reason == "stop_file":
            reason = "用户请求停止"
        if not complete:
            reason = NATIVE_STOP.get(native_reason,reason or f"训练器停止（{native_reason}）")
        fields.update(state="complete" if complete else "stopped", iteration=mark["iteration"],
                      rows=mark["infosets"], growth=metrics,
                      message=("已达到目标。" if complete else f"{reason}。") +
                              f"已保存到 {mark['iteration']:,} 次。")
        write(self.status_file, fields)


if __name__ == "__main__":
    Campaign(Path(sys.argv[1])).train()
