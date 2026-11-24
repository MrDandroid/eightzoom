"""One bounded headroom-gated continuation of the frozen resource-io-v2 phase.

From the repository root with the experiment's Python environment:
    python -m verification.zoom8_selfplay.headroom_resume watch NEW_WATCH_DIRECTORY

Place STOP in that directory to stop. The watcher alone invokes the private
`resume WATCH_DIRECTORY` command through jobs.job and its owned ProcessTree.
The frozen profile stays under resource_continue.ROOT and original job logs
stay under resource_continue.LOGS. Watch metrics and wrapper logs go in WATCH.
"""

import argparse
from contextlib import contextmanager
from functools import partial
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import psutil

from . import jobs, resource_continue as rc
from .campaign import latest, sha


RAM_THRESHOLD = 10_500_000_000
E_MINIMUM = 500 * 1024**3
WAIT_SECONDS = 3600
POLL_SECONDS = 5
HOLD_SECONDS = 30
MAX_GAP = 8
MAX_ACTIVE_SECONDS = 1200
ATTEMPT1 = f"train-11-{rc.TARGET}-attempt1"
ATTEMPT2 = f"train-11-{rc.TARGET}-attempt2"
SOURCE = Path("learning/zoom8_mccfr/src")
MODULE = "verification.zoom8_selfplay.headroom_resume"


class ResumeBlocked(RuntimeError):
    """A failed gate with a durable terminal status."""

    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status


def require(condition, status, detail):
    if not condition:
        raise ResumeBlocked(status, detail)


class HeadroomWindow:
    def __init__(self):
        self.samples = []

    def observe(self, sample):
        when = sample["monotonic"]
        if self.samples and not 0 < when - self.samples[-1]["monotonic"] <= MAX_GAP:
            self.samples.clear()
        if sample["available_ram"] < RAM_THRESHOLD or sample["free_e"] < E_MINIMUM:
            self.samples.clear()
            return False
        self.samples.append(sample)
        return when - self.samples[0]["monotonic"] >= HOLD_SECONDS


def write_new(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())


def read_json(path):
    return json.loads(path.read_bytes())


def publish_status(directory, value):
    temporary = directory / "status.tmp"
    jobs.save(temporary, value)
    temporary.replace(directory / "status.json")


def identity(process):
    return dict(pid=process.pid, created_epoch=process.create_time())


def coordinator_identity():
    parent = psutil.Process().parent()
    require(parent is not None, "ready_invalid", "Private worker has no live parent")
    # A Windows venv python.exe redirects to the interpreter in a child, so
    # skip exactly that executable when checking the watcher's live identity.
    if (os.name == "nt" and sys.prefix != sys.base_prefix
            and os.path.samefile(parent.exe(), sys.executable)):
        parent = parent.parent()
    require(parent is not None, "ready_invalid", "Owning watcher is not live")
    return identity(parent)


def observe(process):
    clock = process.cpu_times()
    return dict(monotonic=time.monotonic(), epoch=time.time(),
                available_ram=psutil.virtual_memory().available,
                free_e=psutil.disk_usage(jobs.ROOT.anchor).free,
                cpu_seconds=clock.user + clock.system,
                rss=process.memory_info().rss, status="waiting")


def wait_for_headroom(directory, deadline, sample, on_sample=None):
    window = HeadroomWindow()
    next_poll = time.monotonic()
    with (directory / "waiting.resources.jsonl").open("x", encoding="utf-8") as output:
        while True:
            now = time.monotonic()
            if (directory / "STOP").exists():
                return "stop_requested", []
            if now >= deadline:
                return "wait_timeout", []
            if now < next_poll:
                time.sleep(min(.25, next_poll - now, deadline - now))
                continue
            measured = sample()
            ready = window.observe(measured)
            hold = measured["monotonic"] - window.samples[0]["monotonic"] if window.samples else 0
            output.write(json.dumps(measured) + "\n")
            output.flush()
            if on_sample is not None:
                on_sample(measured, hold)
            if measured["free_e"] < E_MINIMUM:
                return "E_free_below500GiB", []
            if ready:
                return "ready", window.samples
            next_poll = measured["monotonic"] + POLL_SECONDS


def bound_paths():
    return dict(freeze=rc.ROOT / "continuation-freeze.json",
                attempt1=rc.LOGS / f"{ATTEMPT1}.result.json",
                controller=Path(rc.__file__), executable=rc.EXE, helper=Path(__file__))


def file_bindings(paths):
    return {name: dict(path=str(path.resolve()), sha256=sha(path)) for name, path in paths.items()}


def write_ready(directory, samples, paths, coordinator, active_deadline, now_epoch, now_monotonic):
    proof = dict(format="zoom8-headroom-ready-v1", coordinator=coordinator,
                 available_ram_min_bytes=RAM_THRESHOLD, free_e_min_bytes=E_MINIMUM,
                 hold_seconds=HOLD_SECONDS, poll_seconds=POLL_SECONDS, max_gap_seconds=MAX_GAP,
                 samples=samples, created_epoch=now_epoch, created_monotonic=now_monotonic,
                 active_deadline_monotonic=active_deadline, runtime_environment=rc.RUNTIME,
                 files=file_bindings(paths))
    write_new(directory / "READY.json", proof)


def validate_ready(directory, paths, coordinator, now_epoch, now_monotonic):
    try:
        ready = read_json(directory / "READY.json")
        require(ready["format"] == "zoom8-headroom-ready-v1"
                and ready["coordinator"] == coordinator
                and ready["runtime_environment"] == rc.RUNTIME
                and ready["available_ram_min_bytes"] == RAM_THRESHOLD
                and ready["free_e_min_bytes"] == E_MINIMUM
                and ready["hold_seconds"] == HOLD_SECONDS
                and ready["poll_seconds"] == POLL_SECONDS
                and ready["max_gap_seconds"] == MAX_GAP,
                "ready_invalid", "Coordinator or proven limits differ")
        window = HeadroomWindow()
        samples = ready["samples"]
        for measured in samples:
            require(all(math.isfinite(measured[key]) for key in (
                "monotonic", "epoch", "available_ram", "free_e", "cpu_seconds", "rss")),
                "ready_invalid", "Malformed headroom observation")
            accepted = window.observe(measured)
        require(bool(samples) and accepted and window.samples == samples,
                "ready_invalid", "Headroom samples do not form a continuous accepted window")
        last = samples[-1]
        require(0 <= now_epoch - ready["created_epoch"] <= MAX_GAP
                and 0 <= now_monotonic - ready["created_monotonic"] <= MAX_GAP
                and 0 <= ready["created_epoch"] - last["epoch"] <= MAX_GAP
                and 0 <= now_monotonic - last["monotonic"] <= MAX_GAP
                and last["monotonic"] <= ready["created_monotonic"]
                and 0 < ready["active_deadline_monotonic"] - now_monotonic <= MAX_ACTIVE_SECONDS,
                "ready_stale", "READY observations or handoff deadline have expired")
        require(ready["files"] == file_bindings(paths), "ready_binding_changed",
                "Original freeze, failure, controller, Rust executable or helper changed")
        return ready
    except (KeyError, OSError, TypeError, ValueError, OverflowError) as error:
        raise ResumeBlocked("ready_invalid", f"Malformed or unreadable READY proof: {error}") from error


def require_ram_failure(failure):
    require(failure.get("stop_reason") == "available_ram_below4GiB"
            and type(failure.get("exit_code")) is int and failure["exit_code"] != 0,
            "attempt1_ineligible", "Attempt 1 did not fail the original 4 GiB available RAM guard")


def validate_frozen(paths, ready):
    frozen = read_json(paths["freeze"])
    failure = read_json(paths["attempt1"])
    require_ram_failure(failure)
    config_paths = {str(rc.ROOT / f"seed-{seed}-config.json") for seed in rc.SEEDS}
    expected_binaries = {p.name: sha(p) for p in (rc.EXE, rc.EXE.parent / "evaluate.exe")}
    expected_sources = {str(p): sha(p) for p in sorted(SOURCE.rglob("*.rs"))}
    require(frozen["format"] == "zoom8-same-trajectory-resource-continuation-v2"
            and frozen["seeds"] == list(rc.SEEDS) and frozen["target"] == rc.TARGET
            and frozen["teacher_used"] is False and frozen["automatic_beyond_1M"] is False
            and frozen["dataset"] == dict(development_deck_seed=rc.DECK_SEED, clusters=rc.CLUSTERS,
                                         reserved_final_deck_used=False)
            and frozen["runtime_environment"] == ready["runtime_environment"]
            and frozen["runtime_environment"] == failure.get("environment_overrides")
            and frozen["controller_sha256"] == ready["files"]["controller"]["sha256"]
            and frozen["binary_sha256"] == expected_binaries
            and failure.get("executable_sha256") == expected_binaries[rc.EXE.name]
            and frozen["source_sha256"] == expected_sources
            and frozen["config_sha256"] == {name: sha(name) for name in config_paths},
            "frozen_profile_changed", "Frozen source, configuration, runtime or executable differs")
    original_command = [str(rc.EXE), "train", str(rc.ROOT / "seed-11-config.json"),
                        str(rc.RUNS / "seed-11"), str(rc.TARGET)]
    require(failure.get("command", [])[:-1] == original_command,
            "attempt1_ineligible", "Attempt 1 does not identify the frozen seed 11 command")


def retry_required(iteration, logs):
    if iteration == rc.TARGET:
        return False
    require(iteration == 750_000, "unexpected_seed11_commit", f"Seed 11 latest commit is {iteration}")
    require(not any(logs.glob(f"{ATTEMPT2}.*")), "attempt2_already_recorded",
            "Attempt 2 already has a result or partial job log")
    return True


def current_headroom(directory, deadline):
    require(not (directory / "STOP").exists(), "stop_requested", "STOP sentinel is present")
    require(time.monotonic() < deadline, "bounded_job_time", "Active wrapper deadline reached")
    require(psutil.disk_usage(jobs.ROOT.anchor).free >= E_MINIMUM, "E_free_below500GiB",
            "E: free space fell below the original floor")
    require(psutil.virtual_memory().available >= RAM_THRESHOLD, "headroom_drift",
            "Available RAM fell below the proven threshold during verification")


@contextmanager
def hidden_jobs(before_spawn=None, on_spawn=None):
    # Keep the launch hooks scoped to jobs.py. ProcessTree still sees a real Popen.
    class HiddenPopen(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            if os.name == "nt":
                kwargs["creationflags"] = kwargs.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
            if before_spawn is not None:
                before_spawn()
            super().__init__(*args, **kwargs)
            if on_spawn is not None:
                on_spawn(self)

    original_jobs, original_controller = jobs.subprocess, rc.subprocess
    jobs.subprocess = SimpleNamespace(Popen=HiddenPopen)
    if os.name == "nt":
        rc.subprocess = SimpleNamespace(check_output=partial(
            subprocess.check_output, creationflags=subprocess.CREATE_NO_WINDOW))
    try:
        yield
    finally:
        jobs.subprocess, rc.subprocess = original_jobs, original_controller


def committed_iterations():
    return {str(seed): latest(rc.RUNS / f"seed-{seed}")[0] for seed in rc.SEEDS}


def verify_completion():
    marker = rc.ROOT / "continuation-completed.json"
    require(marker.is_file(), "incomplete_continuation", "Original completion record is absent")
    result = read_json(marker)
    require(result.get("iterations_per_seed") == rc.TARGET
            and result.get("teacher_used") is False and result.get("reserved_final_deck_used") is False,
            "incomplete_continuation", "Original completion record does not match the frozen outcome")
    for seed in rc.SEEDS:
        iteration, checkpoint = latest(rc.RUNS / f"seed-{seed}")
        require(iteration == rc.TARGET, "incomplete_continuation", f"Seed {seed} last committed {iteration}")
        commit = read_json(checkpoint / "complete.json")
        require(commit.get("iteration") == rc.TARGET and commit.get("last_snapshot_iteration") == rc.TARGET
                and commit.get("snapshot_count") == 21 and commit.get("snapshot_storage_mode") == "streamed_sparse",
                "incomplete_continuation", f"Seed {seed} checkpoint does not match the original completion record")


def continue_frozen(directory, ready, paths):
    deadline = ready["active_deadline_monotonic"]
    current_headroom(directory, deadline)
    validate_frozen(paths, ready)
    # prepare checks the exact original frozen profile and immutable 750k parents.
    configs = rc.prepare()
    run = rc.RUNS / "seed-11"
    retry = retry_required(latest(run)[0], rc.LOGS)
    if retry:
        rc.space(6_300_000_000)
    current_headroom(directory, deadline)
    remaining_training = rc.MAX_TRAIN_SECONDS - rc.train_seconds()
    remaining_active = min(rc.MAX_JOB_WALL - rc.job_wall(), deadline - time.monotonic())
    require(remaining_active > 30 and (not retry or remaining_training > 30), "insufficient_budget",
            f"Remaining training {remaining_training:.2f}s or active wall {remaining_active:.2f}s is insufficient")
    # Persist the single handoff across coordinator directories and abrupt kills.
    claim = rc.ROOT / "continuation-headroom-resume.claim.json"
    try:
        write_new(claim, dict(watch=str(directory), attempt2_required=retry,
                              started_epoch=time.time(), coordinator=ready["coordinator"]))
    except FileExistsError as error:
        raise ResumeBlocked("continuation_already_claimed", "The one continuation handoff was already claimed") from error

    def begin_active():
        current_headroom(directory, deadline)
        write_new(directory / "ACTIVE.json", dict(attempt2_required=retry, started_epoch=time.time()))
        # Publishing the marker is I/O. Read current RAM again before Popen.
        current_headroom(directory, deadline)

    if retry:
        seconds = min(400, remaining_training, remaining_active)
        command = [rc.EXE, "train", configs[11], run, str(rc.TARGET), str(min(350, int(seconds) - 10))]
        with hidden_jobs(before_spawn=begin_active):
            rc.execute(ATTEMPT2, command, seconds, rc.RUNTIME)
        terminal = json.loads((rc.LOGS / f"{ATTEMPT2}.stdout.log").read_text().splitlines()[-1])
        require(terminal.get("resource_halt") is False and terminal.get("store_full") is False,
                "attempt2_terminal_resource_halt", "Attempt 2 reported a resource or store halt")
        require(latest(run)[0] == rc.TARGET, "attempt2_partial", "Attempt 2 did not commit 1M")
    else:
        begin_active()
    require(not (directory / "STOP").exists(), "stop_requested", "STOP sentinel is present")
    rc.main()
    verify_completion()


def original_job_failure(before):
    """Recover the exact failed guard from original job results written by this run."""
    for path in sorted(set(rc.LOGS.glob("*.result.json")) - before,
                       key=lambda p: p.stat().st_mtime, reverse=True):
        result = read_json(path)
        if result["stop_reason"]:
            return result["stop_reason"]
        if result["exit_code"] != 0:
            return "original_job_failed"
    return None


def resume(directory):
    previous = set(rc.LOGS.glob("*.result.json"))
    try:
        paths = bound_paths()
        ready = validate_ready(directory, paths, coordinator_identity(), time.time(), time.monotonic())
        write_new(directory / "RESUME_STARTED.json", identity(psutil.Process()))
        with hidden_jobs():
            continue_frozen(directory, ready, paths)
        result = dict(status="completed", exit_code=0)
    except ResumeBlocked as error:
        result = dict(status=error.status, detail=str(error), exit_code=1)
    except Exception as error:
        traceback.print_exc()
        result = dict(status=original_job_failure(previous) or "resume_failed",
                      detail=f"{type(error).__name__}: {error}", exit_code=1)
    write_new(directory / "resume-result.json", dict(**result, committed_iterations=committed_iterations()))
    return result["exit_code"]


def wrapper_job(directory, deadline, active_seconds):
    def guard():
        if (directory / "STOP").exists():
            return "stop_requested"
        if time.monotonic() >= deadline:
            return "bounded_job_time"
        if not (directory / "ACTIVE.json").exists() and psutil.virtual_memory().available < RAM_THRESHOLD:
            return "headroom_drift"
        return None

    started = None
    monitor = None
    original_logs, process_tree = jobs.LOGS, jobs.ProcessTree

    def remember_process(proc):
        nonlocal started
        started = proc

    def remember_tree(proc):
        nonlocal monitor
        monitor = process_tree(proc)
        return monitor

    jobs.LOGS = directory
    jobs.ProcessTree = remember_tree
    try:
        with hidden_jobs(on_spawn=remember_process):
            try:
                return jobs.job("resume", [sys.executable, "-m", MODULE, "resume", directory],
                                seconds=active_seconds, resource_guard=guard)
            except BaseException:
                if started is not None:
                    if monitor is None and started.poll() is None:
                        monitor = process_tree(started)
                    if monitor is not None:
                        monitor.stop()
                    started.wait(timeout=5)
                raise
    finally:
        jobs.LOGS, jobs.ProcessTree = original_logs, process_tree


def watch(directory):
    deadline = time.monotonic() + WAIT_SECONDS
    directory = directory.resolve()
    original_logs = rc.LOGS.resolve()
    require(not directory.is_relative_to(original_logs), "watch_directory_invalid",
            "Watch directory must be separate from the original phase logs")
    directory.mkdir()
    process = psutil.Process()
    coordinator = identity(process)
    state = dict(coordinator=coordinator, wait_deadline_monotonic=deadline)

    def publish(status, **details):
        publish_status(directory, dict(**state, status=status, updated_epoch=time.time(), **details))

    def on_sample(measured, hold):
        publish("waiting", sample=measured, continuous_headroom_seconds=hold)

    def finish(status, exit_code, **details):
        publish(status, exit_code=exit_code, committed_iterations=committed_iterations(),
                continuation_completed=(status == "completed"), **details)
        return exit_code

    publish("waiting")
    try:
        reason, samples = wait_for_headroom(directory, deadline, lambda: observe(process), on_sample)
        if reason != "ready":
            return finish(reason, 1)
        publish("verifying_headroom")
        current_headroom(directory, deadline)
        now = time.monotonic()
        active_seconds = min(MAX_ACTIVE_SECONDS, rc.MAX_JOB_WALL - rc.job_wall(), deadline - now)
        require(active_seconds > 30, "insufficient_budget", "The original phase has insufficient active wall remaining")
        active_deadline = now + active_seconds
        write_ready(directory, samples, bound_paths(), coordinator, active_deadline, time.time(), time.monotonic())
        current_headroom(directory, active_deadline)
        require(time.monotonic() - samples[-1]["monotonic"] <= MAX_GAP,
                "ready_stale", "Verifying the READY bindings exceeded the observation gap")
        publish("active", active_deadline_monotonic=active_deadline)
        result = wrapper_job(directory, active_deadline, active_seconds)
        if result["stop_reason"]:
            return finish(result["stop_reason"], result["exit_code"] or 1, owned_wrapper=result)
        if result["exit_code"] != 0:
            child = directory / "resume-result.json"
            detail = read_json(child) if child.exists() else {}
            return finish(detail.get("status", "resume_child_failed"), result["exit_code"],
                          child=detail, owned_wrapper=result)
        verify_completion()
        return finish("completed", 0, owned_wrapper=result)
    except ResumeBlocked as error:
        return finish(error.status, 1, detail=str(error))
    except Exception as error:
        traceback.print_exc()
        return finish("watch_failed", 1, detail=f"{type(error).__name__}: {error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("watch", "resume"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    return watch(args.directory) if args.action == "watch" else resume(args.directory.resolve())


if __name__ == "__main__":
    sys.exit(main())
