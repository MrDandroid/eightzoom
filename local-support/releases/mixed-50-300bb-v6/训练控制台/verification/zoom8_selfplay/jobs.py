"""Monitor each child job and preserve its last committed immutable checkpoint."""
from datetime import datetime, timezone
from collections import deque
import json
import hashlib
import os
from pathlib import Path
import subprocess
import time
import psutil

ROOT = Path('E:/eightzoom-selfplay-200bb-v1-20261125')
LOGS = Path('experiments/generated/zoom8-selfplay-v1')
EXE = Path('experiments/generated/sharingan-training-v1/target/release/zoom8_mccfr.exe').resolve()


class ProcessTree:
    """Only the supplied owned Popen and descendants discovered below its identities.

    CPU is sampled, not exact accounting: processes completing between samples may
    be missed. Previously observed CPU survives process exit and PID reuse.
    """
    def __init__(self, proc):
        if not isinstance(proc, subprocess.Popen):
            raise TypeError('ProcessTree requires the Popen created for this job')
        self.proc = proc
        self.root = psutil.Process(proc.pid)
        self.root_identity = (self.root.pid, self.root.create_time())
        self.owned = {self.root_identity: self.root}
        self.cpu_max = {}

    @staticmethod
    def live(process):
        try:
            # is_running checks identity, protecting against a reused numeric PID.
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    def discover(self):
        # Also follow already-owned descendants if a wrapper exited/reparented them.
        for process in list(self.owned.values()):
            if not self.live(process):
                continue
            try:
                for child in process.children(recursive=True):
                    if self.live(child):
                        self.owned.setdefault((child.pid, child.create_time()), child)
            except psutil.NoSuchProcess:
                pass

    def sample(self):
        self.discover()
        rss = largest = root_rss = live_count = 0
        for identity, process in self.owned.items():
            if not self.live(process):
                continue
            try:
                mem = process.memory_info().rss
                clock = process.cpu_times()
            except psutil.NoSuchProcess:
                continue
            live_count += 1
            rss += mem
            largest = max(largest, mem)
            if identity == self.root_identity:
                root_rss = mem
            self.cpu_max[identity] = max(self.cpu_max.get(identity, 0), clock.user + clock.system)
        return dict(rss=rss, cpu_seconds=sum(self.cpu_max.values()), root_rss=root_rss,
                    root_cpu_seconds=self.cpu_max.get(self.root_identity, 0),
                    largest_process_rss=largest, live_processes=live_count,
                    observed_process_identities=len(self.owned), metric_scope='owned_process_tree',
                    cpu_accumulation='sum_of_observed_maxima_by_pid_and_create_time',
                    rss_shared_pages_may_be_counted_multiple_times=True)

    def stop(self):
        # Freeze creation of new descendants before killing children and then root.
        # No system-wide name/PID search: every target came from this job's tree.
        self.discover()
        pending = deque(self.owned.items())
        frozen = set()
        while pending:
            identity, process = pending.popleft()
            if identity in frozen or not self.live(process):
                continue
            frozen.add(identity)
            try:
                process.suspend()
                # Discover direct children after freezing their parent, then repeat
                # down the tree, closing the discovery/spawn race at each level.
                for child in process.children():
                    if self.live(child):
                        key = (child.pid, child.create_time())
                        self.owned.setdefault(key, child)
                        pending.append((key, child))
            except psutil.NoSuchProcess:
                pass
        descendants = [process for identity, process in self.owned.items()
                       if identity != self.root_identity]
        for process in list(reversed(descendants)) + [self.root]:
            if self.live(process):
                try: process.kill()
                except psutil.NoSuchProcess: pass
        psutil.wait_procs(descendants, timeout=2)


def save(path, value):
    Path(path).write_bytes((json.dumps(value, indent=2)+'\n').encode())

def job(name, command, seconds=600, environment=None, resource_guard=None):
    LOGS.mkdir(parents=True, exist_ok=True)
    started = time.time()
    peak = 0
    root_peak = 0
    largest_peak = 0
    cpu = 0
    reason = None
    executable_hash = hashlib.sha256(Path(command[0]).read_bytes()).hexdigest()
    with (LOGS/(name+'.stdout.log')).open('xb') as stdout, (LOGS/(name+'.stderr.log')).open('xb') as stderr, (LOGS/(name+'.resources.jsonl')).open('x') as metrics:
        env = os.environ.copy()
        env.update(environment or {})
        proc = subprocess.Popen(list(map(str, command)), stdout=stdout, stderr=stderr, env=env)
        monitor = ProcessTree(proc)
        while proc.poll() is None:
            vm = psutil.virtual_memory()
            disk = psutil.disk_usage(ROOT.anchor)
            measured = monitor.sample()
            peak = max(peak, measured['rss'])
            root_peak = max(root_peak, measured['root_rss'])
            largest_peak = max(largest_peak, measured['largest_process_rss'])
            cpu = measured['cpu_seconds']
            metrics.write(json.dumps(dict(epoch=time.time(),available_ram=vm.available,free_disk=disk.free,**measured))+'\n')
            metrics.flush()
            if vm.available < 4*1024**3:
                reason = 'available_ram_below4GiB'
            elif measured['rss'] > 20*1024**3:
                reason = 'process_tree_working_set_sum_above20GiB'
            elif disk.free < 500*1024**3:
                reason = 'E_free_below500GiB'
            elif time.time()-started > seconds:
                reason = 'bounded_job_time'
            if reason is None and resource_guard is not None:
                try: reason = resource_guard()
                except Exception as error:
                    reason = 'resource_guard_error:'+type(error).__name__
            if reason:
                monitor.stop()
                break
            time.sleep(.5)
        code = proc.wait()
        final_sample = monitor.sample()
        peak = max(peak, final_sample['rss'])
        root_peak = max(root_peak, final_sample['root_rss'])
        largest_peak = max(largest_peak, final_sample['largest_process_rss'])
        cpu = final_sample['cpu_seconds']
    result = dict(command=list(map(str, command)),executable_sha256=executable_hash,environment_overrides=environment or {},exit_code=code,stop_reason=reason,wall_seconds=time.time()-started,
        sampled_peak_rss=peak,sampled_peak_root_rss=root_peak,largest_process_rss=largest_peak,
        sampled_cpu_seconds=cpu,metric_scope='owned_process_tree',
        cpu_accumulation='sum_of_observed_maxima_by_pid_and_create_time',
        rss_shared_pages_may_be_counted_multiple_times=True,
        finished_utc=datetime.now(timezone.utc).isoformat())
    save(LOGS/(name+'.result.json'),result)
    print(json.dumps(result),flush=True)
    return result

if __name__ == '__main__':
    import sys
    target = int(sys.argv[1])
    job('pilot-'+str(target),[EXE,'train',ROOT/'pilot-config.json',ROOT/'pilot',str(target),'120'],seconds=150)
