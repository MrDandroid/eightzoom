"""Exercise hot replacement against a real, small V7 checkpoint using a native C compiler."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time


SOURCE = Path(__file__).resolve().parent
REFERENCE = "native-lookup-add"
CANDIDATE = "linear-probe-cas"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(checkpoint):
    return {f.name: digest(f) for f in checkpoint.iterdir() if f.is_file()}


class Compiler:
    def __init__(self, root):
        self.build = root / "build"
        self.log = root / "build.log"
        self.cc = None
        if os.name != "nt" and not shutil.which("cmake"):
            self.cc = shutil.which(os.environ.get("CC", "cc")) or shutil.which("gcc")
            require(self.cc, "a C compiler or CMake is required")
            self.build.mkdir()
        else:
            self.command(["cmake", "-S", str(SOURCE), "-B", str(self.build),
                          "-DCMAKE_BUILD_TYPE=Release"])

    def command(self, argv):
        with self.log.open("ab") as out:
            subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, check=True)

    def module(self, kind):
        target = "v7_hot_" + kind
        if self.cc:
            path = self.build / (target + ".so")
            flags = [] if kind == "reference" else ["-DEZ_" + kind.upper() + "=1"]
            self.command([self.cc, "-std=c11", "-O3", "-fno-fast-math", "-fPIC", "-shared",
                          "-Wall", "-Wextra"] + flags + [str(SOURCE / "kernel.c"), "-o", str(path)])
            return path.resolve()
        self.command(["cmake", "--build", str(self.build), "--config", "Release", "--target", target])
        ext = ".dll" if os.name == "nt" else ".so"
        path, = self.build.rglob(target + ext)
        return path.resolve()


class Resident:
    def __init__(self, cmd, root, timeout):
        self.timeout = timeout
        self.events = Queue()
        self.transcript = []
        self.stderr = (root / "host.stderr").open("wb")
        self.socket_dir = None
        if sys.platform.startswith("linux"):
            # Keep the pathname within sockaddr_un.sun_path even under a long QA directory.
            self.socket_dir = tempfile.TemporaryDirectory(prefix="v7-bench-", dir="/tmp")
            self.endpoint = os.path.join(self.socket_dir.name, "control")
            cmd = cmd + ["--socket", self.endpoint]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
                                     encoding="utf-8", bufsize=1)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.proc.stdout:
                self.events.put(line)
        finally:
            self.events.put(None)

    def receive(self, expected):
        try:
            raw = self.events.get(timeout=self.timeout)
        except Empty:
            raise RuntimeError("resident host timed out waiting for " + expected)
        require(raw is not None, "resident host closed before " + expected)
        return self.record(raw, expected)

    def record(self, raw, expected):
        event = json.loads(raw)
        self.transcript.append(event)
        require(event.get("event") == expected, "unexpected host event: " + repr(event))
        require(event.get("loads") == 1 and event.get("pid") == self.proc.pid,
                "host identity or checkpoint load count changed")
        return event

    def request(self, request, expected):
        if self.socket_dir:
            # Each command reconnects, just as a new shell client would after a build.
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
                stream.settimeout(self.timeout)
                stream.connect(self.endpoint)
                stream.sendall((json.dumps(request) + "\n").encode())
                with stream.makefile("rb") as reply:
                    return self.record(reply.readline(), expected)
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        return self.receive(expected)

    def close(self):
        self.proc.stdin.close()
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.reader.join(3)
        self.proc.stdout.close()
        self.stderr.close()
        if self.socket_dir:
            self.socket_dir.cleanup()


def exercise(args, root):
    # Use a disposable copy. The test authenticates both bundles after unloading.
    source = args.checkpoint.resolve()
    before = fingerprint(source)
    metadata = json.loads((source / "complete.json").read_bytes())
    require(metadata.get("v7_checkpoint_schema") == 1 and metadata.get("iteration", 0) > 0,
            "a real, committed V7 checkpoint is required")
    run = root / "fixture"
    run.mkdir()
    config = source.parent / "config.json"
    if config.is_file():
        shutil.copy2(str(config), str(run / config.name))
    clone = run / source.name
    shutil.copytree(str(source), str(clone))
    compiler = Compiler(root)
    reference = compiler.module("reference")
    broken = {kind: compiler.module(kind) for kind in
              ("bad_abi", "bad_layout", "bad_size", "wrong_result", "wrong_update")}

    command = [str(args.host.resolve()), str(clone), "--samples", str(args.samples), "--seed", str(args.seed)]
    host = Resident(command, root, args.timeout)
    checks = []
    verified = {}
    slot = root / ("operator" + reference.suffix)

    def replace_operator(path):
        # Exactly the same public filename is reused, including on Windows.
        # The host must keep any mapped library handle on its own private copy.
        staging = slot.with_name(slot.name + ".incoming")
        shutil.copyfile(str(path), str(staging))
        os.replace(str(staging), str(slot))
        require(digest(slot) == digest(path), "operator copy did not match compiled module")

    def run_probe(module, threads):
        result = host.request({"cmd": "run", "threads": threads}, "result")
        require(result.get("verified") is True and result.get("restored") is True and
                result.get("threads") == threads and result.get("ops") == args.samples,
                "host did not verify completed operations")
        require(result.get("name") == module, "host executed an unexpected module")
        # Compare the host's oracle-backed answer/update digest between loads.
        evidence = (result["ops"], result["result_digest"])
        if verified:
            require(all(previous == evidence for previous in verified.values()),
                    "changing the module or worker count changed deterministic results")
        verified[threads] = evidence
        return result

    def activate(path, name):
        replace_operator(path)
        result = host.request({"cmd": "load", "path": str(slot)}, "loaded")
        require(result.get("name") == name, "unexpected loaded module name")

    try:
        ready = host.receive("ready")
        require(ready.get("loads") == 1 and ready.get("pid") == host.proc.pid, "checkpoint was not loaded once")
        activate(reference, REFERENCE)
        run_probe(REFERENCE, 1)
        run_probe(REFERENCE, args.threads)
        # The candidate does not even exist at host startup. Its compilation and
        # replacement happen between two requests in the same resident process.
        start = time.monotonic()
        candidate = compiler.module("candidate")
        build_seconds = time.monotonic() - start
        require(host.proc.poll() is None, "host exited during compilation")
        activate(candidate, CANDIDATE)
        run_probe(CANDIDATE, 1)
        run_probe(CANDIDATE, args.threads)
        for kind, path in broken.items():
            replace_operator(path)
            err = host.request({"cmd": "load", "path": str(slot)}, "error")
            require(bool(err.get("message")), "rejected module had no diagnostic")
            run_probe(CANDIDATE, args.threads)
            checks.append({"kind": kind, "error": err["message"], "retained": CANDIDATE})
        late = compiler.module("late_error")
        activate(late, "late-error")
        err = host.request({"cmd": "run", "threads": 1}, "error")
        require(err["active_name"] == CANDIDATE, "full-batch failure did not restore the last good module")
        run_probe(CANDIDATE, args.threads)
        checks.append({"kind": "late_error", "error": err["message"], "retained": CANDIDATE})
        activate(reference, REFERENCE)
        run_probe(REFERENCE, args.threads)
        host.request({"cmd": "quit"}, "bye")
        require(host.proc.wait(timeout=args.timeout) == 0, "resident host exited unsuccessfully")
    finally:
        host.close()
        (root / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in host.transcript))
    require(fingerprint(source) == before and fingerprint(clone) == before, "a checkpoint changed")
    return dict(host_sha256=digest(args.host), checkpoint_iteration=metadata["iteration"],
                frozen_files_sha256=before, source_and_copy_unchanged=True,
                pid=ready["pid"], checkpoint_loads=ready["loads"], host_launch_count=1,
                transport="unix_socket" if host.socket_dir else "stdin",
                same_public_path_for_all_versions=str(slot),
                candidate_compiled_after_reference_seconds=build_seconds, rejections=checks,
                verified_per_worker_count=verified,
                module_sha256={p.name: digest(p) for p in [reference, candidate] + list(broken.values())})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--host", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True, help="QA parent directory; a fresh child is created")
    cli.add_argument("--samples", type=int, default=8192)
    cli.add_argument("--seed", type=int, default=11)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--timeout", type=int, default=120)
    args = cli.parse_args()
    require(args.samples > 512 and args.threads > 1 and args.timeout > 0, "test needs >512 samples and >1 worker")
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="hot-acceptance-", dir=str(args.out.resolve())))
    print(str(root), flush=True)
    report = exercise(args, root)
    (root / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
