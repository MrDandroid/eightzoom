"""Time public JSON requests through the actual Windows search process."""
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from .search_off_replay import BUCKETS, FROZEN, REPO, ROOT, digest


def frozen_executable():
    expected = json.loads((REPO / "experiments/zoom8-local-search-v1/wire.json").read_bytes())["executable_sha256"]
    archive = ROOT / "build/zoom8-local-search-v1/frozen" / f"pluribus-{expected}.exe"
    for exe in (archive, REPO / "candidate/target/release/pluribus.exe"):
        if exe.is_file() and digest(exe) == expected:
            return exe
    raise ValueError(f"Missing frozen search executable {expected}. Expected {archive}.")


def main(out):
    checkpoint = json.loads((FROZEN / "freeze.json").read_bytes())["models"]["2009000"]
    if digest(Path(checkpoint["path"])) != checkpoint["sha256"]:
        raise ValueError("checkpoint identity mismatch")
    exe = frozen_executable()
    c, f = "CheckCall", "Fold"
    def query(history, board, draw=.5):
        return dict(type="decide", hero=3, hole=[1, 2], board=board, history=history, draw=draw)

    royal = [32, 36, 40, 44, 48]
    expensive = query([{"RaiseTo": 4000}, *[f]*6, c, c, c, c, c, {"RaiseTo": 36000}], royal)
    small = query([c, *[f]*6, c, c, c, c, c, {"RaiseTo": 39600}], royal)
    multi = query([c, c, *[f]*5, c, {"RaiseTo": 1050}], [8, 14, 23], .41)
    requests = [("profitable_call", expensive), ("rake_makes_fold_better", small),
                ("three_way_off_menu", multi)] * 3
    with subprocess.Popen([exe, "zoom8-search", "--manifest", checkpoint["path"], "--buckets",
                           BUCKETS, "--live-checkpoint", "--search", "postflop"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        def exchange(request):
            start = perf_counter()
            child.stdin.write(json.dumps(request) + "\n")
            child.stdin.flush()
            reply = json.loads(child.stdout.readline())
            return reply, (perf_counter()-start)*1000

        try:
            _, startup_ms = exchange(query([], []))
            measured = []
            for name, req in requests:
                reply, ms = exchange(req)
                if ms > 3000 or not reply["searched"] or reply["timeout"]:
                    raise ValueError(f"failed timing/solver check: {name} {ms} {reply}")
                if name in ("profitable_call", "rake_makes_fold_better"):
                    wanted = c if name == "profitable_call" else f
                    if reply["action"] != wanted or reply["probabilities"][reply["menu"].index(wanted)] <= .9:
                        raise ValueError(f"wrong action in exact utility fixture: {name} {reply}")
                measured.append(dict(case=name, millis=ms, reply=reply))
            child.stdin.close()
            if child.wait():
                raise ValueError("final integrity verification failed")
        finally:
            if child.poll() is None:
                child.kill()
    with out.open("x", encoding="utf-8") as file:
        json.dump(dict(load_plus_first_preflop_ms=startup_ms, samples=measured,
                       executable_sha256=digest(exe)), file, indent=2)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
