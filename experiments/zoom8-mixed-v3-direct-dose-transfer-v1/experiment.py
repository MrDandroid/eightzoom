"""Run existing model exports in two paired, search-free arms. No trainer is invoked."""
import argparse
from datetime import datetime, timezone
import shutil
import subprocess
import time
import psutil
from prepare import DATA, HERE, PREVIOUS, SPECS, model_binding, old

EXE = DATA / "dose-judge.exe"
FROZEN = HERE / "freeze.json"


def bind():
    proto = old.read(HERE / "protocol.json")
    models = model_binding(proto)
    old.check(old.read(DATA / "models.json") == models, "original model binding changed")
    proof = old.read(DATA / "exclusions.json")
    schedules = {p:old.sha(DATA / f"{p}.json") for p in ("dev", "confirm")}
    old.check(proof["accepted"] and schedules == proof["layouts_sha256"], "missing holdout proof")
    files = ("protocol.json","prepare.py","experiment.py","judge.rs","build.py","score.py","verify.py")
    old.check(old.sha(PREVIOUS / "opponents.rs") == proto["opponent_sha256"], "opponent source changed")
    return dict(schedules=schedules,models=models,opponent_sha256=proto["opponent_sha256"],
                judge_sha256=old.sha(EXE),source_sha256={f:old.sha(HERE/f) for f in files},
                registered_git="7d7a4c2",exclusion_sha256=old.sha(DATA / "exclusions.json"),
                bucket_sha256=models["shared"]["bucket_hashes"],size=proto["sample"])


def play(phase):
    proto = old.read(HERE / "protocol.json")
    if phase == "confirm":
        receipt = old.read(FROZEN)
        old.check(bind() == receipt["binding"], "frozen configuration does not match")
    stage = DATA / f"{phase}-runs"
    stage.mkdir(exist_ok=False)
    n = proto["sample"][phase]
    clocks = time.monotonic()
    live = []
    logs = []
    peak = 0
    floor_ram, floor_disk = 1 << 63, 1 << 63

    def sample():
        nonlocal peak, floor_disk, floor_ram
        floor_disk = min(floor_disk, shutil.disk_usage(DATA).free)
        floor_ram = min(floor_ram, psutil.virtual_memory().available)
        old.check(floor_ram >= 4*2**30 and floor_disk >= 50*2**30, "RAM or disk safety floor reached")
        rss = 0
        for p in live:
            try:
                rss += psutil.Process(p.pid).memory_info().rss
            except psutil.NoSuchProcess:
                pass
        peak = max(peak, rss)

    try:
        sample()
        for seed in proto["seeds"]:
            folder = stage / f"seed-{seed}"
            folder.mkdir()
            log = (folder / "stderr.log").open("xb")
            logs.append(log)
            live.append(subprocess.Popen([EXE, SPECS/f"early-{seed}.json", SPECS/f"late-{seed}.json",
                                         DATA/f"{phase}.json",str(n),str(seed),"4",folder,
                                         str(proto["sample"]["audit_clusters"])], stderr=log))
        while any(p.poll() is None for p in live):
            sample()
            old.check(all(p.poll() in (0, None) for p in live), "native judge failed")
            time.sleep(.2)
        old.check(all(p.wait() == 0 for p in live), "native judge failed")
    finally:
        for p in live:
            if p.poll() is None:
                p.kill()
                p.wait()
        for log in logs:
            log.close()
    metrics = dict(clusters=n,complete_hands_per_arm=72*n,native_elapsed_seconds=time.monotonic()-clocks,
                   peak_sampled_native_rss_bytes=peak,minimum_available_ram_bytes=floor_ram,
                   minimum_free_disk_bytes=floor_disk,schedule_sha256=old.sha(DATA/f"{phase}.json"),
                   exe_sha256=old.sha(EXE))
    old.publish(stage/"run.json", metrics)
    print(metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("dev","seal","confirm"))
    mode = p.parse_args().phase
    if mode == "seal":
        old.check(not FROZEN.exists() and not (DATA/"confirm-runs").exists(), "already frozen or executed")
        expected = old.read(HERE/"protocol.json")["sample"]
        dev_score = old.read(DATA/"dev-score.json")
        golden = old.read(DATA/"dev-golden.json")
        replay = old.read(DATA/"dev-replay.json")
        old.check(dev_score["full_hand_pairs"] == expected["dev"]*72 and
                  golden["accepted"] and golden["compared_complete_hands"] == 4*72 and
                  replay["accepted"] and replay["audit_clusters"] == expected["audit_clusters"],
                  "incomplete development validation")
        receipts = {k:old.sha(DATA/f"{k}.json") for k in ("dev-score","dev-golden","dev-replay","dev-runner-parity")}
        old.publish(FROZEN,dict(sealed_utc=datetime.now(timezone.utc).isoformat(),binding=bind(),dev=receipts))
        print(old.sha(FROZEN))
    else:
        play(mode)
