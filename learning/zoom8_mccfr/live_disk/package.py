"""Stage the manual disk window without starting any training."""
import argparse
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUTPUTS = Path("E:/eightzoom/outputs")
SOURCE = OUTPUTS/"v7-capacity-seed11-local-v1/jobs/v7-11/run-100000000/checkpoint-760237"
DEFAULT_ROOT = OUTPUTS/"v7-disk-live-seed11"
BUCKETS = Path("E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台/buckets")
PYTHONW = OUTPUTS/"eightzoom-neural-runtime/Scripts/pythonw.exe"


def stage(root):
    root = root.resolve()
    if not (SOURCE/"complete.json").is_file() or not (BUCKETS/"meta.txt").is_file() or not PYTHONW.is_file():
        raise FileNotFoundError("缺少本地 V7 存档、桶表或窗口解释器。")
    (root/"code").mkdir(exist_ok=True,parents=True)
    (root/"runtime").mkdir(exist_ok=True)
    (root/"bin").mkdir(exist_ok=True)
    assets = {"controller.py":HERE/"controller.py","window.py":HERE/"window.py",
              "windows_jobs.py":REPO/"verification/sharingan_large/guard.py",
              "windows_metrics.py":REPO/"experiments/v7-disk-storage/windows_metrics.py",
              "console_shared.py":HERE.parent/"equal_compute/window.py"}
    for dest, src in assets.items():
        shutil.copy2(src,root/"code"/dest)
    (root/"protocol-ui.json").write_text(json.dumps(dict(
        source_checkpoint=str(SOURCE),buckets=str(BUCKETS),style_root=str(REPO)),
        ensure_ascii=False,indent=2),encoding="utf8")
    cmd = '@echo off\r\nstart "" "'+str(PYTHONW)+'" -E -s -B -X utf8 "%~dp0code\\window.py" --root "%~dp0."\r\n'
    (root/"打开训练窗口.cmd").write_bytes(cmd.encode("ascii"))
    print(root/"打开训练窗口.cmd")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=DEFAULT_ROOT)
    stage(cli.parse_args().root)
