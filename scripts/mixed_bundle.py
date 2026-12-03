"""Build or independently verify a relocatable Windows x64 mixed-stack training bundle."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TRAINER = "zoom8_mccfr.exe"
JUDGE = "mixed_holdout_judge.exe"
FORMAT = "eightzoom-windows-mixed-release-v1"
PROFILE = "zoom8-mixed-depth-v1"
PROFILES = {"v1":PROFILE, "v2":"zoom8-mixed-depth-v2"}
MANIFEST = "manifest.json"
BUCKET_HASHES = {
    "meta.txt":"b02778c686aa6f4a779e1be2768eb95b625b38a7dfad5e140ffd22007ed9d904",
    "flop.u16":"c595615942571a78d8ea47b078248bf189b0fc7ed33113c0ef3cccf4ecc455c8",
    "turn.u16":"d1e2acdd7cad583dea18bab67bcf32e71b971f5bf0484eef2e71550f7a6a22a8",
    "river.u16":"9e7228a9116f666cdcb3eaa5f887246a3547f5425871211dade9dca7ae7d6e21",
}
STATIC = {
    "tool/mixed_run.py":"verification/zoom8_selfplay/mixed_run.py",
    "tool/cpu_workers.py":"verification/zoom8_selfplay/cpu_workers.py",
    "tool/mixed_bundle.py":"scripts/mixed_bundle.py",
    "licenses/project-MIT.txt":"LICENSE",
    "licenses/sharingan-APACHE-2.0.txt":"experiments/generated/sharingan-runtime-v1/upstream/LICENSE",
    "licenses/sharingan-NOTICE.txt":"experiments/generated/sharingan-runtime-v1/upstream/NOTICE",
}

README = r"""# eightzoom 混合筹码自我对弈 · Windows x64

八人桌，每席独立 50–300BB，1/2/4 固定 UTG 活 straddle，无 ante，抽水 5% 封顶 10BB，翻前结束免抽水。1BB 为 2 Chip，最小刻度为 0.005BB。

此版本在 Windows x64 上使用 CPU 和系统内存。训练不需要 GPU。运行管理脚本需要 Python 3.11 及以上版本和 psutil。只读的文件校验脚本仅使用 Python 标准库。开始前请在 Windows PowerShell 中切换到本文件所在的解压目录。

```powershell
python -B tool/mixed_bundle.py verify . --profile SELECTED_PROFILE
python -c "import psutil; print(psutil.__version__)"
$run = Join-Path (Split-Path -Parent (Get-Location).Path) 'mixed-seed-11'
python -B tool/mixed_run.py preflight --run $run
python -B tool/mixed_run.py train SELECTED_TRAIN_FLAGS--run $run --seed 11 --planned 8192 --target 2048 --threads 0
python -B tool/mixed_run.py train SELECTED_TRAIN_FLAGS--run $run --seed 11 --planned 8192 --target 8192 --threads 0
$policy = Join-Path (Split-Path -Parent (Get-Location).Path) 'mixed-policy-8192'
python -B tool/mixed_run.py export --run $run --output $policy
```

第一条 train 命令从头训练到示例中间目标，第二条在同一目录从完整检查点恢复。8192 是这个示例的固定计划迭代数。正式实验按预先冻结的计划和资源预算执行。将训练数据和策略导出到包目录之外，并为每次新实验选择新目录。搬迁已有运行时请将完整运行目录连同配置、检查点、平均策略累计和历史文件一起复制。

可在收件电脑先比对 ZIP 的 SHA256 与发送者提供的摘要，再解压到有读权限的新目录。已有本工具脚本时，也可直接执行 `python mixed_bundle.py verify bundle.zip --sha256 已知摘要`。运行目录的依赖由 `python -B tool/mixed_run.py --help` 说明。公开桶表为每街 200 桶，使用来源已冻结的四个桶表文件。SHARINGAN 作者和来源说明见 licenses。
"""


def require(ok,message):
    if not ok:
        raise ValueError(message)


def sha_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def summarize(source,destination=None):
    digest=hashlib.sha256()
    size=0
    while chunk:=source.read(1<<20):
        size+=len(chunk)
        digest.update(chunk)
        if destination is not None:destination.write(chunk)
    return {"bytes":size,"sha256":digest.hexdigest()}


def required_names(judge):
    names = {*STATIC,"README.md","bin/"+TRAINER,*("buckets/"+k for k in BUCKET_HASHES)}
    if judge:names.add("bin/"+JUDGE)
    return names


def check_meta(meta, profile=None):
    require(meta["format"]==FORMAT and meta["platform"]=="Windows-x86_64" and meta["profile"] in PROFILES.values(),
            "unexpected format, platform or rules profile")
    if profile is not None:
        require(profile in PROFILES and meta["profile"]==PROFILES[profile], "bundle profile differs from request")
    # V1 predates native capability lists and named exactly one supported profile.
    supported=meta.get("trainer_profiles", [PROFILE])
    check_supported(supported, meta["profile"])
    require(type(meta["native_judge"]) is bool and set(meta["files"])==required_names(meta["native_judge"]),
            "unexpected or missing manifest entries")
    for name,desc in meta["files"].items():
        require(type(desc["bytes"]) is int and desc["bytes"]>0 and re.fullmatch(r"[0-9a-f]{64}",desc["sha256"]),
                f"invalid manifest digest or size: {name}")
    for name,digest in BUCKET_HASHES.items():
        require(meta["files"]["buckets/"+name]["sha256"]==digest, f"incorrect frozen bucket {name}")


def verify(path,expected_sha=None,profile=None):
    path=Path(path)
    if path.is_dir():
        require(expected_sha is None,"archive digest requires a ZIP file")
        paths=list(path.rglob("*"))
        require(not any(p.is_symlink() or (hasattr(p,"is_junction") and p.is_junction()) for p in paths),
                "unexpected link in extracted bundle")
        files={p.relative_to(path).as_posix() for p in paths if p.is_file()}
        require((path/MANIFEST).is_file() and (path/MANIFEST).stat().st_size<=128*1024,"bad manifest size")
        meta=json.loads((path/MANIFEST).read_bytes())
        check_meta(meta,profile)
        require(files==set(meta["files"])|{MANIFEST},"unexpected or missing extracted file")
        for name,desc in meta["files"].items():
            with (path/name).open("rb") as src:
                require(summarize(src)==desc,f"size or digest differs: {name}")
        return {"files":len(files)-1,"platform":meta["platform"],"profile":meta["profile"]}
    digest=sha_file(path)
    require(expected_sha is None or expected_sha.lower()==digest,"archive digest differs")
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        require(len(names)==len(set(names)) and names.count(MANIFEST)==1,"unexpected duplicate or absent manifest")
        require(z.getinfo(MANIFEST).file_size<=128*1024,"bad manifest size")
        meta=json.loads(z.read(MANIFEST))
        check_meta(meta,profile)
        require(set(names)==set(meta["files"])|{MANIFEST},"unexpected or missing ZIP entry")
        for entry in z.infolist():
            require(not stat.S_ISLNK(entry.external_attr>>16) and not(entry.flag_bits&1) and not entry.is_dir(),
                    f"unexpected ZIP entry type: {entry.filename}")
            if entry.filename==MANIFEST:continue
            desc=meta["files"][entry.filename]
            require(entry.file_size==desc["bytes"],f"wrong size: {entry.filename}")
            with z.open(entry) as src:
                require(summarize(src)==desc,f"wrong digest: {entry.filename}")
    return {"files":len(names)-1,"platform":meta["platform"],"profile":meta["profile"],
            "bytes":path.stat().st_size,"sha256":digest}


def check_pe(path):
    with Path(path).open("rb") as f:
        head=f.read(64)
        require(len(head)==64 and head[:2]==b"MZ",f"invalid Windows executable: {path.name}")
        f.seek(struct.unpack_from("<I",head,60)[0])
        require(f.read(6)==b"PE\0\0\x64\x86",f"expected Windows x64 executable: {path.name}")


def check_supported(formats, selected):
    require(isinstance(formats,list) and all(isinstance(item,str) for item in formats)
            and len(formats)==len(set(formats)) and selected in formats,
            "trainer does not identify the selected mixed-depth profile")


def mixed_capabilities(trainer,selected):
    reply=subprocess.run([str(trainer.resolve()),"capabilities"],capture_output=True,check=True,timeout=30)
    caps=json.loads(reply.stdout)
    formats=caps.get("mixed_depth_formats", [caps.get("mixed_depth_format")])
    check_supported(formats,selected)
    return formats


def build(trainer,judge,buckets,output,root=ROOT,profile="v1"):
    trainer,buckets,output=map(Path,(trainer,buckets,output))
    if output.exists():raise FileExistsError(output)
    require(output.parent.is_dir(),"output directory must already exist")
    check_pe(trainer)
    require(profile in PROFILES, "unknown profile")
    formats=mixed_capabilities(trainer,PROFILES[profile])
    files={name:root/rel for name,rel in STATIC.items()}
    files["bin/"+TRAINER]=trainer
    for k in BUCKET_HASHES:files["buckets/"+k]=buckets/k
    if judge is not None:
        judge=Path(judge)
        check_pe(judge)
        files["bin/"+JUDGE]=judge
    # The original V1 manager defaults to its sole profile and has no --profile switch.
    train_flags="--profile v2 " if profile=="v2" else ""
    readme=README.replace("SELECTED_PROFILE",profile).replace("SELECTED_TRAIN_FLAGS",train_flags)
    if judge is not None:
        readme+=r"""

包内有独立评估程序 `bin/mixed_holdout_judge.exe`。它使用实验单独冻结的配置、牌序拆分和策略导出文件。复现时请使用源码仓库的 `experiments/zoom8-mixed-holdout-SELECTED_PROFILE/` 实验入口。准备好该实验的 FREEZE.json、dev.json、confirm.json 及绑定的策略和 .export.json 后，可执行以下原生命令。输出应指向尚未存在的文件。

```powershell
.\bin\mixed_holdout_judge.exe exclusions ..\evaluation\FREEZE.json ..\evaluation\exclusions.json
.\bin\mixed_holdout_judge.exe eval ..\evaluation\FREEZE.json dev 128 uniform ..\evaluation\uniform-dev.jsonl
```
""".replace("SELECTED_PROFILE",profile)
    payload=readme.encode("utf8")
    meta=dict(format=FORMAT,platform="Windows-x86_64",profile=PROFILES[profile],
              trainer_profiles=formats,native_judge=judge is not None,files={})
    fd,temp=tempfile.mkstemp(prefix=".mixed-bundle-",suffix=".zip",dir=output.parent)
    os.close(fd)
    staged=Path(temp)
    try:
        with zipfile.ZipFile(staged,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for name in sorted({*files,"README.md"}):
                with (io.BytesIO(payload) if name=="README.md" else files[name].open("rb")) as src, z.open(name,"w") as dst:
                    meta["files"][name]=summarize(src,dst)
            check_meta(meta,profile)
            z.writestr(MANIFEST,json.dumps(meta,indent=2,sort_keys=True)+"\n")
        result=verify(staged,profile=profile)
        # Publish exclusively. Neither path may replace another caller's completed package.
        if os.name=="nt":staged.rename(output)
        else:os.link(staged,output)
        return result
    finally:
        staged.unlink(missing_ok=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    make=sub.add_parser("build")
    make.add_argument("--profile",choices=PROFILES,default="v1")
    for k in ("trainer","judge","buckets","output"):make.add_argument("--"+k,type=Path,required=k!="judge")
    check=sub.add_parser("verify")
    check.add_argument("path",type=Path)
    check.add_argument("--sha256")
    check.add_argument("--profile",choices=PROFILES,help="require this experimental representation")
    args=p.parse_args()
    value=(build(args.trainer,args.judge,args.buckets,args.output,profile=args.profile)
           if args.cmd=="build" else verify(args.path,args.sha256,profile=args.profile))
    print(json.dumps(value))
