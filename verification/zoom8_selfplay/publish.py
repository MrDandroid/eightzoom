"""Archive only the original three-seed 1M development campaign, without model copies.

python -m verification.zoom8_selfplay.publish create ROOT DEST
python -m verification.zoom8_selfplay.publish verify DEST
DEST must not exist. Gzip has mtime=0; compressed streams are split at 16 MiB.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import zipfile

CHUNK = 1024*1024
SHARD = 16*1024*1024
PREFIX = "development-2048-v1"
TRAIN_RUNTIME = "393b2b0edfeb0465bc1e30c0b4ef6a456da41b745ea3f9901f3d1d2eb06a9c71"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest_stream(stream):
    digest = hashlib.sha256()
    size = 0
    while block := stream.read(CHUNK):
        digest.update(block)
        size += len(block)
    return digest.hexdigest(),size


def sha(path):
    with Path(path).open("rb") as stream:
        return digest_stream(stream)[0]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")


class Shards:
    def __init__(self, directory, name, limit=SHARD):
        self.directory,self.name,self.limit = directory,name,limit
        self.directory.mkdir(parents=True,exist_ok=True)
        self.paths = []
        self.stream = None
        self.size = self.total = 0

    def write(self, block):
        length = len(block)
        while block:
            if self.stream is None:
                path = self.directory/f"{self.name}.gz.part-{len(self.paths):04d}"
                self.paths.append(path)
                self.stream = path.open("xb")
                self.size = 0
            count = min(len(block),self.limit-self.size)
            self.stream.write(block[:count])
            block = block[count:]
            self.size += count
            self.total += count
            if self.size == self.limit:
                self.stream.close()
                self.stream = None
        return length

    def flush(self):
        if self.stream:
            self.stream.flush()

    def close(self):
        if self.stream:
            self.stream.close()
            self.stream = None


class PartsReader(io.RawIOBase):
    def __init__(self, paths):
        super().__init__()
        self.paths = iter(paths)
        self.stream = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.stream is None:
                path = next(self.paths,None)
                if path is None:
                    return 0
                self.stream = path.open("rb")
            count = self.stream.readinto(buffer)
            if count:
                return count
            self.stream.close()
            self.stream = None

    def close(self):
        if self.stream:
            self.stream.close()
        super().close()


def unpack_digest(paths):
    with PartsReader(paths) as raw, io.BufferedReader(raw) as combined:
        with gzip.GzipFile(fileobj=combined,mode="rb") as stream:
            return digest_stream(stream)


def pack_jsonl(source, destination, limit=SHARD):
    before = source.stat()
    shards = Shards(destination/"data",source.name,limit)
    original = hashlib.sha256()
    size = 0
    try:
        with source.open("rb") as stream, gzip.GzipFile(filename="",fileobj=shards,mode="wb",mtime=0,compresslevel=6) as compressed:
            while block := stream.read(CHUNK):
                original.update(block)
                compressed.write(block)
                size += len(block)
    finally:
        shards.close()
    after = source.stat()
    require((before.st_size,before.st_mtime_ns) == (after.st_size,after.st_mtime_ns), "input changed during compression")
    expected = original.hexdigest()
    require(unpack_digest(shards.paths) == (expected,size), "gzip roundtrip mismatch")
    return {"source":str(source),"source_sha256":expected,"source_bytes":size,
            "compression":"single gzip stream, mtime=0, compresslevel=6; concatenate parts in listed order",
            "parts":[p.relative_to(destination).as_posix() for p in shards.paths],
            "compressed_bytes":shards.total,"roundtrip_verified":True}


def zip_sources(paths, destination):
    """(source, archive-relative name) entries, streamed and verified individually."""
    members = []
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for source,name in sorted(paths,key=lambda pair:pair[1]):
            before = source.stat()
            info = zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            digest = hashlib.sha256()
            size = 0
            with source.open("rb") as stream,archive.open(info,"w",force_zip64=True) as target:
                while block := stream.read(CHUNK):
                    target.write(block)
                    digest.update(block)
                    size += len(block)
            after = source.stat()
            require((before.st_size,before.st_mtime_ns) == (after.st_size,after.st_mtime_ns), f"archive input changed: {source}")
            members.append({"source":str(source),"member":name,"source_sha256":digest.hexdigest(),"source_bytes":size})
    with zipfile.ZipFile(destination) as archive:
        for member in members:
            with archive.open(member["member"]) as stream:
                require(digest_stream(stream) == (member["source_sha256"],member["source_bytes"]), "zip roundtrip mismatch")
    return {"archive":destination.name,"members":members,"roundtrip_verified":True}


def model_ledger(path):
    protocol = None
    integrity = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["type"] == "protocol":
                require(protocol is None,"duplicate native protocol")
                protocol = row
            elif row["type"] == "model_integrity":
                require(row["arm"] not in integrity,"duplicate model integrity")
                integrity[row["arm"]] = row
    hashes = protocol["model_sha256"]
    require(len(protocol["models"]) == 18 and set(protocol["models"]) == set(hashes) == set(integrity), "18 bound exports required")
    for arm,digest in hashes.items():
        require(integrity[arm]["sha256"] == digest and integrity[arm]["unchanged_after_evaluation"] is True,"invalid model hash binding")
    return {"scope":"SHA from frozen native protocol plus unchanged-after-evaluation integrity records; model files not read or copied at publish time",
            "exports":[{"path":arm,"sha256":digest,"evaluation_integrity":integrity[arm]} for arm,digest in hashes.items()]}


def checkpoint_inventory(root):
    records = []
    for seed in (11,22,33):
        for path in sorted((root/f"seed-{seed}").glob("checkpoint-*/complete.json")):
            require(re.fullmatch(r"checkpoint-\d+",path.parent.name),"unexpected checkpoint path")
            records.append({"source":str(path),"metadata_source_sha256":sha(path),"complete":read(path)})
    require(len(records) == 300,"expected original 100 committed checkpoints per seed")
    return {"hash_scope":"checkpoint_sha256 and snapshot_sha256 are values recorded when saved, not a fresh publish-time rehash of raw GB checkpoint/snapshot files. Metadata complete.json bytes themselves are freshly hashed.",
            "raw_models_location":str(root),"models_copied":False,"checkpoints":records}


def evidence(root):
    cross = read(root/f"{PREFIX}-cross-reviewed.json")
    native = read(root/f"{PREFIX}-native-results.json")
    gain = next(r for r in cross["early_late"] if r["left"] == "equal_seed_mixture:average-1000000")
    gap = cross["native_minus_teacher"]["equal_seed_mixture:average-1000000"]
    rates = []
    for arm,summary in native["raw_summaries"].items():
        if not arm.endswith("average-1000000.bin"):
            continue
        groups = native["policy_provenance"][arm]["groups"]
        counts = [collections_counts(groups,s) for s in range(4)]
        rates.append({"arm":arm,"postflop":[{"street":name,"queries":summary["hero_decisions_by_street"][s],
            "key_shape_hits":summary["matched_by_street"][s],"key_shape_hit_rate":summary["matched_by_street"][s]/summary["hero_decisions_by_street"][s],
            "average_blueprint_queries":counts[s].get("AVERAGE_BLUEPRINT",0),
            "average_blueprint_rate":counts[s].get("AVERAGE_BLUEPRINT",0)/counts[s]["queries"]}
            for s,name in enumerate(("preflop","flop","turn","river")) if s]})
    require(len(rates)==3,"missing original 1M average arm diagnostics")
    return {"selfplay_learning":"SUPPORTED_DEVELOPMENT","replacement":"FAIL_DEVELOPMENT_GATES",
        "reserved_final_deck_seed":9080199,"reserved_final_deck_used":False,"human_strength_claim":False,
        "phase":"original_three_seed_1M_development_only","joint_deal_clusters":2048,"development_deck_seed":6060707,
        "average_1M_minus_50k":gain["overall"],"average_1M_minus_teacher":gap["overall"],
        "cvar10_bb":{"average_1M":cross["policies"]["equal_seed_mixture:average-1000000"]["tails"]["lower10_cvar_bb"],
                     "teacher":cross["policies"]["teacher"]["tails"]["lower10_cvar_bb"]},
        "postflop_operational_hit_rates":rates,
        "coverage_scope":"Operational visits depend on each evaluated policy's trajectory. These are not coverage on a common state probe and not a causal explanation of returns.",
        "legacy_resource_metrics":"Older Python-launcher CPU/RSS samples may cover only the launcher, undercount descendants and miss short-lived processes. Treat these legacy samples as limited observations; native training counters and checkpoint metadata remain the valid training-progress evidence. Even improved process-tree RSS may double-count shared pages and sampled CPU is not exact accounting.",
        "ci_scope":"Paired complete-deck clusters shared across fields, positions and training seeds; seed mixtures mean random equal-weight policy selection per Hero hand. Nominal development intervals have no sequential/multiplicity correction.",
        "reproduction":"Decompress listed gzip parts and rerun archived scoring scripts against the original JSONL. Models and bucket tables remain on local E:; their frozen hashes are recorded, not redistributed. Runtime/build environments and source-at-build correspondence are not fully reconstructable."}


def collections_counts(groups, street):
    total = {}
    for row in groups:
        if row["street"] == street:
            for key,value in row["counts"].items():
                total[key] = total.get(key,0)+value
    return total


def create(root, destination, workspace):
    require(not destination.exists(),f"refusing to overwrite existing archive: {destination}")
    names = [f"{PREFIX}-{suffix}" for suffix in ("native.jsonl","teacher.jsonl","native-results.json","teacher-results.json","cross-reviewed.json","freeze.json","completed.json")]
    names += ["training-completed-inventory.json","campaign-freeze.json","campaign-completed.json","root-average-diagnostic.json",
              "development-learning-curves.png","development-learning-curves.csv"]
    names += [f"seed-{seed}-{suffix}.json" for seed in (11,22,33) for suffix in ("config","progress","end")]
    require(all((root/name).is_file() for name in names),"missing required original-stage input")
    completed = read(root/f"{PREFIX}-completed.json")
    require(completed["reserved_final_deck_used"] is False and completed["deck_seed"] == 6060707,"unexpected stage/deck provenance")
    report = evidence(root)
    inventory = checkpoint_inventory(root)
    print("validating 18 native protocol/integrity bindings",flush=True)
    exports = model_ledger(root/f"{PREFIX}-native.jsonl")
    logs = workspace/"experiments/generated/zoom8-selfplay-v1"
    log_files = sorted(p for p in logs.iterdir() if p.is_file())
    require(log_files and not any("density" in p.name for p in log_files),"old LOGS contains a new-stage file; explicit separation required")
    for path in log_files:
        if path.name.endswith(".result.json"):
            require("finished_utc" in read(path),f"unfinished log result: {path}")
    destination.mkdir(parents=True)
    write(destination/"REPORT.json",report)
    write(destination/"checkpoint-inventory.json",inventory)
    write(destination/"export-ledger.json",exports)
    packages = []
    for name in names:
        if name.endswith(".jsonl"):
            print(f"compressing and verifying {name}",flush=True)
            packages.append(pack_jsonl(root/name,destination))
        else:
            target = destination/"metadata"/name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(root/name,target)
    sidecars = [(path,f"seed-{seed}/{path.name}") for seed in (11,22,33)
                for path in sorted((root/f"seed-{seed}").glob("average-*.bin.export.json"))]
    sidecars += [(root/f"seed-{seed}/config.json",f"seed-{seed}/config.json") for seed in (11,22,33)]
    sidecar_package = zip_sources(sidecars,destination/"model-metadata.zip")
    log_package = zip_sources([(path,path.name) for path in log_files],destination/"logs.zip")
    sources = ["LICENSE","candidate/LICENSE","learning/zoom8_mccfr/UPSTREAM-LICENSE","learning/zoom8_mccfr/UPSTREAM-NOTICE",
               "learning/zoom8_mccfr/upstream-trainer.patch","verification/zoom8_selfplay/__init__.py"]
    sources += [f"verification/zoom8_selfplay/{name}.py" for name in ("publish","score","score_teacher","score_cross_teacher","plot","inventory","root_probe","dependencies","jobs","test_publish","test_score_teacher","test_score_cross_teacher")]
    sources += ["verification/zoom8_selfplay/dependencies.json"]
    source_package = zip_sources([(workspace/name,name) for name in sources],destination/"publish-time-scorers-notices.zip")
    runtime_files = []
    for path in sorted((root/"binaries").iterdir()):
        require(path.is_file() and path.stat().st_size < 16*1024*1024,"unexpected frozen runtime input")
        digest = sha(path)
        require(digest in path.name,"frozen runtime filename/hash mismatch")
        target = destination/"frozen-runtimes"/path.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path,target)
        runtime_files.append({"path":str(path),"sha256":digest})
    results = [(path.name,read(path)) for path in log_files if path.name.endswith(".result.json")]
    lineage = {"training_runtime_sha256":TRAIN_RUNTIME,
        "original_campaign_freeze_executable_sha256":read(root/"campaign-freeze.json")["executable_sha256"],
        "scope":"Campaign freeze, actual training runtime, later export/evaluation runtimes are separate evidence; no binary/source equivalence is inferred.",
        "runtime_hashes_by_completed_job":[{"log":name,"sha256":r.get("executable_sha256"),"command":r["command"]} for name,r in results],
        "frozen_small_binaries_copied":runtime_files,
        "publish_time_source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=workspace,text=True).strip(),
        "publish_time_worktree_status":subprocess.check_output(["git","status","--porcelain"],cwd=workspace,text=True),
        "source_scope":"Scoring/notices snapshot is publish-time only. Commit/status do not identify source used to build historical executables. Active density training source, models and results were not traversed or copied."}
    write(destination/"runtime-lineage.json",lineage)
    files = [{"path":path.relative_to(destination).as_posix(),"bytes":path.stat().st_size,"sha256":sha(path)}
             for path in sorted(destination.rglob("*")) if path.is_file()]
    manifest = {"format":"zoom8-original-selfplay-archive-v1","selfplay_learning":report["selfplay_learning"],"replacement":report["replacement"],
        "reserved_final_deck_used":False,"created_utc":datetime.now(timezone.utc).isoformat(),"python":platform.python_version(),
        "original_root":str(root),"files":files,"gzip_streams":packages,
        "zip_packages":[sidecar_package,log_package,source_package],
        "metadata_sources":[{"path":str(root/name),"sha256":sha(root/name),"archive":"metadata/"+name} for name in names if not name.endswith(".jsonl")],
        "no_original_data_deleted":True,"large_models_copied":False}
    write(destination/"manifest.json",manifest)
    write(destination/"ARCHIVE-COMPLETE.json",{"format":manifest["format"],"manifest_sha256":sha(destination/"manifest.json"),
        "payload_files":len(files),"payload_bytes":sum(row["bytes"] for row in files),"checks":"streamed source hashes, gzip/zip decompressed hashes, per-payload hashes"})
    return verify(destination)


def verify(destination):
    complete = read(destination/"ARCHIVE-COMPLETE.json")
    require(sha(destination/"manifest.json") == complete["manifest_sha256"],"manifest hash mismatch")
    manifest = read(destination/"manifest.json")
    def safe(relative):
        path = (destination/relative).resolve()
        require(path.is_relative_to(destination.resolve()),"archive member escapes destination")
        return path
    for row in manifest["files"]:
        path = safe(row["path"])
        require(path.stat().st_size == row["bytes"] and sha(path) == row["sha256"],f"payload mismatch: {path}")
    for row in manifest["metadata_sources"]:
        require(sha(safe(row["archive"])) == row["sha256"],"copied metadata/source hash mismatch")
    for package in manifest["gzip_streams"]:
        require(unpack_digest([safe(path) for path in package["parts"]]) == (package["source_sha256"],package["source_bytes"]),"decompressed source hash mismatch")
    for package in manifest["zip_packages"]:
        with zipfile.ZipFile(safe(package["archive"])) as archive:
            for member in package["members"]:
                with archive.open(member["member"]) as stream:
                    require(digest_stream(stream) == (member["source_sha256"],member["source_bytes"]),"zip source hash mismatch")
    return {"archive":str(destination),"verified":True,"payload_files":len(manifest["files"]),
            "archive_total_bytes":sum(path.stat().st_size for path in destination.rglob("*") if path.is_file()),
            "jsonl_original_bytes":sum(p["source_bytes"] for p in manifest["gzip_streams"]),
            "jsonl_compressed_bytes":sum(p["compressed_bytes"] for p in manifest["gzip_streams"]),
            "export_hash_bindings":18,"checkpoint_metadata_records":300}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    make = sub.add_parser("create")
    make.add_argument("root",type=Path)
    make.add_argument("destination",type=Path)
    check = sub.add_parser("verify")
    check.add_argument("destination",type=Path)
    args = parser.parse_args()
    if args.command == "create":
        result = create(args.root,args.destination,Path(__file__).resolve().parents[2])
    else:
        result = verify(args.destination)
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    main()
