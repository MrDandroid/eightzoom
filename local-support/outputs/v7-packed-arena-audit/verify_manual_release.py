"""Verify staged manual V7 release; never opens the GUI or starts a run."""
import hashlib,json,subprocess,sys
from pathlib import Path
old,fresh,release=(Path(p).resolve(strict=True) for p in sys.argv[1:])
def read(p): return json.loads(p.read_bytes())
def digest(p):
    with p.open("rb") as stream: return hashlib.file_digest(stream, "sha256").hexdigest()
def check(test,desc):
    if not test: raise SystemExit(desc)
a,b=(read(root/"protocol.json") for root in (old,fresh))
for plan in (a,b): del plan["frozen_utc"]
check(a==b,"Changed protocol beyond freeze timestamp")
for name in ("deck-namespace.json","v6-schedule-evidence.json",*(f"profiles/v7-{s}.json" for s in b["seeds"])):
    check(digest(old/name)==digest(fresh/name),f"Changed {name}")
m=read(fresh/"manifest.json")
check(digest(fresh/"protocol.json")==m["protocol_sha256"],"Bad protocol hash")
for name,expected in m["files"].items(): check(digest(fresh/name)==expected,f"Bad package file: {name}")
for name in ("zoom8_mccfr.exe","history_match.exe"):
    check(digest(release/name)==digest(fresh/"bin"/name),f"Binary not from release {name}")
native=json.loads(subprocess.check_output([str(fresh/"bin/zoom8_mccfr.exe"),"capabilities"],text=True))
check(native.get("v7_storage_layout")=="v7-lossless-packed","missing verified packed build identity")
check(not (fresh/"jobs").exists() and not (fresh/"runtime").exists(),"Package has run state")
print(json.dumps({"source_commit":m["source_commit"],"checked_files":len(m["files"]),"frozen_settings_match":True,"not_started":True,
"native":native["v7_storage_layout"],"old_sha256":digest(old/"bin/zoom8_mccfr.exe"),"new_sha256":digest(fresh/"bin/zoom8_mccfr.exe")},ensure_ascii=False))
