"""Read-only deployed controller probe and two isolated malformed-archive restorations."""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parent
lab=root.parent
import uuid
root=root/('run-'+uuid.uuid4().hex);root.mkdir()
release=Path(r'E:\eightzoom\outputs\v7-disk-live-seed11')
sys.dont_write_bytecode=True
sys.path.insert(0,str(release/'code'))
import controller

def sha(f):
    with f.open('rb') as h:
        d=hashlib.sha256()
        for b in iter(lambda:h.read(1024*1024), b''): d.update(b)
        return d.hexdigest()

native=Path(json.loads((lab/'restore-10001-process.json').read_bytes())['args'][0]); expected_controller=(release/'code'/'controller.py').resolve(); assert Path(controller.__file__).resolve()==expected_controller
campaign=controller.Campaign(release)
source=campaign.durable()
assert (source['seed'],source['iteration'])==(11,2571670)
mirror=root/'ui-probe';run=mirror/'run'; run.mkdir(parents=True)
shutil.copyfile(release/'protocol-ui.json',mirror/'protocol-ui.json')
first,second=lab/'archive-8000',lab/'archive-10001'
for a in [first,second]:
 out=run/a.name;out.mkdir()
 for f in a.iterdir(): os.link(f,out/f.name)
matched=[]
for f in run.glob('checkpoint-*/complete.json'):matched.append(f.name)
try: controller.Campaign(mirror).durable()
except ValueError as exc: rejected=str(exc)
else: raise AssertionError('archive-only accepted')
assert not matched and '完整存档' in rejected
cp=release/'run'/f"checkpoint-{source['iteration']}"; out=run/cp.name;out.mkdir()
for f in cp.iterdir():os.link(f,out/f.name)
found=controller.Campaign(mirror).durable();assert found==source
# Once discovery is done, remove only the four disposable links to the formal large model.
for f in cp.iterdir():
 link=out/f.name
 assert link.parent==out and link.resolve()==link and os.path.samefile(link,f) and link.stat().st_nlink>=2
 link.unlink()
out.rmdir()
base=lab/'preserved/checkpoint-7999'; payload='snapshot-payload.delta'
orig_sha=sha(second/payload)
def reject(label, chain, why):
    dest=root/(label+'-unpublished'); assert not dest.exists(); before=set(root.iterdir())
    cmd=[str(native),'average-archive-restore',str(base),str(dest),*map(str,chain)]
    p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace',timeout=90)
    msg=p.stdout;unpublished=not dest.exists() and before==set(root.iterdir())
    (root/(label+'.log')).write_text(msg,encoding='utf8')
    assert p.returncode!=0 and unpublished and why.lower() in msg.lower(),(label,p.returncode,msg)
    return dict(command=cmd,exit_code=p.returncode,reason=why,no_destination_or_staging_published=unpublished)
missing=reject('missing-parent',[second],'wrong archive parent')
corrupt=root/'tampered-copied-delta';shutil.copytree(second,corrupt);cf=corrupt/payload
assert not os.path.samefile(cf,second/payload) and cf.stat().st_nlink==1
with cf.open('r+b') as h:
    mid=cf.stat().st_size//2;h.seek(mid);b=h.read(1);h.seek(mid);h.write(bytes([b[0]^0x40]))
assert sha(cf)!=orig_sha and sha(second/payload)==orig_sha
bad=reject('damaged-snapshot',[first,corrupt],'archive file hash mismatch')
result=dict(deployed_controller=str(expected_controller),controller_sha256=sha(expected_controller),python=sys.executable,checked='Campaign.durable only; no GUI launch or training',deployed_control_iteration=source['iteration'],copied_protocol_matches=(sha(release/'protocol-ui.json')==sha(mirror/'protocol-ui.json')),archive_only_generations=[8000,10001],archive_only_native_matches=matched,archive_only_error=rejected,same_probe_with_native_checkpoint_iteration=found['iteration'],missing_parent=missing,corrupt_snapshot=bad,tampered_copy_sha256=sha(cf),original_payload_sha256=orig_sha,verified_source_unchanged=sha(second/payload)==orig_sha)
report_path=lab/'window-discovery-result.json'
if report_path.exists():report_path=root/'window-discovery-result.json'
with report_path.open('x',encoding='utf8') as h:json.dump(result,h,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=True))