from pathlib import Path
import json, hashlib
root=Path(__file__).resolve().parent
base=root.parent
def load(p):return json.loads(p.read_bytes())
report={}
for si,ri,one in [('qa','qa',True),('final-prefix','final',False)]:
    ref=(root/f'{si}.bin').read_bytes()
    hand=load(root/f'{si}-summary.json')
    original=base/'current-runner'/ri/'data.bin'
    with original.open('rb') as f:
        expected=f.read(len(ref))
        if one:assert not f.read(1)
    assert ref==expected and 8*hand['hands']==len(ref)
    hand.update(reference_sha256=hashlib.sha256(ref).hexdigest(),official_prefix_sha256=hashlib.sha256(expected).hexdigest(),official_size=original.stat().st_size)
    report[ri]=hand
p=load(base/'protocol.json')
for c in load(root/'model-identities.json')['models']:
    assert p['models'][str(c['seed'])][{7000000:'7M',100000000:'100M'}[c['stage']]]==c['sha256']
assert report['final']['official_size']==p['hands']*8
out=root/'independent-parity.json'; out.write_text(json.dumps(report,indent=2),'utf8')
print([(k,r['hands'],r['official_prefix_sha256']) for k,r in report.items()])

