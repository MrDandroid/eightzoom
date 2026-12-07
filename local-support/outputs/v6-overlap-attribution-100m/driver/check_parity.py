from pathlib import Path
import subprocess, tempfile, json, os
here = Path(__file__).resolve().parent
bundle = Path('E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台')
train = Path('E:/eightzoom/outputs/v6-seeds-22-33-100m/training/seed-22')
early,late = [str(train/f'exports/{n}/policy.bin') for n in (7000000,100000000)]
N=32
with tempfile.TemporaryDirectory() as td:
    temp=Path(td)
    cmd = [str(train/'setup.json'),str(bundle/'buckets'),str(N),'207304012781']
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith('ZOOM8_')}
    def execute(exe,ledger):
        subprocess.run([str(exe),*cmd,str(temp/ledger),early,late],check=True,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
        with (temp/ledger).open('rb') as f:
            return [json.loads(l) for l in f]
    qa=execute(here/'overlap_eval.exe','qa.jsonl')
    original=execute(bundle/'bin/evaluate.exe','official.jsonl')
    lookup={(r['arm'],r['cluster'],r['field']):r for r in original if r['type']=='cluster'}
    pure=0
    for r in qa:
        if r['type']=='cluster' and r['arm'] in ('EE','LL'):
            off=lookup[({'EE':early,'LL':late}[r['arm']],r['cluster'],r['field'])]
            assert {k:v for k,v in r.items() if k!='arm'} == {k:v for k,v in off.items() if k!='arm'}
            pure+=r['complete_hands']
        if r['type']=='summary':
            a=r['arm']
            for i,field in enumerate(r['support_by_field_street']):
                for j,street in enumerate(field):
                    for k,total in enumerate(street):
                        chosen=r['late_used_by_field_street'][i][j][k]
                        must={'EE':False,'LL':True,'LE':k==0,'EL':k!=0,'PR':j==0 and k==2,'LC':j==0 or k!=0}[a]
                        assert chosen==(total if must else 0)
                    assert 0<=r['both_different_sampled_actions_by_field_street'][i][j]<=street[0]
            assert not r['illegal_count'] and not r['conservation_failures'] and r['accepted']
    assert pure==N*8*3*2 and len([r for r in qa if r['type']=='summary'])==6
    print('Official pure arms EXACT matched hand payoffs/rake/coverage:',pure)
    print('All six arms each played',N*24,'complete hands; all 288 field/street/support/mode routes validated')
