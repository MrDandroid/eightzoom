"""Lossless publication of measured records; large model states stay local."""
import argparse
import gzip
import shutil
from pathlib import Path
from verification.compact_pilot.experiment import read,write_frozen,identity


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',default='experiments/generated/compact-blueprint-v1')
    parser.add_argument('--destination',default='experiments/compact-blueprint-v1');args=parser.parse_args()
    root=Path(args.root);dest=Path(args.destination);(dest/'raw').mkdir(parents=True,exist_ok=True)
    plan=read(root/'training-plan.json');entries=[]
    plain=['predata-identity.json','probe-freeze.json','training-plan.json','training-complete.json',
        'probe-description.json','probe-state-reconciliation.json','coverage-summary.json','independent-recall.json',
        'final-plan.json','model-manifest.json','result.json','training-curves.csv','learning-curves.png']
    raw=['common-probes.json','recall-audit.json','recall-probes.json','alias-audit.json','coverage-raw.json']
    raw += [f'dev/seed-{seed}.json' for seed in plan['seeds']]
    raw += [str(f.relative_to(root)).replace('\\','/') for f in (root/'selfplay').glob('*.json')]
    raw += [str(f.relative_to(root)).replace('\\','/') for f in (root/'main').rglob('report-*.json')]
    raw += [str(f.relative_to(root)).replace('\\','/') for f in root.glob('dev-*-*.json')]
    # A running publisher's stdout is still mutable. Preserve only closed job logs.
    active={j['name'] for j in read(root/'budget.json')['jobs'] if j['status']=='running'}
    raw += [str(f.relative_to(root)).replace('\\','/') for f in (root/'logs').glob('*.txt')
            if not any(f.name.startswith(name+'.') for name in active)]
    for relative in plain:
        source=root/relative
        if not source.exists():continue
        output=dest/relative
        with source.open('rb') as src,output.open('xb') as dst:shutil.copyfileobj(src,dst)
        entries.append({'source':identity(source),'published':identity(output),'encoding':'identity'})
    for relative in raw:
        source=root/relative;output=dest/'raw'/(relative.replace('/','__')+'.gz')
        with source.open('rb') as src,output.open('xb') as dst:
            with gzip.GzipFile(fileobj=dst,mode='wb',mtime=0,filename='') as compressed:
                shutil.copyfileobj(src,compressed,1024*1024)
        entries.append({'source':identity(source),'published':identity(output),'encoding':'gzip-exact-original-bytes'})
    write_frozen(dest/'artifact-manifest.json',{'format':'compact-blueprint-artifact-manifest-v1','artifacts':entries,
        'large_models':{'location':str(root/'main'),'manifest':'model-manifest.json','git_contains_large_models':False},
        'resource_ledger':'resource-ledger.json','scope':'All originals preserved; no formal blind test was run'})
    print('Published',len(entries),'measured artifacts; original models and records preserved')


if __name__=='__main__':main()
