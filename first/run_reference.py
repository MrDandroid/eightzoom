"""Run frozen release's independent scripts as one-step interventional controls."""
import argparse, collections, csv, itertools, json, math, os, shutil, statistics, subprocess, tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,required=True,help='path to unpacked frozen Rust project')
    ap.add_argument('--cargo',default='cargo')
    ap.add_argument('--followup',action='store_true')
    ap.add_argument('--out',type=Path,default=HERE)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    name='followup' if args.followup else 'reference'
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)
        src=dest/'src'; src.mkdir()
        for module in ('cards','engine','eval'):
            shutil.copy(args.source/'src'/f'{module}.rs',src)
        shutil.copy(args.source/'Cargo.lock',dest)
        with (dest/'Cargo.toml').open('w') as f:
            f.write((args.source/'Cargo.toml').read_text()+'\n[[bin]]\nname="preflop-reference"\npath="src/main.rs"\n')
        shutil.copy(HERE/'reference_main.rs',src/'main.rs')
        opponents=(args.source/'src'/'zoom8bench.rs').read_text()
        a=opponents.index('#[derive(Clone, Copy, Debug, PartialEq, Eq)]\nenum Style')
        b=opponents.index('#[derive(Clone, Copy, Default)]\nstruct Counts',a)
        (src/'frozen_opponents.rs').write_text(opponents[a:b])
        with (args.out/(name+'_samples.csv')).open('w') as f:
            subprocess.run([args.cargo,'run','--release','--locked','--bin','preflop-reference','--',*(['--followup'] if args.followup else [])],stdout=f,cwd=dest,check=True)
    groups=collections.defaultdict(list)
    with (args.out/(name+'_samples.csv')).open() as f:
        for row in csv.DictReader(f):groups[(row.get('hand','JTs'),int(row.get('depth',100)),int(row['seat']),int(row['pool']))].append(row)
    output=[]
    actions=['fold','limp','raise4','raise5']
    for (hand,depth,seat,pool),rows in groups.items():
        assert len(rows)==(4096 if args.followup else 2048)
        means={a:statistics.mean(float(r[a]) for r in rows) for a in actions}
        paired={}
        for a,b in itertools.combinations(actions,2):
            if args.followup and (a,b)!=('fold','raise5'): continue
            delta=[float(r[a])-float(r[b]) for r in rows]
            mean=statistics.mean(delta)
            half=(2.50 if args.followup else 3.2)*statistics.stdev(delta)/math.sqrt(len(delta))
            paired[f'{a}-{b}']=[mean,mean-half,mean+half]
        output.append(dict(hand=hand,depth=depth,seat=seat,pool=pool,n=len(rows),attempts=int(rows[-1]['attempt']),mean=means,paired=paired))
    assert len(output)==(4 if args.followup else 6)
    (args.out/(name+'.json')).write_text(json.dumps(output,indent=2)+'\n')

if __name__=='__main__': main()
