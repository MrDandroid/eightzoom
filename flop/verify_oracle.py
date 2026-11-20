"""Cross-check the fast seven-card scorer against exhaustive best-five on 4,000 deals."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import random, subprocess, tempfile
here=Path(__file__).resolve().parent
def rank5(cards):
    n=Counter(c//4 for c in cards); r=sorted(n,reverse=True)
    g=sorted(n,key=lambda e:(n[e],e),reverse=True); mult=sorted(n.values(),reverse=True)
    straight=3 if r==[12,3,2,1,0] else r[0] if len(r)==5 and r[0]-r[4]==4 else None
    flush=len({c%4 for c in cards})==1
    if straight is not None and flush:return (8,straight)
    if mult[0]==4:return (7,*g)
    if mult[:2]==[3,2]:return (6,*g)
    if flush:return (5,*r)
    if straight is not None:return (4,straight)
    return ((3 if mult[0]==3 else 2 if mult[:2]==[2,2] else 1 if mult[0]==2 else 0),*g)
def best(cards):
    ranks=max(map(rank5,combinations(cards,5)))
    x=ranks[0];k=ranks[1:]+(-1,)*(6-len(ranks))
    for v in k:x=x*16+v+1
    return x
with tempfile.TemporaryDirectory() as d:
    d=Path(d);code=d/'query.cpp'
    code.write_text('#define main audit_main\n#include "oracle.cpp"\n#undef main\nint main(){Cards c;while(cin>>c[0]){for(int i=1;i<7;i++)cin>>c[i];cout<<showdown(c)<<"\\n";}}\n')
    subprocess.run(['g++','-O2','-std=c++17','-I',str(here),str(code),'-o',str(d/'q')],check=True)
    rng=random.Random(78399); rows=[rng.sample(range(52),7) for _ in range(4000)]
    vals=map(int,subprocess.check_output([d/'q'],input='\n'.join(' '.join(map(str,x)) for x in rows),text=True).splitlines())
    assert all(best(r)==v for r,v in zip(rows,vals,strict=True))
print('4000/4000 random seven-card hands match exhaustive best-of-21 five-card reference.')
