import subprocess,tempfile,json
from pathlib import Path
src=Path(__file__).resolve().parent
def c(s):return '23456789TJQKA'.index(s[0])*4+'cdhs'.index(s[1])
with tempfile.TemporaryDirectory() as d:
 exe=Path(d)/'sets';subprocess.run(['g++','-std=c++17','-O3',str(src/'set_stress.cpp'),'-o',str(exe)],check=True)
 rows=[]
 for p in ['protocol.json','holdout/protocol.json']:
  for id,h,b in json.loads((src/p).read_text())['families']:
   if 'draw' not in id and 'nut_flush' not in id:continue
   rows.append(' '.join([id,*map(str,map(c,(h+' '+b).split()))]))
 s=subprocess.check_output([exe],input='\n'.join(rows)+'\n',text=True)
 (src/'set-stress.csv').write_text('family,call_minus_fold_6BB,call_minus_fold_18BB,joint_outcomes,wins,ties\n'+s)
 print(s)
