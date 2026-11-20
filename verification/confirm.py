"""Additional product regressions. Resolve PROBE and MODEL through arguments."""
import csv,itertools,json,random,subprocess,sys
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'river'))
import river_audit as river
probe=str(Path(sys.argv[1]).resolve());model=str(Path(sys.argv[2]).resolve())
def ask(nodes,on):
 raw=subprocess.run([probe,model]+(['--exact-river-guard'] if on else []),input=''.join(json.dumps(q)+'\n' for q in nodes),capture_output=True,check=True,text=True)
 results=[json.loads(line) for line in raw.stdout.splitlines()]
 assert len(results)==len(nodes) and not any('error' in a for a in results),results[:1]
 return results
randomizer=random.Random(203881700)
nodes=[]; expected=[]
for i in range(100):
 cards=randomizer.sample(list(river.DECK),7);depth=randomizer.choice([50,71,180,300]); row={'depth':depth,'pre':2,'flop':0,'turn':randomizer.choice([0,5,8,15]),'hero_seat':randomizer.choice([2,3]),'case':str(i),'hole':' '.join(cards[:2]),'board':' '.join(cards[2:])}
 nodes.append(river.query(row));expected.append(river.exact(row,False)['exact_for_all_ranges'])
# BB folds after SB completes. BB's 1BB dead plus 2x50BB after call, less 5BB
# gives 96BB, split 48BB. Following a checkdown Hero's actual cost is precisely 48BB.
node=dict(id="zero-delta",hero=3,stacks_bb=[50]*8,hole=["2h","3c"],board=["As","Ks","Qs","Js","Ts"],actions=["fold"]*5+["call","fold","check"]+["check"]*4+[48])
nodes.append(node);expected.append(None)
# Folded CO has put an odd number of chips into the pot; after a 4.005BB open,
# BB flat and UTG raise, compare seat order for odd-chip award on a locked chop.
for actor in [2,3]:
 a=["fold"]*3+[4.005,"fold","fold","call",8.01,"fold","call"]+["check"]*4+([] if actor==3 else ["check"])+[41.99]
 nodes.append(dict(node,id=f'odd-chip-{actor}',actions=a,hero=actor));expected.append('call')
# Hero must still make a regular decision when an opponent can answer a raise;
# decline cases with excess uncalled chips or a third live seat.
for id,options in [('ordinary-bet',dict(actions=node['actions'][:-1]+[6])),
 ('unequal-allin',dict(stacks_bb=[100,90,100,50,100,100,100,100],actions=node['actions'][:-1]+[88])),
 ('third-live',dict(actions=['fold']*3+['call','fold','fold','call','check']+['check']*6+[48]))]:
 nodes.append(dict(node,id=id,**options));expected.append(None)
un=ask(nodes,False); guarded=ask(nodes,True)
for q,b,g,x in zip(nodes,un,guarded,expected):
 assert (g['source']=='ExactRiver')==(x is not None),(q,g,x)
 assert g['action']==(x or b['action']),(q,b,g,x)
 assert g['base_action']==b['action'] and g['details']==b['details']
print('Random river boards, 100:',dict(Counter(expected[:100])))
print('Six boundary cases passed: exact indifference, odd chips in two seats, ordinary bet, unequal all-in, third player.')
