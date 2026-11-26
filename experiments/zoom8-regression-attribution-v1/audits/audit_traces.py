"""Validate retained public-view trajectories against their raw terminal outcomes."""
import hashlib,json,math,sys
from pathlib import Path
import os
ROOT=Path(os.environ.get("ZOOM8_AUDIT_ROOT",str(Path(__file__).resolve().parent)))
ALLOWED={'hero','hero_hole','board','street','to_act','pot_ticks','price_ticks','contributed_ticks','public_witness'}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(seed):
    proof=json.loads((ROOT/f'schema-verified-{seed}.json').read_bytes())
    p=ROOT/f'trace-{seed}.jsonl';assert digest(p)==proof['trace_sha256']
    hands={};terminals={};actions=hero_actions=0
    with p.open() as f:
        protocol=json.loads(next(f));assert protocol['seed']==seed and protocol['deck_seed']==202611270429
        for line in f:
            r=json.loads(line);key=(r['arm_mask'],r['field'],r['cluster'],r['hero'])
            assert 0<=key[0]<8 and 0<=key[2]<64 and key[3]==key[2]%8
            if r['type']=='action':
                assert key not in terminals
                history=hands.setdefault(key,[]);assert r['history']==history and r['step']==len(history)+1
                menu=r['menu'];i=r['chosen_index'];assert 0<=i<len(menu) and menu[i]==r['action']
                v=r['visible'];assert set(v)==ALLOWED and v['hero']==r['hero'] and v['to_act']==r['actor']
                assert len(v['hero_hole'])==2 and len(v['board'])==[0,3,4,5][v['street']]
                cards=v['hero_hole']+v['board'];assert len(cards)==len(set(cards)) and all(0<=c<52 for c in cards)
                assert len(v['contributed_ticks'])==8 and v['pot_ticks']>=0 and v['price_ticks']>=0
                if menu[i]=='Fold':assert v['price_ticks']>0
                if r['actor']==r['hero']:
                    hero_actions+=1;d=r['policy_detail'];p=d['selected_probabilities']
                    assert len(p)==len(menu) and all(math.isfinite(z) and z>=0 for z in p) and abs(sum(p)-1)<1e-5
                    if v['street']==0:assert d['preflop_prefix']==(1000 if key[0]&1 else 500)
                    else:assert d['selected_support'] in ['Matched','Empty','Missing']
                else:assert r['policy_detail'] is None
                history.append(i);actions+=1
            elif r['type']=='terminal':
                assert key not in terminals and r['steps']==len(hands.get(key,[]));terminals[key]=(r['return_ticks'],r['rake_ticks'])
            else:raise AssertionError(r['type'])
    assert len(terminals)==8*3*64
    checked=0
    with (ROOT/f'seed-{seed}.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['type']=='cluster' and r['cluster']<64:
                hero=r['cluster']%8;key=(r['arm_mask'],r['field'],r['cluster'],hero)
                assert terminals[key]==(r['returns_ticks'][hero],r['rake_ticks'][hero]);checked+=1
    assert checked==len(terminals)
    return dict(seed=seed,action_rows=actions,hero_action_rows=hero_actions,terminal_trajectories=checked,trace_sha256=proof['trace_sha256'])
if __name__=='__main__':
    seeds=list(map(int,sys.argv[1:])) if len(sys.argv)>1 else [11,22,33]
    result=dict(passed=True,seeds=[verify(s) for s in seeds],scope='bounded public-view logging invariants and raw terminal correspondence; not a standalone proof of absence of all possible leakage')
    print(json.dumps(result,indent=2))
    if seeds==[11,22,33]:
        p=ROOT/'independent-trace-audit.json'
        if p.exists():assert json.loads(p.read_bytes())==result
        else:p.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
