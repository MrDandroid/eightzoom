"""Match a completed final evaluation to the frozen controls and decision criteria."""
from pathlib import Path
import json
from score import digest
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
p=root.parent/'protocol.json'; protocol=read(p)
assert digest(p)=='16f32095b7375d44e57061805259c7daa5677638392627f4860ed9e369192d0b'
r=read(root.parent/'current-runner/final/run.json')
x=read(root/'final.json'); boot=read(root/'validate-final.json')
assert p.is_file() and x['sha256']==r['data_sha256']==boot['ledger_sha256']
assert protocol['clusters']==r['clusters']==x['deals']==boot['n']==131072
assert protocol['hands']==r['hands'] and protocol['deck_seed']==r['deck_seed'] and r['after_rake'] and r['bb_ticks']==200
for item in r['input']['models']:
    assert protocol['models'][str(item['seed'])][f"{item['stage']//1000000}M"]==item['sha256']
assert len(r['input']['models'])==6
g=x['groups']
def delta(k,t):return g[k][t]['late_minus_early']
s=[f'seed_{i}' for i in [11,22,33]]
net=lambda k:delta(k,'net_bb100')
tail=lambda k:delta(k,'tail_bb_per_hand')
gates={
    'qa_legality_settlement':r['illegal_moves']==0 and r['settlement_errors']==0,
    'pooled_net_at_least_3_and_95lower_positive':net('pooled')['point']>=3 and net('pooled')['ci95'][0]>0,
    'all_three_seed_net_point_positive':all(net(k)['point']>0 for k in s),
    'all_late_opponents_net_lower_positive':net('opponents_late')['ci95'][0]>0,
    'pooled_tail_lower_above_minus_two_and_not_reliably_adverse':tail('pooled')['ci95'][0]>-2 and tail('pooled')['ci95'][1]>=0,
    'all_seeds_net_and_tail_reliably_positive_stricter_than_no_adverse':all(net(k)['ci95'][0]>0 and tail(k)['ci95'][0]>0 for k in s)}
allnine=all(net(f'{k}_opponents_{o}')['ci95'][0]>0 and tail(f'{k}_opponents_{o}')['ci95'][0]>0 for o in ['early','mixed','late'] for k in s)
decision={'gates':gates,'all_per_seed_strict_net_and_tail_pass':gates['all_seeds_net_and_tail_reliably_positive_stricter_than_no_adverse'],'all_nine_cross_seed_stage_pairs_strict_pass':allnine,'passes_numeric_and_engineering_gates':all(gates.values()),'evidence':'n=131072 novel deals and fixed foreign training seeds. Passing numeric/engineering gate supports a bounded further study, not indefinite continuation, hardware readiness or human-profit claim.'}
(root/'decision.json').write_text(json.dumps(decision,indent=2),'utf8')
print(decision)

