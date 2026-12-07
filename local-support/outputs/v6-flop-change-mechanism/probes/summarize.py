"""Weight probabilities by actual common-hit decision visits. Earnings are per all dealt hands."""
from pathlib import Path
import csv,json
root=Path(__file__).resolve().parent
allblocks={}
for block in ('replay','holdout'):
    seeds=[]
    for seed in (11,22,33):
        d=json.loads((root/block/f'seed-{seed}-summary.json').read_bytes())
        rows=list(csv.DictReader((root/block/f'seed-{seed}.tsv').open(encoding='utf8'),delimiter='\t'))
        assert d['visits']==sum(int(r['visits']) for r in rows)
        large=[r for r in rows if float(r['pcheck100'])-float(r['pcheck7'])>=.25]
        seeds.append(dict(seed=seed,eligible_free_flop_visits=d['visits'],keys=len(rows),pcheck7=d['mean_policy'][0][0],pcheck100=d['mean_policy'][1][0],
                          prob_vectors_check_bet_jam=d['mean_policy'],visits_with_higher_new_check=d['with_higher_new_check'],
                          visits_with_lower_new_check=d['with_lower_new_check'],visits_with_same_check=d['with_unchanged_check'],
                          bet_check=d['action_counts'][1][0],check_bet=d['action_counts'][0][1],bet_check_bb100=d['delta_bb100'][1][0],
                          check_bet_bb100=d['delta_bb100'][0][1],sampled_bet_check_with_check_increase_25pp_or_more=sum(int(r['bet_check']) for r in large),
                          large_check_increase_bet_check_bb100=sum(int(r['bet_check_delta_ticks']) for r in large)*.5/d['hands'],
                          deals=d['clusters'],hands=d['hands'],price_scheme=d['price']))
    allblocks[block]=seeds
out=dict(definition='All jointly positive, non-forced free flop decisions visited by the late policy; both frozen policies queried using same observed state. Ordinary bet excludes jams. Branches at each switched decision share the same continuation. Legacy price replay versus full-street corrected held-out sample.',blocks=allblocks)
(root/'common-flop-summary.json').write_text(json.dumps(out,indent=2),encoding='utf8')
