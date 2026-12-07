"""Apply the frozen resource, transfer and risk gates, after all six runs."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_bytes())
resources = read(base/'resource_comparison.json')
results = read(base/'offgrid-results.json')
assert results['clusters'] == 65536 and results['all']['hands_per_arm'] == 65536*8*3*3
for s in (11,22,33):
    expected=read(base/'independent'/f'independent-{s}.json')
    for arm in 'AB':
        key=arm+str(s)
        assert results['coverage'][key]['model_sha256'] == resources['samples'][key]['policy_hash']
        audit=resources['samples'][key]['actual_deals']
        assert audit == next(v for v in expected.values() if isinstance(v,dict) and set(v)==set(audit))
by_depth=results['by_hero_BB']
by_field=results['by_field']
out = {
    'frozen_protocol_sha256':hashlib.sha256((base/'protocol.json').read_bytes()).hexdigest(),
    'baseline_source':'58f88e4e76a7596cc1966302f109ab08e03e7207',
    'experiment_source':'a6c2e1ef640afc7add5136c5b72980882598eac0',
    'gates':{
        'resources':resources['meaningful_resource_saving'],
        'mean_net_noninferior':results['all']['net_BB100']['paired_CI95'][0] > -3,
        'lower_decile_noninferior':results['all']['cvar10_BB_per_hand']['paired_CI95'][0] > -.5,
        'no_reliably_material_subgroup_decline': all(x['net_BB100']['paired_CI95'][1] >= -3 for x in [*by_depth.values(),*by_field.values()])},
    'lookup_coverage':{},'by_seed_resources':{},'overall_full_hand':results['all'],
}
for arm in 'AB':
    groups = [results['coverage'][arm+str(seed)]['overall'] for seed in (11,22,33)]
    counts = {k:sum(g[k] for g in groups) for k in ('positive','empty','missing')}
    counts['positive_fraction'] = counts['positive']/sum(counts.values())
    out['lookup_coverage'][arm] = counts
for index,seed in enumerate((11,22,33)):
    out['by_seed_resources'][seed] = {
        k: [resources['metrics'][k][arm][index] for arm in 'AB']
        for k in ('rows','cells','peak_rss_bytes','peak_commit_bytes')}
out['recommend_switch_in_this_pilot'] = all(out['gates'].values())
(base/'decision.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
