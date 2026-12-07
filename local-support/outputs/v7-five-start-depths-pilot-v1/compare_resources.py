import hashlib
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_bytes())
protocol = read(root / 'protocol.json')
metrics = {}
samples = {}
for seed in protocol['seeds']:
    configurations = []
    decks = []
    for arm in 'AB':
        label = f'{arm}{seed}'
        parent = root / label
        config = read(parent / 'profile.json')
        meta = read(parent / 'train/checkpoint-115200/complete.json')
        measured = read(root / 'measurements' / (label + '.json'))
        exported = read(parent / 'average.bin.export.json')
        assert measured['returncode'] == 0 and not measured['stop_reason']
        assert meta['snapshot_count'] > 0 and exported['mode'] == 'average_or_uniform'
        assert meta['config_sha256'] == hashlib.sha256((parent/'profile.json').read_bytes()).hexdigest()
        assert not meta['full'] and not meta['collisions']
        samples[label] = dict(profile_hash=meta['config_sha256'], policy_hash=exported['policy_sha256'],
                              actual_deals=meta['paired_deals_this_stage'],
                              snapshots=meta['snapshot_count'], nodes=meta['stage_nodes'],
                              traversals=meta['player_traversals'])
        decks.append(meta['paired_deals_this_stage'])
        configurations.append(config)
        values = dict(rows=meta['infosets'], cells=meta['slots'],
                      peak_rss_bytes=measured['kernel_peak_rss'],peak_commit_bytes=measured['kernel_peak_commit'],
                      training_seconds=measured['elapsed_seconds'],
                      index_bytes=round(meta['runtime_allocated_index_gb'] * 1e9),
                      arena_bytes=round(meta['runtime_allocated_arena_gb'] * 1e9),
                      last_checkpoint_bytes=(parent/'train/checkpoint-115200/blueprint.bin').stat().st_size,
                      snapshot_bytes=(parent/'train/checkpoint-115200/snapshots.sum').stat().st_size)
        values.update({street+'_rows':meta['street_stats'][street]['new_rows'] for street in ('preflop','flop','turn','river')})
        for idx,street in enumerate(('preflop','flop','turn','river')):
            visits = meta['visits_by_street'][idx]
            assert visits == meta['street_stats'][street]['new_rows'] + meta['street_stats'][street]['repeat_visits']
            values[street+'_visits'] = visits
            values[street+'_new_per_100_visits'] = 100*values[street+'_rows']/visits
        values['storage_bytes'] = values['index_bytes'] + values['arena_bytes']
        for name,value in values.items():
            metrics.setdefault(name,dict(A=[],B=[]))[arm].append(value)
    assert decks[0] == decks[1] and decks[0]['traversal_count'] == 115200*8
    a,b=configurations
    assert a.keys()==b.keys()
    assert all(a[k]==b[k] for k in a if k!='mixed_depth')
    assert a['mixed_depth']!=b['mixed_depth']
for m in metrics.values():
    a,b=m['A'],m['B']
    m.update(A_mean=mean(a), B_mean=mean(b), saved_mean=mean(a)-mean(b),
             pct_saved=100*(1-mean(b)/mean(a)), positive_pairs=sum(u>v for u,v in zip(a,b)))
out={'seeds':protocol['seeds'],'metrics':metrics,'samples':samples,
     'meaningful_resource_saving':metrics['rows']['pct_saved']>=10 and metrics['peak_rss_bytes']['pct_saved']>=5
           and all(metrics[k]['positive_pairs']>=2 for k in ('rows','peak_rss_bytes'))}
(root/'resource_comparison.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
for k in ('rows','peak_rss_bytes','storage_bytes','preflop_rows','flop_rows','turn_rows','river_rows'):
    print(k,metrics[k])
