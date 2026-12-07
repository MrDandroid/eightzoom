"""Read-only verification: released policies, static rules, deck-key nonreuse."""
from pathlib import Path
import hashlib
import json
import sys


BASE = Path(__file__).resolve().parents[1]
PREVIOUS = BASE.parent
MASK = (1 << 64) - 1


def mix(x):
    x = (x + 0x9e3779b97f4a7c15) & MASK
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & MASK
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & MASK
    return x ^ (x >> 31)


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    protocol = load(BASE / 'protocol.json')
    inputs = load(BASE / 'input.json')
    assert digest(BASE / 'input.json') == protocol['input_sha256']
    assert protocol['artifacts'] == inputs['models']
    hashes = {}
    for model in inputs['models']:
        path = Path(model['path'])
        meta = load(path.with_suffix('.bin.export.json'))
        frozen = load(path.parent / 'validated.json')
        assert model['seed'] == frozen['seed'] == meta['seed']
        assert meta['iteration'] == model['stage'] == frozen['iteration'] == 150000000
        assert model['sha256'] == digest(path) == meta['policy_sha256'] == frozen['policy_sha256']
        assert meta['mode'] == 'average_or_uniform' and frozen['snapshot_count'] == 83
        assert meta['rules'] == 'zoom8-mixed-depth-v6'
        rule = meta['mixed_depth']
        assert [rule[k] for k in ('sb_ticks', 'bb_ticks', 'live_utg_straddle_ticks', 'ante_ticks', 'min_ticks', 'max_ticks', 'rake_bps', 'rake_cap_bb','rake_preflop')] == [100,200,400,0,10000,60000,500,5,False]
        hashes[model['seed']] = model['sha256']
    assert sorted(hashes) == [11,22,33]
    assert len(set(hashes.values())) == 3
    old1 = load(PREVIOUS / 'v6-100m-to-150m-local-validation/protocol.json')['primary_evaluation']
    old2 = load(PREVIOUS / 'v6-cross-seed-strength/protocol.json')
    names = {n:(protocol[n]['deck_seed'],protocol[n]['clusters']) for n in ['smoke','development','final']}
    names.update(prev_100M_150M=(old1['deck_seed'],old1['deck_clusters']), prev_7M_100M=(old2['deck_seed'],old2['clusters'] if 'clusters' in old2 else old2['clusters_final'] if 'clusters_final' in old2 else 131072))
    keys = {n: {mix(seed ^ mix(i)) for i in range(size)} for n,(seed,size) in names.items()}
    for n,(seed,size) in names.items():
        assert len(keys[n]) == size
        for m in names:
            if m != n:
                assert keys[n].isdisjoint(keys[m]), (n,m)
    return {'models_sha256':hashes, 'reference_trials':names, 'distinct_seeds_checked':sum(map(len,keys.values())), 'intersecting_deal_rng_keys':0, 'protocol_sha256':digest(BASE/'protocol.json')}


if __name__ == '__main__':
    result = main()
    print(json.dumps(result,indent=2))
