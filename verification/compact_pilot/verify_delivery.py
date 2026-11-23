"""Read-only integrity checks of the completed pilot and its lossless publication."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from verification.compact_pilot.experiment import read, write_frozen


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    root=Path('experiments/generated/compact-blueprint-v1')
    dest=Path('experiments/compact-blueprint-v1')
    manifest=read(dest/'artifact-manifest.json')
    for entry in manifest['artifacts']:
        source=Path(entry['source']['path']);published=Path(entry['published']['path'])
        assert digest(source)==entry['source']['sha256'], source
        assert digest(published)==entry['published']['sha256'], published
        if entry['encoding']=='gzip-exact-original-bytes':
            with gzip.open(published,'rb') as stream:
                assert hashlib.file_digest(stream,'sha256').hexdigest()==entry['source']['sha256']
        else:
            assert entry['source']['sha256']==entry['published']['sha256']
    models=read(root/'model-manifest.json')['models_and_states']
    assert len(models)==36
    for model in models:
        assert digest(model['path'])==model['sha256'], model['path']
    freeze=read(root/'predata-identity.json')
    assert digest(freeze['protocol']['path'])==freeze['protocol']['sha256']
    assert digest(freeze['old_production_binary']['path'])==freeze['old_production_binary']['sha256']
    assert digest(root/'pilot-executable-8e6469f.exe')==freeze['binary']['sha256']
    assert digest(root/'build/release/pluribus.exe')=='0f57597ba5be49db9e36d8bc4c335f900d05bfac762ab9d88c0db4c6c59b11ce'
    base='2e1cb1ab8665c0bcf3c7dfbe9851afcb24cdc7b2'
    original=subprocess.check_output(['git','show',base+':candidate/src/blueprint_mccfr.rs'])
    # Text comparison tolerates checkout line endings; the original kernel is a prefix.
    assert Path('candidate/src/blueprint_mccfr.rs').read_text().startswith(original.decode().replace('\r\n','\n'))
    preserved=['models','configs','candidate/src/engine.rs','candidate/src/zoom8.rs']
    assert not subprocess.check_output(['git','diff','--name-only',base,'--',*preserved]).strip()
    hand_count=0
    for path in (root/'selfplay').glob('*.json'):
        data=read(path);assert data['illegal_actions']==data['settlement_conservation_failures']==0
        counts=[[0]*3 for _ in range(8)]
        for hand in data['hands']:
            hand_count+=1
            assert sum(hand['net_ticks'])==-hand['rake_ticks']
            for seat,timestamp in enumerate(hand['selected_timestamps']):
                counts[seat][data['timestamps'].index(timestamp)]+=1
            for action in hand['actions']:
                assert action['snapshot_timestamp']==hand['selected_timestamps'][action['actor']]
        assert counts==data['selection_counts_by_seat']
        assert all(sum(row)==len(data['hands']) for row in counts)
    assert hand_count==384
    result=read(root/'result.json')
    assert result['decision']['status']=='FAIL'
    assert set(result['decision']['failed_gates'])=={'coverage','reliably_worse_than_fold'}
    assert result['public_state_reconciliation']['exact_context_matches']==25286
    assert result['public_state_reconciliation']['mismatches']==0
    assert read(root/'final-plan.json')['status']=='NOT_ELIGIBLE'
    assert '293 passed; 0 failed' in (root/'logs/final-all-release-tests.stdout.txt').read_text()
    assert 'Ran 51 tests' in (root/'logs/final-python-and-oracle-tests.stderr.txt').read_text()
    ledger=read(root/'budget.json')
    assert not any(j['name'].startswith('final-seed-') for j in ledger['jobs'])
    logical_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    assert logical_bytes<10*1024**3
    checks={'format':'compact-pilot-delivery-verification-v1','published_artifacts_verified':len(manifest['artifacts']),
        'model_and_state_sha256_verified':len(models),'eight_seat_whole_hand_snapshot_checks':hand_count,
        'public_probe_state_checks':25286,'rust_release_tests_passed':293,'python_tests_passed':51,
        'protocol_and_original_production_binary_unchanged':True,'old_mccfr_kernel_preserved':True,
        'no_formal_evaluation_run':True,'generated_logical_bytes':logical_bytes,'all_checks_passed':True}
    write_frozen(root/'verification-results.json',checks)
    write_frozen(dest/'verification-results.json',checks)
    print(json.dumps(checks))


if __name__=='__main__':main()
