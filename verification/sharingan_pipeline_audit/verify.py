"""Hash verification of immutable original models and delivered audit evidence; no training."""
import json
from pathlib import Path
from .inventory import sha
from .run import PUBLISH

def main():
    freeze=json.loads((PUBLISH/'input-freeze.json').read_text());inputs=freeze['files']
    for r in inputs:
        p=Path(r['path']);assert p.stat().st_size==r['bytes']and sha(p)==r['sha256'],p
    artifacts=json.loads((PUBLISH/'SHA256.json').read_text())
    for r in artifacts:
        p=PUBLISH/r['path'];assert p.stat().st_size==r['bytes']and sha(p)==r['sha256'],p
    inv=json.loads((PUBLISH/'checkpoint-inventory.json').read_text());assert len(inv['checkpoints'])==21
    assert sum(x['average_export_error_infosets']for x in inv['checkpoints'])==0
    proof=json.loads((PUBLISH/'replay-proof.json').read_text());assert proof['exact_same_original_bytes']and proof['all_logged_returns_match_original_and_actions_match_replay_history']
    local=json.loads((PUBLISH/'local-raw-files.json').read_text());raw=next(x for x in local['files']if Path(x['path']).name=='decisions.jsonl.gz');assert sha(raw['path'])==raw['sha256']
    sources=json.loads((PUBLISH/'source-evidence.json').read_text())
    for r in sources['files']:assert sha(r['local_path'])==r['sha256']
    for r in sources['previous_harness']:assert sha(r['path'])==r['sha256']
    for r in json.loads((PUBLISH/'audit-source-sha256.json').read_text()):assert sha(r['path'])==r['sha256']
    print(json.dumps(dict(success=True,original_files_unchanged=len(inputs),published_artifacts=len(artifacts),checkpoints=21,full_export_records=sum(x['infosets']for x in inv['checkpoints']),historical_hands=proof['full_hands'],replayed_hero_decisions=proof['logged_hero_decisions'],raw_decision_log_verified=True,new_training=0)))

if __name__=='__main__':main()
