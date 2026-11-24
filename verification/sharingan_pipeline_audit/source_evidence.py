"""Pin existing compiled source bytes and local source-line evidence; no network required."""
import json
from pathlib import Path
from .inventory import sha
from .run import OUT,save

def main():
    root=Path('experiments/generated/sharingan-runtime-v1/upstream')
    old=json.loads(Path('experiments/sharingan-training-v1/source-review.json').read_text())
    for row in old['compiled_training_algorithm_checks']:assert sha(root/row['file'])==row['compiled_source_sha256']
    names={
        'sharingan-1/blueprint/src/trainer.rs':['pub fn paper','fn slot','fn traverse','fn update_strategy','pub fn iteration','pub fn run','on_progress(self'],
        'sharingan-1/blueprint/src/store.rs':['pub fn infoset_key','pub fn lookup','pub fn strategy','pub fn average','pub fn add_regret','pub fn bump_avg'],
        'sharingan-1/blueprint/src/snapshot.rs':['pub fn accumulate_into','pub fn export_in_place','let covered ='],
        'sharingan-1/blueprint/src/io.rs':['pub fn save','pub fn load'],
        'sharingan-1/pluribus/src/lib.rs':['pub fn scaled_schedule'],
        'sharingan-1/pluribus/src/main.rs':['fn train','let snap_every','if t >= sched.avg_after','fn export'],
        'arena/bench/src/bp.rs':['pub trait Source','fn observe(','fn dist(','let found =','fn fallback_action','mc_equity(hole, board, opps, 400)'],
        'engine/nlhe/src/abstraction.rs':['pub struct HistKey','pub fn pushed','pub struct Shadow','pub fn sync_reason','pub fn actions','pub fn observe','pub fn real_action'],
        'engine/nlhe/src/lib.rs':['pub struct GameConfig','pub fn new(players'],
    }
    rows=[]
    for name,patterns in names.items():
        p=root/name;lines=p.read_text(encoding='utf-8').splitlines();matches=[dict(line=i+1,text=l.strip())for i,l in enumerate(lines)if any(s in l for s in patterns)]
        rows.append(dict(upstream_relative=name,local_path=str(p.resolve()),sha256=sha(p),evidence_lines=matches))
    # Frozen instrumentation also remains unchanged from the delivered source hashes.
    orig=json.loads(Path('experiments/sharingan-training-v1/runtime-source-sha256.json').read_text());checks=[]
    for x in orig:
        p=Path(x['path']);assert sha(p)==x['sha256'],p;checks.append(x)
    save(OUT/'source-evidence.json',dict(upstream_commit=old['commit'],five_original_algorithm_files_unchanged=True,
        previous_training_harness_unchanged=True,files=rows,previous_harness=checks,
        inherited_os_compatibility='Existing Windows mapping/random-read shim retained; no new changes in this audit.'))
    print(json.dumps(dict(source_files=len(rows),old_harness_files=len(checks),unchanged=True)))

if __name__=='__main__':main()
