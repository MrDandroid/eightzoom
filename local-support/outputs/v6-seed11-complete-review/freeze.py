"""Freeze the scope and independent deals for the user-requested seed-11-only review."""
import json,sys,hashlib
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
outputs=root.parent
camp=outputs/'v6-150m-to-300m-local-validation'
hist=outputs/'v6-300m-public-history-call-fold'
prior=outputs/'v6-seed11-150m-300m-development-readout'
sys.path.insert(0,str(hist/'qa'))
from check_namespaces import mix

def load(path):return json.loads(path.read_bytes())
def save(path,obj):
    with path.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

new={'learning':[7139150273906614120,131072],'fixture':[2179630330152974042,256],
     'history_development':[5624602913070843581,262144],'history_holdout':[8452110346805117652,131072]}
old=load(prior/'readout-plan.json')['seperately_reserved_streams_checked']
old['single_seed_preview']=[3605166711286950412,32768]
z=np.sort(np.concatenate([mix(np.uint64(s)^mix(np.arange(n,dtype=np.uint64))) for s,n in new.values()]))
assert (z[1:]!=z[:-1]).all()
for s,n in old.values(): assert not np.intersect1d(z,mix(np.uint64(s)^mix(np.arange(n,dtype=np.uint64)))).size
histplan=load(hist/'protocol.json')
plan={'utc':datetime.now(timezone.utc).isoformat(),'origin':sha(camp/'protocol.json'),'history_origin':sha(hist/'protocol.json'),
      'hero_seed':11,'opponent_policy_iterations':150000000,'hero_iterations':[150000000,300000000],
      'other_candidate_runs_used':False,'new_streams':new,'prior_streams_excluded':old,
      'unique_new_deals':int(z.size),'overlap_with_prior':0,
      'learning':'Single readout at original n; no combining with preview, no extension. B-A whole, B-H joint positive, both point>=3 BB/100 and lower95>0. Pooled tail original conditions applied descriptively to seed11. Cannot decide seed replication.',
      'comparison':'Use the original native evaluator and scorer, substitute 150M models only in the unused late slots of 22/33. Report only hero seed 11.',
      'history':'Run now at user request independently of learning result. Original postflop call-fold experiment with hero 11 only; two other immutable 150M lineups plus 3 synthetic sources. No changes to current training or original blind. Cannot adjudicate the mandatory multi-seed replication criterion.',
      **{k:histplan[k] for k in ('treatment','intervention','evidence','resource')},
      'replay':'Compare parent-only vs exact history with same support, plus untouched V6. Independent heldout complete games, distinct from the learning comparison. Four equally weighted opponent families. Report per-family and order-only evidence separately. No further samples.',
      'decision':'Use the preexisting signs, tail and whole-game criteria. A single training seed can justify only testing replication when all measurable checks pass. Never evidence by itself for server rental or changing production training.'}
save(root/'protocol.json',plan)
inputs=load(prior/'input.json')
save(root/'history-input.json',{'models':[inputs['models'][i] for i in (1,2,4)],
      'config':inputs['config'],'buckets':inputs['buckets'],'study_protocol_sha256':sha(root/'protocol.json')})
learning=root/'learning'
learning.mkdir()
src=(prior/'preview.py').read_text(encoding='utf-8-sig')
src=src.replace('parent = here.parent/', 'parent = here.parent.parent/').replace('history = here.parent/','history = here.parent.parent/')
src=src.replace('32768,3605166711286950412','131072,7139150273906614120').replace('single_seed11_development_readout','seed11_independent_once_n131072')
(learning/'run.py').write_text(src,encoding='utf-8')
print('Study checksum',sha(root/'protocol.json'),'independent deal keys',len(z))
