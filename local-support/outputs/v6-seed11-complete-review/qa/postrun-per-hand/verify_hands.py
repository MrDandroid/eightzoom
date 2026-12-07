"""Read only the completed runs; verify per-hand indexing and pure V6 return."""
import json
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
root = here.parent.parent
sys.path.insert(0, str(root / 'analysis'))
import postrun_qa_score as qa

nodes, nm = qa.get_nodes(root / 'holdout/data.bin')
replay, rm = qa.get_replay(root / 'replay/data.bin')
assert nm['deck_seed'] == rm['deck_seed'] and nm['clusters'] == rm['clusters']
counts = np.zeros((len(replay),5,8),dtype=np.int32)
mismatch = 0
for start in range(0,len(nodes),250_000):
    x = nodes[start:start+250_000]
    loc = (x['deck'],x['field'],x['seat'])
    mismatch += int(np.count_nonzero(replay[:,0,...,0][loc] != x['v6']))
    np.add.at(counts,loc,1)
wrong_count = int(np.count_nonzero(counts!=replay[:,0,...,6]))
raw = {k:qa.sha(root/k/'data.bin') for k in ['holdout','replay']}
assert raw['holdout'] == nm['data_sha256'] and raw['replay'] == rm['data_sha256']
lock = qa.jread(root/'locked-before-independent-history-test.json')
sha = qa.sha(root/'analysis/score.py')
assert sha == lock['analysis/score.py']
assert mismatch == wrong_count == 0
original = qa.jread(root/'results/results.json')
repeat = qa.jread(here/'results.json')
assert original == repeat
summary = dict(clusters=len(replay), rotations_and_sources_per_cluster=40, full_hands=int(counts.size),
               hands_with_one_or_more_eligible_nodes=int(np.count_nonzero(counts)),
               complete_hands_with_zero_nodes=int(np.count_nonzero(counts==0)),
               eligible_node_records=len(nodes), pure_payoff_mismatches_in_ticks=mismatch,
               per_hand_opportunity_count_mismatches=wrong_count,
               raw_sha256=raw, original_scorer_sha256=sha,
               postrun_scorer_sha256=qa.sha(root/'analysis/postrun_qa_score.py'),
               all_postrun_estimates_match_original=True)
report = here/'hand-check.json'
if report.exists():
    assert qa.jread(report) == summary
else:
    qa.dump(report,summary)
print(json.dumps(summary))
