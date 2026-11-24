"""Portable read-only recheck from published bytes; creates no large files."""
import gzip
import hashlib
import json
from pathlib import Path
from .analyze import independent_trace
from .orchestrate import recompute_histogram

def main():
    root=Path('experiments/sharingan-large-v2');manifest=json.loads((root/'artifact-manifest.json').read_bytes())
    blobs={}
    for entry in manifest['raw_entries']:
        path=Path(entry['published'].replace('\\','/'));packed=path.read_bytes()
        assert hashlib.sha256(packed).hexdigest()==entry['gzip_sha256']
        raw=gzip.decompress(packed);assert len(raw)==entry['source_bytes']
        assert hashlib.sha256(raw).hexdigest()==entry['source_sha256'];blobs[entry['source_relative']]=raw
    p=json.loads(blobs['repair1/dense-plan.json']);d=json.loads(blobs['repair1/dense-pilot.stdout.log'])
    expected,checksum=independent_trace(p['groups'],p['seed'],65536)
    for stage in d['stages']:
        for name in ['query_end_to_end','compact','positioned']:recompute_histogram(stage[name])
    for i,s in enumerate(d['stages'][:2]):
        assert blobs[f'repair1/pilot-trace.pass{i}.bitmap']==expected
        assert s['checksum']==checksum and s['unique_groups']==65536 and not s['full_traversal']
    summary_bytes=(root/'result.json').read_bytes();assert summary_bytes==blobs['result.json']
    result=json.loads(summary_bytes)
    assert result['verdict']=='INCONCLUSIVE' and not result['full_weight_download_gate_passed']
    assert result['actual_proven_probability_page_bytes']==268435456 and result['cleanup_complete']
    print(json.dumps({'lossless_artifacts_verified':len(blobs),'sampled_trace_and_histograms_verified':True,
       'probability_page_coverage_bytes':268435456,'exceeds_32GiB_verified':False,'verdict':'INCONCLUSIVE'}))
if __name__=='__main__':main()
