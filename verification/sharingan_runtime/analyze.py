"""Independent fixture generation and native-output reconciliation."""
import argparse
import json
from pathlib import Path
import struct
from .fixture import infoset_key,write_policy,PolicyReference

ROOT=Path('experiments/generated/sharingan-runtime-v1')
DATA=Path('E:/eightzoom-runtime-compat-v1')
def read(path):return json.loads(Path(path).read_bytes())
def save(path,value):Path(path).write_bytes((json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode())
def weights(n,key):
    w=[((key>>(8*(i%8)))&255)+1 for i in range(n)];total=sum(w)
    q=[255*v//total for v in w];rem=[255*v%total for v in w]
    for i in sorted(range(n),key=lambda i:(-rem[i],i))[:255-sum(q)]:q[i]+=1
    return bytes(q)
def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def bits(x):return struct.unpack('<I',struct.pack('<f',x))[0]

def fixture():
    contexts=read(ROOT/'logs/upstream-small-contexts.stdout.txt')['contexts'];entries={}
    for row in contexts:
        key=infoset_key(row['history'],row['bucket']);assert key==row['key']
        q=weights(len(row['actions']),key)
        if key in entries:assert q==entries[key]
        entries[key]=q
    result=write_policy(DATA/'legal-contexts.plcp',list(entries.items()))
    save(ROOT/'small-fixture.json',{'contexts':len(contexts),'unique_entries':len(entries),'layout':result,'synthetic_probabilities':True,'trained_model':False})
    # Independent byte decoder preflight before any upstream unsafe reader touches the data.
    with PolicyReference(DATA/'legal-contexts.plcp') as reference:
        for key,q in entries.items():assert reference.lookup_key(key)==list(q)
    with PolicyReference(DATA/'stress-1g.plcp') as reference:
        for i in [0,1,31,32,63,64,65,(1<<26)//2,(1<<26)-1]:assert reference.lookup_key(i<<38)==[51,76,128]
    print(json.dumps({'fixture':'ready','contexts':len(contexts),'entries':len(entries)}))

def verify():
    output=read(ROOT/'logs/native-small-query.stdout.txt');original=read(ROOT/'logs/upstream-small-contexts.stdout.txt')
    assert len(output['contexts'])==len(original['contexts'])==96
    seen=set();max_error=0;normalization=0;streets={}
    with PolicyReference(DATA/'legal-contexts.plcp') as reference:
        for row,old in zip(output['contexts'],original['contexts']):
            for k,v in old.items():assert row[k]==v,(k,row,old)
            key=infoset_key(row['history'],row['bucket']);assert key==row['key'];seen.add(row['index'])
            if row['street']==0:
                hi,lo=sorted([c//4 for c in row['hole']],reverse=True)
                bucket=hi if hi==lo else (13 if row['hole'][0]%4==row['hole'][1]%4 else 91)+hi*(hi-1)//2+lo
            else:bucket=row['bucket_index']%200
            assert bucket==row['bucket']
            q=reference.lookup_key(key);assert q==row['raw_q'] and row['probs_found']
            expected=[bits(f32(v*f32(1/255))) for v in q]
            assert expected==row['f32_bits'],(expected,row['f32_bits'])
            assert not row['mismatch_probs_found'] and row['mismatch_probs_unchanged']
            assert len(q)==len(row['actions']);assert all(x>=0 for x in row['probs'])
            normalization=max(normalization,abs(row['norm']-1));assert normalization<1e-6
            for p,v in zip(row['probs'],q):max_error=max(max_error,abs(p-v/255))
            streets[str(row['street'])]=streets.get(str(row['street']),0)+1
    absent=output['absent_check'];assert not absent['probs_found'] and absent['out_unchanged'] and absent['find'] is None
    report={'contexts_verified':96,'street_counts':streets,'distinct_entries_queried':len(seen),
        'entry_63_64_65_crossings_present':all(i in seen for i in [63,64,65]),'exact_f32_bits_match_independent_decoder':True,
        'legal_menu_lengths_match':True,'bucket_file_rule_and_preflop_classes_match':True,'missing_and_mismatched_outputs_unchanged':True,
        'maximum_probability_vs_exact_rational_error':max_error,'maximum_normalization_error':normalization,
        'windows_vs_wsl_output_equivalence':'NOT_MEASURED; WSL not installed','synthetic_only':True}
    save(ROOT/'query-verification.json',report);print(json.dumps(report))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['fixture','verify']);args=parser.parse_args()
    {'fixture':fixture,'verify':verify}[args.operation]()
