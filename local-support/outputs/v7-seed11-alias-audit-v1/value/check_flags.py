import json, mmap, struct
from pathlib import Path
data_dir=Path(__file__).parent
report=json.loads((data_dir/'river_pairs_full.json').read_text(encoding='utf-8-sig'))
path=Path(report['checkpoint']).parent/'v7-street-stats.bin'
groups={label: witness['real_offsets'] for label,witness in [('same_payoffs',report['results'][1]['both_hit_example']),('different_price',report['nearby_depths']['largest_two_sided_margin_example'])]}
with path.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
    magic,iteration,epoch,baseline,rows,used,*counts=struct.unpack_from('<8s21Q',data)
    assert magic==b'V7STAT01' and iteration==760237 and baseline==0
    pages=[]
    pos=176
    words=(used+31)//32
    for start in range(0, words, 1024):
        flag=data[pos]
        assert flag in (0,1)
        pos+=1
        pages.append(pos if flag else None)
        pos+=flag*min(1024,words-start)*8
    assert pos==len(data)
    def flags(offset):
        word,bit=divmod(offset,32)
        page,index=divmod(word,1024)
        p=pages[page]
        bits=(struct.unpack_from('<Q',data,p+index*8)[0]>>(bit*2))&3 if p else 0
        return dict(offset=offset,repeat=bool(bits&1),updated=bool(bits&2))
    print(json.dumps({k:[flags(x) for x in xs] for k,xs in groups.items()},indent=2))
