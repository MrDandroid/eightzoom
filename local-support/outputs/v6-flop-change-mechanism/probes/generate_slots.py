from pathlib import Path
from shutil import copyfile
here=Path(__file__).resolve().parent
slots=here/'slots';(slots/'src').mkdir(exist_ok=True,parents=True)
for f in ['Cargo.toml','Cargo.lock']:
    (slots/f).write_text((here/f).read_text(encoding="utf8").replace('name = "key_probe"','name = "slot_probe"'),encoding="utf8")
copyfile(here/'src/price.rs',slots/'src/price.rs')
code=(here/'src/main.rs').read_text(encoding="utf8")
def replace(a,b):
    global code
    assert code.count(a)==1
    code=code.replace(a,b)
replace('agree_pure_early:u64, multi:u64,','agree_pure_early:u64, multi:u64, count_by_slot:[u64;8], ticks_by_slot:[i64;8],')
replace('sums.delta[a][b]+=after.net-before.net;', '''sums.delta[a][b]+=after.net-before.net;
        if a==1 && b==0 {
            sums.count_by_slot[sel.lc]+=1;
            sums.ticks_by_slot[sel.lc]+=after.net-before.net;
        }''')
replace('"multi":r.multi', '"multi":r.multi,"count_by_slot":r.count_by_slot,"ticks_by_slot":r.ticks_by_slot')
(slots/'src/main.rs').write_text(code,encoding="utf8")
