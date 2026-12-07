from pathlib import Path
import shutil
here=Path(__file__).resolve().parent
old=here.parents[1]/'v6-postflop-overlap-actions'/'driver'
(here/'Cargo.toml').write_text((old/'Cargo.toml').read_text().replace('name = "street_trace"','name = "flop_continuations"'),'utf8')
shutil.copyfile(old/'Cargo.lock',here/'Cargo.lock')
src=(old/'src/main.rs').read_text('utf8')
prefix=src.split('type Error = Box')[0]
(here/'src/main.rs').write_text('#![allow(dead_code,unused_imports)]\n'+prefix+'\ninclude!("conditional.rs");\n','utf8')

