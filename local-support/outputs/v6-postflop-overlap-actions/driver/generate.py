from pathlib import Path
out=Path(__file__).resolve().parent
src=out.parents[1]/'v6-overlap-attribution-100m/driver'
s=(src/'src/main.rs').read_text('utf8')
s=s.replace('use serde::Deserialize;', 'use serde::{Deserialize, Serialize};')
s=s[:s.index('fn run_arm(')] + (out/'trace_impl.rs').read_text('utf8') + '\n'+s[s.index('fn main() -> Result'):]
a=s.index('    for mode in Mode::ALL {')
b=s.index('    for path in &args[6..] {',a)
s=s[:a]+'''    run_pairs(&mut out,&early,&late,&config,&tables,clusters,seed)?;
'''+s[b:]
s=s.replace('json!(Mode::ALL.map(Mode::label))','json!(["LC","LL"])')
s=s.replace('    write_row(&mut out, protocol)?;','''    protocol["trace_version"] = json!(1);
    protocol["scope"] = json!("Earlier-checkpoint action vs final-checkpoint action only on common effective postflop hits. Both counterfactual branches get identical LC continuation; atom contributions telescope to LL-LC along the realized LL path.");
    write_row(&mut out, protocol)?;''')
(out/'src/main.rs').write_text(s,encoding='utf8')
(out/'Cargo.toml').write_text((src/'Cargo.toml').read_text('utf8').replace('name = "overlap_eval"','name = "street_trace"'),encoding='utf8')
(out/'Cargo.lock').write_text((src/'Cargo.lock').read_text('utf8').replace('name = "overlap_eval"','name = "street_trace"'),encoding='utf8')
