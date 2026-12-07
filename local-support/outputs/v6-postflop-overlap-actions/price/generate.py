"""Materialize an isolated LL/LC sensitivity test. Keeps the two frozen scripts as controls."""
from pathlib import Path
import shutil
here=Path(__file__).resolve().parent
prev=here.parents[1]/'v6-overlap-attribution-100m/driver'
repo=Path('E:/eightzoom/worktrees/universal-zoom8')
manifest=(prev/'Cargo.toml').read_text().replace('name = "overlap_eval"','name = "price_audit"')
(here/'Cargo.toml').write_text(manifest)
shutil.copyfile(prev/'Cargo.lock',here/'Cargo.lock')
src=(prev/'src/main.rs').read_text(encoding='utf8')
op=(repo/'learning/zoom8_mccfr/src/synthetic.rs').read_text(encoding='utf8').split('#[cfg(test)]')[0]
op=op.replace('use crate::game::{Action, State};','use zoom8_mccfr::game::{Action, State, Street};')
op += """
pub fn audited_opponent(field:usize, st:&State, menu:&[Action], u:f64, corrected:bool, counts:&mut [[u64;5];3])->usize {
    let who=st.to_act().unwrap();
    let mut obs=observation(st,who);
    let original=opponent(field,&obs,menu,u);
    if st.street()==Street::Preflop || obs.call==0 {return original;}
    let hand=st.hand();
    let payable=obs.call.min(hand.stack(who));
    let ceiling=obs.committed+payable;
    let eligible=(0..8).map(|s| hand.hand_commit(s).min(ceiling)).sum::<u32>();
    let c=&mut counts[field];
    c[0]+=1;
    c[1]+=u64::from(obs.call!=payable);
    c[2]+=u64::from(obs.pot!=eligible);
    let prev=obs.call;
    obs.call=payable;
    let capped=opponent(field,&obs,menu,u);
    c[3]+=u64::from(capped!=original);
    obs.pot=eligible;
    let adjusted=opponent(field,&obs,menu,u);
    c[4]+=u64::from(adjusted!=original);
    debug_assert!(prev>=payable && eligible<=hand.pot());
    if corrected {adjusted} else {original}
}
"""
(here/'src/price.rs').write_text(op,encoding='utf8')
def sub(a,b):
    global src
    assert src.count(a)==1,(a,src.count(a))
    src=src.replace(a,b)
sub('use abstraction::tables::BucketTables;', '#[allow(dead_code)] mod price;\nuse abstraction::tables::BucketTables;')
sub('let mut total_rake = 0u64;', 'let mut total_rake = 0u64; let mut price_counts=[[0u64;5];3];')
sub('index: opponent_index(field, &state, menu, u),','index: price::audited_opponent(field, &state, menu, u, label.ends_with("_actual"), &mut price_counts),')
sub('"total_rake_ticks":total_rake,','"total_rake_ticks":total_rake,"price_counts":price_counts,')
sub('for mode in Mode::ALL {\n        run_arm(&mut out, mode.label(), Arm { mode, early: &early, late: &late },\n                &config, &tables, clusters, seed, &mut options)?;\n    }','''for mode in [Mode::Late, Mode::EarlyOnPostflopCommon] {
        for suffix in ["_original","_actual"] {
            run_arm(&mut out,&format!("{}{suffix}",mode.label()),Arm{mode,early:&early,late:&late},&config,&tables,clusters,seed,&mut options)?;
        }
    }''')
sub('protocol["arms"] = json!(Mode::ALL.map(Mode::label));','protocol["arms"] = json!(["LL_original","LL_actual","LC_original","LC_actual"]); protocol["research_question"]=json!("Only postflop synthetic opponents: payable call and maximum contestable gross pot vs frozen observation; identical hero engine and model");')
(here/'src/main.rs').write_text(src,encoding='utf8')
