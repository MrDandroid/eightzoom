from pathlib import Path
p=Path(__file__).resolve().parent
previous=p.parents[1]/"v6-postflop-overlap-actions"
base=(previous/"driver/src/main.rs").read_text(encoding="utf-8")
price=(previous/"price/src/price.rs").read_text(encoding="utf-8")
price=price[:price.index("pub fn audited_opponent")]
price+='''
pub fn probe_opponent(field:usize, st:&State, menu:&[Action], u:f64, scheme:&str)->usize {
    let actor=st.to_act().unwrap();
    let mut obs=observation(st,actor);
    if scheme=="actual" || (scheme=="post" && st.street()!=Street::Preflop) {
        let h=st.hand();
        obs.call=obs.call.min(h.stack(actor));
        obs.pot=(0..8).map(|s|h.hand_commit(s).min(obs.committed+obs.call)).sum();
    }
    opponent(field,&obs,menu,u)
}
'''
(p/'src/price.rs').write_text(price,encoding="utf-8")
base=base.replace('use abstraction::tables::BucketTables;', 'mod price;\nuse abstraction::tables::BucketTables;')
base=base.replace('        let ix=opponent_index(ctx.field,st,menu,u);','        let ix=price::probe_opponent(ctx.field,st,menu,u,SCHEME.get().unwrap());')
base='\n'.join([*base.splitlines()[:2], 'static SCHEME:std::sync::OnceLock<String>=std::sync::OnceLock::new();', *base.splitlines()[2:]])
base=base.replace('    let args: Vec<String>', '    let scheme=std::env::var("PROBE_SCHEME")?;\n    assert!(["original","post","actual"].contains(&scheme.as_str()));SCHEME.set(scheme).unwrap();\n    let args: Vec<String>')
base=base[:base.index('fn paired_hand(')]+(p/"probe_impl.rs").read_text(encoding="utf-8")+'\n'+base[base.index('fn main() -> Result'):]
base=base.replace('    write_row(&mut out, protocol)?;', '    protocol["probe_scheme"]=json!(SCHEME.get().unwrap()); protocol["probe_target"]=json!("LL path, every both-hit flop where hero may check or bet; both checkpoints queried on identical state and uniform");\n    write_row(&mut out, protocol)?;')
(p/'src/main.rs').write_text(base,encoding="utf-8")
for f in ['Cargo.toml','Cargo.lock']:
    (p/f).write_text((previous/'driver'/f).read_text(encoding="utf-8").replace('name = "street_trace"','name = "key_probe"'),encoding="utf-8")
