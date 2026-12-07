from pathlib import Path
import hashlib
r=Path(__file__).resolve().parent
srcdir=r.parents[1]/'v6-overlap-attribution-100m/driver'
s=(srcdir/'src/main.rs').read_text('utf8')
start=s.index('#[derive(Copy, Clone, Debug)]\nenum Mode')
end=s.index('#[derive(Copy, Clone, PartialEq, Eq, Debug)]\n#[repr(usize)]\nenum Support',start)
s=s[:start]+'''
mod audit;
#[derive(Copy,Clone,Debug)]
struct Mode(u8);
impl Mode {
    const ALL:[Self;8]=[Self(0),Self(1),Self(2),Self(3),Self(4),Self(5),Self(6),Self(7)];
    fn label(self)->&'static str {["M0","M1","M2","M3","M4","M5","M6","M7"][self.0 as usize]}
    fn use_late(self,street:Street,support:Support)->bool {
        street==Street::Preflop || support!=Support::Both || (self.0 & (1u8 << (street.idx()-1)))!=0
    }
}
'''+s[end:]
def rep(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
rep('    decisions: [u64; 4],','    decisions: [u64; 4],\n    audit: audit::Audit,')
rep('    if support == Support::Both {','''    if support==Support::Both && early.index!=late.index && street!=Street::Preflop && matches!(arm.mode.0,0|7) {
        audit::check_node(&mut d.audit,state,menu,[(arm.early,&early),(arm.late,&late)],key,bucket,u);
    }
    if support == Support::Both {''')
rep('                while !state.is_terminal() {','''                let previously_checked = d.audit.changed_nodes;
                while !state.is_terminal() {''')
rep('                if payoffs.iter().sum::<i64>()', '''                if d.audit.changed_nodes>previously_checked {audit::settlement(&mut d.audit,&state,&deal,payoffs,rake);}
                if payoffs.iter().sum::<i64>()''')
start=s.index('                json!({"type":"cluster","arm":label,')
end=s.index('),\n            )?;',start)+1
s=s[:start]+'''json!({"type":"cluster","arm":arm.mode.0,"field":field,"cluster":cluster,"returns_ticks":returns_ticks,
                     "rake_ticks":if matches!(arm.mode.0,0|7){Some(rakes)}else{None}})'''+s[end:]
rep('        "support_by_field_street":d.support_by_field_street,','        "audited":d.audit.report(),\n        "support_by_field_street":d.support_by_field_street,')
(r/'src/main.rs').write_text(s,'utf8')
(r/'Cargo.toml').write_text((srcdir/'Cargo.toml').read_text('utf8').replace('name = "overlap_eval"','name = "street_audit"'),'utf8')
(r/'Cargo.lock').write_text((srcdir/'Cargo.lock').read_text('utf8').replace('name = "overlap_eval"','name = "street_audit"'),'utf8')
print('Prior evaluator source',hashlib.sha256((srcdir/'src/main.rs').read_bytes()).hexdigest())
