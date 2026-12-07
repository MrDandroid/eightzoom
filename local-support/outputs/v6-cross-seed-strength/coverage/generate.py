from pathlib import Path
import shutil
work=Path(__file__).resolve().parent
runner=work.parent/'current-runner'
for n in ['Cargo.lock','Cargo.toml']:
    (work/n).write_text((runner/n).read_text().replace('v6_cross_league','v6_overlap_league'))
shutil.copyfile(runner/'src/main.rs',work/'src/main.rs')
s=(runner/'src/league.rs').read_text('utf8')
def sub(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
sub('outcomes:u64, taxed:u64, steps:u64,','outcomes:u64, taxed:u64, steps:u64, hybrid_selections:[[u64;2];4],')
sub('self.outcomes+=rhs.outcomes;', 'for s in 0..4 {for j in 0..2 {self.hybrid_selections[s][j]+=rhs.hybrid_selections[s][j];}} self.outcomes+=rhs.outcomes;')
sub('matrix:[usize;8], report:', 'matrix:[usize;8], hybrid:bool, report:')
sub('        let model=matrix[actor]; let store=&self.stores[model];\n        let samples=&mut report.queries[usize::from(actor!=hero)][model][street];','')
sub('        let ix=if let Some(slot)=store.lookup(key,bucket) {','''        let mut model=matrix[actor];
        if hybrid && actor==hero {
            assert_eq!(model%2,1);
            let positive=|index:usize| -> bool {
                let store=&self.stores[index];
                let Some(slot)=store.lookup(key,bucket) else {return false;};
                assert_eq!(slot.n_actions as usize,n);
                assert!(store.regrets(slot).iter().all(|r|r.load(Relaxed)>=0));
                store.regrets(slot).iter().any(|r|r.load(Relaxed)>0)
            };
            let both=positive(model-1) && positive(model);
            report.hybrid_selections[street][usize::from(both)]+=1;
            if both {model-=1;}
        }
        let samples=&mut report.queries[usize::from(actor!=hero)][model][street];
        let store=&self.stores[model];
        let ix=if let Some(slot)=store.lookup(key,bucket) {''')
sub('for age in 0..2 {','for age in 0usize..3 {')
sub('lineup(hseed,layout,hero,age),&mut report','lineup(hseed,layout,hero,age.min(1)),age==2,&mut report')
sub('clusters*384','clusters*576')
sub('clusters*3072','clusters*4608')
sub('Vec::with_capacity(3072)','Vec::with_capacity(4608)')
sub('"data_layout":','"policy_axis":["early","late","early_on_joint_positive_else_late"],"hybrid_selections_street_noncommon_common":total.hybrid_selections,"data_layout":')
(work/'src/league.rs').write_text(s,'utf8')

