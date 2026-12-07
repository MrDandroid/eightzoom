use std::{env,fs::File,path::Path};
use iso::HandIndexer;
use memmap2::Mmap;
use serde_json::{json,Value};
use zoom8_mccfr::{game::{Action,ActionList,abstract_actions,BetSizing,Deal,GameConfig,HistKey,State},
    mixed,sha_abstraction::tables::BucketTables,sha_cards::Rng,store::infoset_key};

fn u64at(b:&[u8],p:usize)->u64 { u64::from_le_bytes(b[p..p+8].try_into().unwrap()) }
fn find(d:&[u8],r:&[u8],key:u64)->Option<usize>{
    let prefix=(key>>44) as usize;
    let (mut lo,mut hi)=(u64at(d,8*prefix) as usize,u64at(d,8*(prefix+1)) as usize);
    let mask=(1u64<<43)-1; let target=(key>>1)&mask;
    while lo<hi { let m=lo+(hi-lo)/2; let val=u64at(r,10*m)&mask;
        match val.cmp(&target) {std::cmp::Ordering::Equal=>return Some(m),
            std::cmp::Ordering::Less=>lo=m+1,std::cmp::Ordering::Greater=>hi=m}
    } None
}
fn signatures(seed:u64, iteration:u64, deck:[u8;52], game:&GameConfig, sizing:&BetSizing,
              tables:&BucketTables, iso:&[HandIndexer], d:&[u8],r:&[u8]) -> Vec<(u64,u32,u64,Option<usize>)>{
    let deal=Deal{deck,holes:std::array::from_fn(|p|[deck[2*p],deck[2*p+1]]),board:deck[16..21].try_into().unwrap()};
    let game=GameConfig{stacks:mixed::sample_stacks(seed,iteration),..game.clone()};
    let mut s=State::from_deal(&game,&deal);let mut history=HistKey::new();let mut out=Vec::new();
    while !s.is_terminal() {
        let mut menu=ActionList::new();abstract_actions(&s,sizing,&mut menu);
        let street=s.street().idx();
        if out.len()==street {
            let h=s.hand();let hole=h.hole(h.to_act());let b=h.board();
            let obs:Vec<_>=hole.iter().chain(b.iter()).copied().collect();
            let bucket=tables.bucket(hole,b);
            let key=infoset_key(mixed::history_key_v7(&s,&history,sizing),bucket);
            out.push((iso[street].index_last(&obs),bucket,key,find(d,r,key)));
        }
        let i=menu.as_slice().iter().position(|x|*x==Action::CheckCall).unwrap();
        history=mixed::advance_menu_history(mixed::FORMAT_V7,&s,history,&menu,i);
        s.apply(menu.get(i));
    }
    assert_eq!(out.len(),4);out
}
fn main(){
    let args:Vec<_>=env::args().collect();
    let cfg:Value=serde_json::from_reader(File::open(&args[1]).unwrap()).unwrap();
    assert_eq!(cfg["format"],mixed::FORMAT_V7);
    let game:GameConfig=serde_json::from_value(cfg["game"].clone()).unwrap();
    let sizing:BetSizing=serde_json::from_value(cfg["sizing"].clone()).unwrap();
    let tables=BucketTables::load(Path::new(cfg["buckets"].as_str().unwrap())).unwrap();
    let base=Path::new(&args[2]);
    let marker:Value=serde_json::from_reader(File::open(base.join("state.json")).unwrap()).unwrap();
    assert_eq!(marker["source_marker"]["iteration"],2_571_670);
    assert_eq!(marker["source_marker"]["bucket_hashes"],cfg["bucket_hashes"]);
    let map=|name|unsafe{Mmap::map(&File::open(base.join("index").join(name)).unwrap()).unwrap()};
    let dir=map("directory.bin");let records=map("records.bin");
    assert_eq!(u64at(&dir,dir.len()-8),492_402_419);assert_eq!(records.len(),492_402_419usize*10);
    let ix=[HandIndexer::new(&[2]),HandIndexer::new(&[2,3]),HandIndexer::new(&[2,4]),HandIndexer::new(&[2,5])];
    let mut rng=Rng::new(171203);let mut comparisons=0;let mut hits=[0u32;4];
    let mut permutations=Vec::new();
    for a in 0..4 {for b in 0..4 {for c in 0..4 {for d in 0..4 {
        let mut seen=[false;4];let p=[a,b,c,d];for &v in &p{seen[v as usize]=true;}
        if seen.iter().all(|x|*x){permutations.push(p);}
    }}}}
    assert_eq!(permutations.len(),24);
    for it in 1..=128 {let deck=rng.deck();
        let expected=signatures(11,it,deck,&game,&sizing,&tables,&ix,&dir,&records);
        for (s,entry) in expected.iter().enumerate(){hits[s]+=u32::from(entry.3.is_some());}
        for p in &permutations {
            let new=deck.map(|x| (x/4)*4+p[(x%4) as usize]);
            assert_eq!(expected,signatures(11,it,new,&game,&sizing,&tables,&ix,&dir,&records));
            comparisons+=4;
        }
    }
    println!("{}",json!({"deals":128,"streets":4,"permutations_including_identity":24,
        "street_permutation_checks":comparisons,"nonidentity_checks":128*4*23,"disagreements":0,
        "baseline_states_with_record_by_street":hits,"fields_checked":["isomorphic_index","bucket","v7_infoset_key","archive_record_location_or_miss"]}));
}
