//! Legal-state/key and persistence/export audit; test-only postflop bucket0.
use std::sync::atomic::Ordering::Relaxed;
use zoom8_mccfr::{game::*, io, snapshot, store::Store, sha_cards};
use zoom8_mccfr::sha_blueprint::compact::{compact_checkpoint,Compact,CompactOptions};

fn hash_step(h:u64,a:usize)->u64 {
    let rotated=(h<<23)|(h>>41);
    let product=(rotated^(a as u64+1)).wrapping_mul(0x9E3779B97F4A7C15);
    product^(product>>29)
}

fn bytes_reference(weights:&[i32])->Vec<u8> {
    let total=weights.iter().map(|&x|x as u64).sum::<u64>();
    let w:Vec<u64>=if total==0 {vec![1;weights.len()]}else{weights.iter().map(|&x|x as u64).collect()};
    let total=w.iter().sum::<u64>();
    let mut result:Vec<u8>=w.iter().map(|&x|(255*x/total)as u8).collect();
    let mut order:Vec<usize>=(0..w.len()).collect();
    order.sort_by_key(|&i|(std::cmp::Reverse(255*w[i]%total),i));
    let missing=255-result.iter().map(|&x|x as usize).sum::<usize>();
    for &i in order.iter().take(missing){result[i]+=1;}
    result
}

#[test]
fn legal_four_street_history_average_export_reload_and_compact_query_agree() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let dir=std::env::temp_dir().join(format!("zoom8-pipeline-oracle-{}-{}",std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir(&dir).unwrap();
        let game=GameConfig::default();let sizing=BetSizing::default();
        let deal=Deal::random(&mut sha_cards::Rng::new(621715));
        let mut state=State::from_deal(&game,&deal);let mut history=HistKey::new();
        let mut expected_history=0x243F6A8885A308D3;let mut seen=[false;4];
        let store=Store::new(1<<14);let mut queries=Vec::new();let mut steps=0;
        while let Some(player)=state.to_act() {
            assert_eq!(history.key(),expected_history);
            let street=state.street();let s=street.idx();let mut menu=ActionList::new();
            abstract_actions(&state,&sizing,&mut menu);
            if !seen[s] {
                let hole=deal.holes[player];
                let bucket=if s==0 {sha_cards::preflop_class(hole[0],hole[1])as u32}else{0};
                let slot=store.infoset(history.key(),bucket,menu.len(),if s==0{169}else{1},s==0);
                assert!(menu.len()>=2);
                for (i,value)in store.regrets(slot).iter().enumerate(){value.store(if i==0{100}else{0},Relaxed);}
                if s==0 {for(i,value)in store.avg(slot).iter().enumerate(){value.store((i+1)as i32,Relaxed);}}
                queries.push((history.key(),bucket,slot,menu.as_slice().to_vec(),s));seen[s]=true;
            }
            let a=menu.as_slice().iter().position(|&a|a==Action::CheckCall).unwrap();
            state.apply(menu.get(a));history=history.pushed(a);expected_history=hash_step(expected_history,a);
            steps+=1;assert!(steps<100);
        }
        assert_eq!(seen,[true;4]);
        let raw=dir.join("raw.bin");let sums=dir.join("snapshots.sum");
        snapshot::accumulate(&store,&sums).unwrap();
        for(_,_,slot,_,s)in&queries {if *s>0 {for(i,value)in store.regrets(*slot).iter().enumerate(){value.store(if i==1{100}else{0},Relaxed);}}}
        snapshot::accumulate(&store,&sums).unwrap();
        io::save(&store,&raw).unwrap();
        let loaded=io::load(&raw,1<<14,1<<10).unwrap();
        for(h,b,slot,_,_)in&queries {
            let restored=loaded.lookup(*h,*b).unwrap();
            let original:Vec<i32>=store.raw(slot.offset,slot.len()as usize).iter().map(|x|x.load(Relaxed)).collect();
            let actual:Vec<i32>=loaded.raw(restored.offset,restored.len()as usize).iter().map(|x|x.load(Relaxed)).collect();
            assert_eq!(actual,original);
        }
        let report=snapshot::export_average_in_place(&loaded,Some(&sums)).unwrap();
        assert_eq!(report.preflop.average_nonempty,1);assert_eq!(report.postflop_unknown_street.average_nonempty,3);
        let mut reference=Vec::new();
        for(h,b,_,menu,s)in&queries {
            let n=menu.len();let weights:Vec<i32>=if *s==0 {
                let total=(n*(n+1)/2)as f32;
                (0..n).map(|i|(((i+1)as f32/total)*1_000_000.).round()as i32).collect()
            }else{(0..n).map(|i|if i<2{500000}else{0}).collect()};
            let slot=loaded.lookup(*h,*b).unwrap();
            assert_eq!(loaded.regrets(slot).iter().map(|x|x.load(Relaxed)).collect::<Vec<_>>(),weights);
            reference.push(weights);
        }
        let exported=dir.join("export.bin");let compact=dir.join("compact.bin");
        io::save(&loaded,&exported).unwrap();
        let options=CompactOptions{threads:1,min_visits:0,chunk:64,group_slots:1024,part_bytes:4096,tmp_dir:None};
        compact_checkpoint(&exported,None,&compact,&options,&|_|{}).unwrap();
        {
            let policy=Compact::open(&compact).unwrap();
            for ((h,b,_,menu,_),weights)in queries.iter().zip(&reference) {
                let expected=bytes_reference(weights);assert_eq!(policy.lookup(*h,*b).unwrap(),expected);
                let mut probabilities=vec![0.;menu.len()];assert!(policy.probs(*h,*b,&mut probabilities));
                for(p,&q)in probabilities.iter().zip(&expected){assert!((*p-q as f32/255.).abs()<1e-7);}
                let mut wrong_shape=vec![0.;menu.len()+1];assert!(!policy.probs(*h,*b,&mut wrong_shape));
            }
            assert!(policy.lookup(0xDEADBEEF,0).is_none());
        }
        println!("legal_states={steps} streets=4 raw/phi/snapshot/export/compact mismatches=0; postflop bucket0 is test-only");
        std::fs::remove_dir_all(&dir).unwrap();
    });
}
