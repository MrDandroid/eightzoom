//! Enumerate only chance inputs; no solver, betting policy or self-play is run.
use std::{env, fs, path::Path};
use std::collections::HashSet;
use serde_json::{json, Value};
use ring::digest::{Context, SHA256};
use zoom8_mccfr::{game::{State, GameConfig, Action, Street}, mixed::{PilotStacks, pilot_deal_seed, pilot_deck_fingerprint}, sha_cards::Rng};

const TIERS: [u32; 5] = [10000, 20000, 30000, 44000, 60000];
const HOLD: [u32; 3] = [15000, 36000, 52000];

// Independent xoshiro256++/Fisher-Yates deck implementation.
struct Chance([u64; 4]);
impl Chance {
    fn new(mut seed:u64) -> Self {
        Self(std::array::from_fn(|_| {
            seed=seed.wrapping_add(0x9E3779B97F4A7C15);
            let mut n=seed;
            n=(n^(n>>30)).wrapping_mul(0xBF58476D1CE4E5B9);
            n=(n^(n>>27)).wrapping_mul(0x94D049BB133111EB);
            n^(n>>31)
        }))
    }
    fn draw(&mut self)->u64 {
        let [a,b,c,d]=self.0;
        self.0=[a^(d^b),b^(c^a),(c^a)^(b<<17),(d^b).rotate_left(45)];
        (a.wrapping_add(d)).rotate_left(23).wrapping_add(a)
    }
    fn deck(&mut self)->[u8;52] {
        let mut out=std::array::from_fn(|i| i as u8);
        for i in (1..52).rev() {
            let j=((self.draw()>>32)*(i+1) as u64>>32) as usize;
            out.swap(i,j);
        }
        out
    }
}

fn hex(b: &[u8])->String { b.iter().map(|x|format!("{x:02x}")).collect() }

fn ref_mix(mut x:u64)->u64 {
    x=x.wrapping_add(0x9e3779b97f4a7c15);
    x=(x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x=(x^(x>>27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x>>31)
}
fn ref_quantile(seed:u64,it:u64,seat:usize)->u64 {
    let mut stream=ref_mix(seed^0x845137e9712ae035)^ref_mix(it^0x32c3d013398ee726)^ref_mix((seat as u64)^0xc02dc5457afe2219);
    let domain=249990u64;
    while ref_mix(stream) < ((1u128<<64) % u128::from(domain)) as u64 { stream=stream.wrapping_add(0x9e3779b97f4a7c15); }
    ref_mix(stream)%domain
}

fn deck_id(deck:&[u8;52])->u64 {
    deck.iter().fold(14695981039346656037u64,|h,b|(h^u64::from(*b)).wrapping_mul(1099511628211))
}

#[derive(Default)]
struct Seats {
    sum:[f64;8],
    square:[f64;8],
    product:[[f64;8];8],
    n:usize,
}
impl Seats {
    fn add(&mut self,a:[u32;8]){
        for i in 0..8 {
            let x=a[i] as f64/200.;
            self.sum[i]+=x;
            self.square[i]+=x*x;
            for j in i+1..8 {self.product[i][j]+=x*(a[j] as f64/200.);}
        }
        self.n+=1;
    }
    fn report(&self)->Value {
        let n=self.n as f64;
        let mean=self.sum.map(|x|x/n);
        let variance: [f64;8]=std::array::from_fn(|i|self.square[i]/n-mean[i]*mean[i]);
        let mut max_corr=0.0f64;
        for i in 0..8 {
            for j in i+1..8 {
                let corr=(self.product[i][j]/n-mean[i]*mean[j])/(variance[i]*variance[j]).sqrt();
                max_corr=max_corr.max(corr.abs());
            }
        }
        json!({"seat_means_bb":mean,"mean_bb":mean.iter().sum::<f64>()/8.,"maximum_absolute_pairwise_seat_correlation":max_corr})
    }
}

fn ledger(stacks:[u32;8])->Value{
    let cfg=GameConfig {stacks, ..Default::default()};
    let mut state=State::new(&cfg);
    let before=(0..8).map(|i|state.hand().stack(i)).collect::<Vec<_>>();
    let mut n=0;
    while state.street()==Street::Preflop {
        state.apply(if n==0 { Action::RaiseTo(2400) } else { Action::CheckCall });
        n+=1;
        assert!(n<=8);
    }
    assert_eq!(state.street(), Street::Flop);
    let after=(0..8).map(|i|state.hand().stack(i)).collect::<Vec<_>>();
    for i in 0..8 {
        assert_eq!(after[i],stacks[i]-2400);
        assert_eq!(state.hand().hand_commit(i),2400);
    }
    assert_eq!(state.hand().pot(),8*2400);
    json!({"supplied_start_ticks":stacks,"after_forced_posts_ticks":before,"after_12bb_committed_each_ticks":after,"pot_ticks":state.hand().pot()})
}

fn main() {
    let args:Vec<_>=env::args().collect();
    assert_eq!(args.len(),5,"binary seed iters profile_json output_dir");
    let seed:u64=args[1].parse().unwrap();
    let count:u64=args[2].parse().unwrap();
    let config:Value=serde_json::from_slice(&fs::read(&args[3]).unwrap()).unwrap();
    let out=Path::new(&args[4]);
    let avg_after=config["schedule"]["avg_after"].as_u64().unwrap();
    let avg_interval=config["schedule"]["strategy_interval"].as_u64().unwrap();
    assert!(config.get("extra_average_interval").and_then(|x|x.as_u64()).is_none());
    let mut seats=[Seats::default(),Seats::default()];
    let mut b_hist=[[0u64;5];8];
    let mut distinct=vec![false;50001];
    let mut roots=[Context::new(&SHA256),Context::new(&SHA256)];
    let mut decks=[Context::new(&SHA256),Context::new(&SHA256)];
    let mut digest_xor=[0u64;2];
    let mut dealt=[0u64;2];
    let allowed:Vec<u32>=(10000..=60000).filter(|x|!HOLD.contains(x)).collect();
    let protocol:Value=serde_json::from_slice(&fs::read(out.parent().unwrap().join("protocol.json")).unwrap()).unwrap();
    let ev=&protocol["evaluation"];
    let es=u64::from_str_radix(ev["deck_seed_hex"].as_str().unwrap(),16).unwrap();
    let mut eval_decks=HashSet::new();
    let mut eval_digest=Context::new(&SHA256);
    for cluster in 0..ev["clusters"].as_u64().unwrap() {
        let deck=Chance::new(ref_mix(es^ref_mix(cluster))).deck();
        assert!(eval_decks.insert(deck_id(&deck)));
        eval_digest.update(&deck);
    }
    for it in 0..count {
        let a=PilotStacks::Continuous.sample(seed,it);
        let b=PilotStacks::Five.sample(seed,it);
        seats[0].add(a);seats[1].add(b);
        for seat in 0..8 {
            let q=ref_quantile(seed,it,seat);
            assert_eq!(a[seat],allowed[(q/5) as usize]);
            assert_eq!(b[seat],TIERS[(q/49998) as usize]);
            assert!((10000..=60000).contains(&a[seat]));
            assert!(!HOLD.contains(&a[seat]));
            assert!(!HOLD.contains(&b[seat]));
            distinct[(a[seat]-10000) as usize]=true;
            let ai = a[seat] as usize-10000-HOLD.iter().filter(|v| **v<a[seat]).count();
            let bi=TIERS.iter().position(|x|*x==b[seat]).unwrap();
            // Same random quantile corresponds to one of the five tiers, except
            // the rare ranks straddling a 49998/5 cut. Width is at most one rank.
            assert!(bi >= ai*5/49998 && bi <= (ai*5+4)/49998);
            b_hist[seat][bi]+=1;
            roots[0].update(&a[seat].to_le_bytes());
            roots[1].update(&b[seat].to_le_bytes());
            for (phase,avg) in [false,true].into_iter().enumerate(){
                if avg && !(it>=avg_after && it%avg_interval==0){continue;}
                let key=pilot_deal_seed(seed,it,seat,avg);
                let expected_key=ref_mix(seed^0x8763bdb353ad03ab^ref_mix(it)^ref_mix(0xcc27e850153f6011^(2*seat as u64+u64::from(avg))));
                assert_eq!(key,expected_key);
                let deck=Chance::new(key).deck();
                assert_eq!(deck,Rng::new(key).deck());
                assert!(!eval_decks.contains(&deck_id(&deck)),"A training deck occurs in frozen holdout");
                decks[phase].update(&deck);
                let fp=deck.iter().fold(key,|p,c|(p^u64::from(*c)).wrapping_mul(1099511628211));
                assert_eq!(fp,pilot_deck_fingerprint(key,&deck));
                digest_xor[phase]^=fp;
                dealt[phase]+=1;
            }
        }
    }
    let report=json!({"seed":seed,"iterations":count,"native_selfplay_iterations":0,
        "continuous_excluded_holdout_observations":0,"continuous_distinct_tick_values":distinct.iter().filter(|&&x|x).count(),
        "continuous":seats[0].report(),"five":seats[1].report(),"tier_counts_by_seat":b_hist,
        "quantile_coupling_verified":true,"root_sha256":roots.map(|d|hex(d.finish().as_ref())),
        "first_root_ticks":[PilotStacks::Continuous.sample(seed,0),PilotStacks::Five.sample(seed,0)],
        "last_root_ticks":[PilotStacks::Continuous.sample(seed,count-1),PilotStacks::Five.sample(seed,count-1)],
        "next_root_ticks":[PilotStacks::Continuous.sample(seed,count),PilotStacks::Five.sample(seed,count)],
        "every_heldout_deck_absent_from_training":true,"heldout_distinct_decks":eval_decks.len(),"ordered_heldout_deck_sha256":hex(eval_digest.finish().as_ref()),
        "deal_sha256_traversal_and_average":decks.map(|d|hex(d.finish().as_ref())),
        "paired_deals_expected":{"traversal_count":dealt[0],"traversal_xor":digest_xor[0],"averaging_count":dealt[1],"averaging_xor":digest_xor[1]},
        "no_rounding_witness_training":ledger(PilotStacks::Five.sample(seed,0)),"no_rounding_witness_holdout":ledger([15000,36000,52000,15000,36000,52000,15000,36000])});
    let output=out.join(format!("independent-{seed}.json"));
    fs::write(output,serde_json::to_vec_pretty(&report).unwrap()).unwrap();
}
