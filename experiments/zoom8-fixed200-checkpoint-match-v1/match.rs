// The archived prefix provides the native, compact-only policy lookup and card engine.
type Counts = [[[u64; 3]; 4]; 2];

fn load_compact(spec: &Value) -> Res<Strategy> {
    let path = Path::new(spec["model"].as_str().ok_or("policy path")?);
    let side = doc(Path::new(&format!("{}.export.json", path.display())))?;
    if digest(path)? != spec["model_sha256"] || spec["family"] != "new"
        || side["mode"] != "average_or_uniform" || side["rules"] != "zoom8-fixed-200bb-compact-v2"
        || side["seed"] != spec["training_seed"] || side["iteration"] != spec["stage"]
        || side["policy_sha256"] != spec["model_sha256"] { return Err("policy identity mismatch".into()); }
    let buckets = Path::new(spec["buckets"].as_str().ok_or("bucket path")?);
    Ok(Strategy::New(zoom8_mccfr::io::load(path,0,0)?, BucketTables::load(buckets)?))
}

fn lineups(seed: u64, cluster: u64, choices: &[u8]) -> (u8, [u8; 32]) {
    let mut state = mix(seed ^ mix(cluster) ^ 0x4c49_4e45_5550_3031);
    let base = loop {
        let x = mix(state);
        if x >= 70u64.wrapping_neg() % 70 { break choices[(x % 70) as usize]; }
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    };
    let mut masks = [0; 32];
    for r in 0..8 {
        masks[r] = base.rotate_left(r as u32);
        masks[8+r] = !masks[r];
        masks[16+r] = 1u8 << r;
        masks[24+r] = !masks[16+r];
    }
    (base, masks)
}

struct Table<'a> {
    game: &'a GameConfig,
    sizing: &'a BetSizing,
    early: &'a Strategy,
    late: &'a Strategy,
}

struct Outcome {
    net: [i64; 8],
    rake: u64,
    trace: Vec<[usize; 4]>,
}

impl Table<'_> {
    fn play(&self, seed: u64, c: u64, deal: &Deal, mask: u8, trace: bool, hits: &mut Counts) -> Res<Outcome> {
        let mut state = State::from_deal(self.game, deal);
        let mut hist = HistKey::new();
        let mut coins = [[0;4];8];
        let mut events = Vec::new();
        let mut steps = 0;
        while !state.is_terminal() {
            let actor = state.to_act().ok_or("missing acting seat")?;
            let street = state.street().idx();
            let u = action_uniform(seed, c, 0, 0, actor, street, coins[actor][street]);
            coins[actor][street] += 1;
            let mut list = ActionList::new();
            abstract_actions(&state, self.sizing, &mut list);
            let menu = list.as_slice();
            if menu.is_empty() || steps >= 4096 { return Err("invalid hand or action menu".into()); }
            let version = usize::from((mask >> actor) & 1);
            let policy = if version == 1 { self.late } else { self.early };
            // Native compact choice uses public state/history and only the acting seat's cards.
            let (pick, source, _) = choice(policy,&state,&hist,&[],self.sizing,menu.len(),u,false)?;
            let act = *menu.get(pick).ok_or("action outside legal menu")?;
            let h = state.hand();
            if !match act {
                Action::Fold => h.to_call()>0,
                Action::CheckCall => true,
                Action::RaiseTo(to) => h.raise_bounds().is_some_and(|(lo,hi)| (lo..=hi).contains(&to)),
            } { return Err("illegal action returned".into()); }
            hits[version][street][source] += 1;
            if trace { events.push([actor,street,pick,source]); }
            state.apply(act);
            hist=hist.pushed(pick);
            steps+=1;
        }
        let net = state.payoffs(deal);
        let rake = state.hand().rake_chips();
        if net != state.hand().utilities() || net.iter().sum::<i64>() + rake as i64 != 0
            || rake>2000 || net.iter().any(|v| !(-40000..=280000).contains(v)) {
            return Err("terminal settlement failed".into());
        }
        Ok(Outcome {net,rake,trace:events})
    }
}

fn main() -> Res<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len()!=4 { return Err("EARLY_SPEC LATE_SPEC PROTOCOL OUTPUT".into()); }
    let early_spec=doc(Path::new(&args[0]))?;
    let late_spec=doc(Path::new(&args[1]))?;
    if early_spec["stage"]!=25_000_000 || late_spec["stage"]!=100_000_000
        || ["training_seed","game","sizing","buckets","bucket_hashes"].iter().any(|k| early_spec[*k]!=late_spec[*k]) {
        return Err("unmatched checkpoints".into());
    }
    let early=load_compact(&early_spec)?;
    let late=load_compact(&late_spec)?;
    let game: GameConfig=serde_json::from_value(early_spec["game"].clone())?;
    let sizing: BetSizing=serde_json::from_value(early_spec["sizing"].clone())?;
    let protocol=doc(Path::new(&args[2]))?;
    let seed=protocol["evaluation"]["deck_seed"].as_u64().ok_or("deck seed")?;
    let n=protocol["evaluation"]["clusters"].as_u64().ok_or("clusters")?;
    let choices: Vec<_>=(0..=u8::MAX).filter(|m| m.count_ones()==4).collect();
    let table=Table {early:&early,late:&late,game:&game,sizing:&sizing};
    let null=Table {early:&early,late:&early,game:&game,sizing:&sizing};
    let dev=0x4445564e554c4c31;
    let dev_deal=Deal::random(&mut Rng::new(mix(dev ^ mix(0))));
    let mut dev_support=[[[0;3];4];2];
    let control=null.play(dev,0,&dev_deal,0,true,&mut dev_support)?;
    for m in lineups(dev,0,&choices).1 {
        let rerun=null.play(dev,0,&dev_deal,m,true,&mut dev_support)?;
        if (rerun.net,rerun.rake,&rerun.trace)!=(control.net,control.rake,&control.trace) {
            return Err("identical-policy seat assignment changed a decision".into());
        }
    }
    let mut out=BufWriter::new(OpenOptions::new().create_new(true).write(true).open(&args[3])?);
    row(&mut out,json!({"type":"header","seed":early_spec["training_seed"],"deck_seed":seed,"clusters":n,
        "protocol_sha256":digest(Path::new(&args[2]))?,"early_sha256":early_spec["model_sha256"],
        "late_sha256":late_spec["model_sha256"],"game":game,"sizing":sizing,
        "null_control":{"deck_seed":dev,"masks_checked":32,"net":control.net,"rake":control.rake,"trace":control.trace}}))?;
    let mut support=[[[0;3];4];2];
    for cluster in 0..n {
        let deal=Deal::random(&mut Rng::new(mix(seed ^ mix(cluster))));
        let (base,masks)=lineups(seed,cluster,&choices);
        let mut net=[[0i64;8];32];
        let mut rake=[0u64;32];
        let mut traces=Vec::new();
        for (i,&mask) in masks.iter().enumerate() {
            let outcome=table.play(seed,cluster,&deal,mask,cluster<8,&mut support)?;
            net[i]=outcome.net;
            rake[i]=outcome.rake;
            if cluster<8 { traces.push(outcome.trace); }
        }
        let mut record=json!({"type":"cluster","cluster":cluster,"base":base,"masks":masks,"net":net,"rake":rake});
        if cluster<8 {
            record["deck"]=json!(deal.deck.as_slice());
            record["trace"]=json!(traces);
        }
        row(&mut out,record)?;
    }
    row(&mut out,json!({"type":"summary","complete_hands":32*n,"illegal":0,"settlement_errors":0,"support":support}))?;
    out.flush()?;out.get_ref().sync_all()?;Ok(())
}
