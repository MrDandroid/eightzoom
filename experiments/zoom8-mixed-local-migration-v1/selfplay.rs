// The build prepends the frozen holdout judge's learned() policy query.
fn main() -> ResultBox<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 { return Err("expected CONFIG AVERAGE_POLICY OUTPUT".into()); }
    let config = read(Path::new(&args[0]))?;
    let policy = Path::new(&args[1]);
    let meta = read(Path::new(&format!("{}.export.json", policy.display())))?;
    if config["format"] != mixed::FORMAT_V3 || meta["rules"] != mixed::FORMAT_V3
        || meta["mode"] != "average_or_uniform" || meta["policy_sha256"] != sha(policy)?
        || meta["config_sha256"] != sha(Path::new(&args[0]))? || meta["iteration"] != 4_194_304 {
        return Err("wrong final mixed-depth average policy".into());
    }
    let mut game: GameConfig = serde_json::from_value(config["game"].clone())?;
    let sizing: BetSizing = serde_json::from_value(config["sizing"].clone())?;
    let buckets = BucketTables::load(Path::new(config["buckets"].as_str().ok_or("buckets")?))?;
    let store = io::load(policy, 0, 0)?;
    let mut out = output(Path::new(&args[2]))?;
    let seed = 0x4d33_5f53_4d4f_4b45;
    for c in 0..256 {
        game.stacks = mixed::sample_stacks(seed ^ 0x5354_414b_4553, c);
        let deal = Deal::random(&mut Rng::new(mix(seed ^ mix(c))));
        let mut state = State::from_deal(&game, &deal);
        let mut hist = HistKey::new();
        let mut ord = [[0u64; 4]; 8];
        let mut actions = Vec::new();
        let mut actors = Vec::new();
        let mut sources = Vec::new();
        while !state.is_terminal() {
            let actor = state.to_act().ok_or("absent actor")?;
            let street = state.street().idx();
            let u = action_uniform(seed, c, 0, 0, actor, street, ord[actor][street]);
            ord[actor][street] += 1;
            let mut list = ActionList::new();
            abstract_actions(&state, &sizing, &mut list);
            let menu = list.as_slice();
            if menu.is_empty() || actions.len() >= 4096 { return Err("invalid hand".into()); }
            let (index, source) = learned(&store, &buckets, &state, &hist, &sizing, menu, u, mixed::price_history_key)?;
            let act = *menu.get(index).ok_or("illegal action index")?;
            actions.push(act);
            actors.push(actor);
            sources.push(source);
            state.apply(act);
            hist = hist.pushed(index);
        }
        let net = state.payoffs(&deal);
        let rake = state.hand().rake_chips();
        if net != state.hand().utilities() || net.iter().sum::<i64>() + rake as i64 != 0 {
            return Err("settlement mismatch".into());
        }
        emit(&mut out, json!({"id":c, "button":7, "deck":deal.deck.as_slice(),"stacks":game.stacks,
            "actions":actions,"actors":actors,"sources":sources,"net":net,"rake":rake}))?;
    }
    out.flush()?;
    Ok(())
}
