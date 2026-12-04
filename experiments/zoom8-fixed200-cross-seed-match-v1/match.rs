// The build prepends the audited compact query, Table::play and settlement checks.
use rayon::prelude::*;

struct RotationBlock {
    net: [[i64; 8]; 8],
    rake: [u64; 8],
    counts: Counts,
    trace: Option<Value>,
}

fn play_rotations(table: &Table, seed: u64, cluster: u64) -> Res<RotationBlock> {
    let deal = Deal::random(&mut Rng::new(mix(seed ^ mix(cluster))));
    let mut net = [[0; 8]; 8];
    let mut rake = [0; 8];
    let mut counts = [[[0; 3]; 4]; 2];
    let mut paths = Vec::new();
    for hero in 0..8 {
        let result = table.play(seed, cluster, &deal, 1 << hero, cluster < 8, &mut counts)?;
        net[hero] = result.net;
        rake[hero] = result.rake;
        if cluster < 8 {
            paths.push(result.trace);
        }
    }
    let trace = (cluster < 8).then(|| json!({
        "type":"cluster", "cluster":cluster, "deck":deal.deck.as_slice(),
        "trace":paths, "net":net, "rake":rake
    }));
    Ok(RotationBlock { net, rake, counts, trace })
}

fn main() -> Res<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 5 {
        return Err("HERO_SPEC OPPONENT_SPEC PROTOCOL TRACE OUTPUT".into());
    }
    let hero = doc(Path::new(&args[0]))?;
    let opponent = doc(Path::new(&args[1]))?;
    let protocol_path = Path::new(&args[2]);
    let protocol = doc(protocol_path)?;
    let allowed_seeds = protocol["training_seeds"].as_array().ok_or("training seeds")?;
    let allowed_stages = protocol["iterations"].as_array().ok_or("iterations")?;
    if hero["training_seed"] == opponent["training_seed"]
        || [&hero, &opponent].iter().any(|s| !allowed_seeds.contains(&s["training_seed"]) || !allowed_stages.contains(&s["stage"]))
        || ["game", "sizing", "buckets", "bucket_hashes"].iter().any(|k| hero[*k] != opponent[*k]) {
        return Err("unmatched game settings or invalid cross-seed assignment".into());
    }
    let hero_policy = load_compact(&hero)?;
    let opponent_policy = load_compact(&opponent)?;
    let game = serde_json::from_value(hero["game"].clone())?;
    let sizing = serde_json::from_value(hero["sizing"].clone())?;
    let seed = protocol["evaluation"]["deck_seed"].as_u64().ok_or("deck seed")?;
    let clusters = protocol["evaluation"]["clusters"].as_u64().ok_or("clusters")?;
    if clusters == 0 { return Err("empty evaluation".into()); }
    // Table::play selects its late slot for the sole set bit and early for the other seats.
    let table = Table { late: &hero_policy, early: &opponent_policy, game: &game, sizing: &sizing };
    let mut ledger = BufWriter::new(OpenOptions::new().create_new(true).write(true).open(&args[4])?);
    // Store trace in memory (~100 KiB) so a crash never publishes a partial trace.
    let mut evidence = vec![json!({
        "type":"header", "hero_seed":hero["training_seed"], "opponent_seed":opponent["training_seed"],
        "hero_iteration":hero["stage"], "opponent_iteration":opponent["stage"],
        "hero_sha256":hero["model_sha256"], "opponent_sha256":opponent["model_sha256"],
        "game":game, "sizing":sizing, "deck_seed":seed, "clusters":clusters,
        "protocol_sha256":digest(protocol_path)?
    })];
    let mut totals: Counts = [[[0; 3]; 4]; 2];
    // Indexed parallel collection preserves ascending cluster order in the ledger.
    for begin in (0..clusters).step_by(1024) {
        let end = (begin + 1024).min(clusters);
        let blocks: Vec<_> = (begin..end).into_par_iter()
            .map(|c| play_rotations(&table, seed, c).map_err(|e| e.to_string())).collect();
        for block in blocks {
            let block = block?;
            for seat in 0..8 {
                for net in block.net[seat] { ledger.write_all(&i32::try_from(net)?.to_le_bytes())?; }
                ledger.write_all(&i32::try_from(block.rake[seat])?.to_le_bytes())?;
            }
            for (side, side_counts) in totals.iter_mut().zip(block.counts) {
                for (street, street_counts) in side.iter_mut().zip(side_counts) {
                    for (value, count) in street.iter_mut().zip(street_counts) { *value += count; }
                }
            }
            if let Some(trace) = block.trace { evidence.push(trace); }
        }
    }
    ledger.flush()?;
    ledger.get_ref().sync_all()?;
    evidence.push(json!({"type":"summary", "complete_hands":8*clusters, "illegal":0,
        "settlement_errors":0, "support":totals}));
    let trace = Path::new(&args[3]);
    let staged_trace = Path::new(&args[4]).with_extension("trace.tmp");
    let mut output = BufWriter::new(OpenOptions::new().create_new(true).write(true).open(&staged_trace)?);
    for record in evidence { row(&mut output, record)?; }
    output.flush()?;
    output.get_ref().sync_all()?;
    drop(output);
    if trace.exists() {
        if digest(trace)? != digest(&staged_trace)? { return Err("existing trace differs".into()); }
        std::fs::remove_file(&staged_trace)?;
    } else {
        std::fs::rename(&staged_trace, trace)?;
    }
    Ok(())
}
