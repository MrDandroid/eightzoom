"""Build the diagnostic main from the actual V6 evaluation loop without altering the release."""
from pathlib import Path
import hashlib
import sys
D = Path(__file__).resolve().parent
repo = Path(sys.argv[1]).resolve()
crate = repo/'learning/zoom8_mccfr'
src = (crate/'src/bin/evaluate.rs').read_text('utf8').split('#[cfg(test)]',1)[0]
def rep(before, after):
    global src
    assert src.count(before)==1,before
    src=src.replace(before,after)
def section(start,end,new):
    global src
    a=src.index(start); b=src.index(end,a+len(start))
    src=src[:a]+new+src[b:]

rep('    decisions: [u64; 4],','''    decisions: [u64; 4],
    support_by_field_street: [[[u64;4];4];3],
    common_different: [[u64;4];3],
    common_l1_sum: [[f64;4];3],
    late_used_by_field_street: [[[u64;4];4];3],''')
section('fn use_positive_preflop_regrets(', 'const FIELD_NAMES:', (D/'joint_decision.rs').read_text('utf8'))
rep('    arm: Arm<\'_>,','    arm: Arm<\'_>,')
rep('                            options.unknown_for_street(state.street()),\n                            options.regret_checkpoint.as_ref(),\n','')
rep('"unknown_policy_applies":matches!(arm,Arm::Model(_)),', '''"unknown_policy_applies":true,
        "support_by_field_street":d.support_by_field_street,
        "late_used_by_field_street":d.late_used_by_field_street,
        "both_different_sampled_actions_by_field_street":d.common_different,
        "both_l1_distance_sum_by_field_street":d.common_l1_sum,''')
section('    if args.len() < 6 {','    let mut options =', '''    if args.len() != 8 {
        return Err("usage: overlap_eval CONFIG BUCKETS CLUSTERS DECK_SEED OUT_JSONL EARLY_7M_POLICY LATE_100M_POLICY".into());
    }
''')
rep('    if config.game.players != 8 || config.game.bb != 200 {','''    if options.unknown != UnknownPolicy::Uniform || options.preflop_unknown != UnknownPolicy::Uniform || options.trace_path.is_some() {
        return Err("diagnostic requires frozen uniform fallback and no trace overrides".into());
    }
    if config.format != mixed::FORMAT_V6 || config.game.players != 8 || config.game.bb != 200 {''')
rep('    write_row(&mut out, protocol)?;', '''    protocol["scope"] = json!("Full-hand intervention on common positive export hits, random fallback unchanged; only Hero policy varies");
    protocol["arms"] = json!(Mode::ALL.map(Mode::label));
    protocol["support_order"] = json!(["both","early_only","late_only","neither"]);
    protocol["support_basis"] = json!("Each visited Hero state queried on both models with same abstract key, card bucket, menu and sampling uniform; usable means matched action count and at least one strictly positive legal export weight");
    let cfg_hash = file_hash(Path::new(&args[1]))?;
    for (path, iteration) in [(&args[6],7_000_000),(&args[7],100_000_000)] {
        let meta: Value = serde_json::from_reader(File::open(format!("{path}.export.json"))?)?;
        let correct_stage = meta["iteration"] == iteration || (iteration == 7_000_000 && meta["iteration"] == 98_952_000);
        if !correct_stage || meta["seed"] != protocol["configuration"]["seed"] ||
            meta["config_sha256"].as_str() != Some(&cfg_hash) {
            return Err("checkpoint stage, seed or config binding mismatch".into());
        }
    }
    write_row(&mut out, protocol)?;''')
section('    for path in &args[6..] {\n        eprintln!', '    out.get_ref().sync_all()?;', '''    let early = model_io::load(Path::new(&args[6]), 0, 0)?;
    let late = model_io::load(Path::new(&args[7]), 0, 0)?;
    for mode in Mode::ALL {
        run_arm(&mut out, mode.label(), Arm { mode, early: &early, late: &late },
                &config, &tables, clusters, seed, &mut options)?;
    }
    for path in &args[6..] {
        verify_model_hash(Path::new(path), &model_sha256[path])?;
        write_row(&mut out, json!({"type":"model_integrity","arm":path,
              "sha256":model_sha256[path],"unchanged_after_evaluation":true}))?;
    }
''')
(D/'src/main.rs').write_text(src,encoding='utf8')
base = (D.parents[1]/'v6-fallback-price-20261205/driver/Cargo.toml').read_text('utf8')
(D/'Cargo.toml').write_text(base.replace('v6_fallback_diagnostic','overlap_eval'),encoding='utf8')
print('baseline evaluator SHA256',hashlib.sha256((crate/'src/bin/evaluate.rs').read_bytes()).hexdigest())
