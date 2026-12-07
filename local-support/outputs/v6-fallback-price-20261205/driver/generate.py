"""Materialize a standalone paired diagnostic from the existing evaluator without touching it."""
from pathlib import Path
import shutil
import hashlib
import sys
import re

project = Path(__file__).resolve().parents[1]
repo = Path(sys.argv[1]).resolve()
crate = repo / "learning/zoom8_mccfr"
base = crate / "src/bin/evaluate.rs"
target = project / "driver/src/main.rs"
src = base.read_text("utf-8").split("#[cfg(test)]", 1)[0]
def replace(before, after):
    global src
    assert src.count(before) == 1, before
    src = src.replace(before, after)
replace("use abstraction::tables::BucketTables;", '#[path = "support/sha_price.rs"] mod sha_price;\nuse abstraction::tables::BucketTables;')
replace("let choice = if actor == hero {", "let mut choice = if actor == hero {")
replace("                    let index = choice.index;", """                    if actor == hero && state.street() == Street::Preflop
                        && matches!(choice.source, Source::Missing | Source::Empty)
                    {
                        let uniform_idx = choice.index;
                        let (price_idx, equity) = sha_price::choose_with_equity(&state, menu);
                        if price_idx >= menu.len() || !equity.is_finite() || !(0.0..=1.0).contains(&equity) {
                            return Err("invalid equity or heuristic menu index".into());
                        }
                        if label == "v6_sha_price" {
                            choice.index = price_idx;
                            choice.weights = Some((0..menu.len()).map(|i| (i == price_idx) as u8 as f32).collect());
                        }
                        let mut event = visible_decision(&state, hero, &hist, menu, &choice, u);
                        event["type"] = json!("preflop_fallback");
                        event["arm"] = json!(label);
                        event["field"] = json!(FIELD_NAMES[field]);
                        event["cluster"] = json!(cluster);
                        event["step"] = json!(steps);
                        event["query_key"] = json!(config.key(&state, &hist));
                        event["uniform_index"] = json!(uniform_idx);
                        event["price_index"] = json!(price_idx);
                        event["uniform_action"] = json!(menu[uniform_idx]);
                        event["price_action"] = json!(menu[price_idx]);
                        event["equity"] = json!(equity);
                        write_row(out, event)?;
                    }
                    let index = choice.index;""")
# Source totals still recorded using the original d.source_actions counter. Avoid collecting and
# serializing the full per-key query distribution, which is unused in this fallback comparison.
start = src.index("            *d.queries")
end = src.index("            match result.source", start)
src = src[:start] + src[end:]
replace("    if args.len() < 6 {", "    if args.len() != 7 {")
replace("    let config: Config = ", """    if options.unknown != UnknownPolicy::Uniform || options.preflop_unknown != UnknownPolicy::Uniform {
        return Err("expected unchanged uniform fallback settings before the diagnostic override".into());
    }
    let config: Config = """)
replace("    let clusters: u64 = args[3].parse()?;", """    if config.format != mixed::FORMAT_V6 { return Err("expected frozen V6 config".into()); }
    let clusters: u64 = args[3].parse()?;""")
replace("    write_row(&mut out, protocol)?;", """    protocol["scope"] = json!("fixed V6; only Hero preflop missing or all-zero vectors change; both arms play normal V6 elsewhere");
    protocol["diagnostic_arms"] = json!(["v6_uniform", "v6_sha_price"]);
    write_row(&mut out, protocol)?;""")
replace("            path,\n            Arm::Model(&model),", "            \"v6_uniform\",\n            Arm::Model(&model),")
replace("        verify_model_hash(Path::new(path), &model_sha256[path])?;", """        run_arm(&mut out, "v6_sha_price", Arm::Model(&model),
                &config, &tables, clusters, seed, &mut options)?;
        verify_model_hash(Path::new(path), &model_sha256[path])?;""")
replace('"unknown_policy":options.unknown.name(),"preflop_unknown_policy":options.preflop_unknown.name(),"unknown_policy_applies":matches!(arm,Arm::Model(_)),','"unknown_policy":options.unknown.name(),"preflop_unknown_policy":if label == "v6_sha_price" {"sha_price"} else {"uniform"},"unknown_policy_applies":matches!(arm,Arm::Model(_)),')
start = src.index('    run_arm(\n        &mut out,\n        "uniform",')
end = src.index('    out.get_ref().sync_all()?;',start)
src = src[:start] + src[end:]
target.write_text(src, encoding="utf-8")
(root := project / "driver").mkdir(exist_ok=True)
manifest = (crate / "Cargo.toml").read_text("utf-8").replace('name = "zoom8_mccfr"','name = "v6_fallback_diagnostic"')
manifest = re.sub(r'path = "(\.\./[^"]+)"', lambda m: 'path = "'+(crate / m.group(1)).resolve().as_posix()+'"', manifest)
manifest = manifest.replace('[dependencies]','[dependencies]\nzoom8_mccfr = { path = "' + crate.as_posix() + '" }')
(root / "Cargo.toml").write_text(manifest, encoding="utf-8")
print("base evaluator sha256",hashlib.sha256(base.read_bytes()).hexdigest())
print("diagnostic src SHA256", hashlib.sha256(target.read_bytes()).hexdigest())
