mod evaluation;
mod storage;
mod training;

use serde::Deserialize;
use serde_json::{json, Value};
use std::{fs::File, io, path::{Path, PathBuf}, time::Instant};
use storage::{Arm, Store};
use zoom8_mccfr::{game::{BetSizing, GameConfig}, mixed, sha_abstraction::tables::BucketTables};

#[derive(Deserialize)]
struct Config {
    format: String,
    game: GameConfig,
    sizing: BetSizing,
    buckets: PathBuf,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [mode, config_path, base, name, from, to, input, output, threads] = args.as_slice()
        else {return Err("mode config base arm start end input output threads required".into())};
    let arm = match name.as_str() {
        "reject" => Arm::Reject, "shared" => Arm::Shared, _ => return Err("invalid arm".into())
    };
    let start: u64 = from.parse()?;
    let end: u64 = to.parse()?;
    let threads: usize = threads.parse()?;
    let base = Path::new(base);
    let output = Path::new(output);
    let conf: Config = serde_json::from_reader(File::open(config_path)?)?;
    if conf.format != mixed::FORMAT_V7 {return Err("wrong V7 format".into())}
    let p: Value = serde_json::from_str(include_str!("../protocol.json"))?;
    let tables = BucketTables::load(&conf.buckets)?;
    let load = Instant::now();
    let mut store = if mode == "warm" {
        if input != "-" || arm != Arm::Reject {return Err("invalid common prefix".into())}
        Store::open(base, arm, p["new_exact_capacity"].as_u64().unwrap() as usize)?
    } else {
        Store::restore(base, Path::new(input))?
    };
    let load_seconds = load.elapsed().as_secs_f64();
    store.set_arm(arm);
    if mode != "warm" && store.stats()["new_exact_rows"] != p["new_exact_capacity"] {
        return Err("exact directory did not saturate before branch".into());
    }
    let mut report = json!({"mode":mode,"arm":name,"load_seconds":load_seconds});
    match mode.as_str() {
        "warm" | "train" | "suffix" => {
            let stats = training::run(&conf.game,&conf.sizing,&tables,&store,start,end,threads)?;
            let counters = store.stats();
            if counters["new_exact_rows"] != p["new_exact_capacity"] {
                return Err("failed to saturate".into());
            }
            let timer = Instant::now();
            store.save(output)?;
            report["save_seconds"] = json!(timer.elapsed().as_secs_f64());
            report["training"] = stats;
            report["store"] = counters;
            // Deterministic continuation from a *live* parallel-trained terminal state.
            // Only a separate verifier will load that saved state and replay this probe.
            if mode == "train" && end == p["start"].as_u64().unwrap() + p["common_iterations"].as_u64().unwrap() + p["post_full_iterations_per_arm"].as_u64().unwrap() {
                training::run(&conf.game,&conf.sizing,&tables,&store,end,end+1,1)?;
                store.save(&output.with_extension("liveprobe"))?;
            }
        }
        "resave" => {store.save(output)?;}
        "eval" => {
            let timer = Instant::now();
            evaluation::run_arm_span(&conf.game,&conf.sizing,&tables,name,p["evaluation_deck_seed"].as_u64().unwrap(),
                start,end-start,threads,output,|state,hist,menu,bucket,_|{
                    let row = store.lookup(state,hist,menu,bucket,false)?;
                    Ok((row.regrets.map(|x|x.max(0) as f32),row.class))
                })?;
            report["eval_seconds"] = json!(timer.elapsed().as_secs_f64());
        }
        _=>return Err(io::Error::other("unknown pilot command").into())
    }
    println!("{}",serde_json::to_string(&report)?);
    Ok(())
}
