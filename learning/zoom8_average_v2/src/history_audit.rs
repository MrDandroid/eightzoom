//! Read-only old/new history comparison. No Trainer::run; outputs are immutable.
use serde_json::{json, Value};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use zoom8_average_v2::{
    lazy_average::{
        disk_history::{self, Writer},
        temporal::{Archive, Builder},
        LazyAverage,
    },
    Profile,
};
use zoom8_mccfr::game::{abstract_actions, Action, ActionList, State};
fn publish(path: &Path, value: &Value) -> Result<(), Box<dyn std::error::Error>> {
    let mut f = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut f, value)?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    Ok(())
}
fn paths(p: &Profile) -> Vec<(Vec<usize>, usize)> {
    let mut state = State::new(&p.game);
    let hero = state.to_act().unwrap();
    let mut menu = ActionList::new();
    let mut path = vec![];
    let mut result = vec![(vec![], hero)];
    for step in 0..32 {
        if state.is_terminal() || state.street() != zoom8_mccfr::game::Street::Preflop {
            break;
        }
        abstract_actions(&state, &p.sizing, &mut menu);
        let index = if step == 1 {
            menu.as_slice()
                .iter()
                .position(|a| matches!(a, Action::RaiseTo(_)))
                .unwrap_or(1)
        } else {
            menu.as_slice()
                .iter()
                .position(|a| *a == Action::CheckCall)
                .unwrap()
        };
        state.apply(menu.get(index));
        path.push(index);
        if state.to_act() == Some(hero) {
            result.push((path, hero));
            break;
        }
    }
    result
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("history_audit legacy|import|disk MANIFEST OUT".into());
    }
    let mode = &args[1];
    let source = Path::new(&args[2]);
    let out = PathBuf::from(&args[3]);
    fs::create_dir_all(&out)?;
    let mut m: Value = serde_json::from_reader(File::open(source)?)?;
    let p: Profile = serde_json::from_value(m["profile"].clone())?;
    let record = &m["storage_archive"];
    let archive = Path::new(record["path"].as_str().ok_or("history path")?);
    let hash = record["sha256"].as_str().ok_or("SHA")?;
    if disk_history::sha_file(archive)? != hash {
        return Err("source history changed".into());
    }
    let frames = m["snapshots"].as_array().ok_or("snapshots")?.len();
    let start = Instant::now();
    if mode == "import" {
        let mut w = Writer::import_legacy(
            archive,
            hash,
            &p,
            &out.join("parts"),
            disk_history::WINDOW,
            disk_history::CACHE_BYTES,
        )?;
        for (i, s) in m["snapshots"].as_array().unwrap().iter().enumerate() {
            if w.frame_sha(i) != s["sha256"].as_str() {
                return Err("import source lineage".into());
            }
        }
        let dest = out.join("history.json");
        let report = w.save_new(&dest)?;
        m["storage_archive"] = json!({"path":fs::canonicalize(&dest)?,"sha256":disk_history::sha_file(&dest)?,"format":disk_history::FORMAT,"verified_snapshots":frames,"physical_bytes":report.physical_bytes,"cache_limit_bytes":disk_history::CACHE_BYTES,"segments":report.segments,"window_frames":disk_history::WINDOW});
        publish(&out.join("manifest.json"), &m)?;
        fs::copy(
            source.parent().ok_or("source parent")?.join("config.json"),
            out.join("config.json"),
        )?;
        publish(
            &out.join("import.json"),
            &json!({"status":"passed","frames":frames,"seconds":start.elapsed().as_secs_f64(),"report":report,"iterations":0,"source_manifest_sha256":disk_history::sha_file(source)?}),
        )?;
        return Ok(());
    }
    let _builder;
    let lazy = if mode == "legacy" {
        let a = Archive::load(archive, &p, 4 * 1024 * 1024 * 1024)?;
        _builder = Some(Builder::resume(&a)?);
        LazyAverage::from_archive(a, &p, frames)?
    } else if mode == "disk" {
        _builder = None;
        let index = out.join("history.json");
        LazyAverage::load_segmented(
            &index,
            &disk_history::sha_file(&index)?,
            &p,
            disk_history::CACHE_BYTES,
            frames,
        )?
    } else {
        return Err("unknown audit mode".into());
    };
    let restore_seconds = start.elapsed().as_secs_f64();
    std::thread::sleep(std::time::Duration::from_secs(3));
    let mut output = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(out.join(format!("{mode}-queries.jsonl")))?,
    );
    let mut latency = vec![];
    let mut count = 0;
    for (path, hero) in paths(&p) {
        for bucket in 0..169u8 {
            let t = Instant::now();
            let q = lazy.query(&path, hero, bucket)?;
            latency.push(t.elapsed().as_nanos() as u64);
            serde_json::to_writer(
                &mut output,
                &json!({"path":path,"hero":hero,"bucket":bucket,"query":q}),
            )?;
            output.write_all(b"\n")?;
            count += 1;
        }
    }
    output.flush()?;
    output.get_ref().sync_all()?;
    latency.sort_unstable();
    let at = |q: f64| latency[((latency.len() - 1) as f64 * q) as usize];
    publish(
        &out.join(format!("{mode}.json")),
        &json!({"status":"passed","frames":frames,"queries":count,"restore_seconds":restore_seconds,"total_seconds":start.elapsed().as_secs_f64(),"cache":lazy.history_cache_stats(),"latency_ns":{"p50":at(0.5),"p95":at(0.95),"p99":at(0.99),"max":latency.last()},"iterations":0}),
    )?;
    Ok(())
}
