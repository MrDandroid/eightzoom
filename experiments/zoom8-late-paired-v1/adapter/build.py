"""Build the diagnostic fast reader against the same engine and native evaluation loop."""
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT/"experiments/generated/zoom8-late-paired-v1-build"


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"unexpected evaluation source near {old!r}")
    return source.replace(old, new)


def build():
    BUILD.mkdir(parents=True, exist_ok=True)
    upstream = ROOT/"learning/zoom8_average_v2"
    packages = {"zoom8_average_v2": upstream, "zoom8_mccfr": ROOT/"learning/zoom8_mccfr",
                "blueprint": ROOT/"experiments/generated/sharingan-runtime-v1/upstream/sharingan-1/blueprint"}
    manifest = '[package]\nname="late_eval"\nversion="0.1.0"\nedition="2021"\n[workspace]\n[dependencies]\nserde_json="1"\nrayon="1.12"\n'
    for k, v in packages.items():
        manifest += f'{k}={{path="{v.as_posix()}"}}\n'
    (BUILD/"Cargo.toml").write_text(manifest, encoding="utf8")
    (BUILD/"src").mkdir(exist_ok=True)
    shutil.copyfile(HERE/"batch.rs", BUILD/"src/batch.rs")
    src = (upstream/"src/evaluate_growth.rs").read_text(encoding="utf8")
    src = replace(src, "fn main()->", "mod batch;\nfn main()->")
    src = replace(src, "let a:Vec<String>=std::env::args().collect();", """
    let args:Vec<String>=std::env::args().collect();
    if args.len()!=11 || args[6]!="--live-checkpoint" { return Err("need MANIFEST BUCKETS FRESH_N FRESH_SEED FRESH_OUT --live-checkpoint OLD_N OLD_SEED OLD_OUT OLD_ACK".into()); }
    let ready = format!("{}.ready", args[9]);
    if [&args[5], &args[9], &args[10], &ready].iter().any(|p| Path::new(p).exists()) {
        return Err("outputs and parity handshake must be new".into());
    }
    let a=args[..7].to_vec();""")
    src = replace(src, "    let mut out=BufWriter", """
    let mut cache = batch::Cache::new(&a[1])?;
    for historic in [true,false] {
    let mut a=args[..7].to_vec();
    if historic {a[3]=args[7].clone(); a[4]=args[8].clone(); a[5]=args[9].clone();}
    cache.prepare(&checkpoint, a[3].parse()?, a[4].parse()?)?;
    let mut out=BufWriter""")
    src = replace(src, "let q=lazy.query(&path,hero,u8::try_from(bucket)?)?;",
                  "let q=cache.get(&path,hero,u8::try_from(bucket)?)?;")
    src = replace(src, "out.flush()?;out.get_ref().sync_all()?;Ok(())", """
    out.flush()?;out.get_ref().sync_all()?;drop(out);
    if historic {
        OpenOptions::new().write(true).create_new(true).open(&ready)?.sync_all()?;
        while !Path::new(&args[10]).is_file() { std::thread::sleep(std::time::Duration::from_millis(200)); }
    }
    }
    Ok(())""")
    (BUILD/"src/main.rs").write_text(src, encoding="utf8")
    subprocess.run(["cargo","build","--offline","--release","--manifest-path", BUILD/"Cargo.toml"], check=True)


if __name__ == "__main__":
    build()
