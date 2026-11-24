//! Auxiliary visible-card bucket audit. No policy access, sampling, or network.
use abstraction::tables::BucketTables;
use iso::HandIndexer;
use serde_json::{json, Value};
use std::{fs::File, io::{self, BufRead, BufReader, Write}, path::Path};

fn bad(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
fn cards(value: &Value, name: &str) -> io::Result<Vec<u8>> {
    value.as_array().ok_or_else(|| bad(format!("{name} must be an array")))?.iter()
        .map(|x| x.as_u64().filter(|&x| x < 52).map(|x| x as u8)
             .ok_or_else(|| bad(format!("{name} has invalid card"))))
        .collect()
}
fn run() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 { return Err(bad("usage: bucket_audit BUCKETDIR INPUT_JSONL")); }
    let tables = BucketTables::load(Path::new(&args[0]))?;
    let indexers = [HandIndexer::new(&[2,3]), HandIndexer::new(&[2,4]), HandIndexer::new(&[2,5])];
    let input = BufReader::new(File::open(&args[1])?);
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut counts = [0usize;4];
    for (line_number,line) in input.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() { continue; }
        let row: Value = serde_json::from_str(&line).map_err(|e| bad(format!("line {}: {e}",line_number+1)))?;
        if row["event"] != "result" { continue; }
        let hole = cards(&row["hole"],"hole")?;
        let board = cards(&row["board"],"board")?;
        if hole.len()!=2 { return Err(bad("hole must have exactly two cards")); }
        let street=match board.len() {0=>0,3=>1,4=>2,5=>3,_=>return Err(bad("invalid visible board length"))};
        if row["street"].as_u64()!=Some(street as u64) { return Err(bad("visible board/street mismatch")); }
        let mut visible=hole.clone(); visible.extend_from_slice(&board);
        let mut seen=0u64;
        for &c in &visible { if seen & (1u64<<c)!=0 { return Err(bad("duplicate visible card")); } seen|=1u64<<c; }
        let native_bucket=tables.bucket([hole[0],hole[1]],&board);
        let original=row["bucket"].as_u64().ok_or_else(||bad("missing recorded native bucket"))?;
        if original!=native_bucket as u64 {return Err(bad(format!("native bucket changed at {}",row["id"])));}
        let (table,index)=if street==0 {(Value::Null,Value::Null)} else {
            (json!(["flop.u16","turn.u16","river.u16"][street-1]),json!(indexers[street-1].index_last(&visible)))
        };
        let byte_offset=index.as_u64().map(|i|i*2);
        writeln!(out,"{}",json!({"event":"bucket_audit","id":row["id"],"hand":row["hand"],"ply":row["ply"],"seat":row["seat"],"street":street,
            "hole":hole,"board":board,"table":table,"index":index,"byte_offset":byte_offset,
            "native_bucket":native_bucket,"recorded_native_bucket":original,"native_match":true}))?;
        counts[street]+=1;
    }
    writeln!(out,"{}",json!({"event":"bucket_audit_summary","records":counts.iter().sum::<usize>(),"counts_by_street":counts,"buckets":tables.buckets,"policy_queries":0,"network_bytes":0}))?;
    out.flush()
}
fn main() { if let Err(e)=run() {eprintln!("bucket_audit: {e}");std::process::exit(1);} }
