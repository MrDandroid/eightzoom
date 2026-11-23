//! Isolated compact-abstraction pilot commands.
use crate::blueprint::{compact::{self, Arm, Policy, Training}, Profile};
use clap::{Args as ClapArgs, Subcommand};
use serde_json::{json, Value};
use std::{fs, path::{Path,PathBuf},time::{Duration,Instant}};
#[derive(ClapArgs)]
pub struct Args { #[command(subcommand)] operation:Operation }
#[derive(Subcommand)]
enum Operation {
    Selfplay {
        #[arg(long,required=true,num_args=1..,value_delimiter=',')] models:Vec<PathBuf>,
        #[arg(long,default_value_t=64,value_parser=clap::value_parser!(u64).range(1..=10000))] hands:u64,
        #[arg(long)] seed:u64,
        #[arg(long)] output:PathBuf,
    },
    Recall { #[arg(long)] output:PathBuf },
    Probes { #[arg(long)] hands:u64, #[arg(long)] seed:u64, #[arg(long)] output:PathBuf },
    Train {
        #[arg(long,value_enum)] arm:Arm, #[arg(long)] seed:u64,
        #[arg(long)] traversals:u64, #[arg(long,default_value_t=1200)] max_seconds:u64,
        #[arg(long,default_value_t=2000000)] max_nodes:usize,
        #[arg(long)] resume:Option<PathBuf>, #[arg(long)] checkpoint:PathBuf,
        #[arg(long)] policy:PathBuf, #[arg(long)] report:PathBuf,
    },
    Coverage { #[arg(long,required=true,num_args=1..,value_delimiter=',')] models:Vec<PathBuf>, #[arg(long)] probes:PathBuf, #[arg(long)] output:PathBuf },
    Inspect { #[arg(long)] model:PathBuf },
}
fn write(path:&Path,value:&Value)->Result<(),String>{
    let file=fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e|e.to_string())?;
    serde_json::to_writer_pretty(file,value).map_err(|e|e.to_string())
}
pub fn run(args:Args)->Result<(),String>{match args.operation {
    Operation::Selfplay{models,hands,seed,output}=>{
        let mut policies=Vec::new();let mut metadata=Vec::new();
        for path in models {
            let policy=Policy::load(&path,&Profile::default())?;
            let bytes=fs::read(&path).map_err(|e|e.to_string())?;
            let hash=ring::digest::digest(&ring::digest::SHA256,&bytes);
            let sha256=hash.as_ref().iter().map(|b|format!("{b:02x}")).collect::<String>();
            metadata.push(json!({"path":path,"sha256":sha256,"arm":policy.arm,"seed":policy.seed(),"timestamp":policy.completed()}));policies.push(policy);
        }
        let mut report=compact::historical_selfplay(&policies,hands,seed)?;report["models"]=json!(metadata);write(&output,&report)
    },
    Operation::Recall{output}=>write(&output,&compact::recall_audit()?),
    Operation::Probes{hands,seed,output}=>write(&output,&json!({"format":compact::FORMAT,"profile":Profile::default(),"behavior_recipe":"public-three-profile-v1","hands":hands,"seed":seed,"probes":compact::generate_probes(hands,seed)?})),
    Operation::Train{arm,seed,traversals,max_seconds,max_nodes,resume,checkpoint,policy,report}=>{
        if policy.exists()||report.exists(){return Err("immutable policy/report output exists".into());}
        let mut train=match resume{Some(path)=>Training::load(&path,arm,seed)?,None=>Training::new(arm,seed)?};
        let deadline=Instant::now().checked_add(Duration::from_secs(max_seconds)).ok_or("invalid deadline")?;
        let result=train.train(traversals,max_nodes,Some(deadline));train.save(&checkpoint)?;train.export(&policy)?;write(&report,&result)
    },
    Operation::Inspect{model}=>{let p=Policy::load(&model,&Profile::default())?;println!("{}",json!({"format":compact::FORMAT,"arm":p.arm,"seed":p.seed(),"completed":p.completed(),"rows":p.nodes(),"profile":p.profile()}));Ok(())},
    Operation::Coverage{models,probes,output}=>{
        let document:Value=serde_json::from_slice(&fs::read(probes).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        if document["profile"]!=serde_json::to_value(Profile::default()).map_err(|e|e.to_string())?{return Err("probe profile mismatch".into());}
        let rows=document["probes"].as_array().ok_or("missing probes")?;
        let mut reports=Vec::new();
        for path in models {let p=Policy::load(&path,&Profile::default())?;let mut total=[0f64;4];let mut found=[0f64;4];let mut entropy=[0f64;4];let mut decisions=Vec::new();
            for row in rows{let street=row["context"]["street"].as_u64().ok_or("street missing")? as usize;if street>3{return Err("invalid probe street".into());}let weight=row["perstreet_weight"].as_f64().or_else(||row["weight"].as_f64()).ok_or("missing probe weight")?;let(ps,learned)=p.probe_probabilities(row)?;total[street]+=weight;if learned{found[street]+=weight;}entropy[street]+=weight*ps.iter().filter(|&&v|v>0.).map(|v|-v*v.ln()).sum::<f64>();decisions.push(json!({"cluster_id":row["cluster_id"],"probabilities":ps,"learned":learned}));}
            reports.push(json!({"path":path,"arm":p.arm,"seed":p.seed(),"completed":p.completed(),"weighted_total_by_street":total,"weighted_found_by_street":found,"weighted_entropy_by_street":entropy,"decisions":decisions}));
        }write(&output,&json!({"format":"compact-coverage-v1","models":reports}))
    },
}}
