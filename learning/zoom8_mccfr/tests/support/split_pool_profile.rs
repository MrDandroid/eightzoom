//! Isolate cold real-index migrations from concurrent training, I/O and pool startup.
use super::*;

fn topology() -> Vec<Vec<usize>> {
    let mut sockets = std::collections::BTreeMap::<usize,Vec<usize>>::new();
    for entry in std::fs::read_dir("/sys/devices/system/cpu").unwrap().flatten() {
        let name = entry.file_name();
        let Some(id) = name.to_str().and_then(|n| n.strip_prefix("cpu")).and_then(|n| n.parse::<usize>().ok()) else { continue };
        let package: usize = std::fs::read_to_string(entry.path().join("topology/physical_package_id")).unwrap().trim().parse().unwrap();
        sockets.entry(package).or_default().push(id);
    }
    let mut v: Vec<_> = sockets.into_values().collect();
    assert_eq!(v.len(),2);
    for s in &mut v {s.sort();assert_eq!(s.len(),112);}
    v
}

fn pin(id: usize) {
    unsafe {
        let mut mask: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(id,&mut mask);
        assert_eq!(libc::sched_setaffinity(0,std::mem::size_of_val(&mask),&mask),0);
    }
}

fn usage() -> [f64;4] {
    unsafe {
        let mut r: libc::rusage = std::mem::zeroed();
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF,&mut r),0);
        let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
        [seconds(r.ru_utime),seconds(r.ru_stime),r.ru_minflt as f64,r.ru_majflt as f64]
    }
}

pub(super) fn run(trainer: &mut Trainer<'_,Tables>, dir: &Path) {
    let sockets=topology();
    let modes = [(1,false),(8,false),(32,false),(112,false),(112,true),(224,true)];
    let ids = |n:usize,dual:bool| -> Vec<usize> {
        if dual { sockets.iter().flat_map(|s| s.iter().copied().step_by(112/(n/2))).collect() }
        else { (0..n).map(|i| sockets[0][i*112/n]).collect() }
    };
    let store=std::sync::Arc::get_mut(&mut trainer.store).unwrap();
    let width=store.online_index_plan_for_key(1).unwrap().added_capacity;
    let roots=store.index_capacity()/width;
    assert_eq!(roots,32,"diagnostic requires 32 initially populated equal-width leaves");
    let mut results=Vec::new();
    for round in 0..4 {
        for h in 0..modes.len() {
            let which=if round%2==0 {h} else {modes.len()-1-h};
            let (n,dual)=modes[which];
            let cpus=ids(n,dual);
            assert_eq!(cpus.len(),n);
            let pool=rayon::ThreadPoolBuilder::new().num_threads(n).start_handler(move|i|pin(cpus[i])).build().unwrap();
            pool.broadcast(|_| std::hint::black_box(()));
            let id=((round*modes.len()+h)*13)%roots;
            let key=((id as u64)<<(64-roots.ilog2()))|1;
            let plan=store.online_index_plan_for_key(key).unwrap();
            assert_eq!(plan.splits,1);
            assert_eq!(plan.added_capacity,width);
            let (ram,disk)=disk_live::resources(dir).unwrap();
            assert!(ram>online_growth::RAM_FLOOR+plan.peak_bytes && disk>disk_live::DISK_FLOOR);
            std::thread::sleep(Duration::from_millis(20));
            let before=usage();let start=Instant::now();
            pool.install(||store.grow_online_index(&plan)).unwrap();
            let wall=start.elapsed().as_secs_f64();let after=usage();
            let r=json!({"phase":"pool_split","round":round,"threads":n,"both_sockets":dual,"root":id,"width":width,
                "wall":wall,"user":after[0]-before[0],"sys":after[1]-before[1],"minor":after[2]-before[2],"major":after[3]-before[3]});
            event(r.clone());results.push(r);
            drop(pool);
        }
    }
    write_new(&dir.join("speed-gate.json"),&json!({"profile":results,"roots":roots,"width":width}));
}
