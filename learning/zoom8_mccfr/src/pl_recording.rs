//! Supplementary samples beyond opponent branches omitted by the base preflop average.
//! The formal recorder stores these counts separately from base averages and regrets.
use super::*;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::{Mutex, RwLock};

// The supplementary sampler has its own deterministic stream keyed by action
// slots. Keep that stream unchanged even when strategy lookup uses richer tokens.
#[derive(Clone, Copy)]
struct Prefix {
    strategy: HistKey,
    sampling: HistKey,
}
impl Prefix {
    fn child<B: Bucketer>(self, bucketer: &B, state: &State, menu: &ActionList, index: usize) -> Self {
        Self {
            strategy: bucketer.advance_history(state, self.strategy, menu, index),
            sampling: self.sampling.pushed(index),
        }
    }
}
type Node = (State, Prefix);
type Increments = HashMap<u64, [u64;2]>; // [all B-only own samples, samples with positive regret]
const BLOCK:u64 = 4096;

#[cfg(test)]
mod formal_ledger_tests {
    use super::*;
    use std::fs;

    #[test]
    fn extend_partitioned_ledger_keeps_stable_offsets_and_exact_counts() {
        let mut ledger = PlRecorder::formal();
        ledger.partition(32_768);
        assert!(ledger.add_partitioned(17, 123));
        assert!(ledger.partition_growth_peak_bytes(100_000) > 0);
        ledger.grow_partitions(100_000).unwrap();
        assert!(ledger.add_partitioned(17, 1));
        assert!(ledger.add_partitioned(99_999, 3));
        ledger.grow_partitions(100_000).unwrap();
        ledger.with_fill_counts(|counts| {
            assert_eq!(counts.len(), 2);
            assert_eq!(counts[&17], 124);
            assert_eq!(counts[&99_999], 3);
        });
    }

    #[test]
    fn partition_size_survives_racing_inserts_overflow_and_pruning() {
        let mut ledger = PlRecorder::formal();
        ledger.partition(1<<28);
        std::thread::scope(|scope| {
            for _ in 0..20 {
                scope.spawn(|| {
                    for k in 0..1024 { assert!(ledger.add_partitioned(k * 32768, 1)); }
                });
            }
        });
        assert!(ledger.add_partitioned(3, 1));
        assert!(!ledger.add_partitioned(3, u64::MAX));
        assert_eq!(ledger.fill_len(), 1025);
        ledger.discount_formal(0.5);
        assert_eq!(ledger.fill_len(), 1024);
        ledger.discount_formal(0.0);
        assert_eq!(ledger.fill_len(), 0);
    }

    #[test]
    fn partitioned_ledger_matches_serial_bytes_across_workers_and_discounts() {
        let mut ledger = PlRecorder::formal();
        let mut serial = PlRecorder::formal();
        let keys = [0, 1, 32767, 32768, (1<<27)-1, 1<<27, (1<<27)+(1<<21), (1<<35)-1];
        let initial = keys.into_iter().enumerate().map(|(i,k)| (k, (1u64<<36)+i as u64)).collect::<BTreeMap<_,_>>();
        for rec in [&mut ledger, &mut serial] {
            *rec.formal_counts.as_mut().unwrap().get_mut().unwrap()=initial.clone();
        }
        ledger.partition(1<<35);
        std::thread::scope(|scope| {
            for _ in 0..20 {
                scope.spawn(|| {
                    for _ in 0..50 {
                        for k in keys { assert!(ledger.add_partitioned(k, 3)); }
                    }
                });
            }
        });
        for v in serial.formal_counts.as_mut().unwrap().get_mut().unwrap().values_mut() { *v += 3000; }
        let root = std::env::temp_dir().join(format!("zoom8-bands-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        for i in 0..2 {
            assert_eq!(ledger.fill_len(), keys.len() as u64);
            let a=root.join(format!("plain-{i}")); let b=root.join(format!("bands-{i}"));
            assert_eq!(ledger.save_formal(&b).unwrap(),serial.save_formal(&a).unwrap());
            assert_eq!(fs::read(&b).unwrap(),fs::read(&a).unwrap());
            ledger.discount_formal(0.7);
            serial.discount_formal(0.7);
        }
        assert!(!ledger.add_partitioned(0, u64::MAX));
        ledger.with_fill_counts(|a|serial.with_fill_counts(|b|assert_eq!(a,b)));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn formal_checkpoint_retains_wide_counts_and_rejects_nonpreflop_addresses() {
        let store = Store::new(256);
        let preflop = store.infoset(15, 0, 2, 1, true);
        let flop = store.infoset(16, 0, 2, 1, false);
        let dir = std::env::temp_dir().join(format!("zoom8-fill-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("fill.bin");
        let large = 1u64 << 40;
        let bytes = |records: &[(u64,u64)]| {
            let mut data = b"Z8FILL1\0".to_vec();
            data.extend((records.len() as u64).to_le_bytes());
            for &(offset, count) in records {data.extend(offset.to_le_bytes()); data.extend(count.to_le_bytes());}
            data
        };
        let good = bytes(&[(preflop.offset, large), (preflop.offset + 1, 4)]);
        fs::write(&path, &good).unwrap();
        let mut ledger = PlRecorder::load_formal(&path, &store).unwrap();
        ledger.with_fill_counts(|counts| assert_eq!(counts[&preflop.offset], large));
        let saved = dir.join("saved.bin");
        ledger.save_formal(&saved).unwrap();
        assert_eq!(fs::read(&saved).unwrap(), good);
        ledger.partition(store.capacity());
        let exact = dir.join("reloaded.bin");
        ledger.save_formal(&exact).unwrap();
        assert_eq!(fs::read(&exact).unwrap(), good);
        assert!(ledger.add_partitioned(preflop.offset, 7));
        let next = dir.join("advanced.bin");
        ledger.save_formal(&next).unwrap();
        let again = PlRecorder::load_formal(&next, &store).unwrap();
        again.with_fill_counts(|c| {
            assert_eq!(c.len(), 2);
            assert_eq!(c[&preflop.offset], large + 7);
            assert_eq!(c[&(preflop.offset + 1)], 4);
        });
        for bad in [
            bytes(&[(flop.offset, 1)]), bytes(&[(preflop.offset + 2, 1)]),
            bytes(&[(preflop.offset, 0)]), bytes(&[(preflop.offset, 1), (preflop.offset, 2)]),
            good[..good.len()-1].to_vec(), [good.as_slice(), &[0]].concat(),
        ] {
            fs::write(&path,bad).unwrap();
            assert!(PlRecorder::load_formal(&path,&store).is_err());
        }
        fs::remove_dir_all(dir).unwrap();
    }
}

// Bands are contiguous in checkpoint order. Finer bands at the beginning
// keep the oldest, frequently revisited offsets off a single writer lock.
fn band(offset: u64) -> usize {
    if offset < (1 << 27) { (offset >> 15) as usize }
    else { 4096 + ((offset - (1 << 27)) >> 21) as usize }
}

type CountMap = BTreeMap<u64, u64>;
#[repr(align(64))]
#[derive(Default)]
struct Band(RwLock<CountMap>, AtomicU64);

pub struct PlRecorder {
    partitions: Option<Vec<Band>>,
    limit:u64,
    nodes:AtomicU64,
    counts:Mutex<Increments>,
    contexts:Mutex<Vec<(u64,usize,u64,f64,bool)>>,
    formal_counts: Option<RwLock<BTreeMap<u64,u64>>>,
}

impl PlRecorder {
    pub fn new(limit:u64)->Self {
        Self {partitions:None,limit,nodes:AtomicU64::new(0),counts:Mutex::default(),contexts:Mutex::default(),formal_counts:None}
    }

    /// Called only after validation and before publishing to the training pool.
    pub fn partition(&mut self, capacity: usize) {
        assert!(self.partitions.is_none() && capacity > 0);
        let mut parts: Vec<Band> = (0..=band((capacity-1) as u64)).map(|_|Band::default()).collect();
        let old = self.formal_counts.as_mut().expect("formal recorder required").get_mut().unwrap();
        for (k,v) in std::mem::take(old) {
            assert!((k as usize) < capacity);
            parts[band(k)].0.get_mut().unwrap().insert(k,v);
        }
        for p in &mut parts { *p.1.get_mut() = p.0.get_mut().unwrap().len() as u64; }
        self.partitions = Some(parts);
    }

    /// Additional memory if the directory has to move while the old one is still live.
    /// The maps' entries stay in their existing heap allocations.
    pub fn partition_growth_peak_bytes(&self, slots: usize) -> u64 {
        let Some(parts) = &self.partitions else { return 0 };
        let count = band(slots.saturating_sub(1) as u64) + 1;
        if count <= parts.capacity() { return 0; }
        (count as u64).saturating_mul(size_of::<Band>() as u64)
    }

    pub fn grow_partitions(&mut self, slots: usize) -> io::Result<()> {
        if let Some(parts) = &mut self.partitions {
            let count = band(slots.saturating_sub(1) as u64) + 1;
            if count > parts.len() {
                parts.try_reserve_exact(count - parts.len()).map_err(io::Error::other)?;
                parts.resize_with(count, Band::default);
            }
        }
        Ok(())
    }

    pub fn fill_len(&self) -> u64 {
        if let Some(parts) = &self.partitions {
            // Only read at a worker barrier. No writer lock traffic on guard checks.
            return parts.iter().map(|p|p.1.load(Relaxed)).sum();
        }
        self.with_fill_counts(|m|m.len() as u64)
    }

    fn add_partitioned(&self, key: u64, n: u64) -> bool {
        let part = &self.partitions.as_ref().unwrap()[band(key)];
        let mut guard = part.0.write().unwrap();
        let old = guard.entry(key).or_insert_with(|| {
            // Writers of one band are serialized by that band's lock.
            part.1.store(part.1.load(Relaxed) + 1, Relaxed);
            0
        });
        let Some(next) = old.checked_add(n) else { return false };
        *old = next;
        true
    }

    pub fn formal() -> Self {
        Self { formal_counts: Some(RwLock::default()), ..Self::new(u64::MAX) }
    }

    /// Hold a single read guard for a whole export, including parallel table scans.
    pub fn with_fill_counts<R>(&self, read: impl FnOnce(&BTreeMap<u64,u64>) -> R) -> R {
        // Compatibility for legacy analysis callers. Live training uses
        // fill_len and streaming save; offline export loads a plain ledger.
        if let Some(parts) = &self.partitions {
            let guards: Vec<_> = parts.iter().map(|p| p.0.read().unwrap()).collect();
            let map = guards.iter().flat_map(|m| m.iter().map(|(&k,&v)|(k,v))).collect();
            return read(&map);
        }
        let counts = self.formal_counts.as_ref().expect("formal recorder required").read().unwrap();
        read(&counts)
    }

    /// Stable action offsets come from the append-only arena. Ordered sparse serialization
    /// streams directly to disk and is independent of worker/merge order.
    pub fn save_formal(&self, path: &Path) -> io::Result<String> {
        if path.try_exists()? { return Err(io::Error::from(io::ErrorKind::AlreadyExists)); }
        let guards: Vec<_> = match &self.partitions {
            Some(parts) => parts.iter().map(|p| p.0.read().unwrap()).collect(),
            None => vec![self.formal_counts.as_ref().unwrap().read().unwrap()],
        };
        let len = guards.iter().map(|g| g.len() as u64).sum::<u64>();
        crate::checkpoint_io::verified_file(path, |file| {
            file.write_all(b"Z8FILL1\0")?;
            file.write_all(&len.to_le_bytes())?;
            for counts in &guards {
                for (&offset, &count) in counts.iter() {
                    file.write_all(&offset.to_le_bytes())?;
                    file.write_all(&count.to_le_bytes())?;
                }
            }
            Ok(())
        })
    }

    /// Only allocated preflop regret-action addresses are valid. The complete marker
    /// binds this sidecar and its corresponding raw store to the same checkpoint.
    pub fn load_formal(path: &Path, store: &Store) -> io::Result<Self> {
        let invalid = |msg| io::Error::new(io::ErrorKind::InvalidData,msg);
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut input = BufReader::new(file);
        let mut header = [0;16];
        input.read_exact(&mut header)?;
        let n = u64::from_le_bytes(header[8..].try_into().unwrap());
        if &header[..8] != b"Z8FILL1\0" || n > store.used_slots()
            || n.checked_mul(16).and_then(|v| v.checked_add(16)) != Some(size) {
            return Err(invalid("invalid preflop-fill header or file size"));
        }
        let mut counts = BTreeMap::new();
        let mut prev = None;
        let mut record = [0;16];
        for _ in 0..n {
            input.read_exact(&mut record)?;
            let offset = u64::from_le_bytes(record[..8].try_into().unwrap());
            let count = u64::from_le_bytes(record[8..].try_into().unwrap());
            if count == 0 || offset >= store.used_slots() || prev.is_some_and(|p| p >= offset) {
                return Err(invalid("invalid preflop-fill action offset, order or count"));
            }
            counts.insert(offset,count);
            prev = Some(offset);
        }
        if n != 0 {
            let found = AtomicU64::new(0);
            store.par_scan(0,store.table_len(),|_,slot| {
                if slot.with_avg {
                    let matched = counts.range(slot.offset..slot.offset + u64::from(slot.n_actions)).count();
                    if matched != 0 { found.fetch_add(matched as u64,Relaxed); }
                }
            });
            if found.load(Relaxed) != n { return Err(invalid("fill action outside a preflop action row")); }
        }
        Ok(Self { formal_counts: Some(RwLock::new(counts)), ..Self::new(u64::MAX) })
    }

    pub(super) fn discount_formal(&self, factor: f64) {
        if let Some(parts) = &self.partitions {
            parts.par_iter().for_each(|part| {
                let mut guard = part.0.write().unwrap();
                guard.retain(|_,n| {
                    *n = (*n as f64 * factor) as u64;
                    *n != 0
                });
                part.1.store(guard.len() as u64, Relaxed);
            });
        } else if let Some(counts) = &self.formal_counts {
            counts.write().unwrap().retain(|_,n| {
                *n = (*n as f64 * factor) as u64;
                *n != 0
            });
        }
    }

    #[cfg(test)]
    pub(super) fn extra_at(&self, offset:u64)->u64 {
        self.counts.lock().unwrap().get(&offset).map_or(0,|v|v[0])
    }

    pub fn write_evidence(&self, dest:&Path)->std::io::Result<serde_json::Value> {
        let counts=self.counts.lock().unwrap();
        let mut rows:Vec<_>=counts.iter().collect();
        rows.sort_unstable_by_key(|(ptr,_)|**ptr);
        let mut data=BufWriter::new(File::create_new(dest.join("extra-actions.bin"))?);
        data.write_all(b"V5PLX01\0")?;
        for (ptr,counts) in &rows {
            for n in [**ptr,counts[0],counts[1]] {data.write_all(&n.to_le_bytes())?;}
        }
        data.flush()?;
        let mut contexts=self.contexts.lock().unwrap().clone();
        contexts.sort_unstable_by_key(|r|(r.0,r.1));
        serde_json::to_writer(BufWriter::new(File::create_new(dest.join("contexts.json"))?),&contexts)?;
        Ok(serde_json::json!({"extra_nodes":self.nodes.load(Relaxed),"node_safety_limit":self.limit,
            "context_columns":["iteration_zero_based","player","b_only_nodes_inclusive_terminals","wall_seconds","complete"],
            "contexts":contexts.len(),"complete_contexts":contexts.iter().filter(|r|r.4).count(),
            "distinct_extra_action_slots":rows.len(),"extra_samples":rows.iter().map(|r|r.1[0]).sum::<u64>(),
            "extra_samples_with_positive_regret":rows.iter().map(|r|r.1[1]).sum::<u64>(),
            "max_extra_count":rows.iter().map(|r|r.1[0]).max().unwrap_or(0),
            "extra_file":"V5PLX01-NUL followed by sorted little-endian u64 triples (regret slot offset + action, samples, positive-regret samples)"}))
    }

    pub fn apply_to(&self,store:&Store) {
        let counts=self.counts.lock().unwrap();
        let applied=AtomicU64::new(0);
        store.par_scan(0,store.table_len(),|_,slot| {
            if slot.with_avg {
                for (a,cell) in store.avg(slot).iter().enumerate() {
                    if let Some(values)=counts.get(&(slot.offset + a as u64)) {
                        let total=u64::try_from(cell.load(Relaxed)).unwrap().checked_add(values[0]).unwrap();
                        cell.store(i32::try_from(total).expect("PL average counter cannot fit original V5 format"),Relaxed);
                        applied.fetch_add(1,Relaxed);
                    }
                }
            }
        });
        assert_eq!(applied.load(Relaxed) as usize,counts.len());
    }
}

#[derive(Default)]
struct Local { nodes:u64, counts: Increments }

struct Pass<'a> { ctx:&'a Ctx, player:usize, salt:u64, recorder:&'a PlRecorder }

impl<B:Bucketer> Trainer<'_,B> {
    /// On every common history use exactly V5's original random stream. Collect disjoint
    /// roots beyond zero-probability opponent actions and absent opponent rows, without
    /// reading any additional training RNG or changing regrets.
    fn paired_common(&self,st:State,hist:Prefix,pass:&Pass<'_>,rng:&mut Rng,extra:&mut impl FnMut(Node)) {
        let p=pass.player;
        if st.is_terminal() || st.is_folded(p) || st.street()!=Street::Preflop {return;}
        let actor=st.to_act().unwrap();
        let mut list=ActionList::new(); abstract_actions(&st,&self.sizing,&mut list);
        let n=list.len();
        let key=self.bucketer.history_key(&st,&hist.strategy,&self.sizing);
        let Some(slot)=self.store.lookup_shaped(key,pass.ctx.buckets[actor][0],n,true) else {
            if actor!=p {extra((st,hist));}
            return;
        };
        let mut weights=[0.;MAX_ACTIONS];
        self.store.strategy(slot,&mut weights[..n]);
        if actor==p {
            let a=rng.sample_weighted(&weights[..n]);
            if !self.record_base_action(slot,a) {return;}
            let next=hist.child(self.bucketer,&st,&list,a);
            let mut child=st;
            child.apply(list.get(a));
            self.paired_common(child,next,pass,rng,extra);
        } else {
            for (a,w) in weights[..n].iter().enumerate() {
                let next=hist.child(self.bucketer,&st,&list,a);
                let mut child=st.clone(); child.apply(list.get(a));
                if *w==0. {
                    extra((child,next));
                }else{
                    self.paired_common(child,next,pass,rng,extra);
                }
            }
        }
    }

    /// Expand all opponent actions. Missing own records are not allocated or credited.
    /// Own actions after divergence have a deterministic stream per full action history.
    fn extra_children(&self,st:State,hist:Prefix,pass:&Pass<'_>,local:&mut Local,mut push:impl FnMut(Node)) {
        local.nodes+=1;
        if pass.recorder.formal_counts.is_none() && local.nodes % BLOCK==0 {
            let visited=pass.recorder.nodes.fetch_add(BLOCK,Relaxed)+BLOCK;
            if visited>=pass.recorder.limit || self.deadline.is_some_and(|t|Instant::now()>=t) || self.bucketer.stop_before_batch() {
                self.resource_halt.store(true,Relaxed);
            }
        }
        let p=pass.player;
        if st.is_terminal() || st.street()!=Street::Preflop || st.is_folded(p) || st.hand().stack(p)==0 {return;}
        let mut list=ActionList::new(); abstract_actions(&st,&self.sizing,&mut list);
        let n=list.len();
        if st.to_act().unwrap()==p {
            let key=self.bucketer.history_key(&st,&hist.strategy,&self.sizing);
            let Some(slot)=self.store.lookup_shaped(key,pass.ctx.buckets[p][0],n,true) else {return};
            // Use one coherent read of all live regrets for both the weights and the
            // positive-evidence counter. The Store does the same regret matching.
            let mut weights=[0f32;MAX_ACTIONS];
            let positive = self.store.strategy_with_positive(slot, &mut weights[..n]);
            let mut rng=Rng::new(pass.salt ^ hist.sampling.key());
            let a=rng.sample_weighted(&weights[..n]);
            let record=local.counts.entry(slot.offset+a as u64).or_default();
            record[0]+=1;record[1]+=u64::from(positive);
            if local.counts.len() >= BLOCK as usize {
                if let Some(formal) = &pass.recorder.formal_counts {
                    self.merge_formal(pass.recorder, formal, &mut local.counts);
                }
            }
            let next=hist.child(self.bucketer,&st,&list,a);
            let mut child=st; child.apply(list.get(a));
            push((child,next));
        } else {
            for a in 0..n {
                let next=hist.child(self.bucketer,&st,&list,a);
                let mut child=st.clone();child.apply(list.get(a));push((child,next));
            }
        }
    }

    fn merge_formal(&self, recorder: &PlRecorder, formal:&RwLock<BTreeMap<u64,u64>>, delta:&mut Increments) {
        if delta.is_empty() {return;}
        if recorder.partitions.is_some() {
            for (offset, sample) in delta.drain() {
                if !recorder.add_partitioned(offset, sample[0]) {
                    self.average_full.store(true,Relaxed);
                    self.resource_halt.store(true,Relaxed);
                    break;
                }
            }
            return;
        }
        let mut counts = formal.write().unwrap();
        for (offset, sample) in delta.drain() {
            let count = counts.entry(offset).or_default();
            if let Some(next) = count.checked_add(sample[0]) { *count = next; } else {
                self.average_full.store(true,Relaxed);
                self.resource_halt.store(true,Relaxed);
                break;
            }
        }
    }

    fn commit_extra_local(&self,pass:&Pass<'_>,local:&mut Local)->u64 {
        if let Some(formal) = &pass.recorder.formal_counts {
            self.merge_formal(pass.recorder, formal, &mut local.counts);
            return local.nodes;
        }
        if pass.recorder.nodes.fetch_add(local.nodes % BLOCK,Relaxed)+local.nodes % BLOCK>=pass.recorder.limit {
            self.resource_halt.store(true,Relaxed);
        }
        let mut counts=pass.recorder.counts.lock().unwrap();
        for (k,v) in local.counts.drain() {
            let dest=counts.entry(k).or_default();dest[0]+=v[0];dest[1]+=v[1];
        }
        local.nodes
    }

    fn walk_extra(&self,pass:&Pass<'_>,mut frontier:VecDeque<Node>)->u64 {
        let mut local=Local::default();
        while frontier.len()<rayon::current_num_threads()*8 && !self.resource_halt.load(Relaxed) {
            let Some((state,hist))=frontier.pop_front() else {break};
            self.extra_children(state,hist,pass,&mut local,|child|frontier.push_back(child));
        }
        let head=self.commit_extra_local(pass,&mut local);
        // Keep stack and map allocations on the worker executing this split.
        // Nested tasks own their scratch. Never retain a borrow across a steal.
        let rest=frontier.into_par_iter().map_init(|| (Vec::new(), Local::default()), |(stack,local),root| {
            stack.clear();
            stack.push(root);
            local.nodes=0;
            debug_assert!(local.counts.is_empty());
            while !self.resource_halt.load(Relaxed) {
                let Some((state,hist))=stack.pop() else {break};
                self.extra_children(state,hist,pass,local,|child|stack.push(child));
            }
            let visited = self.commit_extra_local(pass,local);
            local.counts.clear(); // also discard pending work on fatal overflow
            visited
        }).sum::<u64>();
        head+rest
    }

    pub(super) fn paired_average(&self,root:State,hist:HistKey,ctx:&Ctx,player:usize,rng:&mut Rng,iter:u64) {
        if self.resource_halt.load(Relaxed) {return;}
        let started=Instant::now();
        let recorder=self.pl_recording.as_ref().unwrap();
        let pass=Pass {ctx,player,salt:extra_average_seed(self.seed,iter,player),recorder};
        let mut frontier=VecDeque::new();
        let mut visited=0;
        let queue_limit = (rayon::current_num_threads()*8).max(128);
        self.paired_common(root,Prefix { strategy: hist, sampling: hist },&pass,rng,&mut |node| {
            frontier.push_back(node);
            // A mature base can expose many divergence roots. Walk bounded batches
            // while the original traversal keeps its own, untouched random stream.
            if recorder.formal_counts.is_some() && frontier.len() >= queue_limit {
                visited += self.walk_extra(&pass,std::mem::take(&mut frontier));
            }
        });
        visited += self.walk_extra(&pass,frontier);
        if recorder.formal_counts.is_none() {
            recorder.contexts.lock().unwrap().push((iter,player,visited,started.elapsed().as_secs_f64(),!self.resource_halt.load(Relaxed)));
        }
    }
}
