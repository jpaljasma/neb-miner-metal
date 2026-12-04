//! The GPU worker on a chain whose ticket covers every model slot from a height on, with CPU scanners and a CPU
//! combiner in place of the device: the path of the digests of each slot, the combiner, the CPU check and the
//! replacement of a wrong kernel is the one that a CUDA device uses.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use neb_block::Target;
use neb_chain::demo;
use neb_gpuminer::{AUDIT_BATCHES, Combiner, DigestBuffer, Fallback, Lane, Scanner, spawn_worker_combined};
use neb_node::params::NetworkParams;
use neb_node::style::{ColorMode, Live, Log};
use neb_node::{Node, NodeConfig};
use neb_pow::shares::{Model, ShareBuffers, SharedDataset, SyntheticDataset, combined_ticket};

const CAPACITY: u32 = 64;

/// Gives the digests of its slot with the C reference; `wrong` makes every digest zero, as a broken kernel would.
struct DigestScanner {
    dataset: SharedDataset,
    model: Option<Model>,
    buffers: ShareBuffers,
    wrong: bool,
    batch_only_fault: Option<(BatchFault, Arc<AtomicU32>)>,
    recorded_ranges: Option<RecordedRanges>,
    rolls: bool,
    capacity: u32,
}

type RecordedRanges = Arc<Mutex<Vec<(u32, u32)>>>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchFault {
    WrongDigest,
    ScanError,
}

impl DigestScanner {
    fn new(dataset: &SharedDataset, wrong: bool, capacity: u32) -> Self {
        let (dataset, buffers) = (dataset.clone(), ShareBuffers::new());
        Self {
            dataset,
            model: None,
            buffers,
            wrong,
            batch_only_fault: None,
            recorded_ranges: None,
            rolls: false,
            capacity,
        }
    }
}

impl Scanner for DigestScanner {
    fn capacity(&self) -> u32 {
        self.capacity
    }

    fn request_roll(&self) -> bool {
        self.rolls
    }

    fn set_model(&mut self, _: &[i8], _: &[i8]) -> Result<(), String> {
        unreachable!("the worker gives the model whole")
    }

    fn set_weights(&mut self, model: &Model) -> Result<(), String> {
        self.model = Some(model.clone());
        Ok(())
    }

    fn scan(&mut self, header: &[u8; 80], start: u32, count: u32, bound: &[u8; 32]) -> Result<Vec<u32>, String> {
        if count > self.capacity {
            return Err(format!("{count} nonces are more than the {} of one scan", self.capacity));
        }
        let model = self.model.as_ref().expect("a model was given before the first scan");
        let mut header = *header;
        let admitted = |nonce: &u32| {
            header[76..80].copy_from_slice(&nonce.to_le_bytes());
            Target(*bound).admits(&self.buffers.ticket(model, &*self.dataset, blake3::hash(&header).as_bytes()))
        };
        Ok((start..start + count).filter(admitted).collect())
    }

    fn gives_digests(&self) -> bool {
        true
    }

    fn digests(
        &mut self,
        header: &[u8; 80],
        slot: usize,
        start: u32,
        count: u32,
        out: DigestBuffer<'_>,
    ) -> Result<(), String> {
        let out = out.into_host()?;
        if count > self.capacity || count as usize > out.len() {
            return Err("digest scan exceeds capacity".into());
        }
        let mut wrong = self.wrong;
        if count > 1 {
            if let Some((fault, faulty_start)) = &self.batch_only_fault {
                faulty_start.store(start, Ordering::Relaxed);
                if *fault == BatchFault::ScanError {
                    return Err("device failed after the one-nonce probes".into());
                }
                wrong = true;
            }
            if let Some(ranges) = &self.recorded_ranges {
                ranges.lock().unwrap().push((start, count));
            }
        }
        let model = self.model.as_ref().expect("a model was given before the first scan");
        let mut header = *header;
        for (i, out) in out[..count as usize].iter_mut().enumerate() {
            header[76..80].copy_from_slice(&(start + i as u32).to_le_bytes());
            let key = blake3::hash(&header);
            let digest = self.buffers.slot_digest(model, &*self.dataset, key.as_bytes(), slot);
            *out = if wrong { [0; 32] } else { digest };
        }
        Ok(())
    }
}

/// Hashes the digests that the scanners wrote to its memory, as `pow/gpu/combined_cuda.cu` does on the device.
struct HostCombiner {
    digests: Vec<Vec<[u8; 32]>>,
}

impl Combiner for HostCombiner {
    fn capacity(&self) -> u32 {
        CAPACITY
    }

    fn slots(&self) -> usize {
        self.digests.len()
    }

    fn buffer(&mut self, slot: usize) -> Result<DigestBuffer<'_>, String> {
        let digests = self.digests.get_mut(slot).ok_or("unknown slot")?;
        Ok(DigestBuffer::Host(digests))
    }

    fn run(
        &mut self,
        header: &[u8; 80],
        start: u32,
        count: u32,
        k: usize,
        bound: &[u8; 32],
    ) -> Result<(Vec<u32>, usize), String> {
        let mut header = *header;
        let admitted = |i: &u32| {
            header[76..80].copy_from_slice(&(start + i).to_le_bytes());
            let digests: Vec<[u8; 32]> = self.digests[..k].iter().map(|d| d[*i as usize]).collect();
            Target(*bound).admits(&combined_ticket(&digests, blake3::hash(&header).as_bytes()))
        };
        let hits: Vec<u32> = (0..count).filter(admitted).map(|i| start + i).collect();
        let found = hits.len();
        Ok((hits, found))
    }
}

fn wait_for<F: Fn() -> bool>(f: F, seconds: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    while Instant::now() < deadline {
        if f() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    f()
}

/// Two slots, the ticket covers both from height 4. Returns the number of kernels that were replaced.
fn mine_through_the_height(wrong_slot: Option<usize>, magic_last: u8, fault_after_probe: Option<BatchFault>) -> u64 {
    let t0 = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as u32;
    let dir = std::env::temp_dir().join(format!("neb-gpuminer-combined-{magic_last}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let datasets: Vec<SharedDataset> = vec![Arc::new(SyntheticDataset::new()), Arc::new(SyntheticDataset::new())];
    let mut chain = demo::easy_params(t0, demo::PROJECT_LOCK);
    (chain.datasets, chain.combined_from) = (datasets.clone(), Some(4));
    let network = NetworkParams {
        name: "test",
        magic: [0xAB, 0xCD, 0xEF, magic_last],
        p2p_port: 0,
        work_port: 0,
        rpc_port: 0,
        address_prefix: "neb",
        protocol_version: 1,
        max_peers: 8,
        user_agent: "neb-test",
        dataset_names: &[],
        genesis: demo::easy_genesis(t0),
        chain,
    };
    let node = Node::open(NodeConfig { network, data_dir: dir.clone(), verify_pow: true }).expect("node");
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    node.set_miner_lock(demo::MINER_LOCK);
    let work = node.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");

    let faulty_start = Arc::new(AtomicU32::new(0));
    let fallback_ranges = RecordedRanges::default();
    let lanes: Vec<Lane> = datasets
        .iter()
        .enumerate()
        .map(|(slot, ds)| {
            let wrong = wrong_slot == Some(slot);
            let faithful = ds.clone();
            let ranges = fallback_ranges.clone();
            let fallback = wrong.then(|| {
                Box::new(move || {
                    let mut scanner = DigestScanner::new(&faithful, false, CAPACITY / 4);
                    scanner.recorded_ranges = Some(ranges);
                    Ok(Box::new(scanner) as Box<dyn Scanner>)
                }) as Fallback
            });
            let mut scanner = DigestScanner::new(ds, wrong && fault_after_probe.is_none(), CAPACITY);
            if wrong {
                scanner.batch_only_fault = fault_after_probe.map(|fault| (fault, faulty_start.clone()));
            }
            Lane { dataset: ds.clone(), scanner: Box::new(scanner), fallback }
        })
        .collect();
    let combiner: Box<dyn Combiner> = Box::new(HostCombiner { digests: vec![vec![[0; 32]; CAPACITY as usize]; 2] });
    let (mismatches, fallbacks) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let miner = {
        let (mismatches, fallbacks) = (mismatches.clone(), fallbacks.clone());
        neb_cpuminer::start_with(work.addr, "test-gpu-combined", move |session| {
            let attempts = Arc::new(AtomicU64::new(0));
            vec![spawn_worker_combined(session.clone(), lanes, Some(combiner), attempts, mismatches, fallbacks)]
        })
        .expect("miner")
    };
    assert!(wait_for(|| node.height() >= 8, 120), "the chain stopped at height {}", node.height());
    let stats = miner.stats().clone();
    assert!(wait_for(|| stats.accepted.load(Ordering::Relaxed) >= 6, 20));
    assert_eq!(stats.rejected.load(Ordering::Relaxed), 0, "no solution was refused");
    miner.stop();
    let mismatches = mismatches.load(Ordering::Relaxed);
    if let Some(fault) = fault_after_probe {
        if fault == BatchFault::WrongDigest {
            assert!(mismatches > 0, "the worker must reject the broken batch's false hits");
        } else {
            assert_eq!(mismatches, 0, "a device error does not claim any hits");
        }
        let start = faulty_start.load(Ordering::Relaxed);
        let capacity = CAPACITY / 4;
        let expected: Vec<_> = (0..4).map(|i| (start + i * capacity, capacity)).collect();
        assert_eq!(&fallback_ranges.lock().unwrap()[..4], expected.as_slice(), "retry the entire reservation");
    } else {
        assert_eq!(mismatches, 0, "model probes catch the fault before mining");
    }
    let [kepler, tess, combined] = &stats.gpu_slots;
    assert!(combined.evaluated.load(Ordering::Relaxed) > 0, "combined work has its own counter");
    assert_eq!(combined.evaluated.load(Ordering::Relaxed), combined.screened.load(Ordering::Relaxed));
    assert_eq!(
        [kepler, tess, combined].iter().map(|slot| slot.evaluated.load(Ordering::Relaxed)).sum::<u64>(),
        stats.attempts.load(Ordering::Relaxed),
        "every ticket is counted once; combined attempts are not attributed to each slot",
    );
    drop(work);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
    fallbacks.load(Ordering::Relaxed)
}

#[test]
fn the_gpu_worker_mines_the_blocks_whose_ticket_covers_every_slot() {
    assert_eq!(mine_through_the_height(None, 0x31, None), 0, "no kernel was replaced");
}

/// The digests of slot 1 are wrong from the height on, while its tickets of one slot before the height are right:
/// the check of the first combined job finds it and the kernel of that slot is replaced, by one that holds a
/// smaller batch: the worker goes on with batches of that size.
#[test]
fn a_kernel_with_wrong_digests_is_replaced() {
    assert_eq!(mine_through_the_height(Some(1), 0x32, None), 1, "the kernel of slot 1 was replaced once");
}

#[test]
fn a_fault_after_the_probes_retries_the_reserved_range_in_smaller_batches() {
    assert_eq!(mine_through_the_height(Some(1), 0x33, Some(BatchFault::WrongDigest)), 1);
}

#[test]
fn a_combined_device_error_retries_the_reserved_range_on_the_fallback() {
    assert_eq!(mine_through_the_height(Some(1), 0x34, Some(BatchFault::ScanError)), 1);
}

#[derive(Clone, Copy)]
enum FinishFault {
    FalseHit,
    MissingHits,
}

struct FaultyCombiner {
    host: HostCombiner,
    fault: Option<FinishFault>,
    fault_start: u32,
    recoveries: Arc<AtomicU32>,
    ranges: RecordedRanges,
}

impl Combiner for FaultyCombiner {
    fn capacity(&self) -> u32 {
        self.host.capacity()
    }

    fn slots(&self) -> usize {
        self.host.slots()
    }

    fn has_host_fallback(&self) -> bool {
        self.fault.is_some()
    }

    fn fallback_to_host(&mut self) -> bool {
        if self.fault.take().is_none() {
            return false;
        }
        self.recoveries.fetch_add(1, Ordering::Relaxed);
        true
    }

    fn buffer(&mut self, slot: usize) -> Result<DigestBuffer<'_>, String> {
        self.host.buffer(slot)
    }

    fn run(
        &mut self,
        header: &[u8; 80],
        start: u32,
        count: u32,
        k: usize,
        bound: &[u8; 32],
    ) -> Result<(Vec<u32>, usize), String> {
        self.ranges.lock().unwrap().push((start, count));
        if count > 1 && start == self.fault_start {
            match self.fault {
                Some(FinishFault::FalseHit) => return Ok((vec![start], 1)),
                Some(FinishFault::MissingHits) => return Ok((Vec::new(), 0)),
                None => {}
            }
        }
        self.host.run(header, start, count, k, bound)
    }
}

fn check_finisher_recovery(fault: FinishFault) {
    use neb_work::model_frame;
    use std::io::Write;
    use std::net::TcpListener;

    const BATCH: u32 = 2;
    let fault_batch = match fault {
        FinishFault::FalseHit => 0,
        FinishFault::MissingHits => AUDIT_BATCHES as u32 - 1,
    };
    // Leave one more batch after the faulty one to exercise continued host use.
    let count = (fault_batch + 2) * BATCH;
    let start = u32::MAX - count + 1;
    let fault_start = start + fault_batch * BATCH;
    let recoveries = Arc::new(AtomicU32::new(0));
    let ranges = RecordedRanges::default();
    let mismatches = Arc::new(AtomicU64::new(0));
    let fallbacks = Arc::new(AtomicU64::new(0));
    let attempts = Arc::new(AtomicU64::new(0));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let miner = neb_cpuminer::start_with(listener.local_addr().unwrap(), "combined-finisher-test", {
        let (recoveries, ranges) = (recoveries.clone(), ranges.clone());
        let (mismatches, fallbacks, attempts) = (mismatches.clone(), fallbacks.clone(), attempts.clone());
        move |session| {
            let session = session.clone();
            vec![std::thread::spawn(move || {
                session.wait_for_job_change(None, Duration::from_secs(3));
                let unit = session.current().unwrap();
                assert!(unit.combined());
                assert_eq!(unit.take_nonces(start), Some((0, start)));
                let dataset = Arc::new(SyntheticDataset::new()) as SharedDataset;
                let lanes = (0..2)
                    .map(|_| {
                        let mut scanner = DigestScanner::new(&dataset, false, BATCH);
                        scanner.rolls = true;
                        Lane { dataset: dataset.clone(), scanner: Box::new(scanner), fallback: None }
                    })
                    .collect();
                let combiner = FaultyCombiner {
                    host: HostCombiner { digests: vec![vec![[0; 32]; BATCH as usize]; 2] },
                    fault: Some(fault),
                    fault_start,
                    recoveries,
                    ranges,
                };
                spawn_worker_combined(session, lanes, Some(Box::new(combiner)), attempts, mismatches, fallbacks)
                    .join()
                    .unwrap();
            })]
        }
    })
    .unwrap();
    let (mut peer, _) = listener.accept().unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    assert_eq!(frame(&mut peer)[0], 1);
    let expect_shares = matches!(fault, FinishFault::MissingHits);
    let job = adapter_job(if expect_shares { [255; 32] } else { [0; 32] });
    let mut offer = model_frame(0, &Model::from_seed(&[1; 32]));
    offer.extend(model_frame(1, &Model::from_seed(&[2; 32])));
    offer.extend(job.encode());
    peer.write_all(&offer).unwrap();
    if expect_shares {
        for nonce in start..=u32::MAX {
            let share = frame(&mut peer);
            assert_eq!(share[0], 6);
            assert_eq!(&share[1..9], &job.id.to_le_bytes());
            assert_eq!(&share[9..], &nonce.to_le_bytes());
        }
    }
    let roll = frame(&mut peer);
    assert_eq!(roll[0], 8);
    assert_eq!(&roll[1..], &job.id.to_le_bytes());
    let stats = miner.stats().clone();
    miner.stop();

    let mut expected: Vec<_> = (0..count / BATCH).map(|batch| (start + batch * BATCH, BATCH)).collect();
    expected.insert(fault_batch as usize, (fault_start, BATCH));
    assert_eq!(*ranges.lock().unwrap(), expected, "only the faulty reservation is retried");
    assert_eq!(recoveries.load(Ordering::Relaxed), 1);
    assert_eq!(fallbacks.load(Ordering::Relaxed), 0, "scanner lanes are unchanged");
    assert_eq!(mismatches.load(Ordering::Relaxed), u64::from(!expect_shares));
    assert_eq!(attempts.load(Ordering::Relaxed), u64::from(count));
    assert_eq!(stats.gpu_slots[neb_cpuminer::COMBINED_GPU_SLOT].evaluated.load(Ordering::Relaxed), u64::from(count));
}

#[test]
fn a_refused_combined_share_retries_with_the_host_finisher() {
    check_finisher_recovery(FinishFault::FalseHit);
}

#[test]
fn an_audit_of_the_combined_batch_recovers_missing_shares() {
    check_finisher_recovery(FinishFault::MissingHits);
}

fn frame(peer: &mut std::net::TcpStream) -> Vec<u8> {
    use std::io::Read;

    let mut size = [0; 4];
    peer.read_exact(&mut size).unwrap();
    let mut message = vec![0; u32::from_le_bytes(size) as usize];
    peer.read_exact(&mut message).unwrap();
    message
}

fn adapter_job(share_target: [u8; 32]) -> neb_work::Job {
    neb_work::Job {
        id: 17,
        clean: true,
        version: 1,
        parent: [0; 32],
        time_start: 1,
        time_window: 1,
        bits: 0x1d00ffff,
        target: [0; 32],
        share_target,
        coinbase_prefix: vec![],
        coinbase_suffix: vec![],
        extranonce_size: 1,
        branch: vec![],
        tx_count: 1,
        shares_root: [0; 32],
        height: 1,
        expiry: 2,
    }
}

#[test]
fn an_adapter_combined_job_rolls_once_after_the_last_nonce() {
    use neb_work::model_frame;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let miner = neb_cpuminer::start_with(listener.local_addr().unwrap(), "combined-roll-test", |session| {
        let session = session.clone();
        vec![std::thread::spawn(move || {
            session.wait_for_job_change(None, Duration::from_secs(3));
            let unit = session.current().unwrap();
            assert!(unit.combined());
            assert_eq!(unit.take_nonces(u32::MAX), Some((0, u32::MAX)));
            let dataset = Arc::new(SyntheticDataset::new()) as SharedDataset;
            let lanes = (0..2)
                .map(|_| {
                    let mut scanner = DigestScanner::new(&dataset, false, CAPACITY);
                    scanner.rolls = true;
                    Lane { dataset: dataset.clone(), scanner: Box::new(scanner), fallback: None }
                })
                .collect();
            let combiner = HostCombiner { digests: vec![vec![[0; 32]; CAPACITY as usize]; 2] };
            spawn_worker_combined(
                session,
                lanes,
                Some(Box::new(combiner)),
                Arc::default(),
                Arc::default(),
                Arc::default(),
            )
            .join()
            .unwrap();
        })]
    })
    .unwrap();
    let (mut peer, _) = listener.accept().unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    assert_eq!(frame(&mut peer)[0], 1);
    let job = adapter_job([255; 32]);
    let mut offer = model_frame(0, &Model::from_seed(&[1; 32]));
    offer.extend(model_frame(1, &Model::from_seed(&[2; 32])));
    offer.extend(job.encode());
    peer.write_all(&offer).unwrap();
    let share = frame(&mut peer);
    assert_eq!(share[0], 6);
    assert_eq!(&share[1..9], &job.id.to_le_bytes());
    assert_eq!(&share[9..], &u32::MAX.to_le_bytes());
    let roll = frame(&mut peer);
    assert_eq!(roll[0], 8);
    assert_eq!(&roll[1..], &job.id.to_le_bytes());
    let stats = miner.stats().clone();
    peer.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
    let error = peer.read_exact(&mut [0]).unwrap_err();
    assert!(matches!(error.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut));
    miner.stop();
    assert_eq!(stats.gpu_slots[neb_cpuminer::COMBINED_GPU_SLOT].evaluated.load(Ordering::Relaxed), 1);
}
