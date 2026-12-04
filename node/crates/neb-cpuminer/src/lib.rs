//! CPU miner client of the work service (spec/node.md section 7.1,
//! spec/shares.md section 11.5).
//!
//! The node sends a model frame, then a job, and repeats both whenever the best
//! block changes. When the ticket of the job covers every slot, the node sends
//! one model frame per slot, in slot order, before the job: the ticket is then
//! `BLAKE3(digest_0 || ... || digest_(K-1) || key)`, each digest taken on the
//! samples and the model of its slot. An attempt is one nonce of the reference header of the job
//! (all-zero extranonce, `time_start`, nonce in bytes 76..80 little-endian):
//! `key = BLAKE3(header)` and `ticket = ticket(model, dataset, key)`. A ticket
//! that meets the share target is reported with a share frame; one that meets
//! the block target is also submitted. Because the share target is easier, a
//! solution is always reported as a share first, so the next block lists it.
//!
//! The miner never rolls the extranonce or the time: every share must belong to
//! the one reference header, or the round would be lost (spec/shares.md section
//! 11.5). One reader thread parses frames; worker threads take chunks of the
//! 2^32 nonces from a shared counter, so no nonce is tried twice per job. A
//! worker abandons a job as soon as a newer one is installed.
//!
//! The session (connection, frames, current job, counters) is separate from the
//! workers: [`start_with`] gives a [`Session`] to the caller, who supplies the
//! workers. `neb-miner-gpu` uses it to mine with CUDA devices. The session also
//! keeps the blocks that the miner found, for the [`dashboard`].
//!
//! The attempts are evaluated by an [`Engine`] (`neb-engines`). The default is the C reference, as in the
//! node. An optimised engine (the table of nebhash v2, AVX-512 for the v1 network) is used only when the caller asks
//! for it by name and it passes its self-test; the reference then re-evaluates every share and solution it finds
//! before it is reported.

use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use neb_block::Target;
use neb_engines::{Engine, Prepared, combined_attempt};
use neb_pow::shares::{MAX_SLOTS, Model, SharedDataset};
use neb_work::frames::{self, FrameOut, Hello, Job, MSG_JOB, MSG_MODEL, MSG_RESULT, ResultMsg, ShareMsg};

/// Nonces a thread takes from the shared counter at a time. About 4 ms of
/// work at 0.5 ms per attempt: small enough to leave a stale job quickly,
/// large enough that the atomic counter is not contended.
const CHUNK: u64 = 8;

pub mod dashboard;
mod outbox;
pub use outbox::Reporter;
mod term;

/// A block that this miner submitted.
#[derive(Clone, Debug)]
pub struct FoundBlock {
    pub height: u32,
    pub nonce: u32,
    pub id: [u8; 32],
    /// Unix time of the submission.
    pub found_at: u64,
    /// Seconds from the arrival of the job to the solution.
    pub seconds: f64,
    /// The node accepted the block.
    pub accepted: bool,
}

/// Accounting index for a GPU ticket spanning all models.
pub const COMBINED_GPU_SLOT: usize = 2;

/// Counters shown by the status line.
#[derive(Default)]
pub struct Stats {
    /// Measured GPU work for the two mainnet datasets and combined tickets.
    pub gpu_slots: [GpuSlotStats; COMBINED_GPU_SLOT + 1],
    pub attempts: AtomicU64,
    pub shares: AtomicU64,
    pub blocks: AtomicU64,
    pub accepted: AtomicU64,
    pub rejected: AtomicU64,
    pub jobs: AtomicU64,
    /// Local outbound frames discovered, written, and scan ranges that hit queue backpressure.
    pub outbound_attempted: AtomicU64,
    pub outbound_written: AtomicU64,
    pub outbound_backpressure: AtomicU64,
    pub outbound_write_errors: AtomicU64,
}

#[derive(Default)]
pub struct GpuSlotStats {
    pub evaluated: AtomicU64,
    pub screened: AtomicU64,
    pub work_ns: AtomicU64,
}

impl Stats {
    /// What a miner prints when the node ends the connection. A node without `--miner-lock` closes it before the
    /// first job, so a miner that never received one was refused.
    pub fn disconnect_message(&self) -> &'static str {
        if self.outbound_write_errors.load(Ordering::Relaxed) != 0 {
            "work-service submission write failed"
        } else if self.jobs.load(Ordering::Relaxed) == 0 {
            "the node refused the miner: start neb-node with --miner-lock (the lock printed by `neb-wallet lock`)"
        } else {
            "the node closed the connection"
        }
    }
}

/// A job with the model it is mined on and its reference header. `generation`
/// numbers the installed jobs; a worker compares it with `Shared::generation`
/// to detect a newer job.
pub struct Unit {
    generation: u64,
    pub job: Job,
    pub model: Arc<Model>,
    /// The models the attempts are evaluated on, in slot order, each with the index of its dataset: one, `(slot,
    /// model)`, or one per slot when the ticket covers every slot.
    pub models: Vec<(u8, Arc<Model>)>,
    /// The reference header with the nonce field set to 0; the nonce is
    /// bytes 76..80, little-endian.
    pub header: [u8; 80],
    extranonce: Vec<u8>,
    pub target: Target,
    pub share_target: Target,
    next_nonce: AtomicU64,
    /// A solution was submitted; the workers stop until the node sends the
    /// next job (also after a rejection).
    found: AtomicBool,
    installed: Instant,
    /// The models prepared for their engines, each with the index of its engine, made by the first worker that
    /// needs them.
    prepared: OnceLock<Vec<(usize, Arc<Prepared>)>>,
    /// The index of the dataset of `model` (spec/shares.md section 11.5).
    pub slot: u8,
}

impl Unit {
    /// True when the ticket of the job covers every slot.
    pub fn combined(&self) -> bool {
        self.models.len() > 1
    }

    /// The models of the job, each prepared for the engine of its dataset (and checked against the reference when
    /// the engine is optimised). Made once per job. Panics when a model has no engine: see `fits`.
    fn prepared(&self, engines: &[Arc<Engine>]) -> &[(usize, Arc<Prepared>)] {
        self.prepared
            .get_or_init(|| self.models.iter().map(|(d, m)| (*d as usize, engines[*d as usize].prepare(m))).collect())
    }

    /// Whether every model of the job has an engine of its network: a miner without the dataset of a slot, or with
    /// an old dataset file after an upgrade, cannot mine the job.
    fn fits(&self, engines: &[Arc<Engine>]) -> bool {
        self.models.iter().all(|(d, m)| engines.get(*d as usize).is_some_and(|e| e.arch() == m.arch()))
    }

    /// Takes up to `count` nonces that no worker has tried on this job:
    /// `(first, length)`. `None` when a solution was submitted or the 2^32
    /// nonces are used up.
    pub fn take_nonces(&self, count: u32) -> Option<(u32, u32)> {
        if self.found.load(Ordering::Relaxed) {
            return None;
        }
        // The counter is u64 so that the nonce space ends without wrapping.
        let start = self.next_nonce.fetch_add(count as u64, Ordering::Relaxed);
        if start > u32::MAX as u64 {
            return None;
        }
        let end = (start + count as u64).min(u32::MAX as u64 + 1);
        Some((start as u32, (end - start) as u32))
    }
}

struct Shared {
    current: Mutex<Option<Arc<Unit>>>,
    job_changed: Condvar,
    generation: AtomicU64,
    stop: AtomicBool,
    control: TcpStream,
    outbox: mpsc::SyncSender<outbox::Outbound>,
    stats: Arc<Stats>,
    /// Blocks submitted by this miner, oldest first.
    blocks: Mutex<Vec<FoundBlock>>,
    /// Height of the tip of the last job plus one; 0 before the first job.
    tip: AtomicU64,
    bits: AtomicU32,
}

impl Shared {
    fn new(control: TcpStream, outbox: mpsc::SyncSender<outbox::Outbound>) -> Self {
        Self {
            current: Mutex::new(None),
            job_changed: Condvar::new(),
            generation: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            control,
            outbox,
            stats: Arc::new(Stats::default()),
            blocks: Mutex::new(Vec::new()),
            tip: AtomicU64::new(0),
            bits: AtomicU32::new(0),
        }
    }

    fn stop_workers(&self) {
        // Use the waiter's mutex so shutdown cannot race between the predicate check and the wait.
        let _current = self.current.lock().expect("current job");
        self.stop.store(true, Ordering::Relaxed);
        self.job_changed.notify_all();
    }
}

/// The connection to the work service as seen by a worker.
#[derive(Clone)]
pub struct Session {
    shared: Arc<Shared>,
}

impl Session {
    /// Private adapter extension, enabled only for a pool client that can roll
    /// extranonce2. The standard solo work-service path never emits this frame.
    pub fn request_adapter_header(&self, job_id: u64) {
        outbox::send_one(&self.shared, outbox::Outbound::Roll(job_id));
    }
    /// The job to mine, once the node has sent a model and a job.
    pub fn current(&self) -> Option<Arc<Unit>> {
        self.shared.current.lock().expect("current job").clone()
    }

    /// Reuse a single session's immutable job across batches while its generation is current.
    pub fn cached_job<'a>(&self, cache: &'a mut Option<Arc<Unit>>) -> Option<&'a Arc<Unit>> {
        if cache.as_ref().map_or(0, |u| u.generation) != self.shared.generation.load(Ordering::Acquire) {
            *cache = self.current();
        }
        cache.as_ref()
    }

    pub fn reporter(&self) -> Reporter {
        Reporter::new(self.clone())
    }

    /// Let the socket reader wake a worker waiting for its first or next job.
    /// A notification arriving before the worker waits is covered by the generation check.
    pub fn wait_for_job_change(&self, previous: Option<&Unit>, timeout: Duration) {
        let generation = previous.map(|u| u.generation);
        let current = self.shared.current.lock().expect("current job");
        let _guard = self
            .shared
            .job_changed
            .wait_timeout_while(current, timeout, |job| {
                !self.stopped() && job.as_ref().map(|u| u.generation) == generation
            })
            .expect("current job");
    }

    /// True when the connection ended or the miner is stopping.
    pub fn stopped(&self) -> bool {
        self.shared.stop.load(Ordering::Relaxed)
    }

    /// True when the node has sent a job newer than `unit`.
    pub fn superseded(&self, unit: &Unit) -> bool {
        self.shared.generation.load(Ordering::Relaxed) != unit.generation
    }

    pub fn stats(&self) -> &Arc<Stats> {
        &self.shared.stats
    }

    /// The blocks this miner submitted, oldest first. A block that the node refused is removed.
    pub fn found_blocks(&self) -> Vec<FoundBlock> {
        self.shared.blocks.lock().expect("blocks").clone()
    }

    /// Height of the tip that the last job builds on.
    pub fn tip_height(&self) -> Option<u32> {
        self.shared.tip.load(Ordering::Relaxed).checked_sub(1).map(|h| h as u32)
    }

    /// Compact target of the last job.
    pub fn bits(&self) -> Option<u32> {
        self.tip_height().map(|_| self.shared.bits.load(Ordering::Relaxed))
    }

    /// Reports a nonce whose ticket meets the share target of `unit`.
    pub fn report_share(&self, unit: &Unit, nonce: u32) {
        outbox::send_one(&self.shared, outbox::Outbound::Share(ShareMsg { job_id: unit.job.id, nonce }));
    }

    /// Submits a nonce whose ticket meets the block target of `unit`. Only the
    /// first solution of a job is submitted; the workers stop on this job.
    pub fn report_solution(&self, unit: &Unit, nonce: u32) {
        if let Some(msg) = outbox::Outbound::solution(unit, nonce) {
            outbox::send_one(&self.shared, msg);
        }
    }
}

pub struct MinerHandle {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl MinerHandle {
    pub fn stats(&self) -> &Arc<Stats> {
        &self.shared.stats
    }

    pub fn session(&self) -> Session {
        Session { shared: self.shared.clone() }
    }

    /// True once the connection to the node has ended.
    pub fn stopped(&self) -> bool {
        self.shared.stop.load(Ordering::Relaxed)
    }

    pub fn stop(self) {
        self.shared.stop_workers();
        let _ = self.shared.control.shutdown(std::net::Shutdown::Both);
        outbox::wake(&self.shared.outbox);
        for t in self.threads {
            let _ = t.join();
        }
    }
}

/// Connects to the work service, sends the hello frame, and starts the reader
/// and `threads` CPU workers (at least one). The miner stops when the
/// connection closes or on a malformed frame; see `MinerHandle::stopped`.
/// `datasets` are the datasets of the network in slot order (one for a network of one model).
pub fn start(
    node: impl ToSocketAddrs,
    datasets: Vec<SharedDataset>,
    threads: usize,
    name: &str,
) -> io::Result<MinerHandle> {
    start_with_engine(node, datasets.into_iter().map(Engine::reference).collect(), threads, name)
}

/// As [`start`], with the attempts of slot `i` evaluated by `engines[i]` (see [`Engine::new`]).
pub fn start_with_engine(
    node: impl ToSocketAddrs,
    engines: Vec<Arc<Engine>>,
    threads: usize,
    name: &str,
) -> io::Result<MinerHandle> {
    let engines: Arc<[Arc<Engine>]> = engines.into();
    start_with(node, name, |session| {
        (0..threads.max(1))
            .map(|_| {
                let (session, engines) = (session.clone(), engines.clone());
                thread::spawn(move || work(&session, &engines))
            })
            .collect()
    })
}

/// Connects to the work service, sends the hello frame, starts the reader and
/// the worker threads that `spawn` returns for the session.
pub fn start_with(
    node: impl ToSocketAddrs,
    name: &str,
    spawn: impl FnOnce(&Session) -> Vec<JoinHandle<()>>,
) -> io::Result<MinerHandle> {
    let mut stream = TcpStream::connect(node)?;
    stream.set_nodelay(true)?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;
    stream.write_all(&frame_hello(name))?;
    let reader = stream.try_clone()?;
    let (outbox, receiver) = mpsc::sync_channel(outbox::CAPACITY);
    let shared = Arc::new(Shared::new(stream.try_clone()?, outbox));
    let writer = shared.clone();
    let mut handles = vec![thread::spawn(move || outbox::write_frames(stream, receiver, &writer))];
    {
        let shared = shared.clone();
        handles.push(thread::spawn(move || {
            read_frames(reader, &shared);
            shared.stop_workers();
            let _ = shared.control.shutdown(std::net::Shutdown::Both);
            outbox::wake(&shared.outbox);
        }));
    }
    handles.extend(spawn(&Session { shared: shared.clone() }));
    Ok(MinerHandle { shared, threads: handles })
}

fn frame_hello(name: &str) -> Vec<u8> {
    frames::frame(frames::MSG_HELLO, &Hello { version: 1, name: name.to_string() }.encode())
}

/// Reader loop: a job is installed only after a model frame was received, and
/// is mined on the model frames received since the job before it (the same
/// models when there was none). A bad frame, a model that does not decode, more
/// model frames than a ticket has slots, or a job without a model ends the
/// session.
fn read_frames(mut stream: TcpStream, shared: &Shared) {
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 65536];
    let mut models: Vec<(u8, Arc<Model>)> = Vec::new();
    // Model frames received since the last job.
    let mut fresh = false;
    loop {
        match stream.read(&mut tmp) {
            Ok(0) | Err(_) => return,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
        loop {
            match frames::parse_frame(&buf) {
                Ok(FrameOut::Need(_)) => break,
                Ok(FrameOut::Message { msg_type, payload, consumed }) => {
                    match msg_type {
                        MSG_MODEL => match frames::decode_model(payload) {
                            Ok((slot, m)) => {
                                if !fresh {
                                    models.clear();
                                    fresh = true;
                                }
                                if !keep_model(&mut models, slot, Arc::new(m)) {
                                    return;
                                }
                            }
                            _ => return,
                        },
                        MSG_JOB => {
                            let (Ok(job), false) = (Job::decode(payload), models.is_empty()) else { return };
                            fresh = false;
                            install(shared, job, models.clone());
                        }
                        MSG_RESULT => {
                            if let Ok(result) = ResultMsg::decode(payload) {
                                let counter =
                                    if result.accepted { &shared.stats.accepted } else { &shared.stats.rejected };
                                counter.fetch_add(1, Ordering::Relaxed);
                                answer_oldest(shared, result.accepted);
                            }
                        }
                        _ => {}
                    }
                    buf.drain(..consumed);
                }
                Err(_) => return,
            }
        }
    }
}

/// A result frame answers the oldest submitted block that has no answer yet; a miner submits one solution per job.
fn answer_oldest(shared: &Shared, accepted: bool) {
    let mut blocks = shared.blocks.lock().expect("blocks");
    if let Some(i) = blocks.iter().position(|b| !b.accepted) {
        if accepted {
            blocks[i].accepted = true;
        } else {
            blocks.remove(i);
        }
    }
}

/// Adds the model of a frame to those of the coming job. A model sent again replaces the one of its slot and keeps
/// its place. A new slot is refused when the ticket already has the maximum number of slots.
fn keep_model(models: &mut Vec<(u8, Arc<Model>)>, slot: u8, model: Arc<Model>) -> bool {
    let full = models.len() == MAX_SLOTS;
    match models.iter_mut().find(|(s, _)| *s == slot) {
        Some(known) => known.1 = model,
        None if full => return false,
        None => models.push((slot, model)),
    }
    true
}

/// Makes `job` current. Workers notice the new generation between attempts.
fn install(shared: &Shared, job: Job, models: Vec<(u8, Arc<Model>)>) {
    let (slot, model) = models[0].clone();
    let extranonce = vec![0u8; job.extranonce_size as usize];
    let header = job.header(&extranonce, job.time_start, 0).encode();
    // Only the socket reader installs jobs. Publish the snapshot before advertising its generation.
    let generation = shared.generation.load(Ordering::Relaxed) + 1;
    shared.bits.store(job.bits, Ordering::Relaxed);
    shared.tip.store(job.height as u64, Ordering::Relaxed);
    let unit = Unit {
        generation,
        target: Target(job.target),
        share_target: Target(job.share_target),
        job,
        model,
        models,
        header,
        extranonce,
        next_nonce: AtomicU64::new(0),
        found: AtomicBool::new(false),
        installed: Instant::now(),
        prepared: OnceLock::new(),
        slot,
    };
    {
        let mut current = shared.current.lock().expect("current job");
        *current = Some(Arc::new(unit));
        shared.generation.store(generation, Ordering::Release);
    }
    shared.job_changed.notify_all();
    shared.stats.jobs.fetch_add(1, Ordering::Relaxed);
}

/// CPU worker loop. The job is shared; each worker owns its scratch buffers. The engine decides every hit with the
/// reference (see [`neb_engines::Worker::attempt`]).
fn work(session: &Session, engines: &[Arc<Engine>]) {
    let mut workers: Vec<_> = engines.iter().map(|e| e.worker()).collect();
    let mut reports = session.reporter();
    let mut cache = None;
    while reports.ready() {
        let Some(unit) = session.cached_job(&mut cache) else {
            session.wait_for_job_change(None, Duration::from_millis(20));
            continue;
        };
        if !unit.fits(engines) {
            session.wait_for_job_change(Some(unit), Duration::from_millis(200));
            continue;
        }
        let Some((start, len)) = unit.take_nonces(CHUNK as u32) else {
            session.wait_for_job_change(Some(unit), Duration::from_millis(20));
            continue;
        };
        let prepared = unit.prepared(engines);
        let mut header = unit.header;
        for nonce in (start as u64..start as u64 + len as u64).map(|n| n as u32) {
            if session.superseded(unit) {
                break;
            }
            header[76..80].copy_from_slice(&nonce.to_le_bytes());
            let key = *blake3::hash(&header).as_bytes();
            let attempt = match prepared {
                [(w, one)] => workers[*w].attempt(one, &key, &unit.share_target, &unit.target),
                _ => combined_attempt(&mut workers, prepared, &key, &unit.share_target, &unit.target),
            };
            session.stats().attempts.fetch_add(1, Ordering::Relaxed);
            if attempt.share {
                reports.share(unit, nonce);
            }
            if attempt.block {
                reports.solution(unit, nonce);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_sent_again_replaces_the_one_of_its_slot() {
        let model = |seed: u8| Arc::new(Model::from_seed(&[seed; 32]));
        let (first, again, other) = (model(1), model(2), model(3));
        let mut models = Vec::new();
        keep_model(&mut models, 0, first);
        keep_model(&mut models, 1, other.clone());
        keep_model(&mut models, 0, again.clone());
        assert_eq!(models.len(), 2, "two slots, not three");
        assert!(models[0].0 == 0 && Arc::ptr_eq(&models[0].1, &again), "slot 0 keeps its place with the new model");
        assert!(models[1].0 == 1 && Arc::ptr_eq(&models[1].1, &other));
    }

    #[test]
    fn a_full_model_set_accepts_replacement_but_no_extra_slot() {
        let initial = Arc::new(Model::from_seed(&[1; 32]));
        let replacement = Arc::new(Model::from_seed(&[2; 32]));
        let mut models = Vec::new();
        for index in 0..MAX_SLOTS as u8 {
            assert!(keep_model(&mut models, index, initial.clone()));
        }
        assert!(keep_model(&mut models, 1, replacement.clone()));
        assert!(!keep_model(&mut models, MAX_SLOTS as u8, initial));
        assert_eq!(models.len(), MAX_SLOTS);
        assert!(models[1].0 == 1 && Arc::ptr_eq(&models[1].1, &replacement));
    }
}
