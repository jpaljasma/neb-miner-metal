//! The connection's single writer owns all socket I/O. Compute workers hand off
//! complete frames in order and only wait for capacity between work ranges.
use super::{FoundBlock, Session, Shared, Unit};
use neb_work::frames::{self, ShareMsg, Submit};
use std::collections::VecDeque;
use std::io::Write;
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) const CAPACITY: usize = 256;

pub(super) enum Outbound {
    Share(ShareMsg),
    Solution(Box<(Submit, FoundBlock)>),
    Roll(u64),
    Stop,
}

impl Outbound {
    pub(super) fn solution(unit: &Unit, nonce: u32) -> Option<Self> {
        if unit.found.swap(true, Relaxed) {
            return None;
        }
        let block = FoundBlock {
            height: unit.job.height,
            nonce,
            id: unit.job.header(&unit.extranonce, unit.job.time_start, nonce).id(),
            found_at: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()),
            seconds: unit.installed.elapsed().as_secs_f64(),
            accepted: false,
        };
        let submit = Submit { id: unit.job.id, extranonce: unit.extranonce.clone(), time: unit.job.time_start, nonce };
        Some(Self::Solution(Box::new((submit, block))))
    }
}

/// One per compute worker. If the shared FIFO fills during a scan, retain the
/// rest of that scan's verified results locally; do not start another scan until
/// they have entered the FIFO. The hot reporting methods never wait for space.
pub struct Reporter {
    session: Session,
    pending: VecDeque<Outbound>,
}

impl Reporter {
    pub(super) fn new(session: Session) -> Self {
        Self { session, pending: VecDeque::new() }
    }

    fn submit(&mut self, msg: Outbound) {
        let shared = &self.session.shared;
        shared.stats.outbound_attempted.fetch_add(1, Relaxed);
        if self.session.stopped() {
            return;
        }
        if self.pending.is_empty() {
            match shared.outbox.try_send(msg) {
                Ok(()) | Err(TrySendError::Disconnected(_)) => {}
                Err(TrySendError::Full(msg)) => {
                    shared.stats.outbound_backpressure.fetch_add(1, Relaxed);
                    self.pending.push_back(msg);
                }
            }
        } else {
            self.pending.push_back(msg);
        }
    }

    pub fn share(&mut self, unit: &Unit, nonce: u32) {
        self.submit(Outbound::Share(ShareMsg { job_id: unit.job.id, nonce }));
    }
    pub fn solution(&mut self, unit: &Unit, nonce: u32) {
        if let Some(msg) = Outbound::solution(unit, nonce) {
            self.submit(msg);
        }
    }
    pub fn roll(&mut self, job_id: u64) {
        self.submit(Outbound::Roll(job_id));
    }

    /// Backpressure is paid at admission to the next scan, after its predecessor
    /// finished reporting. A disconnect releases the writer and wakes all senders.
    pub fn ready(&mut self) -> bool {
        while let Some(msg) = self.pending.pop_front() {
            if self.session.stopped() || self.session.shared.outbox.send(msg).is_err() {
                self.pending.clear();
                return false;
            }
        }
        !self.session.stopped()
    }
}

// A caller using the single-report Session API has no worker-local backlog.
// Preserve its lossless handoff when the FIFO is full.
pub(super) fn send_one(shared: &Shared, msg: Outbound) {
    shared.stats.outbound_attempted.fetch_add(1, Relaxed);
    if shared.stop.load(Relaxed) {
        return;
    }
    if let Err(TrySendError::Full(msg)) = shared.outbox.try_send(msg) {
        shared.stats.outbound_backpressure.fetch_add(1, Relaxed);
        let _ = shared.outbox.send(msg);
    }
}

pub(super) fn wake(sender: &SyncSender<Outbound>) {
    // A full queue already wakes the receiver. Its loop checks stop before writing.
    let _ = sender.try_send(Outbound::Stop);
}

fn drain<W: Write>(writer: &mut W, rx: &Receiver<Outbound>, shared: &Shared) -> std::io::Result<()> {
    while let Ok(msg) = rx.recv() {
        if shared.stop.load(Relaxed) {
            break;
        }
        match msg {
            Outbound::Share(share) => {
                writer.write_all(&share.encode())?;
                shared.stats.shares.fetch_add(1, Relaxed);
            }
            Outbound::Solution(info) => {
                let (submit, block) = *info;
                // The result reader may receive an ACK as soon as the bytes reach the peer.
                shared.blocks.lock().expect("blocks").push(block);
                writer.write_all(&submit.encode())?;
                shared.stats.blocks.fetch_add(1, Relaxed);
            }
            Outbound::Roll(id) => writer.write_all(&frames::frame(8, &id.to_le_bytes()))?,
            Outbound::Stop => break,
        }
        shared.stats.outbound_written.fetch_add(1, Relaxed);
    }
    Ok(())
}

pub(super) fn write_frames(mut stream: TcpStream, rx: Receiver<Outbound>, shared: &Shared) {
    if let Err(error) = drain(&mut stream, &rx, shared)
        && !shared.stop.load(Relaxed)
    {
        shared.stats.outbound_write_errors.fetch_add(1, Relaxed);
        eprintln!("work-service write failed: {error}");
    }
    drop(rx);
    shared.stop_workers();
    let _ = stream.shutdown(Shutdown::Both);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::{Arc, mpsc};
    use std::thread;
    use std::time::Duration;

    fn channel(capacity: usize) -> (Session, Receiver<Outbound>, TcpStream) {
        let peer = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = TcpStream::connect(peer.local_addr().unwrap()).unwrap();
        let (other, _) = peer.accept().unwrap();
        let (tx, rx) = mpsc::sync_channel(capacity);
        (Session { shared: Arc::new(Shared::new(stream, tx)) }, rx, other)
    }

    fn share(nonce: u32) -> Outbound {
        Outbound::Share(ShareMsg { job_id: 7, nonce })
    }

    // Deterministically hold the first socket write. No OS buffer size or thread timing is assumed.
    struct GatedWrite {
        entered: mpsc::Sender<()>,
        gate: Option<mpsc::Receiver<()>>,
        bytes: Vec<u8>,
    }
    impl Write for GatedWrite {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if let Some(gate) = self.gate.take() {
                self.entered.send(()).unwrap();
                gate.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn slow_writer_does_not_block_reporting_and_admission_preserves_fifo() {
        let (session, rx, _peer) = channel(2);
        let (release, gate) = mpsc::channel();
        let (entered, writing) = mpsc::channel();
        let shared = session.shared.clone();
        let writer = thread::spawn(move || {
            let mut w = GatedWrite { entered, gate: Some(gate), bytes: vec![] };
            drain(&mut w, &rx, &shared).unwrap();
            w.bytes
        });
        let mut reports = session.reporter();
        reports.submit(share(0));
        writing.recv_timeout(Duration::from_secs(2)).unwrap();
        for nonce in 1..6 {
            reports.submit(share(nonce));
        }
        assert_eq!(reports.pending.len(), 3);
        assert_eq!(session.stats().outbound_written.load(Relaxed), 0);
        assert_eq!(session.stats().outbound_backpressure.load(Relaxed), 1);
        release.send(()).unwrap();
        assert!(reports.ready());
        session.shared.outbox.send(Outbound::Stop).unwrap();
        let expected: Vec<u8> = (0..6).flat_map(|nonce| ShareMsg { job_id: 7, nonce }.encode()).collect();
        assert_eq!(writer.join().unwrap(), expected);
        assert_eq!(session.stats().shares.load(Relaxed), 6);
    }

    #[test]
    fn disconnect_releases_a_full_producer_and_does_not_replay_its_frames() {
        let (session, rx, _peer) = channel(1);
        let mut reports = session.reporter();
        reports.submit(share(0));
        reports.submit(share(1));
        drop(rx);
        assert!(!reports.ready());
        assert_eq!(session.stats().outbound_attempted.load(Relaxed), 2);
        assert_eq!(session.stats().outbound_written.load(Relaxed), 0);
        let (fresh, rx2, _peer2) = channel(1);
        fresh.reporter().submit(share(2));
        assert!(matches!(rx2.try_recv(), Ok(Outbound::Share(ShareMsg { nonce: 2, .. }))));
        assert!(rx2.try_recv().is_err());
    }

    #[test]
    fn delayed_block_results_follow_submission_order() {
        let (session, rx, _peer) = channel(4);
        for nonce in [10, 20] {
            let submit = Submit { id: u64::from(nonce), extranonce: vec![], time: 0, nonce };
            let block = FoundBlock { height: nonce, nonce, id: [0; 32], found_at: 0, seconds: 0., accepted: false };
            session.shared.outbox.send(Outbound::Solution(Box::new((submit, block)))).unwrap();
        }
        session.shared.outbox.send(Outbound::Stop).unwrap();
        drain(&mut Vec::new(), &rx, &session.shared).unwrap();
        super::super::answer_oldest(&session.shared, false);
        super::super::answer_oldest(&session.shared, true);
        let blocks = session.found_blocks();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].nonce, 20);
        assert!(blocks[0].accepted);
    }
}
