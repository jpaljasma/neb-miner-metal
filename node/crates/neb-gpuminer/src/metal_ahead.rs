//! Speculative work never becomes active until the actual job's weights match.
use super::MetalScanner;
use crate::Scanner;
use neb_pow::shares::{Arch, Model, SharedDataset};
use std::{
    io::Read,
    sync::{Arc, Mutex},
    time::Duration,
};

struct Prefetch {
    enabled: bool,
    epoch: u64,
    ready: Option<Box<MetalScanner>>,
}

#[derive(Clone)]
pub struct TessAhead {
    dataset: SharedDataset,
    prefetch: Arc<Mutex<Prefetch>>,
}

impl TessAhead {
    pub fn new(dataset: SharedDataset) -> Self {
        let prefetch = Arc::new(Mutex::new(Prefetch { enabled: true, epoch: 0, ready: None }));
        Self { dataset, prefetch }
    }

    pub(super) fn set_enabled(&self, enabled: bool) {
        let mut prefetch = self.prefetch.lock().unwrap();
        if prefetch.enabled != enabled {
            prefetch.enabled = enabled;
            prefetch.epoch = prefetch.epoch.wrapping_add(1);
            prefetch.ready = None;
        }
    }

    pub fn prepare(&self, digest: &[u8; 32], packed: &[u8]) -> Result<(), String> {
        let epoch = {
            let prefetch = self.prefetch.lock().unwrap();
            if !prefetch.enabled {
                return Ok(());
            }
            prefetch.epoch
        };
        let model = Model::from_packed(Arch::Kep1, packed)?;
        if model.weights_hash() != *digest {
            return Err("TESS hint weights hash mismatch".into());
        }
        {
            let prefetch = self.prefetch.lock().unwrap();
            if prefetch.epoch != epoch
                || prefetch.ready.as_ref().and_then(|s| s.rows.as_ref()).is_some_and(|r| r.weights == model.weights())
            {
                return Ok(());
            }
        }
        let mut fresh = Box::new(MetalScanner::for_slot(self.dataset.clone(), 1)?);
        fresh.build_threads = Some(2);
        fresh.enable_screen();
        fresh.set_weights(&model)?;
        fresh.build_threads = None;
        {
            let mut prefetch = self.prefetch.lock().unwrap();
            if prefetch.epoch != epoch {
                return Ok(());
            }
            prefetch.ready = Some(fresh);
        }
        // Leave the verified scanner available between small GPU slices.
        loop {
            let delay = {
                let mut prefetch = self.prefetch.lock().unwrap();
                if prefetch.epoch != epoch {
                    return Ok(());
                }
                let Some(s) = prefetch.ready.as_mut() else { return Ok(()) };
                if !s.use_screen {
                    return Ok(());
                }
                let r = s.rows.as_mut().unwrap();
                let c = r.combos.as_mut().unwrap();
                if c.args[0] == c.args[2] {
                    return Ok(());
                }
                c.advance(&s.queue, &r.buffer)?;
                // Give active Kepler work most of the GPU time.
                c.slice_delay.max(Duration::from_millis(4))
            };
            std::thread::sleep(delay);
        }
    }

    pub(super) fn take(&self, model: &Model) -> Option<Box<MetalScanner>> {
        let mut prefetch = self.prefetch.lock().unwrap();
        prefetch.epoch = prefetch.epoch.wrapping_add(1);
        prefetch.ready.take().filter(|s| s.rows.as_ref().is_some_and(|r| r.weights == model.weights()))
    }

    /// Private adapter pipe: 32-byte expected hash then 13,000 packed KEP1 bytes.
    pub fn listen(self) {
        std::thread::spawn(move || {
            let mut pipe = std::io::stdin().lock();
            let mut record = [0u8; 32 + 13000];
            while pipe.read_exact(&mut record).is_ok() {
                if let Err(e) = self.prepare(record[..32].try_into().unwrap(), &record[32..]) {
                    eprintln!("ignored early TESS model: {e}");
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neb_pow::shares::SyntheticDataset2;

    #[test]
    fn tess_hints_are_ignored_until_single_slot_work_resumes() {
        let ahead = TessAhead::new(Arc::new(SyntheticDataset2::new(Arch::Kep1)));
        let hash = [0; 32];
        assert!(ahead.prepare(&hash, &[]).is_err());
        ahead.set_enabled(false);
        assert!(ahead.prepare(&hash, &[]).is_ok());
        ahead.set_enabled(true);
        assert!(ahead.prepare(&hash, &[]).is_err());
    }
}
