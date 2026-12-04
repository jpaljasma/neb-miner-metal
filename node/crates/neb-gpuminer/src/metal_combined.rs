//! Combines the exhaustive Kepler and TESS digests on the host.
use neb_block::Target;

use crate::{BATCH, Combiner, DigestBuffer};

const SLOTS: usize = 2;

/// Each slot writes one digest per nonce. After both writes, hash the ordered
/// digests and the header key, then apply the target to that single ticket.
pub struct MetalCombiner {
    digests: [Vec<[u8; 32]>; SLOTS],
    issued: [bool; SLOTS],
}

impl MetalCombiner {
    pub fn new(capacity: u32) -> Result<Self, String> {
        if !(1..=BATCH).contains(&capacity) {
            return Err("invalid Metal combined batch capacity".into());
        }
        Ok(Self { digests: std::array::from_fn(|_| vec![[0; 32]; capacity as usize]), issued: [false; SLOTS] })
    }
}

impl Combiner for MetalCombiner {
    fn capacity(&self) -> u32 {
        self.digests[0].len() as u32
    }

    fn slots(&self) -> usize {
        SLOTS
    }

    fn buffer(&mut self, slot: usize) -> Result<DigestBuffer<'_>, String> {
        let buffer = self.digests.get_mut(slot).ok_or("unsupported Metal combined slot")?;
        self.issued[slot] = true;
        Ok(DigestBuffer::Host(buffer))
    }

    fn run(
        &mut self,
        header: &[u8; 80],
        start: u32,
        count: u32,
        k: usize,
        bound: &[u8; 32],
    ) -> Result<(Vec<u32>, usize), String> {
        let issued = std::mem::take(&mut self.issued);
        if k != SLOTS || (count != 0 && !issued.into_iter().all(|issued| issued)) {
            return Err("the Metal combiner needs fresh digests from two slots".into());
        }
        if count > self.capacity() || u64::from(start) + u64::from(count) > 1u64 << 32 {
            return Err("nonce range exceeds the combined batch or nonce space".into());
        }

        let mut header = *header;
        let mut input = [0u8; 96];
        let target = Target(*bound);
        let mut hits = Vec::new();
        for i in 0..count {
            let nonce = start + i;
            header[76..80].copy_from_slice(&nonce.to_le_bytes());
            input[..32].copy_from_slice(&self.digests[0][i as usize]);
            input[32..64].copy_from_slice(&self.digests[1][i as usize]);
            input[64..].copy_from_slice(blake3::hash(&header).as_bytes());
            if target.admits(blake3::hash(&input).as_bytes()) {
                hits.push(nonce);
            }
        }
        let found = hits.len();
        Ok((hits, found))
    }
}
