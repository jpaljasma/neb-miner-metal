//! Recover selected three-live-row Kepler tickets from a complete pair table.
//! Each anchor has zero convolution gradients. A zero intersection of the
//! hidden-output masks leaves only the final 64 gradient terms to correct.
use super::*;
use metal_screen::{GLOBAL_TICKET_BYTES, Screen, prepare_header, productive_ticket_capacity};
use std::collections::HashMap;

const ANCHORS: usize = 64;
const TAIL: usize = 64;
const LIVE_TAG: u32 = 1 << 27;
const ANCHOR_TAG: u32 = 3 << 25;
const RANK_MASK: u32 = (1 << 16) - 1;
// The pair index in a three-row ticket occupies the low 24 bits.
const MAX_LIVE: usize = 5792;

pub(super) enum AnchorRoute {
    Pending,
    Active(Box<AnchorScreen>),
    Disabled,
}

pub(super) struct AnchorScreen {
    select: ComputePipelineState,
    finish: ComputePipelineState,
    ranks: Buffer,
    masks: Buffer,
    anchors: Buffer,
    tails: Buffer,
    tickets: Buffer,
    counts: Buffer,
    hits: Buffer,
    capacity: u32,
    audited_triple: Option<([u8; 80], u32)>,
    // Keep the host classification for independent nonce selection and full CPU audits.
    tags: Vec<u32>,
    output_masks: Vec<u32>,
}

fn in_density_band(rate: f64) -> bool {
    (0.015..=0.017).contains(&rate)
}

fn upload<T: Copy>(device: &metal::DeviceRef, entries: &[T]) -> Result<Buffer, String> {
    let bytes = std::mem::size_of_val(entries);
    let buffer = shared_buffer(device, bytes)?;
    if buffer.length() < bytes as u64 {
        return Err("short Metal anchor upload allocation".into());
    }
    // SAFETY: entries is initialized, and the unpublished shared allocation is
    // aligned, non-overlapping, and holds at least bytes bytes.
    unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), buffer.contents().cast(), entries.len()) };
    Ok(buffer)
}

struct Classification {
    tags: Vec<u32>,
    masks: Vec<u32>,
    anchors: Vec<u32>,
    tails: Vec<i8>,
}

impl Classification {
    fn build(packed: &[u8], rows: usize, ids: &[u32]) -> Result<Self, String> {
        if ids.len() > MAX_LIVE || rows.checked_mul(STRIDE) != Some(packed.len()) {
            return Err("anchor rank domain exceeds the packed row bounds".into());
        }
        let mut tags = vec![0; rows];
        let mut masks = Vec::with_capacity(ids.len());
        let mut tails = Vec::with_capacity(ids.len() * TAIL);
        let mut anchors = Vec::new();
        for (rank, &sample) in ids.iter().enumerate() {
            let sample = sample as usize;
            let tag = tags.get_mut(sample).ok_or("anchor sample outside the model")?;
            if *tag != 0 {
                return Err("duplicate sample in the anchor rank table".into());
            }
            *tag = LIVE_TAG | rank as u32;
            let row = &packed[sample * STRIDE..][..ROW];
            let factors = &row[2800..];
            let mask = if factors[32..800].iter().any(|&input| input != 0) {
                factors[..32].iter().enumerate().fold(0, |m, (i, &v)| m | (u32::from(v != 0) << i))
            } else {
                0
            };
            masks.push(mask);
            for &error in &factors[800..802] {
                for &input in &factors[802..834] {
                    let product = i16::from(error as i8) * i16::from(input as i8);
                    tails.push(i8::try_from(product).map_err(|_| "anchor tail exceeds signed-byte range")?);
                }
            }
            if row[..2800].iter().all(|&g| g == 0) {
                anchors.push(rank as u32);
            }
        }
        if anchors.len() < ANCHORS {
            return Err("fewer than 64 eligible anchor rows".into());
        }
        // Favor anchors compatible with many other rows. Rank breaks score ties.
        let mut scores = HashMap::new();
        for &rank in &anchors {
            let mask = masks[rank as usize];
            scores.entry(mask).or_insert_with(|| masks.iter().filter(|&&other| mask & other == 0).count());
        }
        anchors.sort_unstable_by_key(|&rank| (std::cmp::Reverse(scores[&masks[rank as usize]]), rank));
        anchors.truncate(ANCHORS);
        for (ordinal, &rank) in anchors.iter().enumerate() {
            tags[ids[rank as usize] as usize] = ANCHOR_TAG | ((ordinal as u32) << 16) | rank;
        }
        Ok(Self { tags, masks, anchors, tails })
    }
}

#[derive(Clone, Copy)]
struct AnchorInputs<'a> {
    queue: &'a CommandQueue,
    single: &'a Buffer,
    pairs: &'a Buffer,
    ids: &'a Buffer,
    pair_count: u32,
}

impl AnchorScreen {
    fn new(device: &metal::DeviceRef, rows: &ModelRows, capacity: u32) -> Result<Self, String> {
        let combos = rows.combos.as_ref().ok_or("missing anchor pair table")?;
        let ids = combos.ranks.checked_live_ids()?;
        let live = ids.len();
        if live > MAX_LIVE || combos.args[0] as usize != live * (live + 1) / 2 || combos.args[2] != combos.args[0] {
            return Err("anchor route requires a complete 24-bit pair table".into());
        }
        let n = rows.live.len();
        let bytes = n.checked_mul(STRIDE).ok_or("anchor model size overflow")?;
        let single = rows.singles.as_ref().ok_or("missing anchor single table")?;
        if rows.buffer.length() < bytes as u64
            || combos.values.length() < u64::from(combos.args[0]) * 32
            || single.length() < (n as u64 + 1) * 36
            || !(32..=SETTLED_SCREEN_CAP).contains(&capacity)
        {
            return Err("incomplete anchor table or invalid scratch size".into());
        }
        // SAFETY: the prior row/pair writes completed and the checked shared
        // mapping remains immutable through construction.
        let packed = unsafe { std::slice::from_raw_parts(rows.buffer.contents().cast::<u8>(), bytes) };
        let c = Classification::build(packed, n, ids)?;
        let (select, finish) = Screen::anchor_pipelines(device, n as u32, combos.split_diagonal)?;
        Ok(Self {
            select,
            finish,
            ranks: upload(device, &c.tags)?,
            masks: upload(device, &c.masks)?,
            anchors: upload(device, &c.anchors)?,
            tails: upload(device, &c.tails)?,
            tickets: shared_buffer(device, capacity as usize * GLOBAL_TICKET_BYTES)?,
            hits: shared_buffer(device, capacity as usize * size_of::<u32>())?,
            counts: shared_buffer(device, size_of::<[u32; 3]>())?,
            capacity,
            audited_triple: None,
            tags: c.tags,
            output_masks: c.masks,
        })
    }

    fn scan(
        &mut self,
        inputs: AnchorInputs<'_>,
        header: &[u8; 80],
        start: u32,
        count: u32,
        bound: &[u8; 32],
    ) -> Result<(Vec<u32>, u32), String> {
        if count == 0 || count > SETTLED_SCREEN_CAP || start.checked_add(count - 1).is_none() {
            return Err("invalid anchor screen range".into());
        }
        let pair_reserved = self.capacity * 92 / 100;
        let pair_cap = pair_reserved.min(count);
        let cap = pair_cap + (self.capacity - pair_reserved).min(count);
        if self.counts.length() < size_of::<[u32; 3]>() as u64
            || u64::from(cap) * GLOBAL_TICKET_BYTES as u64 > self.tickets.length()
            || u64::from(self.capacity) * 4 > self.hits.length()
        {
            return Err("short anchor dispatch buffers".into());
        }
        let mut args = [0u32; 41];
        prepare_header(&mut args, header[..76].try_into().unwrap(), true);
        args[11..16].copy_from_slice(&[start, self.tags.len() as u32, inputs.pair_count, 0, inputs.pair_count]);
        args[16..24].copy_from_slice(&blake3::platform::words_from_le_bytes_32(bound));
        args[40] = self.capacity;
        // SAFETY: exclusive access to three aligned counters, sized above.
        unsafe { self.counts.contents().cast::<[u32; 3]>().write([0; 3]) };
        autoreleasepool(|| {
            let cmd = metal_combined::checked_command(inputs.queue)?;
            for (pipeline, threads, selecting) in [(&self.select, count, true), (&self.finish, cap, false)] {
                let enc = metal_combined::checked_encoder(cmd)?;
                enc.set_compute_pipeline_state(pipeline);
                enc.set_bytes(0, std::mem::size_of_val(&args) as u64, args.as_ptr().cast());
                for (index, buffer) in [
                    (2, inputs.single),
                    (3, inputs.pairs),
                    (4, &self.counts),
                    (5, &self.hits),
                    (7, inputs.ids),
                    (9, &self.tickets),
                    (11, &self.anchors),
                ] {
                    enc.set_buffer(index, Some(buffer), 0);
                }
                enc.set_bytes(10, 4, (&cap as *const u32).cast());
                enc.set_bytes(14, 4, (&pair_cap as *const u32).cast());
                if selecting {
                    enc.set_buffer(1, Some(&self.ranks), 0);
                    enc.set_buffer(13, Some(&self.masks), 0);
                } else {
                    enc.set_buffer(12, Some(&self.tails), 0);
                }
                enc.dispatch_threads(MTLSize::new(u64::from(threads), 1, 1), MTLSize::new(128, 1, 1));
                enc.end_encoding();
            }
            cmd.commit();
            cmd.wait_until_completed();
            if cmd.status() != MTLCommandBufferStatus::Completed {
                return Err("Metal anchor screen failed".into());
            }
            // SAFETY: the completed command wrote these three checked counters.
            let counters = unsafe { self.counts.contents().cast::<[u32; 3]>().read() };
            let (found, evaluated) = validate_counts(counters, count, pair_cap, cap, self.capacity)?;
            // SAFETY: the checked hit count fits the allocation and the command is complete.
            let hits = unsafe { std::slice::from_raw_parts(self.hits.contents().cast::<u32>(), found as usize) };
            let mut hits = hits.to_vec();
            hits.sort_unstable();
            if !valid_sorted_hits(&hits, start, count) {
                return Err("Metal anchor screen returned invalid nonces".into());
            }
            Ok((hits, evaluated))
        })
    }

    fn cpu_arity(&self, key: &[u8; 32]) -> Option<u32> {
        let mut live = 0;
        let mut anchors = 0;
        let mut common = u32::MAX;
        for sample in share_indices(key, self.tags.len() as u32) {
            let tag = self.tags[sample as usize];
            if tag != 0 {
                live += 1;
                if live > 3 {
                    return None;
                }
                anchors += u32::from(tag < LIVE_TAG);
                common &= self.output_masks[(tag & RANK_MASK) as usize];
            }
        }
        (live < 3 || anchors == 1 && common == 0).then_some(live)
    }
}

fn validate_counts(
    [pairs, hits, triples]: [u32; 3],
    count: u32,
    pair_cap: u32,
    cap: u32,
    hit_cap: u32,
) -> Result<(u32, u32), String> {
    let evaluated = pairs.checked_add(triples).ok_or("anchor counter overflow")?;
    if pair_cap > cap
        || pairs > pair_cap
        || triples > cap - pair_cap
        || evaluated > count
        || hits > evaluated
        || hits > hit_cap
    {
        return Err("anchor screen exceeded its partition or returned invalid counters".into());
    }
    Ok((hits, evaluated))
}

impl AnchorScreen {
    // Recompute every eligible probe with the consensus CPU implementation.
    // Startup must see a recovered triple and exercise both sides of its exact digest.
    #[allow(clippy::too_many_arguments)]
    fn audit(
        &mut self,
        inputs: AnchorInputs<'_>,
        model: &Model,
        dataset: &SharedDataset,
        header: &[u8; 80],
        start: u32,
        count: u32,
        startup: bool,
    ) -> Result<(), String> {
        let mut scratch = neb_pow::shares::ShareBuffers::new();
        let mut target = [0xff; 32];
        target[31] = 0x7f;
        let windows = if startup { 4 } else { 1 };
        let start = start.min(u32::MAX - (windows * count - 1));
        let mut h = *header;
        for window in 0..windows {
            let first = start + window * count;
            let mut expected = Vec::new();
            let mut eligible = 0;
            let mut triple = None;
            for offset in 0..count {
                let nonce = first + offset;
                h[76..].copy_from_slice(&nonce.to_le_bytes());
                let key = blake3::hash(&h);
                if let Some(arity) = self.cpu_arity(key.as_bytes()) {
                    let digest = scratch.ticket(model, &**dataset, key.as_bytes());
                    eligible += 1;
                    if Target(target).admits(&digest) {
                        expected.push(nonce);
                    }
                    if arity == 3 && digest != [0; 32] {
                        triple = Some((nonce, digest));
                    }
                }
            }
            let (hits, evaluated) = self.scan(inputs, header, first, count, &target)?;
            if evaluated != eligible || hits != expected {
                return Err("anchor screen disagrees with CPU eligibility or tickets".into());
            }
            let mut witness_header = *header;
            if !startup
                && triple.is_none()
                && let Some((previous, nonce)) = self.audited_triple
            {
                // A 16-nonce periodic probe rarely contains an eligible triple.
                // Recheck one known triple against a fresh consensus CPU ticket.
                witness_header = previous;
                witness_header[76..].copy_from_slice(&nonce.to_le_bytes());
                let key = blake3::hash(&witness_header);
                triple = Some((nonce, scratch.ticket(model, &**dataset, key.as_bytes())));
            }
            if let Some((nonce, digest)) = triple {
                let below = crate::minus_one(&digest).ok_or("missing nonzero anchor audit ticket")?;
                if self.scan(inputs, &witness_header, nonce, 1, &digest)? != (vec![nonce], 1)
                    || self.scan(inputs, &witness_header, nonce, 1, &below)? != (vec![], 1)
                {
                    return Err("anchor ticket disagrees with exact CPU boundary".into());
                }
                self.audited_triple = Some((witness_header, nonce));
                return Ok(());
            }
            if !startup {
                return Ok(());
            }
        }
        Err("no recovered triple in CPU qualification probes".into())
    }
}

impl MetalScanner {
    pub(super) fn anchored_range(
        &mut self,
        model: &Model,
        header: &[u8; 80],
        start: u32,
        count: u32,
        bound: &[u8; 32],
        audit_due: bool,
    ) -> Option<(Vec<u32>, u32)> {
        if !(MINING_SCREEN_CAP..=SETTLED_SCREEN_CAP).contains(&count) || start.checked_add(count - 1).is_none() {
            return None;
        }
        if !self.screen.as_ref()?.global_available() {
            return None;
        }
        let rows = self.rows.as_mut()?;
        let tables = rows.combos.as_ref()?;
        if !tables.global_qualified || matches!(tables.anchors, AnchorRoute::Disabled) {
            return None;
        }
        let new = matches!(tables.anchors, AnchorRoute::Pending);
        if new {
            let rate = tables.global_pair_rate?;
            if !in_density_band(rate) || tables.args[0] != tables.args[2] {
                return None;
            }
            let capacity = productive_ticket_capacity(SETTLED_SCREEN_CAP, rate, tables.global_capacity_floor);
            match autoreleasepool(|| AnchorScreen::new(&self.device, rows, capacity)) {
                Ok(anchor) => rows.combos.as_mut()?.anchors = AnchorRoute::Active(Box::new(anchor)),
                Err(reason) => {
                    rows.combos.as_mut()?.anchors = AnchorRoute::Disabled;
                    eprintln!("Metal Kepler 64-anchor setup fallback: {reason}");
                    return None;
                }
            }
        }
        let tables = rows.combos.as_mut()?;
        let inputs = AnchorInputs {
            queue: &self.queue,
            single: rows.singles.as_ref()?,
            pairs: &tables.values,
            ids: tables.ranks.ids_buffer(),
            pair_count: tables.args[0],
        };
        let AnchorRoute::Active(anchor) = &mut tables.anchors else { return None };
        let result = (|| {
            if new {
                anchor.audit(inputs, model, &self.dataset, header, start, PROBE_CAP, true)?;
                eprintln!("Metal Kepler 64-anchor three-row scanner verified");
            } else if audit_due {
                anchor.audit(inputs, model, &self.dataset, header, start, 16, false)?;
            }
            anchor.scan(inputs, header, start, count, bound)
        })();
        match result {
            Ok(batch) => Some(batch),
            Err(reason) => {
                // Discard the entire staged result. The caller runs the stock
                // pair path once for this same range and counts only that result.
                tables.anchors = AnchorRoute::Disabled;
                eprintln!("Metal Kepler 64-anchor fallback to pair scanner: {reason}");
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn density_band_includes_nearby_models() {
        let rate = |n: f64| {
            let p = n / 13_404.;
            let q = 1. - p;
            q.powi(14) * (q * q + 16. * p * q + 120. * p * p)
        };
        for n in [5465., 5466., 5467.] {
            assert!(in_density_band(rate(n)));
        }
        assert!(in_density_band(0.015) && in_density_band(0.017));
        for r in [0.01499, 0.01701, f64::NAN] {
            assert!(!in_density_band(r));
        }
    }

    #[test]
    fn counters_must_fit_each_partition_and_the_nonce_range() {
        assert_eq!(validate_counts([5, 7, 2], 8, 5, 7, 7), Ok((7, 7)));
        for (c, count, hits) in [
            ([6, 0, 0], 8, 8),
            ([0, 0, 3], 8, 8),
            ([5, 0, 2], 6, 8),
            ([1, 2, 0], 8, 8),
            ([5, 5, 0], 8, 4),
            ([u32::MAX, 0, 1], 8, 8),
        ] {
            assert!(validate_counts(c, count, 5, 7, hits).is_err());
        }
    }

    #[test]
    fn classification_uses_current_gradients_and_stable_rank_order() {
        let mut rows = vec![0; 65 * STRIDE];
        let ids = (0..65).collect::<Vec<_>>();
        let initial = Classification::build(&rows, 65, &ids).unwrap();
        assert_eq!(initial.anchors, ids[..64]);
        assert_eq!(initial.tags[64], LIVE_TAG | 64);
        // Row 0 now has convolution support. Row 64 takes its anchor place.
        rows[0] = 1;
        rows[64 * STRIDE + 2800] = 1;
        rows[64 * STRIDE + 2832] = 1;
        rows[64 * STRIDE + 3600] = (-3i8) as u8;
        rows[64 * STRIDE + 3602] = 4;
        let changed = Classification::build(&rows, 65, &ids).unwrap();
        assert_eq!(changed.anchors, ids[1..]);
        assert_eq!(changed.tags[0], LIVE_TAG);
        assert_eq!(changed.masks[64], 1);
        assert_eq!(changed.tails[64 * TAIL], -12);
        assert!(Classification::build(&rows, 64, &ids).is_err());
        let mut invalid = ids;
        invalid[64] = 65;
        assert!(Classification::build(&rows, 65, &invalid).is_err());
    }
}

#[cfg(test)]
#[path = "metal_anchor_device_test.rs"]
mod metal_anchor_device_test;
