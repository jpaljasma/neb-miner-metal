//! Kepler recovery for pair-only jobs and opt-in recovery with a complete TESS triple table.
//! The decision and residuals belong to one immutable model and rank order.
use super::*;

const _: () = assert!(MAX_SCREEN <= 1 << 24);
const LIVE: u16 = 1 << 15;
const ANCHOR: u16 = LIVE;
const ORDINARY: u16 = ANCHOR | 1 << 14;

// For up to 5,035 ranks, three offsets sum to at most 15,102.
// The gap between tags is 15,104, and 4 * anchor == 3 * ordinary.
// The Metal scan uses these bounds to reject four draws or three ordinary ones.
const TRIPLE_ANCHOR_LIMIT: usize = 5035;
const TRIPLE_ANCHOR: u16 = 45_312;
const TRIPLE_ORDINARY: u16 = 60_416;
const _: () = assert!(TRIPLE_ORDINARY as usize + TRIPLE_ANCHOR_LIMIT <= 1 << 16);
const _: () = assert!(3 * (TRIPLE_ANCHOR_LIMIT - 1) < (TRIPLE_ORDINARY - TRIPLE_ANCHOR) as usize);
const _: () = assert!(4 * TRIPLE_ANCHOR as u32 == 3 * TRIPLE_ORDINARY as u32);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::metal_scanner) enum Mode {
    PairAnchors,
    TripleAnchors,
    Bitmap,
}

pub(in crate::metal_scanner) enum Decision {
    Unknown,
    Off(Mode),
    Ready(Box<Residuals>),
}

pub(in crate::metal_scanner) struct Residuals {
    pub(super) bitmap: Option<Buffer>,
    tags: Buffer,
    masks: Buffer,
    tails: Buffer,
    table: Option<Buffer>,
}

impl Residuals {
    pub(super) fn buffers(&self) -> impl Iterator<Item = &Buffer> {
        [&self.tags, &self.masks, &self.tails].into_iter().chain(&self.table)
    }
}

pub(super) struct Pipeline {
    mode: Mode,
    pub(super) scan: PairScan,
    builder: Option<ComputePipelineState>,
}

// Estimate the added probability of exactly three live draws relative to the
// existing 0-2 draws. The independent TESS probability cancels. Sampling is
// for scheduling only. The shader checks every actual draw, including repeats.
fn projected_gain(rows: usize, masks: &[u32], anchors: &[bool]) -> f64 {
    if anchors.len() != masks.len() {
        return 0.0;
    }
    estimate(rows, masks, |a, b, c| anchors[a] || anchors[b] || anchors[c])
}

fn estimate(rows: usize, masks: &[u32], covered: impl Fn(usize, usize, usize) -> bool) -> f64 {
    let n = masks.len();
    if n == 0 || n >= rows {
        return 0.0;
    }
    const TRIALS: usize = 32768;
    let mut state = 0x9e37_79b9u32;
    let mut draw = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        ((u64::from(state) * n as u64) >> 32) as usize
    };
    let mut accepted = 0;
    for _ in 0..TRIALS {
        let (a, b, c) = (draw(), draw(), draw());
        if masks[a] & masks[b] & masks[c] == 0 && covered(a, b, c) {
            accepted += 1;
        }
    }
    let odds = n as f64 / (rows - n) as f64;
    let relative = 560.0 * odds.powi(3) / (1.0 + 16.0 * odds + 120.0 * odds * odds);
    relative * accepted as f64 / TRIALS as f64
}

pub(super) fn select(s: &mut MetalScanner, pipeline: &mut Option<Pipeline>, can_triple: bool) -> bool {
    let Some(c) = s.rows.as_ref().and_then(|r| r.combos.as_ref()) else { return false };
    if c.args[0] != c.args[2] {
        return false;
    }
    let mode = if !can_triple {
        Mode::PairAnchors
    } else if c.ranks.live_ids().len() > PAIR_LIMIT {
        Mode::Bitmap
    } else {
        Mode::TripleAnchors
    };
    // A TESS change can switch the anchor tag layout without changing Kepler.
    // Never reuse a decision or rank tags with a different shader.
    match &c.recovery {
        Decision::Ready(_) if pipeline.as_ref().is_some_and(|p| p.mode == mode) => {
            return true;
        }
        Decision::Off(last) if *last == mode => return false,
        _ => {}
    }
    s.rows.as_mut().unwrap().combos.as_mut().unwrap().recovery = Decision::Unknown;
    let decision = match build::<false>(s, pipeline, mode) {
        Ok(Some(data)) => {
            eprintln!("Metal Kepler recovery ready");
            Decision::Ready(Box::new(data))
        }
        Ok(None) => Decision::Off(mode),
        Err(e) => {
            eprintln!("Metal Kepler recovery unavailable: {e}");
            Decision::Off(mode)
        }
    };
    let ready = matches!(decision, Decision::Ready(_));
    s.rows.as_mut().unwrap().combos.as_mut().unwrap().recovery = decision;
    ready
}

fn upload<T: Copy>(device: &Device, source: &[T]) -> Result<Buffer, String> {
    let buffer = shared_buffer(device, size_of_val(source))?;
    // SAFETY: newly allocated, non-aliasing buffer of the exact mapping size.
    unsafe { std::ptr::copy_nonoverlapping(source.as_ptr(), buffer.contents().cast::<T>(), source.len()) }
    Ok(buffer)
}

fn build<const REPLAY: bool>(
    s: &MetalScanner,
    pipeline: &mut Option<Pipeline>,
    mode: Mode,
) -> Result<Option<Residuals>, String> {
    let rows = s.rows.as_ref().ok_or("missing Kepler model")?;
    let c = rows.combos.as_ref().ok_or("missing Kepler pairs")?;
    let ids = c.ranks.checked_live_ids()?;
    let n = ids.len();
    // Offline comparisons force the same anchor selector on lighter fixtures.
    let minimum = if REPLAY { 1 } else { 4096 };
    if !is_m1_max(&s.device) || rows.live.len() != 13_404 || !(minimum..=DENSE_KEPLER_LIMIT).contains(&n) {
        return Ok(None);
    }
    let len = rows.live.len() * STRIDE;
    if rows.buffer.length() < len as u64 || c.args[2] as usize != n * (n + 1) / 2 {
        return Err("invalid Kepler row or pair count".into());
    }
    // SAFETY: prepare retired the last pair slice. Packed rows remain read-only.
    let data = unsafe { std::slice::from_raw_parts(rows.buffer.contents().cast::<u8>(), len) };
    if mode == Mode::TripleAnchors && n > TRIPLE_ANCHOR_LIMIT {
        return Ok(None);
    }
    let dense = mode == Mode::Bitmap;
    let mut anchors = Vec::with_capacity(if dense { 0 } else { n });
    for &sample in ids {
        if sample as usize >= rows.live.len() {
            return Err("invalid Kepler sample".into());
        }
        if dense {
            continue;
        }
        let offset = sample as usize * STRIDE;
        anchors.push(data[offset..offset + 2800].iter().all(|&x| x == 0));
    }
    // Discovery found wins above 5% anchors and ~17% more eligible tickets.
    // Avoid even the mask scan on low-coverage models.
    if !REPLAY && !dense && anchors.iter().filter(|&&a| a).count() * 20 < n {
        return Ok(None);
    }
    let row = |sample: u32| &data[sample as usize * STRIDE..][..ROW];
    let masks: Vec<u32> = ids
        .iter()
        .map(|&sample| {
            let r = row(sample);
            if r[2832..3600].iter().all(|&v| v == 0) {
                return 0;
            }
            r[2800..2832].iter().enumerate().fold(0, |m, (i, &v)| m | (u32::from(v != 0) << i))
        })
        .collect();
    if !REPLAY && !dense && projected_gain(rows.live.len(), &masks, &anchors) < 0.15 {
        return Ok(None);
    }

    let mut tags = vec![0u16; rows.live.len()];
    // Last record is the empty row, also used for singleton residuals.
    let mut tails = vec![[0i8; 64]; n + 1];
    for (rank, &sample) in ids.iter().enumerate() {
        let r = row(sample);
        let base = match mode {
            Mode::Bitmap => LIVE,
            Mode::PairAnchors => {
                if anchors[rank] {
                    ANCHOR
                } else {
                    ORDINARY
                }
            }
            Mode::TripleAnchors => {
                if anchors[rank] {
                    TRIPLE_ANCHOR
                } else {
                    TRIPLE_ORDINARY
                }
            }
        };
        tags[sample as usize] = base + rank as u16;
        for (w, term) in tails[rank].iter_mut().enumerate() {
            *term = (r[3600 + w / 32] as i8) * (r[3602 + w % 32] as i8);
        }
    }
    let args = [c.args[2], n as u32];
    let count = args[0] + args[1] + 1;
    if pipeline.as_ref().is_none_or(|p| p.mode != mode) {
        let options = Options::TRIPLES;
        let (scan, builder) = PairScan::compile(s, true, true, options, mode != Mode::PairAnchors, Some(mode))?;
        *pipeline = Some(Pipeline { mode, scan, builder });
    }
    let bitmap = if dense {
        let mut support = vec![[0u32; 43]; n];
        for (bits, &sample) in support.iter_mut().zip(ids) {
            let r = row(sample);
            for j in 0..1360 {
                let term = if j < 40 { &r[4 * j..4 * j + 4] } else { &r[80 + 2 * j..82 + 2 * j] };
                if term.iter().any(|&x| x != 0) {
                    bits[j / 32] |= 1u32 << (j % 32);
                }
            }
        }
        let input = upload(&s.device, &support)?;
        let words = (args[0] as usize).div_ceil(32);
        let bits = shared_buffer(&s.device, words * 4)?;
        let pipeline = pipeline.as_ref().unwrap().scan.bitmap_builder.as_ref().ok_or("missing bitmap pipeline")?;
        let cmd = checked_command(&s.queue)?;
        let enc = checked_encoder(cmd)?;
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(&input), 0);
        enc.set_buffer(1, Some(&bits), 0);
        enc.set_bytes(2, 4, args.as_ptr().cast());
        enc.dispatch_thread_groups(MTLSize::new(u64::from(args[0].div_ceil(128)), 1, 1), MTLSize::new(128, 1, 1));
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        if cmd.status() != MTLCommandBufferStatus::Completed {
            return Err("bitmap dispatch failed".into());
        }
        // SAFETY: the completed dispatch initialized every word, including
        // the partial last group. The bitmap stays read-only for this model.
        let map = unsafe { std::slice::from_raw_parts(bits.contents().cast::<u32>(), words) };
        let disjoint = |a: usize, b: usize| {
            let hi = a.max(b);
            let index = hi * (hi + 1) / 2 + a.min(b);
            map[index / 32] & (1 << (index % 32)) != 0
        };
        // Screening lost about 4% in the paired replay. Skip marginal
        // coverage before allocating the much larger residual table.
        if estimate(rows.live.len(), &masks, |a, b, c| disjoint(a, b) || disjoint(a, c) || disjoint(b, c)) < 0.05 {
            return Ok(None);
        }
        eprintln!("Metal dense Kepler bitmap ready");
        Some(bits)
    } else {
        None
    };
    let mut result = Residuals {
        bitmap,
        tags: upload(&s.device, &tags)?,
        masks: upload(&s.device, &masks)?,
        tails: upload(&s.device, &tails)?,
        table: None,
    };
    let Some(builder) = &pipeline.as_ref().unwrap().builder else {
        // The split anchor finisher reads the original pairs, IDs and singles.
        eprintln!("Metal intermediate Kepler anchors ready");
        return Ok(Some(result));
    };
    let table = shared_buffer(&s.device, count as usize * 32)?;
    let singles = rows.singles.as_ref().ok_or("missing singles")?;
    let cmd = checked_command(&s.queue)?;
    let enc = checked_encoder(cmd)?;
    enc.set_compute_pipeline_state(builder);
    for (i, b) in [&c.values, singles, c.ranks.ids_buffer(), &result.tails, &table].into_iter().enumerate() {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    enc.set_bytes(5, size_of_val(&args) as u64, args.as_ptr().cast());
    enc.dispatch_thread_groups(MTLSize::new(u64::from(count.div_ceil(128)), 1, 1), MTLSize::new(128, 1, 1));
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    if cmd.status() != MTLCommandBufferStatus::Completed {
        return Err("residual dispatch failed".into());
    }
    result.table = Some(table);
    Ok(Some(result))
}

// Independent selector for the audit. Read the original packed samples,
// without using GPU tags, ranks, masks or the estimated probability.
pub(super) fn recoverable(s: &MetalScanner, key: &[u8; 32]) -> bool {
    let rows = s.rows.as_ref().unwrap();
    let mut count = 0;
    let dense = rows.combos.as_ref().unwrap().ranks.live_ids().len() > PAIR_LIMIT;
    let mut selected = [&[][..]; 3];
    let mut anchor = false;
    let mut common = u32::MAX;
    for sample in slot_indices(key, 0, s.dataset.n()) {
        if !rows.live[sample as usize] {
            continue;
        }
        count += 1;
        if count > 3 {
            return false;
        }
        let offset = sample as usize * STRIDE;
        // SAFETY: checked by build before the immutable cache became ready.
        let r = unsafe { std::slice::from_raw_parts(rows.buffer.contents().cast::<u8>().add(offset), ROW) };
        selected[count - 1] = r;
        anchor |= r[..2800].iter().all(|&v| v == 0);
        if r[2832..3600].iter().all(|&v| v == 0) {
            common = 0;
        } else {
            for (o, &v) in r[2800..2832].iter().enumerate() {
                if v == 0 {
                    common &= !(1 << o);
                }
            }
        }
    }
    if count != 3 || common != 0 {
        return false;
    }
    if anchor || !dense {
        return anchor;
    }
    [(0, 1), (1, 2), (0, 2)].into_iter().any(|(i, j)| {
        (0..1360).all(|w| {
            let range = if w < 40 { 4 * w..4 * w + 4 } else { 80 + 2 * w..82 + 2 * w };
            [i, j].into_iter().any(|q| selected[q][range.clone()].iter().all(|&x| x == 0))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "exclusive M1 Max, NEB_COMBINED_PAIRS=1 and NEB_MAINNET_DATASET required"]
    fn direct_anchor_replay() -> Result<(), String> {
        use neb_pow::shares::combined_ticket;
        use std::time::Instant;
        let ds = super::super::tests::public_data();
        let mut a = MetalScanner::for_slot(ds[0].clone(), 0)?;
        let mut b = MetalScanner::for_slot(ds[1].clone(), 1)?;
        let mut slots = [&mut a, &mut b];
        for s in &mut slots {
            s.enable_screen();
            s.set_combined_mode(true)?;
        }
        let recent = include_bytes!("../../../../pow/bench/results/2026-12-13-combined-pairs/recent/slot-0.bin");
        let rpc = include_bytes!(
            "../../../../pow/bench/results/2026-12-04-combined-inputs/fixtures/rpc-23729/slot-0.weights"
        );
        let tess = Model::from_packed(
            Arch::Kep1,
            include_bytes!("../../../../pow/bench/results/2026-12-13-combined-pairs/recent/slot-1.bin"),
        )?;
        slots[1].set_weights(&tess)?;
        let table1 = Table::build(&tess, &*ds[1], 4, vec![])?;
        let mut miner = PairMiner { options: Options::TRIPLES, ..Default::default() };
        let mode = Mode::TripleAnchors;
        let options = Options { cached_anchors: true, ..Options::TRIPLES };
        let (scan, builder) = PairScan::compile(slots[0], true, true, options, true, Some(mode))?;
        let mut pipelines = [Some(Pipeline { mode, scan, builder }), None];
        let seed = std::env::var("NEB_ANCHOR_SEED").ok();
        let blocks = if seed.is_some() { 32 } else { 0 };
        println!("\nfixture,block,arm,screened,completed,hits,wall_ns");
        for (fixture, packed) in [("recent", recent), ("rpc", rpc)] {
            let model = Model::from_packed(Arch::Kep1, packed)?;
            slots[0].set_weights(&model)?;
            super::super::tests::finish(&mut miner, &mut slots)?;
            let table0 = Table::build(&model, &*ds[0], 4, vec![])?;
            let mut caches = [Decision::Unknown, Decision::Unknown];
            for i in [1, 0] {
                let data = if fixture == "recent" {
                    assert!(build::<false>(slots[0], &mut pipelines[i], mode)?.is_none());
                    build::<true>(slots[0], &mut pipelines[i], mode)?
                } else {
                    build::<false>(slots[0], &mut pipelines[i], mode)?
                }
                .ok_or("unsupported anchor model")?;
                assert_eq!(data.table.is_none(), i == 1);
                eprintln!(
                    "{fixture} direct={} extra_table_bytes={}",
                    i == 1,
                    data.table.as_ref().map_or(0, |t| t.length())
                );
                caches[i] = Decision::Ready(Box::new(data));
            }
            let swap = |slots: &mut [&mut MetalScanner; 2], cache: &mut Decision| {
                std::mem::swap(&mut slots[0].rows.as_mut().unwrap().combos.as_mut().unwrap().recovery, cache);
            };
            let mut h = [0x79; 80];
            let start = u32::MAX - 65538;
            let mut scratch = vec![];
            let mut witness = None;
            let mut expected = Vec::new();
            for nonce in start..=u32::MAX {
                h[76..].copy_from_slice(&nonce.to_le_bytes());
                let key = *blake3::hash(&h).as_bytes();
                let draws = |i: usize, t: &Table| {
                    slot_indices(&key, i, ds[i].n()).into_iter().filter(|&r| t.live_rows()[r as usize]).count()
                };
                if draws(1, &table1) > 3 {
                    continue;
                }
                if draws(0, &table0) > 2 {
                    if !recoverable(slots[0], &key) {
                        continue;
                    }
                    let digests = [
                        table0.eval_slot(&key, 0, &mut scratch).digest,
                        table1.eval_slot(&key, 1, &mut scratch).digest,
                    ];
                    witness = Some((nonce, combined_ticket(&digests, &key)));
                }
                expected.push(nonce);
            }
            let (nonce, bound) = witness.ok_or("no recovered triple")?;
            let mut lower = bound;
            for byte in &mut lower {
                *byte = byte.wrapping_sub(1);
                if *byte != 255 {
                    break;
                }
            }
            for i in 0..2 {
                swap(&mut slots, &mut caches[i]);
                let scan = &mut pipelines[i].as_mut().unwrap().scan;
                let small = shared_buffer(&slots[0].device, 80 * 127)?;
                let full = std::mem::replace(&mut scan.pending, small);
                let (hits, done) = scan.run_path::<true>(&mut slots, &h, start, 65539, &[255; 32])?;
                assert_eq!(hits, expected);
                assert_eq!(done as usize, expected.len());
                scan.pending = full;
                assert_eq!(scan.run_path::<true>(&mut slots, &h, nonce, 1, &bound)?, (vec![nonce], 1));
                assert_eq!(scan.run_path::<true>(&mut slots, &h, nonce, 1, &lower)?, (vec![], 1));
                swap(&mut slots, &mut caches[i]);
            }
            let mut target = [255; 32];
            target[30..].fill(0);
            let chunk = miner.chunk;
            for block in 0..=blocks {
                let input = format!("anchor-pair:{}:{fixture}:{block}", seed.as_deref().unwrap_or("parity"));
                h[..32].copy_from_slice(blake3::hash(input.as_bytes()).as_bytes());
                let mut results = [Vec::with_capacity(4), Vec::with_capacity(4)];
                let order = if block % 2 == 0 { [0, 1] } else { [1, 0] };
                for arm in order {
                    swap(&mut slots, &mut caches[arm]);
                    let scan = &mut pipelines[arm].as_mut().unwrap().scan;
                    let begin = Instant::now();
                    for j in 0..4 {
                        results[arm].push(scan.run_path::<true>(&mut slots, &h, j * chunk, chunk, &target)?);
                    }
                    let ns = begin.elapsed().as_nanos();
                    swap(&mut slots, &mut caches[arm]);
                    let done: u32 = results[arm].iter().map(|r| r.1).sum();
                    let hits: usize = results[arm].iter().map(|r| r.0.len()).sum();
                    println!("{fixture},{block},{},{},{done},{hits},{ns}", ["cached", "direct"][arm], 4 * chunk);
                }
                assert_eq!(results[0], results[1]);
                if block == 0 {
                    for (j, recovered) in results[1].iter().enumerate() {
                        let stock =
                            miner.scan.as_mut().unwrap().run(&mut slots, &h, j as u32 * chunk, chunk, &target)?;
                        assert!(stock.1 < recovered.1 && stock.0.iter().all(|n| recovered.0.binary_search(n).is_ok()));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn projection_counts_repeats_and_checks_shared_outputs() {
        let full = projected_gain(10, &[0; 4], &[true; 4]);
        let p = 0.4f64;
        let expected = 560.0 * p.powi(3) * (1.0 - p).powi(13) / eligibility(4, 10, 10);
        assert!((full - expected).abs() < 1e-12);
        assert_eq!(projected_gain(10, &[4; 4], &[true; 4]), 0.);
        assert_eq!(projected_gain(10, &[0; 4], &[false; 4]), 0.);
        assert_eq!(projected_gain(10, &[], &[]), 0.);
        assert!((estimate(10, &[0; 4], |_, _, _| true) - expected).abs() < 1e-12);
        assert_eq!(estimate(10, &[0; 4], |_, _, _| false), 0.);
        assert_eq!(estimate(10, &[8; 4], |_, _, _| true), 0.);
    }
    #[test]
    #[ignore = "exclusive M1 Max, NEB_COMBINED_PAIRS=1 and NEB_MAINNET_DATASET required"]
    fn adaptive_recovery_matches_cpu_after_turnover() -> Result<(), String> {
        use neb_pow::shares::combined_ticket;
        let ds = super::super::tests::public_data();
        let mut a = MetalScanner::for_slot(ds[0].clone(), 0)?;
        let mut b = MetalScanner::for_slot(ds[1].clone(), 1)?;
        let mut slots = [&mut a, &mut b];
        for s in slots.iter_mut() {
            s.enable_screen();
            s.set_combined_mode(true)?;
        }
        let mut miner = PairMiner { options: Options::TRIPLES, ..Default::default() };
        let rpc = include_bytes!(
            "../../../../pow/bench/results/2026-12-04-combined-inputs/fixtures/rpc-23729/slot-0.weights"
        );
        let hf =
            include_bytes!("../../../../pow/bench/results/2026-12-04-combined-finish/fixtures/hf-15899/slot-0.weights");
        let trained = include_bytes!("../../../../pow/bench/results/2026-11-28-m1-max/fixtures/kepler-C.weights");
        let tess = Model::from_packed(
            Arch::Kep1,
            include_bytes!(
                "../../../../pow/bench/results/2026-12-04-combined-inputs/fixtures/rpc-23729/slot-1.weights"
            ),
        )?;
        let table1 = Table::build(&tess, &*ds[1], 4, vec![])?;
        slots[1].set_weights(&tess)?;
        for (weights, active) in [(trained, false), (rpc, true), (hf, true), (trained, false)] {
            let model = Model::from_packed(Arch::Kep1, weights)?;
            slots[0].set_weights(&model)?;
            let table0 = Table::build(&model, &*ds[0], 4, vec![])?;
            for _ in 0..32 {
                miner.prepare(&mut slots)?;
                let c = slots[0].rows.as_ref().unwrap().combos.as_ref().unwrap();
                if c.args[0] == c.args[2] {
                    break;
                }
                assert!(!miner.use_recovery);
            }
            assert_eq!(miner.use_recovery, active);
            let base = miner.scan.as_mut().unwrap();
            assert_eq!(base.output.counts.length(), 12);
            assert_eq!(base.pending.length(), 40 * u64::from(SURVIVORS));
            let mut h = [0x62u8; 80];
            let start = u32::MAX - 65538;
            let mut expected = Vec::new();
            let mut extra = None;
            let mut below = Vec::new();
            let mut scratch = vec![];
            let t = slots[1].rows.as_ref().unwrap().combos.as_ref().unwrap().ranks.view();
            let k = slots[0].rows.as_ref().unwrap().combos.as_ref().unwrap().ranks.view();
            let target = [127; 32];
            for nonce in start..=u32::MAX {
                h[76..].copy_from_slice(&nonce.to_le_bytes());
                let key = *blake3::hash(&h).as_bytes();
                let live = |slot: usize, ranks: &metal_screen::RankView<'_>| {
                    slot_indices(&key, slot, ds[slot].n())
                        .into_iter()
                        .filter(|&i| ranks.get(i as usize) != u32::MAX)
                        .count()
                };
                if live(1, &t) > 2 {
                    continue;
                }
                let count = live(0, &k);
                if count > 2 && !(active && recoverable(slots[0], &key)) {
                    continue;
                }
                let digests =
                    [table0.eval_slot(&key, 0, &mut scratch).digest, table1.eval_slot(&key, 1, &mut scratch).digest];
                let ticket = combined_ticket(&digests, &key);
                if count == 3 {
                    extra = Some((nonce, ticket));
                }
                if ticket.iter().rev().cmp(target.iter().rev()).is_le() {
                    below.push(nonce);
                }
                expected.push(nonce);
            }
            let total = expected.len() as u32;
            if active {
                let (nonce, mut bound) = extra.ok_or("no recovery witness")?;
                let scan = &mut miner.recovery.as_mut().unwrap().scan;
                assert_eq!(scan.run_path::<true>(&mut slots, &h, nonce, 1, &bound)?, (vec![nonce], 1));
                for b in &mut bound {
                    *b = b.wrapping_sub(1);
                    if *b != 255 {
                        break;
                    }
                }
                assert_eq!(scan.run_path::<true>(&mut slots, &h, nonce, 1, &bound)?, (vec![], 1));
                // Force overflow in the split queues and check ordered replay.
                let small = shared_buffer(&slots[0].device, 80 * 128)?;
                let full = std::mem::replace(&mut scan.pending, small);
                assert_eq!(scan.run_path::<true>(&mut slots, &h, start, 65539, &[255; 32])?, (expected, total));
                assert_eq!(scan.run_path::<true>(&mut slots, &h, start, 65539, &target)?, (below, total));
                scan.pending = full;
            } else {
                assert!(matches!(slots[0].rows.as_ref().unwrap().combos.as_ref().unwrap().recovery, Decision::Off(_)));
                assert_eq!(base.run(&mut slots, &h, start, 65539, &[255; 32])?, (expected, total));
                assert_eq!(base.run(&mut slots, &h, start, 65539, &target)?, (below, total));
            }
        }
        Ok(())
    }
}
