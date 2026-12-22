//! Optional paired lookups for combined jobs. These are selective mining
//! operations only. The exact range, probe and reference APIs remain exhaustive.
use super::*;
use metal_combined::{checked_command, checked_encoder};
use metal_screen::RankLayout;

#[cfg(target_arch = "aarch64")]
#[path = "assist.rs"]
mod assist;
#[path = "metal_recovery.rs"]
mod recovery;
#[cfg(test)]
#[path = "kepler_screen_replay.rs"]
mod screen_replay;
#[cfg(test)]
fn check_replay_screen(scan: &PairScan, live: usize) {
    assert!(scan.light_first.is_some(), "light Kepler pipeline unavailable");
    assert_eq!(scan.use_light, live <= 4014, "unexpected Kepler screen");
}
pub(super) use recovery::Decision;

pub const CAP: u32 = 1 << 22;
const MAX_SCREEN: u32 = 4 * CAP;
const SURVIVORS: u32 = CAP / 2;
const PAIR_LIMIT: usize = 6000;
const DENSE_KEPLER_LIMIT: usize = 6500;
// A complete triangular table must fit the progressive builder's 1 GiB cap.
// Three tagged ranks must not carry into the next live-draw count.
const _: () = assert!(DENSE_KEPLER_LIMIT * (DENSE_KEPLER_LIMIT + 1) / 2 * 32 <= 1 << 30);
const _: () = assert!(3 * (DENSE_KEPLER_LIMIT - 1) < 1 << 15);

// Keep progress on construction slices. After publication, amortize the wait
// across more screens while leaving headroom for fluctuations in survivor count.
// This estimate is never used to decide which nonces are valid.
fn screen_size(probability: f64, settled: bool) -> u32 {
    let mut size = if settled { MAX_SCREEN } else { CAP };
    while size > SURVIVORS && probability * f64::from(size) > 0.9 * f64::from(SURVIVORS) {
        size /= 2;
    }
    size
}

pub fn enabled() -> bool {
    std::env::var_os("NEB_COMBINED_PAIRS").as_deref() == Some(std::ffi::OsStr::new("1"))
}

pub struct PairScan {
    ordinary_finish: Option<ComputePipelineState>,
    bitmap_builder: Option<ComputePipelineState>,
    header_cache: Option<([u8; 76], [u32; 41])>,
    pipeline: ComputePipelineState,
    first: Option<ComputePipelineState>,
    light_first: Option<ComputePipelineState>,
    use_light: bool,
    layout: RankLayout,
    can_triple: bool,
    output: Output,
    next: Option<Output>,
    pending: Buffer,
    split: bool,
    groups: Option<(ComputePipelineState, Buffer)>,
    triple_builder: Option<TripleBuilder>,
}

struct Output {
    counts: Buffer,
    hits: Buffer,
}

impl Output {
    fn new(device: &Device, records: usize, counters: usize) -> Result<Self, String> {
        Ok(Self { counts: shared_buffer(device, counters * 4)?, hits: shared_buffer(device, records * 4)? })
    }
}

// A second submission can still be running when the first one fails. Always
// drain both before a buffer, model or published prefix can change hands.
struct Submitted {
    cmd: metal::CommandBuffer,
    start: u32,
    count: u32,
    second: bool,
}

impl Drop for Submitted {
    fn drop(&mut self) {
        if !matches!(self.cmd.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error) {
            self.cmd.wait_until_completed();
        }
    }
}

impl PairScan {
    pub fn new(s: &MetalScanner, split: bool, early: bool) -> Result<Self, String> {
        Self::configured(s, split, early, Options::default(), false)
    }

    fn configured(
        s: &MetalScanner,
        split: bool,
        early: bool,
        options: Options,
        can_triple: bool,
    ) -> Result<Self, String> {
        Self::compile(s, split, early, options, can_triple, None).map(|(scan, _)| scan)
    }

    fn compile(
        s: &MetalScanner,
        split: bool,
        early: bool,
        options: Options,
        can_triple: bool,
        recovery: Option<recovery::Mode>,
    ) -> Result<(Self, Option<ComputePipelineState>), String> {
        let recover = recovery.is_some();
        debug_assert!(!recover || (options.triples && options.indirect));
        // The dedicated scanner still uses narrow ranks and cached pair builds
        // when this model exceeds the TESS triple limit.
        let dedicated = options.triples;
        debug_assert!(!dedicated || split);
        debug_assert!(!can_triple || dedicated);
        let device = &s.device;
        let optimized = can_triple && !recover && s.dataset.n() == 13_404 && is_m1_max(device);
        let mut source = [
            &format!("#define SPLIT {}\n#define EARLY {}\n", split as u8, early as u8)[..],
            &format!("#define INDIRECT {}\n#define TRIPLES {}\n", options.indirect as u8, can_triple as u8)[..],
            &format!("#define DEDICATED {}\n", dedicated as u8)[..],
            &format!("#define OPTIMIZED_KEPLER {}\n", optimized as u8)[..],
            &format!("#define KEP1_ROW_BYTES {STRIDE}\n#define KEP1_HIDDEN_MASK {HIDDEN_MASK}\n")[..],
            BLAKE3_SHADER,
            metal_combined::COMMON_SHADER,
            include_str!("../../../../pow/gpu/combined_pairs.metal"),
            if options.triples { include_str!("../../../../pow/gpu/tess_triples.metal") } else { "" },
        ]
        .join("\n");
        let separate = recovery == Some(recovery::Mode::TripleAnchors);
        let direct = separate;
        #[cfg(test)]
        let direct = direct && !options.cached_anchors;
        if recover {
            if direct {
                source.push_str("\n#define DIRECT_RECOVERY 1\n");
            }
            // Dense bitmaps and pair-only jobs retain the original dispatch.
            source.push_str(if separate { "\n#define SEPARATE 1\n" } else { "\n#define SEPARATE 0\n" });
            source.push_str(include_str!("../../../../pow/gpu/kepler_recovery.metal"));
        }
        let library = device.new_library_with_source(&source, &CompileOptions::new())?;
        let bitmap_builder = if recovery == Some(recovery::Mode::Bitmap) {
            let f = library.get_function("build_disjoint", None)?;
            let p = device.new_compute_pipeline_state_with_function(&f)?;
            if p.thread_execution_width() != 32 || p.max_total_threads_per_threadgroup() < 128 {
                return Err("unsupported bitmap width".into());
            }
            Some(p)
        } else {
            None
        };
        let residual = if recover && !direct {
            let f = library.get_function("build_residual", None)?;
            let builder = device.new_compute_pipeline_state_with_function(&f)?;
            if builder.max_total_threads_per_threadgroup() < 128 {
                return Err("unsupported residual builder width".into());
            }
            Some(builder)
        } else {
            None
        };
        let function = library.get_function(if recover { "finish_recovery" } else { "combined_pairs" }, None)?;
        let pipeline = device.new_compute_pipeline_state_with_function(&function)?;
        if pipeline.thread_execution_width() != 32 || pipeline.max_total_threads_per_threadgroup() < 128 {
            return Err("incompatible pair kernel width".into());
        }
        let ordinary_finish = if separate {
            let f = library.get_function("combined_pairs", None)?;
            let state = device.new_compute_pipeline_state_with_function(&f)?;
            if state.thread_execution_width() != 32 || state.max_total_threads_per_threadgroup() < 128 {
                return Err("unsupported ordinary width".into());
            }
            Some(state)
        } else {
            None
        };
        let groups = if options.indirect && split {
            let f = library.get_function(if recover { "recovery_groups" } else { "survivor_groups" }, None)?;
            Some((
                device.new_compute_pipeline_state_with_function(&f)?,
                shared_buffer(device, if separate { 24 } else { 12 })?,
            ))
        } else {
            None
        };
        let triple_builder = if options.triples && !recover {
            let builder = |name| {
                let f = library.get_function(name, None)?;
                let state = device.new_compute_pipeline_state_with_function(&f)?;
                if state.thread_execution_width() != 32 || state.max_total_threads_per_threadgroup() < 32 {
                    return Err(String::from("unsupported lookup builder width"));
                }
                Ok(state)
            };
            let pairs = builder("build_cached_pairs")?;
            let triples = builder("build_tess_triples")?;
            let hidden = device
                .new_compute_pipeline_state_with_function(library.get_function("tess_hidden_pairs", None)?.as_ref())?;
            let remap =
                device.new_compute_pipeline_state_with_function(library.get_function("tess_remap", None)?.as_ref())?;
            if hidden.thread_execution_width() != 32
                || hidden.max_total_threads_per_threadgroup() < 32
                || remap.max_total_threads_per_threadgroup() < 128
            {
                return Err("unsupported TESS auxiliary width".into());
            }
            Some(TripleBuilder {
                pairs,
                triples,
                hidden,
                remap,
                refresh: builder("tess_refresh")?,
                sparse_refresh: builder("tess_sparse_refresh")?,
            })
        } else {
            None
        };
        let first = if dedicated {
            let f = library.get_function(if recover { "screen_recovery" } else { "screen_kepler" }, None)?;
            let p = device.new_compute_pipeline_state_with_function(&f)?;
            if p.thread_execution_width() != 32 || p.max_total_threads_per_threadgroup() < 128 {
                return Err("unsupported Kepler screen".into());
            }
            Some(p)
        } else {
            None
        };
        let light_first = if optimized {
            // A failed optional specialization must not disable the stock scanner.
            library
                .get_function("screen_kepler_light", None)
                .and_then(|f| device.new_compute_pipeline_state_with_function(&f))
                .map_err(|e| eprintln!("Metal light Kepler screen unavailable: {e}"))
                .ok()
                .filter(|p| p.thread_execution_width() == 32 && p.max_total_threads_per_threadgroup() >= 128)
        } else {
            None
        };
        let counters = if recover { 4 } else { 3 };
        let records = if dedicated { SURVIVORS } else { CAP } as usize;
        Ok((
            Self {
                ordinary_finish,
                bitmap_builder,
                header_cache: None,
                first,
                light_first,
                use_light: false,
                can_triple,
                layout: if dedicated { RankLayout::Tagged16 } else { RankLayout::Tagged32 },
                groups,
                triple_builder,
                pipeline,
                output: Output::new(device, records, counters)?,
                next: dedicated.then(|| Output::new(device, records, counters)).transpose()?,
                pending: shared_buffer(
                    device,
                    if recover {
                        records * 80
                    } else if split {
                        records * 40
                    } else {
                        40
                    },
                )?,
                split,
            },
            residual,
        ))
    }

    fn output(&self, second: bool) -> Result<&Output, String> {
        if second { self.next.as_ref().ok_or_else(|| "missing second output".into()) } else { Ok(&self.output) }
    }

    fn submit<const RECOVER: bool>(
        &mut self,
        slots: &mut [&mut MetalScanner; 2],
        header: &[u8; 80],
        start: u32,
        count: u32,
        second: bool,
        target: &[u8; 32],
    ) -> Result<Submitted, String> {
        let limit = if self.first.is_some() { MAX_SCREEN } else { CAP };
        if count == 0 || count > limit || start as u64 + count as u64 > 1 << 32 {
            return Err("invalid combined pair range".into());
        }
        if slots
            .iter()
            .any(|s| s.dataset.n() > 16384 || s.device.registry_id() != self.output.counts.device().registry_id())
        {
            return Err("incompatible combined pair dataset or adapter".into());
        }
        let prefix: &[u8; 76] = header[..76].try_into().unwrap();
        let mut args = [0u32; 44];
        if self.header_cache.as_ref().is_none_or(|(key, _)| key != prefix) {
            let mut prepared = [0; 41];
            metal_screen::prepare_header(&mut prepared, prefix, true);
            self.header_cache = Some((*prefix, prepared));
        }
        let out = self.output(second)?;
        args[..41].copy_from_slice(&self.header_cache.as_ref().unwrap().1);
        args[43] = (self.pending.length() / if RECOVER { 80 } else { 40 }) as u32;
        args[11] = start;
        args[41] = count;
        for (word, b) in args[16..24].iter_mut().zip(target.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*b);
        }
        let queue = slots[0].queue.clone();
        autoreleasepool(|| -> Result<_, String> {
            // SAFETY: the previous submission completed and no GPU command can
            // access these shared counters before commit.
            unsafe {
                out.counts.contents().cast::<u32>().write_bytes(0, if RECOVER { 4 } else { 3 });
            }
            let cmd = checked_command(&queue)?;
            for pass in 0..=u32::from(self.split) {
                if pass == 1
                    && let Some((sizing, groups)) = &self.groups
                {
                    let size = checked_encoder(cmd)?;
                    size.set_compute_pipeline_state(sizing);
                    size.set_buffer(0, Some(&out.counts), 0);
                    size.set_buffer(1, Some(groups), 0);
                    size.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));
                    size.end_encoding();
                }
                let enc = checked_encoder(cmd)?;
                let pipeline = match pass {
                    0 if self.use_light => self.light_first.as_ref().unwrap(),
                    0 => self.first.as_ref().unwrap_or(&self.pipeline),
                    _ => &self.pipeline,
                };
                enc.set_compute_pipeline_state(pipeline);
                for (i, s) in slots.iter_mut().enumerate() {
                    let rows = s.rows.as_mut().ok_or("missing combined model")?;
                    let combos = rows.combos.as_mut().ok_or("missing pairs")?;
                    let (ids, ranks) = combos.ranks.bindings(|| &s.device, self.layout)?;
                    args[12 + 2 * i] = s.dataset.n();
                    args[13 + 2 * i] = combos.args[0];
                    if i == 1 {
                        // The first pass never consumes TESS digests.
                        let table = combos.triples.as_ref().filter(|_| pass == 1 || !self.split);
                        args[42] = table.map_or(0, |t| t.ready);
                        enc.set_buffer(12, Some(table.map_or(&combos.values, |t| &t.values)), 0);
                    }
                    let singles = rows.singles.as_ref().ok_or("missing singles")?;
                    for (j, b) in [ranks, ids, singles, &combos.values].iter().enumerate() {
                        enc.set_buffer((1 + i * 4 + j) as u64, Some(b), 0);
                    }
                }
                if RECOVER {
                    let cache = &slots[0].rows.as_ref().unwrap().combos.as_ref().unwrap().recovery;
                    let Decision::Ready(table) = cache else { return Err("missing Kepler residuals".into()) };
                    for (i, b) in table.buffers().enumerate() {
                        enc.set_buffer(13 + i as u64, Some(b), 0);
                    }
                    if self.bitmap_builder.is_some() && pass == 0 {
                        enc.set_buffer(17, Some(table.bitmap.as_ref().ok_or("missing bitmap")?), 0);
                    }
                }
                args[40] = pass;
                enc.set_bytes(0, size_of_val(&args) as u64, args.as_ptr().cast());
                enc.set_buffer(9, Some(&out.counts), 0);
                enc.set_buffer(10, Some(&out.hits), 0);
                enc.set_buffer(11, Some(&self.pending), 0);
                if pass == 1
                    && let Some((_, groups)) = &self.groups
                {
                    if let Some(ordinary) = &self.ordinary_finish {
                        // The first indirect record covers the ordinary queue. Keep the
                        // residual reads out of that pipeline. Both dispatches use the
                        // same atomic result counters and share one overflow check.
                        enc.set_compute_pipeline_state(ordinary);
                        enc.dispatch_thread_groups_indirect(groups, 0, MTLSize::new(128, 1, 1));
                        enc.set_compute_pipeline_state(&self.pipeline);
                        enc.dispatch_thread_groups_indirect(groups, 12, MTLSize::new(128, 1, 1));
                    } else {
                        enc.dispatch_thread_groups_indirect(groups, 0, MTLSize::new(128, 1, 1));
                    }
                } else {
                    enc.dispatch_thread_groups(
                        MTLSize::new(u64::from(count).div_ceil(128), 1, 1),
                        MTLSize::new(128, 1, 1),
                    );
                }
                enc.end_encoding();
            }
            cmd.commit();

            Ok(Submitted { cmd: cmd.to_owned(), start, count, second })
        })
    }

    fn collect<const RECOVER: bool>(&self, task: Submitted) -> Result<Option<(Vec<u32>, u32)>, String> {
        let Submitted { ref cmd, start, count, second } = task;
        let out = self.output(second)?;
        cmd.wait_until_completed();
        if cmd.status() != MTLCommandBufferStatus::Completed {
            return Err("combined pair dispatch failed".into());
        }
        // SAFETY: after the wait both buffers are CPU-owned. Validate the
        // number of reported nonces against the allocation before reading.
        let [done, n, pending] = if RECOVER {
            // SAFETY: the recovery dispatch has completed and initialized all four counters.
            let [done, n, ordinary, extra] = unsafe { out.counts.contents().cast::<[u32; 4]>().read() };
            [done, n, ordinary.checked_add(extra).ok_or("bad survivor total")?]
        } else {
            // SAFETY: the ordinary dispatch has completed and initialized three counters.
            unsafe { out.counts.contents().cast::<[u32; 3]>().read() }
        };
        if done > count || n > done || pending > count || (self.split && done > pending) {
            return Err("bad combined pair counters".into());
        }
        if self.first.is_some() && pending > (self.pending.length() / if RECOVER { 80 } else { 40 }) as u32 {
            return Ok(None);
        }
        if u64::from(n) * 4 > out.hits.length() {
            return Err("bad combined hit count".into());
        }
        // SAFETY: the completed command initialized n in-bounds hits.
        let mut hits = unsafe { std::slice::from_raw_parts(out.hits.contents().cast::<u32>(), n as usize) }.to_vec();
        hits.sort_unstable();
        if !valid_sorted_hits(&hits, start, count) {
            return Err("bad combined pair hits".into());
        }
        Ok(Some((hits, done)))
    }

    pub fn run(
        &mut self,
        slots: &mut [&mut MetalScanner; 2],
        header: &[u8; 80],
        start: u32,
        count: u32,
        target: &[u8; 32],
    ) -> Result<(Vec<u32>, u32), String> {
        self.run_path::<false>(slots, header, start, count, target)
    }

    fn run_path<const RECOVER: bool>(
        &mut self,
        slots: &mut [&mut MetalScanner; 2],
        header: &[u8; 80],
        start: u32,
        count: u32,
        target: &[u8; 32],
    ) -> Result<(Vec<u32>, u32), String> {
        let task = self.submit::<RECOVER>(slots, header, start, count, false, target)?;
        if let Some(batch) = self.collect::<RECOVER>(task)? {
            return Ok(batch);
        }
        // No results from the overflowing pass were published. Replay its
        // immutable halves in nonce order. A full buffer always fits one nonce.
        let left = count / 2;
        let (mut hits, done) = self.run_path::<RECOVER>(slots, header, start, left, target)?;
        let (tail, more) = self.run_path::<RECOVER>(slots, header, start + left, count - left, target)?;
        hits.extend(tail);
        Ok((hits, done + more))
    }
}

// About 5.4 GiB per generation. Keep at most the active table and its
// immutable predecessor. Tetrahedral addresses fit in 32 bits at this cap.
const MAX_TESS: u32 = 1024;
// Publish a completed prefix once per million entries. The last slice
// still ends at the refresh boundary or the actual table length.
const TRIPLE_SLICE: u32 = 1 << 20;
fn tetra(n: u32) -> u32 {
    n * (n + 1) * (n + 2) / 6
}

#[derive(Default, Clone, Copy)]
struct Options {
    overlap: bool,
    indirect: bool,
    triples: bool,
    #[cfg(test)]
    cached_anchors: bool,
}
impl Options {
    const TRIPLES: Self = Self {
        overlap: false,
        indirect: true,
        triples: true,
        #[cfg(test)]
        cached_anchors: false,
    };

    fn experiment() -> Self {
        let Ok(flags) = std::env::var("NEB_CACHE_EXPERIMENT") else { return Self::default() };
        match flags.as_str() {
            "overlap" => Self { overlap: true, ..Self::default() },
            "indirect" => Self { indirect: true, ..Self::default() },
            "both" => Self { overlap: true, indirect: true, ..Self::default() },
            "triples" => Self::TRIPLES,
            _ => Self::default(),
        }
    }
}

struct TripleBuilder {
    pairs: ComputePipelineState,
    triples: ComputePipelineState,
    hidden: ComputePipelineState,
    remap: ComputePipelineState,
    refresh: ComputePipelineState,
    sparse_refresh: ComputePipelineState,
}

// Each SIMD group writes one digest. Never round a partial slice up into
// the unpublished suffix, including the very last entry of an allocation.
fn dispatch_builder(enc: &metal::ComputeCommandEncoderRef, state: &ComputePipelineState, entries: u32) {
    let groups = if entries.is_multiple_of(4) && state.max_total_threads_per_threadgroup() >= 128 { 4 } else { 1 };
    enc.dispatch_thread_groups(MTLSize::new(u64::from(entries) / groups, 1, 1), MTLSize::new(32 * groups, 1, 1));
}

// Reorder ranks, never the consensus sample stream. Keep the two mappings
// together so an unchanged row retains its address whenever possible.
pub(super) fn stable_order(live: &[bool], remap: &mut [u32]) -> Vec<u32> {
    let mut entries: Vec<_> =
        live.iter().enumerate().filter_map(|(i, &on)| on.then_some(i as u32)).zip(remap.iter().copied()).collect();
    entries.sort_by_key(|&(_, rank)| rank);
    for (dst, &(_, rank)) in remap.iter_mut().zip(&entries) {
        *dst = rank;
    }
    entries.into_iter().map(|(i, _)| i).collect()
}

fn retained_prefix(remap: &[u32], ready: u32, limit: u32) -> u32 {
    let mut previous = None;
    let mut good = 0;
    for &rank in remap {
        if rank >= limit || previous.is_some_and(|p| rank <= p) || tetra(rank + 1) > ready {
            break;
        }
        previous = Some(rank);
        good += 1;
    }
    tetra(good)
}

// A completed digest is a modular sum of independently folded layers.
// The same hidden factors keep their exact contribution even when the
// convolution or final layer changes. Retain just the old outer layers.
// Restrict the mask path to large refreshes. Smaller changes did not
// clear the whole-worker gate even when the refresh itself was faster.
const SPARSE_REFRESH_MIN: u32 = 15_000_000;

struct Refresh {
    sparse: bool,
    rows: Buffer,
    end: u32,
}

// The old snapshot needs no hidden factors. Store the changed outer weights
// there instead. Each set of eight lanes handles every fourth group of
// eight shorts. Two words per set cover all 165 groups.
fn refresh_mask(old: &[u8], new: &[u8]) -> [u32; 9] {
    let mut mask = [0; 9];
    for (q, (a, b)) in old[160..2800].as_chunks::<16>().0.iter().zip(new[160..2800].as_chunks::<16>().0).enumerate() {
        if a != b {
            mask[2 * (q % 4) + q / 128] |= 1 << ((q / 4) % 32);
        }
    }
    mask[8] = u32::from(old[..160] != new[..160]) | (u32::from(old[3600..ROW] != new[3600..ROW]) << 1);
    mask
}

pub(super) fn worth_refresh(same: usize, hidden: usize, total: usize) -> bool {
    total <= MAX_TESS as usize
        && hidden > same
        && (tetra(hidden as u32) - tetra(same as u32)) * 10 > tetra(total as u32)
}

impl Previous {
    pub(super) fn prepare_refresh(
        &mut self,
        device: &Device,
        ids: &mut [u32],
        same: usize,
        hidden: &[(u32, u32)],
        old: &[u8],
        new: &[u8],
    ) {
        // Prefer an in-place prefix over allocating a second full table.
        if self.identical && self.prefix > 0 && ids.len() <= self.limit as usize {
            return;
        }
        // Only the exact prefix has non-sentinel pair ranks. Rearranging
        // the tail therefore leaves the pair and full-triple remaps valid.
        let end = tetra(hidden.len() as u32);
        let sparse = end.saturating_sub(self.prefix) >= SPARSE_REFRESH_MIN;
        let Ok(rows) = shared_buffer(device, hidden.len() * STRIDE) else { return };
        let mut ranks = vec![u32::MAX; old.len() / STRIDE];
        for &(id, rank) in hidden {
            ranks[id as usize] = rank;
        }
        ids[same..].sort_by_key(|&id| ranks[id as usize]);
        // SAFETY: new private mapping, one aligned row for each covered rank.
        let dst = unsafe { std::slice::from_raw_parts_mut(rows.contents().cast::<u8>(), hidden.len() * STRIDE) };
        for (row, &id) in dst.as_chunks_mut::<STRIDE>().0.iter_mut().zip(ids.iter()) {
            let at = id as usize * STRIDE;
            let rank = ranks[id as usize];
            debug_assert!(rank < self.limit);
            row[..2800].copy_from_slice(&old[at..at + 2800]);
            row[3600..ROW].copy_from_slice(&old[at + 3600..at + ROW]);
            if sparse {
                let mask = refresh_mask(&old[at..at + ROW], &new[at..at + ROW]);
                for (dst, word) in row[2800..2836].as_chunks_mut::<4>().0.iter_mut().zip(mask) {
                    dst.copy_from_slice(&word.to_le_bytes());
                }
            }
            row[HIDDEN_MASK..HIDDEN_MASK + 4].copy_from_slice(&rank.to_le_bytes());
        }
        self.refresh = Some(Refresh { rows, end, sparse });
    }
}

pub(super) struct Previous {
    refresh: Option<Refresh>,
    prefix: u32,
    ranks: Buffer,
    identical: bool,
    values: Buffer,
    ready: u32,
    limit: u32,
}
pub(super) struct Triples {
    values: Buffer,
    ready: u32,
    limit: u32,
    previous: Option<Previous>,
    hidden: Option<Buffer>,
}
impl Triples {
    pub(super) fn complete(&self) -> bool {
        self.ready == tetra(self.limit)
    }
    pub(super) fn previous(&self, ranks: &Buffer, remap: &[u32]) -> Option<Previous> {
        (self.ready > 0).then(|| Previous {
            prefix: retained_prefix(remap, self.ready, self.limit),
            refresh: None,
            identical: remap.iter().enumerate().take_while(|(_, r)| **r != u32::MAX).all(|(i, &v)| v == i as u32)
                && remap.is_sorted(),
            ranks: ranks.clone(),
            values: self.values.clone(),
            ready: self.ready,
            limit: self.limit,
        })
    }
    fn allocate(device: &Device, limit: u32, previous: Option<Previous>) -> Result<Self, String> {
        // A weight change can leave every live packed gradient unchanged.
        // Reuse the allocation itself, including an unfinished valid prefix.
        if let Some(old) = &previous
            && old.identical
            && old.prefix > 0
            && limit <= old.limit
        {
            return Ok(Self { values: old.values.clone(), ready: old.prefix, limit, previous: None, hidden: None });
        }
        let values = shared_buffer(device, tetra(limit) as usize * 32)?;
        Ok(Self { values, ready: 0, limit, previous, hidden: None })
    }

    fn submit(
        &mut self,
        queue: &CommandQueue,
        pipeline: &TripleBuilder,
        rows: &Buffer,
        ids: &Buffer,
    ) -> Result<Build, String> {
        if let Some(old) = &self.previous
            && self.ready < old.prefix
        {
            // The increasing remap guarantees that every source address is
            // inside the previously published tetrahedron, including diagonals.
            let end = (self.ready + (1 << 22)).min(old.prefix);
            let args = [self.ready, end, self.limit];
            return autoreleasepool(|| {
                let cmd = checked_command(queue)?;
                let enc = checked_encoder(cmd)?;
                enc.set_compute_pipeline_state(&pipeline.remap);
                enc.set_bytes(0, size_of_val(&args) as u64, args.as_ptr().cast());
                enc.set_buffer(1, Some(&old.ranks), 0);
                enc.set_buffer(2, Some(&old.values), 0);
                enc.set_buffer(3, Some(&self.values), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(u64::from(end - self.ready).div_ceil(128), 1, 1),
                    MTLSize::new(128, 1, 1),
                );
                enc.end_encoding();
                cmd.commit();
                Ok(Build { cmd: cmd.to_owned(), end, triple: true })
            });
        }
        if let Some(old) = &self.previous
            && let Some(refresh) = &old.refresh
            && self.ready < refresh.end
        {
            // Every old rank was checked against a fully published table.
            // No output is published until the command is retired and audited.
            let end = (self.ready + TRIPLE_SLICE).min(refresh.end);
            let args = [self.ready, self.limit];
            return autoreleasepool(|| {
                let cmd = checked_command(queue)?;
                let enc = checked_encoder(cmd)?;
                let state = if refresh.sparse { &pipeline.sparse_refresh } else { &pipeline.refresh };
                enc.set_compute_pipeline_state(state);
                enc.set_bytes(0, size_of_val(&args) as u64, args.as_ptr().cast());
                enc.set_buffer(1, Some(rows), 0);
                enc.set_buffer(2, Some(ids), 0);
                enc.set_buffer(3, Some(&self.values), 0);
                enc.set_buffer(4, Some(&refresh.rows), 0);
                enc.set_buffer(5, Some(&old.values), 0);
                dispatch_builder(enc, state, end - self.ready);
                enc.end_encoding();
                cmd.commit();
                Ok(Build { cmd: cmd.to_owned(), end, triple: true })
            });
        }
        let end = (self.ready + TRIPLE_SLICE).min(tetra(self.limit));
        let mut args = [self.ready, self.limit, 0, 0];
        autoreleasepool(|| {
            let cmd = checked_command(queue)?;
            if self.hidden.is_none() {
                let pairs = u64::from(self.limit) * (u64::from(self.limit) + 1) / 2;
                let hidden = shared_buffer(rows.device(), pairs as usize * 32 * 32)?;
                let pre = checked_encoder(cmd)?;
                pre.set_compute_pipeline_state(&pipeline.hidden);
                pre.set_buffer(0, Some(rows), 0);
                pre.set_buffer(1, Some(ids), 0);
                pre.set_buffer(2, Some(&hidden), 0);
                pre.set_bytes(3, 4, (&0u32 as *const u32).cast());
                pre.dispatch_thread_groups(MTLSize::new(pairs, 1, 1), MTLSize::new(32, 1, 1));
                pre.end_encoding();
                self.hidden = Some(hidden);
            }
            let enc = checked_encoder(cmd)?;
            enc.set_compute_pipeline_state(&pipeline.triples);
            enc.set_buffer(6, self.hidden.as_deref(), 0);
            enc.set_buffer(1, Some(rows), 0);
            enc.set_buffer(2, Some(ids), 0);
            enc.set_buffer(3, Some(&self.values), 0);
            if let Some(old) = &self.previous {
                args[2] = old.ready;
                args[3] = old.limit;
                enc.set_buffer(4, Some(&old.ranks), 0);
                enc.set_buffer(5, Some(&old.values), 0);
            } else {
                enc.set_buffer(4, Some(ids), 0);
                enc.set_buffer(5, Some(rows), 0);
            }
            enc.set_bytes(0, size_of_val(&args) as u64, args.as_ptr().cast());
            // One SIMD group per triple, including a partial final slice.
            enc.dispatch_thread_groups(MTLSize::new(u64::from(end - self.ready), 1, 1), MTLSize::new(32, 1, 1));
            enc.end_encoding();
            cmd.commit();
            Ok(Build { cmd: cmd.to_owned(), end, triple: true })
        })
    }
}

// Pending work belongs to this exact model's Combos. Never advertise the
// mutable suffix. A model replacement drains the last slice before its
// packed input buffer can become writable spare storage.
pub(super) struct Build {
    cmd: metal::CommandBuffer,
    end: u32,
    triple: bool,
}
impl Drop for Build {
    fn drop(&mut self) {
        if !matches!(self.cmd.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error) {
            self.cmd.wait_until_completed();
        }
    }
}

impl Combos {
    fn cached_pair_slice(
        &mut self,
        queue: &CommandQueue,
        rows: &Buffer,
        pipeline: &TripleBuilder,
        start: u32,
        len: u32,
    ) -> Result<(), String> {
        autoreleasepool(|| {
            let cmd = checked_command(queue)?;
            if self.single_hidden.is_none() {
                let n = self.ranks.live_ids().len();
                let buf = shared_buffer(rows.device(), n * 1024)?;
                let pre = checked_encoder(cmd)?;
                pre.set_compute_pipeline_state(&pipeline.hidden);
                pre.set_buffer(0, Some(rows), 0);
                pre.set_buffer(1, Some(self.ranks.ids_buffer()), 0);
                pre.set_buffer(2, Some(&buf), 0);
                pre.set_bytes(3, 4, (&1u32 as *const u32).cast());
                pre.dispatch_thread_groups(MTLSize::new(n as u64, 1, 1), MTLSize::new(32, 1, 1));
                pre.end_encoding();
                self.single_hidden = Some(buf);
            }
            let enc = checked_encoder(cmd)?;
            enc.set_compute_pipeline_state(&pipeline.pairs);
            let mut params = [start, 0, 0, 0];
            enc.set_buffer(1, Some(rows), 0);
            enc.set_buffer(2, Some(self.ranks.ids_buffer()), 0);
            enc.set_buffer(3, Some(&self.values), 0);
            if let Some(old) = &self.reuse {
                params[2] = old.ready;
                // Remaps refer to the previous model, which may have been denser.
                params[3] = DENSE_KEPLER_LIMIT as u32;
                enc.set_buffer(4, Some(&old.ranks), 0);
                enc.set_buffer(5, Some(&old.old_values), 0);
            } else {
                enc.set_buffer(4, Some(self.ranks.ids_buffer()), 0);
                enc.set_buffer(5, Some(rows), 0);
            }
            enc.set_buffer(6, self.single_hidden.as_deref(), 0);
            enc.set_bytes(0, size_of_val(&params) as u64, params.as_ptr().cast());
            dispatch_builder(enc, &pipeline.pairs, len);
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            if cmd.status() != MTLCommandBufferStatus::Completed {
                return Err("cached pair build failed".into());
            }
            self.args[0] = start + len;
            Ok(())
        })
    }

    fn retire(&mut self, rows: &Buffer) -> Result<bool, String> {
        let Some(build) = &self.builder else { return Ok(false) };
        match build.cmd.status() {
            MTLCommandBufferStatus::Completed => {}
            MTLCommandBufferStatus::Error => return Err("background lookup build failed".into()),
            _ => return Ok(false),
        }
        let end = build.end;
        let triple = build.triple;
        self.builder = None;
        if triple {
            let t = self.triples.as_mut().ok_or("missing TESS cache")?;
            let first = t.ready == 0;
            let full = end == tetra(t.limit);
            let refresh = t.previous.as_ref().and_then(|old| old.refresh.as_ref());
            let boundary = refresh.is_some_and(|r| end == r.end);
            if first || full || boundary || (t.ready >> 20) != (end >> 20) {
                // The writer completed and no subsequent slice has been submitted.
                let ids = self.ranks.checked_live_ids()?;
                let ranks = decode_triple(end - 1, t.limit);
                let mut packed = [&[][..]; 3];
                for (dst, rank) in packed.iter_mut().zip(ranks) {
                    let id = *ids.get(rank as usize).ok_or("invalid triple rank")? as usize;
                    let at = id * STRIDE;
                    if at + ROW > rows.length() as usize {
                        return Err("invalid triple row".into());
                    }
                    // SAFETY: the immutable packed row is within the shared allocation.
                    *dst = unsafe { std::slice::from_raw_parts(rows.contents().cast::<u8>().add(at), ROW) };
                }
                if end as u64 * 32 > t.values.length() {
                    return Err("invalid triple prefix".into());
                }
                // SAFETY: the completed command initialized this in-bounds digest.
                let got = unsafe { t.values.contents().cast::<[u32; 8]>().add(end as usize - 1).read() };
                if got != triple_digest(packed) {
                    return Err("TESS triple digest audit failed".into());
                }
            }
            if boundary && let Some(old) = &t.previous {
                eprintln!("Metal TESS hidden refresh complete: {} entries", end - old.prefix);
                // No later triple can have three exact ranks. Release the
                // previous table and snapshot before building hidden pairs.
                t.previous = None;
            }
            t.ready = end;
            if full {
                t.previous = None;
                t.hidden = None;
                eprintln!("Metal TESS triple table ready: {end} entries");
            }
            return Ok(first || full);
        }
        self.args[0] = end;
        if end == self.args[2] {
            self.reuse = None;
            eprintln!("Metal combined table ready: {end} pairs");
            return Ok(true);
        }
        Ok(false)
    }
}

// Independent scalar check of a sampled triple. Sum full signed gradients
// before clipping. In particular, do not reuse already-clipped pair digests.
fn triple_digest(rows: [&[u8]; 3]) -> [u32; 8] {
    let mut lanes = [0u32; 8];
    let mut fold = |layer: u32, w: usize, g: i32| {
        let v = g.clamp(-256, 256) as u32 ^ (7919 * layer + w as u32);
        lanes[w % 8] = lanes[w % 8].wrapping_add(v);
    };
    for w in 0..40 {
        fold(1, w, rows.iter().map(|r| i32::from_le_bytes(r[w * 4..w * 4 + 4].try_into().unwrap())).sum());
    }
    for (layer, offset, count) in [(2, 160, 640), (3, 1440, 40), (4, 1520, 640)] {
        for w in 0..count {
            let at = offset + 2 * w;
            fold(layer, w, rows.iter().map(|r| i16::from_le_bytes([r[at], r[at + 1]]) as i32).sum());
        }
    }
    for (layer, offset, outputs, inputs) in [(5, 2800, 32, 768), (6, 3600, 2, 32)] {
        for o in 0..outputs {
            for i in 0..inputs {
                let g =
                    rows.iter().map(|r| (r[offset + o] as i8 as i32) * (r[offset + outputs + i] as i8 as i32)).sum();
                fold(layer, o * inputs + i, g);
            }
        }
    }
    lanes
}

fn decode_triple(index: u32, limit: u32) -> [u32; 3] {
    // Used only for infrequent audit samples, deliberately independent of the GPU inverse.
    let hi = (0..limit).rev().find(|&v| tetra(v) <= index).unwrap();
    let pair = index - tetra(hi);
    let mid = (0..=hi).rev().find(|&v| v * (v + 1) / 2 <= pair).unwrap();
    [pair - mid * (mid + 1) / 2, mid, hi]
}

fn eligible(ranks: impl Iterator<Item = u32>, pairs: u32, triples: u32) -> bool {
    let mut live = ranks.filter(|&v| v != u32::MAX);
    match (live.next(), live.next(), live.next(), live.next()) {
        (_, _, _, Some(_)) => false,
        (Some(a), Some(b), Some(c), _) => {
            let hi = a.max(b).max(c);
            if hi >= MAX_TESS {
                return false;
            }
            let lo = a.min(b).min(c);
            let mid = a + b + c - lo - hi;
            tetra(hi) + mid * (mid + 1) / 2 + lo < triples
        }
        (Some(a), Some(b), _, _) => a.max(b) * (a.max(b) + 1) / 2 + a.min(b) < pairs,
        _ => true,
    }
}

#[derive(Debug, PartialEq)]
pub(crate) enum Plan {
    Building,
    Scan(u32),
}

#[derive(Default)]
pub(crate) struct PairMiner {
    scan: Option<PairScan>,
    recovery: Option<recovery::Pipeline>,
    use_recovery: bool,
    queues: [Option<CommandQueue>; 2],
    options: Options,
    disabled: bool,
    audited: bool,
    screened_since_audit: u64,
    chunk: u32,
    dense_kepler: bool,
    bitmap_enabled: bool,
    #[cfg(target_arch = "aarch64")]
    helper_limit: Option<assist::HelperLimit>,
}

impl PairMiner {
    pub(crate) fn experiment() -> Self {
        Self {
            options: Options::experiment(),
            bitmap_enabled: std::env::var_os("NEB_METAL_KEPLER_BITMAP").as_deref() == Some(std::ffi::OsStr::new("1")),
            #[cfg(target_arch = "aarch64")]
            helper_limit: assist::HelperLimit::from_env(),
            ..Self::default()
        }
    }
    pub(crate) fn disable(&mut self, reason: &str) {
        self.disabled = true;
        self.scan = None;
        eprintln!("Metal combined pairs disabled: {reason}; using exhaustive scanner");
    }

    fn prepare(&mut self, slots: &mut [&mut MetalScanner; 2]) -> Result<Option<Plan>, String> {
        let mut probability = 1.;
        let mut live = [0; 2];
        for (slot, s) in slots.iter().enumerate() {
            let Some(rows) = s.rows.as_ref() else { return Ok(None) };
            let n = rows.live.len();
            if !s.combined
                || !s.allow_screen
                || rows.singles.is_none()
                || n != s.dataset.n() as usize
                || n == 0
                || n > 16384
            {
                return Ok(None);
            }
            let active = rows
                .combos
                .as_ref()
                .map_or_else(|| rows.live.iter().filter(|&&v| v).count(), |c| c.ranks.live_ids().len());
            live[slot] = active;
            probability *= eligibility(active, n, active * (active + 1) / 2);
        }
        // Dense Kepler jobs can still beat exhaustive mining on the M1 Max.
        // Keep the original admission policy on every other configuration.
        let dense = live[0] > PAIR_LIMIT;
        if dense && !(self.options.triples && slots[0].dataset.n() == 13_404 && is_m1_max(&slots[0].device)) {
            return Ok(None);
        }
        let Some(start_rate) = pair_start_rate(live, probability) else { return Ok(None) };
        if dense && !self.dense_kepler {
            eprintln!("Metal dense Kepler pair lookup enabled");
        }
        self.dense_kepler = dense;
        for (i, s) in slots.iter_mut().enumerate() {
            if s.rows.as_ref().unwrap().combos.is_none() {
                s.prepare_combos(0, true)?;
                self.audited = false;
                let c = s.rows.as_mut().unwrap().combos.as_mut().unwrap();
                let limit = c.ranks.live_ids().len() as u32;
                if i == 1 && self.options.triples && (1..=MAX_TESS).contains(&limit) {
                    let bytes = tetra(limit) as usize * 32;
                    if bytes as u64 <= s.device.max_buffer_length() {
                        let previous = c.reuse.as_mut().and_then(|r| r.old_triples.take());
                        match Triples::allocate(&s.device, limit, previous) {
                            Ok(t) => {
                                let exact = t.previous.as_ref().map_or(t.ready, |old| old.prefix);
                                eprintln!(
                                    "Metal TESS triple cache: {limit} ranks, {} ready, {exact} exact including remaps",
                                    t.ready
                                );
                                c.triples = Some(t);
                            }
                            Err(e) => eprintln!("TESS triples unavailable: {e}"),
                        }
                    }
                }
            }
        }
        // Select from the actual allocation. Dense TESS models and failed
        // allocations keep the pair-only shader. A switch forces a new audit.
        let can_triple =
            self.options.triples && slots[1].rows.as_ref().unwrap().combos.as_ref().unwrap().triples.is_some();
        if self.scan.as_ref().is_none_or(|scan| scan.can_triple != can_triple) {
            self.scan = Some(PairScan::configured(slots[0], true, true, self.options, can_triple)?);
            self.audited = false;
            eprintln!("Metal combined pair tables enabled");
            if self.options.triples {
                let builder = "eight weights + hidden masks";
                eprintln!("Metal lookup builder: {builder}");
            }
            let variant = match self.options {
                Options { triples: true, .. } => "triples",
                Options { overlap: true, indirect: true, .. } => "both",
                Options { overlap: true, .. } => "overlap",
                Options { indirect: true, .. } => "indirect",
                _ => "control",
            };
            eprintln!("Metal cache variant {variant} enabled");
        }
        // Kepler can change density without changing the TESS pipeline or tables.
        let scan = self.scan.as_mut().unwrap();
        let light = live[0] <= 4014 && scan.light_first.is_some();
        if scan.use_light != light {
            scan.use_light = light;
            self.audited = false;
        }
        let mut available = 1.;
        let mut settled = true;
        let mut kepler = 1.;
        for (i, s) in slots.iter_mut().enumerate() {
            let rows = s.rows.as_mut().unwrap();
            let c = rows.combos.as_mut().unwrap();
            if c.retire(&rows.buffer)? {
                self.audited = false;
            }
            let [ready, _, total] = c.args;
            if c.builder.is_none() && ready < total {
                let len = (total - ready).min(if self.options.triples { 1 << 20 } else { 65536 });
                if let Some(pipeline) = self.scan.as_ref().and_then(|s| s.triple_builder.as_ref()) {
                    c.cached_pair_slice(&s.queue, &rows.buffer, pipeline, ready, len)?;
                    if c.args[0] == total {
                        c.reuse = None;
                        c.single_hidden = None;
                        self.audited = false;
                        eprintln!("Metal combined table ready: {total} pairs");
                    }
                } else if self.options.overlap {
                    let queue = self.queues[i].get_or_insert_with(|| s.device.new_command_queue());
                    let cmd =
                        c.submit_slice(queue, &rows.buffer, &c.pair_builder, 0, ready as usize, len as usize, 0)?;
                    c.builder = Some(Build { cmd, end: ready + len, triple: false });
                } else {
                    c.slice(&s.queue, &rows.buffer, &c.pair_builder, 0, ready as usize, len as usize, 0)?;
                    c.args[0] += len;
                    if c.args[0] == total {
                        c.reuse = None;
                        self.audited = false;
                        eprintln!("Metal combined table ready: {total} pairs");
                    }
                }
            }
            let rate = eligibility(c.ranks.live_ids().len(), rows.live.len(), c.args[0] as usize);
            if i == 0 {
                kepler = rate;
            }
            settled &= c.args[0] == total && c.triples.as_ref().is_none_or(|t| t.ready == tetra(t.limit));
            available *= rate;
        }
        if can_triple
            && slots.iter().all(|s| {
                let c = s.rows.as_ref().unwrap().combos.as_ref().unwrap();
                c.args[0] == c.args[2]
            })
        {
            let rows = slots[1].rows.as_mut().unwrap();
            let c = rows.combos.as_mut().unwrap();
            if c.builder.is_none()
                && let Some(t) = &mut c.triples
                && t.ready < tetra(t.limit)
            {
                let pipeline =
                    self.scan.as_ref().and_then(|s| s.triple_builder.as_ref()).ok_or("missing triple builder")?;
                let queue = self.queues[1].get_or_insert_with(|| rows.buffer.device().new_command_queue());
                let task = t.submit(queue, pipeline, &rows.buffer, c.ranks.ids_buffer())?;
                c.builder = Some(task);
            }
        }
        // A synchronous slice has advanced the prefix. Recheck the job before
        // building more, without reserving an expensive exhaustive batch.
        if available < start_rate {
            return Ok(self.options.triples.then_some(Plan::Building));
        }
        let recover = settled
            && self.options.triples
            && self.options.indirect
            // With a full TESS table, both recovery modes require the opt-in.
            && if can_triple { self.bitmap_enabled } else { !dense }
            && recovery::select(slots[0], &mut self.recovery, can_triple);
        if recover != self.use_recovery {
            self.audited = false;
            self.use_recovery = recover;
        }
        let size = if self.options.triples { screen_size(kepler, settled) } else { CAP };
        self.chunk = size;
        // Reserve at most one audit interval on immutable tables. Keep the
        // original cadence while the prefix grows or the model needs probing.
        let remaining = (crate::AUDIT_BATCHES * u64::from(CAP)).saturating_sub(self.screened_since_audit);
        let chunks = if settled && self.options.triples && self.audited {
            (remaining / u64::from(size)).clamp(1, 16) as u32
        } else {
            1
        };
        Ok(Some(Plan::Scan(size * chunks)))
    }

    pub(crate) fn plan(&mut self, slots: &mut [&mut MetalScanner; 2]) -> Option<Plan> {
        if self.disabled {
            return None;
        }
        self.prepare(slots).unwrap_or_else(|e| {
            self.disable(&e);
            None
        })
    }

    pub(crate) fn mine(
        &mut self,
        slots: &mut [&mut MetalScanner; 2],
        header: &[u8; 80],
        range: (u32, u32),
        target: &[u8; 32],
        reference: impl FnMut(u32) -> [u8; 32],
        publish: impl FnMut(u32, u32, &[(u32, [u8; 32])]) -> Result<bool, String>,
    ) -> Result<(), String> {
        if self.use_recovery {
            self.mine_path::<true>(slots, header, range, target, reference, publish)
        } else {
            self.mine_path::<false>(slots, header, range, target, reference, publish)
        }
    }

    fn mine_path<const RECOVER: bool>(
        &mut self,
        slots: &mut [&mut MetalScanner; 2],
        header: &[u8; 80],
        range: (u32, u32),
        target: &[u8; 32],
        mut reference: impl FnMut(u32) -> [u8; 32],
        mut publish: impl FnMut(u32, u32, &[(u32, [u8; 32])]) -> Result<bool, String>,
    ) -> Result<(), String> {
        let (start, count) = range;
        if self.chunk == 0 || count == 0 || u64::from(start) + u64::from(count) > 1 << 32 {
            return Err("invalid combined scan window".into());
        }
        let scan = if RECOVER { self.recovery.as_mut().map(|r| &mut r.scan) } else { self.scan.as_mut() }
            .ok_or("combined screen not ready")?;
        let triple_recovery = RECOVER && scan.can_triple;
        let period = crate::AUDIT_BATCHES * u64::from(CAP);
        if !self.audited || self.screened_since_audit + u64::from(count) > period {
            self.screened_since_audit = 0;
            // Select the audit nonce independently using the CPU's ChaCha8 and
            // the ready prefix of each table. Exercise both target boundaries.
            let mut h = *header;
            let nonce = (0..if triple_recovery {
                131072
            } else if RECOVER || self.dense_kepler {
                16384
            } else {
                4096
            })
                .map(|i| start.wrapping_add(i))
                .find(|n| {
                    h[76..].copy_from_slice(&n.to_le_bytes());
                    let key = *blake3::hash(&h).as_bytes();
                    slots.iter().enumerate().all(|(i, s)| {
                        if RECOVER && i == 0 {
                            return recovery::recoverable(s, &key);
                        }
                        let c = s.rows.as_ref().unwrap().combos.as_ref().unwrap();
                        let ranks = c.ranks.view();
                        let live = slot_indices(&key, i, s.dataset.n()).into_iter().map(|r| ranks.get(r as usize));
                        eligible(live, c.args[0], c.triples.as_ref().map_or(0, |t| t.ready))
                    })
                })
                .ok_or("no eligible audit nonce")?;
            let mut bound = reference(nonce);
            if scan.run_path::<RECOVER>(slots, header, nonce, 1, &bound)? != (vec![nonce], 1) {
                return Err("combined pair equality probe failed".into());
            }
            if bound != [0; 32] {
                for b in &mut bound {
                    *b = b.wrapping_sub(1);
                    if *b != 255 {
                        break;
                    }
                }
                if scan.run_path::<RECOVER>(slots, header, nonce, 1, &bound)? != (vec![], 1) {
                    return Err("combined pair lower probe failed".into());
                }
            }
            if !self.audited {
                eprintln!("Metal combined pair audit passed");
            }
            self.audited = true;
        }
        self.screened_since_audit += u64::from(count);
        let mut verified = Vec::new();
        let mut complete = |len, (hits, done): (Vec<u32>, u32)| {
            verified.clear();
            verified.extend(hits.into_iter().map(|n| (n, reference(n))));
            publish(len, done, &verified)
        };
        if count <= self.chunk {
            complete(count, scan.run_path::<RECOVER>(slots, header, start, count, target)?)?;
            return Ok(());
        }
        let mut drive =
            |slots: &mut [&mut MetalScanner; 2], tail: &std::sync::atomic::AtomicU32| -> Result<bool, String> {
                // Keep one dispatch ahead of the CPU. The same Metal queue orders
                // writes to shared scratch. Only counters and hits need two copies.
                let mut count = count;
                let mut offset = 0;
                let mut second = false;
                let mut task = scan.submit::<RECOVER>(slots, header, start, self.chunk, second, target)?;
                loop {
                    let len = (count - offset).min(self.chunk);
                    let end = offset + len;
                    if count - end == self.chunk {
                        let cutoff = tail.swap(0, std::sync::atomic::Ordering::Relaxed);
                        if cutoff != 0 {
                            count = cutoff;
                        }
                    }
                    let next = if end < count {
                        Some(scan.submit::<RECOVER>(
                            slots,
                            header,
                            start + end,
                            (count - end).min(self.chunk),
                            !second,
                            target,
                        )?)
                    } else {
                        None
                    };
                    let batch = scan.collect::<RECOVER>(task)?;
                    let Some(batch) = batch else {
                        // Discard the speculative dispatch before reusing either
                        // output. Only replay the suffix that has not been published.
                        drop(next);
                        let cutoff = tail.swap(0, std::sync::atomic::Ordering::Relaxed);
                        if cutoff != 0 {
                            count = cutoff;
                        }
                        while offset < count {
                            let n = self.chunk.min(count - offset);
                            if !complete(n, scan.run_path::<RECOVER>(slots, header, start + offset, n, target)?)? {
                                return Ok(false);
                            }
                            offset += n;
                        }
                        return Ok(true);
                    };
                    if !complete(len, batch)? {
                        return Ok(false);
                    }
                    let Some(t) = next else {
                        break;
                    };
                    task = t;
                    second = !second;
                    offset = end;
                }
                Ok(true)
            };
        #[cfg(not(target_arch = "aarch64"))]
        drive(slots, &std::sync::atomic::AtomicU32::new(0))?;
        #[cfg(target_arch = "aarch64")]
        // Triple recovery adds tickets on the GPU prefix. CPU helpers retain
        // the existing pair-only Kepler admission on their disjoint suffix.
        if (RECOVER && !triple_recovery) || !self.options.triples {
            drive(slots, &std::sync::atomic::AtomicU32::new(0))?;
        } else {
            let helpers = self.helper_limit.as_mut().map_or(assist::MAX_HELPERS, assist::HelperLimit::current);
            if let Some((len, hits, done)) = assist::split(slots, header, range, self.chunk, helpers, target, drive)? {
                complete(len, (hits, done))?;
            }
        }
        Ok(())
    }
}

// Keep the prefix threshold below the full-table admission rate, or a fully
// built model could return Building forever. Neither value decides a ticket.
fn pair_start_rate([kepler, tess]: [usize; 2], probability: f64) -> Option<f64> {
    if kepler <= PAIR_LIMIT {
        (tess <= PAIR_LIMIT && probability >= 0.005).then_some(0.004)
    } else {
        (kepler <= DENSE_KEPLER_LIMIT && (1..=MAX_TESS as usize).contains(&tess) && probability >= 0.002)
            .then_some(0.0018)
    }
}

// The diagonal of the triangular prefix has one ordering, other entries two.
fn eligibility(active: usize, rows: usize, ready: usize) -> f64 {
    let p = active as f64 / rows as f64;
    let q = 1. - p;
    let diagonal = ((8 * ready + 1).isqrt() - 1) / 2;
    q.powi(14) * (q * q + 16. * p * q + 120. * (2 * ready - diagonal) as f64 / (rows * rows) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_masks_use_only_padding_and_refresh_all_bits() {
        assert_eq!(STRIDE % 32, 0);
        const { assert!(HIDDEN_MASK >= ROW && HIDDEN_MASK + 4 <= STRIDE) };
        let mut rows = vec![0u8; 3 * STRIDE];
        rows[2800] = 1;
        rows[2831] = (-8i8) as u8;
        rows[STRIDE..2 * STRIDE].fill(0x55);
        rows[2 * STRIDE + 2800..2 * STRIDE + 2832].fill(1);
        let original = rows.clone();
        write_hidden_masks(&mut rows, &[true, false, true]);
        let mask = |row: &[u8]| u32::from_le_bytes(row[HIDDEN_MASK..HIDDEN_MASK + 4].try_into().unwrap());
        assert_eq!(mask(&rows), 0x8000_0001);
        assert_eq!(mask(&rows[2 * STRIDE..]), u32::MAX);
        assert_eq!(rows[STRIDE..2 * STRIDE], original[STRIDE..2 * STRIDE]);
        for (before, after) in original.chunks(STRIDE).zip(rows.chunks(STRIDE)) {
            assert_eq!(before[..ROW], after[..ROW]);
        }
        rows[2800..2832].fill(0);
        write_hidden_masks(&mut rows, &[true, false, true]);
        assert_eq!(mask(&rows), 0);
    }

    #[test]
    fn dense_pairs_require_a_productive_complete_prefix() {
        assert_eq!(pair_start_rate([6000, 6000], 0.005), Some(0.004));
        assert_eq!(pair_start_rate([6000, 742], 0.0049), None);
        assert_eq!(pair_start_rate([6001, 742], 0.002), Some(0.0018));
        assert_eq!(pair_start_rate([6500, 1024], 0.002), Some(0.0018));
        assert_eq!(pair_start_rate([6501, 742], 0.01), None);
        assert_eq!(pair_start_rate([6200, 1025], 0.01), None);
        assert_eq!(pair_start_rate([6200, 742], 0.0019), None);
    }

    #[test]
    fn screen_capacity_follows_kepler_density_and_build_progress() {
        assert_eq!(screen_size(0.0, false), CAP);
        assert_eq!(screen_size(0.1, true), 4 * CAP);
        assert_eq!(screen_size(0.2, true), 2 * CAP);
        assert_eq!(screen_size(0.4, true), CAP);
        assert_eq!(screen_size(0.5, true), SURVIVORS);
        assert_eq!(screen_size(1., false), SURVIVORS);
    }

    #[test]
    fn prefix_probability_counts_ordered_draws_with_replacement() {
        let p = 0.25_f64;
        let q = 1.0 - p;
        let base = q.powi(16) + 16.0 * p * q.powi(15);
        // The first three entries are (0,0), (0,1), (1,1).
        for (ready, ordered) in [1., 3., 4.].into_iter().enumerate() {
            let expected = base + 120. * ordered * q.powi(14) / 64.;
            assert!((eligibility(2, 8, ready + 1) - expected).abs() < 1e-12);
        }
        assert_eq!(eligibility(0, 8, 0), 1.);
        assert_eq!(eligibility(8, 8, 36), 0.);
    }

    #[test]
    fn full_prefix_equals_the_binomial_probability() {
        for n in [1, 2, 742, 4014, PAIR_LIMIT, DENSE_KEPLER_LIMIT] {
            let p = n as f64 / 13404.;
            let q = 1. - p;
            let expected = q.powi(16) + 16. * p * q.powi(15) + 120. * p * p * q.powi(14);
            assert!((eligibility(n, 13404, n * (n + 1) / 2) - expected).abs() < 1e-12);
        }
    }
    #[test]
    fn triple_prefix_handles_permutations_diagonals_and_cutoffs() {
        let mut index = 0;
        for hi in 0..32 {
            for mid in 0..=hi {
                for lo in 0..=mid {
                    assert_eq!(decode_triple(index, MAX_TESS), [lo, mid, hi]);
                    for ranks in
                        [[lo, mid, hi], [mid, hi, lo], [hi, lo, mid], [hi, mid, lo], [mid, lo, hi], [lo, hi, mid]]
                    {
                        let draws = [ranks[0], u32::MAX, ranks[1], ranks[2]];
                        assert!(!eligible(draws.into_iter(), 17, index));
                        assert!(eligible(draws.into_iter(), 17, index + 1));
                        assert!(!eligible(draws.into_iter().chain([0]), 17, index + 1));
                    }
                    index += 1;
                }
            }
        }
        assert_eq!(index, tetra(32));
        assert_eq!(tetra(742), 68_361_944);
        assert_eq!(decode_triple(tetra(MAX_TESS) - 1, MAX_TESS), [MAX_TESS - 1; 3]);
        assert!(!eligible([0, 0, MAX_TESS].into_iter(), 0, tetra(MAX_TESS)));
        assert!(!eligible([0, 0, 0].into_iter(), 1, 0));
    }

    const TESS: &[u8] = include_bytes!("../../../../pow/bench/results/2026-12-13-combined-pairs/recent/slot-1.bin");

    #[test]
    #[ignore = "exclusive M1 Max, NEB_COMBINED_PAIRS=1 and NEB_MAINNET_DATASET required"]
    fn dense_kepler_turnover_matches_cpu_at_nonce_boundary() -> Result<(), String> {
        use neb_pow::shares::combined_ticket;
        let ds = public_data();
        let base = include_bytes!("../../../../pow/bench/results/2026-12-13-combined-pairs/recent/slot-0.bin");
        // Perturb the final layer of the public model to produce 6,224 live rows.
        let mut packed = *base;
        for (end, mask) in [
            (32, 2),
            (29, 96),
            (27, 96),
            (26, 50),
            (22, 6),
            (20, 7),
            (19, 96),
            (16, 5),
            (13, 96),
            (12, 16),
            (9, 80),
            (5, 1),
            (2, 16),
        ] {
            packed[base.len() - end] ^= mask;
        }
        let tess = Model::from_packed(Arch::Kep1, TESS)?;
        let mut a = MetalScanner::for_slot(ds[0].clone(), 0)?;
        let mut b = MetalScanner::for_slot(ds[1].clone(), 1)?;
        let mut slots = [&mut a, &mut b];
        for slot in &mut slots {
            slot.enable_screen();
            slot.set_combined_mode(true)?;
        }
        slots[1].set_weights(&tess)?;
        let t = Table::build(&tess, &*ds[1], 4, vec![])?;
        let mut miner = PairMiner { options: Options::TRIPLES, ..PairMiner::default() };
        let rpc = include_bytes!(
            "../../../../pow/bench/results/2026-12-04-combined-inputs/fixtures/rpc-23729/slot-0.weights"
        );
        let hf =
            include_bytes!("../../../../pow/bench/results/2026-12-04-combined-finish/fixtures/hf-15899/slot-0.weights");
        for (weights, live) in [(&packed, 6224), (base, 4014), (rpc, 4762), (hf, 4897), (base, 4014)] {
            miner.bitmap_enabled = false;
            let model = Model::from_packed(Arch::Kep1, weights)?;
            slots[0].set_weights(&model)?;
            let k = Table::build(&model, &*ds[0], 4, vec![])?;
            assert_eq!(k.live_rows().iter().filter(|&&x| x).count(), live);
            let mut ready = false;
            for _ in 0..256 {
                let plan = miner.prepare(&mut slots)?.expect("lookup path");
                let c = slots[0].rows.as_ref().unwrap().combos.as_ref().unwrap();
                let other = slots[1].rows.as_ref().unwrap().combos.as_ref().unwrap();
                if c.args[0] == c.args[2] && other.triples.as_ref().unwrap().complete() {
                    assert!(matches!(plan, Plan::Scan(_)));
                    ready = true;
                    break;
                }
                if let Some(build) = &other.builder {
                    build.cmd.wait_until_completed();
                }
            }
            assert!(ready);
            assert_eq!(miner.dense_kepler, live > PAIR_LIMIT);
            assert!(!miner.audited);
            let mut scratch = vec![];
            let mut h = [0xa5; 80];
            assert!(!miner.use_recovery);
            miner.bitmap_enabled = true;
            miner.prepare(&mut slots)?.expect("bitmap selection");
            assert_eq!(miner.use_recovery, live != 4014);
            if miner.use_recovery {
                let scan = &miner.recovery.as_ref().unwrap().scan;
                assert_eq!(scan.ordinary_finish.is_some(), live <= PAIR_LIMIT);
                assert_eq!(scan.bitmap_builder.is_some(), live > PAIR_LIMIT);
            }
            if live == 4762 {
                // The Kepler table survives TESS mode changes. Switching away
                // and back must restore the correct tags before the CPU probes.
                assert!(recovery::select(slots[0], &mut miner.recovery, false));
                assert!(!miner.recovery.as_ref().unwrap().scan.can_triple);
                assert!(recovery::select(slots[0], &mut miner.recovery, true));
                assert!(miner.recovery.as_ref().unwrap().scan.ordinary_finish.is_some());
            }
            let mut hits = Vec::new();
            let mut recovered = Vec::new();
            let mut witness = None;
            let mut count = 0;
            let mut target = [255; 32];
            target[31] = 127;
            let start = u32::MAX - 65_538;
            for n in start..=u32::MAX {
                h[76..].copy_from_slice(&n.to_le_bytes());
                let key = *blake3::hash(&h).as_bytes();
                if miner.use_recovery
                    && recovery::recoverable(slots[0], &key)
                    && slot_indices(&key, 1, ds[1].n()).iter().filter(|&&r| t.live_rows()[r as usize]).count() <= 3
                {
                    let digests =
                        [k.eval_slot(&key, 0, &mut scratch).digest, t.eval_slot(&key, 1, &mut scratch).digest];
                    let ticket = combined_ticket(&digests, &key);
                    witness = Some((n, ticket));
                    recovered.push((n, ticket[31] <= target[31]));
                }
                if [&k, &t].iter().enumerate().all(|(i, table)| {
                    slot_indices(&key, i, ds[i].n()).iter().filter(|&&r| table.live_rows()[r as usize]).count() <= 2 + i
                }) {
                    count += 1;
                    let digests =
                        [k.eval_slot(&key, 0, &mut scratch).digest, t.eval_slot(&key, 1, &mut scratch).digest];
                    if combined_ticket(&digests, &key)[31] <= target[31] {
                        hits.push(n);
                    }
                }
            }
            assert!(!hits.is_empty());
            assert_eq!(
                miner.scan.as_mut().unwrap().run(&mut slots, &h, start, 65_539, &target)?,
                (hits.clone(), count)
            );
            if miner.use_recovery {
                let (nonce, mut bound) = witness.ok_or("missing dense recovery witness")?;
                let scan = &mut miner.recovery.as_mut().unwrap().scan;
                assert_eq!(scan.run_path::<true>(&mut slots, &h, nonce, 1, &bound)?, (vec![nonce], 1));
                for byte in &mut bound {
                    *byte = byte.wrapping_sub(1);
                    if *byte != 255 {
                        break;
                    }
                }
                assert_eq!(scan.run_path::<true>(&mut slots, &h, nonce, 1, &bound)?, (vec![], 1));
                count += recovered.len() as u32;
                hits.extend(recovered.into_iter().filter_map(|(n, hit)| hit.then_some(n)));
                hits.sort_unstable();
                // A tiny allocation forces ordered overflow replay across both queues.
                let small = shared_buffer(&slots[0].device, 80 * 64)?;
                let full = std::mem::replace(&mut scan.pending, small);
                assert_eq!(scan.run_path::<true>(&mut slots, &h, start, 65_539, &target)?, (hits, count));
                scan.pending = full;
            }
        }
        Ok(())
    }

    pub(super) fn public_data() -> Vec<SharedDataset> {
        let pin = blake3::Hash::from_hex("790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72").unwrap();
        neb_pow::shares::load_datasets(
            std::path::Path::new(&std::env::var("NEB_MAINNET_DATASET").unwrap()),
            Some(pin.as_bytes()),
        )
        .unwrap()
    }

    #[test]
    fn refresh_mask_covers_each_outer_weight_once() {
        let old = [0u8; ROW];
        let mut new = old;
        assert_eq!(refresh_mask(&old, &new), [0; 9]);
        for at in 0..ROW {
            new[at] = 1;
            let mask = refresh_mask(&old, &new);
            new[at] = 0;
            let mut expected = [0u32; 9];
            match at {
                0..160 => expected[8] = 1,
                160..2800 => {
                    // Invert the shader's q = 128 * bank + 4 * bit + group.
                    let q = (at - 160) / 16;
                    let (bank, local) = (q / 128, q % 128);
                    expected[2 * (local % 4) + bank] = 1 << (local / 4);
                }
                2800..3600 => {}
                _ => expected[8] = 2,
            }
            assert_eq!(mask, expected, "packed byte {at}");
        }
    }

    #[test]
    fn refresh_requires_additional_coverage_within_the_tess_limit() {
        assert!(!worth_refresh(0, 0, 0));
        assert!(!worth_refresh(400, 400, 800));
        assert!(!worth_refresh(800, 801, 801));
        assert!(worth_refresh(600, 800, 1024));
        assert!(!worth_refresh(0, 1025, 1025));
    }

    #[test]
    #[ignore = "exclusive M1 Max, NEB_COMBINED_PAIRS=1 and NEB_MAINNET_DATASET required"]
    fn switch_builders_with_a_retained_kepler_prefix() -> Result<(), String> {
        use neb_pow::shares::{ShareBuffers, combined_ticket};
        if !enabled() {
            return Ok(());
        }
        let ds = public_data();
        let kepler = Model::from_packed(
            Arch::Kep1,
            include_bytes!("../../../../pow/bench/results/2026-12-13-combined-pairs/recent/slot-0.bin"),
        )?;
        let sparse = Model::from_packed(Arch::Kep1, TESS)?;
        let dense = Model::from_packed(
            Arch::Kep1,
            include_bytes!(
                "../../../../pow/bench/results/2026-12-04-combined-inputs/fixtures/rpc-23729/slot-1.weights"
            ),
        )?;
        let mut a = MetalScanner::for_slot(ds[0].clone(), 0)?;
        let mut b = MetalScanner::for_slot(ds[1].clone(), 1)?;
        let mut slots = [&mut a, &mut b];
        for slot in slots.iter_mut() {
            slot.enable_screen();
            slot.set_combined_mode(true)?;
        }
        slots[0].set_weights(&kepler)?;
        let mut miner = PairMiner { options: Options::TRIPLES, ..PairMiner::default() };
        let mut scratch = ShareBuffers::new();
        let mut previous = None;
        for (model, triple) in [(&dense, false), (&sparse, true), (&dense, false)] {
            slots[1].set_weights(model)?;
            let mut plan = miner.prepare(&mut slots)?;
            for _ in 0..16 {
                if plan != Some(Plan::Building) {
                    break;
                }
                plan = miner.prepare(&mut slots)?;
            }
            assert!(matches!(plan, Some(Plan::Scan(_))));
            assert_eq!(miner.scan.as_ref().unwrap().can_triple, triple);
            assert!(!miner.audited);
            let c = slots[0].rows.as_ref().unwrap().combos.as_ref().unwrap();
            if let Some((address, ready)) = previous {
                assert_eq!(c.values.contents(), address);
                assert!(c.args[0] > ready);
            }
            previous = Some((c.values.contents(), c.args[0]));
            // Audit an actual batch on the current prefix against both CPU slots.
            let header = [7; 80];
            let reference = |n: u32| {
                let mut h = header;
                h[76..].copy_from_slice(&n.to_le_bytes());
                let key = *blake3::hash(&h).as_bytes();
                let first = scratch.slot_digest(&kepler, &*ds[0], &key, 0);
                let second = scratch.slot_digest(model, &*ds[1], &key, 1);
                combined_ticket(&[first, second], &key)
            };
            let mut published = false;
            miner.mine(&mut slots, &header, (u32::MAX - 65535, 65536), &[0; 32], reference, |n, done, hits| {
                assert_eq!(n, 65536);
                assert!(done > 0 && hits.is_empty());
                published = true;
                Ok(true)
            })?;
            assert!(published && miner.audited);
        }
        Ok(())
    }

    #[test]
    #[ignore = "exclusive M1 Max, NEB_COMBINED_PAIRS=1 and NEB_MAINNET_DATASET required"]
    fn cold_pairs_advance_to_a_productive_batch() -> Result<(), String> {
        if !enabled() {
            return Ok(());
        }
        let ds = public_data();
        let mut a = MetalScanner::for_slot(ds[0].clone(), 0)?;
        let mut b = MetalScanner::for_slot(ds[1].clone(), 1)?;
        let mut slots = [&mut a, &mut b];
        let weights = [
            include_bytes!("../../../../pow/bench/results/2026-11-28-m1-max/fixtures/kepler-C.weights"),
            include_bytes!("../../../../pow/bench/results/2026-11-28-m1-max/fixtures/tess-C.weights"),
        ];
        for (s, bytes) in slots.iter_mut().zip(weights) {
            s.enable_screen();
            s.set_combined_mode(true)?;
            s.set_weights(&Model::from_packed(Arch::Kep1, bytes)?)?;
        }
        let mut miner = PairMiner { options: Options::TRIPLES, ..PairMiner::default() };
        let mut previous = 0;
        for _ in 0..20 {
            match miner.prepare(&mut slots)? {
                Some(Plan::Building) => {
                    let ready = slots[0].rows.as_ref().unwrap().combos.as_ref().unwrap().args[0];
                    assert!(ready > previous);
                    previous = ready;
                }
                Some(Plan::Scan(size)) => {
                    assert!(previous > 0 && size > 0);
                    return Ok(());
                }
                None => return Err("unexpected exhaustive fallback during cold start".into()),
            }
        }
        Err("cold start did not reach a productive batch".into())
    }

    #[test]
    #[ignore = "CPU only, requires NEB_MAINNET_DATASET"]
    fn packed_triples_match_reference_on_public_tess() {
        let ds = public_data();
        let model = Model::from_packed(Arch::Kep1, TESS).unwrap();
        let mut packed = vec![0; STRIDE * ds[1].n() as usize];
        let live = Table::build_into(&model, &*ds[1], 1, STRIDE, &mut packed, None).unwrap().into_live_rows();
        assert_eq!(live.iter().filter(|&&x| x).count(), 742);
        let mut scratch = neb_pow::shares::ShareBuffers::new();
        let mut checked = 0;
        let mut repeated = false;
        for nonce in 0..200_000u32 {
            let key = *blake3::hash(&nonce.to_le_bytes()).as_bytes();
            let mut ids = slot_indices(&key, 1, ds[1].n()).into_iter().filter(|&i| live[i as usize]);
            if let (Some(a), Some(b), Some(c), None) = (ids.next(), ids.next(), ids.next(), ids.next()) {
                let repeat = a == b || a == c || b == c;
                if checked >= 128 && !repeat {
                    continue;
                }
                let rows = [a, b, c].map(|i| &packed[i as usize * STRIDE..][..ROW]);
                let digest = scratch.slot_digest(&model, &*ds[1], &key, 1);
                assert_eq!(triple_digest(rows), blake3::platform::words_from_le_bytes_32(&digest));
                repeated |= repeat;
                checked += 1;
                if checked >= 128 && repeated {
                    break;
                }
            }
        }
        assert!(checked >= 128 && repeated);
    }

    #[test]
    fn stable_prefix_excludes_missing_and_unfinished_rows() {
        let mut remap = [u32::MAX, 5, 0, 3, 1, u32::MAX];
        let order = stable_order(&[true, false, true, true, true, true, true], &mut remap);
        assert_eq!(order, [3, 5, 4, 2, 0, 6]);
        assert_eq!(remap, [0, 1, 3, 5, u32::MAX, u32::MAX]);
        assert_eq!(retained_prefix(&remap, tetra(6) - 1, 6), tetra(3));
        assert_eq!(retained_prefix(&remap, tetra(6), 6), tetra(4));
        assert_eq!(retained_prefix(&[2, 1], tetra(6), 6), 1);
        assert_eq!(retained_prefix(&[u32::MAX], tetra(6), 6), 0);
        assert!(tetra(MAX_TESS) < (1 << 29));
    }

    pub(super) fn finish(miner: &mut PairMiner, slots: &mut [&mut MetalScanner; 2]) -> Result<(), String> {
        for _ in 0..2000 {
            miner.prepare(slots)?;
            let c = slots[1].rows.as_ref().unwrap().combos.as_ref().unwrap();
            let t = c.triples.as_ref().ok_or("missing TESS table")?;
            let kepler = slots[0].rows.as_ref().unwrap().combos.as_ref().unwrap();
            if kepler.args[0] == kepler.args[2] && t.ready == tetra(t.limit) {
                return Ok(());
            }
            if let Some(b) = &c.builder {
                b.cmd.wait_until_completed();
            }
        }
        Err("cache did not complete".into())
    }

    #[test]
    #[ignore = "exclusive M1 Max, NEB_COMBINED_PAIRS=1 and NEB_MAINNET_DATASET required"]
    fn changed_weights_reuse_complete_triples_and_match_cpu() -> Result<(), String> {
        use neb_pow::shares::combined_ticket;
        if !enabled() {
            return Ok(());
        }
        let ds = public_data();
        let kepler = Model::from_packed(
            Arch::Kep1,
            include_bytes!("../../../../pow/bench/results/2026-12-13-combined-pairs/recent/slot-0.bin"),
        )?;
        let tess = Model::from_packed(Arch::Kep1, TESS)?;
        let mut a = MetalScanner::for_slot(ds[0].clone(), 0)?;
        let mut b = MetalScanner::for_slot(ds[1].clone(), 1)?;
        let mut slots = [&mut a, &mut b];
        for (s, m) in slots.iter_mut().zip([&kepler, &tess]) {
            s.enable_screen();
            s.set_combined_mode(true)?;
            s.set_weights(m)?;
        }
        let mut miner = PairMiner { options: Options::TRIPLES, ..PairMiner::default() };
        let started = std::time::Instant::now();
        finish(&mut miner, &mut slots)?;
        let cold = started.elapsed();
        let address = slots[0].rows.as_ref().unwrap().combos.as_ref().unwrap().values.contents();
        // Synthetic single-weight perturbation of the public fixture. Require
        // a mixed prefix so this exercises both the fast remap and fresh work.
        let base = Table::build(&tess, &*ds[1], 1, vec![])?.into_spare();
        let mut selected = None;
        for offset in [700, 1200, 2400, 6100, 9512, 12700, 12969, 807, 1547, 3118] {
            let mut packed = TESS.to_vec();
            packed[offset] ^= 1;
            let changed = Model::from_packed(Arch::Kep1, &packed)?;
            let candidate = Table::build(&changed, &*ds[1], 1, vec![])?;
            let live = candidate.live_rows().to_vec();
            let n = live.iter().filter(|&&v| v).count();
            let rows = candidate.into_spare();
            let same = base
                .as_chunks::<ROW>()
                .0
                .iter()
                .zip(rows.as_chunks::<ROW>().0)
                .zip(live)
                .filter(|((x, y), l)| *l && x == y)
                .count();
            if n <= MAX_TESS as usize && same * 2 > n && same < n {
                selected = Some((offset, changed, n, same));
                break;
            }
        }
        let (offset, changed, n, same) = selected.ok_or("no usable synthetic weight change")?;
        let start = std::time::Instant::now();
        slots[1].set_weights(&changed)?;
        miner.prepare(&mut slots)?;
        let t = slots[1].rows.as_ref().unwrap().combos.as_ref().unwrap().triples.as_ref().unwrap();
        let reused = t.previous.as_ref().map_or(t.ready, |p| p.prefix);
        assert_eq!(reused, tetra(same as u32));
        let end = t.previous.as_ref().and_then(|p| p.refresh.as_ref()).ok_or("refresh missing")?.end;
        assert!(end > reused && end < tetra(n as u32));
        finish(&mut miner, &mut slots)?;
        eprintln!(
            "synthetic turnover offset={offset}, survivors={same}/{n}, reused={reused}, setup={cold:?}, refresh={:?}",
            start.elapsed()
        );
        assert_eq!(slots[0].rows.as_ref().unwrap().combos.as_ref().unwrap().values.contents(), address);
        let tables = [Table::build(&kepler, &*ds[0], 1, vec![])?, Table::build(&changed, &*ds[1], 1, vec![])?];
        let mut h = [139u8; 80];
        let mut scratch = Vec::new();
        let mut expected = Vec::new();
        let mut eligible_count = 0;
        let mut reused_hits = 0;
        let mut rebuilt_hits = 0;
        let mut refreshed_hits = 0;
        let bound = [127; 32];
        for nonce in 0..65539u32 {
            h[76..].copy_from_slice(&nonce.to_le_bytes());
            let key = *blake3::hash(&h).as_bytes();
            let live = |i: usize| {
                slot_indices(&key, i, ds[i].n()).into_iter().filter(|&r| tables[i].live_rows()[r as usize]).count()
            };
            if live(0) > 2 || live(1) > 3 {
                continue;
            }
            if live(1) == 3 {
                let ranks = slots[1].rows.as_ref().unwrap().combos.as_ref().unwrap().ranks.view();
                let high = slot_indices(&key, 1, ds[1].n())
                    .into_iter()
                    .map(|i| ranks.get(i as usize))
                    .filter(|&r| r != u32::MAX)
                    .max()
                    .unwrap();
                if high < same as u32 {
                    reused_hits += 1;
                } else if tetra(high + 1) <= end {
                    refreshed_hits += 1;
                } else {
                    rebuilt_hits += 1;
                }
            }
            eligible_count += 1;
            let d = std::array::from_fn::<_, 2, _>(|i| tables[i].eval_slot(&key, i, &mut scratch).digest);
            if combined_ticket(&d, &key).iter().rev().cmp(bound.iter().rev()).is_le() {
                expected.push(nonce);
            }
        }
        #[cfg(target_arch = "aarch64")]
        assist::check(&mut slots, &h, &bound, &expected, eligible_count);
        assert!(reused_hits > 0 && refreshed_hits > 0 && rebuilt_hits > 0);
        eprintln!(
            "CPU parity eligible={eligible_count}, reused triples={reused_hits}, refreshed={refreshed_hits}, rebuilt triples={rebuilt_hits}"
        );
        assert_eq!(miner.scan.as_mut().unwrap().run(&mut slots, &h, 0, 65539, &bound)?, (expected, eligible_count));
        Ok(())
    }
    #[test]
    #[ignore = "exclusive M1 Max GPU and NEB_MAINNET_DATASET required"]
    fn asynchronous_triples_match_cpu_selection_and_targets() -> Result<(), String> {
        use neb_pow::shares::{ShareBuffers, combined_ticket};
        let ds = public_data();
        let models = [
            Model::from_packed(
                Arch::Kep1,
                include_bytes!("../../../../pow/bench/results/2026-12-13-combined-pairs/recent/slot-0.bin"),
            )
            .unwrap(),
            Model::from_packed(Arch::Kep1, TESS).unwrap(),
        ];
        let mut a = MetalScanner::for_slot(ds[0].clone(), 0)?;
        let mut b = MetalScanner::for_slot(ds[1].clone(), 1)?;
        let mut slots = [&mut a, &mut b];
        for (s, m) in slots.iter_mut().zip(&models) {
            s.enable_screen();
            s.set_combined_mode(true)?;
            s.set_weights(m)?;
        }
        let mut miner = PairMiner { options: Options { overlap: true, ..Options::TRIPLES }, ..PairMiner::default() };
        // Drive the actual asynchronous path deterministically, leaving a slice in flight.
        for _ in 0..400 {
            miner.prepare(&mut slots)?;
            let c = slots[1].rows.as_ref().unwrap().combos.as_ref().unwrap();
            if c.triples.as_ref().unwrap().ready >= 1 << 20 {
                break;
            }
            for s in slots.iter() {
                if let Some(build) = &s.rows.as_ref().unwrap().combos.as_ref().unwrap().builder {
                    build.cmd.wait_until_completed();
                }
            }
        }
        let cache = slots[1].rows.as_ref().unwrap().combos.as_ref().unwrap().triples.as_ref().unwrap();
        assert_eq!(cache.ready, 1 << 20);
        let ptr = cache.values.contents();
        slots[1].set_weights(&models[1])?;
        assert_eq!(
            slots[1].rows.as_ref().unwrap().combos.as_ref().unwrap().triples.as_ref().unwrap().values.contents(),
            ptr
        );
        let mut h = [73; 80];
        let start = u32::MAX - 65_538;
        let mut expected = Vec::new();
        let mut triples = Vec::new();
        for n in start..=u32::MAX {
            h[76..].copy_from_slice(&n.to_le_bytes());
            let key = *blake3::hash(&h).as_bytes();
            let mut three = false;
            if slots.iter().enumerate().all(|(i, s)| {
                let c = s.rows.as_ref().unwrap().combos.as_ref().unwrap();
                let ranks = c.ranks.view();
                let live = slot_indices(&key, i, s.dataset.n()).into_iter().map(|r| ranks.get(r as usize));
                three = i == 1 && live.clone().filter(|&v| v != u32::MAX).count() == 3;
                eligible(live, c.args[0], c.triples.as_ref().map_or(0, |t| t.ready))
            }) {
                expected.push(n);
                if three {
                    triples.push((n, key));
                }
            }
        }
        assert!(!triples.is_empty());
        // Force two alternating outputs, a partial final chunk at u32::MAX,
        // cancellation with work in flight, and replay after an overflow.
        miner.audited = true;
        miner.chunk = 16384;
        let mut seen = Vec::new();
        let mut sizes = Vec::new();
        for stop in [true, false] {
            miner.mine(
                &mut slots,
                &h,
                (start, 65539),
                &[255; 32],
                |n| *blake3::hash(&n.to_le_bytes()).as_bytes(),
                |len, count, hits| {
                    assert_eq!(count as usize, hits.len());
                    sizes.push(len);
                    for &(nonce, ticket) in hits {
                        assert_eq!(&ticket, blake3::hash(&nonce.to_le_bytes()).as_bytes());
                        seen.push(nonce);
                    }
                    Ok(!stop)
                },
            )?;
            if stop {
                assert_eq!(sizes, [16384]);
                assert_eq!(seen, expected.iter().copied().take_while(|&n| n < start + 16384).collect::<Vec<_>>());
            } else {
                assert_eq!(sizes, [16384, 16384, 16384, 16384, 3]);
                assert_eq!(seen, expected);
            }
            seen.clear();
            sizes.clear();
        }
        let scan = miner.scan.as_mut().unwrap();
        let (hits, done) = scan.run(&mut slots, &h, start, 65_539, &[255; 32])?;
        assert_eq!(hits, expected);
        assert_eq!(done as usize, expected.len());
        // Force repeated splits, including the tail ending at u32::MAX.
        // The first pass must never publish a partial count or hit list.
        let small = shared_buffer(&slots[0].device, 512 * 40)?;
        let normal = std::mem::replace(&mut scan.pending, small);
        assert!(expected.len() > 512);
        assert_eq!(scan.run(&mut slots, &h, start, 65_539, &[255; 32])?, (expected, done));
        miner.mine(
            &mut slots,
            &h,
            (start, 65539),
            &[255; 32],
            |_| [0; 32],
            |len, _, hits| {
                sizes.push(len);
                seen.extend(hits.iter().map(|p| p.0));
                Ok(true)
            },
        )?;
        assert_eq!(sizes, [16384, 16384, 16384, 16384, 3]);
        assert_eq!(seen, hits);
        let scan = miner.scan.as_mut().unwrap();
        scan.pending = normal;
        // Changing either end of the 76-byte prefix invalidates the memoized
        // state. A fresh scan supplies the independent cold result.
        let mut cold = PairScan::configured(slots[0], true, true, miner.options, scan.can_triple)?;
        for at in [0, 75] {
            let mut next = h;
            next[at] ^= 1;
            let want = cold.run(&mut slots, &next, start, 65_539, &[127; 32])?;
            assert!(!want.0.is_empty());
            assert_eq!(scan.run(&mut slots, &next, start, 65_539, &[127; 32])?, want);
        }
        // Compare one large dispatch and four consecutive smaller ranges.
        let mut bound = [255; 32];
        bound[30..].fill(0);
        let mut ordered = Vec::new();
        let mut completed = 0;
        let base = u32::MAX - (MAX_SCREEN - 1);
        for i in 0..4 {
            let (part, count) = cold.run(&mut slots, &h, base + i * CAP, CAP, &bound)?;
            ordered.extend(part);
            completed += count;
        }
        assert!(!ordered.is_empty());
        assert_eq!(scan.run(&mut slots, &h, base, MAX_SCREEN, &bound)?, (ordered, completed));
        let mut scratch = ShareBuffers::new();
        for (nonce, key) in triples {
            let digests = std::array::from_fn::<_, 2, _>(|i| scratch.slot_digest(&models[i], &*ds[i], &key, i));
            let mut bound = combined_ticket(&digests, &key);
            assert_eq!(scan.run(&mut slots, &h, nonce, 1, &bound)?, (vec![nonce], 1));
            for byte in &mut bound {
                *byte = byte.wrapping_sub(1);
                if *byte != 255 {
                    break;
                }
            }
            assert_eq!(scan.run(&mut slots, &h, nonce, 1, &bound)?, (vec![], 1));
        }
        // Same-rank rollover carries the allocation forward. A partial remap
        // must rebuild any triples involving a missing or unpublished rank.
        let rows = slots[1].rows.as_mut().unwrap();
        let c = rows.combos.as_mut().unwrap();
        c.builder.as_ref().unwrap().cmd.wait_until_completed();
        c.retire(&rows.buffer)?;
        let current = c.triples.as_ref().unwrap();
        let mut map: Vec<u32> = (0..current.limit).collect();
        let ranks = shared_buffer(&slots[1].device, map.len() * 4)?;
        let retained = Triples::allocate(&slots[1].device, current.limit, current.previous(&ranks, &map))?;
        assert_eq!(retained.values.contents(), ptr);
        assert!(retained.ready > 0 && retained.ready <= current.ready);
        map[0] = u32::MAX;
        // SAFETY: unpublished shared storage with exactly one word per rank.
        unsafe {
            std::ptr::copy_nonoverlapping(map.as_ptr(), ranks.contents().cast(), map.len());
        }
        let mut prior = current.previous(&ranks, &map).unwrap();
        prior.ready = TRIPLE_SLICE / 2;
        let mut remapped = Triples::allocate(&slots[1].device, current.limit, Some(prior))?;
        assert_eq!(remapped.ready, 0);
        let build = remapped.submit(
            miner.queues[1].as_ref().unwrap(),
            scan.triple_builder.as_ref().unwrap(),
            &rows.buffer,
            c.ranks.ids_buffer(),
        )?;
        build.cmd.wait_until_completed();
        assert_eq!(build.cmd.status(), MTLCommandBufferStatus::Completed);
        // SAFETY: both completed tables cover at least the first slice.
        let slice =
            |b: &Buffer| unsafe { std::slice::from_raw_parts(b.contents().cast::<[u32; 8]>(), TRIPLE_SLICE as usize) };
        assert_eq!(slice(&remapped.values), slice(&current.values));
        Ok(())
    }

    #[test]
    #[ignore = "M1 Max, NEB_COMBINED_PAIRS=1 and NEB_MAINNET_DATASET required"]
    fn partial_tables_survive_turnover_and_detect_wrong_tickets() -> Result<(), String> {
        use neb_pow::shares::{ShareBuffers, combined_ticket, load_datasets};
        if !enabled() {
            eprintln!("Set NEB_COMBINED_PAIRS=1 to exercise paired lookup turnover");
            return Ok(());
        }
        let pin = blake3::Hash::from_hex("790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72").unwrap();
        let ds =
            load_datasets(std::path::Path::new(&std::env::var("NEB_MAINNET_DATASET").unwrap()), Some(pin.as_bytes()))
                .unwrap();
        let mut a = MetalScanner::for_slot(ds[0].clone(), 0)?;
        let mut b = MetalScanner::for_slot(ds[1].clone(), 1)?;
        let mut slots = [&mut a, &mut b];
        let weights = [
            include_bytes!("../../../../pow/bench/results/2026-12-04-combined-finish/fixtures/hf-15899/slot-0.weights"),
            include_bytes!("../../../../pow/bench/results/2026-12-04-combined-finish/fixtures/hf-15899/slot-1.weights"),
            include_bytes!(
                "../../../../pow/bench/results/2026-12-04-combined-inputs/fixtures/rpc-23729/slot-1.weights"
            ),
        ];
        let models = weights.map(|bytes| Model::from_packed(Arch::Kep1, bytes).unwrap());
        for s in slots.iter_mut() {
            s.enable_screen();
            s.set_combined_mode(true)?;
        }
        let mut miner = PairMiner::default();
        let mut scratch = ShareBuffers::new();
        let mut prior = None;
        for second in [1, 2, 1] {
            slots[0].set_weights(&models[0])?;
            slots[1].set_weights(&models[second])?;
            if let Some((address, ready)) = prior {
                let cached = slots[0].rows.as_ref().unwrap().combos.as_ref().unwrap();
                assert_eq!((cached.values.contents(), cached.args[0]), (address, ready));
                assert!(slots[1].rows.as_ref().unwrap().combos.is_none());
            }
            for _ in 0..300 {
                if matches!(miner.prepare(&mut slots)?, Some(Plan::Scan(_))) {
                    break;
                }
            }
            let c = slots[0].rows.as_ref().unwrap().combos.as_ref().unwrap();
            assert!(c.args[0] > 0 && c.args[0] < c.args[2]);
            prior = Some((c.values.contents(), c.args[0]));
            let h = [second as u8; 80];
            let key_of = |n: u32| {
                let mut header = h;
                header[76..].copy_from_slice(&n.to_le_bytes());
                *blake3::hash(&header).as_bytes()
            };
            let mut reference = |n: u32| {
                let k = key_of(n);
                let digests = [
                    scratch.slot_digest(&models[0], &*ds[0], &k, 0),
                    scratch.slot_digest(&models[second], &*ds[1], &k, 1),
                ];
                combined_ticket(&digests, &k)
            };
            let start = u32::MAX - 4098;
            let mut expected = Vec::new();
            for n in start..=u32::MAX {
                let key = key_of(n);
                if slots.iter().enumerate().all(|(i, s)| {
                    let c = s.rows.as_ref().unwrap().combos.as_ref().unwrap();
                    let mut ranks = slot_indices(&key, i, s.dataset.n())
                        .into_iter()
                        .map(|r| c.ranks.view().get(r as usize))
                        .filter(|&v| v != u32::MAX)
                        .collect::<Vec<_>>();
                    ranks.sort_unstable();
                    match ranks.as_slice() {
                        [] | [_] => true,
                        &[lo, hi] => hi * (hi + 1) / 2 + lo < c.args[0],
                        _ => false,
                    }
                }) {
                    expected.push(n);
                }
            }
            assert!(!expected.is_empty());
            let mut hits = Vec::new();
            let mut count = 0;
            miner.mine(&mut slots, &h, (start, 4099), &[255; 32], &mut reference, |_, n, part| {
                count += n;
                hits.extend(part.iter().map(|p| p.0));
                Ok(true)
            })?;
            assert_eq!(hits, expected);
            assert_eq!(count as usize, expected.len());
            // Large TESS models keep the dedicated Kepler pass but only use pairs.
            if second == 2 {
                let mut dedicated = PairScan::configured(slots[0], true, true, Options::TRIPLES, false)?;
                assert_eq!(dedicated.run(&mut slots, &h, start, 4099, &[255; 32])?, (expected, count));
            }
            for nonce in hits {
                let bound = reference(nonce);
                assert_eq!(miner.scan.as_mut().unwrap().run(&mut slots, &h, nonce, 1, &bound)?, (vec![nonce], 1));
                let mut lower = bound;
                for b in &mut lower {
                    *b = b.wrapping_sub(1);
                    if *b != 255 {
                        break;
                    }
                }
                assert_eq!(miner.scan.as_mut().unwrap().run(&mut slots, &h, nonce, 1, &lower)?, (vec![], 1));
            }
        }
        miner.audited = false;
        let fault =
            miner.mine(&mut slots, &[1; 80], (0, 1), &[255; 32], |_| [0; 32], |_, _, _| unreachable!()).unwrap_err();
        assert!(fault.contains("equality probe"));
        miner.disable(&fault);
        assert_eq!(miner.plan(&mut slots), None);
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal device"]
    fn tess_index_and_fold_match_integer_reference() -> Result<(), String> {
        // Sorted triples have unique tetrahedral addresses. Check every address,
        // including those beyond exact FP32 integers, without allocating the table.
        let source = [
            &format!("#define KEP1_ROW_BYTES {STRIDE}\n#define KEP1_HIDDEN_MASK {HIDDEN_MASK}\n")[..],
            BLAKE3_SHADER,
            include_str!("../../../../pow/gpu/tess_triples.metal"),
            r#"
kernel void check_tess(device atomic_uint *failed [[buffer(0)]],
                       constant uint &limit [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i>=triple_base(limit)) return;
    uint3 r=decode_tess(i,limit);
    if (r.x>r.y || r.y>r.z || r.z>=limit || triple_base(r.z)+pair_base(r.y)+r.x!=i)
        atomic_fetch_or_explicit(failed,1u,memory_order_relaxed);
    // Every clipped value and both points just outside the clip, at every salt.
    if (i<515*330) {
        int g=int(i%515)-257;
        uint q=i/515, layer=q<160 ? 2 : (q<170 ? 3 : 4);
        uint w=4*(q-(q<160 ? 0 : (q<170 ? 160 : 170)));
        uint4 salt=7919u*layer+w+uint4(0,1,2,3);
        if (any(fold_conv(int4(g),salt)!=(uint4(clamp(g,-256,256))^salt)))
            atomic_fetch_or_explicit(failed,2u,memory_order_relaxed);
    }
}"#,
        ]
        .join("\n");
        let device = Device::system_default().ok_or("missing Metal device")?;
        let lib = device.new_library_with_source(&source, &CompileOptions::new())?;
        let function = lib.get_function("check_tess", None)?;
        let pipeline = device.new_compute_pipeline_state_with_function(&function)?;
        let queue = device.new_command_queue();
        let flags = shared_buffer(&device, size_of::<u32>())?;
        // SAFETY: one aligned shared word, initialized before submitting the only writer.
        unsafe { flags.contents().cast::<u32>().write(0) };
        let cmd = checked_command(&queue)?;
        let enc = checked_encoder(cmd)?;
        enc.set_compute_pipeline_state(&pipeline);
        enc.set_buffer(0, Some(&flags), 0);
        enc.set_bytes(1, 4, (&MAX_TESS as *const u32).cast());
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(tetra(MAX_TESS)).div_ceil(128), 1, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        // SAFETY: the command completed and the buffer is still owned here.
        assert_eq!(unsafe { flags.contents().cast::<u32>().read() }, 0);
        Ok(())
    }
}
