//! FreeForGem-style bounded lookup screening. Throughput counts finished
//! tickets; nonces outside the prepared pair/triple domain earn no work.
use super::*;

/// Size of the fixed calibration/replay range.
pub const SCREEN_CAP: u32 = 262144;
/// Amortize one synchronous GPU submission across sixteen calibration ranges.
pub const MINING_SCREEN_CAP: u32 = SCREEN_CAP * 16;
/// With the pair table ready, amortize host submission over a larger range.
pub const SETTLED_SCREEN_CAP: u32 = 4 * MINING_SCREEN_CAP;
pub const PROBE_CAP: u32 = 4096;
const SCALAR_CHACHA: u8 = 1;
const PAIRS_ONLY: u8 = 2;
const MAPPED_ARGS: u8 = 4;
const HEADER_COLUMNS: u8 = 8;
const HIGH_WORD: u8 = 16;
const GROUP_ARGS: u8 = 32;
const RANK_QUADS: u8 = 64;
const COMPACT_TICKETS: u8 = 128;
const DEFAULT_SCREEN: u8 = PAIRS_ONLY | SCALAR_CHACHA | HEADER_COLUMNS | RANK_QUADS;
const SCREEN_GROUP_THREADS: u64 = 128;
type ScreenArgs = [u32; 41];

pub(super) fn pair_mode(compact_tickets: bool) -> u8 {
    DEFAULT_SCREEN | if compact_tickets { COMPACT_TICKETS } else { 0 }
}

#[derive(Clone, Copy, Default)]
#[repr(u8)]
pub(super) enum RankLayout {
    #[default]
    Plain,
    Tagged32,
    Tagged16,
}

#[derive(Clone, Copy)]
pub(super) struct PairTuning {
    pub ranks: RankLayout,
    pub threads: u64,
    pub deferred_diagonals: bool,
}
impl Default for PairTuning {
    fn default() -> Self {
        Self { ranks: RankLayout::Plain, threads: SCREEN_GROUP_THREADS, deferred_diagonals: false }
    }
}

impl PairTuning {
    pub(super) fn production(compact_tickets: bool, rows: u32) -> Self {
        // With at most 16,384 rows, even two maximum ranks cannot carry into bit 15.
        let ranks = if compact_tickets && rows <= 16_384 { RankLayout::Tagged16 } else { RankLayout::Tagged32 };
        Self { ranks, threads: SCREEN_GROUP_THREADS, deferred_diagonals: true }
    }
}
const TAG32: u32 = 1 << 27;
const TAG16: u16 = 1 << 15;

pub(super) enum RankView<'a> {
    Plain(&'a [u32]),
    Tagged32(&'a [u32]),
    Tagged16(&'a [u16]),
}

impl RankView<'_> {
    pub(super) fn get(&self, sample: usize) -> u32 {
        match self {
            Self::Plain(ranks) => ranks[sample],
            Self::Tagged32(ranks) => {
                let encoded = ranks[sample];
                if encoded == 0 { u32::MAX } else { encoded ^ TAG32 }
            }
            Self::Tagged16(ranks) => {
                let encoded = ranks[sample];
                if encoded == 0 { u32::MAX } else { u32::from(encoded ^ TAG16) }
            }
        }
    }
}

impl RankLayout {
    fn build(
        self,
        device: &metal::DeviceRef,
        rows: usize,
        count: usize,
        samples: impl Iterator<Item = u32>,
    ) -> Result<Buffer, String> {
        fn fill<T: Copy>(
            device: &metal::DeviceRef,
            rows: usize,
            samples: impl Iterator<Item = u32>,
            idle: Option<T>,
            encode: impl Fn(usize) -> T,
        ) -> Result<Buffer, String> {
            let storage = shared_buffer(device, size_of::<T>() * rows.max(1))?;
            // SAFETY: this fresh aligned Metal allocation holds one entry per sample.
            let out =
                unsafe { std::slice::from_raw_parts_mut(storage.contents().cast::<std::mem::MaybeUninit<T>>(), rows) };
            if let Some(idle) = idle {
                out.fill(std::mem::MaybeUninit::new(idle));
            }
            // Metal zeroes shared buffers, which supplies the tagged idle entries.
            for (rank, sample) in samples.enumerate() {
                out[sample as usize].write(encode(rank));
            }
            Ok(storage)
        }

        match self {
            Self::Plain => fill(device, rows, samples, Some(u32::MAX), |rank| rank as u32),
            Self::Tagged32 if count <= TAG32 as usize / 2 => {
                fill(device, rows, samples, None, |rank| TAG32 | rank as u32)
            }
            Self::Tagged16 if count <= TAG16 as usize / 2 => {
                fill(device, rows, samples, None, |rank| TAG16 | rank as u16)
            }
            _ => Err("rank sum exceeds the packed lookup domain".into()),
        }
    }

    fn view(self, buffer: &Buffer, rows: usize) -> RankView<'_> {
        // SAFETY: build initializes the aligned mapping for this layout, with at
        // least one entry per row. Subsequent CPU and GPU readers cannot write it.
        unsafe {
            match self {
                Self::Plain => RankView::Plain(std::slice::from_raw_parts(buffer.contents().cast(), rows)),
                Self::Tagged32 => RankView::Tagged32(std::slice::from_raw_parts(buffer.contents().cast(), rows)),
                Self::Tagged16 => RankView::Tagged16(std::slice::from_raw_parts(buffer.contents().cast(), rows)),
            }
        }
    }
}

pub(super) struct ComboRanks {
    ids: Buffer,
    primary: RankLayout,
    buffers: [Option<Buffer>; 3],
    row_count: usize,
    live_count: usize,
}

impl ComboRanks {
    pub(super) fn prepare(
        device: &metal::DeviceRef,
        live: &[bool],
        count: usize,
        layout: RankLayout,
        ordered: Option<&[u32]>,
    ) -> Result<Self, String> {
        let ids = shared_buffer(device, count.max(1) * size_of::<u32>())?;
        // SAFETY: this unpublished shared mapping has room for every live sample ID.
        let out = unsafe { std::slice::from_raw_parts_mut(ids.contents().cast::<u32>(), count) };
        let natural = live.iter().enumerate().filter_map(|(sample, &live)| live.then_some(sample as u32));
        if let Some(list) = ordered {
            let mut seen = vec![false; live.len()];
            if list.len() != count
                || list
                    .iter()
                    .any(|&i| live.get(i as usize) != Some(&true) || std::mem::replace(&mut seen[i as usize], true))
            {
                return Err("invalid TESS rank permutation".into());
            }
        }
        let samples =
            ordered.into_iter().flatten().copied().chain(natural.take(if ordered.is_none() { count } else { 0 }));
        let ranks = layout.build(
            device,
            live.len(),
            count,
            samples.zip(out).map(|(sample, id)| {
                *id = sample;
                sample
            }),
        )?;
        let mut buffers = [None, None, None];
        buffers[layout as usize] = Some(ranks);
        Ok(Self { ids, primary: layout, buffers, row_count: live.len(), live_count: count })
    }

    pub(super) fn ids_buffer(&self) -> &Buffer {
        &self.ids
    }

    pub(super) fn live_ids(&self) -> &[u32] {
        Self::mapped_ids(&self.ids, self.live_count)
    }

    pub(super) fn checked_live_ids(&self) -> Result<&[u32], String> {
        if self.live_count as u64 > self.ids.length() / size_of::<u32>() as u64 {
            return Err("short Metal live-row index".into());
        }
        Ok(self.live_ids())
    }

    fn mapped_ids(ids: &Buffer, live_count: usize) -> &[u32] {
        // SAFETY: preparation initialized these IDs for read-only CPU and GPU access.
        unsafe { std::slice::from_raw_parts(ids.contents().cast::<u32>(), live_count) }
    }

    pub(super) fn bindings<'a>(
        &mut self,
        device: impl FnOnce() -> &'a metal::DeviceRef,
        layout: RankLayout,
    ) -> Result<(&Buffer, &Buffer), String> {
        let ranks = match &mut self.buffers[layout as usize] {
            Some(ranks) => ranks,
            vacant @ None => {
                let samples = Self::mapped_ids(&self.ids, self.live_count).iter().copied();
                vacant.insert(layout.build(device(), self.row_count, self.live_count, samples)?)
            }
        };
        Ok((&self.ids, ranks))
    }

    pub(super) fn view(&self) -> RankView<'_> {
        let primary = self.buffers[self.primary as usize].as_ref().expect("production ranks");
        self.primary.view(primary, self.row_count)
    }
}

// Finish three independent BLAKE3 columns on the host. Column 1 stops just
// before message word 3 (the nonce) enters the second half of its G function.
pub(super) fn prepare_header(args: &mut ScreenArgs, header: &[u8; 76], columns: bool) {
    let mut cv = HASH_IV;
    blake3::platform::Platform::detect().compress_in_place(
        &mut cv,
        header[..64].try_into().unwrap(),
        64,
        0,
        CHUNK_START,
    );
    args[..8].copy_from_slice(&cv);
    for (word, bytes) in args[8..11].iter_mut().zip(header[64..].as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*bytes);
    }
    if !columns {
        return;
    }
    let words = [args[8], args[9], args[10], 0, 0, 0, 0, 0];
    for i in 0..4 {
        let mut a = cv[i].wrapping_add(cv[i + 4]).wrapping_add(words[2 * i]);
        let mut d = (a ^ [0, 0, 16, u32::from(CHUNK_END | ROOT)][i]).rotate_right(16);
        let mut c = HASH_IV[i].wrapping_add(d);
        let mut b = (cv[i + 4] ^ c).rotate_right(12);
        if i != 1 {
            a = a.wrapping_add(b).wrapping_add(words[2 * i + 1]);
            d = (d ^ a).rotate_right(8);
            c = c.wrapping_add(d);
            b = (b ^ c).rotate_right(7);
        }
        args[24 + i] = a;
        args[28 + i] = b;
        args[32 + i] = c;
        args[36 + i] = d;
    }
}
pub struct Screen {
    pair: ComputePipelineState,
    early_pair: Option<ComputePipelineState>,
    allow_early_pair: bool,
    recovered: Option<ComputePipelineState>,
    compact_tickets: bool,
    tuning: PairTuning,
    reference_tuning: PairTuning,
    general: Option<ComputePipelineState>,
    check: ComputePipelineState,
    parameters: Buffer,
    #[cfg(feature = "metal-bench")]
    mode: u8,
    global: Option<GlobalScreen>,
    global_unavailable: bool,
    #[cfg(feature = "metal-bench")]
    benchmark_capacity: Option<u32>,
    prefix: Option<[u8; 76]>,
    counts: Buffer,
    hits: Buffer,
    records: Buffer,
}

#[derive(Clone, Copy)]
enum TicketStaging {
    Direct,
    Pairs,
    Anchors,
}

struct GlobalScreen {
    selector: ComputePipelineState,
    split_selector: Option<ComputePipelineState>,
    finish: ComputePipelineState,
    tickets: Buffer,
}

pub(super) const GLOBAL_TICKET_BYTES: usize = 40;
// Covers an entire settled TESS batch, even if every nonce qualifies.
// The Kepler path falls back if it would need more than 320 MiB of scratch.
const MAX_GLOBAL_TICKETS: u32 = SETTLED_SCREEN_CAP / 2;

#[derive(Clone, Copy)]
pub(super) enum ScreenPath {
    Direct,
    Productive,
    Qualification,
    #[cfg(feature = "metal-bench")]
    Benchmark,
}

fn ticket_headroom(expected: u32) -> u32 {
    expected + expected / 10 + PROBE_CAP
}

pub(super) fn productive_ticket_capacity(count: u32, rate: f64, floor: u32) -> u32 {
    let expected = (rate * f64::from(count)).ceil() as u32;
    let capacity = ticket_headroom(expected).max(floor).min(count);
    if capacity <= MAX_GLOBAL_TICKETS { capacity } else { 0 }
}

pub struct ScreenResult<H = Vec<u32>> {
    #[cfg(feature = "metal-bench")]
    pub gpu_s: f64,
    pub evaluated: u32,
    pub hits: H,
    pub records: Vec<[u32; 9]>,
}
impl ScreenResult<&[u32]> {
    pub(super) fn into_owned(self) -> ScreenResult {
        ScreenResult {
            hits: self.hits.to_vec(),
            evaluated: self.evaluated,
            records: self.records,
            #[cfg(feature = "metal-bench")]
            gpu_s: self.gpu_s,
        }
    }
}
impl Screen {
    #[cfg(feature = "metal-bench")]
    pub(super) fn variant(device: &metal::DeviceRef, check: bool, mask: u8) -> Result<ComputePipelineState, String> {
        Self::tuned_variant(device, check, mask, PairTuning::default())
    }
    pub(super) fn tuned_variant(
        device: &metal::DeviceRef,
        check: bool,
        mask: u8,
        tuning: PairTuning,
    ) -> Result<ComputePipelineState, String> {
        Self::compile(device, check, mask, tuning, false, false)
    }
    fn compile(
        device: &metal::DeviceRef,
        check: bool,
        mask: u8,
        tuning: PairTuning,
        recover: bool,
        split: bool,
    ) -> Result<ComputePipelineState, String> {
        let lib = Self::compile_library(device, check, mask, tuning, recover, split, TicketStaging::Direct)?;
        Self::checked_pipeline(device, &lib, "lookup_screen", tuning.threads)
    }

    fn compile_library(
        device: &metal::DeviceRef,
        check: bool,
        mask: u8,
        tuning: PairTuning,
        recover: bool,
        split: bool,
        staging: TicketStaging,
    ) -> Result<metal::Library, String> {
        let src = format!(
            concat!(
                "#define ANCHOR_THREE {}\n#define GLOBAL_TICKETS {}\n#define SPLIT_LAST {}\n#define DEFER_DIAGONALS {}\n#define CHECK_RECORDS {}\n",
                "#define SCALAR_CHACHA {}\n#define PAIRS_ONLY {}\n",
                "#define HEADER_COLUMNS {}\n#define HIGH_WORD {}\n#define GROUP_ARGS {}\n",
                "#define RANK_QUADS {}\n#define COMPACT_TICKETS {}\n#define SCREEN_GROUP_THREADS {}\n",
                "#define RANK_LAYOUT {}\n#define RECOVER_THREE {}\n#define SUPPORT_WORDS {}\n{}{}",
            ),
            u8::from(matches!(staging, TicketStaging::Anchors)),
            u8::from(!matches!(staging, TicketStaging::Direct)),
            u8::from(split),
            u8::from(tuning.deferred_diagonals),
            u8::from(check),
            u8::from(mask & SCALAR_CHACHA != 0),
            u8::from(mask & PAIRS_ONLY != 0),
            u8::from(mask & HEADER_COLUMNS != 0),
            u8::from(mask & HIGH_WORD != 0),
            u8::from(mask & GROUP_ARGS != 0),
            u8::from(mask & RANK_QUADS != 0),
            u8::from(mask & COMPACT_TICKETS != 0),
            tuning.threads,
            tuning.ranks as u8,
            u8::from(recover),
            SUPPORT_WORDS,
            BLAKE3_SHADER,
            include_str!("../../../../pow/gpu/kep1_screen.metal")
        );
        device.new_library_with_source(&src, &CompileOptions::new())
    }

    fn checked_pipeline(
        device: &metal::DeviceRef,
        library: &metal::LibraryRef,
        name: &str,
        threads: u64,
    ) -> Result<ComputePipelineState, String> {
        let f = library.get_function(name, None)?;
        let pipeline = device.new_compute_pipeline_state_with_function(&f)?;
        if pipeline.thread_execution_width() != 32 || pipeline.max_total_threads_per_threadgroup() < threads {
            return Err(format!("{name} requires 32-lane SIMD and {threads} threads per group"));
        }
        Ok(pipeline)
    }

    pub(super) fn global_available(&self) -> bool {
        !self.global_unavailable
    }

    pub(super) fn anchor_pipelines(
        device: &metal::DeviceRef,
        rows: u32,
    ) -> Result<(ComputePipelineState, ComputePipelineState), String> {
        let tuning = PairTuning::production(false, rows);
        let library =
            Self::compile_library(device, false, pair_mode(false), tuning, false, true, TicketStaging::Anchors)?;
        Ok((
            Self::checked_pipeline(device, &library, "lookup_screen", tuning.threads)?,
            Self::checked_pipeline(device, &library, "finish_tickets", tuning.threads)?,
        ))
    }

    fn prepare_global(&mut self, device: &metal::DeviceRef, capacity: u32) -> Result<(), String> {
        let bytes = capacity as usize * GLOBAL_TICKET_BYTES;
        if let Some(global) = &mut self.global {
            if global.tickets.length() < bytes as u64 {
                global.tickets = shared_buffer(device, bytes)?;
            }
        } else {
            let mode = pair_mode(false);
            let tuning = self.tuning;
            let lib = Self::compile_library(device, false, mode, tuning, false, false, TicketStaging::Pairs)?;
            let selector = Self::checked_pipeline(device, &lib, "lookup_screen", tuning.threads)?;
            let finish = Self::checked_pipeline(device, &lib, "finish_tickets", tuning.threads)?;
            let split_selector = if self.allow_early_pair {
                let lib = Self::compile_library(device, false, mode, tuning, false, true, TicketStaging::Pairs)?;
                Some(Self::checked_pipeline(device, &lib, "lookup_screen", tuning.threads)?)
            } else {
                None
            };
            self.global =
                Some(GlobalScreen { selector, split_selector, finish, tickets: shared_buffer(device, bytes)? });
        }
        Ok(())
    }
    #[cfg(feature = "metal-bench")]
    pub(super) fn use_global_compaction(
        &mut self,
        device: &metal::DeviceRef,
        capacity: Option<u32>,
    ) -> Result<(), String> {
        if let Some(capacity) = capacity {
            if !(1..=SETTLED_SCREEN_CAP).contains(&capacity) {
                return Err("invalid global ticket capacity".into());
            }
            self.prepare_global(device, capacity)?;
        }
        self.benchmark_capacity = capacity;
        Ok(())
    }
    #[cfg(feature = "metal-bench")]
    pub(super) fn set_pair_pipeline(&mut self, p: ComputePipelineState, mode: u8, tuning: PairTuning) {
        self.allow_early_pair = false;
        self.pair = p;
        self.recovered = None;
        self.global = None;
        self.benchmark_capacity = None;
        self.mode = mode;
        self.tuning = tuning;
    }
    pub fn new(device: &Device, compact_tickets: bool, rows: u32) -> Result<Self, String> {
        let mode = pair_mode(compact_tickets);
        let tuning = PairTuning::production(compact_tickets, rows);
        let reference_tuning = PairTuning { ranks: tuning.ranks, ..Default::default() };
        Ok(Self {
            pair: Self::tuned_variant(device, false, mode, tuning)?,
            early_pair: None,
            allow_early_pair: !compact_tickets,
            recovered: None,
            compact_tickets,
            tuning,
            reference_tuning,
            general: None,
            check: Self::tuned_variant(device, true, 0, reference_tuning)?,
            parameters: shared_buffer(device, size_of::<ScreenArgs>())?,
            #[cfg(feature = "metal-bench")]
            mode,
            global: None,
            global_unavailable: false,
            #[cfg(feature = "metal-bench")]
            benchmark_capacity: None,
            prefix: None,
            counts: shared_buffer(device, 8)?,
            hits: shared_buffer(device, PROBE_CAP as usize * size_of::<u32>())?,
            records: shared_buffer(device, PROBE_CAP as usize * 36)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn scan(
        &mut self,
        queue: &CommandQueue,
        rows: &mut ModelRows,
        n: u32,
        header: &[u8; 80],
        start: u32,
        count: u32,
        bound: &[u8; 32],
        arity: u8,
        check: bool,
        recover: bool,
        path: ScreenPath,
    ) -> Result<ScreenResult<&[u32]>, String> {
        if count == 0
            || count > SETTLED_SCREEN_CAP
            || (check && count > PROBE_CAP)
            || start.checked_add(count - 1).is_none()
        {
            return Err("invalid screen range".into());
        }
        let tables = rows.combos.as_ref().ok_or("combination tables unavailable")?;
        let mut ticket_capacity = 0;
        if arity == 2 && !check && !recover && tables.args[0] == tables.args[2] {
            ticket_capacity = match path {
                ScreenPath::Productive if count >= MINING_SCREEN_CAP && !self.global_unavailable => tables
                    .global_pair_rate
                    .map_or(0, |rate| productive_ticket_capacity(count, rate, tables.global_capacity_floor)),
                #[cfg(feature = "metal-bench")]
                ScreenPath::Benchmark => self.benchmark_capacity.unwrap_or(0).min(count),
                _ => 0,
            };
        }
        if ticket_capacity != 0 && matches!(path, ScreenPath::Productive) && !tables.global_qualified {
            match self.qualify_global(queue, rows, n, header, start) {
                Ok(true) => {
                    rows.combos.as_mut().unwrap().global_qualified = true;
                    eprintln!("Metal two-pass pair scanner verified");
                }
                Ok(false) => {
                    eprintln!("using direct pair scanner for this model: two-pass probes found no qualifying hit");
                    rows.combos.as_mut().unwrap().global_pair_rate = None;
                    self.global = None;
                    ticket_capacity = 0;
                }
                Err(reason) => {
                    eprintln!("disabling two-pass pair scanner: {reason}");
                    self.global_unavailable = true;
                    self.global = None;
                    ticket_capacity = 0;
                }
            }
        }
        self.scan_batch(queue, rows, n, header, start, count, bound, arity, check, recover, path, ticket_capacity)
    }

    #[cfg(feature = "metal-bench")]
    pub(super) fn qualify_global_replay(
        &mut self,
        queue: &CommandQueue,
        rows: &mut ModelRows,
        n: u32,
        header: &[u8; 80],
        start: u32,
        count: u32,
    ) -> Result<u32, String> {
        let capacity = rows
            .combos
            .as_ref()
            .and_then(|tables| tables.global_pair_rate)
            .map_or(0, |rate| productive_ticket_capacity(count, rate, 0));
        if count < MINING_SCREEN_CAP || start.checked_add(count - 1).is_none() || capacity == 0 {
            return Err("production would use direct screening for this model and range".into());
        }
        if !self.qualify_global(queue, rows, n, header, start)? {
            return Err("two-pass qualification found no hits".into());
        }
        Ok(capacity)
    }

    fn qualify_global(
        &mut self,
        queue: &CommandQueue,
        rows: &mut ModelRows,
        n: u32,
        header: &[u8; 80],
        start: u32,
    ) -> Result<bool, String> {
        let mut bound = [0xff; 32];
        bound[31] = 0x7f;
        // Both probes are contained in the validated productive range. The second is needed only on an empty hit set.
        for probe_start in [start, start + PROBE_CAP] {
            let mut direct = self
                .scan_batch(
                    queue,
                    rows,
                    n,
                    header,
                    probe_start,
                    PROBE_CAP,
                    &bound,
                    2,
                    false,
                    false,
                    ScreenPath::Direct,
                    0,
                )?
                .into_owned();
            let mut staged = self
                .scan_batch(
                    queue,
                    rows,
                    n,
                    header,
                    probe_start,
                    PROBE_CAP,
                    &bound,
                    2,
                    false,
                    false,
                    ScreenPath::Qualification,
                    PROBE_CAP,
                )?
                .into_owned();
            direct.hits.sort_unstable();
            staged.hits.sort_unstable();
            if staged.evaluated != direct.evaluated || staged.hits != direct.hits {
                return Err(format!(
                    "two-pass parity mismatch (evaluated {} vs {}, hits {} vs {}, staged vs direct)",
                    staged.evaluated,
                    direct.evaluated,
                    staged.hits.len(),
                    direct.hits.len()
                ));
            }
            if !direct.hits.is_empty() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_batch(
        &mut self,
        queue: &CommandQueue,
        rows: &mut ModelRows,
        n: u32,
        header: &[u8; 80],
        start: u32,
        count: u32,
        bound: &[u8; 32],
        arity: u8,
        check: bool,
        recover: bool,
        path: ScreenPath,
        mut ticket_capacity: u32,
    ) -> Result<ScreenResult<&[u32]>, String> {
        let tables = rows.combos.as_mut().ok_or("combination tables unavailable")?;
        let single = rows.singles.as_ref().ok_or("single table unavailable")?;
        if recover && (check || arity != 2 || tables.support.is_none()) {
            return Err("missing exact three-row support".into());
        }
        if ticket_capacity != 0
            && let Err(reason) = self.prepare_global(queue.device(), ticket_capacity)
        {
            if !matches!(path, ScreenPath::Productive) {
                return Err(reason);
            }
            eprintln!("using direct pair scanner: {reason}");
            self.global_unavailable = true;
            self.global = None;
            ticket_capacity = 0;
        }
        let pipeline = if recover {
            match &mut self.recovered {
                Some(p) => p,
                empty @ None => empty.insert(Self::compile(
                    queue.device(),
                    false,
                    pair_mode(self.compact_tickets),
                    self.tuning,
                    true,
                    false,
                )?),
            }
        } else if check {
            &self.check
        } else if arity <= 2 && self.allow_early_pair && tables.split_diagonal {
            if self.early_pair.is_none() {
                match Self::compile(queue.device(), false, pair_mode(false), self.tuning, false, true) {
                    Ok(pipeline) => self.early_pair = Some(pipeline),
                    Err(reason) => {
                        eprintln!("using standard Kepler pair scanner: {reason}");
                        self.allow_early_pair = false;
                    }
                }
            }
            self.early_pair.as_ref().unwrap_or(&self.pair)
        } else if arity <= 2 {
            &self.pair
        } else {
            match &mut self.general {
                Some(pipeline) => pipeline,
                empty @ None => empty.insert(Self::tuned_variant(queue.device(), false, 0, self.reference_tuning)?),
            }
        };
        let tuning = if check || arity > 2 { self.reference_tuning } else { self.tuning };
        let global = self.global.as_ref().filter(|_| ticket_capacity != 0);
        let (ids, ranks) = tables.ranks.bindings(|| queue.device(), tuning.ranks)?;
        let mut inline_args = [0u32; 41];
        #[cfg(feature = "metal-bench")]
        let mode = self.mode;
        #[cfg(not(feature = "metal-bench"))]
        let mode = DEFAULT_SCREEN;
        let columns = mode & HEADER_COLUMNS != 0;
        let mapped = (columns || mode & MAPPED_ARGS != 0).then_some(&self.parameters);
        let args = if let Some(buffer) = mapped {
            // SAFETY: this zero-initialized mapping holds one aligned ScreenArgs. The last
            // dispatch completed and exclusive access to Screen covers the next submission.
            unsafe { &mut *buffer.contents().cast::<ScreenArgs>() }
        } else {
            &mut inline_args
        };
        let prefix: &[u8; 76] = header[..76].try_into().unwrap();
        if !columns || self.prefix.as_ref() != Some(prefix) {
            prepare_header(args, prefix, columns);
            if mapped.is_some() {
                self.prefix = columns.then_some(*prefix);
            }
        }
        let hit_capacity = (self.hits.length() / 4) as u32;
        args[40] = hit_capacity;
        args[11..16].copy_from_slice(&[
            start,
            n,
            if arity >= 2 { tables.args[0] } else { 0 },
            if arity >= 3 { tables.args[1] } else { 0 },
            tables.args[2],
        ]);
        args[16..24].copy_from_slice(&blake3::platform::words_from_le_bytes_32(bound));
        // SAFETY: exclusive access; the owned shared buffer holds two aligned u32 counters.
        unsafe {
            self.counts.contents().cast::<[u32; 2]>().write([0, 0]);
        }
        #[cfg(feature = "metal-bench")]
        let mut gpu_s = 0.0;
        let dispatch = autoreleasepool(|| {
            let cmd = metal_combined::checked_command(queue)?;
            let enc = metal_combined::checked_encoder(cmd)?;
            let pipeline = global.map_or(pipeline, |g| {
                if tables.split_diagonal { g.split_selector.as_ref().unwrap_or(&g.selector) } else { &g.selector }
            });
            enc.set_compute_pipeline_state(pipeline);
            if recover {
                enc.set_buffer(8, tables.support.as_deref(), 0);
            }
            if let Some(buffer) = mapped {
                enc.set_buffer(0, Some(buffer), 0);
            } else {
                enc.set_bytes(0, size_of::<ScreenArgs>() as u64, inline_args.as_ptr().cast());
            }
            for (i, buf) in [ranks, single, &tables.values, &self.counts, &self.hits, &self.records].iter().enumerate()
            {
                enc.set_buffer((i + 1) as u64, Some(buf), 0);
            }
            if !check && arity <= 2 && !matches!(tuning.ranks, RankLayout::Plain) {
                enc.set_buffer(7, Some(ids), 0);
            }
            if let Some(global) = global {
                enc.set_buffer(9, Some(&global.tickets), 0);
                enc.set_bytes(10, size_of::<u32>() as u64, (&ticket_capacity as *const u32).cast());
            }
            enc.dispatch_threads(MTLSize::new(count as u64, 1, 1), MTLSize::new(tuning.threads, 1, 1));
            enc.end_encoding();
            if let Some(global) = global {
                // The tracked buffers carry stage one's candidates and count into the second encoder.
                let finish = metal_combined::checked_encoder(cmd)?;
                finish.set_compute_pipeline_state(&global.finish);
                if let Some(buffer) = mapped {
                    finish.set_buffer(0, Some(buffer), 0);
                } else {
                    finish.set_bytes(0, size_of::<ScreenArgs>() as u64, inline_args.as_ptr().cast());
                }
                finish.set_buffer(2, Some(single), 0);
                finish.set_buffer(3, Some(&tables.values), 0);
                finish.set_buffer(4, Some(&self.counts), 0);
                finish.set_buffer(5, Some(&self.hits), 0);
                finish.set_buffer(9, Some(&global.tickets), 0);
                finish.dispatch_threads(MTLSize::new(ticket_capacity as u64, 1, 1), MTLSize::new(tuning.threads, 1, 1));
                finish.end_encoding();
            }
            cmd.commit();
            cmd.wait_until_completed();
            if cmd.status() != MTLCommandBufferStatus::Completed {
                return Err("Metal nonce screen failed".to_string());
            }
            #[cfg(feature = "metal-bench")]
            {
                // SAFETY: a completed MTLCommandBuffer exposes f64 GPU timestamps.
                #[allow(unexpected_cfgs)]
                let (begin, end): (f64, f64) = unsafe { (msg_send![cmd, GPUStartTime], msg_send![cmd, GPUEndTime]) };
                gpu_s = end - begin;
            }
            Ok(())
        });
        let counters = dispatch.and_then(|()| {
            // SAFETY: the completed command wrote these two counters. Validate them before using them as lengths.
            let [evaluated, found] = unsafe { self.counts.contents().cast::<[u32; 2]>().read() };
            if evaluated > count || found > evaluated {
                return Err("invalid GPU screen count".into());
            }
            Ok((evaluated, found))
        });
        let (evaluated, found) = match counters {
            Ok(counters) => counters,
            Err(reason) if global.is_some() && matches!(path, ScreenPath::Productive) => {
                eprintln!("retrying with direct pair scanner: {reason}");
                self.global_unavailable = true;
                self.global = None;
                return self.scan_batch(
                    queue,
                    rows,
                    n,
                    header,
                    start,
                    count,
                    bound,
                    arity,
                    check,
                    recover,
                    ScreenPath::Direct,
                    0,
                );
            }
            Err(reason) => return Err(reason),
        };
        let hit_overflow = found > hit_capacity;
        let ticket_overflow = global.is_some() && evaluated > ticket_capacity;
        if (hit_overflow || ticket_overflow) && matches!(path, ScreenPath::Qualification) {
            return Err("two-pass qualification exceeded its full-range output capacity".into());
        }
        if ticket_overflow {
            // Stage one counted every candidate. Replay directly and reserve more room next time.
            tables.global_capacity_floor = ticket_headroom(evaluated).min(count);
        }
        if hit_overflow {
            self.global = None;
            self.hits = shared_buffer(queue.device(), count as usize * size_of::<u32>())?;
        }
        if hit_overflow || ticket_overflow {
            let retry = self.scan_batch(
                queue,
                rows,
                n,
                header,
                start,
                count,
                bound,
                arity,
                check,
                recover,
                ScreenPath::Direct,
                0,
            )?;
            #[cfg(feature = "metal-bench")]
            let retry = ScreenResult { gpu_s: retry.gpu_s + gpu_s, ..retry };
            return Ok(retry);
        }
        // SAFETY: the counter fits the allocation and the command completed. The borrow
        // prevents any later scan from overwriting the mapped nonces before they are consumed.
        let hits = unsafe { std::slice::from_raw_parts(self.hits.contents().cast::<u32>(), found as usize) };
        let records = if check {
            // SAFETY: count <= PROBE_CAP and the validation pipeline wrote one record per input.
            unsafe { std::slice::from_raw_parts(self.records.contents().cast::<[u32; 9]>(), count as usize) }.to_vec()
        } else {
            Vec::new()
        };
        Ok(ScreenResult {
            evaluated,
            hits,
            records,
            #[cfg(feature = "metal-bench")]
            gpu_s,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_budget_covers_an_entire_tess_batch() {
        let count = 2 * MINING_SCREEN_CAP;
        assert_eq!(productive_ticket_capacity(count, 0.8, 0), ticket_headroom(6_710_887));
        assert_eq!(productive_ticket_capacity(count, 1.0, 0), count);
    }

    #[test]
    fn kepler_replay_floor_grows_scratch_or_selects_direct() {
        let count = SETTLED_SCREEN_CAP;
        let initial = productive_ticket_capacity(count, 0.05, 0);
        assert!(initial > count / 20);
        let observed = initial + 1;
        let floor = ticket_headroom(observed).min(count);
        assert_eq!(productive_ticket_capacity(count, 0.05, floor), floor);

        let floor = ticket_headroom(MAX_GLOBAL_TICKETS + 1).min(count);
        assert_eq!(productive_ticket_capacity(count, 0.05, floor), 0);
    }
}

#[cfg(feature = "metal-bench")]
#[path = "metal_rank_replay.rs"]
mod metal_rank_replay;
