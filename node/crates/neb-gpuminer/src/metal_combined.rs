//! Finishes the two ordered slot digests and the header key as a single 96-byte BLAKE3 ticket.
use metal::foreign_types::{ForeignType, ForeignTypeRef};
use metal::{Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLCommandBufferStatus, MTLSize};
use neb_block::Target;
use neb_pow::shares::combined_ticket;
use objc::{msg_send, rc::autoreleasepool, sel, sel_impl};
use std::ptr::NonNull;

use super::{BLAKE3_SHADER, CHUNK_START, HASH_IV, shared_buffer, valid_sorted_hits};
use crate::{BATCH, Combiner, DigestBuffer};

const SLOTS: usize = 2;
pub(super) const COMMON_SHADER: &str = include_str!("../../../../pow/gpu/combined_common.metal");
const INPUT_SHADER: &str = include_str!("../../../../pow/gpu/combined_inputs.metal");
const FINISH_SHADER: &str = include_str!("../../../../pow/gpu/combined.metal");

/// Exclusively borrowed shared Metal output, with one 32-byte digest per nonce.
pub struct MetalDigestBuffer<'a> {
    pub(super) buffer: &'a mut Buffer,
    pub(super) inputs: Option<&'a mut MetalInputs>,
}

impl<'a> MetalDigestBuffer<'a> {
    pub(crate) fn capacity(&self) -> usize {
        self.buffer.length() as usize / 32
    }

    pub(crate) fn into_host(self) -> &'a mut [[u8; 32]] {
        // SAFETY: shared_buffer checked the mapping. The exclusive borrow covers it in full,
        // and each scanner waits for its Metal writes to finish before returning.
        unsafe { std::slice::from_raw_parts_mut(self.buffer.contents().cast(), self.capacity()) }
    }
}

enum Backend {
    Pending,
    Host([Vec<[u8; 32]>; SLOTS]),
    Metal { digests: [Buffer; SLOTS], finish: Option<MetalFinish>, allow_fallback: bool },
}

#[derive(Clone, Copy)]
enum InputMode {
    Job(bool),
    Forced(bool),
}

impl InputMode {
    fn prepare(self) -> bool {
        match self {
            Self::Job(enabled) | Self::Forced(enabled) => enabled,
        }
    }
}

pub struct MetalCombiner {
    mode: InputMode,
    backend: Backend,
    capacity: u32,
    issued: [bool; SLOTS],
}

impl MetalCombiner {
    /// Use the Metal finisher when available, with the reference path as a fallback.
    pub fn new(capacity: u32) -> Result<Self, String> {
        Self::validate_capacity(capacity)?;
        Ok(Self { backend: Backend::Pending, mode: InputMode::Job(false), capacity, issued: [false; SLOTS] })
    }

    /// Force the stock CPU finisher.
    pub fn host_reference(capacity: u32) -> Result<Self, String> {
        Self::validate_capacity(capacity)?;
        Ok(Self { backend: Backend::host(capacity), mode: InputMode::Forced(false), capacity, issued: [false; SLOTS] })
    }

    /// Require the Metal finisher, with the established host-prepared inputs.
    pub fn gpu_only(capacity: u32) -> Result<Self, String> {
        Self::validate_capacity(capacity)?;
        Ok(Self {
            backend: Backend::metal(capacity, false)?,
            mode: InputMode::Forced(false),
            capacity,
            issued: [false; SLOTS],
        })
    }

    #[cfg(any(test, feature = "metal-input-replay"))]
    pub fn prepared_inputs(capacity: u32) -> Result<Self, String> {
        let mut combiner = Self::gpu_only(capacity)?;
        if !matches!(&combiner.backend, Backend::Metal { finish: Some(gpu), .. } if gpu.supports_inputs) {
            return Err("Metal combined input replay requires an Apple M1 Max".into());
        }
        combiner.mode = InputMode::Forced(true);
        Ok(combiner)
    }

    fn validate_capacity(capacity: u32) -> Result<(), String> {
        if !(1..=BATCH).contains(&capacity) {
            return Err("invalid Metal combined batch capacity".into());
        }
        Ok(())
    }
}

impl Backend {
    fn host(capacity: u32) -> Self {
        Self::Host(std::array::from_fn(|_| vec![[0; 32]; capacity as usize]))
    }

    fn metal(capacity: u32, allow_fallback: bool) -> Result<Self, String> {
        autoreleasepool(|| {
            let device = Device::system_default().ok_or("macOS did not expose a Metal device")?;
            let digest_bytes = capacity as usize * 32;
            if digest_bytes as u64 > device.max_buffer_length() {
                return Err("Metal combined batch exceeds the device buffer limit".into());
            }
            let mut digests = [shared_buffer(&device, digest_bytes)?, shared_buffer(&device, digest_bytes)?];
            let mut finish = MetalFinish::new(&device, capacity)?;
            finish.check(&mut digests, capacity)?;
            Ok(Self::Metal { digests, finish: Some(finish), allow_fallback })
        })
    }
}

impl Combiner for MetalCombiner {
    fn set_job_target(&mut self, target: &[u8; 32]) {
        if let InputMode::Job(enabled) = &mut self.mode {
            // Targets are little-endian. floor((2^256 - 1) / 65536) is 30 FF bytes and two zeros.
            *enabled = target[30] == 0 && target[31] == 0;
        }
    }
    fn capacity(&self) -> u32 {
        self.capacity
    }

    fn slots(&self) -> usize {
        SLOTS
    }

    fn has_host_fallback(&self) -> bool {
        matches!(self.backend, Backend::Metal { finish: Some(_), allow_fallback: true, .. })
    }

    fn fallback_to_host(&mut self) -> bool {
        if let Backend::Metal { finish, allow_fallback: true, .. } = &mut self.backend
            && finish.take().is_some()
        {
            eprintln!("neb-miner-metal: combined batch disagrees with the CPU reference, using the CPU finisher");
            return true;
        }
        false
    }

    fn buffer(&mut self, slot: usize) -> Result<DigestBuffer<'_>, String> {
        if slot >= SLOTS {
            return Err("unsupported Metal combined slot".into());
        }
        if matches!(self.backend, Backend::Pending) {
            self.backend = match Backend::metal(self.capacity, true) {
                Ok(backend) => {
                    eprintln!("neb-miner-metal: combined ticket finisher uses Metal");
                    backend
                }
                Err(error) => {
                    eprintln!("neb-miner-metal: combined finisher unavailable, using the CPU: {error}");
                    Backend::host(self.capacity)
                }
            };
        }
        self.issued[slot] = true;
        Ok(match &mut self.backend {
            Backend::Pending => unreachable!("the first buffer request initializes the backend"),
            Backend::Host(digests) => DigestBuffer::Host(&mut digests[slot]),
            Backend::Metal { digests, finish, allow_fallback } => {
                if let Some(gpu) = finish {
                    gpu.select_inputs(self.mode.prepare(), self.capacity, *allow_fallback)?;
                }
                let enabled = finish.is_some();
                let out = MetalDigestBuffer {
                    buffer: &mut digests[slot],
                    inputs: finish.as_mut().filter(|f| f.route == Some(true)).and_then(|f| f.inputs.as_mut()),
                };
                if enabled { DigestBuffer::Metal(out) } else { DigestBuffer::Host(out.into_host()) }
            }
        })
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
        if count == 0 {
            return Ok((Vec::new(), 0));
        }

        let hits = match &mut self.backend {
            Backend::Pending => unreachable!("fresh buffers initialize the backend"),
            Backend::Host(digests) => {
                finish_on_host(digests.each_ref().map(Vec::as_slice), header, start, count, bound)
            }
            Backend::Metal { digests, finish, allow_fallback } => {
                if let Some(gpu) = finish {
                    let checked = gpu.run(digests, header, start, count, bound).and_then(|hits| {
                        // Model probes and periodic audits scan a single nonce. Recheck the
                        // supplied digests on the CPU to distinguish a finisher failure.
                        if *allow_fallback
                            && count == 1
                            && hits != finish_on_host(mapped_digests(digests, count), header, start, count, bound)
                        {
                            return Err("Metal combined finisher disagrees with the CPU reference".into());
                        }
                        Ok(hits)
                    });
                    match checked {
                        Ok(hits) => {
                            let found = hits.len();
                            return Ok((hits, found));
                        }
                        Err(error) if *allow_fallback => {
                            eprintln!("neb-miner-metal: combined finisher failed, using the CPU: {error}");
                            // The deferred digests of this batch are still queued behind the command
                            // that failed. They must end before the CPU reads the digest buffers.
                            gpu.drain()?;
                            *finish = None;
                        }
                        Err(error) => return Err(error),
                    }
                }
                finish_on_host(mapped_digests(digests, count), header, start, count, bound)
            }
        };
        let found = hits.len();
        Ok((hits, found))
    }
}

fn mapped_digests(digests: &[Buffer; SLOTS], count: u32) -> [&[[u8; 32]]; SLOTS] {
    digests.each_ref().map(|buffer| {
        // SAFETY: these buffers are mapped and cover count digests. Any command
        // using the buffers has completed before this exclusive access.
        unsafe { std::slice::from_raw_parts(buffer.contents().cast(), count as usize) }
    })
}

fn finish_on_host(
    digests: [&[[u8; 32]]; SLOTS],
    header: &[u8; 80],
    start: u32,
    count: u32,
    bound: &[u8; 32],
) -> Vec<u32> {
    let mut header = *header;
    let mut input = [0u8; 96];
    let target = Target(*bound);
    let mut hits = Vec::new();
    for i in 0..count {
        let nonce = start + i;
        header[76..80].copy_from_slice(&nonce.to_le_bytes());
        input[..32].copy_from_slice(&digests[0][i as usize]);
        input[32..64].copy_from_slice(&digests[1][i as usize]);
        input[64..].copy_from_slice(blake3::hash(&header).as_bytes());
        if target.admits(blake3::hash(&input).as_bytes()) {
            hits.push(nonce);
        }
    }
    hits
}

#[derive(PartialEq, Eq)]
struct InputRange {
    header: [u8; 76],
    start: u32,
    count: u32,
}

impl InputRange {
    fn new(header: &[u8; 80], start: u32, count: u32) -> Self {
        Self { header: header[..76].try_into().unwrap(), start, count }
    }
}

pub(super) struct MetalInputs {
    keys: Buffer,
    // One queue with the finisher, so every command of a batch runs in submission order and one wait
    // at the finisher drains the whole batch (as the CUDA worker's chunk of launches does).
    queue: CommandQueue,
    pipeline: ComputePipelineState,
    current: Option<InputRange>,
    prepared_finish: ComputePipelineState,
    finish_threads: u64,
    announced: bool,
    // Committed input and digest commands whose status the next batch checks.
    deferred: Vec<metal::CommandBuffer>,
    pub(super) allow_fallback: bool,
}

impl MetalInputs {
    /// Completion of the commands this batch structure left unsynchronized. Called before the next
    /// batch writes shared Metal buffers: normally they finished long ago behind the finisher's wait,
    /// and a status other than completed still reaches the host-input fallback.
    fn check_deferred(&mut self) -> Result<(), String> {
        for command in self.deferred.drain(..) {
            command.wait_until_completed();
            if command.status() != MTLCommandBufferStatus::Completed {
                return Err(format!("Metal combined batch failed: {:?}", command.status()));
            }
        }
        Ok(())
    }
}

fn header_args(header: &[u8; 80], start: u32, count: u32) -> [u32; 13] {
    let mut cv = HASH_IV;
    blake3::platform::Platform::detect().compress_in_place(
        &mut cv,
        header[..64].try_into().unwrap(),
        64,
        0,
        CHUNK_START,
    );
    let mut args = [0; 13];
    args[..8].copy_from_slice(&cv);
    for (word, bytes) in args[8..11].iter_mut().zip(header[64..76].as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*bytes);
    }
    args[11] = start;
    args[12] = count;
    args
}

impl MetalInputs {
    fn new(queue: &CommandQueue, capacity: u32, allow_fallback: bool) -> Result<Self, String> {
        let device = queue.device();
        let source = ["#define PREPARED_KEYS 1\n", BLAKE3_SHADER, COMMON_SHADER, FINISH_SHADER, INPUT_SHADER].concat();
        let library = device.new_library_with_source(&source, &CompileOptions::new())?;
        let finish = library.get_function("finish_combined", None)?;
        let prepared_finish = device.new_compute_pipeline_state_with_function(&finish)?;
        let finish_threads = finish_width(&prepared_finish)?;
        let function = library.get_function("combined_indices", None)?;
        let pipeline = device.new_compute_pipeline_state_with_function(&function)?;
        if pipeline.thread_execution_width() == 0
            || pipeline.max_total_threads_per_threadgroup() < pipeline.thread_execution_width()
        {
            return Err("Metal combined input kernel cannot dispatch a SIMD group".into());
        }
        Ok(Self {
            keys: shared_buffer(device, capacity as usize * 32)?,
            queue: queue.clone(),
            pipeline,
            current: None,
            prepared_finish,
            finish_threads,
            announced: false,
            deferred: Vec::new(),
            allow_fallback,
        })
    }
    pub(super) fn digest(
        &mut self,
        scanner: &super::MetalScanner,
        header: &[u8; 80],
        slot: usize,
        start: u32,
        count: u32,
        output: &Buffer,
    ) -> Result<(), String> {
        // A deferred command of the previous batch may still read the buffers written here.
        self.check_deferred()?;
        let model = scanner.rows.as_ref().ok_or("upload a model before scanning")?;
        let live = if scanner.host_mask & 8 != 0 {
            // The incumbent CPU path already retains its live row flags. Map them once on the
            // first qualifying job, so an easier job pays no optional bitmap setup costs.
            let cached = model.combined_live.get_or_init(|| {
                let buffer = shared_buffer(&scanner.device, model.live.len()).ok()?;
                // SAFETY: one exclusively writable mapped byte for every row, before GPU use.
                let dst = unsafe { std::slice::from_raw_parts_mut(buffer.contents().cast::<u8>(), model.live.len()) };
                for (dst, &live) in dst.iter_mut().zip(&model.live) {
                    *dst = u8::from(live);
                }
                Some(buffer)
            });
            Some(cached.as_ref().ok_or("missing Metal live row bitmap for compact digest inputs")?)
        } else {
            None
        };
        let job = InputRange::new(header, start, count);
        let mut args = [0u32; 17];
        args[..13].copy_from_slice(&header_args(header, start, count));
        args[13] = scanner.dataset.n();
        args[14] = slot as u32;
        args[15] = u32::from(self.current.as_ref() == Some(&job));
        args[16] = u32::from(live.is_some());
        self.current = None;
        let command = autoreleasepool(|| -> Result<metal::CommandBuffer, String> {
            let cmd = checked_command(&self.queue)?;
            let prepare = checked_encoder(cmd)?;
            prepare.set_compute_pipeline_state(&self.pipeline);
            prepare.set_bytes(0, size_of_val(&args) as u64, args.as_ptr().cast());
            prepare.set_buffer(1, Some(&self.keys), 0);
            prepare.set_buffer(2, Some(live.unwrap_or(&model.buffer)), 0);
            prepare.set_buffer(3, Some(&scanner.indices), 0);
            let width = self.pipeline.thread_execution_width();
            prepare.dispatch_thread_groups(
                MTLSize::new(u64::from(count).div_ceil(width), 1, 1),
                MTLSize::new(width, 1, 1),
            );
            prepare.end_encoding();
            let digest = checked_encoder(cmd)?;
            digest.set_compute_pipeline_state(&scanner.pipeline);
            digest.set_buffer(0, Some(&model.buffer), 0);
            digest.set_buffer(1, Some(&scanner.indices), 0);
            digest.set_buffer(2, Some(output), 0);
            digest.dispatch_thread_groups(MTLSize::new(u64::from(count), 1, 1), MTLSize::new(scanner.width, 1, 1));
            digest.end_encoding();
            cmd.commit();
            // No wait here: the other slot's work and the ticket finisher follow on this queue, and
            // the finisher's one wait covers the batch. `check_deferred` reports the status next time.
            Ok(cmd.to_owned())
        })?;
        self.deferred.push(command);
        self.current = Some(job);
        if !self.announced {
            eprintln!("neb-miner-metal: combined digest inputs use Metal");
            self.announced = true;
        }
        Ok(())
    }
}

// Metal owns these autoreleased objects through the enclosing pool. A nil return
// must be detected before constructing the non-null metal-rs reference.
#[allow(unexpected_cfgs)]
pub(super) fn checked_command(queue: &CommandQueue) -> Result<&metal::CommandBufferRef, String> {
    // SAFETY: commandBuffer returns an autoreleased MTLCommandBuffer or nil.
    let raw: *mut metal::MTLCommandBuffer = unsafe { msg_send![&**queue, commandBuffer] };
    let ptr = NonNull::new(raw).ok_or("Metal could not create the command buffer")?;
    // SAFETY: callers use this reference only inside their autorelease pool.
    Ok(unsafe { metal::CommandBufferRef::from_ptr(ptr.as_ptr()) })
}

#[allow(unexpected_cfgs)]
pub(super) fn checked_encoder(command: &metal::CommandBufferRef) -> Result<&metal::ComputeCommandEncoderRef, String> {
    // SAFETY: computeCommandEncoder returns an autoreleased encoder or nil.
    let raw: *mut metal::MTLComputeCommandEncoder = unsafe { msg_send![command, computeCommandEncoder] };
    let ptr = NonNull::new(raw).ok_or("Metal could not create the compute encoder")?;
    // SAFETY: callers use this reference only inside their autorelease pool.
    Ok(unsafe { metal::ComputeCommandEncoderRef::from_ptr(ptr.as_ptr()) })
}

struct MetalFinish {
    supports_inputs: bool,
    route: Option<bool>,
    inputs: Option<MetalInputs>,
    queue: CommandQueue,
    pipeline: ComputePipelineState,
    threads: u64,
    hit_count: Buffer,
    hits: Buffer,
}

fn finish_width(pipeline: &ComputePipelineState) -> Result<u64, String> {
    let simd_width = pipeline.thread_execution_width();
    let max_threads = pipeline.max_total_threads_per_threadgroup();
    if simd_width == 0 || max_threads < simd_width {
        return Err("the Metal combined finisher cannot dispatch a SIMD group".into());
    }
    Ok((max_threads / simd_width).min(4) * simd_width)
}

impl MetalFinish {
    #[allow(unexpected_cfgs)] // objc 0.2's selector macro tests the legacy cargo-clippy cfg
    fn new(device: &metal::DeviceRef, capacity: u32) -> Result<Self, String> {
        let source = [BLAKE3_SHADER, COMMON_SHADER, FINISH_SHADER].concat();
        let library = device.new_library_with_source(&source, &CompileOptions::new())?;
        let function = library.get_function("finish_combined", None)?;
        let pipeline = device.new_compute_pipeline_state_with_function(&function)?;
        let threads = finish_width(&pipeline)?;
        // SAFETY: newCommandQueue returns a retained MTLCommandQueue or nil. Check
        // nil before transferring ownership to the non-null metal-rs wrapper.
        let raw_queue: *mut metal::MTLCommandQueue = unsafe { msg_send![device, newCommandQueue] };
        let queue = NonNull::new(raw_queue).ok_or("Metal could not create the combined command queue")?;
        // SAFETY: queue is a non-null retained MTLCommandQueue from newCommandQueue.
        let queue = unsafe { CommandQueue::from_ptr(queue.as_ptr()) };
        let hit_count = shared_buffer(device, size_of::<u32>())?;
        let hits = shared_buffer(device, capacity as usize * size_of::<u32>())?;
        Ok(Self {
            inputs: None,
            route: None,
            supports_inputs: super::is_m1_max(device),
            queue,
            pipeline,
            threads,
            hit_count,
            hits,
        })
    }

    fn select_inputs(&mut self, requested: bool, capacity: u32, allow_fallback: bool) -> Result<(), String> {
        let enabled = requested && self.supports_inputs;
        if self.route == Some(enabled) {
            return Ok(());
        }
        if enabled && self.inputs.is_none() {
            let queue = self.queue.clone();
            match autoreleasepool(|| MetalInputs::new(&queue, capacity, allow_fallback)) {
                Ok(inputs) => self.inputs = Some(inputs),
                Err(error) if allow_fallback => {
                    eprintln!("Metal combined input setup failed, using host inputs: {error}")
                }
                Err(error) => return Err(error),
            }
        }
        if let Some(inputs) = self.inputs.as_mut() {
            inputs.current = None;
            inputs.announced = false;
        }
        if !enabled && allow_fallback && self.supports_inputs {
            eprintln!("neb-miner-metal: combined digest inputs use host (job share target)");
        }
        self.route = Some(enabled);
        Ok(())
    }

    fn check(&mut self, digests: &mut [Buffer; SLOTS], capacity: u32) -> Result<(), String> {
        let count = capacity.min(3);
        let start = u32::MAX - (count - 1);
        let header = [0x9d; 80];
        let samples: [[[u8; 32]; 3]; SLOTS] = std::array::from_fn(|slot| {
            std::array::from_fn(|i| std::array::from_fn(|byte| (slot * 37 + i * 61 + byte * 11) as u8))
        });
        for (buffer, sample) in digests.iter_mut().zip(&samples) {
            MetalDigestBuffer { buffer, inputs: None }.into_host()[..count as usize]
                .copy_from_slice(&sample[..count as usize]);
        }
        let mut nonce_header = header;
        nonce_header[76..80].copy_from_slice(&u32::MAX.to_le_bytes());
        let exact =
            combined_ticket(&samples.map(|slot| slot[count as usize - 1]), blake3::hash(&nonce_header).as_bytes());
        for bound in [[0xff; 32], exact].into_iter().chain(crate::minus_one(&exact)) {
            let want = finish_on_host(samples.each_ref().map(|slot| slot.as_slice()), &header, start, count, &bound);
            if self.run(digests, &header, start, count, &bound)? != want {
                return Err("Metal combined finisher disagrees with the CPU reference".into());
            }
        }
        Ok(())
    }

    /// One empty submission on this queue, so every command submitted before it has reached a terminal
    /// state. The batch already waits at `dispatch`; this only covers a submission that never waited.
    fn drain(&self) -> Result<(), String> {
        autoreleasepool(|| {
            let command = checked_command(&self.queue)?;
            command.commit();
            command.wait_until_completed();
            let status = command.status();
            if status != MTLCommandBufferStatus::Completed {
                return Err(format!("Metal combined queue failed: {status:?}"));
            }
            Ok(())
        })
    }

    fn run(
        &mut self,
        digests: &[Buffer; SLOTS],
        header: &[u8; 80],
        start: u32,
        count: u32,
        bound: &[u8; 32],
    ) -> Result<Vec<u32>, String> {
        let mut args = [0u32; 21];
        args[..13].copy_from_slice(&header_args(header, start, count));
        args[13..21].copy_from_slice(&blake3::platform::words_from_le_bytes_32(bound));
        let keys = self.inputs.as_ref().filter(|p| p.current.as_ref() == Some(&InputRange::new(header, start, count)));
        let result = self.dispatch(digests, &args, keys);
        if let Err(error) = &result
            && keys.is_some_and(|inputs| inputs.allow_fallback)
        {
            eprintln!(
                "neb-miner-metal: combined prepared-key finisher failed, retrying with the stock Metal finisher: {error}"
            );
            self.inputs = None;
            return self.dispatch(digests, &args, None);
        }
        result
    }

    fn dispatch(
        &self,
        digests: &[Buffer; SLOTS],
        args: &[u32; 21],
        keys: Option<&MetalInputs>,
    ) -> Result<Vec<u32>, String> {
        let (start, count) = (args[11], args[12]);
        let (pipeline, threads) =
            keys.map_or((&self.pipeline, self.threads), |input| (&input.prepared_finish, input.finish_threads));
        // SAFETY: this shared buffer holds one aligned u32. Each run finishes before the next.
        unsafe { self.hit_count.contents().cast::<u32>().write(0) };

        autoreleasepool(|| {
            let command = checked_command(&self.queue)?;
            let encoder = checked_encoder(command)?;
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_bytes(0, size_of_val(args) as u64, args.as_ptr().cast());
            encoder.set_buffer(1, Some(&digests[0]), 0);
            encoder.set_buffer(2, Some(&digests[1]), 0);
            encoder.set_buffer(3, Some(&self.hit_count), 0);
            encoder.set_buffer(4, Some(&self.hits), 0);
            if let Some(keys) = keys {
                encoder.set_buffer(5, Some(&keys.keys), 0);
            }
            encoder.dispatch_thread_groups(
                MTLSize::new(u64::from(count).div_ceil(threads), 1, 1),
                MTLSize::new(threads, 1, 1),
            );
            encoder.end_encoding();
            command.commit();
            command.wait_until_completed();
            let status = command.status();
            if status != MTLCommandBufferStatus::Completed {
                return Err(format!("Metal combined dispatch failed: {status:?}"));
            }

            // SAFETY: the completed command wrote one aligned u32 to the shared counter.
            let found = unsafe { self.hit_count.contents().cast::<u32>().read() };
            if found > count {
                return Err(format!("the Metal combined finisher reported {found} hits for {count} nonces"));
            }
            // SAFETY: the completed command wrote found aligned u32s. At most one hit per
            // thread can pass the bound, and the buffer has space for every nonce.
            let mut hits = unsafe { std::slice::from_raw_parts(self.hits.contents().cast(), found as usize) }.to_vec();
            hits.sort_unstable();
            if !valid_sorted_hits(&hits, start, count) {
                return Err("Metal combined finisher returned invalid nonces".into());
            }
            Ok(hits)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_target_selects_at_the_full_little_endian_boundary() {
        let mut control = MetalCombiner::new(3).unwrap();
        let mut boundary = [0xff; 32];
        boundary[30..].fill(0);
        let lower = crate::minus_one(&boundary).unwrap();
        let mut higher = [0; 32];
        higher[30] = 1;
        for (target, gpu) in [
            ([0xff; 32], false),
            (higher, false),
            (boundary, true),
            (lower, true),
            ([0; 32], true),
            ([0xff; 32], false),
            (boundary, true),
        ] {
            control.set_job_target(&target);
            assert_eq!(control.mode.prepare(), gpu);
        }
    }

    #[test]
    #[ignore = "requires an M1 Max Metal device"]
    fn prepared_finish_failure_retries_same_digests_on_stock_metal() {
        let header = [0x74; 80];
        let nonce = u32::from_le_bytes(header[76..].try_into().unwrap());
        let samples = [[0x45; 32], [0x62; 32]];
        let bound = combined_ticket(&samples, blake3::hash(&header).as_bytes());
        let mut automatic = MetalCombiner::new(1).unwrap();
        automatic.set_job_target(&[0; 32]);

        for (mut combiner, retry) in [(automatic, true), (MetalCombiner::prepared_inputs(1).unwrap(), false)] {
            for (slot, sample) in samples.iter().enumerate() {
                combiner.buffer(slot).unwrap().into_host().unwrap()[0] = *sample;
            }
            let Backend::Metal { finish: Some(gpu), .. } = &mut combiner.backend else {
                panic!("Metal finisher required");
            };
            let inputs = gpu.inputs.as_mut().expect("prepared finisher required");
            inputs.current = Some(InputRange::new(&header, nonce, 1));
            inputs.prepared_finish = autoreleasepool(|| {
                let device = gpu.queue.device();
                let source = r#"
                    #include <metal_stdlib>
                    using namespace metal;
                    kernel void invalid_count(device uint &hits [[buffer(3)]],
                                              uint i [[thread_position_in_grid]]) {
                        if (i == 0u) hits = 2u;
                    }
                "#;
                let library = device.new_library_with_source(source, &CompileOptions::new()).unwrap();
                let function = library.get_function("invalid_count", None).unwrap();
                device.new_compute_pipeline_state_with_function(&function).unwrap()
            });

            let result = combiner.run(&header, nonce, 1, 2, &bound);
            if retry {
                assert_eq!(result.unwrap(), (vec![nonce], 1));
                assert!(matches!(&combiner.backend, Backend::Metal { finish: Some(gpu), .. } if gpu.inputs.is_none()));
            } else {
                assert!(result.unwrap_err().contains("reported 2 hits for 1 nonces"));
            }
        }
    }

    #[test]
    #[ignore = "requires an M1 Max Metal device"]
    fn unchanged_model_switches_inputs_and_keeps_audit_on_job_route() {
        use super::super::MetalScanner;
        use crate::Scanner;
        use neb_pow::shares::{Arch, Model, ShareBuffers, SyntheticDataset2};
        use std::sync::Arc;
        let arch = Arch::Kep1;
        let dataset = Arc::new(SyntheticDataset2::new(arch));
        let model = Model::from_parts(arch, &vec![0; arch.weights()], &vec![0; arch.weights()]).unwrap();
        let mut scanner = MetalScanner::for_slot(dataset.clone(), 0).unwrap();
        scanner.set_combined_mode(true).unwrap();
        scanner.set_weights(&model).unwrap();
        let header = [0x9a; 80];
        let nonce = u32::from_le_bytes(header[76..].try_into().unwrap());
        let key = *blake3::hash(&header).as_bytes();
        let mut cpu = ShareBuffers::new();
        let digests = std::array::from_fn::<_, 2, _>(|slot| cpu.slot_digest(&model, &*dataset, &key, slot));
        let exact = combined_ticket(&digests, &key);
        let mut combiner = MetalCombiner::new(3).unwrap();
        for (target, sparse) in [([0xff; 32], false), ([0; 32], true), ([0xff; 32], false), ([0; 32], true)] {
            combiner.set_job_target(&target);
            for probe in [exact, crate::minus_one(&exact).unwrap()] {
                for slot in 0..2 {
                    let output = combiner.buffer(slot).unwrap();
                    assert!(matches!(&output,DigestBuffer::Metal(out) if out.inputs.is_some()==sparse));
                    scanner.digests(&header, slot, nonce, 1, output).unwrap();
                }
                let expected = if exact == probe { vec![nonce] } else { Vec::new() };
                assert_eq!(combiner.run(&header, nonce, 1, 2, &probe).unwrap().0, expected);
            }
            if !sparse && scanner.rows.as_ref().unwrap().combined_live.get().is_none() {
                assert!(matches!(&combiner.backend,Backend::Metal{finish:Some(f),..} if f.inputs.is_none()));
            }
        }
    }
}
