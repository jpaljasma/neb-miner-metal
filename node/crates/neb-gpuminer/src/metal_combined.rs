//! Finishes the two ordered slot digests and the header key as a single 96-byte BLAKE3 ticket.
use metal::foreign_types::{ForeignType, ForeignTypeRef};
use metal::{Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLCommandBufferStatus, MTLSize};
use neb_block::Target;
use neb_pow::shares::combined_ticket;
use objc::{msg_send, rc::autoreleasepool, sel, sel_impl};
use std::ptr::NonNull;

use super::{BLAKE3_SHADER, CHUNK_START, HASH_IV, shared_buffer};
use crate::{BATCH, Combiner, DigestBuffer};

const SLOTS: usize = 2;
const FINISH_SHADER: &str = include_str!("../../../../pow/gpu/combined.metal");

/// Exclusively borrowed shared Metal output, with one 32-byte digest per nonce.
pub struct MetalDigestBuffer<'a> {
    pub(super) buffer: &'a mut Buffer,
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

pub struct MetalCombiner {
    backend: Backend,
    capacity: u32,
    issued: [bool; SLOTS],
}

impl MetalCombiner {
    /// Use the Metal finisher when available, with the reference path as a fallback.
    pub fn new(capacity: u32) -> Result<Self, String> {
        Self::validate_capacity(capacity)?;
        Ok(Self { backend: Backend::Pending, capacity, issued: [false; SLOTS] })
    }

    /// Force the stock CPU finisher.
    pub fn host_reference(capacity: u32) -> Result<Self, String> {
        Self::validate_capacity(capacity)?;
        Ok(Self { backend: Backend::host(capacity), capacity, issued: [false; SLOTS] })
    }

    /// Require the Metal finisher and report any initialization or dispatch error.
    pub fn gpu_only(capacity: u32) -> Result<Self, String> {
        Self::validate_capacity(capacity)?;
        Ok(Self { backend: Backend::metal(capacity, false)?, capacity, issued: [false; SLOTS] })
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
            Backend::Metal { digests, finish, .. } => {
                let out = MetalDigestBuffer { buffer: &mut digests[slot] };
                if finish.is_some() { DigestBuffer::Metal(out) } else { DigestBuffer::Host(out.into_host()) }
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

struct MetalFinish {
    queue: CommandQueue,
    pipeline: ComputePipelineState,
    threads: u64,
    hit_count: Buffer,
    hits: Buffer,
}

impl MetalFinish {
    #[allow(unexpected_cfgs)] // objc 0.2's selector macro tests the legacy cargo-clippy cfg
    fn new(device: &metal::DeviceRef, capacity: u32) -> Result<Self, String> {
        let source = [BLAKE3_SHADER, FINISH_SHADER].concat();
        let library = device.new_library_with_source(&source, &CompileOptions::new())?;
        let function = library.get_function("finish_combined", None)?;
        let pipeline = device.new_compute_pipeline_state_with_function(&function)?;
        let simd_width = pipeline.thread_execution_width();
        let max_threads = pipeline.max_total_threads_per_threadgroup();
        if simd_width == 0 || max_threads < simd_width {
            return Err("the Metal combined finisher cannot dispatch a SIMD group".into());
        }
        let threads = (max_threads / simd_width).min(4) * simd_width;
        // SAFETY: newCommandQueue returns a retained MTLCommandQueue or nil. Check
        // nil before transferring ownership to the non-null metal-rs wrapper.
        let raw_queue: *mut metal::MTLCommandQueue = unsafe { msg_send![device, newCommandQueue] };
        let queue = NonNull::new(raw_queue).ok_or("Metal could not create the combined command queue")?;
        // SAFETY: queue is a non-null retained MTLCommandQueue from newCommandQueue.
        let queue = unsafe { CommandQueue::from_ptr(queue.as_ptr()) };
        Ok(Self {
            queue,
            pipeline,
            threads,
            hit_count: shared_buffer(device, size_of::<u32>())?,
            hits: shared_buffer(device, capacity as usize * size_of::<u32>())?,
        })
    }

    fn check(&mut self, digests: &mut [Buffer; SLOTS], capacity: u32) -> Result<(), String> {
        let count = capacity.min(3);
        let start = u32::MAX - (count - 1);
        let header = [0x9d; 80];
        let samples: [[[u8; 32]; 3]; SLOTS] = std::array::from_fn(|slot| {
            std::array::from_fn(|i| std::array::from_fn(|byte| (slot * 37 + i * 61 + byte * 11) as u8))
        });
        for (buffer, sample) in digests.iter_mut().zip(&samples) {
            MetalDigestBuffer { buffer }.into_host()[..count as usize].copy_from_slice(&sample[..count as usize]);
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

    #[allow(unexpected_cfgs)] // objc 0.2's selector macro tests the legacy cargo-clippy cfg
    fn run(
        &mut self,
        digests: &[Buffer; SLOTS],
        header: &[u8; 80],
        start: u32,
        count: u32,
        bound: &[u8; 32],
    ) -> Result<Vec<u32>, String> {
        let mut cv = HASH_IV;
        blake3::platform::Platform::detect().compress_in_place(
            &mut cv,
            header[..64].try_into().unwrap(),
            64,
            0,
            CHUNK_START,
        );
        let mut args = [0u32; 21];
        args[..8].copy_from_slice(&cv);
        for (word, bytes) in args[8..11].iter_mut().zip(header[64..76].as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*bytes);
        }
        args[11] = start;
        args[12] = count;
        args[13..].copy_from_slice(&blake3::platform::words_from_le_bytes_32(bound));
        // SAFETY: this shared buffer holds one aligned u32. Each run finishes before the next.
        unsafe { self.hit_count.contents().cast::<u32>().write(0) };

        autoreleasepool(|| {
            // SAFETY: Metal returns autoreleased objects or nil. This pool owns
            // their lifetime and we check each result before making references.
            let raw_command: *mut metal::MTLCommandBuffer = unsafe { msg_send![&*self.queue, commandBuffer] };
            let command = NonNull::new(raw_command).ok_or("Metal could not create the combined command buffer")?;
            // SAFETY: the non-null MTLCommandBuffer lives through this autorelease pool.
            let command = unsafe { metal::CommandBufferRef::from_ptr(command.as_ptr()) };
            // SAFETY: this selector returns an autoreleased MTLComputeCommandEncoder or nil.
            let raw_encoder: *mut metal::MTLComputeCommandEncoder =
                unsafe { msg_send![command, computeCommandEncoder] };
            let encoder = NonNull::new(raw_encoder).ok_or("Metal could not create the combined compute encoder")?;
            // SAFETY: the non-null MTLComputeCommandEncoder lives through this autorelease pool.
            let encoder = unsafe { metal::ComputeCommandEncoderRef::from_ptr(encoder.as_ptr()) };
            encoder.set_compute_pipeline_state(&self.pipeline);
            encoder.set_bytes(0, size_of_val(&args) as u64, args.as_ptr().cast());
            encoder.set_buffer(1, Some(&digests[0]), 0);
            encoder.set_buffer(2, Some(&digests[1]), 0);
            encoder.set_buffer(3, Some(&self.hit_count), 0);
            encoder.set_buffer(4, Some(&self.hits), 0);
            encoder.dispatch_thread_groups(
                MTLSize::new(u64::from(count).div_ceil(self.threads), 1, 1),
                MTLSize::new(self.threads, 1, 1),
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
            if hits.first().is_some_and(|&nonce| nonce < start)
                || hits.last().is_some_and(|&nonce| nonce - start >= count)
                || hits.windows(2).any(|pair| pair[0] == pair[1])
            {
                return Err("Metal combined finisher returned invalid nonces".into());
            }
            Ok(hits)
        })
    }
}
