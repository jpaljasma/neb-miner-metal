//! Local replay for preparing the exact combination IDs and rank buffer.
use super::*;
use std::hint::black_box;
use std::time::Instant;

struct Baseline {
    ids: Buffer,
    host: Vec<u32>,
    ranks: Buffer,
}

fn baseline(device: &metal::DeviceRef, live: &[bool], count: usize, layout: RankLayout) -> Result<Baseline, String> {
    let ids = shared_buffer(device, count.max(1) * size_of::<u32>())?;
    // SAFETY: this unpublished mapping has space for every live row.
    let out = unsafe { std::slice::from_raw_parts_mut(ids.contents().cast::<u32>(), count) };
    let mut host = vec![u32::MAX; live.len()];
    let live_samples = live.iter().enumerate().filter_map(|(sample, &live)| live.then_some(sample));
    for (r, sample) in live_samples.enumerate() {
        out[r] = sample as u32;
        host[sample] = r as u32;
    }
    let ranks = legacy_rank_buffer(device, &host, layout)?;
    Ok(Baseline { ids, host, ranks })
}

fn legacy_rank_buffer(device: &metal::DeviceRef, host: &[u32], layout: RankLayout) -> Result<Buffer, String> {
    fn fill<T: Copy + TryFrom<u32>>(device: &metal::DeviceRef, ranks: &[u32], tag: u32) -> Result<Buffer, String> {
        let storage = shared_buffer(device, size_of::<T>() * ranks.len())?;
        // SAFETY: this fresh Metal allocation holds ranks.len() aligned entries.
        let out = unsafe {
            std::slice::from_raw_parts_mut(storage.contents().cast::<std::mem::MaybeUninit<T>>(), ranks.len())
        };
        for (&rank, entry) in ranks.iter().zip(out) {
            if rank != u32::MAX {
                if rank >= tag / 2 {
                    return Err("rank sum exceeds the packed lookup domain".into());
                }
                entry.write(T::try_from(tag | rank).map_err(|_| "tagged rank overflow")?);
            }
        }
        Ok(storage)
    }
    match layout {
        RankLayout::Tagged32 => fill::<u32>(device, host, 1 << 27),
        RankLayout::Tagged16 => fill::<u16>(device, host, 1 << 15),
        RankLayout::Plain => {
            let storage = shared_buffer(device, std::mem::size_of_val(host))?;
            // SAFETY: the new shared mapping matches the host buffer extent.
            unsafe { std::ptr::copy_nonoverlapping(host.as_ptr(), storage.contents().cast(), host.len()) };
            Ok(storage)
        }
    }
}

fn bytes(buf: &Buffer) -> &[u8] {
    // SAFETY: replay buffers have been initialized and will only be read.
    unsafe { std::slice::from_raw_parts(buf.contents().cast(), buf.length() as usize) }
}

fn parity(
    device: &metal::DeviceRef,
    baseline: &Baseline,
    direct: &mut ComboRanks,
    layout: RankLayout,
) -> Result<(), String> {
    let (ids, ranks) = direct.bindings(|| device, layout)?;
    if bytes(&baseline.ids) != bytes(ids) || bytes(&baseline.ranks) != bytes(ranks) {
        return Err("raw rank or ID encoding changed".into());
    }
    let view = direct.view();
    if baseline.host.iter().enumerate().any(|(sample, &rank)| view.get(sample) != rank) {
        return Err("decoded host rank changed".into());
    }
    Ok(())
}

impl MetalScanner {
    pub fn replay_rank_prep(live: &[bool], slot: usize, blocks: usize, phase: usize) -> Result<(), String> {
        let device = Device::system_default().ok_or("macOS did not expose a Metal device")?;
        let layout = PairTuning::production(slot == 1, live.len() as u32).ranks;
        let count = live.iter().filter(|&&live| live).count();
        let mut direct = ComboRanks::prepare(&device, live, count, layout, None)?;
        for variant in [RankLayout::Plain, RankLayout::Tagged16, RankLayout::Tagged32] {
            let expected = baseline(&device, live, count, variant)?;
            parity(&device, &expected, &mut direct, variant)?;
            let mut from_variant = ComboRanks::prepare(&device, live, count, variant, None)?;
            parity(&device, &expected, &mut from_variant, variant)?;
        }
        for live in [vec![false; 13], vec![true; 16_384]] {
            let count = live.iter().filter(|&&v| v).count();
            let mut from16 = ComboRanks::prepare(&device, &live, count, RankLayout::Tagged16, None)?;
            parity(
                &device,
                &baseline(&device, &live, count, RankLayout::Tagged16)?,
                &mut from16,
                RankLayout::Tagged16,
            )?;
            for variant in [RankLayout::Plain, RankLayout::Tagged32] {
                parity(&device, &baseline(&device, &live, count, variant)?, &mut from16, variant)?;
            }
        }
        let overflow = vec![true; 16_385];
        if ComboRanks::prepare(&device, &overflow, overflow.len(), RankLayout::Tagged16, None).is_ok() {
            return Err("tagged16 accepted a rank that can carry".into());
        }
        for block in 0..blocks + 12 {
            autoreleasepool(|| {
                let mut legacy = None;
                let mut direct = None;
                let first = (block + phase) % 2;
                let mut stats = [(0, 0); 2];
                for arm in [first, 1 - first] {
                    let live = black_box(live);
                    let t = Instant::now();
                    let count = live.iter().filter(|&&live| live).count();
                    let (elapsed, retained) = if arm == 0 {
                        let base = baseline(&device, live, count, layout)?;
                        let elapsed = t.elapsed().as_nanos();
                        let retained = base.ids.length() + base.ranks.length() + (base.host.capacity() * 4) as u64;
                        legacy = Some(base);
                        (elapsed, retained)
                    } else {
                        let mut candidate = ComboRanks::prepare(&device, live, count, layout, None)?;
                        let elapsed = t.elapsed().as_nanos();
                        let (ids, ranks) = candidate.bindings(|| &device, layout)?;
                        let retained = ids.length() + ranks.length();
                        direct = Some(candidate);
                        (elapsed, retained)
                    };
                    stats[arm] = (elapsed, retained);
                }
                parity(&device, &legacy.unwrap(), &mut direct.unwrap(), layout)?;
                if block >= 12 {
                    for arm in [first, 1 - first] {
                        let (elapsed, retained) = stats[arm];
                        println!("{slot},{},{first},{arm},{count},{elapsed},{retained}", block - 12);
                    }
                }
                Ok::<_, String>(())
            })?;
        }
        Ok(())
    }
}
