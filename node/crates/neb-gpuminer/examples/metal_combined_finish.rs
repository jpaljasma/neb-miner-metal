//! Offline A/B replay of the two-slot Metal combined-ticket path.
#[cfg(target_os = "macos")]
mod apple {
    use std::{env, fs, hint::black_box, path::Path, time::Instant};

    use neb_gpuminer::{
        CombinedScan, Combiner, DigestBuffer, Scanner,
        metal_scanner::{MetalCombiner, MetalScanner},
    };
    use neb_pow::shares::{Arch, Model, ShareBuffers, SharedDataset, combined_ticket, load_datasets};

    const MAX: u32 = 16_384;
    const PARTIAL: u32 = 2_051;
    const DATASET_PIN: &str = "790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72";

    #[derive(Clone, Copy)]
    struct Job {
        header: [u8; 80],
        start: u32,
        count: u32,
        bound: [u8; 32],
    }

    impl Job {
        fn new(seed: u64, window: usize, count: u32) -> Self {
            let mut header = [0; 80];
            let mut h = blake3::Hasher::new();
            h.update(b"Metal combined finisher replay").update(&seed.to_le_bytes()).update(&window.to_le_bytes());
            h.finalize_xof().fill(&mut header[..76]);
            let start = u32::from_le_bytes(header[32..36].try_into().unwrap()) & 0x7fff_ffff;
            let mut bound = [0xff; 32];
            let zero_bytes = if window % 3 == 1 { 1 } else { 3 };
            bound[32 - zero_bytes..].fill(0);
            Self { header, start, count, bound }
        }

        fn key(&self, nonce: u32) -> [u8; 32] {
            let mut header = self.header;
            header[76..].copy_from_slice(&nonce.to_le_bytes());
            *blake3::hash(&header).as_bytes()
        }
    }

    fn load_model(dir: &Path, slot: usize) -> Result<Model, String> {
        let read_error = |e: std::io::Error| e.to_string();
        let bytes = fs::read(dir.join(format!("slot-{slot}.bin"))).map_err(read_error)?;
        let model = Model::from_packed(Arch::Kep1, &bytes)?;
        let pin = fs::read_to_string(dir.join(format!("slot-{slot}.hash"))).map_err(read_error)?;
        if blake3::Hash::from(model.weights_hash()).to_hex().as_str() != pin.trim() {
            return Err(format!("snapshot pin mismatch for slot {slot}"));
        }
        Ok(model)
    }

    fn scanners(datasets: &[SharedDataset], models: &[Model; 2], inputs: bool) -> Result<[MetalScanner; 2], String> {
        let mut scanners =
            [MetalScanner::for_slot(datasets[0].clone(), 0)?, MetalScanner::for_slot(datasets[1].clone(), 1)?];
        for (scanner, model) in scanners.iter_mut().zip(models) {
            scanner.set_combined_mode(true)?;
            if inputs {
                scanner.enable_screen(); // use the stock worker's exhaustive matrix selection
            }
            scanner.set_weights(model)?;
        }
        Ok(scanners)
    }

    // The archived stock build substitutes the old new(capacity) constructor here.
    fn make_combiner(gpu: bool) -> Result<MetalCombiner, String> {
        if gpu { MetalCombiner::gpu_only(MAX) } else { MetalCombiner::host_reference(MAX) }
    }

    fn scan(scanners: &mut [MetalScanner; 2], combiner: &mut MetalCombiner, job: Job) -> Result<Vec<u32>, String> {
        let [kepler, tess] = scanners;
        let mut combined = CombinedScan { scanners: vec![(0, kepler), (1, tess)], combiner };
        assert_eq!(combined.capacity(), MAX);
        combined.scan(&job.header, job.start, job.count, &job.bound)
    }

    fn ordered_hits(mut hits: Vec<u32>, job: Job) -> Vec<u32> {
        hits.sort_unstable();
        assert!(hits.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(hits.iter().all(|&nonce| u64::from(nonce) >= u64::from(job.start)
            && u64::from(nonce) < u64::from(job.start) + u64::from(job.count)));
        hits
    }

    fn result(stage: &str, arm: &str, window: usize, job: Job, repeats: usize, ns: u128, hits: &[u32]) {
        let mut fingerprint = blake3::Hasher::new();
        fingerprint
            .update(&job.header)
            .update(&job.start.to_le_bytes())
            .update(&job.count.to_le_bytes())
            .update(&job.bound);
        for nonce in hits {
            fingerprint.update(&nonce.to_le_bytes());
        }
        println!(
            "{stage},{arm},{window},{},{},{repeats},{ns},{},{}",
            job.start,
            job.count,
            hits.len(),
            fingerprint.finalize().to_hex()
        );
    }

    fn labels(inputs: bool) -> [&'static str; 2] {
        if inputs { ["stock", "prepared"] } else { ["host", "gpu"] }
    }

    fn wall(
        scanners: &mut [MetalScanner; 2],
        arms: &mut [MetalCombiner],
        seed: u64,
        count: u32,
        repeats: usize,
        gpu_first: bool,
        inputs: bool,
    ) -> Result<(), String> {
        assert!(repeats >= 2);
        let stage = if count == MAX { "wall" } else { "partial" };
        let warmup = Job::new(seed, usize::MAX, count);
        let order: Vec<_> = if arms.len() == 1 {
            vec![0]
        } else if gpu_first {
            vec![1, 0]
        } else {
            vec![0, 1]
        };
        for _ in 0..4 {
            for &arm in order.iter().rev() {
                black_box(scan(scanners, &mut arms[arm], warmup)?);
            }
        }
        let mut reference = vec![None; repeats];
        for (half, windows) in [0..repeats.div_ceil(2), repeats.div_ceil(2)..repeats].into_iter().enumerate() {
            for &arm in if half == 0 { order.clone() } else { order.iter().rev().copied().collect() }.iter() {
                for window in windows.clone() {
                    let job = Job::new(seed, window, count);
                    let t = Instant::now();
                    let hits = scan(scanners, &mut arms[arm], job)?;
                    let ns = t.elapsed().as_nanos();
                    if inputs {
                        assert!(hits.windows(2).all(|pair| pair[0] < pair[1]));
                    }
                    let hits = ordered_hits(hits, job);
                    result(stage, labels(inputs)[arm], window, job, 1, ns, &hits);
                    if let Some(other) = &reference[window] {
                        assert_eq!(*other, hits, "wall hit parity at window {window}");
                    } else {
                        reference[window] = Some(hits);
                    }
                }
            }
        }
        assert!(!reference[1].as_ref().unwrap().is_empty(), "dense target produced no hits");
        Ok(())
    }

    /// Scans with the two slot digests launched in the given order. The digests keep their slot identity, so
    /// only the GPU timeline changes; the ticket and hit list must stay identical (asserted by parity callers).
    fn scan_order(
        scanners: &mut [MetalScanner; 2],
        combiner: &mut MetalCombiner,
        job: Job,
        tess_first: bool,
    ) -> Result<Vec<u32>, String> {
        let [kepler, tess] = scanners;
        let mut combined = CombinedScan {
            scanners: if tess_first { vec![(1, tess), (0, kepler)] } else { vec![(0, kepler), (1, tess)] },
            combiner,
        };
        assert_eq!(combined.capacity(), MAX);
        combined.scan(&job.header, job.start, job.count, &job.bound)
    }

    /// A/B of the two slot launch orders at one batch size: every window is scanned once per order, the orders
    /// interleave within and across repeats (each half reverses the within-pair order), and hit parity is asserted.
    fn wall_order(
        scanners: &mut [MetalScanner; 2],
        combiner: &mut MetalCombiner,
        seed: u64,
        count: u32,
        repeats: usize,
        kepler_first: bool,
    ) -> Result<(), String> {
        assert!(repeats >= 2);
        let stage = if count == MAX { "order" } else { "order-partial" };
        // Arm 0 launches slot 0 (Kepler) first, as production does; arm 1 launches slot 1 (TESS) first.
        let order: Vec<usize> = if kepler_first { vec![0, 1] } else { vec![1, 0] };
        let warmup = Job::new(seed, usize::MAX, count);
        for _ in 0..4 {
            for &arm in order.iter().rev() {
                black_box(scan_order(scanners, combiner, warmup, arm == 1)?);
            }
        }
        let mut reference = vec![None; repeats];
        for (half, windows) in [0..repeats.div_ceil(2), repeats.div_ceil(2)..repeats].into_iter().enumerate() {
            let arms: Vec<usize> =
                if half == 0 { order.clone() } else { order.iter().rev().copied().collect() };
            for &arm in &arms {
                for window in windows.clone() {
                    let job = Job::new(seed, window, count);
                    let t = Instant::now();
                    let hits = scan_order(scanners, combiner, job, arm == 1)?;
                    let ns = t.elapsed().as_nanos();
                    let hits = ordered_hits(hits, job);
                    result(stage, ["kepler-first", "tess-first"][arm], window, job, 1, ns, &hits);
                    if let Some(other) = &reference[window] {
                        assert_eq!(*other, hits, "launch-order hit parity at window {window}");
                    } else {
                        reference[window] = Some(hits);
                    }
                }
            }
        }
        assert!(!reference[1].as_ref().unwrap().is_empty(), "dense target produced no hits");
        Ok(())
    }

    fn raw_digests(scanners: &mut [MetalScanner; 2], job: Job) -> Result<[Vec<[u8; 32]>; 2], String> {
        let mut digests = std::array::from_fn(|_| vec![[0; 32]; job.count as usize]);
        for (slot, (scanner, out)) in scanners.iter_mut().zip(digests.iter_mut()).enumerate() {
            scanner.digests(&job.header, slot, job.start, job.count, DigestBuffer::Host(out))?;
            assert!(out.windows(2).any(|w| w[0] != w[1]), "slot {slot} must produce nonconstant digests");
        }
        Ok(digests)
    }

    fn finish_once(
        combiner: &mut MetalCombiner,
        digests: &[Vec<[u8; 32]>; 2],
        job: Job,
    ) -> Result<(Vec<u32>, u128), String> {
        for (slot, out) in digests.iter().enumerate() {
            combiner.buffer(slot)?.into_host()?[..out.len()].copy_from_slice(out);
        }
        let t = Instant::now();
        let (hits, found) = combiner.run(&job.header, job.start, job.count, 2, &job.bound)?;
        let ns = t.elapsed().as_nanos();
        assert_eq!(hits.len(), found, "the finisher must return every hit");
        Ok((ordered_hits(hits, job), ns))
    }

    fn finish(
        scanners: &mut [MetalScanner; 2],
        arms: &mut [MetalCombiner],
        seed: u64,
        repeats: usize,
        gpu_first: bool,
    ) -> Result<(), String> {
        let job = Job::new(seed, 1, MAX);
        let digests = raw_digests(scanners, job)?;
        let order: Vec<_> = if arms.len() == 1 {
            vec![0]
        } else if gpu_first {
            vec![1, 0]
        } else {
            vec![0, 1]
        };
        let mut reference = None;
        for &arm in order.iter().rev() {
            let hits = finish_once(&mut arms[arm], &digests, job)?.0;
            assert!(!hits.is_empty());
            if let Some(other) = &reference {
                assert_eq!(*other, hits, "finisher warmup hit parity");
            } else {
                reference = Some(hits);
            }
        }
        let reference = reference.unwrap();
        for (half, order) in [order.clone(), order.into_iter().rev().collect()].into_iter().enumerate() {
            for arm in order {
                let mut ns = 0;
                for _ in 0..repeats {
                    let (hits, elapsed) = finish_once(&mut arms[arm], &digests, job)?;
                    ns += elapsed;
                    assert_eq!(hits, reference, "isolated finisher hit parity");
                }
                result("finish", ["host", "gpu"][arm], half, job, repeats, ns, &reference);
            }
        }
        Ok(())
    }

    fn previous(mut ticket: [u8; 32]) -> [u8; 32] {
        for byte in &mut ticket {
            let (value, borrow) = byte.overflowing_sub(1);
            *byte = value;
            if !borrow {
                return ticket;
            }
        }
        panic!("unexpected zero CPU ticket");
    }

    fn input_parity(
        scanners: &mut [MetalScanner; 2],
        arms: &mut [MetalCombiner],
        datasets: &[SharedDataset],
        models: &[Model; 2],
        seed: u64,
        job: Job,
        digests: &[Vec<[u8; 32]>; 2],
    ) -> Result<(), String> {
        for arm in arms.iter_mut() {
            for (slot, scanner) in scanners.iter_mut().enumerate() {
                scanner.digests(&job.header, slot, job.start, job.count, arm.buffer(slot)?)?;
                let actual = arm.buffer(slot)?.into_host()?;
                assert_eq!(&actual[..job.count as usize], digests[slot].as_slice(), "exhaustive slot {slot}");
            }
        }
        let mut reference = ShareBuffers::new();
        // A fresh CPU key and stock-input digests identify each changed reservation.
        for (i, original) in [job, Job::new(seed + 1, 1, PARTIAL), job].into_iter().enumerate() {
            let shifted = Job { start: job.start - (i == 2) as u32, ..original };
            let oracle = raw_digests(scanners, shifted)?;
            let target = neb_block::Target(shifted.bound);
            let expected: Vec<_> = (0..shifted.count)
                .filter_map(|offset| {
                    let index = offset as usize;
                    let nonce = shifted.start + offset;
                    target
                        .admits(&combined_ticket(&[oracle[0][index], oracle[1][index]], &shifted.key(nonce)))
                        .then_some(nonce)
                })
                .collect();
            for arm in arms.iter_mut() {
                let [a, b] = scanners;
                let mut reversed = CombinedScan { scanners: vec![(1, b), (0, a)], combiner: arm };
                assert_eq!(reversed.scan(&shifted.header, shifted.start, shifted.count, &shifted.bound)?, expected);
                assert_eq!(scan(scanners, arm, shifted)?, expected);
            }
        }
        // During lane fallback, one slot may write its CPU reference digest directly into
        // the shared destination. Both traversal orders must still use the current header key.
        for cpu_slot in 0..2 {
            for first in 0..2 {
                let mut small = Job::new(seed + 2 + (2 * cpu_slot + first) as u64, 1, 3);
                small.start = u32::MAX - 2;
                let streams: [Vec<_>; 2] = std::array::from_fn(|slot| {
                    (0..small.count)
                        .map(|i| {
                            reference.slot_digest(&models[slot], &*datasets[slot], &small.key(small.start + i), slot)
                        })
                        .collect()
                });
                small.bound = combined_ticket(&[streams[0][1], streams[1][1]], &small.key(small.start + 1));
                let target = neb_block::Target(small.bound);
                let expected: Vec<_> = (0..small.count)
                    .filter(|&i| {
                        target.admits(&combined_ticket(
                            &[streams[0][i as usize], streams[1][i as usize]],
                            &small.key(small.start + i),
                        ))
                    })
                    .map(|i| small.start + i)
                    .collect();
                for arm in arms.iter_mut() {
                    for slot in [first, 1 - first] {
                        let output = arm.buffer(slot)?;
                        if slot == cpu_slot {
                            output.into_host()?[..small.count as usize].copy_from_slice(&streams[slot]);
                        } else {
                            scanners[slot].digests(&small.header, slot, small.start, small.count, output)?;
                        }
                    }
                    assert_eq!(
                        arm.run(&small.header, small.start, small.count, 2, &small.bound)?,
                        (expected.clone(), expected.len())
                    );
                }
            }
        }
        let mut swapped = Job::new(seed + 7, 1, 3);
        swapped.start = u32::MAX - 2;
        let tickets: Vec<_> = (0..3)
            .map(|i| {
                let key = swapped.key(swapped.start + i);
                let digest0 = reference.slot_digest(&models[1], &*datasets[1], &key, 0);
                let digest1 = reference.slot_digest(&models[0], &*datasets[0], &key, 1);
                combined_ticket(&[digest0, digest1], &key)
            })
            .collect();
        swapped.bound = tickets[1];
        let wanted: Vec<_> = tickets
            .iter()
            .enumerate()
            .filter_map(|(i, t)| neb_block::Target(swapped.bound).admits(t).then_some(swapped.start + i as u32))
            .collect();
        for arm in arms.iter_mut() {
            let [kepler, tess] = scanners;
            let mut combined = CombinedScan { scanners: vec![(0, tess), (1, kepler)], combiner: arm };
            assert_eq!(combined.scan(&swapped.header, swapped.start, swapped.count, &swapped.bound)?, wanted);
        }
        Ok(())
    }

    fn parity(
        scanners: &mut [MetalScanner; 2],
        arms: &mut [MetalCombiner],
        datasets: &[SharedDataset],
        models: &[Model; 2],
        seed: u64,
        inputs: bool,
    ) -> Result<(), String> {
        let mut job = Job::new(seed, 1, PARTIAL);
        job.start = u32::MAX - job.count + 1;
        let digests = raw_digests(scanners, job)?;
        if inputs {
            input_parity(scanners, arms, datasets, models, seed, job, &digests)?;
        }
        let mut reference = ShareBuffers::new();
        for offset in [0, 1, 997, 2047, 2048, PARTIAL - 1] {
            let key = job.key(job.start + offset);
            for slot in 0..2 {
                let cpu = reference.slot_digest(&models[slot], &*datasets[slot], &key, slot);
                assert_eq!(digests[slot][offset as usize], cpu, "CPU slot digest {slot} offset {offset}");
            }
            let nonce = job.start + offset;
            let ticket = combined_ticket(&[digests[0][offset as usize], digests[1][offset as usize]], &key);
            for arm in arms.iter_mut() {
                let exact = Job { start: nonce, count: 1, bound: ticket, ..job };
                assert_eq!(scan(scanners, arm, exact)?, [nonce]);
                assert!(scan(scanners, arm, Job { bound: previous(ticket), ..exact })?.is_empty());
            }
        }
        for bound in [job.bound, [0xff; 32], [0; 32]] {
            let job = Job { bound, ..job };
            let target = neb_block::Target(bound);
            let reference: Vec<_> = (0..job.count)
                .map(|i| (i as usize, job.start + i))
                .filter(|&(i, nonce)| target.admits(&combined_ticket(&[digests[0][i], digests[1][i]], &job.key(nonce))))
                .map(|(_, nonce)| nonce)
                .collect();
            for (arm, combiner) in arms.iter_mut().enumerate() {
                let got = ordered_hits(scan(scanners, combiner, job)?, job);
                assert_eq!(got, reference, "end-to-end hit list at nonce-space edge");
                let (got, _) = finish_once(combiner, &digests, job)?;
                assert_eq!(got, reference, "isolated finisher hit list at nonce-space edge");
                result("parity", labels(inputs)[arm], 0, job, 1, 0, &reference);
            }
        }
        Ok(())
    }

    pub fn run() -> Result<(), String> {
        let args: Vec<_> = env::args().skip(1).collect();
        let [dataset, fixture, stage, order, seed, repeats] = args.as_slice() else {
            return Err(
                "usage: metal_combined_finish DATASET FIXTURE {stock,wall,wall-order,finish,parity,inputs-stock,inputs-wall,inputs-parity} {stock,ab,ba} SEED REPEATS"
                    .into(),
            );
        };
        let seed = seed.parse::<u64>().map_err(|e| e.to_string())?;
        let repeats = repeats.parse::<usize>().map_err(|e| e.to_string())?;
        let pin = blake3::Hash::from_hex(DATASET_PIN).unwrap();
        let datasets = load_datasets(Path::new(dataset), Some(pin.as_bytes()))?;
        assert_eq!(datasets.len(), 2);
        let fixture = Path::new(fixture);
        let models = [load_model(fixture, 0)?, load_model(fixture, 1)?];
        let inputs = matches!(stage.as_str(), "inputs-wall" | "inputs-parity" | "inputs-stock");
        let stage = if inputs { stage.trim_start_matches("inputs-") } else { stage.as_str() };
        let mut scanners = scanners(&datasets, &models, inputs)?;
        if inputs && scanners[0].device_name() != "Apple M1 Max" {
            return Err("combined input replay requires the qualified Apple M1 Max".into());
        }
        if stage == "wall-order" {
            let kepler_first = match order.as_str() {
                "ab" => true,
                "ba" => false,
                _ => return Err("invalid replay order".into()),
            };
            let mut combiner = make_combiner(true)?;
            println!("stage,arm,window,start,batch,repeats,wall_ns,hits,fingerprint");
            wall_order(&mut scanners, &mut combiner, seed, MAX, repeats, kepler_first)?;
            return wall_order(&mut scanners, &mut combiner, seed, PARTIAL, 2 * repeats, kepler_first);
        }
        let control = if inputs {
            #[cfg(feature = "metal-input-replay")]
            {
                MetalCombiner::gpu_only(MAX)?
            }
            #[cfg(not(feature = "metal-input-replay"))]
            {
                return Err("build with metal-input-replay to compare exhaustive inputs".into());
            }
        } else {
            make_combiner(false)?
        };
        let mut arms = vec![control];
        let gpu_first = match order.as_str() {
            "ab" | "ba" => {
                #[cfg(feature = "metal-input-replay")]
                let treatment = if inputs { MetalCombiner::prepared_inputs(MAX)? } else { make_combiner(true)? };
                #[cfg(not(feature = "metal-input-replay"))]
                let treatment = make_combiner(true)?;
                arms.push(treatment);
                order == "ba"
            }
            "stock" if stage == "stock" => false,
            _ => return Err("invalid arm order".into()),
        };
        println!("stage,arm,window,start,batch,repeats,wall_ns,hits,fingerprint");
        match stage {
            "stock" if order == "stock" => {
                parity(&mut scanners, &mut arms, &datasets, &models, seed, inputs)?;
                wall(&mut scanners, &mut arms, seed, MAX, repeats, false, inputs)?;
                wall(&mut scanners, &mut arms, seed, PARTIAL, 4, false, inputs)?;
                if inputs { Ok(()) } else { finish(&mut scanners, &mut arms, seed, 64, false) }
            }
            "wall" => {
                wall(&mut scanners, &mut arms, seed, MAX, repeats, gpu_first, inputs)?;
                wall(&mut scanners, &mut arms, seed, PARTIAL, 2 * repeats, gpu_first, inputs)
            }
            "finish" => finish(&mut scanners, &mut arms, seed, repeats, gpu_first),
            "parity" => parity(&mut scanners, &mut arms, &datasets, &models, seed, inputs),
            _ => Err("invalid replay stage".into()),
        }
    }
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    apple::run()
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("Metal requires macOS");
}
