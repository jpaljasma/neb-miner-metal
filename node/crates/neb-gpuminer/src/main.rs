//! `neb-miner-gpu --node HOST:PORT (--dataset FILE | --synthetic) [--devices LIST] [--gpu-kernel k0|k1|k2|table] [--plain] [--stats FILE]`
//! and `neb-miner-gpu --selftest [--gpu-kernel k0|k1|k2|table] [--dataset FILE | --synthetic]`
//!
//! GPU miner of the work service (spec/node.md section 7.1). `--devices` is a comma-separated list of CUDA device
//! indexes (default: all). Shows the dashboard in a terminal; with `--plain`, or when the output is not a terminal,
//! prints a status line every 5 s. `--stats FILE` rewrites a JSON file with the rate of each device every 2 s (the HiveOS
//! package reads it). The dataset must be the one the node uses; the miner does not
//! check its hash. `--synthetic` is for demo networks only.
//!
//! `--gpu-kernel` chooses the kernel: `k0` (dp4a, the default) or the tensor-core kernels `k1` and `k2`, which need compute
//! capability 8.0 or later. A tensor-core kernel is used on a device only if the device supports it and passes the
//! self-test against the C reference; otherwise the miner says why and uses K0 on that device. The reference checks every
//! nonce before it is sent, the model of each job is checked on a few nonces, one batch in 64 is audited, and on any
//! disagreement the device goes back to K0. `table` is for the convolutional networks: the miner evaluates every
//! sample of the dataset once for each model and a device builds an attempt from 16 rows of that table; a device that
//! fails its self-test or disagrees with the reference runs the default kernel of these networks. `--selftest` runs the self-test of the requested kernel on each device
//! (default: K0, K1 and K2, skipping the ones a device does not support) on the given dataset (default: the synthetic one).
//! Exit code: 0 for a passed self test or after `q`, 1 when a device fails, the node closes the connection or
//! cannot be reached, 2 on a usage error.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use neb_cpuminer::dashboard::{self, Hardware, Info, Outcome};
use neb_gpuminer::cuda::{self, Cuda2Scanner, CudaCombiner, CudaScanner};
use neb_gpuminer::{
    BATCH, Combiner, Fallback, GpuKernel, Lane, Scanner, flatten, spawn_worker_combined, stats, telemetry,
    unpack_weights,
};
use neb_pow::shares::{Arch, Dataset, Model, SharedDataset, SyntheticDataset, load_datasets};

/// Nonces a scan can report; a round has about 32 shares per block, so this is far above the need.
const MAX_HITS: u32 = 4096;
/// Nonces per scan of the v2 kernels: an attempt costs tens to hundreds of times a v1 attempt, so a smaller batch keeps
/// the time to take a new job at a few seconds.
const BATCH_V2: u32 = 1 << 14;
/// Nonces per scan of the table kernel, whose attempts are a few hundred times cheaper than those of the v2 kernel.
const BATCH_TABLE: u32 = 1 << 19;

fn usage() -> i32 {
    eprintln!(
        "usage: neb-miner-gpu --node HOST:PORT (--dataset FILE | --synthetic) [--devices 0,1,...] [--gpu-kernel k0|k1|k2|table] [--plain] [--stats FILE]"
    );
    eprintln!(
        "       neb-miner-gpu --selftest [--gpu-kernel k0|k1|k2|table] [--dataset FILE | --synthetic] [--devices 0,1,...]"
    );
    2
}

fn main() {
    // CUDA numbers the devices fastest first by default; NVML and nvidia-smi use the order of the PCI bus.
    if std::env::var_os("CUDA_DEVICE_ORDER").is_none() {
        // SAFETY: at the start of `main`, before any other thread exists.
        unsafe { std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID") };
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(run(&args));
}

fn parse_devices(list: &str) -> Option<Vec<usize>> {
    list.split(',').map(|d| d.trim().parse::<usize>().ok()).collect()
}

/// The kernel to use on a device: the requested one if the device supports it and it passes the self-test, else K0.
fn choose_kernel(device: usize, requested: GpuKernel, dataset: &dyn Dataset) -> GpuKernel {
    if requested == GpuKernel::K0 {
        return requested;
    }
    let name = cuda::device_name(device).unwrap_or_default();
    if !cuda::kernel_supported(device, requested) {
        let cc = cuda::device_capability(device).map_or("?".into(), |(a, b)| format!("{a}.{b}"));
        eprintln!(
            "neb-miner-gpu: device {device} ({name}): {} needs compute capability 8.0 or later, this device has {cc}; using K0",
            requested.name()
        );
        return GpuKernel::K0;
    }
    match cuda::kernel_selftest(device, requested, dataset) {
        Ok(summary) => {
            eprintln!("neb-miner-gpu: device {device} ({name}): {} self-test passed: {summary}", requested.name());
            requested
        }
        Err(e) => {
            eprintln!("neb-miner-gpu: device {device} ({name}): {} self-test FAILED: {e}; using K0", requested.name());
            GpuKernel::K0
        }
    }
}

type DeviceSetup = (Box<dyn Scanner>, Option<Fallback>, GpuKernel);

fn open_all(
    devices: &[usize],
    dataset: &dyn Dataset,
    requested: GpuKernel,
    model: &Model,
) -> Result<Vec<DeviceSetup>, String> {
    let (pixels, labels) = flatten(dataset);
    let (pixels, labels) = (Arc::new(pixels), Arc::new(labels));
    let (w1, w2) = unpack_weights(&model.packed_weights());
    let (w1, w2) = (Arc::new(w1), Arc::new(w2));
    devices
        .iter()
        .map(|&d| {
            let kernel = choose_kernel(d, requested, dataset);
            let scanner = CudaScanner::open_kernel(d, kernel, &pixels, &labels, &w1, &w2, BATCH, MAX_HITS)?;
            let fallback: Option<Fallback> = (kernel != GpuKernel::K0).then(|| {
                let (pixels, labels, w1, w2) = (pixels.clone(), labels.clone(), w1.clone(), w2.clone());
                Box::new(move || {
                    CudaScanner::open(d, &pixels, &labels, &w1, &w2, BATCH, MAX_HITS)
                        .map(|s| Box::new(s) as Box<dyn Scanner>)
                }) as Fallback
            });
            Ok((Box::new(scanner) as Box<dyn Scanner>, fallback, kernel))
        })
        .collect()
}

/// The v2 kernel on every device for a dataset of a v2 architecture (spec/nebhash-v2.md), after its self-test. With
/// `table`, a device that passes the self-test of the table kernel runs it and falls back to the v2 kernel on a
/// disagreement; a device that fails it runs the v2 kernel. The CPU check of every reported nonce stays.
fn open_all_v2(devices: &[usize], shared: &SharedDataset, table: bool) -> Result<Vec<DeviceSetup>, String> {
    let dataset: &dyn Dataset = &**shared;
    devices
        .iter()
        .map(|&d| {
            let name = cuda::device_name(d).unwrap_or_default();
            let summary = cuda::kernel2_selftest(d, dataset).map_err(|e| {
                format!("device {d} ({name}): the {} kernel self-test FAILED: {e}", dataset.arch().name())
            })?;
            eprintln!("neb-miner-gpu: device {d} ({name}): {} self-test passed: {summary}", dataset.arch().name());
            let model = Model::from_seed_arch(dataset.arch(), &[0u8; 32]);
            if table {
                match cuda::kernel2_table_selftest(d, dataset) {
                    Ok(summary) => {
                        eprintln!("neb-miner-gpu: device {d} ({name}): table self-test passed: {summary}");
                        let scanner = Cuda2Scanner::open_table(d, dataset, &model, BATCH_TABLE, MAX_HITS)?;
                        let shared = shared.clone();
                        let fallback: Fallback = Box::new(move || {
                            let model = Model::from_seed_arch(shared.arch(), &[0u8; 32]);
                            Cuda2Scanner::open(d, &*shared, &model, BATCH_V2, MAX_HITS)
                                .map(|s| Box::new(s) as Box<dyn Scanner>)
                        });
                        return Ok((Box::new(scanner) as Box<dyn Scanner>, Some(fallback), GpuKernel::Table));
                    }
                    Err(e) => eprintln!(
                        "neb-miner-gpu: device {d} ({name}): table self-test FAILED: {e}; using the {} kernel",
                        dataset.arch().name()
                    ),
                }
            }
            let scanner = Cuda2Scanner::open(d, dataset, &model, BATCH_V2, MAX_HITS)?;
            Ok((Box::new(scanner) as Box<dyn Scanner>, None, GpuKernel::K0))
        })
        .collect()
}

fn run(args: &[String]) -> i32 {
    let (mut node, mut dataset_path, mut synthetic, mut devices, mut selftest, mut plain) =
        (None, None, false, None, false, false);
    let mut stats_path: Option<String> = None;
    let mut requested: Option<GpuKernel> = None;
    let mut i = 0;
    while i < args.len() {
        match (args[i].as_str(), args.get(i + 1)) {
            ("--node", Some(v)) => node = Some(v.clone()),
            ("--dataset", Some(v)) => dataset_path = Some(v.clone()),
            ("--devices", Some(v)) => devices = Some(v.clone()),
            ("--stats", Some(v)) => stats_path = Some(v.clone()),
            ("--gpu-kernel", Some(v)) => match GpuKernel::parse(v) {
                Ok(k) => requested = Some(k),
                Err(e) => {
                    eprintln!("{e}");
                    return usage();
                }
            },
            ("--synthetic", _) => {
                synthetic = true;
                i += 1;
                continue;
            }
            ("--selftest", _) => {
                selftest = true;
                i += 1;
                continue;
            }
            ("--plain", _) => {
                plain = true;
                i += 1;
                continue;
            }
            _ => return usage(),
        }
        i += 2;
    }
    let list = match devices.as_deref().map(parse_devices) {
        None => None,
        Some(Some(list)) => Some(list),
        Some(None) => return usage(),
    };
    let count = match cuda::device_count() {
        Ok(count) => count,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let devices = match list {
        None => (0..count).collect(),
        Some(list) => {
            if let Some(d) = list.iter().find(|&&d| d >= count) {
                eprintln!("device {d} does not exist ({count} found)");
                return 2;
            }
            list
        }
    };
    if devices.is_empty() {
        eprintln!("no CUDA device found");
        return 1;
    }
    // One dataset per model slot, in slot order (a dataset set file, or a single dataset).
    let datasets: Vec<SharedDataset> = match (synthetic || (selftest && dataset_path.is_none()), dataset_path) {
        (true, _) => vec![Arc::new(SyntheticDataset::new())],
        (false, Some(path)) => match load_datasets(std::path::Path::new(&path), None) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("cannot load the dataset: {e}");
                return 1;
            }
        },
        (false, None) => return usage(),
    };
    if selftest {
        let each = datasets.iter().map(|d| self_test(&devices, requested, &**d)).max().unwrap_or(0);
        return each.max(combined_self_test(&devices, requested, &datasets));
    }
    let Some(node) = node else { return usage() };
    // per dataset, one scanner per device; then regrouped per device, one lane per dataset
    let mut per_dataset = Vec::with_capacity(datasets.len());
    for d in &datasets {
        let setups = if d.arch() == Arch::V1 {
            // the table kernel is for the convolutional networks: the one-hidden-layer network runs K0 instead
            let kernel = requested.filter(|&k| k != GpuKernel::Table).unwrap_or(GpuKernel::K0);
            open_all(&devices, &**d, kernel, &Model::from_seed(&[0u8; 32]))
        } else {
            open_all_v2(&devices, d, requested == Some(GpuKernel::Table))
        };
        match setups {
            Ok(s) => per_dataset.push(s),
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        }
    }
    let kernels: Vec<GpuKernel> = per_dataset[0].iter().map(|s| s.2).collect();
    let mut lanes: Vec<Vec<Lane>> = devices.iter().map(|_| Vec::new()).collect();
    for (d, setups) in datasets.iter().zip(per_dataset) {
        for (device, (scanner, fallback, _)) in setups.into_iter().enumerate() {
            lanes[device].push(Lane { dataset: d.clone(), scanner, fallback });
        }
    }
    // with several slots, room on each device for the ticket that covers them all; a device without it mines the
    // jobs of one slot only
    let combiners: Vec<Option<Box<dyn Combiner>>> = devices
        .iter()
        .map(|&d| {
            let open = || CudaCombiner::open(d, datasets.len(), BATCH, MAX_HITS);
            (datasets.len() > 1).then(open)?.map_err(|e| eprintln!("device {d}: {e}")).ok().map(|c| Box::new(c) as _)
        })
        .collect();
    let mismatches = Arc::new(AtomicU64::new(0));
    let fallbacks = Arc::new(AtomicU64::new(0));
    let counters: Vec<Arc<AtomicU64>> = devices.iter().map(|_| Arc::new(AtomicU64::new(0))).collect();
    let miner = {
        let (mismatches, fallbacks, counters) = (mismatches.clone(), fallbacks.clone(), counters.clone());
        neb_cpuminer::start_with(node.as_str(), concat!("neb-miner-gpu ", env!("CARGO_PKG_VERSION")), move |session| {
            lanes
                .into_iter()
                .zip(combiners)
                .zip(counters)
                .map(|((lanes, combiner), attempts)| {
                    let (mismatches, fallbacks) = (mismatches.clone(), fallbacks.clone());
                    spawn_worker_combined(session.clone(), lanes, combiner, attempts, mismatches, fallbacks)
                })
                .collect()
        })
    };
    let miner = match miner {
        Ok(m) => m,
        Err(e) => {
            eprintln!("cannot connect to {node}: {e}");
            return 1;
        }
    };
    let names: Vec<String> = devices
        .iter()
        .zip(&kernels)
        .map(|(&d, k)| format!("{d}: {} [{}]", cuda::device_name(d).unwrap_or_default(), k.name()))
        .collect();
    let readings = telemetry::start(&devices, names.clone());
    let _stats_thread = stats_path.map(|path| {
        let bus_numbers = devices.iter().map(|&d| cuda::device_bus(d).unwrap_or(0)).collect();
        stats::spawn(miner.session(), path.into(), counters, bus_numbers, readings.clone())
    });
    if !plain && dashboard::available() {
        let info = Info { title: "GPU proof-of-work miner".into(), device: names.join(", "), node: node.clone() };
        let outcome =
            dashboard::run(&miner.session(), &info, &|| Hardware::Gpu(readings.lock().expect("readings").clone()));
        if outcome == Outcome::Disconnected {
            eprintln!("{}", miner.stats().disconnect_message());
        }
        miner.stop();
        return if outcome == Outcome::Quit { 0 } else { 1 };
    }
    println!("neb-miner-gpu: {}, node {node}", names.join(", "));
    let started = Instant::now();
    let (mut last, mut last_attempts) = (started, 0u64);
    while !miner.stopped() {
        std::thread::sleep(Duration::from_secs(5));
        let stats = miner.stats();
        let attempts = stats.attempts.load(Ordering::Relaxed);
        let now = Instant::now();
        let rate = (attempts - last_attempts) as f64 / now.duration_since(last).as_secs_f64();
        println!(
            "{:>5}s  {:>9.0} attempts/s  shares {}  blocks {} (accepted {}, rejected {})",
            started.elapsed().as_secs(),
            rate,
            stats.shares.load(Ordering::Relaxed),
            stats.blocks.load(Ordering::Relaxed),
            stats.accepted.load(Ordering::Relaxed),
            stats.rejected.load(Ordering::Relaxed),
        );
        let bad = mismatches.load(Ordering::Relaxed);
        if bad > 0 {
            eprintln!("warning: {bad} nonces of the device were refused by the CPU check");
        }
        let back = fallbacks.load(Ordering::Relaxed);
        if back > 0 {
            eprintln!("warning: {back} device(s) went back to K0 after a disagreement with the reference");
        }
        (last, last_attempts) = (now, attempts);
    }
    if miner.stats().jobs.load(Ordering::Relaxed) == 0 {
        eprintln!("{}", miner.stats().disconnect_message());
    } else {
        eprintln!("the node closed the connection or a device failed");
    }
    miner.stop();
    1
}

/// With several datasets of the convolutional networks: the self-test of the ticket that covers every slot.
fn combined_self_test(devices: &[usize], requested: Option<GpuKernel>, datasets: &[SharedDataset]) -> i32 {
    if datasets.len() < 2 || datasets.iter().any(|d| d.arch() == Arch::V1) {
        return 0;
    }
    let datasets: Vec<&dyn Dataset> = datasets.iter().map(|d| &**d as &dyn Dataset).collect();
    let mut failed = false;
    for &device in devices {
        let name = cuda::device_name(device).unwrap_or_default();
        for table in [false, true].into_iter().filter(|&t| t || requested != Some(GpuKernel::Table)) {
            let kernel = if table { "table" } else { "reference" };
            match cuda::combined_selftest(device, table, &datasets) {
                Ok(summary) => println!("device {device} {name}: every slot, {kernel}: {summary}: PASSED"),
                Err(e) => {
                    println!("device {device} {name}: every slot, {kernel}: DIFFERENT from the C reference: {e}");
                    failed = true;
                }
            }
        }
    }
    i32::from(failed)
}

/// For each device and each kernel (all three, or the requested one): the self-test of `cuda::kernel_selftest`.
fn self_test(devices: &[usize], requested: Option<GpuKernel>, dataset: &dyn Dataset) -> i32 {
    if dataset.arch() != Arch::V1 {
        let mut failed = false;
        for &device in devices {
            let name = cuda::device_name(device).unwrap_or_default();
            // both kernels of the convolutional networks, or the table kernel alone when it is the one asked for
            let both = [(false, dataset.arch().name()), (true, "table")];
            for (table, kernel) in both.into_iter().filter(|k| k.0 || requested != Some(GpuKernel::Table)) {
                let result = if table {
                    cuda::kernel2_table_selftest(device, dataset)
                } else {
                    cuda::kernel2_selftest(device, dataset)
                };
                match result {
                    Ok(summary) => println!("device {device} {name}: {kernel}: {summary}: PASSED"),
                    Err(e) => {
                        println!("device {device} {name}: {kernel}: DIFFERENT from the C reference: {e}");
                        failed = true;
                    }
                }
            }
        }
        println!("{}", if failed { "SELFTEST FAILED" } else { "SELFTEST PASSED" });
        return i32::from(failed);
    }
    let kernels = requested
        .filter(|&k| k != GpuKernel::Table)
        .map_or(vec![GpuKernel::K0, GpuKernel::K1, GpuKernel::K2], |k| vec![k]);
    let mut failed = false;
    for &device in devices {
        let name = cuda::device_name(device).unwrap_or_default();
        let cc = cuda::device_capability(device).map_or("?".into(), |(a, b)| format!("{a}.{b}"));
        for &kernel in &kernels {
            if !cuda::kernel_supported(device, kernel) {
                println!(
                    "device {device} {name} (compute capability {cc}): {} is not supported on this device{}",
                    kernel.name(),
                    if requested.is_some() { ": FAILED" } else { " (skipped)" }
                );
                failed |= requested.is_some();
                continue;
            }
            match cuda::kernel_selftest(device, kernel, dataset) {
                Ok(summary) => {
                    println!("device {device} {name} (compute capability {cc}): {}: {summary}: PASSED", kernel.name())
                }
                Err(e) => {
                    println!(
                        "device {device} {name} (compute capability {cc}): {}: DIFFERENT from the C reference: {e}",
                        kernel.name()
                    );
                    failed = true;
                }
            }
        }
    }
    println!("{}", if failed { "SELFTEST FAILED" } else { "SELFTEST PASSED" });
    i32::from(failed)
}
