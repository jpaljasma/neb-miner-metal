//! Time exhaustive and selective scanning of the same 2^22 nonces on trained weights.
//! Arguments: dataset, snapshot directory, slot, first nonce. Provide slot-N.header (80 bytes).
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("requires macOS and Metal");
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use neb_block::Target;
    use neb_gpuminer::{Scanner, metal_scanner::MetalScanner};
    use neb_pow::shares::{Arch, Model, ShareBuffers, load_datasets};
    use std::{env, fs, path::Path, time::Instant};

    const COUNT: u32 = 1 << 22;
    let args: Vec<_> = env::args().skip(1).collect();
    let [dataset, directory, slot, start] = args.as_slice() else {
        return Err("usage: metal_crossover DATASET SNAPSHOT SLOT START_NONCE".into());
    };
    let slot: usize = slot.parse()?;
    let start: u32 = start.parse()?;
    let last = start.checked_add(COUNT - 1).ok_or("range exceeds u32::MAX")?;
    let path = |ext: &str| Path::new(directory).join(format!("slot-{slot}.{ext}"));
    let pin = blake3::Hash::from_hex("790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72")?;
    let datasets = load_datasets(Path::new(dataset), Some(pin.as_bytes()))?;
    let ds = datasets.get(slot).ok_or("invalid slot")?;
    let model = Model::from_packed(Arch::Kep1, &fs::read(path("bin"))?)?;
    if fs::read_to_string(path("hash"))?.trim() != blake3::Hash::from(model.weights_hash()).to_hex().as_str() {
        return Err("model hash mismatch".into());
    }
    let header: [u8; 80] = fs::read(path("header"))?.try_into().map_err(|_| "header must be 80 bytes")?;
    let mut scanner = MetalScanner::for_slot(ds.clone(), slot)?;
    scanner.enable_screen();
    scanner.set_weights(&model)?;
    let selected = scanner.mining_mode().ok_or("scanner mode missing")?;
    eprintln!("production mode: {selected}");

    let mut reference = ShareBuffers::new();
    let mut cpu_ticket = |nonce: u32| {
        let mut h = header;
        h[76..].copy_from_slice(&nonce.to_le_bytes());
        reference.ticket(&model, &**ds, blake3::hash(&h).as_bytes())
    };
    for nonce in [start, start + COUNT / 2, last] {
        if scanner.tickets(&header, nonce, 1)?[0] != cpu_ticket(nonce) {
            return Err("exhaustive probe differs from CPU ticket".into());
        }
    }

    // Full coverage gives the direct selector its best case even when production declines the build cost.
    scanner.build_combos(0)?;
    let mut arms = vec!["exhaustive", "direct"];
    // Only stage the finisher when production could fit the complete pair table.
    let capacity = if u64::from(scanner.turnover_progress().0) * 32 <= 1 << 30 {
        arms.push("two-pass");
        Some(scanner.qualify_global_replay(&model, &header, start, COUNT)?)
    } else {
        None
    };
    if start >= 1 << 31 {
        arms.reverse();
    }
    let mut target = Target([0xff; 32]);
    target.0[30..].fill(0);
    let mut all = Vec::new();
    let mut direct = None;
    let mut two_pass = None;
    println!("slot,start,mode,screened,evaluated,elapsed_s,hits");
    for arm in arms {
        let (evaluated, mut hits, elapsed) = if arm == "exhaustive" {
            let batch = scanner.capacity().min(COUNT);
            scanner.scan(&header, start, batch, &target.0)?;
            let t = Instant::now();
            let mut hits = Vec::new();
            for offset in (0..COUNT).step_by(batch as usize) {
                hits.extend(scanner.scan(&header, start + offset, batch.min(COUNT - offset), &target.0)?);
            }
            (COUNT, hits, t.elapsed())
        } else {
            let staged = if arm == "two-pass" { capacity } else { None };
            scanner.use_global_compaction(staged)?;
            scanner.screen_range(&header, start, COUNT, &target.0, 2, false)?;
            let t = Instant::now();
            let result = scanner.screen_range(&header, start, COUNT, &target.0, 2, false)?;
            let elapsed = t.elapsed();
            if staged.is_some_and(|limit| result.evaluated > limit) {
                return Err("staged worklist overflow".into());
            }
            (result.evaluated, result.hits, elapsed)
        };
        hits.sort_unstable();
        if hits.windows(2).any(|p| p[0] == p[1])
            || hits.iter().any(|&n| !(start..=last).contains(&n) || !target.admits(&cpu_ticket(n)))
        {
            return Err("invalid or duplicate hit".into());
        }
        println!("{slot},{start},{arm},{COUNT},{evaluated},{:.6},{}", elapsed.as_secs_f64(), hits.len());
        match arm {
            "exhaustive" => all = hits,
            "direct" => direct = Some((evaluated, hits)),
            _ => two_pass = Some((evaluated, hits)),
        }
    }
    let direct = direct.ok_or("missing direct result")?;
    if !direct.1.iter().all(|n| all.binary_search(n).is_ok()) {
        return Err("selective hit absent from exhaustive scan".into());
    }
    if two_pass.is_some_and(|r| r != direct) {
        return Err("two-pass count or hit set differs".into());
    }
    Ok(())
}
