//! Time filling exclusive CPU-visible Metal mappings. This replay submits no GPU commands.
#[cfg(not(target_os = "macos"))]
fn main() {
    panic!("requires Metal");
}
#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    replay::run()
}
#[cfg(target_os = "macos")]
mod replay {
    use metal::{Device, MTLResourceOptions};
    use neb_engines::table::Table;
    use neb_pow::shares::{Arch, Model, ShareBuffers, load_datasets};
    use std::{env, fs, path::Path, time::Instant};

    pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<_> = env::args().skip(1).collect();
        let [file, slot, before, after, repeats, phase] = args.as_slice() else {
            return Err("usage: metal_table_handoff DATASET SLOT BEFORE_WEIGHTS AFTER_WEIGHTS REPEATS PHASE".into());
        };
        let slot = slot.parse::<usize>()?;
        let repeats = repeats.parse::<usize>()?;
        let phase = phase.parse::<usize>()?;
        if repeats < 8 || repeats % 2 != 0 || phase > 1 {
            return Err("expected even REPEATS of at least 8 and PHASE 0 or 1".into());
        }

        let pin = blake3::Hash::from_hex("790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72")?;
        let datasets = load_datasets(Path::new(file), Some(pin.as_bytes()))?;
        let dataset = &**datasets.get(slot).ok_or("invalid slot")?;
        let arch = Arch::Kep1;
        let models = [Model::from_packed(arch, &fs::read(before)?)?, Model::from_packed(arch, &fs::read(after)?)?];
        if models[0].weights() == models[1].weights() {
            return Err("expected different weights for the two models".into());
        }

        let device = Device::system_default().ok_or("macOS did not expose a Metal device")?;
        if device.name() != "Apple M1 Max" {
            return Err("expected an Apple M1 Max".into());
        }
        let n = dataset.n() as usize;
        let logical = Table::bytes(arch, 1);
        let stride = logical.next_multiple_of(4);
        let row_len = n * stride;
        let single_len = (n + 1) * size_of::<[u32; 9]>();
        let row_buffer = device.new_buffer(row_len as u64, MTLResourceOptions::StorageModeShared);
        let single_buffer = device.new_buffer(single_len as u64, MTLResourceOptions::StorageModeShared);
        assert!(!row_buffer.contents().is_null());
        assert!(!single_buffer.contents().is_null());
        // SAFETY: both mappings are fresh, aligned and exclusive to this thread
        // and the scoped table workers. No Metal commands refer to them.
        let rows = unsafe { std::slice::from_raw_parts_mut(row_buffer.contents().cast::<u8>(), row_len) };
        // SAFETY: this separate aligned buffer holds n + 1 records, and only this CPU replay accesses it.
        let singles = unsafe { std::slice::from_raw_parts_mut(single_buffer.contents().cast::<[u32; 9]>(), n + 1) };
        rows.fill(0xc7);
        singles.fill([0xc7c7c7c7; 9]);

        let keys: Vec<_> = (0..64u64).map(|i| blake3::hash(&(i + 101 * slot as u64).to_le_bytes())).collect();
        let mut scratch = ShareBuffers::new();
        let reference = models
            .each_ref()
            .map(|model| keys.iter().map(|key| scratch.ticket(model, dataset, key.as_bytes())).collect::<Vec<_>>());

        let mut acc = Vec::new();
        // Two warmup fills exercise both model orders while keeping the mapped buffers reusable.
        for fill in 0..repeats + 2 {
            let which = (fill + phase) % models.len();
            let begin = Instant::now();
            let table = Table::build_into(&models[which], dataset, 8, stride, rows, Some(singles))?;
            let elapsed = begin.elapsed();

            let mut hash = blake3::Hasher::new();
            for (key, &ticket) in keys.iter().zip(&reference[which]) {
                if table.eval(key.as_bytes(), &mut acc).ticket != ticket {
                    return Err("table ticket differs from the independent CPU reference".into());
                }
                hash.update(&ticket);
            }
            for live in table.into_live_rows() {
                hash.update(&[u8::from(live)]);
            }
            if rows.chunks_exact(stride).any(|row| row[logical..].iter().any(|&value| value != 0xc7)) {
                return Err("table build overwrote the mapped row padding".into());
            }
            hash.update(rows);
            for entry in singles.iter() {
                for word in entry {
                    hash.update(&word.to_le_bytes());
                }
            }
            if fill >= 2 {
                println!("{},{},{},{}", fill - 2, which, elapsed.as_micros(), hash.finalize());
            }
        }
        Ok(())
    }
}
