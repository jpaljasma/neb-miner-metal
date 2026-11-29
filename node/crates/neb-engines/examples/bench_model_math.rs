//! Time the host-side calculations used by the Metal miner on a trained model.
//! Arguments: dataset file, slot, binary packed weights and first audit key.
use neb_engines::table::Table;
use neb_pow::shares::{Arch, Model, ShareBuffers, load_datasets};
use std::{env, fs, path::Path, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [file, slot, weights, first] = args.as_slice() else {
        return Err("usage: bench_model_math DATASET SLOT PACKED_WEIGHTS FIRST_KEY".into());
    };
    let datasets = load_datasets(Path::new(file), None)?;
    let dataset = datasets.get(slot.parse::<usize>()?).ok_or("invalid slot")?;
    let model = Model::from_packed(Arch::Kep1, &fs::read(weights)?)?;
    let n = dataset.n() as usize;
    let stride = Table::bytes(model.arch(), 1).next_multiple_of(4);
    let mut rows = vec![0; stride * n];
    let mut singles = vec![[0; 9]; n + 1];
    let start = Instant::now();
    let table = Table::build_into(&model, &**dataset, 8, stride, &mut rows, Some(&mut singles))?;
    let prepare = start.elapsed();

    let first = first.parse::<u64>()?;
    let keys: Vec<_> =
        (first..first.checked_add(64).ok_or("key overflow")?).map(|i| blake3::hash(&i.to_le_bytes())).collect();
    let mut scratch = ShareBuffers::new();
    let mut tickets = Vec::with_capacity(keys.len());
    let start = Instant::now();
    for key in &keys {
        tickets.push(scratch.ticket(&model, &**dataset, key.as_bytes()));
    }
    let verify = start.elapsed();

    let mut acc = Vec::new();
    let mut hash = blake3::Hasher::new();
    for (key, ticket) in keys.iter().zip(tickets) {
        if table.eval(key.as_bytes(), &mut acc).ticket != ticket {
            return Err("reference ticket differs from the table".into());
        }
        hash.update(&ticket);
    }
    for &live in table.live_rows() {
        hash.update(&[u8::from(live)]);
    }
    hash.update(&rows);
    for entry in singles {
        for word in entry {
            hash.update(&word.to_le_bytes());
        }
    }
    println!("{},{},{}", prepare.as_micros(), verify.as_micros(), hash.finalize());
    Ok(())
}
