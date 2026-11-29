// Run as an example of neb-engines in SilasEigen/neb v1.0.11.
use neb_block::Target;
use neb_engines::{Engine, EngineKind};
use neb_pow::shares::{Arch, Model, load_datasets};
use std::{collections::BTreeMap, env, error::Error, fs, path::Path, sync::Arc};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn decode_header(hex: &str) -> Result<[u8; 80]> {
    if hex.len() != 160 || !hex.is_ascii() {
        return Err("expected an 80-byte hex header".into());
    }
    let mut bytes = [0; 80];
    for (i, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)?;
    }
    Ok(bytes)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().collect();
    if args.len() != 3 {
        return Err("usage: verify_tickets BENCHMARK_DIRECTORY DATASET".into());
    }
    let dir = Path::new(&args[1]);
    let dataset_hash = blake3::Hash::from_hex("790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72")?;
    let datasets = load_datasets(Path::new(&args[2]), Some(dataset_hash.as_bytes()))?;
    let fixtures = fs::read_to_string(dir.join("fixtures.csv"))?;
    let headers = fs::read_to_string(dir.join("headers.csv"))?;
    let ranges = fs::read_to_string(dir.join("ranges.csv"))?;
    let mut jobs = BTreeMap::new();
    for line in headers.lines().skip(1) {
        let [slot, fixture, sequence, _, hex] = line.split(',').collect::<Vec<_>>()[..] else {
            return Err("invalid header row".into());
        };
        if jobs.insert((slot, fixture, sequence), decode_header(hex)?).is_some() {
            return Err("duplicate header".into());
        }
    }

    let mut verified_ranges = 0;
    let mut verified_tickets = 0;
    for line in fixtures.lines().skip(1) {
        let [slot, fixture, filename, weight_hash, _, _] = line.split(',').collect::<Vec<_>>()[..] else {
            return Err("invalid fixture row".into());
        };
        let index = match slot {
            "Kepler" => 0,
            "TESS" => 1,
            _ => return Err("unknown model slot".into()),
        };
        let packed = fs::read(dir.join("fixtures").join(filename))?;
        let model = Arc::new(Model::from_packed(Arch::Kep1, &packed)?);
        if blake3::Hash::from(model.weights_hash()) != blake3::Hash::from_hex(weight_hash)? {
            return Err(format!("{slot} {fixture}: weight hash mismatch").into());
        }
        let engine = Engine::new(EngineKind::Table, datasets[index].clone());
        let prepared = engine.prepare(&model);
        let mut worker = engine.worker();
        for line in ranges.lines().skip(1) {
            let [label, id, backend, seq, start, count, _, expected, _, _] = line.split(',').collect::<Vec<_>>()[..]
            else {
                return Err("invalid range row".into());
            };
            if (label, id, backend) != (slot, fixture, "cpu") {
                continue;
            }
            let mut header = *jobs.get(&(slot, fixture, seq)).ok_or("missing header")?;
            let start: u32 = start.parse()?;
            let count: u32 = count.parse()?;
            let mut stream = blake3::Hasher::new();
            for nonce in start..start.checked_add(count).ok_or("invalid nonce range")? {
                header[76..].copy_from_slice(&nonce.to_le_bytes());
                let key = blake3::hash(&header);
                let attempt = worker.attempt(&prepared, key.as_bytes(), &Target([0; 32]), &Target([0; 32]));
                stream.update(&attempt.ticket);
            }
            if stream.finalize() != blake3::Hash::from_hex(expected)? {
                return Err(format!("{slot} {fixture}, header {seq}: ticket stream mismatch").into());
            }
            verified_ranges += 1;
            verified_tickets += u64::from(count);
        }
        if engine.active() != EngineKind::Table || engine.stats().mismatches != 0 {
            return Err(format!("{slot} {fixture}: CPU table verification failed").into());
        }
    }
    if (verified_ranges, verified_tickets) != (18, 1_179_648) {
        return Err("incomplete exhaustive dataset".into());
    }
    println!("Verified {verified_tickets} tickets in {verified_ranges} ranges.");
    Ok(())
}
