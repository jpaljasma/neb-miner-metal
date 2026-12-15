use neb_pow::shares::{Arch, Model, ShareBuffers, load_datasets};
use std::{env, fs, path::Path, sync::Arc, time::Instant};

fn main() {
    let args: Vec<_> = env::args().collect();
    let pin = blake3::Hash::from_hex("790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72").unwrap();
    let ds = load_datasets(Path::new(&args[1]), Some(pin.as_bytes())).unwrap();
    let mut cached = ShareBuffers::new();
    let mut full = ShareBuffers::new();
    let mut checks = 0;
    for slot in 0..2 {
        for fixture in &args[2..] {
            let path = Path::new(fixture).join(format!("slot-{slot}.bin"));
            let m = Arc::new(Model::from_packed(Arch::Kep1, &fs::read(path).unwrap()).unwrap());
            for i in [slot, 1 - slot, slot] {
                let keys = (0u32..48).map(|n| *blake3::hash(&n.to_le_bytes()).as_bytes()).collect::<Vec<_>>();
                let now = Instant::now();
                let expected = keys.iter().map(|k| full.slot_digest(&m, &*ds[i], k, slot)).collect::<Vec<_>>();
                let elapsed = now.elapsed();
                let now = Instant::now();
                for _ in 0..2 {
                    for (key, value) in keys.iter().zip(&expected) {
                        assert_eq!(&cached.verified_slot_digest(&m, &ds[i], key, slot), value);
                        checks += 1;
                    }
                }
                println!("{slot},{i},{checks},{:.6},{:.6}", elapsed.as_secs_f64(), now.elapsed().as_secs_f64());
            }
        }
    }
}
