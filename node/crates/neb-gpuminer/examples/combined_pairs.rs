//! Check combined Metal selection and hits against the CPU reference.
#[cfg(not(target_os = "macos"))]
fn main() {
    panic!("Metal benchmarks require macOS");
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    bench::run()
}

#[cfg(target_os = "macos")]
mod bench {
    use neb_engines::table::Table;
    use neb_gpuminer::{
        Scanner,
        metal_scanner::{MetalScanner, metal_pairs::*},
    };
    use neb_pow::shares::{Arch, Model, combined_ticket, load_datasets, slot_indices};
    use std::{env, fs, path::Path, time::Instant};
    pub fn run() -> Result<(), String> {
        let args: Vec<_> = env::args().collect();
        if args.len() != 3 || !enabled() {
            return Err("use NEB_COMBINED_PAIRS=1 combined_pairs DATASET FIXTURE_DIR".into());
        }
        let pin = blake3::Hash::from_hex("790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72").unwrap();
        let ds = load_datasets(Path::new(&args[1]), Some(pin.as_bytes())).unwrap();
        let dir = Path::new(&args[2]);
        let models: [_; 2] = std::array::from_fn(|i| {
            Model::from_packed(Arch::Kep1, &fs::read(dir.join(format!("slot-{i}.bin"))).unwrap()).unwrap()
        });
        for (i, model) in models.iter().enumerate() {
            let hash = fs::read_to_string(dir.join(format!("slot-{i}.hash"))).unwrap();
            assert_eq!(blake3::Hash::from(model.weights_hash()).to_hex().as_str(), hash.trim());
        }
        let t = Instant::now();
        let mut scanners = Vec::new();
        for i in 0..2 {
            let mut s = MetalScanner::for_slot(ds[i].clone(), i)?;
            s.enable_screen();
            s.set_combined_mode(true)?;
            s.set_weights(&models[i])?;
            s.build_combos(0)?;
            scanners.push(s);
        }
        eprintln!("setup {:.3}s", t.elapsed().as_secs_f64());
        let [a, b] = scanners.as_mut_slice() else { unreachable!() };
        let mut slots = [a, b];
        let mut arms = Vec::new();
        for i in 0..4 {
            arms.push(PairScan::new(slots[0], i & 1 != 0, i & 2 != 0)?);
        }
        let tables: Vec<_> = (0..2).map(|i| Table::build(&models[i], &*ds[i], 6, vec![]).unwrap()).collect();
        let mut scratch = vec![];
        for (start, count) in [(0, 65536), (u32::MAX - 2050, 2051)] {
            let mut h = std::array::from_fn(|i| i as u8);
            let mut expected = vec![];
            let mut tickets = vec![];
            for i in 0..count {
                let n = start + i;
                h[76..].copy_from_slice(&n.to_le_bytes());
                let key = *blake3::hash(&h).as_bytes();
                if (0..2).all(|slot| {
                    slot_indices(&key, slot, ds[slot].n())
                        .iter()
                        .filter(|&&r| tables[slot].live_rows()[r as usize])
                        .count()
                        <= 2
                }) {
                    expected.push(n);
                    let digests: [_; 2] =
                        std::array::from_fn(|slot| tables[slot].eval_slot(&key, slot, &mut scratch).digest);
                    tickets.push(combined_ticket(&digests, &key));
                }
            }
            for arm in &mut arms {
                let (hits, done) = arm.run(&mut slots, &h, start, count, &[255; 32])?;
                assert_eq!(done as usize, expected.len());
                assert_eq!(hits, expected);
                for target in tickets.iter().take(5) {
                    let want: Vec<_> = expected
                        .iter()
                        .zip(&tickets)
                        .filter_map(|(&n, t)| (t.iter().rev().cmp(target.iter().rev()).is_le()).then_some(n))
                        .collect();
                    assert_eq!(arm.run(&mut slots, &h, start, count, target)?.0, want);
                }
            }
            // Requiring equality and rejecting the predecessor proves all 256 bits
            // of the production arm's ticket, including the second ChaCha stream.
            for (&nonce, &ticket) in expected.iter().zip(&tickets) {
                assert_eq!(arms[3].run(&mut slots, &h, nonce, 1, &ticket)?, (vec![nonce], 1));
                let mut lower = ticket;
                for b in &mut lower {
                    *b = b.wrapping_sub(1);
                    if *b != 255 {
                        break;
                    }
                }
                if ticket != [0; 32] {
                    assert_eq!(arms[3].run(&mut slots, &h, nonce, 1, &lower)?, (vec![], 1));
                }
            }
            eprintln!("CPU parity {count} screened {} eligible", expected.len());
        }
        for block in 0..8 {
            let mut h = [0u8; 80];
            h[..32].copy_from_slice(blake3::hash(&[17, block]).as_bytes());
            let mut reference = None;
            for &arm in &[[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]][block as usize % 4] {
                let mut target = [255; 32];
                target[30..].fill(0);
                let now = Instant::now();
                let mut results = vec![];
                for i in 0..8 {
                    results.push(arms[arm].run(&mut slots, &h, i * CAP, CAP, &target)?);
                }
                let dt = now.elapsed().as_secs_f64();
                let done: u32 = results.iter().map(|r| r.1).sum();
                println!("{block},{arm},{},{done},{dt:.6},{:.2}", 8 * CAP, done as f64 / dt);
                if let Some(previous) = reference.as_ref() {
                    assert_eq!(&results, previous);
                }
                reference = Some(results);
            }
        }
        Ok(())
    }
}
