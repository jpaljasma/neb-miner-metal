use neb_gpuminer::{Scanner, metal_scanner::MetalScanner};
use neb_pow::shares::{Arch, Model, ShareBuffers, load_datasets};
use std::{env, fs, path::Path, time::Instant};
fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    let pin =
        blake3::Hash::from_hex("790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72")
            .unwrap();
    let ds = load_datasets(Path::new(&args[1]), Some(pin.as_bytes())).unwrap();
    let model = Model::from_packed(Arch::Kep1, &fs::read(&args[2]).unwrap())?;
    let mut reference = ShareBuffers::new();
    let mut target = [255; 32];
    target[29..].fill(0);
    let started = Instant::now();
    let mut scan = MetalScanner::for_slot(ds[0].clone(), 0)?;
    scan.enable_screen();
    scan.set_weights(&model)?;
    assert_eq!(scan.mining_mode(), Some("selective"));
    let mut tickets = 0u64;
    for block in 0..8 {
        let now = Instant::now();
        let mut h = [0u8; 80];
        h[..32].copy_from_slice(blake3::hash(&[212, block]).as_bytes());
        let mut position = 0u64;
        let mut completed = 0u64;
        let mut checked = 0u64;
        while position < 1u64 << 32 {
            let count = (u64::from(scan.mining_capacity()).min((1u64 << 32) - position)) as u32;
            let (hits, n) = scan.mine_range(&model, &h, position as u32, count, &target)?;
            completed += u64::from(n);
            for nonce in hits {
                assert!((position..position + u64::from(count)).contains(&u64::from(nonce)));
                h[76..].copy_from_slice(&nonce.to_le_bytes());
                let key = *blake3::hash(&h).as_bytes();
                let ticket = reference.ticket(&model, &*ds[0], &key);
                assert!(ticket.iter().rev().cmp(target.iter().rev()).is_le());
                checked += 1;
            }
            position += u64::from(count);
        }
        tickets += completed;
        let secs = now.elapsed().as_secs_f64();
        let total = started.elapsed().as_secs_f64();
        println!(
            "{block},{position},{completed},{checked},{secs:.6},{:.4},{total:.6},{:.4}",
            completed as f64 / secs / 1e6,
            tickets as f64 / total / 1e6
        );
    }
    Ok(())
}
