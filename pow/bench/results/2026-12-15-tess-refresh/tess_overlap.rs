use neb_engines::table::Table;
use neb_pow::shares::{Arch, Model, load_datasets, train_step};
use std::{fs, path::Path};
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    let pin =
        blake3::Hash::from_hex("790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72")
            .unwrap();
    let ds = load_datasets(Path::new(&args[1]), Some(pin.as_bytes())).unwrap();
    let ds = &*ds[1];
    let mut m = Model::from_packed(Arch::Kep1, &fs::read(&args[2]).unwrap())?;
    let rs: Vec<_> = (0..26000u32)
        .map(|i| {
            let b = blake3::hash(&i.to_le_bytes());
            let unit = if i < 25936 { 32768 } else { 4096 };
            i32::from(u16::from_le_bytes(b.as_bytes()[..2].try_into().unwrap())) % (2 * unit) - unit
        })
        .collect();
    m = Model::from_parts(Arch::Kep1, m.weights(), &rs)?;
    let mut prev = vec![0; ds.n() as usize * 3634];
    let mut old = vec![false; ds.n() as usize];
    let mut weights = m.packed_weights();
    for step in 0..=48u8 {
        if step > 0 {
            let keys: Vec<_> = (0..16)
                .map(|i| *blake3::hash(&[0x74, step, i]).as_bytes())
                .collect();
            train_step(&mut m, ds, &keys)?;
        }
        let next = m.packed_weights();
        let changed = next.iter().zip(&weights).filter(|(x, y)| x != y).count();
        if step > 0 && changed == 0 {
            continue;
        }
        weights = next;
        let mut data = vec![0; prev.len()];
        let live = Table::build_into(&m, ds, 4, 3634, &mut data, None)?.into_live_rows();
        let mut eq = [0usize; 10];
        let mut nz = 0;
        let mut hits = [0u64; 32];
        let mut full = [0u64; 32];
        for (i, (a, b)) in data
            .chunks_exact(3634)
            .zip(prev.chunks_exact(3634))
            .enumerate()
        {
            if !live[i] {
                continue;
            }
            eq[0] += 1;
            for o in 0..32 {
                let x = a[2800 + o];
                let y = b[2800 + o];
                nz += usize::from(x != 0);
                if old[i] && x == y && (x == 0 || a[2832..3600] == b[2832..3600]) {
                    hits[o] += 1;
                }
                if old[i] && x == y && x != 0 && a[2832..3600] == b[2832..3600] {
                    full[o] += 1;
                }
            }
            if !old[i] {
                continue;
            }
            eq[1] += 1;
            for (j, r) in [
                0..3634,
                0..2800,
                2800..3600,
                2832..3600,
                2800..2832,
                3600..3634,
                0..160,
                160..1440,
            ]
            .into_iter()
            .enumerate()
            {
                eq[j + 2] += usize::from(a[r.clone()] == b[r]);
            }
        }
        let n = eq[0] as f64;
        let f = |v: [u64; 32]| v.into_iter().map(|x| (x as f64 / n).powi(2)).sum::<f64>() / 32.;
        println!(
            "{step},{changed},{},{:.3},{:.5},{:.5}",
            eq.map(|v| v.to_string()).join(","),
            nz as f64 / n,
            f(hits),
            f(full)
        );
        if args.len() > 3 {
            fs::write(
                Path::new(&args[3]).join(format!("step-{step}.bin")),
                &weights,
            )
            .unwrap();
        }
        prev = data;
        old = live
    }
    Ok(())
}
