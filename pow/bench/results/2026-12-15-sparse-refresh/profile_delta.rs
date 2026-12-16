use neb_engines::table::Table;
use neb_pow::shares::{Arch, Model, load_datasets};
use std::{fs, path::Path};
fn main() -> Result<(), String> {
    let ds = load_datasets(Path::new("build/neb-datasets.bin"), None).unwrap();
    let mut prev = vec![0u8; ds[1].n() as usize * 3634];
    let mut old = vec![false; ds[1].n() as usize];
    for i in 0..=48 {
        let path = format!(
            "{}/step-{i}.bin",
            std::env::args().nth(1).expect("model directory")
        );
        if !Path::new(&path).exists() {
            continue;
        }
        let model = Model::from_packed(Arch::Kep1, &fs::read(&path).unwrap())?;
        let mut data = vec![0u8; prev.len()];
        let live = Table::build_into(&model, &*ds[1], 4, 3634, &mut data, None)?.into_live_rows();
        let mut sums = [0; 6];
        let mut same = 0;
        let mut hist = vec![];
        for (j, (a, b)) in data
            .chunks_exact(3634)
            .zip(prev.chunks_exact(3634))
            .enumerate()
        {
            if !live[j] || !old[j] || a[2800..3600] != b[2800..3600] {
                continue;
            }
            if a == b {
                same += 1;
                continue;
            }
            for (k, r) in [
                0..160,
                160..1440,
                1440..1520,
                1520..2800,
                3600..3634,
                0..2800,
            ]
            .into_iter()
            .enumerate()
            {
                sums[k] += usize::from(a[r.clone()] != b[r]);
            }
            hist.push(
                a[160..2800]
                    .chunks_exact(16)
                    .zip(b[160..2800].chunks_exact(16))
                    .filter(|(a, b)| a != b)
                    .count(),
            );
        }
        if hist.len() > 8 && same + hist.len() > 450 {
            hist.sort();
            println!(
                "{i}: {same} + {} {:?} nonzero p50 {} p90 {}",
                hist.len(),
                sums,
                hist[hist.len() / 2],
                hist[hist.len() * 9 / 10]
            );
        }
        prev = data;
        old = live;
    }
    Ok(())
}
