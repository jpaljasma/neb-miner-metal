//! Shared offline driver. Both builds select their own production pipelines.
use super::*;
use std::io::{self, Write};
use std::time::Instant;

const RECENT: &[u8] = include_bytes!("../../../../pow/bench/results/2026-12-13-combined-pairs/recent/slot-0.bin");
const TESS: &[u8] = include_bytes!("../../../../pow/bench/results/2026-12-13-combined-pairs/recent/slot-1.bin");

fn perturb_recent(mask: &str) -> Vec<u8> {
    let mut packed = RECENT.to_vec();
    let mask = blake3::Hash::from_hex(mask).unwrap();
    for (byte, m) in packed.last_chunk_mut::<32>().unwrap().iter_mut().zip(mask.as_bytes()) {
        *byte ^= m;
    }
    packed
}

fn check_tail(scan: &mut PairScan, slots: &mut [&mut MetalScanner; 2], models: [&Model; 2]) -> Result<(), String> {
    use neb_pow::shares::{ShareBuffers, combined_ticket};
    let mut scratch = ShareBuffers::new();
    let mut probes = std::collections::BTreeMap::new();
    let start = u32::MAX - 65538;
    let mut header = [0x56; 80];
    let mut expected = Vec::new();
    for nonce in start..=u32::MAX {
        header[76..].copy_from_slice(&nonce.to_le_bytes());
        let key = *blake3::hash(&header).as_bytes();
        let draws = std::array::from_fn::<_, 2, _>(|i| {
            let s = &slots[i];
            let live = &s.rows.as_ref().unwrap().live;
            slot_indices(&key, i, s.dataset.n()).into_iter().filter(|&r| live[r as usize]).count()
        });
        if draws[0] <= 2 && draws[1] <= 3 {
            expected.push(nonce);
            probes.entry(draws).or_insert_with(|| {
                let digests =
                    std::array::from_fn::<_, 2, _>(|i| scratch.slot_digest(models[i], &*slots[i].dataset, &key, i));
                (nonce, combined_ticket(&digests, &key))
            });
        }
    }
    // Force ordered replay of both halves, including a partial final group.
    assert!(expected.len() > 127);
    let small = shared_buffer(&slots[0].device, 127 * 40)?;
    let full = std::mem::replace(&mut scan.pending, small);
    let (hits, done) = scan.run(slots, &header, start, 65539, &[255; 32])?;
    assert_eq!(done as usize, expected.len());
    assert_eq!(hits, expected);
    for &(nonce, mut bound) in probes.values() {
        assert_eq!(scan.run(slots, &header, nonce, 1, &bound)?, (vec![nonce], 1));
        for byte in &mut bound {
            *byte = byte.wrapping_sub(1);
            if *byte != 255 {
                break;
            }
        }
        assert_eq!(scan.run(slots, &header, nonce, 1, &bound)?, (vec![], 1));
    }
    scan.pending = full;
    Ok(())
}

#[test]
#[ignore = "M1 Max and NEB_MAINNET_DATASET; use kepler_screen.py for paired timing"]
fn compare_main() -> Result<(), String> {
    let ds = tests::public_data();
    let mut a = MetalScanner::for_slot(ds[0].clone(), 0)?;
    assert!(is_m1_max(&a.device));
    let mut b = MetalScanner::for_slot(ds[1].clone(), 1)?;
    let mut slots = [&mut a, &mut b];
    for s in &mut slots {
        s.enable_screen();
        s.set_combined_mode(true)?;
    }
    let seed = std::env::var("NEB_SCREEN_SEED").ok();
    let mut miner = PairMiner { options: Options::TRIPLES, bitmap_enabled: false, ..Default::default() };
    let mut alternate = TESS.to_vec();
    alternate[TESS.len() - 20] ^= 0x23;
    let rpc =
        include_bytes!("../../../../pow/bench/results/2026-12-04-combined-inputs/fixtures/rpc-23729/slot-0.weights");
    // Public Recent perturbations selected by CPU live count, before timing.
    let models = [
        (3737, perturb_recent("1100000060000020006003000700063003000000000000001600000000000000")),
        (4014, RECENT.to_vec()),
        (4015, perturb_recent("0044000006004300003754170000000000000000000000000016000000000000")),
        (4394, perturb_recent("0000000000000000000000002300000000000000000000000000000000000000")),
        (4762, rpc.to_vec()),
        (5315, perturb_recent("0000410000000000000000000000000000010000000000000000000000003200")),
        (5690, perturb_recent("0000000000000000000000000000000000000000003700000000000000000000")),
        (6209, perturb_recent("0010007013000507300000020001701100000500002000000003073020200002")),
    ];
    let mut target = [255; 32];
    target[30..].fill(0);
    for (tess, weights) in [(742, TESS), (837, alternate.as_slice())] {
        let tess_model = Model::from_packed(Arch::Kep1, weights)?;
        slots[1].set_weights(&tess_model)?;
        for (live, packed) in &models {
            let kepler_model = Model::from_packed(Arch::Kep1, packed)?;
            slots[0].set_weights(&kepler_model)?;
            tests::finish(&mut miner, &mut slots)?;
            assert!(!miner.use_recovery);
            for (s, n) in slots.iter().zip([*live, tess]) {
                assert_eq!(s.rows.as_ref().unwrap().combos.as_ref().unwrap().ranks.live_ids().len(), n);
            }
            let scan = miner.scan.as_mut().unwrap();
            check_replay_screen(scan, *live);
            check_tail(scan, &mut slots, [&kepler_model, &tess_model])?;
            let Some(seed) = &seed else { continue };
            let chunk = miner.chunk;
            println!("\nready,{tess},{live}");
            io::stdout().flush().unwrap();
            // Both workers block here; only the one granted a visit may submit.
            loop {
                let mut request = String::new();
                io::stdin().read_line(&mut request).unwrap();
                if request.trim() == "next" {
                    break;
                }
                let block: u32 = request.trim().parse().map_err(|_| "expected block number")?;
                let mut header = [0u8; 80];
                let input = format!("main:{seed}:{tess}:{live}:{block}");
                header[..32].copy_from_slice(blake3::hash(input.as_bytes()).as_bytes());
                let mut results = Vec::with_capacity(4);
                let begin = Instant::now();
                for j in 0..4 {
                    results.push(scan.run(&mut slots, &header, j * chunk, chunk, &target)?);
                }
                let ns = begin.elapsed().as_nanos();
                let mut digest = blake3::Hasher::new();
                digest.update(&header);
                let mut completed = 0;
                for (hits, done) in results {
                    completed += done;
                    digest.update(&done.to_le_bytes());
                    digest.update(&(hits.len() as u32).to_le_bytes());
                    for hit in hits {
                        digest.update(&hit.to_le_bytes());
                    }
                }
                println!("visit,{tess},{live},{block},{},{completed},{},{ns}", 4 * chunk, digest.finalize());
                io::stdout().flush().unwrap();
            }
        }
    }
    Ok(())
}
