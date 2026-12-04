#![cfg(all(target_os = "macos", feature = "metal"))]

use neb_block::Target;
use neb_gpuminer::{
    BATCH, CombinedScan, Combiner, DigestBuffer, Scanner,
    metal_scanner::{MetalCombiner, MetalScanner},
};
use neb_pow::shares::{Arch, MAX_SLOTS, Model, ShareBuffers, combined_ticket, load_datasets};

fn key(header: &[u8; 80], nonce: u32) -> blake3::Hash {
    let mut header = *header;
    header[76..].copy_from_slice(&nonce.to_le_bytes());
    blake3::hash(&header)
}

fn predecessor(mut ticket: [u8; 32]) -> [u8; 32] {
    for word in &mut ticket {
        let (value, carry) = word.overflowing_sub(1);
        *word = value;
        if !carry {
            return ticket;
        }
    }
    panic!("test ticket is zero");
}

#[test]
fn metal_combiner_checks_slots_ranges_and_order() {
    assert!(MetalCombiner::new(0).is_err());
    assert!(MetalCombiner::new(BATCH + 1).is_err());
    let mut combiner = MetalCombiner::new(2).unwrap();
    let header = [0x89; 80];
    let nonce = u32::MAX;
    let digests = [[0x19; 32], [0xd4; 32]];
    let exact = combined_ticket(&digests, key(&header, nonce).as_bytes());
    assert!(combiner.buffer(2).is_err());
    assert!(combiner.run(&header, nonce, 1, 2, &exact).is_err());

    for (count, slots, bound, expected) in [
        (1, 2, exact, Some(vec![nonce])),
        (1, 2, predecessor(exact), Some(vec![])),
        (2, 2, [0xff; 32], None),
        (1, 1, [0xff; 32], None),
    ] {
        for (slot, digest) in digests.into_iter().enumerate() {
            combiner.buffer(slot).unwrap().into_host().unwrap()[0] = digest;
        }
        let actual = combiner.run(&header, nonce, count, slots, &bound).map(|(hits, _)| hits).ok();
        assert_eq!(actual, expected);
    }
    assert!(combiner.run(&header, nonce, 1, 2, &[0xff; 32]).is_err());
}

#[test]
#[ignore = "requires a Metal device and NEB_MAINNET_DATASET"]
fn metal_combined_digests_and_targets_match_reference() {
    let path = std::path::PathBuf::from(std::env::var_os("NEB_MAINNET_DATASET").expect("dataset file"));
    let pin = blake3::Hash::from_hex("790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72").unwrap();
    let datasets = load_datasets(&path, Some(pin.as_bytes())).unwrap();
    assert_eq!(datasets.len(), 2);
    let models = [Model::from_seed_arch(Arch::Kep1, &[0x11; 32]), Model::from_seed_arch(Arch::Kep1, &[0x22; 32])];
    let mut kepler = MetalScanner::for_slot(datasets[0].clone(), 0).unwrap();
    let mut tess = MetalScanner::for_slot(datasets[1].clone(), 1).unwrap();
    let header = [0x85; 80];
    let start = u32::MAX - 4;
    let count = 5;
    let mut raw = [[0x77; 32]; 6];

    assert!(kepler.digests(&header, 0, start, 1, DigestBuffer::Host(&mut raw)).is_err());
    kepler.set_weights(&models[0]).unwrap();
    tess.set_weights(&models[1]).unwrap();
    assert!(kepler.digests(&header, MAX_SLOTS, start, 1, DigestBuffer::Host(&mut raw)).is_err());
    assert!(kepler.digests(&header, 0, start, 6, DigestBuffer::Host(&mut raw)).is_err());
    assert!(kepler.digests(&header, 0, start, 5, DigestBuffer::Host(&mut raw[..4])).is_err());
    assert!(kepler.digests(&header, 0, start, kepler.capacity() + 1, DigestBuffer::Host(&mut raw)).is_err());

    // Dataset 1 uses stream block 0. Dataset 0 uses block 1. The production
    // worker also assigns the stream counter from model-frame order.
    let mut ref_buf = ShareBuffers::new();
    for (ordinal, (index, scanner)) in [(1, &mut tess), (0, &mut kepler)].into_iter().enumerate() {
        scanner.digests(&header, ordinal, start, count, DigestBuffer::Host(&mut raw)).unwrap();
        for (i, actual) in raw[..count as usize].iter().enumerate() {
            let key = key(&header, start + i as u32);
            let expected = ref_buf.slot_digest(&models[index], &*datasets[index], key.as_bytes(), ordinal);
            assert_eq!(*actual, expected, "dataset {index}, slot {ordinal}, offset {i}");
        }
        assert_eq!(raw[5], [0x77; 32]);
    }

    // Compare the last nonce of one Metal dispatch with the first nonces of
    // the next so a raw-output offset regression cannot hide in a tiny batch.
    let mut across_dispatch = vec![[0; 32]; 2051];
    kepler.digests(&header, 1, 31, across_dispatch.len() as u32, DigestBuffer::Host(&mut across_dispatch)).unwrap();
    for i in [0, 2047, 2048, 2050] {
        let key = key(&header, 31 + i as u32);
        let want = ref_buf.slot_digest(&models[0], &*datasets[0], key.as_bytes(), 1);
        assert_eq!(across_dispatch[i], want);
    }
    let legacy = ref_buf.ticket(&models[0], &*datasets[0], key(&header, u32::MAX).as_bytes());
    assert_eq!(kepler.tickets(&header, u32::MAX, 1).unwrap(), [legacy]);

    let other = Model::from_seed_arch(Arch::Kep1, &[0x99; 32]);
    let unexpected_arch = Model::from_seed_arch(Arch::Ret2, &[0x99; 32]);
    assert!(kepler.set_weights(&unexpected_arch).is_err());
    kepler.set_weights(&other).unwrap();
    let tickets: Vec<_> = (0..count)
        .map(|offset| {
            let key = key(&header, start + offset);
            let d0 = ref_buf.slot_digest(&models[1], &*datasets[1], key.as_bytes(), 0);
            let d1 = ref_buf.slot_digest(&other, &*datasets[0], key.as_bytes(), 1);
            combined_ticket(&[d0, d1], key.as_bytes())
        })
        .collect();
    let mut combiner = MetalCombiner::new(count).unwrap();
    let mut scan = CombinedScan { scanners: vec![(1, &mut kepler), (0, &mut tess)], combiner: &mut combiner };
    let maximum = u32::MAX;
    let exact = tickets[count as usize - 1];
    assert_eq!(scan.scan(&header, maximum, 1, &exact).unwrap(), [maximum]);
    assert!(scan.scan(&header, maximum, 1, &predecessor(exact)).unwrap().is_empty());
    let filter = Target(tickets[2]);
    let expected: Vec<_> = (0..count).filter(|&i| filter.admits(&tickets[i as usize])).map(|i| start + i).collect();
    assert_eq!(scan.scan(&header, start, count, &filter.0).unwrap(), expected);
    assert_eq!(scan.scan(&header, start, count, &[0xff; 32]).unwrap(), (start..=maximum).collect::<Vec<_>>());
    assert!(scan.scan(&header, start, count + 1, &[0xff; 32]).is_err());
}
