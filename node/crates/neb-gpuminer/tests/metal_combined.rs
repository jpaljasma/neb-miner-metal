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

fn write_inputs(combiner: &mut MetalCombiner, nonce: u32, count: u32, swapped: bool) {
    for slot in (0..2).rev() {
        let out = combiner.buffer(slot).unwrap().into_host().unwrap();
        for (i, digest) in out[..count as usize].iter_mut().enumerate() {
            *digest = input_digest(nonce + i as u32, if swapped { 1 - slot } else { slot });
        }
    }
}

fn input_digest(nonce: u32, slot: usize) -> [u8; 32] {
    let mut input = [0; 5];
    input[..4].copy_from_slice(&nonce.to_le_bytes());
    input[4] = slot as u8;
    *blake3::hash(&input).as_bytes()
}

fn oracle_ticket(header: &[u8; 80], nonce: u32, swapped: bool) -> [u8; 32] {
    let [mut first, mut second] = [input_digest(nonce, 0), input_digest(nonce, 1)];
    if swapped {
        std::mem::swap(&mut first, &mut second);
    }
    combined_ticket(&[first, second], key(header, nonce).as_bytes())
}

fn assert_hits(
    combiner: &mut MetalCombiner,
    header: &[u8; 80],
    start: u32,
    count: u32,
    bound: &[u8; 32],
    swapped: bool,
    expected: &[u32],
) {
    write_inputs(combiner, start, count, swapped);
    let (hits, total) = combiner.run(header, start, count, 2, bound).unwrap();
    assert_eq!(total, expected.len(), "total hits at start {start} count {count}");
    assert_eq!(hits, expected, "hits at start {start} count {count}");
}

fn check_combiner_contract(make: fn(u32) -> Result<MetalCombiner, String>) {
    assert!(make(0).is_err());
    assert!(make(BATCH + 1).is_err());
    let mut combiner = make(BATCH).unwrap();
    assert_eq!(combiner.capacity(), BATCH);
    assert_eq!(combiner.slots(), 2);

    // A non-uniform 80-byte header tests both message blocks. The final four
    // bytes deliberately differ from the supplied nonces.
    let header = std::array::from_fn(|i| (i as u8).wrapping_mul(179).wrapping_add(26));
    let start = u32::MAX - 66;
    let all = [0xff; 32];
    let none = [0; 32];
    assert!(combiner.buffer(2).is_err());
    assert!(combiner.run(&header, start, 1, 2, &all).is_err());
    combiner.buffer(0).unwrap();
    assert!(combiner.run(&header, start, 1, 2, &all).is_err());
    combiner.buffer(1).unwrap();
    assert!(combiner.run(&header, start, 1, 2, &all).is_err());
    for (nonce, count, slots) in [(start, 1, 1), (start, 1, 3), (0, BATCH + 1, 2), (u32::MAX, 2, 2)] {
        write_inputs(&mut combiner, start, 1, false);
        assert!(combiner.run(&header, nonce, count, slots, &all).is_err());
        assert!(combiner.run(&header, start, 1, 2, &all).is_err());
    }
    write_inputs(&mut combiner, start, 1, false);
    assert_eq!(combiner.run(&header, start, 0, 2, &all).unwrap(), (vec![], 0));
    assert!(combiner.run(&header, start, 1, 2, &all).is_err());
    assert_eq!(combiner.run(&header, u32::MAX, 0, 2, &all).unwrap(), (vec![], 0));

    let full_start = 0x13_5700;
    let full_range: Vec<_> = (full_start..full_start + BATCH).collect();
    assert_hits(&mut combiner, &header, full_start, BATCH, &all, false, &full_range);
    assert_hits(&mut combiner, &header, start, 67, &none, false, &[]);
    let middle = oracle_ticket(&header, start + 33, false);
    let admitted: Vec<_> =
        (start..=u32::MAX).filter(|&nonce| Target(middle).admits(&oracle_ticket(&header, nonce, false))).collect();
    assert!(admitted.len() < 67 && admitted.contains(&(start + 33)));
    assert_hits(&mut combiner, &header, start, 67, &middle, false, &admitted);
    assert!(combiner.run(&header, start, 1, 2, &all).is_err());

    for (case, nonce) in [0, 1, 0x12_3456, 0x789a_bcde, start, u32::MAX].into_iter().enumerate() {
        let mut header = header;
        header[0] ^= case as u8;
        header[64] ^= case as u8;
        for swapped in [false, true] {
            let ticket = oracle_ticket(&header, nonce, swapped);
            assert_hits(&mut combiner, &header, nonce, 1, &ticket, swapped, &[nonce]);
            assert_hits(&mut combiner, &header, nonce, 1, &predecessor(ticket), swapped, &[]);
        }
        let ordered = oracle_ticket(&header, nonce, false);
        let reversed = oracle_ticket(&header, nonce, true);
        assert_ne!(ordered, reversed);
        let ordered_is_smaller = Target(reversed).admits(&ordered);
        let smaller = if ordered_is_smaller { ordered } else { reversed };
        assert_hits(&mut combiner, &header, nonce, 1, &smaller, ordered_is_smaller, &[]);
    }

    // Match every more significant byte while making lower bytes favor the
    // opposite outcome. Equality and predecessor together constrain all 256 bits.
    let nonce = u32::MAX;
    let exact = oracle_ticket(&header, nonce, false);
    for (i, digit) in exact.into_iter().enumerate() {
        if let Some(digit) = digit.checked_sub(1) {
            let mut lower = exact;
            lower[i] = digit;
            lower[..i].fill(0xff);
            assert_hits(&mut combiner, &header, nonce, 1, &lower, false, &[]);
        }
        if let Some(digit) = digit.checked_add(1) {
            let mut upper = exact;
            upper[i] = digit;
            upper[..i].fill(0);
            assert_hits(&mut combiner, &header, nonce, 1, &upper, false, &[nonce]);
        }
    }
}

#[test]
fn host_combiner_matches_combined_ticket_reference() {
    check_combiner_contract(MetalCombiner::host_reference);
}

#[test]
#[ignore = "requires a Metal device"]
fn gpu_combiner_matches_combined_ticket_reference() {
    check_combiner_contract(MetalCombiner::gpu_only);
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
    let mut combiner = MetalCombiner::gpu_only(2051).unwrap();
    let output = combiner.buffer(1).unwrap();
    assert!(matches!(&output, DigestBuffer::Metal(_)));
    kepler.digests(&header, 1, 31, 2051, output).unwrap();
    let across_dispatch = combiner.buffer(1).unwrap().into_host().unwrap();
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
    assert!(scan.scan(&header, 0, 2052, &[0xff; 32]).is_err());
}
