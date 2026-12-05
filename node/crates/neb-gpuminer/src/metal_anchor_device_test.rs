use super::super::{MINING_SCREEN_CAP, MetalScanner};
use super::AnchorRoute;
use crate::Scanner;
use neb_pow::shares::{Arch, Model, ShareBuffers, load_datasets};

const START: u32 = u32::MAX - (MINING_SCREEN_CAP - 1);
const WEIGHTS_23759: &[u8] = include_bytes!("../tests/fixtures/kepler-anchor/23759.weights");
const WEIGHTS_23757: &[u8] = include_bytes!("../tests/fixtures/kepler-anchor/23757.weights");
const HEADER_23760: &[u8; 80] = include_bytes!("../tests/fixtures/kepler-anchor/23759.header");
const HEADER_23758: &[u8; 80] = include_bytes!("../tests/fixtures/kepler-anchor/23757.header");

// The independent C reference enumerated live draws and computed full tickets
// for this range. Hash the sorted, little-endian hit nonces to check every hit
// without needing to ship the lists or rerun the full CPU scan.
const ORIGINAL: Oracle = Oracle {
    witness: 4_294_952_160,
    ticket: "8d8f943607cfcb72908f0842d3e8b918b0c5d7aab7b0f67ada60db81853e4707",
    pair: (66_442, 1_831, "8d03181b3a566e76722db62c12aba325dd7f0050b88c6fe84fa4ba6fbdb19ff1"),
    anchor: (71_118, 1_953, "0a66dd8c363aa5b75bfe4dcb118a4be3e9c90be25b26171ec579418e985e3de4"),
};
const REPEATED_PARTNER: Oracle = Oracle {
    witness: 4_293_478_412,
    ticket: "a6c38a4c7264acb7c0401b90e8fec26190a34710d0e8f420e15bc7b64f46c2ff",
    pair: (66_442, 66_386, "590a215fadc38ffe46ea486d8a232fbd1dc666ee058b76600159f0b7ee87f6ee"),
    anchor: (71_118, 71_058, "4ab76801937b6bf331fa98280e01cbb0b1fba709a78e3edaa6466ce009806f19"),
};
const HEADER_ROLL: Oracle = Oracle {
    witness: 4_294_940_555,
    ticket: "b9e59d95937449fe91e8ab9d3edf29b2c1dedb863a4cd00a3f216ca4e80cab0f",
    pair: (65_865, 3_944, "0421838a42b9188a68b25da79e1d93549cecc7c0849c15bab7c1976eb1ced672"),
    anchor: (70_442, 4_220, "40bd6c9f2cff800d84f137fbc13d15cd9f858d73607f6fdfa98eb17dc0a18852"),
};
const MODEL_ROLL: Oracle = Oracle {
    witness: 4_294_962_522,
    ticket: "43a3ca98aa25c5581a6fb8abf94b36b4d31cb1f18bc2dbb5dcf41fac7604b410",
    pair: (66_097, 4_297, "c9eb184a4a7590c99af31015a50b6bf975b966644697e3767019f10988819941"),
    anchor: (70_683, 4_582, "bceb3e292af18205ffcb93016c4d0f5bc641d4fb9b14daaa7c541f80d66aa4ea"),
};

struct Oracle {
    witness: u32,
    ticket: &'static str,
    pair: (u32, usize, &'static str),
    anchor: (u32, usize, &'static str),
}

fn hash(hex: &str) -> [u8; 32] {
    *blake3::Hash::from_hex(hex).unwrap().as_bytes()
}

fn check_batch(
    label: &str,
    mut hits: Vec<u32>,
    evaluated: u32,
    (expected_evaluated, expected_hits, expected_hash): (u32, usize, &str),
) -> Vec<u32> {
    assert_eq!(evaluated, expected_evaluated, "{label}: eligible nonces");
    assert_eq!(hits.len(), expected_hits, "{label}: hit count");
    hits.sort_unstable();
    let mut digest = blake3::Hasher::new();
    for nonce in &hits {
        digest.update(&nonce.to_le_bytes());
    }
    assert_eq!(*digest.finalize().as_bytes(), hash(expected_hash), "{label}: hit nonces");
    hits
}

fn prepare(scanner: &mut MetalScanner, model: &Model, header: &[u8; 80]) {
    scanner.set_weights(model).unwrap();
    assert_eq!(scanner.mining_mode(), Some("selective"));
    scanner.build_combos(0).unwrap();
    // The first productive batch qualifies the stock two-pass path.
    scanner.mine_range(model, header, START, MINING_SCREEN_CAP, &[0; 32]).unwrap();
}

fn check_case(scanner: &mut MetalScanner, model: &Model, header: &[u8; 80], oracle: &Oracle) {
    let target = hash(oracle.ticket);
    let mut nonce_header = *header;
    nonce_header[76..].copy_from_slice(&oracle.witness.to_le_bytes());
    let key = blake3::hash(&nonce_header);
    assert_eq!(ShareBuffers::new().ticket(model, &*scanner.dataset, key.as_bytes()), target);

    let label = format!("nonce {}", oracle.witness);
    let pairs = scanner.screen_range(header, START, MINING_SCREEN_CAP, &target, 2, false).unwrap();
    let pairs = check_batch(&format!("{label} stock"), pairs.hits, pairs.evaluated, oracle.pair);
    let (hits, evaluated) = scanner.mine_range(model, header, START, MINING_SCREEN_CAP, &target).unwrap();
    let mut hits = check_batch(&format!("{label} anchor"), hits, evaluated, oracle.anchor);
    assert!(pairs.iter().all(|nonce| hits.binary_search(nonce).is_ok()));
    assert!(pairs.binary_search(&oracle.witness).is_err());
    hits.remove(hits.binary_search(&oracle.witness).expect("anchor ticket admitted at equality"));

    let predecessor = crate::minus_one(&target).unwrap();
    let (mut below, evaluated) = scanner.mine_range(model, header, START, MINING_SCREEN_CAP, &predecessor).unwrap();
    below.sort_unstable();
    assert_eq!(evaluated, oracle.anchor.0, "{label}: eligible count at predecessor");
    assert_eq!(below, hits, "{label}: only the equal ticket drops out at predecessor");
}

#[test]
#[ignore = "requires an M1 Max and NEB_MAINNET_DATASET"]
fn kepler_anchor_screen_preserves_exact_hits_and_job_state() {
    let path = std::path::PathBuf::from(std::env::var_os("NEB_MAINNET_DATASET").expect("canonical mainnet dataset"));
    let pin = hash("790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72");
    let dataset = load_datasets(&path, Some(&pin)).unwrap().remove(0);
    let model = Model::from_packed(Arch::Kep1, WEIGHTS_23759).unwrap();
    let holdout = Model::from_packed(Arch::Kep1, WEIGHTS_23757).unwrap();
    assert_eq!(model.weights_hash(), hash("19e23f51b482812b64e37228e1f45a052668b1e2343c0b4178f15056ed7917bf"));
    assert_eq!(holdout.weights_hash(), hash("959ca0941ac336190f7ddb59158cb79b056fce36fec2e3df5452f55affc83c60"));

    let mut scanner = MetalScanner::for_slot(dataset, 0).unwrap();
    scanner.enable_screen();
    prepare(&mut scanner, &model, HEADER_23760);
    check_case(&mut scanner, &model, HEADER_23760, &ORIGINAL);
    check_case(&mut scanner, &model, HEADER_23760, &REPEATED_PARTNER);
    check_case(&mut scanner, &model, HEADER_23758, &HEADER_ROLL);

    // Keep the actual backing buffers and force a bounded write during the
    // production dispatch. The complete retry must match the stock batch.
    let tables = scanner.rows.as_mut().unwrap().combos.as_mut().unwrap();
    let AnchorRoute::Active(active) = &mut tables.anchors else { panic!("expected a qualified anchor route") };
    active.capacity = 32;
    let target = hash(HEADER_ROLL.ticket);
    for label in ["overflow rollback", "next batch with the same model"] {
        let (hits, evaluated) = scanner.mine_range(&model, HEADER_23758, START, MINING_SCREEN_CAP, &target).unwrap();
        check_batch(label, hits, evaluated, HEADER_ROLL.pair);
    }

    prepare(&mut scanner, &holdout, HEADER_23758);
    check_case(&mut scanner, &holdout, HEADER_23758, &MODEL_ROLL);
}
