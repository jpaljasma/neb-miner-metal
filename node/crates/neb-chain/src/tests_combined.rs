//! Tests of the combined ticket on a chain of two model slots mined on the easy parameters of `demo`: from the
//! activation height an attempt covers both slots, below it nothing changes, a node of the single-slot rule refuses
//! the chain at that height and not before, and a replay from the genesis block gives every state again.

use std::sync::Arc;

use crate::block::Block;
use crate::demo;
use crate::model::{attempt_ticket, models_hash, share_key, share_target, slot};
use crate::state::{ChainParams, ChainState};
use neb_pow::shares::{Arch, ShareBuffers, SyntheticDataset2, combined_ticket};

const T0: u32 = 1_800_000_000;
const H: u32 = 5;

/// Two slots on the convolutional test datasets (KEP1 and RET2); with `from`, the combined ticket starts there.
fn params(from: Option<u32>) -> ChainParams {
    let mut p = demo::easy_params(T0, demo::PROJECT_LOCK);
    p.datasets = vec![Arc::new(SyntheticDataset2::new(Arch::Kep1)), Arc::new(SyntheticDataset2::new(Arch::Ret2))];
    p.combined_from = from;
    p
}

/// Mines and connects `count` blocks, each listing the round of its parent; returns the blocks and the state hash
/// after each.
fn mine(state: &mut ChainState, count: u32) -> (Vec<Block>, Vec<[u8; 32]>) {
    let (mut blocks, mut hashes, mut round) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..count {
        let (block, next) = demo::mine_plain(state, round);
        state.connect_block(&block).expect("a mined block connects");
        round = next;
        hashes.push(models_hash(&state.tip_models()));
        blocks.push(block);
    }
    (blocks, hashes)
}

#[test]
fn the_combined_ticket_needs_two_slots_and_its_height() {
    let p = params(Some(H));
    assert!(!p.combined_at(H - 1) && p.combined_at(H) && p.combined_at(u32::MAX));
    assert!(!params(None).combined_at(H));
    let mut one = params(Some(H));
    one.datasets.truncate(1);
    assert!(!one.combined_at(H), "with one slot the ticket of a slot is already the whole ticket");
}

#[test]
fn an_attempt_covers_both_slots_from_the_height_on() {
    let p = params(Some(H));
    let state = ChainState::from_genesis(p.clone(), demo::easy_genesis(T0)).expect("genesis");
    let (models, key) = (state.tip_models(), [5u8; 32]);
    let mut buffers = ShareBuffers::new();
    // below the height: the ticket of the slot of the height, on its model
    for h in 1..H {
        let s = slot(h, 2);
        assert_eq!(
            attempt_ticket(&p, &mut buffers, h, &models, &key),
            buffers.ticket(&models[s], &*p.datasets[s], &key)
        );
    }
    // from the height on: one hash over the digest of each slot, the same whatever the slot of the height
    let digests: Vec<[u8; 32]> = (0..2).map(|s| buffers.slot_digest(&models[s], &*p.datasets[s], &key, s)).collect();
    let both = combined_ticket(&digests, &key);
    assert_eq!(attempt_ticket(&p, &mut buffers, H, &models, &key), both);
    assert_eq!(attempt_ticket(&p, &mut buffers, H + 1, &models, &key), both);
    for s in 0..2 {
        assert_ne!(both, buffers.ticket(&models[s], &*p.datasets[s], &key));
    }
}

#[test]
fn nodes_agree_below_the_height_and_part_at_it() {
    let genesis = demo::easy_genesis(T0);
    let mut new = ChainState::from_genesis(params(Some(H)), genesis.clone()).expect("genesis");
    let (blocks, hashes) = mine(&mut new, H + 5);
    // both slots kept training after the height: blocks H + 1 and later list shares of combined rounds
    let start = params(Some(H)).genesis_models(&genesis.id());
    let tip = new.tip_models();
    assert_ne!(tip[0].hashes(), start[0].hashes());
    assert_ne!(tip[1].hashes(), start[1].hashes());
    assert_ne!(hashes[H as usize + 2], hashes[H as usize]);
    // a replay from the genesis block reaches every intermediate state
    let mut again = ChainState::from_genesis(params(Some(H)), genesis.clone()).expect("genesis");
    for (b, h) in blocks.iter().zip(&hashes) {
        again.connect_block(b).expect("replay");
        assert_eq!(models_hash(&again.tip_models()), *h);
    }
    // a node of the single-slot rule accepts every block below the height and refuses the block at the height
    let mut old = ChainState::from_genesis(params(None), genesis.clone()).expect("genesis");
    let refused = blocks.iter().position(|b| old.connect_block(b).is_err()).expect("an old node refuses a block");
    assert_eq!(refused as u32 + 1, H);
    // and a chain mined on the single-slot rule is refused by the new node at the same height
    let mut miner = ChainState::from_genesis(params(None), genesis.clone()).expect("genesis");
    let (old_blocks, _) = mine(&mut miner, H + 1);
    let mut strict = ChainState::from_genesis(params(Some(H)), genesis).expect("genesis");
    let refused = old_blocks.iter().position(|b| strict.connect_block(b).is_err()).expect("a new node refuses a block");
    assert_eq!(refused as u32 + 1, H);
}

// The update of a running node: a state written by a node that sets no height is read by one that sets it, and
// follows the same chain across the height.
#[test]
fn a_state_saved_without_the_height_crosses_it() {
    let genesis = demo::easy_genesis(T0);
    let mut new = ChainState::from_genesis(params(Some(H)), genesis.clone()).expect("genesis");
    let (blocks, hashes) = mine(&mut new, H + 3);
    let before = (H - 2) as usize;
    let mut old = ChainState::from_genesis(params(None), genesis.clone()).expect("genesis");
    for block in &blocks[..before] {
        old.connect_block(block).expect("a block below the height connects without it");
    }
    let mut chain = vec![genesis];
    chain.extend_from_slice(&blocks[..before]);
    let mut read = ChainState::from_snapshot(params(Some(H)), chain, &old.snapshot()).expect("the state is read");
    for block in &blocks[before..] {
        read.connect_block(block).expect("a block connects across the height");
    }
    assert_eq!((read.height(), read.tip_id()), (new.height(), new.tip_id()));
    assert_eq!(models_hash(&read.tip_models()), hashes[hashes.len() - 1]);
    assert!(read.snapshot() == new.snapshot(), "the two states differ after the height");
}

#[test]
fn a_share_of_a_combined_round_is_checked_on_both_slots() {
    let genesis = demo::easy_genesis(T0);
    let p = params(Some(2));
    let mut state = ChainState::from_genesis(p.clone(), genesis).expect("genesis");
    mine(&mut state, 3);
    // the round of the next block: attempts at height 4 on the state of the tip
    let tip = state.tip_id();
    let (models, height, bits, target) = state.share_round_state(&tip).expect("the round of the tip");
    assert_eq!((height, target), (4, share_target(bits).unwrap()));
    let mut buffers = ShareBuffers::new();
    let record = |nonce| crate::block::ShareRecord { body_root: [3; 32], time: T0 + 400, nonce };
    let ticket = |nonce, buffers: &mut ShareBuffers| {
        attempt_ticket(&p, buffers, 4, &models, &share_key(&record(nonce), tip, bits))
    };
    let good = (0u32..).find(|&n| target.admits(&ticket(n, &mut buffers))).unwrap();
    let bad = (0u32..).find(|&n| !target.admits(&ticket(n, &mut buffers))).unwrap();
    assert_eq!(state.check_share(&tip, &record(good)), Some(true));
    assert_eq!(state.check_share(&tip, &record(bad)), Some(false));
    // a record that meets the share target on the slot of the height alone is not a share of the round
    let s = slot(4, 2);
    let alone = (0u32..)
        .find(|&n| {
            let key = share_key(&record(n), tip, bits);
            target.admits(&buffers.ticket(&models[s], &*p.datasets[s], &key))
                && !target.admits(&ticket(n, &mut buffers))
        })
        .unwrap();
    assert_eq!(state.check_share(&tip, &record(alone)), Some(false));
    // a block that lists it is refused
    let (mut block, _) = demo::mine_plain(&state, Vec::new());
    state.connect_block(&block).expect("block 4");
    let parent_round = vec![record(alone)];
    (block, _) = demo::mine_plain(&state, parent_round);
    assert!(state.connect_block(&block).is_err(), "a share that fails the combined ticket invalidates the block");
}

#[test]
fn the_coinbase_names_the_models_of_the_parent_from_the_height_on() {
    use crate::state::{ChainError, project_share, subsidy};
    let mut state = ChainState::from_genesis(params(Some(H)), demo::easy_genesis(T0)).expect("genesis");
    // below the height the witness is free: `mine_plain` writes the height and the extranonce only
    let (blocks, hashes) = mine(&mut state, H - 1);
    assert_eq!(blocks[0].txs[0].inputs[0].witness.len(), 12);
    // at the height, a coinbase without the hash of the parent state is refused
    let reward = subsidy(H);
    let bare = demo::coinbase(H, demo::MINER_LOCK, demo::PROJECT_LOCK, reward - project_share(reward));
    let (block, _) = demo::mine_next(&state, vec![bare.clone()], Vec::new());
    assert!(matches!(state.connect_block(&block), Err(ChainError::BadCoinbase(_))));
    // so is the hash of another state
    let mut wrong = bare;
    wrong.inputs[0].witness = [&H.to_le_bytes()[..], &[7u8; 32], &[0u8; 8]].concat();
    let (block, _) = demo::mine_next(&state, vec![wrong], Vec::new());
    assert!(matches!(state.connect_block(&block), Err(ChainError::BadCoinbase(_))));
    // the block of `mine_plain` names it and connects
    let (block, _) = demo::mine_plain(&state, Vec::new());
    let witness = &block.txs[0].inputs[0].witness;
    assert_eq!(witness[..4], H.to_le_bytes());
    assert_eq!(witness[4..36], hashes[H as usize - 2]);
    state.connect_block(&block).expect("the block that names its parent's models connects");
}
