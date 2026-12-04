//! Proof of work and model step of a block (spec/shares.md section 11).
//!
//! A chain trains K models, one per dataset of the network (K = 1 on a network of one dataset). The state of a block
//! is the list of the K models; a block of height `h` works on the model of slot `h mod K`. The ticket of a block is
//! an attempt on that model of its parent's state. The shares it lists belong to the round of its parent (height
//! `h - 1`, slot `(h - 1) mod K`) and are computed on that slot's model in the grandparent's state; their summed
//! gradients update that slot's model in the parent's state, so a share trains the model it was mined on. With K = 1
//! this is the rule of protocol 2. Everything here is integer arithmetic done by `neb_pow` (the C reference), and
//! every node must obtain the same models.

use std::sync::Arc;

use neb_block::{Header, Target, TargetError};
use neb_pow::shares::{Arch, Dataset, GradSum, Model, ShareBuffers, SharedDataset, combined_ticket};

use crate::block::{Block, ShareRecord, check_shares_list};
use crate::state::{ChainParams, Upgrade};
use crate::tx::Transaction;

/// The state of a block: one model per slot (spec/shares.md section 11.2). A model that a block does not update is
/// shared with the parent's state.
pub type Models = Arc<[Arc<Model>]>;

/// The slot a block of height `height` works on: `height mod k`.
pub fn slot(height: u32, k: usize) -> usize {
    height as usize % k
}

/// The hash of a state (spec/shares.md section 7): with one slot the weights hash of its model, as in protocol 2;
/// with more, `BLAKE3("neb-models" || weights_hash_0 || ... || weights_hash_{K-1})`.
pub fn models_hash(models: &Models) -> [u8; 32] {
    if models.len() == 1 {
        return models[0].weights_hash();
    }
    let mut h = blake3::Hasher::new();
    h.update(b"neb-models");
    for m in models.iter() {
        h.update(&m.weights_hash());
    }
    *h.finalize().as_bytes()
}

/// The state of the genesis block for `k` slots (spec/shares.md section 11.2): with one slot the model of the seed
/// equal to the genesis id, as in protocol 2; with more, slot `i` has the seed
/// `BLAKE3("neb-model-slot" || genesis id || LE32(i))`.
pub fn initial_models(chain_id: &[u8; 32], k: usize) -> Models {
    initial_models_of(chain_id, &vec![Arch::V1; k])
}

/// The state of the genesis block when slot `i` has the network `archs[i]`: the seeds of [`initial_models`], each
/// expanded into the model of the network of its slot (spec/nebhash-v2.md section 5).
pub fn initial_models_of(chain_id: &[u8; 32], archs: &[Arch]) -> Models {
    if let [arch] = archs {
        return Arc::from(vec![Arc::new(Model::from_seed_arch(*arch, chain_id))]);
    }
    archs
        .iter()
        .enumerate()
        .map(|(i, arch)| {
            let mut h = blake3::Hasher::new();
            h.update(b"neb-model-slot");
            h.update(chain_id);
            h.update(&(i as u32).to_le_bytes());
            Arc::new(Model::from_seed_arch(*arch, h.finalize().as_bytes()))
        })
        .collect()
}

/// The initial model of an upgrade (spec/shares.md section 11.7): the model of the architecture of the upgrade's
/// dataset for the seed `BLAKE3("neb-model-upgrade" || LE32(height) || LE32(slot))`.
pub fn upgrade_model(u: &Upgrade, arch: Arch) -> Model {
    let mut h = blake3::Hasher::new();
    h.update(b"neb-model-upgrade");
    h.update(&u.height.to_le_bytes());
    h.update(&(u.slot as u32).to_le_bytes());
    Model::from_seed_arch(arch, h.finalize().as_bytes())
}

impl ChainParams {
    /// Whether the ticket of an attempt at `height` covers every slot: from `combined_from` on, on a network of at
    /// least two slots. With one slot the two tickets hash the same 64 bytes.
    pub fn combined_at(&self, height: u32) -> bool {
        self.slots() >= 2 && self.combined_from.is_some_and(|from| height >= from)
    }

    /// The witness of the coinbase of a block at `height` whose parent has the state `parent`: `LE32(height)`, from
    /// `combined_from` on the hash of that state (the models the block is mined on), then the extranonce. A header
    /// then commits, through its coinbase, to the models of its parent.
    pub fn coinbase_witness(&self, height: u32, parent: &Models, extranonce: &[u8]) -> Vec<u8> {
        let mut witness = height.to_le_bytes().to_vec();
        if self.commits_models_at(height) {
            witness.extend_from_slice(&models_hash(parent));
        }
        witness.extend_from_slice(extranonce);
        witness
    }

    /// Whether the coinbase of a block at `height` must name the state of its parent.
    pub fn commits_models_at(&self, height: u32) -> bool {
        self.combined_from.is_some_and(|from| height >= from)
    }

    /// The coinbase rule of `combined_from`: the witness starts with the height and the hash of the parent state.
    /// Below that height the witness is free.
    pub fn coinbase_commits(&self, height: u32, coinbase: &Transaction, parent: &Models) -> bool {
        !self.commits_models_at(height)
            || coinbase
                .inputs
                .first()
                .is_some_and(|i| i.witness.starts_with(&self.coinbase_witness(height, parent, &[])))
    }

    /// The dataset of the model of `slot` in the state of the block at `height`.
    fn dataset_of(&self, slot: usize, height: u32) -> &dyn Dataset {
        &*self.datasets[self.dataset_index_of(slot, height)]
    }
}

/// One slot of what an attempt is evaluated on: a model, its dataset and the index of that dataset in the network
/// file, which the work service sends with the model.
#[derive(Clone)]
pub struct AttemptPart {
    pub dataset_index: u8,
    pub model: Arc<Model>,
    pub dataset: SharedDataset,
}

/// What the attempts at one height are evaluated on: the slot of the height alone, or every slot in slot order from
/// `combined_from` on (see [`ChainParams::attempt_models`]).
#[derive(Clone)]
pub struct AttemptModels {
    pub parts: Vec<AttemptPart>,
}

impl AttemptModels {
    /// The ticket of the attempt `key`: the ticket of spec/shares.md section 5.4 on a single part, otherwise the
    /// gradient digest of each slot on its own samples and its own model, hashed together with the key.
    pub fn ticket(&self, buffers: &mut ShareBuffers, key: &[u8; 32]) -> [u8; 32] {
        if let [one] = &self.parts[..] {
            return buffers.ticket(&one.model, &*one.dataset, key);
        }
        let digests: Vec<[u8; 32]> =
            self.parts.iter().enumerate().map(|(s, p)| buffers.slot_digest(&p.model, &*p.dataset, key, s)).collect();
        combined_ticket(&digests, key)
    }
}

impl ChainParams {
    /// What an attempt at `height` is evaluated on, as a child of the block whose state is `models`.
    ///
    /// Below `combined_from` it is the model of the slot of `height` (spec/shares.md section 11.1). From
    /// `combined_from` on it is every slot, so an attempt costs the same at every height.
    pub fn attempt_models(&self, height: u32, models: &Models) -> AttemptModels {
        let part = |s: usize, index: usize| AttemptPart {
            dataset_index: index as u8,
            model: models[s].clone(),
            dataset: self.datasets[index].clone(),
        };
        if !self.combined_at(height) {
            return AttemptModels { parts: vec![part(slot(height, self.slots()), self.dataset_index_at(height))] };
        }
        // `height` is at least 1: the genesis block carries no proof.
        let below = height.saturating_sub(1);
        AttemptModels { parts: (0..self.slots()).map(|s| part(s, self.dataset_index_of(s, below))).collect() }
    }
}

/// The ticket of the attempt `key` at `height`, a child of the block whose state is `models`
/// ([`ChainParams::attempt_models`]).
pub fn attempt_ticket(
    params: &ChainParams,
    buffers: &mut ShareBuffers,
    height: u32,
    models: &Models,
    key: &[u8; 32],
) -> [u8; 32] {
    params.attempt_models(height, models).ticket(buffers, key)
}

/// The share target is the block target times 2^5, so a round yields about 32
/// shares (spec/shares.md section 11.2).
pub const SHARE_RATIO_LOG2: u32 = 5;

/// A node keeps the models of the tip and of this many levels below it
/// (spec/shares.md section 11.4); 100 exceeds the longest reorganisation (60).
pub const MODEL_DEPTH: u32 = 100;

#[derive(Debug, PartialEq, Eq)]
/// Why a proof of work or a share list is rejected. All three make the block
/// invalid.
pub enum ProofError {
    /// The share list or the bits of the block are malformed.
    Shape(&'static str),
    /// The ticket of the block is above its target.
    BadPow,
    /// This share record has a ticket above the share target.
    BadShare(ShareRecord),
}

impl std::fmt::Display for ProofError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProofError::Shape(why) => write!(f, "{why}"),
            ProofError::BadPow => write!(f, "proof of work does not meet the target"),
            ProofError::BadShare(r) => {
                write!(f, "share record (time {}, nonce {}) does not meet the share target", r.time, r.nonce)
            }
        }
    }
}

impl std::error::Error for ProofError {}

/// `min(target(bits) * 2^5, 2^256 - 1)` (spec/shares.md section 11.2).
pub fn share_target(bits: u32) -> Result<Target, TargetError> {
    let target = Target::from_bits(bits)?;
    Ok(target.shifted_left(SHARE_RATIO_LOG2).unwrap_or(Target([0xFF; 32])))
}

/// Key of a share record of the round whose headers have the parent `parent`
/// and the bits `bits`: the id of its share header (spec/shares.md section
/// 11.2).
pub fn share_key(record: &ShareRecord, parent: [u8; 32], bits: u32) -> [u8; 32] {
    record.header(parent, bits).id()
}

/// Checks the proof of work of `block` (spec/shares.md section 11.1) and its
/// share list, and returns the state of the block (section 11.2).
///
/// `height` is the height of `block`; `models_p` is the state of the parent
/// `parent`; `models_pp` is the state of the grandparent, equal to `models_p`
/// when the parent is the genesis block (the block has height 1). Order: list
/// shape, then the one ticket of the block, then one ticket per share (at most
/// 256), so an invalid block is rejected as early and as cheaply as possible.
/// With `check` false the targets are not compared (tests of the other rules);
/// the gradients are still summed.
pub fn verify_block(
    params: &ChainParams,
    check: bool,
    block: &Block,
    parent: &Header,
    height: u32,
    models_p: &Models,
    models_pp: &Models,
) -> Result<Models, ProofError> {
    check_shares_list(&block.shares).map_err(ProofError::Shape)?;
    if height <= 1 && !block.shares.is_empty() {
        return Err(ProofError::Shape("the block of height 1 lists no share"));
    }
    let k = params.slots();
    if models_p.len() != k || models_pp.len() != k {
        return Err(ProofError::Shape("the state does not have one model per slot"));
    }
    // The key of the block is its id; its ticket uses the model of its slot in the state of the parent, and the
    // dataset of its height (an upgrade changes the dataset of a slot from a height on).
    if check {
        let target = Target::from_bits(block.header.bits).map_err(|_| ProofError::Shape("bits"))?;
        if !target.admits(&attempt_ticket(params, &mut ShareBuffers::new(), height, models_p, &block.id())) {
            return Err(ProofError::BadPow);
        }
    }
    if block.shares.is_empty() {
        return Ok(params.start_upgrades(height, models_p.clone()));
    }
    // The shares were mined for the parent's height, on the model of the parent's slot and the dataset of that height.
    let t = slot(height - 1, k);
    let ds: &dyn Dataset = &**params.dataset_at(height - 1);
    let model_pp = &models_pp[t];
    // Shares belong to the round of the parent: headers whose parent is the
    // parent of `parent`, with its bits, evaluated on M(PP). The gradients are
    // summed in int32, so the order of the list does not matter.
    let target = share_target(parent.bits).map_err(|_| ProofError::Shape("bits of the parent"))?;
    // One part of the list per thread: each sums the gradients of its shares and stops at its first share above
    // the target. The parts are merged in list order, so the result and the share that is reported are those of
    // one pass over the list.
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(block.shares.len().div_ceil(8));
    let part = block.shares.len().div_ceil(threads.max(1));
    // A share is an attempt at the parent's height. When that attempt covers every slot, the slot of the round
    // gives its gradient to the step and the other slots only their digest.
    let combined = params.combined_at(height - 1);
    let eval = |records: &[ShareRecord]| {
        let mut sum = GradSum::new();
        let mut others = ShareBuffers::new();
        for record in records {
            let key = share_key(record, parent.parent, parent.bits);
            let ticket = if combined {
                let digests: Vec<[u8; 32]> = (0..k)
                    .map(|s| {
                        if s == t {
                            sum.add_slot(model_pp, ds, &key, s)
                        } else {
                            others.slot_digest(&models_pp[s], params.dataset_of(s, height - 2), &key, s)
                        }
                    })
                    .collect();
                combined_ticket(&digests, &key)
            } else {
                sum.add(model_pp, ds, &key)
            };
            if check && !target.admits(&ticket) {
                return Err(ProofError::BadShare(*record));
            }
        }
        Ok(sum)
    };
    let parts: Vec<Result<GradSum, ProofError>> = if threads <= 1 {
        vec![eval(&block.shares)]
    } else {
        std::thread::scope(|scope| {
            let running: Vec<_> = block.shares.chunks(part).map(|records| scope.spawn(move || eval(records))).collect();
            running.into_iter().map(|t| t.join().expect("a share thread panicked")).collect()
        })
    };
    let mut sum = GradSum::new();
    for part in parts {
        sum.merge(&part?);
    }
    // The step applies to the model of the parent's state, not the grandparent's.
    let mut next = (*models_p[t]).clone();
    sum.apply(&mut next);
    let mut models: Vec<Arc<Model>> = models_p.to_vec();
    models[t] = Arc::new(next);
    Ok(params.start_upgrades(height, models.into()))
}
