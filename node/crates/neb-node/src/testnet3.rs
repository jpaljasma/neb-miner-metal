//! Parameters and genesis block of the third test network, the rehearsal of the ticket that covers every slot
//! (spec/combined-ticket.md).
//!
//! It has the rules and the dataset file of the main network (two KEP1 slots: Kepler and TESS), so the mining
//! software of the main network runs on it unchanged up to [`COMBINED_FROM`]. From that height an attempt works on
//! both models and the coinbase names the models of the parent. The genesis block pays the reward of height 0 and
//! nothing else: there is no carry-over. Its coins have no value.

use neb_block::Header;
use neb_chain::Block;
use neb_chain::state::{ChainParams, project_share, subsidy};
use neb_chain::tx::{LOCK_MULTISIG, LOCK_SINGLE, Transaction, TxIn, TxOut};
use neb_pow::shares::SharedDataset;

use crate::mainnet;
use crate::params::{GENESIS_MINER_LOCK, POW_LIMIT_BITS, project_share_lock};

pub const NAME: &str = "testnet3";
/// The command line flag of this network.
pub const FLAG: &str = "--testnet3";
pub const DEFAULT_DATADIR: &str = "neb-testnet3-data";

/// The beacon of the main network, hashed under the tags of this network.
pub const BEACON: &str = mainnet::BEACON;

/// 2026-12-04 00:00:00 UTC: block 1 cannot be dated earlier.
pub const GENESIS_TIME: u32 = 1_796_342_400;

/// The target of the genesis block and the ASERT anchor: the pow limit, 2^236, about a million attempts per block.
/// A handful of processor cores start the chain; ASERT follows the real block times from there.
pub const GENESIS_BITS: u32 = POW_LIMIT_BITS;

/// The height from which the ticket of an attempt covers both slots and the coinbase names the models of the
/// parent (spec/combined-ticket.md).
pub const COMBINED_FROM: u32 = 200;

/// The relay of this network. It listens on its own port, next to a relay of the main network.
pub const DEFAULT_SEEDS: [&str; 1] = ["seed3.neuralenginebyte.org:3450"];

/// Coinbase witness of spec/node.md section 6.6, 44 bytes: `height (u32 LE, 0) || extranonce (8) || miner data (32)`,
/// derived from the beacon with the tags of this network.
fn genesis_witness() -> Vec<u8> {
    let tagged = |tag: &[u8]| {
        let mut hasher = blake3::Hasher::new();
        hasher.update(tag);
        hasher.update(BEACON.as_bytes());
        hasher.finalize()
    };
    let mut witness = Vec::with_capacity(44);
    witness.extend_from_slice(&0u32.to_le_bytes());
    witness.extend_from_slice(&tagged(b"neb-testnet3-extranonce").as_bytes()[..8]);
    witness.extend_from_slice(tagged(b"neb-testnet3-beacon-1").as_bytes());
    witness
}

/// The genesis block: one coinbase paying the reward of height 0 less the project share to the lock that no key
/// can unlock and the project share to the project multisig; no shares; nonce 0. Its proof of work is not checked.
pub fn genesis() -> Block {
    let reward = subsidy(0);
    let share = project_share(reward);
    let coinbase = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: [0u8; 32], prev_index: 0xFFFF_FFFF, witness: genesis_witness() }],
        outputs: vec![
            TxOut { amount: reward - share, lock_type: LOCK_SINGLE, lock_data: GENESIS_MINER_LOCK },
            TxOut { amount: share, lock_type: LOCK_MULTISIG, lock_data: project_share_lock() },
        ],
    };
    let mut block = Block {
        header: Header {
            version: 1,
            parent: [0u8; 32],
            body_root: [0u8; 32],
            time: GENESIS_TIME,
            bits: GENESIS_BITS,
            nonce: 0,
        },
        txs: vec![coinbase],
        shares: Vec::new(),
    };
    block.header.body_root = block.body_root();
    block
}

/// The chain parameters of the main network with the anchor of this genesis and the switch height.
pub fn chain_params(datasets: Vec<SharedDataset>) -> ChainParams {
    let mut params = mainnet::chain_params(datasets);
    (params.difficulty.anchor_bits, params.difficulty.anchor_time) = (GENESIS_BITS, GENESIS_TIME);
    params.combined_from = Some(COMBINED_FROM);
    params
}

/// The four-byte network magic, `BLAKE3("neb-testnet3-magic" || genesis id)[..4]` (spec/node.md section 8.2).
pub fn magic() -> [u8; 4] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"neb-testnet3-magic");
    hasher.update(&genesis().id());
    hasher.finalize().as_bytes()[..4].try_into().expect("four bytes")
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use neb_chain::ChainState;
    use neb_pow::shares::{Arch, SyntheticDataset2};

    use super::*;
    use crate::params::{self, Network};

    fn datasets() -> Vec<SharedDataset> {
        vec![Arc::new(SyntheticDataset2::new(Arch::Kep1)), Arc::new(SyntheticDataset2::new(Arch::Kep1))]
    }

    #[test]
    fn the_genesis_connects_and_the_network_is_its_own() {
        let net = Network::Testnet3.params(datasets());
        assert!(net.genesis.body_ok());
        let state = ChainState::from_genesis(net.chain.clone(), net.genesis.clone()).expect("genesis state");
        assert!(state.conservation());
        assert_eq!(state.unspent_total(), subsidy(0) as u128);
        for other in [Network::Mainnet, Network::Testnet] {
            let other = other.params(Vec::new());
            assert_ne!(net.chain_id(), other.chain_id());
            assert_ne!(net.magic, other.magic);
        }
        // the values of docs/testnet.md
        let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(&net.chain_id()), "9151b28251f8eb9938da9c22fbffd09cbbe50d519bff16efb47f2d7dd3720479");
        assert_eq!(hex(&net.magic), "3890ff85");
        assert_eq!((GENESIS_TIME, COMBINED_FROM), (1_796_342_400, 200));
        assert_ne!(Network::Testnet3.default_datadir(), Network::Mainnet.default_datadir());
        assert_ne!(Network::Testnet3.default_datadir(), params::DEFAULT_DATADIR);
    }

    // The file and the slots are those of the main network; the ticket and the coinbase change at the height.
    #[test]
    fn it_mines_the_main_network_file_and_switches_at_the_height() {
        assert_eq!(Network::Testnet3.dataset_hash(), mainnet::DATASET_HASH);
        assert_eq!(Network::Testnet3.dataset_names(), Network::Mainnet.dataset_names());
        let chain = chain_params(datasets());
        assert!(chain.upgrades.is_empty());
        assert_eq!(COMBINED_FROM % 2, 0);
        assert!(!chain.combined_at(COMBINED_FROM - 1) && chain.combined_at(COMBINED_FROM));
        assert!(!chain.commits_models_at(COMBINED_FROM - 1) && chain.commits_models_at(COMBINED_FROM));
        // the height of this network, far below the one of the main network
        assert!(
            COMBINED_FROM < mainnet::COMBINED_FROM && !mainnet::chain_params(datasets()).combined_at(COMBINED_FROM)
        );
    }

    #[test]
    fn the_flag_selects_the_network() {
        let args = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(Network::of_args(&args(&["--run", FLAG])), Network::Testnet3);
        assert_eq!(Network::of_args(&args(&["--run", "--testnet"])), Network::Testnet);
        assert_eq!(Network::of_args(&args(&["--run"])), Network::Mainnet);
    }
}
