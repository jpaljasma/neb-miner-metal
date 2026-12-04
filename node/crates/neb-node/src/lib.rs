//! The NEB node library: network parameters, the persistent chain, the
//! peer-to-peer layer (spec/node.md section 8), JSON-RPC and the work service
//! (spec/node.md section 7) and the daemon entry points.
//!
//! The consensus rules live in `neb-chain`, `neb-block`, `neb-difficulty` and
//! `neb-pow`. This crate holds no consensus rule of its own: it feeds blocks
//! to those crates and decides only local policy (peers, budgets, bans,
//! storage, ports).

pub mod addrbook;
pub mod budget;
pub mod carry;
pub mod daemon;
pub mod mainnet;
pub mod miners;
pub mod node;
pub mod p2p;
pub mod params;
pub mod resend;
pub mod rpc;
pub mod rpc_chain;
pub mod shares;
pub mod startup;
pub mod style;
pub mod testnet3;

pub use node::{BlockOutcome, Node, NodeConfig, NodeError};
pub use params::{Network, NetworkParams, testnet};
