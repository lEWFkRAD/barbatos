//! Dual-Motor Mathematical Coupling primitives:
//! - Level 1A: EVOI Optimal Stopping with Schmitt-trigger hysteresis & cooldown (`evoi`)
//! - Level 1B: `<8 µs` zero-alloc Precision-Weighted UTF-8 Byte-Trie KL-Barycenter (`byte_barycenter`)
//! - Level 3:  Gated Isometric Plato's Key (`2304 <-> 2048`) with diversity damping (`platos_key`)

pub mod byte_barycenter;
pub mod evoi;
pub mod platos_key;

pub use byte_barycenter::{BarycenterCommit, ByteTrieArena};
pub use evoi::{EvoiAction, EvoiConfig, EvoiDecision, EvoiState};
pub use platos_key::{PlatosKeyBridge, PlatosKeyGpu};
