//! Dual-Motor Mathematical Coupling primitives:
//! - Level 1A: EVOI Optimal Stopping with Schmitt-trigger hysteresis & cooldown (`evoi`)
//! - Level 1B: `<8 µs` zero-alloc Precision-Weighted UTF-8 Byte-Trie KL-Barycenter (`byte_barycenter`)
//! - Level 2:  Loop-pass divergence probe & structured pass-boundary handoff (`handoff`)
//! - Level 3:  Gated Isometric Plato's Key (`2304 <-> 2048`) with diversity damping (`platos_key`)

pub mod byte_barycenter;
pub mod evoi;
pub mod handoff;
pub mod platos_key;

pub use byte_barycenter::{BarycenterCommit, ByteTrieArena};
pub use evoi::{EvoiAction, EvoiConfig, EvoiDecision, EvoiState};
pub use handoff::{HandoffPacket, HandoffResponse, LoopDivergenceProbe};
pub use platos_key::{PlatosKeyBridge, PlatosKeyGpu};
