//! Safe RAII Rust wrappers and domain-grouped FFI bindings over `barbatos_cuda.h`
//! (CUDA SM 8.6..12.0 & Apple Silicon Metal).

pub mod ffi;
pub mod graph_rust;
pub mod ptx_compat;
#[cfg(feature = "rust-kernels")]
pub mod rk;
pub mod wrappers;

pub use wrappers::*;

pub const BARBATOS_PAGE_TOKENS: usize = 16;
pub const BARBATOS_HEAD_DIM: usize = 128;
pub const BARBATOS_KV_HEADS: usize = 8;
pub const BARBATOS_Q_HEADS: usize = 24;
pub const BARBATOS_FULL_VISITS: usize = 8;
pub const BARBATOS_RES_VISITS: usize = 4;
pub const BARBATOS_RES_VEC_BYTES: usize = 36;

/// Bytes per 16-token full-attention page in FP8 (`8 visits * 2 (K,V) * 16 tok * 8 heads * 128`).
pub const BARBATOS_FP8_PAGE_BYTES: usize =
    BARBATOS_FULL_VISITS * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM; // 262,144 B (256 KiB)

/// Bytes per 16-token ResidualQuant INT2 page (`4 non-anchor visits * 2 (K,V) * 16 tok * 8 heads * 36 B`).
pub const BARBATOS_RES2_PAGE_BYTES: usize =
    BARBATOS_RES_VISITS * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_RES_VEC_BYTES; // 36,864 B (36 KiB)
