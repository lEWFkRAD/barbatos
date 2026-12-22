//! Raw `extern "C"` FFI declarations grouped by kernel domain and re-exported flatly as `ffi::*`.

pub mod dense;
pub mod device;
pub mod dflash2;
pub mod dsv41;
pub mod dsv41_dspark;
pub mod dsv41_nvfp4;
pub mod glimmer;
pub mod glimmer_cublaslt;
pub mod glimmer_fa2;
#[cfg(feature = "inkling2")]
pub mod inkling;
pub mod moe;
pub mod qwen3_embed;
pub mod qwen4;
pub mod vision;

pub use dense::*;
pub use device::*;
pub use dflash2::*;
pub use dsv41::*;
pub use dsv41_dspark::*;
pub use dsv41_nvfp4::*;
pub use glimmer::*;
pub use glimmer_cublaslt::*;
pub use glimmer_fa2::*;
#[cfg(feature = "inkling2")]
pub use inkling::*;
pub use moe::*;
pub use qwen3_embed::*;
pub use qwen4::*;
pub use vision::*;
