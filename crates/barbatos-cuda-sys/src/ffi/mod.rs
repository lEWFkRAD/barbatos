//! Raw `extern "C"` FFI declarations grouped by kernel domain and re-exported flatly as `ffi::*`.

pub mod dense;
pub mod device;
pub mod dflash2;
pub mod moe;
pub mod qwen4;
pub mod shared_ops;
pub mod vision;

pub use dense::*;
pub use device::*;
pub use dflash2::*;
pub use moe::*;
pub use qwen4::*;
pub use shared_ops::*;
pub use vision::*;
