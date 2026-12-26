//! Barbatos GPU kernels written in Rust. The binary target only exists so cuda-oxide has a crate
//! to compile; the product is the cubin named in `../Cargo.toml`.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

mod common;
pub mod glimmer_ops;
pub mod glimmer_cublaslt;
pub mod glimmer_dflash2;
pub mod glimmer_fa2;

fn main() {}
