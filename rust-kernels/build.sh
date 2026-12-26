#!/usr/bin/env bash
# Compile the Rust GPU kernels to artifacts/barbatos_rk_device.cubin.
# CUDA_RUST must be a checkout of NVIDIA/cuda-rust at the revision pinned in device/Cargo.toml.
set -euo pipefail
cd "$(dirname "$0")"
: "${CUDA_RUST:=$HOME/model-tests/cuda-oxide-port/cuda-rust}"
want=$(sed -n 's/.*rev = "\([0-9a-f]*\)".*/\1/p' device/Cargo.toml | sort -u)
have=$(git -C "$CUDA_RUST" rev-parse HEAD)
[ "$want" = "$have" ] || { echo "cuda-rust is $have, want $want" >&2; exit 1; }
export PATH="/usr/local/cuda/bin:$PATH"
export LIBCLANG_PATH="${LIBCLANG_PATH:-/usr/lib/llvm-18/lib}"
export CUDA_OXIDE_BACKEND="${CUDA_OXIDE_BACKEND:-$CUDA_RUST/cuda-oxide/crates/rustc-codegen-cuda/target/x86_64-unknown-linux-gnu/debug/librustc_codegen_cuda.so}"
exec "$CUDA_RUST/cuda-oxide/target/debug/cargo-oxide" oxide build --arch "${BARBATOS_CUDA_ARCH:-sm_120a}" "$@"
