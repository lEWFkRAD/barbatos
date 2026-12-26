# Barbatos GPU kernels in Rust

An experimental port of `cuda/src/*.cu` to Rust with
[cuda-oxide](https://github.com/NVIDIA/cuda-rust) (SIMT). The C++ kernels stay the default.

| C++ file | Rust | Entry points | State |
| --- | --- | --- | --- |
| `glimmer_ops.cu` | `device/src/glimmer_ops.rs` | 24 | bit-exact, speed parity |
| `glimmer_fa2_prefill.cu` | `device/src/glimmer_fa2.rs` | 17 | bit-exact, speed parity |
| `glimmer_cublaslt.cu` | `device/src/glimmer_cublaslt.rs` | 20 | bit-exact, speed parity; the low-row GEMV and the scale/pad/convert helpers are launched from C++ cuBLASLt entry points and still run in C++ |
| `glimmer_dflash2.cu` | `device/src/glimmer_dflash2.rs` | 19 | bit-exact, 1-9% faster per call; the matrix products inside it (cuBLASLt and dense NVFP4) stay in C++ |
| everything else | | | not started |

`barbatos_glimmer_nvfp4_fused_gate_up_swiglu_f32` launches kernels from `qwen4_nvfp4_dense.cu`, so
it stays in C++ until that file is ported.

## Layout

- `device/`: the kernels. Compiled ahead of time to one native cubin.
- `artifacts/`: build output, not committed.
- `../crates/barbatos-cuda-sys/src/rk/`: host side in Rust. It loads the embedded cubin and exposes
  functions with the same names and arguments as the C ABI.
- `../crates/barbatos-cuda-sys/src/rk/switch.rs`: picks C++ or Rust at run time.

These are separate Cargo workspaces because cuda-oxide pins its own Rust toolchain.

## Build and use

```bash
# once: a cuda-rust checkout at the revision pinned in device/Cargo.toml, with its backend built
git clone https://github.com/NVIDIA/cuda-rust && git -C cuda-rust checkout <rev>
(cd cuda-rust/cuda-oxide && cargo oxide setup)

CUDA_RUST=/path/to/cuda-rust rust-kernels/build.sh
cargo build --release -p barbatos-server --features rust-kernels
BARBATOS_RUST_KERNELS=1 barbatos ...
```

Without the feature nothing changes. With the feature but without the variable, the engine still
runs C++. The choice is fixed at startup because CUDA graphs bake in the kernels they captured.

## Prove a port

```bash
cargo test --release -p barbatos-cuda-sys --features rust-kernels --test rk_glimmer_parity -- --ignored --nocapture
cargo run  --release -p barbatos-cuda-sys --features rust-kernels --example rk_glimmer_bench
```

Every case must be bit-exact. The test runs C++ twice as a control, so a kernel that was never
deterministic is labelled as such. Benchmark only while no engine is using the GPU. Also run
`compute-sanitizer --tool memcheck`, and `--tool racecheck --kernel-name kns=<name>`
(`RK_PARITY_ONLY=<group>` keeps that short).

## Porting rules

Each of these cost real time or real bits on the first file.

1. **Load read-only global memory with `ld()`.** nvcc emits `ld.global.nc` for
   `const T* __restrict__`; cuda-oxide emits coherent loads. Match the C++ kernel per load: check
   for `.CONSTANT` on `LDG` in `nvdisasm`.
2. **Divide with `div_pos` / `rem_pos`.** Rust's zero and overflow checks add branches and caused
   register spills.
3. **Use `fmax`, not `f32::max`**, which becomes a compare and a select.
4. **Hoist loop-invariant tests by hand.** nvcc unswitches loops; cuda-oxide does not.
5. **Write `mul_add` where the C++ says `fmaf`, and `mul_rn` where a product must round alone.**
   cuda-oxide contracts more eagerly than nvcc. Read nvcc's PTX to see which one it did.
6. **Compare spills first.** `STL`/`LDL` counts from `nvdisasm -c` explain most slowdowns, and
   checking them needs no GPU.
7. **One `#[kernel]` per C++ template instantiation.** The native cubin path rejects generic
   kernels. Put the body in an `#[inline(always)]` generic function.
8. **Put a barrier between reading a shared slot and reusing it.** The C++ sampler lacks two of
   these and racecheck reports it.
9. **Expand fragment loops with a literal index** (`rep!` in `glimmer_fa2.rs`). Partly rolled loops
   index register arrays dynamically, which moves them to local memory. This alone was 5 to 11x.
10. **Launch the way the C++ does.** `Kernel::new` allows an early start (`barbatos_launch_pdl`),
    `Kernel::serial` does not (`<<<>>>`). A serially launched C++ kernel loads its inputs through the
    non-coherent cache; giving it an early start risks stale reads even with `pdl_wait`.
11. **Use the hardware encoders** (`e2m1x2_encode_hw`, `e4m3_encode_hw`) where the C++ calls
    `__nv_cvt_*`. The software versions round ties differently, and random test data never lands on a
    tie, so test ties explicitly.
12. **Do not read the block size at run time in a loop stride.** It blocks unrolling (up to 2x).
13. **Check that a sanitizer run was real.** It can print `Device not supported` and still end with a
    clean-looking summary.
14. **Test through the entry points the engine calls**, not only the kernels. A host wrapper that
    cleared nothing passed every kernel-level test.
15. **Prove the parity test can fail.** Plant a bug and watch it get caught, check that activations
    are finite, and check that discrete outputs vary. Make a failed build stop the script, or the
    previous binary runs and "passes".
