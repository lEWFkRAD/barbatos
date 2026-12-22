//! Qwen3-Embedding native encoder (MOD-1075).
//!
//! Encode-only forward for a Qwen3 dense checkpoint (loaded via
//! barbatos-loader's qwen3_embed module), built from the existing dense
//! GEMM / RMSNorm / embedding kernels plus the small qwen3_embed kernel set
//! (QK-norm+RoPE, head split/merge, transpose, causal softmax, SwiGLU).
//!
//! Per layer: input RMSNorm -> Q/K/V BF16 GEMMs -> QK-norm + RoPE ->
//! causal attention (per-head QK^T GEMM, softmax, PV GEMM) -> O GEMM ->
//! residual -> post RMSNorm -> gate/up GEMMs -> SwiGLU -> down GEMM ->
//! residual. After the final norm, the LAST token row is the embedding
//! (the reference pools the trailing <|endoftext|> position); it is
//! L2-normalized on the host.
//!
//! v1 shape: one sequence per encode call, batch = loop in the caller.
//! Scratch buffers are grow-only and guarded by a Mutex, so one encoder
//! serves concurrent callers serially without realloc churn.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaStream, DeviceBuf};
use barbatos_loader::qwen3_embed::{
    layer_tensor, Qwen3EmbedConfig, SafetensorsSet, EMBED_TOKENS, FINAL_NORM,
};

/// v1 per-encode token cap (attention score buffer bound; see encode_tokens).
pub const MAX_ENCODE_ROWS: usize = 2048;

fn upload_bf16(set: &SafetensorsSet, name: &str, stream: &CudaStream) -> Result<DeviceBuf> {
    let bits = set.read_bf16_bits(name)?;
    let bytes: &[u8] = bytemuck_cast_u16(&bits);
    let mut buf = DeviceBuf::alloc(bytes.len())?;
    buf.copy_from_host_async(bytes, stream)?;
    Ok(buf)
}

fn upload_f32(set: &SafetensorsSet, name: &str, stream: &CudaStream) -> Result<DeviceBuf> {
    let vals = set.read_f32(name)?;
    let bytes: &[u8] = bytemuck_cast_f32(&vals);
    let mut buf = DeviceBuf::alloc(bytes.len())?;
    buf.copy_from_host_async(bytes, stream)?;
    Ok(buf)
}

// The loader returns freshly owned Vecs; reinterpret their storage as bytes
// for the upload copy. Safe: u16/f32 are plain-old-data and the Vec outlives
// the synchronous-after-stream-sync copy performed by callers at load time.
fn bytemuck_cast_u16(v: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }
}
fn bytemuck_cast_f32(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

struct LayerWeights {
    input_norm: DeviceBuf,
    post_norm: DeviceBuf,
    q_norm: DeviceBuf,
    k_norm: DeviceBuf,
    q_proj: DeviceBuf,
    k_proj: DeviceBuf,
    v_proj: DeviceBuf,
    o_proj: DeviceBuf,
    gate_proj: DeviceBuf,
    up_proj: DeviceBuf,
    down_proj: DeviceBuf,
}

pub struct Qwen3EmbedWeights {
    cfg: Qwen3EmbedConfig,
    embed: DeviceBuf,
    final_norm: DeviceBuf,
    layers: Vec<LayerWeights>,
}

impl Qwen3EmbedWeights {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = Qwen3EmbedConfig::load(dir)?;
        let set = SafetensorsSet::open(dir)?;
        let stream = CudaStream::new()?;
        let embed = upload_bf16(&set, EMBED_TOKENS, &stream)?;
        let final_norm = upload_f32(&set, FINAL_NORM, &stream)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lt = |leaf: &str| layer_tensor(i, leaf);
            layers.push(LayerWeights {
                input_norm: upload_f32(&set, &lt("input_layernorm.weight"), &stream)?,
                post_norm: upload_f32(&set, &lt("post_attention_layernorm.weight"), &stream)?,
                q_norm: upload_f32(&set, &lt("self_attn.q_norm.weight"), &stream)?,
                k_norm: upload_f32(&set, &lt("self_attn.k_norm.weight"), &stream)?,
                q_proj: upload_bf16(&set, &lt("self_attn.q_proj.weight"), &stream)?,
                k_proj: upload_bf16(&set, &lt("self_attn.k_proj.weight"), &stream)?,
                v_proj: upload_bf16(&set, &lt("self_attn.v_proj.weight"), &stream)?,
                o_proj: upload_bf16(&set, &lt("self_attn.o_proj.weight"), &stream)?,
                gate_proj: upload_bf16(&set, &lt("mlp.gate_proj.weight"), &stream)?,
                up_proj: upload_bf16(&set, &lt("mlp.up_proj.weight"), &stream)?,
                down_proj: upload_bf16(&set, &lt("mlp.down_proj.weight"), &stream)?,
            });
        }
        stream.sync()?;
        Ok(Self {
            cfg,
            embed,
            final_norm,
            layers,
        })
    }

    pub fn config(&self) -> &Qwen3EmbedConfig {
        &self.cfg
    }
}

struct Scratch {
    cap_rows: usize,
    ids: DeviceBuf,
    x: DeviceBuf,
    h: DeviceBuf,
    tmp_hidden: DeviceBuf,
    q: DeviceBuf,
    k: DeviceBuf,
    v: DeviceBuf,
    qh: DeviceBuf,
    kh: DeviceBuf,
    vh: DeviceBuf,
    scores: DeviceBuf,
    vt: DeviceBuf,
    ah: DeviceBuf,
    gate: DeviceBuf,
    up: DeviceBuf,
}

impl Scratch {
    fn new() -> Self {
        Self {
            cap_rows: 0,
            ids: DeviceBuf::alloc(0).unwrap(),
            x: DeviceBuf::alloc(0).unwrap(),
            h: DeviceBuf::alloc(0).unwrap(),
            tmp_hidden: DeviceBuf::alloc(0).unwrap(),
            q: DeviceBuf::alloc(0).unwrap(),
            k: DeviceBuf::alloc(0).unwrap(),
            v: DeviceBuf::alloc(0).unwrap(),
            qh: DeviceBuf::alloc(0).unwrap(),
            kh: DeviceBuf::alloc(0).unwrap(),
            vh: DeviceBuf::alloc(0).unwrap(),
            scores: DeviceBuf::alloc(0).unwrap(),
            vt: DeviceBuf::alloc(0).unwrap(),
            ah: DeviceBuf::alloc(0).unwrap(),
            gate: DeviceBuf::alloc(0).unwrap(),
            up: DeviceBuf::alloc(0).unwrap(),
        }
    }

    fn ensure(&mut self, cfg: &Qwen3EmbedConfig, rows: usize) -> Result<()> {
        if rows <= self.cap_rows {
            return Ok(());
        }
        let f32buf = |n: usize| DeviceBuf::alloc(n * 4);
        let hidden = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        self.ids = DeviceBuf::alloc(rows * 4)?;
        self.x = f32buf(rows * hidden)?;
        self.h = f32buf(rows * hidden)?;
        self.tmp_hidden = f32buf(rows * hidden)?;
        self.q = f32buf(rows * q_dim)?;
        self.k = f32buf(rows * kv_dim)?;
        self.v = f32buf(rows * kv_dim)?;
        self.qh = f32buf(rows * q_dim)?;
        self.kh = f32buf(rows * kv_dim)?;
        self.vh = f32buf(rows * kv_dim)?;
        self.scores = f32buf(cfg.num_attention_heads * rows * rows)?;
        self.vt = f32buf(rows * cfg.head_dim)?;
        self.ah = f32buf(rows * q_dim)?;
        self.gate = f32buf(rows * cfg.intermediate_size)?;
        self.up = f32buf(rows * cfg.intermediate_size)?;
        self.cap_rows = rows;
        Ok(())
    }
}

pub struct Qwen3Encoder {
    weights: Qwen3EmbedWeights,
    stream: CudaStream,
    scratch: Mutex<Scratch>,
}

impl Qwen3Encoder {
    pub fn load(dir: &Path) -> Result<Self> {
        Ok(Self {
            weights: Qwen3EmbedWeights::load(dir)?,
            stream: CudaStream::new()?,
            scratch: Mutex::new(Scratch::new()),
        })
    }

    pub fn dims(&self) -> usize {
        self.weights.cfg.hidden_size
    }

    pub fn config(&self) -> &Qwen3EmbedConfig {
        &self.weights.cfg
    }

    /// Encode one token sequence; returns the L2-normalized embedding of the
    /// final token position (length = hidden_size).
    ///
    /// v1 cap: [`MAX_ENCODE_ROWS`] tokens. The attention score buffer is
    /// heads * rows^2 * 4 bytes (537 MB at the cap); longer inputs must be
    /// chunked by the caller. The checkpoint itself supports 40960.
    pub fn encode_tokens(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let cfg = &self.weights.cfg;
        if token_ids.is_empty() {
            bail!("empty token sequence");
        }
        if token_ids.len() > MAX_ENCODE_ROWS {
            bail!(
                "sequence length {} exceeds the embeddings lane v1 cap of {} tokens (chunk the input)",
                token_ids.len(),
                MAX_ENCODE_ROWS
            );
        }
        if token_ids.len() > cfg.max_position_embeddings {
            bail!(
                "sequence length {} exceeds max_position_embeddings {}",
                token_ids.len(),
                cfg.max_position_embeddings
            );
        }
        let rows = token_ids.len();
        let hidden = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let hd = cfg.head_dim;
        let n_head = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let group = n_head / n_kv;
        let st = self.stream.raw();

        let mut scr = self.scratch.lock().unwrap();
        scr.ensure(cfg, rows)?;

        // Token ids -> device (i32 layout for the embed kernel).
        let ids_i32: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
        let ids_bytes: &[u8] = bytemuck_cast_i32(&ids_i32);
        scr.ids.copy_from_host_async(ids_bytes, &self.stream)?;

        // Raw device pointers for every scratch buffer, taken once: the
        // scratch lives behind a MutexGuard, so field-level borrow splitting
        // is unavailable and the FFI calls below work on pointers only.
        let ids_p = scr.ids.as_ptr() as *const i32;
        let x_p = scr.x.as_mut_ptr() as *mut f32;
        let h_p = scr.h.as_mut_ptr() as *mut f32;
        let tmp_p = scr.tmp_hidden.as_mut_ptr() as *mut f32;
        let q_p = scr.q.as_mut_ptr() as *mut f32;
        let k_p = scr.k.as_mut_ptr() as *mut f32;
        let v_p = scr.v.as_mut_ptr() as *mut f32;
        let qh_p = scr.qh.as_mut_ptr() as *mut f32;
        let kh_p = scr.kh.as_mut_ptr() as *mut f32;
        let vh_p = scr.vh.as_mut_ptr() as *mut f32;
        let scores_p = scr.scores.as_mut_ptr() as *mut f32;
        let vt_p = scr.vt.as_mut_ptr() as *mut f32;
        let ah_p = scr.ah.as_mut_ptr() as *mut f32;
        let gate_p = scr.gate.as_mut_ptr() as *mut f32;
        let up_p = scr.up.as_mut_ptr() as *mut f32;

        // Token embedding gather.
        check(unsafe {
            ffi::barbatos_embed_bf16_f32(
                self.weights.embed.as_ptr() as *const u16,
                ids_p,
                x_p,
                rows as i32,
                hidden as i32,
                st,
            )
        })?;

        let eps = cfg.rms_norm_eps;
        for layer in &self.weights.layers {
            // -- Attention block --
            check(unsafe {
                ffi::barbatos_rmsnorm_f32(
                    x_p as *const f32,
                    layer.input_norm.as_ptr() as *const f32,
                    h_p,
                    rows as i32,
                    hidden as i32,
                    eps,
                    st,
                )
            })?;
            // Q/K/V projections.
            bf16_gemm(&layer.q_proj, h_p, q_p, rows, q_dim, hidden, st)?;
            bf16_gemm(&layer.k_proj, h_p, k_p, rows, kv_dim, hidden, st)?;
            bf16_gemm(&layer.v_proj, h_p, v_p, rows, kv_dim, hidden, st)?;
            // QK-norm + RoPE in place.
            check(unsafe {
                ffi::barbatos_qwen3_qk_norm_rope_f32(
                    q_p,
                    layer.q_norm.as_ptr() as *const f32,
                    rows as i32,
                    n_head as i32,
                    hd as i32,
                    eps,
                    cfg.rope_theta,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen3_qk_norm_rope_f32(
                    k_p,
                    layer.k_norm.as_ptr() as *const f32,
                    rows as i32,
                    n_kv as i32,
                    hd as i32,
                    eps,
                    cfg.rope_theta,
                    st,
                )
            })?;
            // Head split: [rows, heads*hd] -> [heads, rows, hd]
            check(unsafe {
                ffi::barbatos_qwen3_split_heads_f32(
                    q_p as *const f32,
                    qh_p,
                    rows as i32,
                    n_head as i32,
                    hd as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen3_split_heads_f32(
                    k_p as *const f32,
                    kh_p,
                    rows as i32,
                    n_kv as i32,
                    hd as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen3_split_heads_f32(
                    v_p as *const f32,
                    vh_p,
                    rows as i32,
                    n_kv as i32,
                    hd as i32,
                    st,
                )
            })?;
            // Per-head attention.
            let head_stride = rows * hd;
            let score_stride = rows * rows;
            for hidx in 0..n_head {
                let kvh = hidx / group;
                // scores[h] = Q_h @ K_h^T  (f32_gemm: out = x @ W^T)
                check(unsafe {
                    ffi::barbatos_f32_gemm_f32(
                        kh_p.add(kvh * head_stride) as *const f32,
                        qh_p.add(hidx * head_stride) as *const f32,
                        scores_p.add(hidx * score_stride),
                        rows as i32,
                        rows as i32,
                        hd as i32,
                        st,
                    )
                })?;
            }
            check(unsafe {
                ffi::barbatos_qwen3_causal_softmax_f32(
                    scores_p,
                    n_head as i32,
                    rows as i32,
                    (1.0f64 / (hd as f64).sqrt()) as f32,
                    st,
                )
            })?;
            for hidx in 0..n_head {
                let kvh = hidx / group;
                // V_h^T [hd, rows] into vt (single-head scratch).
                check(unsafe {
                    ffi::barbatos_qwen3_transpose_f32(
                        vh_p.add(kvh * head_stride) as *const f32,
                        vt_p,
                        rows as i32,
                        hd as i32,
                        st,
                    )
                })?;
                // attn_h = P_h @ V_h = f32_gemm(w = V_h^T, x = P_h)
                check(unsafe {
                    ffi::barbatos_f32_gemm_f32(
                        vt_p as *const f32,
                        scores_p.add(hidx * score_stride) as *const f32,
                        ah_p.add(hidx * head_stride),
                        rows as i32,
                        hd as i32,
                        rows as i32,
                        st,
                    )
                })?;
            }
            // Merge heads -> [rows, q_dim], O projection, residual add.
            check(unsafe {
                ffi::barbatos_qwen3_merge_heads_f32(
                    ah_p as *const f32,
                    q_p,
                    rows as i32,
                    n_head as i32,
                    hd as i32,
                    st,
                )
            })?;
            bf16_gemm(&layer.o_proj, q_p, tmp_p, rows, hidden, q_dim, st)?;
            vec_add_ptr(x_p, tmp_p, rows * hidden, st)?;

            // -- MLP block --
            check(unsafe {
                ffi::barbatos_rmsnorm_f32(
                    x_p as *const f32,
                    layer.post_norm.as_ptr() as *const f32,
                    h_p,
                    rows as i32,
                    hidden as i32,
                    eps,
                    st,
                )
            })?;
            bf16_gemm(
                &layer.gate_proj,
                h_p,
                gate_p,
                rows,
                cfg.intermediate_size,
                hidden,
                st,
            )?;
            bf16_gemm(
                &layer.up_proj,
                h_p,
                up_p,
                rows,
                cfg.intermediate_size,
                hidden,
                st,
            )?;
            check(unsafe {
                ffi::barbatos_qwen3_swiglu_f32(
                    gate_p as *const f32,
                    up_p as *const f32,
                    gate_p,
                    (rows * cfg.intermediate_size) as i32,
                    st,
                )
            })?;
            bf16_gemm(
                &layer.down_proj,
                gate_p,
                tmp_p,
                rows,
                hidden,
                cfg.intermediate_size,
                st,
            )?;
            vec_add_ptr(x_p, tmp_p, rows * hidden, st)?;
        }

        // Final norm, then take the last row.
        check(unsafe {
            ffi::barbatos_rmsnorm_f32(
                x_p as *const f32,
                self.weights.final_norm.as_ptr() as *const f32,
                h_p,
                rows as i32,
                hidden as i32,
                eps,
                st,
            )
        })?;
        self.stream.sync()?;
        let mut out = vec![0f32; hidden];
        let out_bytes: &mut [u8] = bytemuck_cast_f32_mut(&mut out);
        scr.h
            .copy_range_to_host_async((rows - 1) * hidden * 4, out_bytes, &self.stream)?;
        self.stream.sync()?;

        // L2 normalize (reference returns normalized embeddings).
        let norm: f32 = out.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 && norm.is_finite() {
            for v in out.iter_mut() {
                *v /= norm;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use barbatos_loader::qwen3_embed::Qwen3EmbedTokenizer;

    /// GPU smoke test against the real checkpoint:
    /// QWEN3_EMBED_DIR=/path cargo test -p barbatos-core qwen3_embed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn real_checkpoint_encodes() {
        let dir_s = std::env::var("QWEN3_EMBED_DIR").expect("QWEN3_EMBED_DIR");
        let dir = Path::new(&dir_s);
        let enc = Qwen3Encoder::load(dir).unwrap();
        let tk = Qwen3EmbedTokenizer::from_dir(dir).unwrap();
        let encode = |t: &str| enc.encode_tokens(&tk.encode_for_embedding(t)).unwrap();
        let rust = encode("rust borrow checker lifetime errors");
        assert_eq!(rust.len(), 2560);
        let norm: f32 = rust.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "norm {norm}");
        assert!(rust.iter().all(|v| v.is_finite()), "non-finite values");
        let rust2 = encode("fixing a borrow checker error in the Rust server");
        let cook = encode("baking bread with yeast and flour");
        let cos = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        println!("first8: {:?}", &rust[..8]);
        println!("cos(rust, rust-code) = {:.4}", cos(&rust, &rust2));
        println!("cos(rust, cooking)   = {:.4}", cos(&rust, &cook));
        assert!(cos(&rust, &rust2) > cos(&rust, &cook));
        // Determinism.
        let again = encode("rust borrow checker lifetime errors");
        assert_eq!(rust, again);
    }
}

fn bytemuck_cast_i32(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
fn bytemuck_cast_f32_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

fn bf16_gemm(
    w: &DeviceBuf,
    x: *const f32,
    out: *mut f32,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
    st: *mut std::ffi::c_void,
) -> Result<()> {
    check(unsafe {
        ffi::barbatos_bf16_gemm_f32(
            w.as_ptr() as *const u16,
            x,
            out,
            rows as i32,
            out_dim as i32,
            in_dim as i32,
            st,
        )
    })?;
    Ok(())
}

/// a += b, elementwise over n floats (the vec_add kernel is alias-safe).
fn vec_add_ptr(
    a: *mut f32,
    b: *const f32,
    n: usize,
    st: *mut std::ffi::c_void,
) -> Result<()> {
    check(unsafe {
        ffi::barbatos_cuda_vec_add_f32(a as *const f32, b, a, n as i32, st)
    })?;
    Ok(())
}
