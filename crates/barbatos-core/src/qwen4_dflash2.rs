//! Native Blackwell SM 12.0 GPU Qwen4-35B-A3B DFlash2 Block-8 Speculative Drafter.
//!
//! Loads `RadixArk/Qwen4-35B-A3B-Dflash2` (`config.json` + `model.safetensors`, ~790 MB BF16)
//! directly onto GPU, quantizes its 5-layer dense linear weights on-GPU to 16B-aligned SoA `Q8_0`
//! (~530 MiB total VRAM), shares target `Qwen4Weights::token_embd` and `output_q8_soa`, and
//! captures the entire 5-layer block-8 draft + full-vocab head + Top-16 + rank-256 bilinear
//! candidate selector into a single Blackwell CUDA Graph (~0.5 ms / 7-token draft!).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use barbatos_cuda_sys::{check, ffi, CudaGraphExec, CudaStream, DeviceBuf, PinnedBuf};
use serde::Deserialize;

use crate::qwen4_executor::QWEN4_MAX_EXEC_ROWS;
use crate::qwen4_weights::Qwen4Weights;

static NEXT_QDF2_RUNTIME_UID: AtomicU64 = AtomicU64::new(1);
static NEXT_QDF2_SLOT_UID: AtomicU64 = AtomicU64::new(1);

pub const QDF2_WIDTH: usize = 2048;
pub const QDF2_TAPS: usize = 5;
pub const QDF2_BLOCK: usize = 8;
pub const QDF2_MAX_DRAFTS: usize = 7;
pub const QDF2_HEADS: usize = 16;
pub const QDF2_KV_HEADS: usize = 2;
pub const QDF2_HEAD_DIM: usize = 128;
pub const QDF2_DYN: usize = 512;
pub const QDF2_RANK: usize = 256;
pub const QDF2_TOPK: usize = 16;
pub const QDF2_TOP_CHUNK: usize = 4096;
pub const QDF2_RING_CAP: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4TapMode {
    /// Tap `branch_in` at `layers[l + 1].attn_hyper_connection` (layers 20, 24, 28, 32, 36 — zero extra compute).
    NextAttnHc,
    /// Tap `output_hc(h_cur)` right after layer `l` (layers 19, 23, 27, 31, 35 — MLX contract).
    OutputHc,
    /// Tap simple mean of the 4 HC streams right after layer `l`.
    HcMean,
}

impl Qwen4TapMode {
    pub fn from_env() -> Self {
        match std::env::var("BARBATOS_QWEN4_DFLASH2_TAP_MODE")
            .unwrap_or_else(|_| "next_attn_hc".to_string())
            .to_ascii_lowercase()
            .as_str()
        {
            "output_hc" | "output" => Self::OutputHc,
            "hc_mean" | "mean" => Self::HcMean,
            _ => Self::NextAttnHc,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4Dflash2SubConfig {
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: u32,
    #[serde(default = "default_selector_rank")]
    pub selector_rank: usize,
    #[serde(default = "default_selector_top_k")]
    pub selector_top_k: usize,
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
}

fn default_block_size() -> usize { 8 }
fn default_selector_rank() -> usize { 256 }
fn default_selector_top_k() -> usize { 16 }

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4Dflash2Config {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_window")]
    pub sliding_window: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub dflash_config: Qwen4Dflash2SubConfig,
}

fn default_eps() -> f32 { 1e-6 }
fn default_window() -> usize { 2048 }
fn default_rope_theta() -> f32 { 10_000_000.0 }

#[derive(Debug, Deserialize)]
struct StHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct SafetensorsView {
    file: File,
    file_len: u64,
    data_base: u64,
    tensors: HashMap<String, StHeaderEntry>,
}

impl SafetensorsView {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)
            .with_context(|| format!("opening safetensors {}", path.display()))?;
        let file_len = file
            .metadata()
            .with_context(|| format!("stat safetensors {}", path.display()))?
            .len();
        if file_len < 8 {
            bail!("safetensors {} too small", path.display());
        }
        let mut hdr_len_buf = [0u8; 8];
        file.read_exact(&mut hdr_len_buf)
            .with_context(|| format!("reading safetensors header len {}", path.display()))?;
        let header_len_u64 = u64::from_le_bytes(hdr_len_buf);
        let header_len = usize::try_from(header_len_u64)
            .map_err(|_| anyhow!("safetensors {} header len overflow", path.display()))?;
        let data_base = 8u64
            .checked_add(header_len_u64)
            .ok_or_else(|| anyhow!("safetensors {} header len overflow", path.display()))?;
        if data_base > file_len {
            bail!("safetensors {} truncated header", path.display());
        }
        let mut hdr_bytes = vec![0u8; header_len];
        file.read_exact(&mut hdr_bytes)
            .with_context(|| format!("reading safetensors header {}", path.display()))?;
        let header_json: serde_json::Value = serde_json::from_slice(&hdr_bytes)
            .with_context(|| format!("parsing safetensors header {}", path.display()))?;
        let obj = header_json
            .as_object()
            .ok_or_else(|| anyhow!("safetensors header is not JSON object"))?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let entry: StHeaderEntry = serde_json::from_value(v.clone())
                .with_context(|| format!("parsing safetensors entry {k}"))?;
            tensors.insert(k.clone(), entry);
        }
        Ok(Self {
            file,
            file_len,
            data_base,
            tensors,
        })
    }

    fn tensor_file_range(&self, name: &str) -> Result<(&StHeaderEntry, u64, usize)> {
        let e = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing Qwen4 DFlash2 tensor '{name}'"))?;
        if e.data_offsets[0] > e.data_offsets[1] {
            bail!("out-of-bounds offsets for '{name}'");
        }
        let s = self
            .data_base
            .checked_add(e.data_offsets[0] as u64)
            .ok_or_else(|| anyhow!("offset overflow for '{name}'"))?;
        let end = self
            .data_base
            .checked_add(e.data_offsets[1] as u64)
            .ok_or_else(|| anyhow!("offset overflow for '{name}'"))?;
        if end > self.file_len {
            bail!("out-of-bounds offsets for '{name}'");
        }
        let len = (end - s) as usize;
        Ok((e, s, len))
    }

    fn read_tensor(&mut self, name: &str) -> Result<(String, Vec<usize>, Vec<u8>)> {
        let (dtype, shape, off, len) = {
            let (e, off, len) = self.tensor_file_range(name)?;
            (e.dtype.clone(), e.shape.clone(), off, len)
        };
        let mut buf = vec![0u8; len];
        self.file.seek(SeekFrom::Start(off))?;
        self.file.read_exact(&mut buf)?;
        Ok((dtype, shape, buf))
    }
}

/// Zero-VRAM CPU mmap backing for DFlash2's rank-256 bilinear candidate selector codebooks
/// (`selector_pred` + `selector_succ`, 242.5 MiB BF16). Only ~60 KB of rows are touched per
/// draft step, so keeping them outside Metal's working set frees 242.5 MiB of unified VRAM!
pub struct CpuSelectorTables {
    #[cfg(unix)]
    mmap_ptr: *const u8,
    #[cfg(unix)]
    mmap_len: usize,
    #[cfg(not(unix))]
    pred_bytes: Vec<u8>,
    #[cfg(not(unix))]
    succ_bytes: Vec<u8>,
    pred_off: usize,
    succ_off: usize,
    vocab_size: usize,
}

#[cfg(unix)]
unsafe impl Send for CpuSelectorTables {}
#[cfg(unix)]
unsafe impl Sync for CpuSelectorTables {}

#[cfg(unix)]
impl Drop for CpuSelectorTables {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        if !self.mmap_ptr.is_null() && self.mmap_len > 0 {
            unsafe {
                munmap(self.mmap_ptr as *mut std::ffi::c_void, self.mmap_len);
            }
        }
    }
}

impl CpuSelectorTables {
    fn open(st: &mut SafetensorsView, vocab_size: usize) -> Result<Self> {
        let expected_bytes = vocab_size * QDF2_RANK * 2;
        let (pred_off, pred_len) = {
            let (e, off, len) = st.tensor_file_range("candidate_selector.predecessor_codebook")?;
            if e.dtype != "BF16" {
                bail!("selector_pred expected BF16, got {}", e.dtype);
            }
            if len != expected_bytes {
                bail!("selector_pred has {len} bytes, expected {expected_bytes}");
            }
            (off as usize, len)
        };
        let (succ_off, succ_len) = {
            let (e, off, len) = st.tensor_file_range("candidate_selector.successor_codebook")?;
            if e.dtype != "BF16" {
                bail!("selector_succ expected BF16, got {}", e.dtype);
            }
            if len != expected_bytes {
                bail!("selector_succ has {len} bytes, expected {expected_bytes}");
            }
            (off as usize, len)
        };
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn mmap(
                    addr: *mut std::ffi::c_void,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: i64,
                ) -> *mut std::ffi::c_void;
            }
            const PROT_READ: i32 = 1;
            const MAP_PRIVATE: i32 = 2;
            let mmap_len = usize::try_from(st.file_len)
                .map_err(|_| anyhow!("safetensors file too large to mmap"))?;
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    mmap_len,
                    PROT_READ,
                    MAP_PRIVATE,
                    st.file.as_raw_fd(),
                    0,
                )
            };
            if ptr == (!0usize as *mut std::ffi::c_void) || ptr.is_null() {
                bail!("mmap failed for DFlash2 CPU selector codebooks");
            }
            debug_assert!(pred_off + pred_len <= mmap_len && succ_off + succ_len <= mmap_len);
            Ok(Self {
                mmap_ptr: ptr as *const u8,
                mmap_len,
                pred_off,
                succ_off,
                vocab_size,
            })
        }
        #[cfg(not(unix))]
        {
            let _ = (pred_off, pred_len, succ_off, succ_len);
            let (_, _, pred_bytes) = st.read_tensor("candidate_selector.predecessor_codebook")?;
            let (_, _, succ_bytes) = st.read_tensor("candidate_selector.successor_codebook")?;
            Ok(Self {
                pred_bytes,
                succ_bytes,
                pred_off: 0,
                succ_off: 0,
                vocab_size,
            })
        }
    }

    #[inline]
    fn pred_row(&self, token_id: usize) -> &[u8] {
        let row_bytes = QDF2_RANK * 2;
        #[cfg(unix)]
        unsafe {
            let start = self.pred_off + token_id * row_bytes;
            std::slice::from_raw_parts(self.mmap_ptr.add(start), row_bytes)
        }
        #[cfg(not(unix))]
        {
            let start = token_id * row_bytes;
            &self.pred_bytes[start..start + row_bytes]
        }
    }

    #[inline]
    fn succ_row(&self, token_id: usize) -> &[u8] {
        let row_bytes = QDF2_RANK * 2;
        #[cfg(unix)]
        unsafe {
            let start = self.succ_off + token_id * row_bytes;
            std::slice::from_raw_parts(self.mmap_ptr.add(start), row_bytes)
        }
        #[cfg(not(unix))]
        {
            let start = token_id * row_bytes;
            &self.succ_bytes[start..start + row_bytes]
        }
    }

    /// Exact 1:1 CPU equivalent of `qdf2_select_kernel` (~10 us on Apple M4 Pro).
    fn select(
        &self,
        anchor_id: i32,
        cand: &[i32],
        tail_lse: &[f32],
        g: &[f32],
        n_drafts: usize,
        cap: f32,
    ) -> (Vec<u32>, Vec<f32>) {
        #[inline]
        fn softcap(v: f32, cap: f32) -> f32 {
            if cap > 0.0 {
                cap * (v / cap).tanh()
            } else {
                v
            }
        }
        #[inline]
        fn better(a: f32, ia: i32, b: f32, ib: i32) -> bool {
            a > b || (a == b && ia < ib)
        }
        #[inline]
        fn bf16_to_f32(lo: u8, hi: u8) -> f32 {
            f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16)
        }

        let vocab = self.vocab_size;
        let is_tok = |id: i32| id >= 0 && id != 0x7fff_ffff && (id as usize) < vocab;

        let mut ids_out = Vec::with_capacity(n_drafts);
        let mut conf_out = Vec::with_capacity(n_drafts);
        let mut pg = [0.0f32; QDF2_RANK];
        let mut sc = [f32::NEG_INFINITY; QDF2_TOPK];
        let mut prev_s = anchor_id;

        for d in 0..n_drafts {
            let prev = if d == 0 { anchor_id } else { prev_s };
            let g_row = &g[d * QDF2_RANK..(d + 1) * QDF2_RANK];
            if is_tok(prev) {
                let prow = self.pred_row(prev as usize);
                for k in 0..QDF2_RANK {
                    pg[k] = bf16_to_f32(prow[2 * k], prow[2 * k + 1]) * g_row[k];
                }
            } else {
                pg.fill(0.0);
            }

            let cand_row = &cand[d * 2 * QDF2_TOPK..(d + 1) * 2 * QDF2_TOPK];
            let mut bv = f32::NEG_INFINITY;
            let mut bi = 0x7fff_ffffi32;
            for w in 0..QDF2_TOPK {
                let id = cand_row[w];
                let base_logit = f32::from_bits(cand_row[QDF2_TOPK + w] as u32);
                let mut dot = 0.0f32;
                if is_tok(id) {
                    let srow = self.succ_row(id as usize);
                    for k in 0..QDF2_RANK {
                        dot = pg[k].mul_add(bf16_to_f32(srow[2 * k], srow[2 * k + 1]), dot);
                    }
                }
                let s = base_logit + dot;
                sc[w] = s;
                if better(s, id, bv, bi) {
                    bv = s;
                    bi = id;
                }
            }

            let top = softcap(bv, cap);
            let m_t = tail_lse[2 * d];
            let l_t = tail_lse[2 * d + 1];
            let (m_ref, tail_term) = if m_t.is_finite() && l_t > 0.0 {
                let mr = top.max(m_t);
                (mr, l_t * (m_t - mr).exp())
            } else {
                (top, 0.0)
            };
            let mut z16 = 0.0f32;
            for w in 0..QDF2_TOPK {
                if is_tok(cand_row[w]) {
                    z16 += (softcap(sc[w], cap) - m_ref).exp();
                }
            }
            let conf = if is_tok(bi) {
                (top - m_ref).exp() / (z16 + tail_term)
            } else {
                0.0
            };
            ids_out.push(bi.max(0) as u32);
            conf_out.push(conf);
            prev_s = bi;
        }
        (ids_out, conf_out)
    }
}

#[inline]
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    let m = (mant + 0x0000_1000) >> 13;
    if m >= 0x0400 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | (m as u16)
}

fn bf16_bytes_to_f32_vec(bytes: &[u8], dtype: &str) -> Result<Vec<f32>> {
    match dtype {
        "BF16" => {
            if bytes.len() % 2 != 0 {
                bail!("odd BF16 byte length {}", bytes.len());
            }
            let n = bytes.len() / 2;
            let mut out = Vec::with_capacity(n);
            for c in bytes.chunks_exact(2) {
                let u = u16::from_le_bytes([c[0], c[1]]);
                out.push(f32::from_bits((u as u32) << 16));
            }
            Ok(out)
        }
        "F32" => {
            if bytes.len() % 4 != 0 {
                bail!("invalid F32 byte length {}", bytes.len());
            }
            let n = bytes.len() / 4;
            let mut out = Vec::with_capacity(n);
            for c in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        other => bail!("unsupported Qwen4 DFlash2 tensor dtype '{other}'"),
    }
}

fn upload_f32(
    st: &mut SafetensorsView,
    name: &str,
    expected_elems: usize,
    stream: &CudaStream,
    total_vram: &mut u64,
) -> Result<DeviceBuf> {
    let (dtype, _shape, raw) = st.read_tensor(name)?;
    let v = bf16_bytes_to_f32_vec(&raw, &dtype)?;
    if v.len() != expected_elems {
        bail!("tensor '{name}' has {} elems, expected {expected_elems}", v.len());
    }
    let bytes = expected_elems * 4;
    let mut dev = DeviceBuf::alloc(bytes)?;
    *total_vram += bytes as u64;
    let raw_f32 = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, bytes) };
    dev.copy_from_host_async(raw_f32, stream)?;
    stream.sync()?;
    Ok(dev)
}

fn upload_bf16_raw(
    st: &mut SafetensorsView,
    name: &str,
    expected_elems: usize,
    staging: &mut Option<PinnedBuf>,
    stream: &CudaStream,
    total_vram: &mut u64,
) -> Result<DeviceBuf> {
    let (dtype, _shape, raw) = st.read_tensor(name)?;
    if dtype != "BF16" {
        bail!("tensor '{name}' expected BF16, got {dtype}");
    }
    let bytes = expected_elems * 2;
    if raw.len() != bytes {
        bail!("tensor '{name}' has {} bytes, expected {bytes}", raw.len());
    }
    let mut dev = DeviceBuf::alloc(bytes)?;
    *total_vram += bytes as u64;
    if let Some(ref mut stg) = staging {
        let chunk = stg.bytes();
        let mut off = 0usize;
        while off < bytes {
            let take = (bytes - off).min(chunk);
            stg.as_mut_slice()[..take].copy_from_slice(&raw[off..off + take]);
            dev.copy_range_h2d_async(off, &stg.as_slice()[..take], stream)?;
            stream.sync()?;
            off += take;
        }
    } else {
        dev.copy_from_host_async(&raw, stream)?;
        stream.sync()?;
    }
    Ok(dev)
}

fn upload_bf16_as_q8_soa(
    st: &mut SafetensorsView,
    name: &str,
    n_rows: usize,
    dim: usize,
    staging: &mut Option<PinnedBuf>,
    tmp_bf16: &mut Option<DeviceBuf>,
    stream: &CudaStream,
    total_vram: &mut u64,
) -> Result<DeviceBuf> {
    if dim == 0 || dim % 32 != 0 {
        bail!("tensor '{name}' dim={dim} must be a positive multiple of 32 for Q8_0 SoA");
    }
    let (dtype, shape, raw) = st.read_tensor(name)?;
    if dtype != "BF16" {
        bail!("tensor '{name}' expected BF16, got {dtype}");
    }
    if shape != [n_rows, dim] {
        bail!("tensor '{name}' shape {shape:?} != [{n_rows}, {dim}]");
    }
    let bf16_bytes = n_rows
        .checked_mul(dim)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| anyhow!("tensor '{name}' BF16 byte size overflow"))?;
    if raw.len() != bf16_bytes {
        bail!("tensor '{name}' has {} bytes, expected {bf16_bytes}", raw.len());
    }
    let q8_bytes = n_rows * (dim / 32) * 34;

    if let (Some(ref mut stg), Some(ref mut tmp)) = (staging.as_mut(), tmp_bf16.as_mut()) {
        if bf16_bytes > tmp.bytes() {
            bail!("tmp_bf16 buffer {} < {bf16_bytes} for '{name}'", tmp.bytes());
        }
        let chunk = stg.bytes();
        let mut off = 0usize;
        while off < bf16_bytes {
            let take = (bf16_bytes - off).min(chunk);
            stg.as_mut_slice()[..take].copy_from_slice(&raw[off..off + take]);
            tmp.copy_range_h2d_async(off, &stg.as_slice()[..take], stream)?;
            stream.sync()?;
            off += take;
        }
        let mut dev = DeviceBuf::alloc(q8_bytes)?;
        *total_vram += q8_bytes as u64;
        check(unsafe {
            ffi::barbatos_qdf2_quantize_bf16_to_q8_soa(
                tmp.as_ptr() as *const u16,
                dev.as_mut_ptr(),
                n_rows as i32,
                dim as i32,
                stream.raw(),
            )
        })?;
        stream.sync()?;
        return Ok(dev);
    }

    // Parallel CPU BF16 -> Q8_0 SoA quantization (avoids 72 MiB temporary GPU staging/tmp_bf16 spike on unified memory).
    let blocks_per_row = dim / 32;
    let qs_total = n_rows * dim;
    let mut soa = vec![0u8; q8_bytes];
    let (qs_all, ds_all) = soa.split_at_mut(qs_total);
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(n_rows.max(1));
    let rows_per_thread = n_rows.div_ceil(n_threads);
    std::thread::scope(|scope| {
        let mut qs_rest = qs_all;
        let mut ds_rest = ds_all;
        for t in 0..n_threads {
            let r0 = t * rows_per_thread;
            if r0 >= n_rows {
                break;
            }
            let r1 = (r0 + rows_per_thread).min(n_rows);
            let cnt = r1 - r0;
            let (qs_chunk, qs_tail) = qs_rest.split_at_mut(cnt * dim);
            let (ds_chunk, ds_tail) = ds_rest.split_at_mut(cnt * blocks_per_row * 2);
            qs_rest = qs_tail;
            ds_rest = ds_tail;
            let raw_ref = &raw[r0 * dim * 2..r1 * dim * 2];
            scope.spawn(move || {
                for lr in 0..cnt {
                    let src_row = &raw_ref[lr * dim * 2..(lr + 1) * dim * 2];
                    for b in 0..blocks_per_row {
                        let c0 = b * 32;
                        let mut vals = [0.0f32; 32];
                        let mut amax = 0.0f32;
                        for j in 0..32 {
                            let idx = (c0 + j) * 2;
                            let u = u16::from_le_bytes([src_row[idx], src_row[idx + 1]]);
                            let f = f32::from_bits((u as u32) << 16);
                            vals[j] = f;
                            let af = f.abs();
                            if af > amax {
                                amax = af;
                            }
                        }
                        let (d, inv_d) = if amax > 1e-30 {
                            (amax / 127.0, 127.0 / amax)
                        } else {
                            (0.0, 0.0)
                        };
                        let d16 = f32_to_f16_bits(d).to_le_bytes();
                        let bi = lr * blocks_per_row + b;
                        ds_chunk[bi * 2] = d16[0];
                        ds_chunk[bi * 2 + 1] = d16[1];
                        let qout = &mut qs_chunk[bi * 32..(bi + 1) * 32];
                        for j in 0..32 {
                            let q = (vals[j] * inv_d).round_ties_even().clamp(-127.0, 127.0) as i8;
                            qout[j] = q as u8;
                        }
                    }
                }
            });
        }
    });

    let mut dev = DeviceBuf::alloc(q8_bytes)?;
    *total_vram += q8_bytes as u64;
    dev.copy_from_host_async(&soa, stream)?;
    stream.sync()?;
    Ok(dev)
}

pub struct Qwen4Dflash2LayerWeights {
    pub wq: DeviceBuf,       // SoA Q8_0 [2048, 2048]
    pub wk: DeviceBuf,       // SoA Q8_0 [256, 2048]
    pub wv: DeviceBuf,       // SoA Q8_0 [256, 2048]
    pub wo: DeviceBuf,       // SoA Q8_0 [2048, 2048]
    pub gate: DeviceBuf,     // SoA Q8_0 [6144, 2048]
    pub up: DeviceBuf,       // SoA Q8_0 [6144, 2048]
    pub down: DeviceBuf,     // SoA Q8_0 [2048, 6144]
    pub conv_a: DeviceBuf,   // SoA Q8_0 [512, 2048]
    pub conv_f: DeviceBuf,   // SoA Q8_0 [512, 2048]
    pub base_a: DeviceBuf,   // F32 [4 * 2048]
    pub base_f: DeviceBuf,   // F32 [4 * 2048]
    pub attn_norm: DeviceBuf,// F32 [2048]
    pub post_norm: DeviceBuf,// F32 [2048]
    pub q_norm: DeviceBuf,   // F32 [128]
    pub k_norm: DeviceBuf,   // F32 [128]
}

pub struct Qwen4Dflash2Weights {
    pub cfg: Qwen4Dflash2Config,
    pub target_layers: [usize; QDF2_TAPS],
    pub total_vram_bytes: u64,
    pub load_elapsed_ms: u64,

    pub fc: DeviceBuf,              // SoA Q8_0 [2048, 10240]
    pub hidden_norm: DeviceBuf,     // F32 [2048]
    pub norm: DeviceBuf,            // F32 [2048]
    pub mask_vec: DeviceBuf,        // F32 [2048]
    pub selector_hidden: DeviceBuf,        // BF16 [256, 2048]
    pub selector_pred: Option<DeviceBuf>,  // GPU BF16 [248320, 256] (None when CPU-mmap selector enabled)
    pub selector_succ: Option<DeviceBuf>,  // GPU BF16 [248320, 256] (None when CPU-mmap selector enabled)
    pub cpu_selector: Option<CpuSelectorTables>,
    pub layers: Vec<Qwen4Dflash2LayerWeights>,
}

impl Qwen4Dflash2Weights {
    pub fn load(dir: &Path, target_weights: &Qwen4Weights, stream: &CudaStream) -> Result<Self> {
        let t0 = Instant::now();
        let cfg_path = dir.join("config.json");
        let cfg_str = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("reading {}", cfg_path.display()))?;
        let cfg: Qwen4Dflash2Config = serde_json::from_str(&cfg_str)
            .with_context(|| format!("parsing {}", cfg_path.display()))?;

        if cfg.hidden_size != QDF2_WIDTH
            || cfg.num_attention_heads != QDF2_HEADS
            || cfg.num_key_value_heads != QDF2_KV_HEADS
            || cfg.head_dim != QDF2_HEAD_DIM
            || cfg.dflash_config.block_size != QDF2_BLOCK
            || cfg.dflash_config.target_layer_ids.len() != QDF2_TAPS
            || cfg.dflash_config.selector_rank != QDF2_RANK
            || cfg.dflash_config.selector_top_k != QDF2_TOPK
        {
            bail!(
                "Qwen4 DFlash2 geometry mismatch in {}: H={}, heads={}/{}, D={}, block={}, taps={:?}",
                dir.display(),
                cfg.hidden_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.dflash_config.block_size,
                cfg.dflash_config.target_layer_ids
            );
        }
        let mut target_layers = [0usize; QDF2_TAPS];
        for (i, &lid) in cfg.dflash_config.target_layer_ids.iter().enumerate() {
            target_layers[i] = lid;
        }

        let mut st = SafetensorsView::open(&dir.join("model.safetensors"))?;
        let use_cpu_quant = cfg!(target_os = "macos");
        let (mut staging, mut tmp_bf16) = if use_cpu_quant {
            (None, None)
        } else {
            let max_bf16_elems =
                (QDF2_WIDTH * (QDF2_TAPS * QDF2_WIDTH)).max(cfg.intermediate_size * QDF2_WIDTH);
            (
                Some(PinnedBuf::alloc(32 * 1024 * 1024)?),
                Some(DeviceBuf::alloc(max_bf16_elems * 2)?),
            )
        };
        let mut total_vram = 0u64;

        let fc = upload_bf16_as_q8_soa(
            &mut st,
            "fc.weight",
            QDF2_WIDTH,
            QDF2_TAPS * QDF2_WIDTH,
            &mut staging,
            &mut tmp_bf16,
            stream,
            &mut total_vram,
        )?;
        let hidden_norm =
            upload_f32(&mut st, "hidden_norm.weight", QDF2_WIDTH, stream, &mut total_vram)?;
        let norm = upload_f32(&mut st, "norm.weight", QDF2_WIDTH, stream, &mut total_vram)?;
        let selector_hidden = upload_bf16_raw(
            &mut st,
            "candidate_selector.hidden_projection.weight",
            QDF2_RANK * QDF2_WIDTH,
            &mut staging,
            stream,
            &mut total_vram,
        )?;
        let use_cpu_select = std::env::var("BARBATOS_QWEN4_DFLASH2_CPU_SELECT")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(cfg!(target_os = "macos"));
        let (selector_pred, selector_succ, cpu_selector) = if use_cpu_select {
            let cpu = CpuSelectorTables::open(&mut st, cfg.vocab_size)?;
            (None, None, Some(cpu))
        } else {
            let pred = upload_bf16_raw(
                &mut st,
                "candidate_selector.predecessor_codebook",
                cfg.vocab_size * QDF2_RANK,
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            let succ = upload_bf16_raw(
                &mut st,
                "candidate_selector.successor_codebook",
                cfg.vocab_size * QDF2_RANK,
                &mut staging,
                stream,
                &mut total_vram,
            )?;
            (Some(pred), Some(succ), None)
        };

        let n_ff = cfg.intermediate_size;
        let q_dim = QDF2_HEADS * QDF2_HEAD_DIM;
        let kv_dim = QDF2_KV_HEADS * QDF2_HEAD_DIM;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            layers.push(Qwen4Dflash2LayerWeights {
                wq: upload_bf16_as_q8_soa(&mut st, &format!("{p}.self_attn.q_proj.weight"), q_dim, QDF2_WIDTH, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                wk: upload_bf16_as_q8_soa(&mut st, &format!("{p}.self_attn.k_proj.weight"), kv_dim, QDF2_WIDTH, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                wv: upload_bf16_as_q8_soa(&mut st, &format!("{p}.self_attn.v_proj.weight"), kv_dim, QDF2_WIDTH, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                wo: upload_bf16_as_q8_soa(&mut st, &format!("{p}.self_attn.o_proj.weight"), QDF2_WIDTH, q_dim, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                gate: upload_bf16_as_q8_soa(&mut st, &format!("{p}.mlp.gate_proj.weight"), n_ff, QDF2_WIDTH, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                up: upload_bf16_as_q8_soa(&mut st, &format!("{p}.mlp.up_proj.weight"), n_ff, QDF2_WIDTH, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                down: upload_bf16_as_q8_soa(&mut st, &format!("{p}.mlp.down_proj.weight"), QDF2_WIDTH, n_ff, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                conv_a: upload_bf16_as_q8_soa(&mut st, &format!("{p}.attention_conv.kernel_projection.weight"), QDF2_DYN, QDF2_WIDTH, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                conv_f: upload_bf16_as_q8_soa(&mut st, &format!("{p}.mlp_conv.kernel_projection.weight"), QDF2_DYN, QDF2_WIDTH, &mut staging, &mut tmp_bf16, stream, &mut total_vram)?,
                base_a: upload_f32(&mut st, &format!("{p}.attention_conv.base_kernel"), 4 * QDF2_WIDTH, stream, &mut total_vram)?,
                base_f: upload_f32(&mut st, &format!("{p}.mlp_conv.base_kernel"), 4 * QDF2_WIDTH, stream, &mut total_vram)?,
                attn_norm: upload_f32(&mut st, &format!("{p}.input_layernorm.weight"), QDF2_WIDTH, stream, &mut total_vram)?,
                post_norm: upload_f32(&mut st, &format!("{p}.post_attention_layernorm.weight"), QDF2_WIDTH, stream, &mut total_vram)?,
                q_norm: upload_f32(&mut st, &format!("{p}.self_attn.q_norm.weight"), QDF2_HEAD_DIM, stream, &mut total_vram)?,
                k_norm: upload_f32(&mut st, &format!("{p}.self_attn.k_norm.weight"), QDF2_HEAD_DIM, stream, &mut total_vram)?,
            });
        }

        let mut mask_vec = DeviceBuf::alloc(QDF2_WIDTH * 4)?;
        total_vram += (QDF2_WIDTH * 4) as u64;
        if let Some(ref te_dev) = target_weights.token_embd {
            check(unsafe {
                ffi::barbatos_qdf2_make_mask(
                    te_dev.as_ptr() as *const u16,
                    cfg.dflash_config.mask_token_id as i32,
                    mask_vec.as_mut_ptr() as *mut f32,
                    stream.raw(),
                )
            })?;
        } else {
            let mut host_mask = vec![0.0f32; QDF2_WIDTH];
            target_weights
                .pack
                .read_token_embd_rows_f32(&[cfg.dflash_config.mask_token_id], &mut host_mask)?;
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(host_mask.as_ptr() as *const u8, QDF2_WIDTH * 4)
            };
            mask_vec.copy_from_host_async(bytes, stream)?;
        }
        stream.sync()?;

        Ok(Self {
            cfg,
            target_layers,
            total_vram_bytes: total_vram,
            load_elapsed_ms: t0.elapsed().as_millis() as u64,
            fc,
            hidden_norm,
            norm,
            mask_vec,
            selector_hidden,
            selector_pred,
            selector_succ,
            cpu_selector,
            layers,
        })
    }
}

struct Qdf2RingSnap {
    k_ring: Vec<DeviceBuf>,
    v_ring: Vec<DeviceBuf>,
    lo: i64,
    hi: i64,
    pos: usize,
}

/// Per-slot 5-layer FP16 sliding-window KV ring (~20 MiB VRAM total!).
pub struct Qwen4Dflash2SlotState {
    pub slot_uid: u64,
    pub cap: usize,
    pub k_ring: Vec<DeviceBuf>,
    pub v_ring: Vec<DeviceBuf>,
    pub lo: i64,
    pub hi: i64,
    /// Optional system-prompt prefix snapshot of this slot's KV ring (~20 MiB) so warm prefix hits stay spec-hot!
    prefix_snap: Option<Qdf2RingSnap>,
    /// Separate rolling conversation prefix snapshot so `save_conv_snap` never clobbers `prefix_snap`!
    conv_snap: Option<Qdf2RingSnap>,
}

impl Qwen4Dflash2SlotState {
    pub fn alloc(n_layers: usize, stream: &CudaStream) -> Result<Self> {
        let cap = QDF2_RING_CAP;
        let ring_bytes = cap * QDF2_KV_HEADS * QDF2_HEAD_DIM * 2;
        let mut k_ring = Vec::with_capacity(n_layers);
        let mut v_ring = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let mut k = DeviceBuf::alloc(ring_bytes)?;
            let mut v = DeviceBuf::alloc(ring_bytes)?;
            k.zero_async(stream)?;
            v.zero_async(stream)?;
            k_ring.push(k);
            v_ring.push(v);
        }
        stream.sync()?;
        Ok(Self {
            slot_uid: NEXT_QDF2_SLOT_UID.fetch_add(1, Ordering::Relaxed),
            cap,
            k_ring,
            v_ring,
            lo: 0,
            hi: 0,
            prefix_snap: None,
            conv_snap: None,
        })
    }

    pub fn identity_key(&self) -> u64 {
        self.k_ring.first().map(|b| b.device_addr()).unwrap_or(0)
    }

    pub fn reset(&mut self) {
        self.lo = 0;
        self.hi = 0;
    }

    pub fn invalidate_snaps(&mut self) {
        if let Some(ref mut s) = self.prefix_snap {
            s.pos = 0;
        }
        if let Some(ref mut s) = self.conv_snap {
            s.pos = 0;
        }
    }

    pub fn invalidate_conv_snap(&mut self) {
        if let Some(ref mut s) = self.conv_snap {
            s.pos = 0;
        }
    }

    pub fn note(&mut self, pos0: usize, rows: usize) {
        if rows == 0 {
            return;
        }
        let cap = self.cap as i64;
        let p0 = pos0 as i64;
        let end = p0 + rows as i64;
        let start = if rows as i64 > cap { end - cap } else { p0 };
        if p0 == 0 || start > self.hi || end < self.lo {
            self.lo = start;
        } else {
            self.lo = self.lo.min(start).max(end - cap);
        }
        self.hi = end;
    }

    pub fn truncate_hi(&mut self, new_hi: usize) {
        let nh = new_hi as i64;
        if nh < self.hi {
            self.hi = nh;
            if self.lo > self.hi {
                self.lo = self.hi;
            }
        }
    }

    pub fn can_draft(&self, pos: usize) -> bool {
        let p = pos as i64;
        let has_ctx = self.lo == 0 || (self.hi - self.lo) >= 64;
        has_ctx && p >= 1 && p - 1 < self.hi && p - 1 >= self.lo
    }

    fn save_ring_snap(
        target: &mut Option<Qdf2RingSnap>,
        k_ring: &[DeviceBuf],
        v_ring: &[DeviceBuf],
        lo: i64,
        hi: i64,
        snap_pos: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if snap_pos == 0 {
            return Ok(());
        }
        if target.is_none() {
            let mut ks = Vec::with_capacity(k_ring.len());
            let mut vs = Vec::with_capacity(v_ring.len());
            for (k, v) in k_ring.iter().zip(v_ring.iter()) {
                ks.push(DeviceBuf::alloc(k.bytes())?);
                vs.push(DeviceBuf::alloc(v.bytes())?);
            }
            *target = Some(Qdf2RingSnap {
                k_ring: ks,
                v_ring: vs,
                lo,
                hi,
                pos: snap_pos,
            });
        }
        let snap = target.as_mut().unwrap();
        for (dst, src) in snap.k_ring.iter_mut().zip(k_ring.iter()) {
            dst.copy_from_device_async(src, stream)?;
        }
        for (dst, src) in snap.v_ring.iter_mut().zip(v_ring.iter()) {
            dst.copy_from_device_async(src, stream)?;
        }
        snap.lo = lo;
        snap.hi = hi;
        snap.pos = snap_pos;
        Ok(())
    }

    fn restore_ring_snap(
        src_snap: &Option<Qdf2RingSnap>,
        k_ring: &mut [DeviceBuf],
        v_ring: &mut [DeviceBuf],
        lo: &mut i64,
        hi: &mut i64,
        expected_pos: usize,
        stream: &CudaStream,
    ) -> Result<bool> {
        let Some(ref snap) = src_snap else {
            return Ok(false);
        };
        if snap.pos == 0 || snap.pos != expected_pos {
            return Ok(false);
        }
        for (dst, src) in k_ring.iter_mut().zip(snap.k_ring.iter()) {
            dst.copy_from_device_async(src, stream)?;
        }
        for (dst, src) in v_ring.iter_mut().zip(snap.v_ring.iter()) {
            dst.copy_from_device_async(src, stream)?;
        }
        *lo = snap.lo;
        *hi = snap.hi;
        Ok(true)
    }

    pub fn save_prefix_snap(&mut self, snap_pos: usize, stream: &CudaStream) -> Result<()> {
        Self::save_ring_snap(
            &mut self.prefix_snap,
            &self.k_ring,
            &self.v_ring,
            self.lo,
            self.hi,
            snap_pos,
            stream,
        )
    }

    pub fn restore_prefix_snap(&mut self, expected_pos: usize, stream: &CudaStream) -> Result<bool> {
        Self::restore_ring_snap(
            &self.prefix_snap,
            &mut self.k_ring,
            &mut self.v_ring,
            &mut self.lo,
            &mut self.hi,
            expected_pos,
            stream,
        )
    }

    pub fn save_conv_snap(&mut self, snap_pos: usize, stream: &CudaStream) -> Result<()> {
        Self::save_ring_snap(
            &mut self.conv_snap,
            &self.k_ring,
            &self.v_ring,
            self.lo,
            self.hi,
            snap_pos,
            stream,
        )
    }

    pub fn restore_conv_snap(&mut self, expected_pos: usize, stream: &CudaStream) -> Result<bool> {
        Self::restore_ring_snap(
            &self.conv_snap,
            &mut self.k_ring,
            &mut self.v_ring,
            &mut self.lo,
            &mut self.hi,
            expected_pos,
            stream,
        )
    }
}

/// GPU-resident Qwen4 DFlash2 speculative engine with CUDA Graph capture.
pub struct Qwen4Dflash2Runtime {
    pub dflash2_uid: u64,
    pub weights: Qwen4Dflash2Weights,
    pub tap_mode: Qwen4TapMode,
    pub tap_first_pass: bool,
    max_exec_rows: usize,
    /// Target tap capture buffer `[5, max_exec_rows, 2048]` FP32.
    pub tap_buf: DeviceBuf,

    // Context commit scratch
    tap_q8: DeviceBuf, // [QWEN4_MAX_EXEC_ROWS, 320] SmemQ8_1
    c_raw: DeviceBuf,  // [QWEN4_MAX_EXEC_ROWS, 2048] F32

    // Block-8 draft scratch
    x: DeviceBuf,       // [8, 2048] F32
    xn: DeviceBuf,      // [8, 2048] F32
    z: DeviceBuf,       // [8, 2048] F32
    dyn_buf: DeviceBuf, // [8, 512] F32
    q: DeviceBuf,       // [8, 2048] F32
    q_rot: DeviceBuf,   // [8, 2048] F32
    kb: DeviceBuf,      // [QWEN4_MAX_EXEC_ROWS, 256] F32
    vb: DeviceBuf,      // [QWEN4_MAX_EXEC_ROWS, 256] F32
    mlp_h: DeviceBuf,   // [8, 6144] F32
    act_q8: DeviceBuf,  // [QWEN4_MAX_EXEC_ROWS, max_q8_blocks] SmemQ8_1
    hd: DeviceBuf,      // [7, 2048] F32
    g: DeviceBuf,       // [7, 256] F32
    logits: DeviceBuf,  // [7, 248320] F32
    top_scr: DeviceBuf, // [7, chunks, 17] float2
    cand: DeviceBuf,    // [7, 32] i32
    tail_lse: DeviceBuf,// [7, 2] f32

    // Device I/O
    meta_dev: DeviceBuf,         // [3] i32: {anchor_id, pos0, lo}
    anchor_embd_bf16: DeviceBuf, // [2048] u16: 1-row fallback when target token_embd is Q8_0/CPU
    anchor_zero_meta: DeviceBuf, // [1] i32 = 0 for indexing anchor_embd_bf16[0]
    ids_dev: DeviceBuf,          // [7] i32
    conf_dev: DeviceBuf,         // [7] f32

    // Optional L2-resident 32K Q8_0 SoA draft head (68 MiB -> fits in Blackwell's 96 MB L2!)
    draft_head_q8_soa: Option<(DeviceBuf, usize)>,
    draft_head_init_done: bool,

    // Full-block draft CUDA Graphs keyed by `(slot_uid, slot_identity_key, n_drafts)`
    draft_graphs: HashMap<(u64, u64, usize), CudaGraphExec>,
    pub graph_captures: u64,
    pub graph_replays: u64,
    pub total_steps: u64,
    pub total_accepted_tokens: u64,
}

impl Qwen4Dflash2Runtime {
    pub fn new(weights: Qwen4Dflash2Weights) -> Result<Self> {
        Self::new_with_max_rows(weights, QWEN4_MAX_EXEC_ROWS)
    }

    pub fn new_with_max_rows(weights: Qwen4Dflash2Weights, max_exec_rows: usize) -> Result<Self> {
        let max_rows = max_exec_rows.clamp(QDF2_BLOCK, QWEN4_MAX_EXEC_ROWS);
        let n_ff = weights.cfg.intermediate_size;
        let n_vocab = weights.cfg.vocab_size;
        let chunks = n_vocab.div_ceil(QDF2_TOP_CHUNK);
        let max_q8_blocks = (n_ff / 32).max(QDF2_WIDTH / 32);

        let tap_buf = DeviceBuf::alloc(QDF2_TAPS * max_rows * QDF2_WIDTH * 4)?;
        let tap_q8 = DeviceBuf::alloc(max_rows * (QDF2_TAPS * QDF2_WIDTH / 32) * 48)?;
        let c_raw = DeviceBuf::alloc(max_rows * QDF2_WIDTH * 4)?;

        let x = DeviceBuf::alloc(QDF2_BLOCK * QDF2_WIDTH * 4)?;
        let xn = DeviceBuf::alloc(QDF2_BLOCK * QDF2_WIDTH * 4)?;
        let z = DeviceBuf::alloc(QDF2_BLOCK * QDF2_WIDTH * 4)?;
        let dyn_buf = DeviceBuf::alloc(QDF2_BLOCK * QDF2_DYN * 4)?;
        let q = DeviceBuf::alloc(QDF2_BLOCK * (QDF2_HEADS * QDF2_HEAD_DIM) * 4)?;
        let q_rot = DeviceBuf::alloc(QDF2_BLOCK * (QDF2_HEADS * QDF2_HEAD_DIM) * 4)?;
        let kb = DeviceBuf::alloc(max_rows * (QDF2_KV_HEADS * QDF2_HEAD_DIM) * 4)?;
        let vb = DeviceBuf::alloc(max_rows * (QDF2_KV_HEADS * QDF2_HEAD_DIM) * 4)?;
        let mlp_h = DeviceBuf::alloc(QDF2_BLOCK * n_ff * 4)?;
        let act_q8 = DeviceBuf::alloc(max_rows * max_q8_blocks * 48)?;
        let hd = DeviceBuf::alloc(QDF2_MAX_DRAFTS * QDF2_WIDTH * 4)?;
        let g = DeviceBuf::alloc(QDF2_MAX_DRAFTS * QDF2_RANK * 4)?;
        let logits = DeviceBuf::alloc(QDF2_MAX_DRAFTS * n_vocab * 4)?;
        let top_scr = DeviceBuf::alloc(QDF2_MAX_DRAFTS * chunks * (QDF2_TOPK + 1) * 8)?;
        let cand = DeviceBuf::alloc(QDF2_MAX_DRAFTS * 2 * QDF2_TOPK * 4)?;
        let tail_lse = DeviceBuf::alloc(QDF2_MAX_DRAFTS * 2 * 4)?;
        let meta_dev = DeviceBuf::alloc(3 * 4)?;
        let anchor_embd_bf16 = DeviceBuf::alloc(QDF2_WIDTH * 2)?;
        let anchor_zero_meta = DeviceBuf::alloc(4)?;
        let ids_dev = DeviceBuf::alloc(QDF2_MAX_DRAFTS * 4)?;
        let conf_dev = DeviceBuf::alloc(QDF2_MAX_DRAFTS * 4)?;

        let tap_first_pass = std::env::var("BARBATOS_QWEN4_DFLASH2_TAP_PASS")
            .map(|v| v.eq_ignore_ascii_case("first") || v == "0")
            .unwrap_or(false);

        Ok(Self {
            dflash2_uid: NEXT_QDF2_RUNTIME_UID.fetch_add(1, Ordering::Relaxed),
            weights,
            tap_mode: Qwen4TapMode::from_env(),
            tap_first_pass,
            max_exec_rows: max_rows,
            tap_buf,
            tap_q8,
            c_raw,
            x,
            xn,
            z,
            dyn_buf,
            q,
            q_rot,
            kb,
            vb,
            mlp_h,
            act_q8,
            hd,
            g,
            logits,
            top_scr,
            cand,
            tail_lse,
            meta_dev,
            anchor_embd_bf16,
            anchor_zero_meta,
            ids_dev,
            conf_dev,
            draft_head_q8_soa: None,
            draft_head_init_done: false,
            draft_graphs: HashMap::new(),
            graph_captures: 0,
            graph_replays: 0,
            total_steps: 0,
            total_accepted_tokens: 0,
        })
    }

    pub fn tap_slot_ptr(&mut self, tap_idx: usize) -> *mut f32 {
        assert!(
            tap_idx < QDF2_TAPS,
            "DFlash2 tap_idx {tap_idx} out of bounds (QDF2_TAPS={QDF2_TAPS})"
        );
        unsafe {
            (self.tap_buf.as_mut_ptr() as *mut f32)
                .add(tap_idx * self.max_exec_rows * QDF2_WIDTH)
        }
    }

    /// Commit `rows` accepted target taps (starting at `row0` in `self.tap_buf`, sequence positions
    /// `pos0..pos0+rows`) into `df2_slot`'s 5-layer FP16 KV rings.
    pub fn commit_taps(
        &mut self,
        df2_slot: &mut Qwen4Dflash2SlotState,
        row0: usize,
        rows: usize,
        pos0: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let row_end = row0
            .checked_add(rows)
            .ok_or_else(|| anyhow!("DFlash2 commit_taps overflow: row0={row0} + rows={rows}"))?;
        if row_end > self.max_exec_rows {
            bail!(
                "DFlash2 commit_taps out of bounds: row0={row0} + rows={rows} > max_exec_rows ({})",
                self.max_exec_rows
            );
        }
        let st = stream.raw();
        let eps = self.weights.cfg.rms_norm_eps;
        let rope_theta = self.weights.cfg.rope_theta;
        let kv_dim = (QDF2_KV_HEADS * QDF2_HEAD_DIM) as i32;

        check(unsafe {
            ffi::barbatos_qdf2_pack_taps_q8_1(
                self.tap_buf.as_ptr() as *const f32,
                self.max_exec_rows as i32,
                row0 as i32,
                rows as i32,
                self.tap_q8.as_mut_ptr(),
                st,
            )
        })?;

        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                self.weights.fc.as_ptr(),
                self.tap_q8.as_ptr(),
                self.c_raw.as_mut_ptr() as *mut f32,
                rows as i32,
                QDF2_WIDTH as i32,
                (QDF2_TAPS * QDF2_WIDTH) as i32,
                st,
            )
        })?;

        check(unsafe {
            ffi::barbatos_rmsnorm_multi_f32(
                self.c_raw.as_ptr() as *const f32,
                self.weights.hidden_norm.as_ptr() as *const f32,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                self.act_q8.as_mut_ptr(),
                1,
                rows as i32,
                QDF2_WIDTH as i32,
                eps,
                st,
            )
        })?;

        for l in 0..self.weights.layers.len() {
            let lw = &self.weights.layers[l];
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    lw.wk.as_ptr(),
                    self.kb.as_mut_ptr() as *mut f32,
                    kv_dim,
                    lw.wv.as_ptr(),
                    self.vb.as_mut_ptr() as *mut f32,
                    kv_dim,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    self.act_q8.as_ptr(),
                    rows as i32,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;

            check(unsafe {
                ffi::barbatos_qdf2_kv_commit(
                    self.kb.as_ptr() as *const f32,
                    self.vb.as_ptr() as *const f32,
                    lw.k_norm.as_ptr() as *const f32,
                    eps,
                    rope_theta,
                    pos0 as i32,
                    rows as i32,
                    df2_slot.k_ring[l].as_mut_ptr() as *mut u16,
                    df2_slot.v_ring[l].as_mut_ptr() as *mut u16,
                    df2_slot.cap as i32,
                    st,
                )
            })?;
        }
        df2_slot.note(pos0, rows);
        Ok(())
    }

    fn launch_draft_kernels(
        &mut self,
        df2_slot: &mut Qwen4Dflash2SlotState,
        n_drafts: usize,
        target_weights: &Qwen4Weights,
        stream: &CudaStream,
    ) -> Result<()> {
        let st = stream.raw();
        let eps = self.weights.cfg.rms_norm_eps;
        let rope_theta = self.weights.cfg.rope_theta;
        let window = self.weights.cfg.sliding_window as i32;
        let n_ff = self.weights.cfg.intermediate_size as i32;
        let n_vocab = self.weights.cfg.vocab_size as i32;
        let cap = self.weights.cfg.dflash_config.final_logit_softcapping.unwrap_or(0.0);
        let q_dim = (QDF2_HEADS * QDF2_HEAD_DIM) as i32;
        let kv_dim = (QDF2_KV_HEADS * QDF2_HEAD_DIM) as i32;
        let blk = QDF2_BLOCK as i32;
        let ring_cap = df2_slot.cap as i32;

        let (te_ptr, te_meta_ptr) = if let Some(ref te_dev) = target_weights.token_embd {
            (
                te_dev.as_ptr() as *const u16,
                self.meta_dev.as_ptr() as *const i32,
            )
        } else {
            (
                self.anchor_embd_bf16.as_ptr() as *const u16,
                self.anchor_zero_meta.as_ptr() as *const i32,
            )
        };
        check(unsafe {
            ffi::barbatos_qdf2_block_inputs_norm_q8(
                te_ptr,
                te_meta_ptr,
                self.weights.mask_vec.as_ptr() as *const f32,
                self.weights.layers[0].attn_norm.as_ptr() as *const f32,
                eps,
                self.x.as_mut_ptr() as *mut f32,
                self.xn.as_mut_ptr() as *mut f32,
                self.act_q8.as_mut_ptr(),
                st,
            )
        })?;

        let n_layers = self.weights.layers.len();
        for l in 0..n_layers {
            let lw = &self.weights.layers[l];

            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    lw.conv_a.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.dyn_buf.as_mut_ptr() as *mut f32,
                    blk,
                    QDF2_DYN as i32,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qdf2_conv2_pre_q8(
                    self.xn.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_a.as_ptr() as *const f32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;

            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    lw.wq.as_ptr(),
                    self.q.as_mut_ptr() as *mut f32,
                    q_dim,
                    lw.wk.as_ptr(),
                    self.kb.as_mut_ptr() as *mut f32,
                    kv_dim,
                    lw.wv.as_ptr(),
                    self.vb.as_mut_ptr() as *mut f32,
                    kv_dim,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    self.act_q8.as_ptr(),
                    blk,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;

            check(unsafe {
                ffi::barbatos_qdf2_block_qk_prep(
                    self.q.as_ptr() as *const f32,
                    self.kb.as_ptr() as *const f32,
                    self.vb.as_ptr() as *const f32,
                    lw.q_norm.as_ptr() as *const f32,
                    lw.k_norm.as_ptr() as *const f32,
                    eps,
                    rope_theta,
                    self.meta_dev.as_ptr() as *const i32,
                    self.q_rot.as_mut_ptr() as *mut f32,
                    df2_slot.k_ring[l].as_mut_ptr() as *mut u16,
                    df2_slot.v_ring[l].as_mut_ptr() as *mut u16,
                    ring_cap,
                    st,
                )
            })?;

            check(unsafe {
                ffi::barbatos_qdf2_block_attn_q8(
                    self.q_rot.as_ptr() as *const f32,
                    df2_slot.k_ring[l].as_ptr() as *const u16,
                    df2_slot.v_ring[l].as_ptr() as *const u16,
                    self.meta_dev.as_ptr() as *const i32,
                    ring_cap,
                    window,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;

            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    lw.wo.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.z.as_mut_ptr() as *mut f32,
                    blk,
                    QDF2_WIDTH as i32,
                    q_dim,
                    st,
                )
            })?;

            check(unsafe {
                ffi::barbatos_qdf2_conv2_post_add_norm_q8(
                    self.z.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_a.as_ptr() as *const f32,
                    self.x.as_mut_ptr() as *mut f32,
                    lw.post_norm.as_ptr() as *const f32,
                    eps,
                    self.xn.as_mut_ptr() as *mut f32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;

            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    lw.conv_f.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.dyn_buf.as_mut_ptr() as *mut f32,
                    blk,
                    QDF2_DYN as i32,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qdf2_conv2_pre_q8(
                    self.xn.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_f.as_ptr() as *const f32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;

            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    lw.gate.as_ptr(),
                    lw.up.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.mlp_h.as_mut_ptr() as *mut f32,
                    blk,
                    n_ff,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    self.mlp_h.as_ptr() as *const f32,
                    self.act_q8.as_mut_ptr(),
                    blk,
                    n_ff,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    lw.down.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.z.as_mut_ptr() as *mut f32,
                    blk,
                    QDF2_WIDTH as i32,
                    n_ff,
                    st,
                )
            })?;

            let next_norm_ptr = if l + 1 < n_layers {
                self.weights.layers[l + 1].attn_norm.as_ptr() as *const f32
            } else {
                std::ptr::null()
            };
            check(unsafe {
                ffi::barbatos_qdf2_conv2_post_add_norm_q8(
                    self.z.as_ptr() as *const f32,
                    self.dyn_buf.as_ptr() as *const f32,
                    lw.base_f.as_ptr() as *const f32,
                    self.x.as_mut_ptr() as *mut f32,
                    next_norm_ptr,
                    eps,
                    self.xn.as_mut_ptr() as *mut f32,
                    self.act_q8.as_mut_ptr(),
                    st,
                )
            })?;
        }

        let nd = n_drafts as i32;
        let use_q8_head = target_weights.output_q8_soa.is_some();
        check(unsafe {
            ffi::barbatos_qdf2_norm_draft_rows(
                self.x.as_ptr() as *const f32,
                self.weights.norm.as_ptr() as *const f32,
                eps,
                nd,
                self.hd.as_mut_ptr() as *mut f32,
                if use_q8_head { self.act_q8.as_mut_ptr() } else { std::ptr::null_mut() },
                st,
            )
        })?;

        let mut head_vocab = n_vocab;
        if let Some((ref draft_q8, dv)) = self.draft_head_q8_soa {
            head_vocab = dv as i32;
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    draft_q8.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.logits.as_mut_ptr() as *mut f32,
                    nd,
                    head_vocab,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
        } else if let Some(ref out_q8) = target_weights.output_q8_soa {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    out_q8.as_ptr(),
                    self.act_q8.as_ptr(),
                    self.logits.as_mut_ptr() as *mut f32,
                    nd,
                    n_vocab,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
        } else if let Some(ref out_bf) = target_weights.output {
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    out_bf.as_ptr() as *const u16,
                    self.hd.as_ptr() as *const f32,
                    self.logits.as_mut_ptr() as *mut f32,
                    nd,
                    n_vocab,
                    QDF2_WIDTH as i32,
                    st,
                )
            })?;
        }

        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                self.weights.selector_hidden.as_ptr() as *const u16,
                self.hd.as_ptr() as *const f32,
                self.g.as_mut_ptr() as *mut f32,
                nd,
                QDF2_RANK as i32,
                QDF2_WIDTH as i32,
                st,
            )
        })?;

        check(unsafe {
            ffi::barbatos_qdf2_top16(
                self.logits.as_ptr() as *const f32,
                nd,
                head_vocab,
                cap,
                self.top_scr.as_mut_ptr(),
                self.cand.as_mut_ptr() as *mut i32,
                self.tail_lse.as_mut_ptr() as *mut f32,
                st,
            )
        })?;

        if let (Some(ref pred), Some(ref succ)) =
            (&self.weights.selector_pred, &self.weights.selector_succ)
        {
            check(unsafe {
                ffi::barbatos_qdf2_select(
                    self.meta_dev.as_ptr() as *const i32,
                    self.cand.as_ptr() as *const i32,
                    self.tail_lse.as_ptr() as *const f32,
                    self.g.as_ptr() as *const f32,
                    pred.as_ptr() as *const u16,
                    succ.as_ptr() as *const u16,
                    nd,
                    cap,
                    self.ids_dev.as_mut_ptr() as *mut i32,
                    self.conf_dev.as_mut_ptr() as *mut f32,
                    st,
                )
            })?;
        }
        Ok(())
    }

    /// Lazily slice the first `draft_vocab` rows (default 32,768 = 68 MiB, 100% L2-resident on Blackwell!)
    /// from `target_weights.output_q8_soa`. Cuts DFlash2 LM head from ~488us (DRAM) -> ~65us (L2)!
    fn ensure_draft_head(&mut self, target_weights: &Qwen4Weights, stream: &CudaStream) -> Result<()> {
        if self.draft_head_init_done {
            return Ok(());
        }
        let default_full_head = cfg!(target_os = "macos");
        if std::env::var("BARBATOS_QWEN4_DFLASH2_FULL_HEAD")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(default_full_head)
        {
            self.draft_head_init_done = true;
            return Ok(());
        }
        let n_vocab = self.weights.cfg.vocab_size;
        let dv = std::env::var("BARBATOS_QWEN4_DFLASH2_DRAFT_VOCAB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(32_768);
        if dv == 0 || dv >= n_vocab || (dv & 63) != 0 {
            self.draft_head_init_done = true;
            return Ok(());
        }
        let Some(ref out_q8) = target_weights.output_q8_soa else {
            self.draft_head_init_done = true;
            return Ok(());
        };
        let blocks_per_row = QDF2_WIDTH / 32; // 64
        let qs_row_bytes = QDF2_WIDTH;        // 2048
        let ds_row_bytes = blocks_per_row * 2; // 128
        let src_qs_total = n_vocab * qs_row_bytes;
        let dst_qs_total = dv * qs_row_bytes;
        let dst_ds_total = dv * ds_row_bytes;
        let mut buf = DeviceBuf::alloc(dst_qs_total + dst_ds_total)?;
        let st = stream.raw();
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                buf.as_mut_ptr(),
                out_q8.as_ptr(),
                dst_qs_total,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                (buf.as_mut_ptr() as *mut u8).add(dst_qs_total) as *mut std::ffi::c_void,
                (out_q8.as_ptr() as *const u8).add(src_qs_total) as *const std::ffi::c_void,
                dst_ds_total,
                st,
            )
        })?;
        stream.sync()?;
        self.draft_head_q8_soa = Some((buf, dv));
        self.draft_head_init_done = true;
        Ok(())
    }

    /// Draft up to 7 speculative tokens in ONE CUDA-Graphed 5-layer pass (~0.5 ms!).
    pub fn draft_block(
        &mut self,
        df2_slot: &mut Qwen4Dflash2SlotState,
        anchor_id: u32,
        pos0: usize,
        n_drafts: usize,
        target_weights: &Qwen4Weights,
        stream: &CudaStream,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if (anchor_id as usize) >= self.weights.cfg.vocab_size {
            bail!(
                "DFlash2 draft_block anchor_id={anchor_id} >= vocab_size={}",
                self.weights.cfg.vocab_size
            );
        }
        self.ensure_draft_head(target_weights, stream)?;
        let n_drafts = n_drafts.clamp(1, QDF2_MAX_DRAFTS);
        let meta = [anchor_id as i32, pos0 as i32, df2_slot.lo as i32];
        let meta_bytes = unsafe { std::slice::from_raw_parts(meta.as_ptr() as *const u8, 12) };
        self.meta_dev.copy_from_host_async(meta_bytes, stream)?;
        if target_weights.token_embd.is_none() {
            let mut row_f32 = [0.0f32; QDF2_WIDTH];
            target_weights
                .pack
                .read_token_embd_rows_f32(&[anchor_id], &mut row_f32)?;
            let mut row_bf16 = [0u16; QDF2_WIDTH];
            for (dst, &v) in row_bf16.iter_mut().zip(row_f32.iter()) {
                let u = v.to_bits();
                *dst = if (u & 0x7fff_ffff) > 0x7f80_0000 {
                    ((u >> 16) | 0x0040) as u16
                } else {
                    let rb = 0x0000_7fffu32 + ((u >> 16) & 1);
                    (u.wrapping_add(rb) >> 16) as u16
                };
            }
            let bf16_bytes = unsafe {
                std::slice::from_raw_parts(row_bf16.as_ptr() as *const u8, QDF2_WIDTH * 2)
            };
            self.anchor_embd_bf16
                .copy_from_host_async(bf16_bytes, stream)?;
            self.anchor_zero_meta
                .copy_from_host_async(&0i32.to_le_bytes(), stream)?;
        }

        let gkey = (df2_slot.slot_uid, df2_slot.identity_key(), n_drafts);
        static DISABLE_QDF2_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let disable_graph = *DISABLE_QDF2_GRAPH
            .get_or_init(|| std::env::var("BARBATOS_QWEN4_DFLASH2_DISABLE_GRAPH").is_ok());
        if disable_graph {
            self.launch_draft_kernels(df2_slot, n_drafts, target_weights, stream)?;
        } else if let Some(graph) = self.draft_graphs.get(&gkey) {
            graph.launch(stream)?;
            self.graph_replays += 1;
        } else {
            CudaGraphExec::begin_capture(stream)?;
            let res = self.launch_draft_kernels(df2_slot, n_drafts, target_weights, stream);
            let graph = CudaGraphExec::end_capture(stream);
            res?;
            let graph = graph?;
            graph.launch(stream)?;
            self.draft_graphs.insert(gkey, graph);
            self.graph_captures += 1;
        }

        if let Some(ref cpu_sel) = self.weights.cpu_selector {
            let mut cand_h = vec![0i32; n_drafts * 2 * QDF2_TOPK];
            let mut tail_h = vec![0.0f32; n_drafts * 2];
            let mut g_h = vec![0.0f32; n_drafts * QDF2_RANK];
            unsafe {
                self.cand.copy_to_host_async(
                    std::slice::from_raw_parts_mut(
                        cand_h.as_mut_ptr() as *mut u8,
                        cand_h.len() * 4,
                    ),
                    stream,
                )?;
                self.tail_lse.copy_to_host_async(
                    std::slice::from_raw_parts_mut(
                        tail_h.as_mut_ptr() as *mut u8,
                        tail_h.len() * 4,
                    ),
                    stream,
                )?;
                self.g.copy_to_host_async(
                    std::slice::from_raw_parts_mut(g_h.as_mut_ptr() as *mut u8, g_h.len() * 4),
                    stream,
                )?;
            }
            stream.sync()?;
            let cap = self
                .weights
                .cfg
                .dflash_config
                .final_logit_softcapping
                .unwrap_or(0.0);
            return Ok(cpu_sel.select(anchor_id as i32, &cand_h, &tail_h, &g_h, n_drafts, cap));
        }

        let mut ids_i32 = vec![0i32; n_drafts];
        let mut confs = vec![0.0f32; n_drafts];
        unsafe {
            self.ids_dev.copy_to_host_async(
                std::slice::from_raw_parts_mut(ids_i32.as_mut_ptr() as *mut u8, n_drafts * 4),
                stream,
            )?;
            self.conf_dev.copy_to_host_async(
                std::slice::from_raw_parts_mut(confs.as_mut_ptr() as *mut u8, n_drafts * 4),
                stream,
            )?;
        }
        stream.sync()?;
        let ids = ids_i32.into_iter().map(|x| x.max(0) as u32).collect();
        Ok((ids, confs))
    }
}
