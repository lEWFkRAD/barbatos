// ============================================================================
// Qwen4 DFlash2 Speculative Drafter Kernels (qwen4_dflash2.cu strict IEEE FP32 parity)
// 5-layer Block-8 Diffusion Drafter: H=2048, 16 Q / 2 KV heads, D=128,
// 5 target taps, 2-tap group-16 dynamic convs, rank-256 top-16 bilinear selector.
// ============================================================================

constant int32_t kQdfWidth = 2048;
constant int32_t kQdfTaps = 5;
constant int32_t kQdfBlock = 8;
constant int32_t kQdfHeads = 16;
constant int32_t kQdfKvHeads = 2;
constant int32_t kQdfHeadDim = 128;
constant int32_t kQdfConvGroups = 128; // 2048 / 16
constant int32_t kQdfDyn = 512;        // 4 * 128
constant int32_t kQdfRank = 256;
constant int32_t kQdfTopK = 16;
constant int32_t kQdfTopChunk = 4096;
constant int32_t kQdfBlocksPerRow = 64; // 2048 / 32
constant int32_t kQdfAttnWarps = 16;

struct QdfRopeTurns {
    float hi[64];
    float lo[64];
};

inline float qdf_softcap(float v, float cap) {
    return (cap > 0.0f) ? (cap * tanh(v / cap)) : v;
}

inline bool qdf_better_cand(float a, int32_t ia, float b, int32_t ib) {
    return a > b || (a == b && ia < ib);
}

inline bool qdf_strict_better(float a, int32_t ia, int32_t ja, float b, int32_t ib, int32_t jb) {
    return a > b || (a == b && (ia < ib || (ia == ib && ja < jb)));
}

inline bool qdf_is_token_id(int32_t id) {
    return id >= 0 && id != 0x7fffffff;
}

inline void qdf_rope_sincos_exact(
    int32_t pos, int32_t i, constant QdfRopeTurns& turns, thread float& sv, thread float& cv
) {
    float p = float(pos);
    float thi = p * turns.hi[i];
    float terr = fma(p, turns.hi[i], -thi) + p * turns.lo[i];
    float frac = (thi - rint(thi)) + terr;
    frac = frac - rint(frac);
    float ang = frac * 6.283185307179586f;
    sv = sin(ang);
    cv = cos(ang);
}

inline float qdf_block_sum256(float v, uint tid, threadgroup float (&red)[8]) {
    v = simd_sum(v);
    uint w = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) red[w] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (int j = 0; j < 8; ++j) s += red[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

inline void qdf_warp_quantize_q8_1(float v, uint lane, device SmemQ8_1* dst) {
    float amax = simd_max(fabs(v));
    float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
    float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    int32_t qi = clamp(int32_t(rint(v * inv_d)), -127, 127);
    dst->qs[lane] = int8_t(qi);
    if (lane == 0u) dst->d = d;
}

inline float4 qdf_load_fp16x4_f32(device const uint16_t* ptr) {
    device const half4* hp = reinterpret_cast<device const half4*>(ptr);
    return float4(hp[0]);
}

// ---- 0. BF16 -> SoA Q8_0 quantizer for drafter weights ----
kernel void qdf2_quantize_bf16_to_q8_soa_kernel(
    device const uint16_t* src_bf16 [[buffer(0)]],
    device uint8_t* dst_q8_soa [[buffer(1)]],
    constant int32_t& n_rows [[buffer(2)]],
    constant int32_t& dim [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (int32_t(r) >= n_rows) return;
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t n_blocks = dim >> 5;
    device const uint16_t* srow = src_bf16 + ulong(r) * ulong(dim);
    device int8_t* qs_dst = reinterpret_cast<device int8_t*>(dst_q8_soa) + ulong(r) * ulong(dim);
    device uint16_t* ds_dst = reinterpret_cast<device uint16_t*>(dst_q8_soa + ulong(n_rows) * ulong(dim)) + ulong(r) * ulong(n_blocks);

    for (int32_t b = int32_t(warp); b < n_blocks; b += 8) {
        float v = bf16_to_f32(srow[b * 32 + int32_t(lane)]);
        float amax = simd_max(fabs(v));
        float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        int8_t q = int8_t(clamp(int32_t(rint(v * inv_d)), -127, 127));
        qs_dst[b * 32 + int32_t(lane)] = q;
        if (lane == 0u) ds_dst[b] = f32_to_f16(d);
    }
}

// ---- 1. Precompute mask embedding vector [2048] ----
kernel void qdf2_make_mask_kernel(
    device const uint16_t* emb [[buffer(0)]],
    constant int32_t& mask_id [[buffer(1)]],
    device float* mask_out [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (mask_id < 0) return;
    device const uint16_t* e = emb + ulong(mask_id) * ulong(kQdfWidth);
    for (int i = 0; i < 8; ++i) {
        int32_t c = int32_t(tid) + i * 256;
        mask_out[c] = bf16_to_f32(e[c]);
    }
}

// ---- 2. Pack 5 target feature taps [5, tap_stride_rows, 2048] -> SmemQ8_1 [rows, 320] ----
kernel void qdf2_pack_taps_q8_1_kernel(
    device const float* tap [[buffer(0)]],
    device SmemQ8_1* out_q8 [[buffer(1)]],
    constant int32_t& tap_stride_rows [[buffer(2)]],
    constant int32_t& row0 [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int32_t kTotalBlocks = kQdfTaps * kQdfBlocksPerRow; // 320
    int32_t r = int32_t(tgp.x);
    int32_t b = int32_t(tgp.y) * 8 + int32_t(tid >> 5);
    if (b >= kTotalBlocks) return;
    uint lane = tid & 31u;
    int32_t slot = b / kQdfBlocksPerRow;
    int32_t sb = b - slot * kQdfBlocksPerRow;
    ulong tap_stride_floats = ulong(tap_stride_rows) * ulong(kQdfWidth);
    float xi = tap[ulong(slot) * tap_stride_floats + ulong(row0 + r) * ulong(kQdfWidth) + ulong(sb * 32) + lane];
    qdf_warp_quantize_q8_1(xi, lane, &out_q8[ulong(r) * ulong(kTotalBlocks) + ulong(b)]);
}

// Indexed variant for batched multi-lane tap commits: commit_meta[r * 3 + 0] = src_row.
kernel void qdf2_pack_taps_q8_1_indexed_kernel(
    device const float* tap [[buffer(0)]],
    device const int32_t* commit_meta [[buffer(1)]],
    device SmemQ8_1* out_q8 [[buffer(2)]],
    constant int32_t& tap_stride_rows [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int32_t kTotalBlocks = kQdfTaps * kQdfBlocksPerRow; // 320
    int32_t r = int32_t(tgp.x);
    int32_t b = int32_t(tgp.y) * 8 + int32_t(tid >> 5);
    if (b >= kTotalBlocks) return;
    uint lane = tid & 31u;
    int32_t slot = b / kQdfBlocksPerRow;
    int32_t sb = b - slot * kQdfBlocksPerRow;
    ulong tap_stride_floats = ulong(tap_stride_rows) * ulong(kQdfWidth);
    int32_t src_row = commit_meta[r * 3];
    float xi = tap[ulong(slot) * tap_stride_floats + ulong(src_row) * ulong(kQdfWidth) + ulong(sb * 32) + lane];
    qdf_warp_quantize_q8_1(xi, lane, &out_q8[ulong(r) * ulong(kTotalBlocks) + ulong(b)]);
}

// ---- 3. Commit target context KV to one Qwen4 DFlash2 layer's FP16 ring buffer ----
kernel void qdf2_kv_commit_kernel(
    device const float* kb [[buffer(0)]],
    device const float* vb [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device uint16_t* k_ring [[buffer(3)]],
    device uint16_t* v_ring [[buffer(4)]],
    constant QdfRopeTurns& turns [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant int32_t& pos0 [[buffer(7)]],
    constant int32_t& cap_mask [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    threadgroup float red[4];
    threadgroup float y_sh[128];
    int32_t r = int32_t(tgp.x);
    int32_t head = int32_t(tgp.y); // 0..1
    uint lane = d & 31u;
    uint warp = d >> 5;

    float x = kb[(ulong(r) * ulong(kQdfKvHeads) + ulong(head)) * ulong(kQdfHeadDim) + d];
    float ws = simd_sum(x * x);
    if (lane == 0u) red[warp] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / float(kQdfHeadDim)) + eps);
    float y = x * inv * k_norm[d];
    y_sh[d] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t pair = int32_t(d & 63u);
    int32_t p = pos0 + r;
    float sn = 0.0f, cs = 1.0f;
    qdf_rope_sincos_exact(p, pair, turns, sn, cs);
    float rot = (d < 64u) ? (y_sh[pair] * cs - y_sh[pair + 64] * sn)
                          : (y_sh[pair] * sn + y_sh[pair + 64] * cs);

    ulong cell = ulong(p & cap_mask);
    ulong dst_off = (cell * ulong(kQdfKvHeads) + ulong(head)) * ulong(kQdfHeadDim) + d;
    k_ring[dst_off] = f32_to_f16(rot);
    v_ring[dst_off] = f32_to_f16(vb[(ulong(r) * ulong(kQdfKvHeads) + ulong(head)) * ulong(kQdfHeadDim) + d]);
}

// Fused all-layers, multi-lane KV commit: grid = (total_rows, n_layers * kQdfKvHeads), TG = 128.
kernel void qdf2_kv_commit_all_layers_batch_kernel(
    device const float* kb [[buffer(0)]],
    device const float* vb [[buffer(1)]],
    constant uint64_t* k_norm_ptrs [[buffer(2)]],
    device const int32_t* commit_meta [[buffer(3)]],
    constant uint64_t* k_rings_dev [[buffer(4)]],
    constant uint64_t* v_rings_dev [[buffer(5)]],
    constant QdfRopeTurns& turns [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant int32_t& batch [[buffer(8)]],
    constant int32_t& total_rows [[buffer(9)]],
    constant int32_t& cap_mask [[buffer(10)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    threadgroup float red[4];
    threadgroup float y_sh[128];
    int32_t r = int32_t(tgp.x);
    int32_t lh = int32_t(tgp.y);
    int32_t l = lh / kQdfKvHeads;
    int32_t head = lh - l * kQdfKvHeads;
    uint lane = d & 31u;
    uint warp = d >> 5;

    ulong kv_off = ((ulong(l) * ulong(total_rows) + ulong(r)) * ulong(kQdfKvHeads) + ulong(head)) * ulong(kQdfHeadDim) + d;
    device const float* k_norm = reinterpret_cast<device const float*>(k_norm_ptrs[l]);
    float x = kb[kv_off];
    float ws = simd_sum(x * x);
    if (lane == 0u) red[warp] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / float(kQdfHeadDim)) + eps);
    float y = x * inv * k_norm[d];
    y_sh[d] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t pair = int32_t(d & 63u);
    int32_t p = commit_meta[r * 3 + 1];
    int32_t lane_idx = commit_meta[r * 3 + 2];
    float sn = 0.0f, cs = 1.0f;
    qdf_rope_sincos_exact(p, pair, turns, sn, cs);
    float rot = (d < 64u) ? (y_sh[pair] * cs - y_sh[pair + 64] * sn)
                          : (y_sh[pair] * sn + y_sh[pair + 64] * cs);

    device uint16_t* k_ring = reinterpret_cast<device uint16_t*>(k_rings_dev[l * batch + lane_idx]);
    device uint16_t* v_ring = reinterpret_cast<device uint16_t*>(v_rings_dev[l * batch + lane_idx]);
    ulong cell = ulong(p & cap_mask);
    ulong dst_off = (cell * ulong(kQdfKvHeads) + ulong(head)) * ulong(kQdfHeadDim) + d;
    k_ring[dst_off] = f32_to_f16(rot);
    v_ring[dst_off] = f32_to_f16(vb[kv_off]);
}

// ---- 4. Block-8 inputs + fused L0 attn_norm + Q8_1 ----
kernel void qdf2_block_inputs_norm_q8_kernel(
    device const uint16_t* emb [[buffer(0)]],
    device const int32_t* meta [[buffer(1)]],
    device const float* mask_vec [[buffer(2)]],
    device const float* l0_attn_norm [[buffer(3)]],
    device float* x_out [[buffer(4)]],
    device float* xn_out [[buffer(5)]],
    device SmemQ8_1* act_q8_out [[buffer(6)]],
    constant float& df2_eps [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float red[8];
    threadgroup float sh[2048];
    device float* xr = x_out + ulong(row) * ulong(kQdfWidth);
    device float* xnr = xn_out + ulong(row) * ulong(kQdfWidth);

    float xv[8];
    uint b = row >> 3;
    uint t = row & 7u;
    if (t == 0u) {
        int32_t anchor = meta[b * 3u];
        if (anchor >= 0) {
            device const uint16_t* e = emb + ulong(anchor) * ulong(kQdfWidth);
            for (int i = 0; i < 8; ++i) {
                int32_t c = int32_t(tid) + i * 256;
                xv[i] = bf16_to_f32(e[c]);
                xr[c] = xv[i];
            }
        } else {
            for (int i = 0; i < 8; ++i) {
                int32_t c = int32_t(tid) + i * 256;
                xv[i] = 0.0f;
                xr[c] = 0.0f;
            }
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            int32_t c = int32_t(tid) + i * 256;
            xv[i] = mask_vec[c];
            xr[c] = xv[i];
        }
    }

    float ss = 0.0f;
    for (int i = 0; i < 8; ++i) ss = fma(xv[i], xv[i], ss);
    float inv = rsqrt(qdf_block_sum256(ss, tid, red) / float(kQdfWidth) + df2_eps);
    for (int i = 0; i < 8; ++i) {
        int32_t c = int32_t(tid) + i * 256;
        float y = xv[i] * inv * l0_attn_norm[c];
        xnr[c] = y;
        sh[c] = y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    device SmemQ8_1* qrow = act_q8_out + ulong(row) * ulong(kQdfBlocksPerRow);
    for (int32_t blk = int32_t(warp); blk < kQdfBlocksPerRow; blk += 8) {
        qdf_warp_quantize_q8_1(sh[blk * 32 + int32_t(lane)], lane, &qrow[blk]);
    }
}

// ---- 5. Dynamic 2-tap group-16 causal pre-conv + fused Q8_1 ----
kernel void qdf2_conv2_pre_q8_kernel(
    device const float* z [[buffer(0)]],
    device const float* dyn [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device SmemQ8_1* act_q8_out [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh[2048];
    uint t = row & 7u;
    device const float* dr = dyn + ulong(row) * ulong(kQdfDyn);
    device const float* zr = z + ulong(row) * ulong(kQdfWidth);
    device const float* zp = (t > 0u) ? (zr - kQdfWidth) : zr;

    for (int i = 0; i < 8; ++i) {
        int32_t c = int32_t(tid) + i * 256;
        int32_t g = c >> 4;
        float acc = (base[c] + dr[g]) * zr[c];
        if (t > 0u) acc = fma(base[kQdfWidth + c] + dr[kQdfConvGroups + g], zp[c], acc);
        sh[c] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    device SmemQ8_1* qrow = act_q8_out + ulong(row) * ulong(kQdfBlocksPerRow);
    for (int32_t blk = int32_t(warp); blk < kQdfBlocksPerRow; blk += 8) {
        qdf_warp_quantize_q8_1(sh[blk * 32 + int32_t(lane)], lane, &qrow[blk]);
    }
}

// ---- 6. Dynamic 2-tap group-16 causal post-conv + residual add + optional RMSNorm + Q8_1 ----
kernel void qdf2_conv2_post_add_norm_q8_kernel(
    device const float* z [[buffer(0)]],
    device const float* dyn [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device float* x [[buffer(3)]],
    device const float* norm_w [[buffer(4)]],
    device float* xn_out [[buffer(5)]],
    device SmemQ8_1* act_q8_out [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant uint32_t& has_norm [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float red[8];
    threadgroup float sh[2048];
    uint t = row & 7u;
    device const float* dr = dyn + ulong(row) * ulong(kQdfDyn) + 2ul * ulong(kQdfConvGroups);
    device const float* b2 = base + 2ul * ulong(kQdfWidth);
    device const float* zr = z + ulong(row) * ulong(kQdfWidth);
    device const float* zp = (t > 0u) ? (zr - kQdfWidth) : zr;
    device float* xr = x + ulong(row) * ulong(kQdfWidth);

    float xv[8];
    float ss = 0.0f;
    for (int i = 0; i < 8; ++i) {
        int32_t c = int32_t(tid) + i * 256;
        int32_t g = c >> 4;
        float acc = (b2[c] + dr[g]) * zr[c];
        if (t > 0u) acc = fma(b2[kQdfWidth + c] + dr[kQdfConvGroups + g], zp[c], acc);
        float v = xr[c] + acc;
        xr[c] = v;
        xv[i] = v;
        if (has_norm != 0u) ss = fma(v, v, ss);
    }

    if (has_norm == 0u) return;

    float inv = rsqrt(qdf_block_sum256(ss, tid, red) / float(kQdfWidth) + eps);
    device float* xnr = xn_out + ulong(row) * ulong(kQdfWidth);
    for (int i = 0; i < 8; ++i) {
        int32_t c = int32_t(tid) + i * 256;
        float y = xv[i] * inv * norm_w[c];
        xnr[c] = y;
        sh[c] = y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    device SmemQ8_1* qrow = act_q8_out + ulong(row) * ulong(kQdfBlocksPerRow);
    for (int32_t blk = int32_t(warp); blk < kQdfBlocksPerRow; blk += 8) {
        qdf_warp_quantize_q8_1(sh[blk * 32 + int32_t(lane)], lane, &qrow[blk]);
    }
}

// ---- 7. Block-8 QK per-head RMSNorm + NeoX RoPE + ring KV write ----
kernel void qdf2_block_qk_prep_kernel(
    device const float* q [[buffer(0)]],
    device const float* kb [[buffer(1)]],
    device const float* vb [[buffer(2)]],
    device const float* q_norm [[buffer(3)]],
    device const float* k_norm [[buffer(4)]],
    device const int32_t* meta [[buffer(5)]],
    device float* q_rot_out [[buffer(6)]],
    device uint16_t* k_ring [[buffer(7)]],
    device uint16_t* v_ring [[buffer(8)]],
    constant QdfRopeTurns& turns [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    constant int32_t& cap_mask [[buffer(11)]],
    constant uint64_t* k_rings_dev [[buffer(12)]],
    constant uint64_t* v_rings_dev [[buffer(13)]],
    constant uint32_t& use_rings_dev [[buffer(14)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    threadgroup float red[4];
    threadgroup float y_sh[128];
    int32_t row = int32_t(tgp.x);
    int32_t b = row >> 3;
    int32_t t = row & 7;
    int32_t h = int32_t(tgp.y); // 0..17
    uint lane = d & 31u;
    uint warp = d >> 5;
    bool is_q = h < kQdfHeads;
    int32_t head = is_q ? h : (h - kQdfHeads);

    float xv = is_q ? q[(ulong(row) * ulong(kQdfHeads) + ulong(head)) * ulong(kQdfHeadDim) + d]
                    : kb[(ulong(row) * ulong(kQdfKvHeads) + ulong(head)) * ulong(kQdfHeadDim) + d];
    float ws = simd_sum(xv * xv);
    if (lane == 0u) red[warp] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / float(kQdfHeadDim)) + eps);
    float y = xv * inv * (is_q ? q_norm[d] : k_norm[d]);
    y_sh[d] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t pair = int32_t(d & 63u);
    int32_t p = meta[b * 3 + 1] + t;
    float sn = 0.0f, cs = 1.0f;
    qdf_rope_sincos_exact(p, pair, turns, sn, cs);
    float rot = (d < 64u) ? (y_sh[pair] * cs - y_sh[pair + 64] * sn)
                          : (y_sh[pair] * sn + y_sh[pair + 64] * cs);
    if (is_q) {
        q_rot_out[(ulong(row) * ulong(kQdfHeads) + ulong(head)) * ulong(kQdfHeadDim) + d] = rot;
        return;
    }
    device uint16_t* kr = (use_rings_dev != 0u) ? reinterpret_cast<device uint16_t*>(k_rings_dev[b]) : k_ring;
    device uint16_t* vr = (use_rings_dev != 0u) ? reinterpret_cast<device uint16_t*>(v_rings_dev[b]) : v_ring;
    ulong cell = ulong(p & cap_mask);
    ulong dst_off = (cell * ulong(kQdfKvHeads) + ulong(head)) * ulong(kQdfHeadDim) + d;
    kr[dst_off] = f32_to_f16(rot);
    vr[dst_off] = f32_to_f16(vb[(ulong(row) * ulong(kQdfKvHeads) + ulong(head)) * ulong(kQdfHeadDim) + d]);
}

// ---- 8. 16-Warp Split-K Non-Causal Sliding-Window FlashAttention + fused sub-warp Q8_1 ----
kernel void qdf2_block_attn_q8_kernel(
    device const float* q_rot [[buffer(0)]],
    device const uint16_t* k_ring [[buffer(1)]],
    device const uint16_t* v_ring [[buffer(2)]],
    device const int32_t* meta [[buffer(3)]],
    device SmemQ8_1* out_q8 [[buffer(4)]],
    constant int32_t& cap_mask [[buffer(5)]],
    constant int32_t& window [[buffer(6)]],
    constant uint64_t* k_rings_dev [[buffer(7)]],
    constant uint64_t* v_rings_dev [[buffer(8)]],
    constant uint32_t& use_rings_dev [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_m[16];
    threadgroup float sm_l[16];
    threadgroup float sm_acc[16][128];

    int32_t head = int32_t(tgp.x); // 0..15
    int32_t row_in_blk = int32_t(tgp.y);  // 0..7
    int32_t b = int32_t(tgp.z);    // 0..batch-1
    int32_t global_row = b * kQdfBlock + row_in_blk;
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t kv_head = head >> 3;

    int64_t pos0 = int64_t(meta[b * 3 + 1]);
    int64_t lo = int64_t(meta[b * 3 + 2]);
    bool block_win = (lo > 0 && (pos0 - lo) < int64_t(window) - 1);
    int64_t raw_lo = pos0 + int64_t(row_in_blk) - int64_t(window) + 1;
    int64_t k_lo = block_win ? lo : (raw_lo > 0 ? raw_lo : 0);
    int64_t k_hi = pos0 + int64_t(kQdfBlock);

    device const uint16_t* kr = (use_rings_dev != 0u) ? reinterpret_cast<device const uint16_t*>(k_rings_dev[b]) : k_ring;
    device const uint16_t* vr = (use_rings_dev != 0u) ? reinterpret_cast<device const uint16_t*>(v_rings_dev[b]) : v_ring;

    float scale = 0.08838834764831845f; // 1 / sqrt(128)
    float4 qv = *reinterpret_cast<device const float4*>(
        q_rot + (ulong(global_row) * ulong(kQdfHeads) + ulong(head)) * ulong(kQdfHeadDim) + ulong(lane * 4u)
    ) * scale;

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int64_t pk = k_lo + int64_t(warp); pk < k_hi; pk += int64_t(kQdfAttnWarps)) {
        ulong cell = ulong(pk & int64_t(cap_mask));
        ulong kv_off = (cell * ulong(kQdfKvHeads) + ulong(kv_head)) * ulong(kQdfHeadDim) + ulong(lane * 4u);
        float4 kv = qdf_load_fp16x4_f32(kr + kv_off);
        float4 vv = qdf_load_fp16x4_f32(vr + kv_off);

        float dot = simd_sum(fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w))));
        if (dot <= m) {
            float p = exp(dot - m);
            l += p;
            a0 = fma(p, vv.x, a0);
            a1 = fma(p, vv.y, a1);
            a2 = fma(p, vv.z, a2);
            a3 = fma(p, vv.w, a3);
        } else {
            float alpha = (l > 0.0f) ? exp(m - dot) : 0.0f;
            m = dot;
            l = fma(l, alpha, 1.0f);
            a0 = fma(a0, alpha, vv.x);
            a1 = fma(a1, alpha, vv.y);
            a2 = fma(a2, alpha, vv.z);
            a3 = fma(a3, alpha, vv.w);
        }
    }

    if (lane == 0u) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    sm_acc[warp][lane * 4u + 0u] = a0;
    sm_acc[warp][lane * 4u + 1u] = a1;
    sm_acc[warp][lane * 4u + 2u] = a2;
    sm_acc[warp][lane * 4u + 3u] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        float mg = -INFINITY;
        for (int w = 0; w < kQdfAttnWarps; ++w) {
            if (sm_l[w] > 0.0f) mg = fmax(mg, sm_m[w]);
        }
        float lg = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int w = 0; w < kQdfAttnWarps; ++w) {
            if (sm_l[w] > 0.0f) {
                float c = exp(sm_m[w] - mg);
                lg += sm_l[w] * c;
                o0 = fma(c, sm_acc[w][lane * 4u + 0u], o0);
                o1 = fma(c, sm_acc[w][lane * 4u + 1u], o1);
                o2 = fma(c, sm_acc[w][lane * 4u + 2u], o2);
                o3 = fma(c, sm_acc[w][lane * 4u + 3u], o3);
            }
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        float y0 = o0 * inv_l;
        float y1 = o1 * inv_l;
        float y2 = o2 * inv_l;
        float y3 = o3 * inv_l;

        float amax = fmax(fmax(fabs(y0), fabs(y1)), fmax(fabs(y2), fabs(y3)));
        amax = fmax(amax, simd_shuffle_xor(amax, 4));
        amax = fmax(amax, simd_shuffle_xor(amax, 2));
        amax = fmax(amax, simd_shuffle_xor(amax, 1));
        float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        int8_t q0 = int8_t(clamp(int32_t(rint(y0 * inv_d)), -127, 127));
        int8_t q1 = int8_t(clamp(int32_t(rint(y1 * inv_d)), -127, 127));
        int8_t q2 = int8_t(clamp(int32_t(rint(y2 * inv_d)), -127, 127));
        int8_t q3 = int8_t(clamp(int32_t(rint(y3 * inv_d)), -127, 127));
        device SmemQ8_1* dst = out_q8 + ulong(global_row) * ulong(kQdfHeads * 4) + ulong(head * 4) + ulong(lane >> 3);
        uint sub = lane & 7u;
        dst->qs[sub * 4u + 0u] = q0;
        dst->qs[sub * 4u + 1u] = q1;
        dst->qs[sub * 4u + 2u] = q2;
        dst->qs[sub * 4u + 3u] = q3;
        if (sub == 0u) dst->d = d;
    }
}

// ---- 9. Final RMSNorm on draft rows x[1..=n_drafts] -> hd_out + optional Q8_1 ----
kernel void qdf2_norm_draft_rows_kernel(
    device const float* x [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device float* hd_out [[buffer(2)]],
    device SmemQ8_1* hd_q8_out [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint32_t& has_q8 [[buffer(5)]],
    constant int32_t& n_drafts [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float red[8];
    threadgroup float sh[2048];
    int32_t d_row = int32_t(tgp.x);
    int32_t b = int32_t(tgp.y);
    ulong out_row = ulong(b) * ulong(n_drafts) + ulong(d_row);
    device const float* xr = x + ulong(b * kQdfBlock + 1 + d_row) * ulong(kQdfWidth);
    device float* hr = hd_out + out_row * ulong(kQdfWidth);

    float xv[8];
    float ss = 0.0f;
    for (int i = 0; i < 8; ++i) {
        xv[i] = xr[int32_t(tid) + i * 256];
        ss = fma(xv[i], xv[i], ss);
    }
    float inv = rsqrt(qdf_block_sum256(ss, tid, red) / float(kQdfWidth) + eps);
    for (int i = 0; i < 8; ++i) {
        int32_t c = int32_t(tid) + i * 256;
        float y = xv[i] * inv * norm_w[c];
        hr[c] = y;
        if (has_q8 != 0u) sh[c] = y;
    }
    if (has_q8 != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint warp = tid >> 5;
        uint lane = tid & 31u;
        device SmemQ8_1* qrow = hd_q8_out + out_row * ulong(kQdfBlocksPerRow);
        for (int32_t blk = int32_t(warp); blk < kQdfBlocksPerRow; blk += 8) {
            qdf_warp_quantize_q8_1(sh[blk * 32 + int32_t(lane)], lane, &qrow[blk]);
        }
    }
}

// ---- 10a. Top-16 + tail LSE partial pass over chunks of 4096 ----
kernel void qdf2_top16_part_kernel(
    device const float* logits [[buffer(0)]],
    device float2* part [[buffer(1)]],
    device float2* part_lse [[buffer(2)]],
    constant int32_t& n_cols [[buffer(3)]],
    constant float& cap [[buffer(4)]],
    constant int32_t& chunks [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float w_val[8 * 16];
    threadgroup int32_t w_id[8 * 16];
    threadgroup float lse_sh[8];

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t r = int32_t(tgp.x);
    int32_t chunk = int32_t(tgp.y);
    int32_t c0 = chunk * kQdfTopChunk;
    device const float* row = logits + ulong(r) * ulong(n_cols);

    float vals[16];
    uint32_t alive = 0u;
    float tm = -INFINITY;
    for (int j = 0; j < 16; ++j) {
        int32_t col = c0 + j * 256 + int32_t(tid);
        if (col < n_cols) {
            float v = row[col];
            vals[j] = v;
            alive |= (1u << j);
            tm = fmax(tm, v);
        } else {
            vals[j] = -INFINITY;
        }
    }
    if (isfinite(tm)) tm = qdf_softcap(tm, cap);

    for (int k = 0; k < kQdfTopK; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff, bj = -1;
        for (int j = 0; j < 16; ++j) {
            if ((alive & (1u << j)) != 0u) {
                int32_t col = c0 + j * 256 + int32_t(tid);
                if (qdf_better_cand(vals[j], col, bv, bi)) {
                    bv = vals[j];
                    bi = col;
                    bj = j;
                }
            }
        }
        int32_t wl = int32_t(lane), wj = bj;
        for (ushort o = 16; o > 0; o >>= 1) {
            float ov = simd_shuffle_xor(bv, o);
            int32_t oi = simd_shuffle_xor(bi, o);
            int32_t ol = simd_shuffle_xor(wl, o);
            int32_t oj = simd_shuffle_xor(wj, o);
            if (qdf_better_cand(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                wl = ol;
                wj = oj;
            }
        }
        if (int32_t(lane) == wl && wj >= 0 && wj < 16) alive &= ~(1u << wj);
        if (lane == 0u) {
            w_val[warp * 16u + uint(k)] = bv;
            w_id[warp * 16u + uint(k)] = bi;
        }
    }
    {
        float wm = simd_max(tm);
        if (lane == 0u) lse_sh[warp] = wm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float2* dst = part + (ulong(r) * ulong(chunks) + ulong(chunk)) * ulong(kQdfTopK);
    if (tid < 8u * 16u) {
        float mv = w_val[tid];
        int32_t mi = w_id[tid];
        int32_t rk = 0;
        for (int32_t j = 0; j < 8 * 16; ++j) {
            if (qdf_strict_better(w_val[j], w_id[j], j, mv, mi, int32_t(tid))) ++rk;
        }
        if (rk < kQdfTopK) dst[rk] = float2(mv, as_type<float>(mi));
    }

    float cm = lse_sh[0];
    for (int w = 1; w < 8; ++w) cm = fmax(cm, lse_sh[w]);
    float tl = 0.0f;
    if (isfinite(cm)) {
        for (int j = 0; j < 16; ++j) {
            int32_t col = c0 + j * 256 + int32_t(tid);
            if (col < n_cols) tl += exp(qdf_softcap(vals[j], cap) - cm);
        }
    }
    float wl = simd_sum(tl);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) lse_sh[warp] = wl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float sl = 0.0f;
        for (int w = 0; w < 8; ++w) sl += lse_sh[w];
        part_lse[ulong(r) * ulong(chunks) + ulong(chunk)] = float2(cm, sl);
    }
}

// ---- 10b. Top-16 + tail LSE bitonic merge pass ----
kernel void qdf2_top16_merge_kernel(
    device const float2* part [[buffer(0)]],
    device const float2* part_lse [[buffer(1)]],
    device int32_t* cand_out [[buffer(2)]],
    device float* tail_lse_out [[buffer(3)]],
    constant int32_t& chunks [[buffer(4)]],
    constant int32_t& n_vocab [[buffer(5)]],
    constant float& cap [[buffer(6)]],
    device const int32_t* col_map [[buffer(7)]],
    constant int32_t& n_cols [[buffer(8)]],
    constant uint32_t& has_col_map [[buffer(9)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int32_t kSlots = 64 * 16; // 1024
    threadgroup float all_v[1024];
    threadgroup int32_t all_id[1024];
    threadgroup float m_all_sh;
    threadgroup float l_all_sh;

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t n_cand = chunks * kQdfTopK;
    device const float2* src = part + ulong(r) * ulong(n_cand);

    for (int32_t idx = int32_t(tid); idx < kSlots; idx += 512) {
        float vo = -INFINITY;
        int32_t io = 0x7fffffff;
        if (idx < n_cand) {
            float2 p = src[idx];
            int32_t col = as_type<int32_t>(p.y);
            int32_t id = (has_col_map != 0u) ? ((col >= 0 && col < n_cols) ? col_map[col] : -1) : col;
            if (id >= 0 && id < n_vocab) {
                vo = p.x;
                io = id;
            }
        }
        all_v[idx] = vo;
        all_id[idx] = io;
    }

    if (warp == 15u) {
        device const float2* lr = part_lse + ulong(r) * ulong(chunks);
        int32_t c0 = int32_t(lane);
        int32_t c1 = int32_t(lane) + 32;
        float2 p0 = (c0 < chunks) ? lr[c0] : float2(-INFINITY, 0.0f);
        float2 p1 = (c1 < chunks) ? lr[c1] : float2(-INFINITY, 0.0f);
        float m_all = simd_max(fmax(p0.x, p1.x));
        float l_loc = 0.0f;
        if (isfinite(m_all)) {
            if (c0 < chunks && isfinite(p0.x)) l_loc += p0.y * exp(p0.x - m_all);
            if (c1 < chunks && isfinite(p1.x)) l_loc += p1.y * exp(p1.x - m_all);
        }
        float l_all = simd_sum(l_loc);
        if (lane == 0u) {
            m_all_sh = m_all;
            l_all_sh = l_all;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int32_t k = 2; k <= kSlots; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            int32_t i = 2 * int32_t(tid) - (int32_t(tid) & (j - 1));
            int32_t o = i + j;
            float vi = all_v[i], vo = all_v[o];
            int32_t ii = all_id[i], io = all_id[o];
            if (((i & k) == 0) == qdf_better_cand(vo, io, vi, ii)) {
                all_v[i] = vo;
                all_id[i] = io;
                all_v[o] = vi;
                all_id[o] = ii;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device int32_t* out = cand_out + ulong(r) * ulong(2 * kQdfTopK);
    if (int32_t(tid) < kQdfTopK) {
        out[tid] = all_id[tid];
        out[kQdfTopK + int32_t(tid)] = as_type<int32_t>(all_v[tid]);
    }
    if (warp == 0u) {
        float m_all = m_all_sh;
        float u = (int32_t(lane) < kQdfTopK && all_id[lane] < n_vocab) ? all_v[lane] : -INFINITY;
        float term = (isfinite(u) && isfinite(m_all)) ? exp(qdf_softcap(u, cap) - m_all) : 0.0f;
        float s16 = simd_sum(term);
        if (lane == 0u) {
            tail_lse_out[2u * r] = m_all;
            tail_lse_out[2u * r + 1u] = fmax(0.0f, l_all_sh - s16);
        }
    }
}

// ---- 11. 16-warp rank-256 bilinear candidate selector ----
kernel void qdf2_select_kernel(
    device const int32_t* meta [[buffer(0)]],
    device const int32_t* cand [[buffer(1)]],
    device const float* tail_lse [[buffer(2)]],
    device const float* g [[buffer(3)]],
    device const uint16_t* pred [[buffer(4)]],
    device const uint16_t* succ [[buffer(5)]],
    device int32_t* ids_out [[buffer(6)]],
    device float* conf_out [[buffer(7)]],
    constant int32_t& n_drafts [[buffer(8)]],
    constant float& cap [[buffer(9)]],
    constant uint32_t& has_tail [[buffer(10)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float pg[256];
    threadgroup float sc_sh[16];
    threadgroup int32_t prev_s;

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    ulong base_nd = ulong(b) * ulong(n_drafts);
    device const int32_t* cand_b = cand + base_nd * ulong(2 * kQdfTopK);
    device const float* tail_b = tail_lse + base_nd * 2ul;
    device const float* g_b = g + base_nd * ulong(kQdfRank);
    device int32_t* ids_b = ids_out + base_nd;
    device float* conf_b = conf_out + base_nd;
    int32_t anchor = meta[b * 3u];

    for (int32_t d = 0; d < n_drafts; ++d) {
        int32_t prev = (d == 0) ? anchor : prev_s;
        if (int32_t(tid) < kQdfRank) {
            pg[tid] = qdf_is_token_id(prev)
                ? (bf16_to_f32(pred[ulong(prev) * ulong(kQdfRank) + tid]) * g_b[ulong(d) * ulong(kQdfRank) + tid])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int32_t id = cand_b[d * 2 * kQdfTopK + int32_t(warp)];
        float dot = 0.0f;
        if (qdf_is_token_id(id)) {
            device const uint4* sp = reinterpret_cast<device const uint4*>(succ + ulong(id) * ulong(kQdfRank));
            uint4 sv = sp[lane];
            uint base = lane * 8u;
            dot = fma(pg[base + 0u], bf16_to_f32(uint16_t(sv.x & 0xffffu)), dot);
            dot = fma(pg[base + 1u], bf16_to_f32(uint16_t(sv.x >> 16)), dot);
            dot = fma(pg[base + 2u], bf16_to_f32(uint16_t(sv.y & 0xffffu)), dot);
            dot = fma(pg[base + 3u], bf16_to_f32(uint16_t(sv.y >> 16)), dot);
            dot = fma(pg[base + 4u], bf16_to_f32(uint16_t(sv.z & 0xffffu)), dot);
            dot = fma(pg[base + 5u], bf16_to_f32(uint16_t(sv.z >> 16)), dot);
            dot = fma(pg[base + 6u], bf16_to_f32(uint16_t(sv.w & 0xffffu)), dot);
            dot = fma(pg[base + 7u], bf16_to_f32(uint16_t(sv.w >> 16)), dot);
            dot = simd_sum(dot);
        }
        if (lane == 0u) {
            sc_sh[warp] = as_type<float>(cand_b[d * 2 * kQdfTopK + kQdfTopK + int32_t(warp)]) + dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp == 0u) {
            float bv = (int32_t(lane) < kQdfTopK) ? sc_sh[lane] : -INFINITY;
            int32_t bi = (int32_t(lane) < kQdfTopK) ? cand_b[d * 2 * kQdfTopK + int32_t(lane)] : 0x7fffffff;
            float my_sc = bv;
            bool my_real = qdf_is_token_id(bi);
            for (ushort o = 8; o > 0; o >>= 1) {
                float ov = simd_shuffle_xor(bv, o);
                int32_t oi = simd_shuffle_xor(bi, o);
                if (qdf_better_cand(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            float top = qdf_softcap(bv, cap);
            float m_ref = top;
            float tail_term = 0.0f;
            if (has_tail != 0u) {
                float m_t = tail_b[2 * d];
                float l_t = tail_b[2 * d + 1];
                if (isfinite(m_t) && l_t > 0.0f) {
                    m_ref = fmax(top, m_t);
                    tail_term = l_t * exp(m_t - m_ref);
                }
            }
            float z16 = simd_sum(my_real ? exp(qdf_softcap(my_sc, cap) - m_ref) : 0.0f);
            if (lane == 0u) {
                ids_b[d] = bi;
                conf_b[d] = qdf_is_token_id(bi) ? (exp(top - m_ref) / (z16 + tail_term)) : 0.0f;
                prev_s = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
