// ============================================================================
// Qwen4 Query-Sparse Attention (QSA) Kernels (qwen4_qsa.cu parity)
// ============================================================================

struct QsaRopeTurns {
    float hi[64];
    float lo[64];
};

struct QsaBatchSlot {
    uint64_t k_cache;
    uint64_t v_cache;
    uint64_t idx_k_raw_cache;
    uint64_t idx_k_blk_cache;
    int32_t max_ctx;
    int32_t _pad;
    uint64_t k_scl;
    uint64_t v_scl;
};

inline void qsa_rope_sincos_exact(
    int32_t pos, int32_t i, constant QsaRopeTurns& turns, thread float& sv, thread float& cv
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

// Q + Gate prep: RMSNorm(q, q_norm) + NEOX partial RoPE -> q_out, split gate -> gate_out
// Grid: (rows * n_head), TG: 256
kernel void qwen4_qsa_q_prep_kernel(
    device const float* q_proj [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device float* q_out [[buffer(2)]],
    device float* gate_out [[buffer(3)]],
    device const int32_t* pos_dev [[buffer(4)]],
    constant QsaRopeTurns& turns [[buffer(5)]],
    constant int32_t& pos_start [[buffer(6)]],
    constant uint32_t& use_pos_dev [[buffer(7)]],
    constant int32_t& n_head [[buffer(8)]],
    constant int32_t& head_dim [[buffer(9)]],
    constant int32_t& n_rot [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    uint rh [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    int32_t pos_base = (use_pos_dev != 0u) ? pos_dev[0] : pos_start;
    int32_t r = int32_t(rh) / n_head;
    int32_t h = int32_t(rh) % n_head;
    ulong src_base = (ulong(r) * ulong(n_head) + ulong(h)) * ulong(2 * head_dim);
    ulong dst_base = (ulong(r) * ulong(n_head) + ulong(h)) * ulong(head_dim);

    float qv = q_proj[src_base + d];
    gate_out[dst_base + d] = q_proj[src_base + ulong(head_dim) + d];

    threadgroup float s_q[256];
    threadgroup float s_red[8];
    uint lane = d & 31u;
    uint warp = d >> 5;
    float sq = simd_sum(qv * qv);
    if (lane == 0u) s_red[warp] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float tot = (lane < 8u) ? s_red[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) s_red[0] = rsqrt(tot / float(head_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_q[d] = qv * s_red[0] * q_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = s_q[d];
    int32_t half_rot = n_rot >> 1;
    if (int32_t(d) < n_rot) {
        int32_t i = (int32_t(d) < half_rot) ? int32_t(d) : (int32_t(d) - half_rot);
        float sv, cv;
        qsa_rope_sincos_exact(pos_base + r, i, turns, sv, cv);
        float x0 = s_q[i];
        float x1 = s_q[i + half_rot];
        out_v = (int32_t(d) < half_rot) ? (x0 * cv - x1 * sv) : (x1 * cv + x0 * sv);
    }
    q_out[dst_base + d] = out_v;
}

// K & V commit to FP8 E4M3 cache [max_ctx, n_head_kv, head_dim]
// Grid: (rows * n_head_kv), TG: 256
kernel void qwen4_qsa_kv_commit_kernel(
    device const float* k_proj [[buffer(0)]],
    device const float* v_proj [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device uint8_t* k_cache [[buffer(3)]],
    device uint8_t* v_cache [[buffer(4)]],
    device const int32_t* pos_dev [[buffer(5)]],
    constant QsaRopeTurns& turns [[buffer(6)]],
    constant int32_t& pos_start [[buffer(7)]],
    constant uint32_t& use_pos_dev [[buffer(8)]],
    constant int32_t& max_ctx [[buffer(9)]],
    constant int32_t& n_head_kv [[buffer(10)]],
    constant int32_t& head_dim [[buffer(11)]],
    constant int32_t& n_rot [[buffer(12)]],
    constant float& eps [[buffer(13)]],
    uint rh [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    int32_t pos_base = (use_pos_dev != 0u) ? pos_dev[0] : pos_start;
    int32_t r = int32_t(rh) / n_head_kv;
    int32_t hk = int32_t(rh) % n_head_kv;
    int32_t pos = pos_base + r;
    if (pos < 0 || pos >= max_ctx) return;

    ulong src_base = (ulong(r) * ulong(n_head_kv) + ulong(hk)) * ulong(head_dim);
    ulong dst_base = (ulong(pos) * ulong(n_head_kv) + ulong(hk)) * ulong(head_dim);

    float kv = k_proj[src_base + d];
    v_cache[dst_base + d] = f32_to_fp8_e4m3(v_proj[src_base + d]);

    threadgroup float s_k[256];
    threadgroup float s_red[8];
    uint lane = d & 31u;
    uint warp = d >> 5;
    float sq = simd_sum(kv * kv);
    if (lane == 0u) s_red[warp] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float tot = (lane < 8u) ? s_red[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) s_red[0] = rsqrt(tot / float(head_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_k[d] = kv * s_red[0] * k_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = s_k[d];
    int32_t half_rot = n_rot >> 1;
    if (int32_t(d) < n_rot) {
        int32_t i = (int32_t(d) < half_rot) ? int32_t(d) : (int32_t(d) - half_rot);
        float sv, cv;
        qsa_rope_sincos_exact(pos, i, turns, sv, cv);
        float x0 = s_k[i];
        float x1 = s_k[i + half_rot];
        out_v = (int32_t(d) < half_rot) ? (x0 * cv - x1 * sv) : (x1 * cv + x0 * sv);
    }
    k_cache[dst_base + d] = f32_to_fp8_e4m3(out_v);
}

// QSA Indexer prep: idx_q (norm + RoPE) and 4-token pooled idx_k block compression
// Grid: (rows * 4 + 1), TG: 128
kernel void qwen4_qsa_indexer_prep_kernel(
    device const float* idx_q_in [[buffer(0)]],
    device const float* idx_k_in [[buffer(1)]],
    device const float* idx_q_norm [[buffer(2)]],
    device const float* idx_k_norm [[buffer(3)]],
    device float* idx_q_out [[buffer(4)]],
    device float* idx_k_raw_cache [[buffer(5)]],
    device uint8_t* idx_k_blk_cache [[buffer(6)]],
    device const int32_t* pos_dev [[buffer(7)]],
    constant QsaRopeTurns& turns [[buffer(8)]],
    constant int32_t& pos_start [[buffer(9)]],
    constant uint32_t& use_pos_dev [[buffer(10)]],
    constant int32_t& rows [[buffer(11)]],
    constant int32_t& max_ctx [[buffer(12)]],
    constant int32_t& n_rot [[buffer(13)]],
    constant float& eps [[buffer(14)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    int32_t pos_base = (use_pos_dev != 0u) ? pos_dev[0] : pos_start;
    uint lane = d & 31u;
    uint warp = d >> 5;
    threadgroup float s_v[128];
    threadgroup float s_red[4];
    int32_t half_rot = n_rot >> 1;

    if (int32_t(tgp) < rows * 4) {
        int32_t r = int32_t(tgp) / 4;
        int32_t h = int32_t(tgp) % 4;
        ulong base = (ulong(r) * 4ul + ulong(h)) * 128ul;
        float qv = idx_q_in[base + d];
        float sq = simd_sum(qv * qv);
        if (lane == 0u) s_red[warp] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float tot = (lane < 4u) ? s_red[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0u) s_red[0] = rsqrt(tot / 128.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_v[d] = qv * s_red[0] * idx_q_norm[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float out_v = s_v[d];
        if (int32_t(d) < n_rot) {
            int32_t i = (int32_t(d) < half_rot) ? int32_t(d) : (int32_t(d) - half_rot);
            float sv, cv;
            qsa_rope_sincos_exact(pos_base + r, i, turns, sv, cv);
            out_v = (int32_t(d) < half_rot) ? (s_v[i] * cv - s_v[i + half_rot] * sv)
                                            : (s_v[i + half_rot] * cv + s_v[i] * sv);
        }
        idx_q_out[base + d] = out_v;
        return;
    }

    for (int32_t r = 0; r < rows; ++r) {
        int32_t pos = pos_base + r;
        if (pos >= 0 && pos < max_ctx) {
            idx_k_raw_cache[ulong(pos & 31) * 128ul + d] = idx_k_in[ulong(r) * 128ul + d];
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (pos >= 0 && (pos & 3) == 3 && pos < max_ctx) {
            int32_t b = pos >> 2;
            int32_t p0 = b << 2;
            int32_t rb = p0 & 31;
            float mean_k = 0.25f * (
                idx_k_raw_cache[ulong(rb + 0) * 128ul + d] +
                idx_k_raw_cache[ulong(rb + 1) * 128ul + d] +
                idx_k_raw_cache[ulong(rb + 2) * 128ul + d] +
                idx_k_raw_cache[ulong(rb + 3) * 128ul + d]
            );
            float sq = simd_sum(mean_k * mean_k);
            if (lane == 0u) s_red[warp] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                float tot = (lane < 4u) ? s_red[lane] : 0.0f;
                tot = simd_sum(tot);
                if (lane == 0u) s_red[0] = rsqrt(tot / 128.0f + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_v[d] = mean_k * s_red[0] * idx_k_norm[d];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float out_v = s_v[d];
            if (int32_t(d) < n_rot) {
                int32_t i = (int32_t(d) < half_rot) ? int32_t(d) : (int32_t(d) - half_rot);
                float sv, cv;
                qsa_rope_sincos_exact(p0, i, turns, sv, cv);
                out_v = (int32_t(d) < half_rot) ? (s_v[i] * cv - s_v[i + half_rot] * sv)
                                                : (s_v[i + half_rot] * cv + s_v[i] * sv);
            }
            idx_k_blk_cache[ulong(b) * 128ul + d] = f32_to_fp8_e4m3(out_v);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Batched multi-slot QSA prep (all B slots in one launch):
// Grid: (n_head + n_head_kv + 5, b_len, 1), TG: 256
kernel void qwen4_qsa_prep_all_batch_kernel(
    device const float* q_proj [[buffer(0)]],
    device const float* k_proj [[buffer(1)]],
    device const float* v_proj [[buffer(2)]],
    device const float* q_norm [[buffer(3)]],
    device const float* k_norm [[buffer(4)]],
    device const float* idx_q_in [[buffer(5)]],
    device const float* idx_k_in [[buffer(6)]],
    device const float* idx_q_norm [[buffer(7)]],
    device const float* idx_k_norm [[buffer(8)]],
    device float* q_out [[buffer(9)]],
    device float* gate_out [[buffer(10)]],
    device float* idx_q_out [[buffer(11)]],
    constant QsaBatchSlot* slots [[buffer(12)]],
    device const int32_t* pos_dev [[buffer(13)]],
    constant QsaRopeTurns& turns [[buffer(14)]],
    constant int32_t& n_head [[buffer(15)]],
    constant int32_t& n_head_kv [[buffer(16)]],
    constant int32_t& head_dim [[buffer(17)]],
    constant int32_t& n_rot [[buffer(18)]],
    constant float& eps [[buffer(19)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    int32_t bid = int32_t(tgp.x);
    int32_t b = int32_t(tgp.y);
    int32_t pos = pos_dev[b];
    QsaBatchSlot slot = slots[b];
    uint lane = d & 31u;
    uint warp = d >> 5;
    int32_t half_rot = n_rot >> 1;

    threadgroup float s_buf[256];
    threadgroup float s_red[8];

    if (bid < n_head) {
        int32_t h = bid;
        ulong src_base = (ulong(b) * ulong(n_head) + ulong(h)) * ulong(2 * head_dim);
        ulong dst_base = (ulong(b) * ulong(n_head) + ulong(h)) * ulong(head_dim);
        float qv = q_proj[src_base + d];
        gate_out[dst_base + d] = q_proj[src_base + ulong(head_dim) + d];
        float sq = simd_sum(qv * qv);
        if (lane == 0u) s_red[warp] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float tot = (lane < 8u) ? s_red[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0u) s_red[0] = rsqrt(tot / float(head_dim) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[d] = qv * s_red[0] * q_norm[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float out_v = s_buf[d];
        if (int32_t(d) < n_rot) {
            int32_t i = (int32_t(d) < half_rot) ? int32_t(d) : (int32_t(d) - half_rot);
            float sv, cv;
            qsa_rope_sincos_exact(pos, i, turns, sv, cv);
            out_v = (int32_t(d) < half_rot) ? (s_buf[i] * cv - s_buf[i + half_rot] * sv)
                                            : (s_buf[i + half_rot] * cv + s_buf[i] * sv);
        }
        q_out[dst_base + d] = out_v;
        return;
    }

    if (bid < n_head + n_head_kv) {
        if (pos < 0 || pos >= slot.max_ctx) return;
        int32_t hk = bid - n_head;
        ulong src_base = (ulong(b) * ulong(n_head_kv) + ulong(hk)) * ulong(head_dim);
        ulong dst_base = (ulong(pos) * ulong(n_head_kv) + ulong(hk)) * ulong(head_dim);
        device uint8_t* k_cache = reinterpret_cast<device uint8_t*>(slot.k_cache);
        device uint8_t* v_cache = reinterpret_cast<device uint8_t*>(slot.v_cache);
        float kv = k_proj[src_base + d];
        v_cache[dst_base + d] = f32_to_fp8_e4m3(v_proj[src_base + d]);
        float sq = simd_sum(kv * kv);
        if (lane == 0u) s_red[warp] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float tot = (lane < 8u) ? s_red[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0u) s_red[0] = rsqrt(tot / float(head_dim) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[d] = kv * s_red[0] * k_norm[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float out_v = s_buf[d];
        if (int32_t(d) < n_rot) {
            int32_t i = (int32_t(d) < half_rot) ? int32_t(d) : (int32_t(d) - half_rot);
            float sv, cv;
            qsa_rope_sincos_exact(pos, i, turns, sv, cv);
            out_v = (int32_t(d) < half_rot) ? (s_buf[i] * cv - s_buf[i + half_rot] * sv)
                                            : (s_buf[i + half_rot] * cv + s_buf[i] * sv);
        }
        k_cache[dst_base + d] = f32_to_fp8_e4m3(out_v);
        return;
    }

    int32_t idx_sub = bid - (n_head + n_head_kv);
    if (d >= 128u) return;
    if (idx_sub < 4) {
        ulong base = (ulong(b) * 4ul + ulong(idx_sub)) * 128ul;
        float qv = idx_q_in[base + d];
        float sq = simd_sum(qv * qv);
        if (lane == 0u) s_red[warp] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float tot = (lane < 4u) ? s_red[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0u) s_red[0] = rsqrt(tot / 128.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[d] = qv * s_red[0] * idx_q_norm[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float out_v = s_buf[d];
        if (int32_t(d) < n_rot) {
            int32_t i = (int32_t(d) < half_rot) ? int32_t(d) : (int32_t(d) - half_rot);
            float sv, cv;
            qsa_rope_sincos_exact(pos, i, turns, sv, cv);
            out_v = (int32_t(d) < half_rot) ? (s_buf[i] * cv - s_buf[i + half_rot] * sv)
                                            : (s_buf[i + half_rot] * cv + s_buf[i] * sv);
        }
        idx_q_out[base + d] = out_v;
        return;
    }

    // idx_sub == 4: append raw key & compress 4-token block if complete
    if (pos >= 0 && pos < slot.max_ctx) {
        device float* idx_k_raw = reinterpret_cast<device float*>(slot.idx_k_raw_cache);
        device uint8_t* idx_k_blk = reinterpret_cast<device uint8_t*>(slot.idx_k_blk_cache);
        idx_k_raw[ulong(pos & 31) * 128ul + d] = idx_k_in[ulong(b) * 128ul + d];
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if ((pos & 3) == 3) {
            int32_t blk = pos >> 2;
            int32_t p0 = blk << 2;
            int32_t rb = p0 & 31;
            float mean_k = 0.25f * (
                idx_k_raw[ulong(rb + 0) * 128ul + d] +
                idx_k_raw[ulong(rb + 1) * 128ul + d] +
                idx_k_raw[ulong(rb + 2) * 128ul + d] +
                idx_k_raw[ulong(rb + 3) * 128ul + d]
            );
            float sq = simd_sum(mean_k * mean_k);
            if (lane == 0u) s_red[warp] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                float tot = (lane < 4u) ? s_red[lane] : 0.0f;
                tot = simd_sum(tot);
                if (lane == 0u) s_red[0] = rsqrt(tot / 128.0f + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_buf[d] = mean_k * s_red[0] * idx_k_norm[d];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float out_v = s_buf[d];
            if (int32_t(d) < n_rot) {
                int32_t i = (int32_t(d) < half_rot) ? int32_t(d) : (int32_t(d) - half_rot);
                float sv, cv;
                qsa_rope_sincos_exact(p0, i, turns, sv, cv);
                out_v = (int32_t(d) < half_rot) ? (s_buf[i] * cv - s_buf[i + half_rot] * sv)
                                                : (s_buf[i + half_rot] * cv + s_buf[i] * sv);
            }
            idx_k_blk[ulong(blk) * 128ul + d] = f32_to_fp8_e4m3(out_v);
        }
    }
}

// Unified QSA Sparse / Exact Causal GQA Attention + Sigmoid Output Gate
// Supports both FP32 output (write_q8 == 0) and direct Q8_1 output (write_q8 == 1)
// Grid: (rows * n_head), TG: 256
inline float qsa_score_block_warp(
    device const uint8_t* idx_k_blk,
    int32_t blk,
    threadgroup const float (&s_idx_q)[4][128],
    uint lane
) {
    device const uint8_t* kp = idx_k_blk + ulong(blk) * 128ul;
    float k0 = fp8_e4m3_to_f32(kp[lane + 0u]);
    float k1 = fp8_e4m3_to_f32(kp[lane + 32u]);
    float k2 = fp8_e4m3_to_f32(kp[lane + 64u]);
    float k3 = fp8_e4m3_to_f32(kp[lane + 96u]);
    float sc = 0.0f;
    for (int ih = 0; ih < 4; ++ih) {
        float p = fma(s_idx_q[ih][lane + 0u], k0,
                  fma(s_idx_q[ih][lane + 32u], k1,
                  fma(s_idx_q[ih][lane + 64u], k2,
                      s_idx_q[ih][lane + 96u] * k3)));
        sc += fmax(simd_sum(p), 0.0f);
    }
    return sc;
}

inline void qsa_attend_4tokens(
    float qd,
    device const uint8_t* k_cache,
    device const uint8_t* v_cache,
    int32_t t0,
    int32_t n_head_kv,
    int32_t hk,
    int32_t head_dim,
    uint d,
    uint lane,
    uint warp,
    threadgroup float (&s_red4)[4][8],
    threadgroup float (&s_sc4)[4],
    thread float& m_run,
    thread float& l_run,
    thread float& o_run
) {
    ulong stride = ulong(n_head_kv) * ulong(head_dim);
    ulong base0 = (ulong(t0) * ulong(n_head_kv) + ulong(hk)) * ulong(head_dim) + d;
    float d0 = simd_sum(qd * fp8_e4m3_to_f32(k_cache[base0 + 0ul * stride]));
    float d1 = simd_sum(qd * fp8_e4m3_to_f32(k_cache[base0 + 1ul * stride]));
    float d2 = simd_sum(qd * fp8_e4m3_to_f32(k_cache[base0 + 2ul * stride]));
    float d3 = simd_sum(qd * fp8_e4m3_to_f32(k_cache[base0 + 3ul * stride]));
    if (lane == 0u) {
        s_red4[0][warp] = d0;
        s_red4[1][warp] = d1;
        s_red4[2][warp] = d2;
        s_red4[3][warp] = d3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float t0s = simd_sum((lane < 8u) ? s_red4[0][lane] : 0.0f);
        float t1s = simd_sum((lane < 8u) ? s_red4[1][lane] : 0.0f);
        float t2s = simd_sum((lane < 8u) ? s_red4[2][lane] : 0.0f);
        float t3s = simd_sum((lane < 8u) ? s_red4[3][lane] : 0.0f);
        if (lane == 0u) {
            s_sc4[0] = t0s;
            s_sc4[1] = t1s;
            s_sc4[2] = t2s;
            s_sc4[3] = t3s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc0 = s_sc4[0], sc1 = s_sc4[1], sc2 = s_sc4[2], sc3 = s_sc4[3];
    float m_blk = fmax(fmax(sc0, sc1), fmax(sc2, sc3));
    float m_new = fmax(m_run, m_blk);
    float alpha = exp(m_run - m_new);
    float p0 = exp(sc0 - m_new);
    float p1 = exp(sc1 - m_new);
    float p2 = exp(sc2 - m_new);
    float p3 = exp(sc3 - m_new);
    float v0 = fp8_e4m3_to_f32(v_cache[base0 + 0ul * stride]);
    float v1 = fp8_e4m3_to_f32(v_cache[base0 + 1ul * stride]);
    float v2 = fp8_e4m3_to_f32(v_cache[base0 + 2ul * stride]);
    float v3 = fp8_e4m3_to_f32(v_cache[base0 + 3ul * stride]);
    o_run = o_run * alpha + fma(p0, v0, fma(p1, v1, fma(p2, v2, p3 * v3)));
    l_run = l_run * alpha + (p0 + p1 + p2 + p3);
    m_run = m_new;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void qwen4_qsa_attn_gate_kernel(
    device const float* q [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const uint8_t* k_cache [[buffer(2)]],
    device const uint8_t* v_cache [[buffer(3)]],
    device const float* idx_q [[buffer(4)]],
    device const uint8_t* idx_k_blk [[buffer(5)]],
    device float* out_f32 [[buffer(6)]],
    device SmemQ8_1* out_q8 [[buffer(7)]],
    device const int32_t* pos_dev [[buffer(8)]],
    constant int32_t& pos_start [[buffer(9)]],
    constant uint32_t& use_pos_dev [[buffer(10)]],
    constant int32_t& n_head [[buffer(11)]],
    constant int32_t& n_head_kv [[buffer(12)]],
    constant int32_t& head_dim [[buffer(13)]],
    constant int32_t& budget [[buffer(14)]],
    constant uint32_t& write_q8 [[buffer(15)]],
    uint rh [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    int32_t pos_base = (use_pos_dev != 0u) ? pos_dev[0] : pos_start;
    int32_t r = int32_t(rh) / n_head;
    int32_t h = int32_t(rh) % n_head;
    int32_t hk = h / (n_head / n_head_kv);
    int32_t pos = pos_base + r;
    int32_t seq_len = pos + 1;
    float scale = rsqrt(float(head_dim));
    ulong q_base = (ulong(r) * ulong(n_head) + ulong(h)) * ulong(head_dim);

    uint lane = d & 31u;
    uint warp = d >> 5;
    float out_val = 0.0f;

    if (pos >= 0) {
        float qd = q[q_base + d] * scale;
        threadgroup float s_red4[4][8];
        threadgroup float s_sc4[4];
        float m_run = -INFINITY;
        float l_run = 0.0f;
        float o_run = 0.0f;

        if (seq_len <= budget) {
            int32_t t = 0;
            for (; t + 3 <= pos; t += 4) {
                qsa_attend_4tokens(qd, k_cache, v_cache, t, n_head_kv, hk, head_dim, d, lane, warp,
                                   s_red4, s_sc4, m_run, l_run, o_run);
            }
            for (; t <= pos; ++t) {
                ulong kv_base = (ulong(t) * ulong(n_head_kv) + ulong(hk)) * ulong(head_dim);
                float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
                float dot = simd_sum(qd * kd);
                if (lane == 0u) s_red4[0][warp] = dot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp == 0u) {
                    float tot = simd_sum((lane < 8u) ? s_red4[0][lane] : 0.0f);
                    if (lane == 0u) s_sc4[0] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float score = s_sc4[0];
                float m_new = fmax(m_run, score);
                float alpha = exp(m_run - m_new);
                float p = exp(score - m_new);
                float vd = fp8_e4m3_to_f32(v_cache[kv_base + d]);
                o_run = o_run * alpha + p * vd;
                l_run = l_run * alpha + p;
                m_run = m_new;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            int32_t local_start = ((pos + 1 - (budget / 2)) & ~3);
            int32_t n_blocks = local_start >> 2;
            int32_t keep_blocks = (budget / 2) >> 2;
            threadgroup float s_idx_q[4][128];
            threadgroup atomic_int s_hist[64];
            threadgroup float s_wmin[8];
            threadgroup float s_wmax[8];
            threadgroup float s_blk_sc[8];

            if (d < 128u) {
                for (int ih = 0; ih < 4; ++ih) {
                    s_idx_q[ih][d] = idx_q[(ulong(r) * 4ul + ulong(ih)) * 128ul + d];
                }
            }
            if (d < 64u) atomic_store_explicit(&s_hist[d], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass 1: 8 warps score 8 blocks in parallel, zero barriers inside loop
            float w_min = INFINITY;
            float w_max = -INFINITY;
            for (int32_t b = int32_t(warp); b < n_blocks; b += 8) {
                float sc = qsa_score_block_warp(idx_k_blk, b, s_idx_q, lane);
                if (lane == 0u) {
                    w_min = fmin(w_min, sc);
                    w_max = fmax(w_max, sc);
                }
            }
            if (lane == 0u) {
                s_wmin[warp] = w_min;
                s_wmax[warp] = w_max;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float s_bmin;
            threadgroup float s_bmax;
            if (d == 0u) {
                float mn = INFINITY, mx = -INFINITY;
                for (int w = 0; w < 8; ++w) {
                    mn = fmin(mn, s_wmin[w]);
                    mx = fmax(mx, s_wmax[w]);
                }
                s_bmin = (n_blocks > 0) ? mn : 0.0f;
                s_bmax = (n_blocks > 0) ? mx : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float b_min = s_bmin;
            float b_max = s_bmax;
            float inv_span = (b_max > b_min + 1e-6f) ? (63.0f / (b_max - b_min)) : 0.0f;

            // Pass 2: 8 warps histogram 8 blocks in parallel, zero barriers inside loop
            for (int32_t b = int32_t(warp); b < n_blocks; b += 8) {
                float sc = qsa_score_block_warp(idx_k_blk, b, s_idx_q, lane);
                if (lane == 0u) {
                    int32_t bin = clamp(int32_t((sc - b_min) * inv_span), 0, 63);
                    atomic_fetch_add_explicit(&s_hist[bin], 1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup int32_t s_cut_bin;
            threadgroup int32_t s_tie_budget;
            if (d == 0u) {
                int32_t acc = 0;
                int32_t cut_bin = 0;
                for (int32_t bin = 63; bin >= 0; --bin) {
                    int32_t hc = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
                    if (acc + hc >= keep_blocks) {
                        cut_bin = bin;
                        break;
                    }
                    acc += hc;
                }
                s_cut_bin = cut_bin;
                s_tie_budget = max(0, keep_blocks - acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int32_t cut_bin = s_cut_bin;
            int32_t tie_budget = s_tie_budget;

            // Pass 3: score 8 blocks at a time in parallel, attend in exact ascending order
            int32_t kept = 0;
            int32_t ties_taken = 0;
            for (int32_t b0 = 0; b0 < n_blocks && kept < keep_blocks; b0 += 8) {
                int32_t b_mine = b0 + int32_t(warp);
                float sc_mine = (b_mine < n_blocks) ? qsa_score_block_warp(idx_k_blk, b_mine, s_idx_q, lane) : -INFINITY;
                if (lane == 0u) s_blk_sc[warp] = sc_mine;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                int32_t cnt = min(8, n_blocks - b0);
                for (int32_t w = 0; w < cnt && kept < keep_blocks; ++w) {
                    int32_t bin = clamp(int32_t((s_blk_sc[w] - b_min) * inv_span), 0, 63);
                    bool take = false;
                    if (bin > cut_bin) {
                        take = true;
                    } else if (bin == cut_bin && ties_taken < tie_budget) {
                        take = true;
                        ++ties_taken;
                    }
                    if (take) {
                        ++kept;
                        int32_t t0 = (b0 + w) << 2;
                        qsa_attend_4tokens(qd, k_cache, v_cache, t0, n_head_kv, hk, head_dim, d, lane, warp,
                                           s_red4, s_sc4, m_run, l_run, o_run);
                    }
                }
            }
            int32_t t = local_start;
            for (; t + 3 <= pos; t += 4) {
                qsa_attend_4tokens(qd, k_cache, v_cache, t, n_head_kv, hk, head_dim, d, lane, warp,
                                   s_red4, s_sc4, m_run, l_run, o_run);
            }
            for (; t <= pos; ++t) {
                ulong kv_base = (ulong(t) * ulong(n_head_kv) + ulong(hk)) * ulong(head_dim);
                float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
                float dot = simd_sum(qd * kd);
                if (lane == 0u) s_red4[0][warp] = dot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp == 0u) {
                    float tot = simd_sum((lane < 8u) ? s_red4[0][lane] : 0.0f);
                    if (lane == 0u) s_sc4[0] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float score = s_sc4[0];
                float m_new = fmax(m_run, score);
                float alpha = exp(m_run - m_new);
                float p = exp(score - m_new);
                float vd = fp8_e4m3_to_f32(v_cache[kv_base + d]);
                o_run = o_run * alpha + p * vd;
                l_run = l_run * alpha + p;
                m_run = m_new;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        float attn_v = (l_run > 0.0f) ? (o_run / l_run) : 0.0f;
        out_val = attn_v * sigmoid_exact(gate[q_base + d]);
    }

    if (write_q8 == 0u) {
        out_f32[q_base + d] = out_val;
    } else {
        float amax = simd_max(fabs(out_val));
        float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        int32_t qi = clamp(int32_t(rint(out_val * inv_s)), -127, 127);
        int32_t blocks_per_head = head_dim >> 5;
        device SmemQ8_1* dst = out_q8 + (ulong(r) * ulong(n_head) + ulong(h)) * ulong(blocks_per_head) + ulong(warp);
        dst->qs[lane] = int8_t(qi);
        if (lane == 0u) dst->d = sc;
    }
}

// Batched multi-slot QSA attention + gate -> direct Q8_1 output
// Grid: (n_head, b_len, 1), TG: 256
kernel void qwen4_qsa_attn_gate_q8_batch_kernel(
    device const float* q [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const float* idx_q [[buffer(2)]],
    constant QsaBatchSlot* slots [[buffer(3)]],
    device SmemQ8_1* out_q8 [[buffer(4)]],
    device const int32_t* pos_dev [[buffer(5)]],
    constant int32_t& n_head [[buffer(6)]],
    constant int32_t& n_head_kv [[buffer(7)]],
    constant int32_t& budget [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    int32_t h = int32_t(tgp.x);
    int32_t b = int32_t(tgp.y);
    int32_t hk = h / (n_head / n_head_kv);
    int32_t pos = pos_dev[b];
    int32_t seq_len = pos + 1;
    QsaBatchSlot slot = slots[b];
    device const uint8_t* k_cache = reinterpret_cast<device const uint8_t*>(slot.k_cache);
    device const uint8_t* v_cache = reinterpret_cast<device const uint8_t*>(slot.v_cache);
    device const uint8_t* idx_k_blk = reinterpret_cast<device const uint8_t*>(slot.idx_k_blk_cache);

    float scale = rsqrt(256.0f);
    ulong q_base = (ulong(b) * ulong(n_head) + ulong(h)) * 256ul;
    uint lane = d & 31u;
    uint warp = d >> 5;
    float out_val = 0.0f;

    if (pos >= 0) {
        float qd = q[q_base + d] * scale;
        threadgroup float s_red4[4][8];
        threadgroup float s_sc4[4];
        float m_run = -INFINITY;
        float l_run = 0.0f;
        float o_run = 0.0f;

        if (seq_len <= budget) {
            int32_t t = 0;
            for (; t + 3 <= pos; t += 4) {
                qsa_attend_4tokens(qd, k_cache, v_cache, t, n_head_kv, hk, 256, d, lane, warp,
                                   s_red4, s_sc4, m_run, l_run, o_run);
            }
            for (; t <= pos; ++t) {
                ulong kv_base = (ulong(t) * ulong(n_head_kv) + ulong(hk)) * 256ul;
                float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
                float dot = simd_sum(qd * kd);
                if (lane == 0u) s_red4[0][warp] = dot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp == 0u) {
                    float tot = simd_sum((lane < 8u) ? s_red4[0][lane] : 0.0f);
                    if (lane == 0u) s_sc4[0] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float score = s_sc4[0];
                float m_new = fmax(m_run, score);
                float alpha = exp(m_run - m_new);
                float p = exp(score - m_new);
                float vd = fp8_e4m3_to_f32(v_cache[kv_base + d]);
                o_run = o_run * alpha + p * vd;
                l_run = l_run * alpha + p;
                m_run = m_new;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            int32_t local_start = ((pos + 1 - (budget / 2)) & ~3);
            int32_t n_blocks = local_start >> 2;
            int32_t keep_blocks = (budget / 2) >> 2;
            threadgroup float s_idx_q[4][128];
            threadgroup atomic_int s_hist[64];
            threadgroup float s_wmin[8];
            threadgroup float s_wmax[8];
            threadgroup float s_blk_sc[8];

            if (d < 128u) {
                for (int ih = 0; ih < 4; ++ih) {
                    s_idx_q[ih][d] = idx_q[(ulong(b) * 4ul + ulong(ih)) * 128ul + d];
                }
            }
            if (d < 64u) atomic_store_explicit(&s_hist[d], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float w_min = INFINITY, w_max = -INFINITY;
            for (int32_t blk = int32_t(warp); blk < n_blocks; blk += 8) {
                float sc = qsa_score_block_warp(idx_k_blk, blk, s_idx_q, lane);
                if (lane == 0u) {
                    w_min = fmin(w_min, sc);
                    w_max = fmax(w_max, sc);
                }
            }
            if (lane == 0u) {
                s_wmin[warp] = w_min;
                s_wmax[warp] = w_max;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float s_bmin;
            threadgroup float s_bmax;
            if (d == 0u) {
                float mn = INFINITY, mx = -INFINITY;
                for (int w = 0; w < 8; ++w) {
                    mn = fmin(mn, s_wmin[w]);
                    mx = fmax(mx, s_wmax[w]);
                }
                s_bmin = (n_blocks > 0) ? mn : 0.0f;
                s_bmax = (n_blocks > 0) ? mx : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float b_min = s_bmin, b_max = s_bmax;
            float inv_span = (b_max > b_min + 1e-6f) ? (63.0f / (b_max - b_min)) : 0.0f;

            for (int32_t blk = int32_t(warp); blk < n_blocks; blk += 8) {
                float sc = qsa_score_block_warp(idx_k_blk, blk, s_idx_q, lane);
                if (lane == 0u) {
                    int32_t bin = clamp(int32_t((sc - b_min) * inv_span), 0, 63);
                    atomic_fetch_add_explicit(&s_hist[bin], 1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup int32_t s_cut_bin, s_tie_budget;
            if (d == 0u) {
                int32_t acc = 0, cut_bin = 0;
                for (int32_t bin = 63; bin >= 0; --bin) {
                    int32_t hc = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
                    if (acc + hc >= keep_blocks) { cut_bin = bin; break; }
                    acc += hc;
                }
                s_cut_bin = cut_bin;
                s_tie_budget = max(0, keep_blocks - acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int32_t cut_bin = s_cut_bin, tie_budget = s_tie_budget;
            int32_t kept = 0, ties_taken = 0;
            for (int32_t b0 = 0; b0 < n_blocks && kept < keep_blocks; b0 += 8) {
                int32_t blk = b0 + int32_t(warp);
                float sc_mine = (blk < n_blocks) ? qsa_score_block_warp(idx_k_blk, blk, s_idx_q, lane) : -INFINITY;
                if (lane == 0u) s_blk_sc[warp] = sc_mine;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                int32_t cnt = min(8, n_blocks - b0);
                for (int32_t w = 0; w < cnt && kept < keep_blocks; ++w) {
                    int32_t bin = clamp(int32_t((s_blk_sc[w] - b_min) * inv_span), 0, 63);
                    bool take = (bin > cut_bin) || (bin == cut_bin && ties_taken < tie_budget);
                    if (bin == cut_bin && take) ++ties_taken;
                    if (take) {
                        ++kept;
                        int32_t t0 = (b0 + w) << 2;
                        qsa_attend_4tokens(qd, k_cache, v_cache, t0, n_head_kv, hk, 256, d, lane, warp,
                                           s_red4, s_sc4, m_run, l_run, o_run);
                    }
                }
            }
            int32_t t = local_start;
            for (; t + 3 <= pos; t += 4) {
                qsa_attend_4tokens(qd, k_cache, v_cache, t, n_head_kv, hk, 256, d, lane, warp,
                                   s_red4, s_sc4, m_run, l_run, o_run);
            }
            for (; t <= pos; ++t) {
                ulong kv_base = (ulong(t) * ulong(n_head_kv) + ulong(hk)) * 256ul;
                float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
                float dot = simd_sum(qd * kd);
                if (lane == 0u) s_red4[0][warp] = dot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp == 0u) {
                    float tot = simd_sum((lane < 8u) ? s_red4[0][lane] : 0.0f);
                    if (lane == 0u) s_sc4[0] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float score = s_sc4[0];
                float m_new = fmax(m_run, score);
                float alpha = exp(m_run - m_new);
                float p = exp(score - m_new);
                float vd = fp8_e4m3_to_f32(v_cache[kv_base + d]);
                o_run = o_run * alpha + p * vd;
                l_run = l_run * alpha + p;
                m_run = m_new;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        float attn_v = (l_run > 0.0f) ? (o_run / l_run) : 0.0f;
        out_val = attn_v * sigmoid_exact(gate[q_base + d]);
    }

    float amax = simd_max(fabs(out_val));
    float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    int32_t qi = clamp(int32_t(rint(out_val * inv_s)), -127, 127);
    device SmemQ8_1* dst = out_q8 + (ulong(b) * ulong(n_head) + ulong(h)) * 8ul + ulong(warp);
    dst->qs[lane] = int8_t(qi);
    if (lane == 0u) dst->d = sc;
}

// ============================================================================
// Multi-TG Shared-KV-Read Sparse Indexer + GQA-8 FP32 MMA FlashDecoding QSA
// ============================================================================

// Stage 1a: Multi-TG shared idx_k_blk scorer (reads idx_k_blk ONCE per 8-row group!)
// Grid: (n_chunks, (rows + 7)/8, 1), TG: 256 (8 warps)
kernel void qwen4_qsa_score_blocks_kernel(
    device const float* idx_q [[buffer(0)]],
    device const uint8_t* idx_k_blk [[buffer(1)]],
    device const int32_t* pos_dev [[buffer(2)]],
    device float* scores_buf [[buffer(3)]],
    device float* chunk_min [[buffer(4)]],
    device float* chunk_max [[buffer(5)]],
    constant int32_t& rows [[buffer(6)]],
    constant int32_t& pos_start [[buffer(7)]],
    constant uint32_t& use_pos_dev [[buffer(8)]],
    constant int32_t& budget [[buffer(9)]],
    constant int32_t& max_blocks_per_row [[buffer(10)]],
    constant int32_t& n_chunks [[buffer(11)]],
    constant int32_t& row_off [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t r_base = int32_t(tgp.y) * 8;
    int32_t r_cnt = min(8, rows - r_base);
    if (r_cnt <= 0) return;

    int32_t pos_base = ((use_pos_dev != 0u) ? pos_dev[0] : pos_start) + row_off;
    int32_t max_pos = pos_base + r_base + r_cnt - 1;
    if (max_pos < 0 || (max_pos + 1) <= budget) return;

    int32_t max_local_start = ((max_pos + 1 - (budget / 2)) & ~3);
    int32_t max_n_blocks = max_local_start >> 2;
    if (max_n_blocks <= 0 || max_n_blocks > max_blocks_per_row) return;

    int32_t row_n_blocks[8];
    for (int32_t lr = 0; lr < 8; ++lr) {
        if (lr < r_cnt) {
            int32_t p = pos_base + r_base + lr;
            row_n_blocks[lr] = (p >= 0 && (p + 1) > budget) ? (((p + 1 - (budget / 2)) & ~3) >> 2) : 0;
        } else {
            row_n_blocks[lr] = 0;
        }
    }

    uint warp = tid >> 5;
    uint lane = tid & 31u;

    threadgroup float s_idx_q[8][4][128];
    for (int32_t lr = 0; lr < r_cnt; ++lr) {
        ulong r_glob = ulong(row_off + r_base + lr) * 512ul;
        uint e0 = tid;
        uint e1 = tid + 256u;
        s_idx_q[lr][e0 >> 7][e0 & 127u] = idx_q[r_glob + e0];
        s_idx_q[lr][e1 >> 7][e1 & 127u] = idx_q[r_glob + e1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w_min[8];
    float w_max[8];
    for (int32_t lr = 0; lr < 8; ++lr) {
        w_min[lr] = INFINITY;
        w_max[lr] = -INFINITY;
    }

    int32_t stride = n_chunks * 8;
    for (int32_t b = int32_t(tgp.x) * 8 + int32_t(warp); b < max_n_blocks; b += stride) {
        device const uint8_t* kp = idx_k_blk + ulong(b) * 128ul;
        float k0 = fp8_e4m3_to_f32(kp[lane + 0u]);
        float k1 = fp8_e4m3_to_f32(kp[lane + 32u]);
        float k2 = fp8_e4m3_to_f32(kp[lane + 64u]);
        float k3 = fp8_e4m3_to_f32(kp[lane + 96u]);

        for (int32_t lr = 0; lr < r_cnt; ++lr) {
            if (b < row_n_blocks[lr]) {
                float sc = 0.0f;
                for (int ih = 0; ih < 4; ++ih) {
                    float p = fma(s_idx_q[lr][ih][lane + 0u], k0,
                              fma(s_idx_q[lr][ih][lane + 32u], k1,
                              fma(s_idx_q[lr][ih][lane + 64u], k2,
                                  s_idx_q[lr][ih][lane + 96u] * k3)));
                    sc += fmax(simd_sum(p), 0.0f);
                }
                if (lane == 0u) {
                    scores_buf[ulong(r_base + lr) * ulong(max_blocks_per_row) + ulong(b)] = sc;
                    w_min[lr] = fmin(w_min[lr], sc);
                    w_max[lr] = fmax(w_max[lr], sc);
                }
            }
        }
    }

    threadgroup float s_wmin[8][8];
    threadgroup float s_wmax[8][8];
    if (lane == 0u) {
        for (int32_t lr = 0; lr < r_cnt; ++lr) {
            s_wmin[lr][warp] = w_min[lr];
            s_wmax[lr][warp] = w_max[lr];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int32_t(tid) < r_cnt) {
        int32_t lr = int32_t(tid);
        float mn = INFINITY, mx = -INFINITY;
        for (int w = 0; w < 8; ++w) {
            mn = fmin(mn, s_wmin[lr][w]);
            mx = fmax(mx, s_wmax[lr][w]);
        }
        chunk_min[ulong(tgp.x) * ulong(rows) + ulong(r_base + lr)] = mn;
        chunk_max[ulong(tgp.x) * ulong(rows) + ulong(r_base + lr)] = mx;
    }
}

// Stage 1b: Histogram + Parallel Prefix-Sum Compaction from precomputed scores_buf!
// Grid: (rows, 1, 1), TG: 256 (8 warps)
kernel void qwen4_qsa_select_from_scores_kernel(
    device const float* idx_q [[buffer(0)]],
    device const uint8_t* idx_k_blk [[buffer(1)]],
    device const int32_t* pos_dev [[buffer(2)]],
    device int32_t* sel_counts [[buffer(3)]],
    device int32_t* sel_blocks [[buffer(4)]],
    device const float* scores_buf [[buffer(5)]],
    device const float* chunk_min [[buffer(6)]],
    device const float* chunk_max [[buffer(7)]],
    constant int32_t& rows [[buffer(8)]],
    constant int32_t& pos_start [[buffer(9)]],
    constant uint32_t& use_pos_dev [[buffer(10)]],
    constant int32_t& budget [[buffer(11)]],
    constant int32_t& max_keep [[buffer(12)]],
    constant int32_t& max_blocks_per_row [[buffer(13)]],
    constant int32_t& n_chunks [[buffer(14)]],
    constant int32_t& row_off [[buffer(15)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t pos_base = ((use_pos_dev != 0u) ? pos_dev[0] : pos_start) + row_off;
    int32_t pos = pos_base + int32_t(r);
    int32_t seq_len = pos + 1;
    if (pos < 0 || seq_len <= budget) {
        if (tid == 0u) sel_counts[r] = 0;
        return;
    }
    int32_t local_start = ((pos + 1 - (budget / 2)) & ~3);
    int32_t n_blocks = local_start >> 2;
    int32_t keep_blocks = min((budget / 2) >> 2, max_keep);
    if (n_blocks <= 0 || keep_blocks <= 0) {
        if (tid == 0u) sel_counts[r] = 0;
        return;
    }

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    threadgroup atomic_int s_hist[64];
    if (tid < 64u) atomic_store_explicit(&s_hist[tid], 0, memory_order_relaxed);

    int32_t grp_end = min(rows, ((int32_t(r) >> 3) + 1) * 8) - 1;
    int32_t max_pos = pos_base + grp_end;
    int32_t max_n_blocks = ((max_pos + 1 - (budget / 2)) & ~3) >> 2;
    bool use_cached = (max_n_blocks <= max_blocks_per_row);

    threadgroup float s_bmin;
    threadgroup float s_bmax;

    if (use_cached) {
        threadgroup float s_wmin[8];
        threadgroup float s_wmax[8];
        float mn = INFINITY, mx = -INFINITY;
        for (int32_t ch = int32_t(tid); ch < n_chunks; ch += 256) {
            mn = fmin(mn, chunk_min[ulong(ch) * ulong(rows) + ulong(r)]);
            mx = fmax(mx, chunk_max[ulong(ch) * ulong(rows) + ulong(r)]);
        }
        mn = simd_min(mn);
        mx = simd_max(mx);
        if (lane == 0u) { s_wmin[warp] = mn; s_wmax[warp] = mx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gmn = INFINITY, gmx = -INFINITY;
            for (int w = 0; w < 8; ++w) { gmn = fmin(gmn, s_wmin[w]); gmx = fmax(gmx, s_wmax[w]); }
            s_bmin = gmn;
            s_bmax = gmx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float b_min = s_bmin;
        float b_max = s_bmax;
        float inv_span = (b_max > b_min + 1e-6f) ? (63.0f / (b_max - b_min)) : 0.0f;

        device const float* row_scores = scores_buf + ulong(r) * ulong(max_blocks_per_row);
        for (int32_t b = int32_t(tid); b < n_blocks; b += 256) {
            int32_t bin = clamp(int32_t((row_scores[b] - b_min) * inv_span), 0, 63);
            atomic_fetch_add_explicit(&s_hist[bin], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup int32_t s_cut_bin;
        threadgroup int32_t s_tie_budget;
        if (tid == 0u) {
            int32_t acc = 0;
            int32_t cut_bin = 0;
            for (int32_t bin = 63; bin >= 0; --bin) {
                int32_t hc = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
                if (acc + hc >= keep_blocks) { cut_bin = bin; break; }
                acc += hc;
            }
            s_cut_bin = cut_bin;
            s_tie_budget = max(0, keep_blocks - acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int32_t cut_bin = s_cut_bin;
        int32_t tie_budget = s_tie_budget;

        device int32_t* dst_sel = sel_blocks + ulong(r) * ulong(max_keep);
        threadgroup uint s_wsum[8];
        threadgroup uint s_woff[8];
        threadgroup uint s_btot;

        int32_t kept = 0;
        int32_t ties_taken = 0;
        for (int32_t b0 = 0; b0 < n_blocks && kept < keep_blocks; b0 += 256) {
            int32_t b = b0 + int32_t(tid);
            uint is_gt = 0u;
            uint is_eq = 0u;
            if (b < n_blocks) {
                int32_t bin = clamp(int32_t((row_scores[b] - b_min) * inv_span), 0, 63);
                is_gt = (bin > cut_bin) ? 1u : 0u;
                is_eq = (bin == cut_bin) ? 1u : 0u;
            }

            // Parallel prefix sum for tie ranks across 256 threads
            uint eq_l = simd_prefix_exclusive_sum(is_eq);
            uint eq_w = simd_sum(is_eq);
            if (lane == 0u) s_wsum[warp] = eq_w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                uint x = (lane < 8u) ? s_wsum[lane] : 0u;
                uint p = simd_prefix_exclusive_sum(x);
                if (lane < 8u) s_woff[lane] = p;
                if (lane == 7u) s_btot = p + x;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_rank = uint(ties_taken) + s_woff[warp] + eq_l;
            ties_taken += int32_t(s_btot);

            uint take = (is_gt != 0u || (is_eq != 0u && int32_t(eq_rank) < tie_budget)) ? 1u : 0u;

            // Parallel prefix sum for output positions across 256 threads
            uint tk_l = simd_prefix_exclusive_sum(take);
            uint tk_w = simd_sum(take);
            if (lane == 0u) s_wsum[warp] = tk_w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                uint x = (lane < 8u) ? s_wsum[lane] : 0u;
                uint p = simd_prefix_exclusive_sum(x);
                if (lane < 8u) s_woff[lane] = p;
                if (lane == 7u) s_btot = p + x;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int32_t out_pos = kept + int32_t(s_woff[warp] + tk_l);
            if (take != 0u && out_pos < keep_blocks) {
                dst_sel[out_pos] = b;
            }
            kept = min(keep_blocks, kept + int32_t(s_btot));
        }
        if (tid == 0u) sel_counts[r] = kept;
        return;
    }

    // Fallback when context exceeds scratch capacity (>1M tokens)
    threadgroup float s_idx_q[4][128];
    threadgroup float s_wmin[8];
    threadgroup float s_wmax[8];
    if (tid < 128u) {
        for (int ih = 0; ih < 4; ++ih) {
            s_idx_q[ih][tid] = idx_q[(ulong(row_off + int32_t(r)) * 4ul + ulong(ih)) * 128ul + tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w_min = INFINITY, w_max = -INFINITY;
    for (int32_t b = int32_t(warp); b < n_blocks; b += 8) {
        float sc = qsa_score_block_warp(idx_k_blk, b, s_idx_q, lane);
        if (lane == 0u) { w_min = fmin(w_min, sc); w_max = fmax(w_max, sc); }
    }
    if (lane == 0u) { s_wmin[warp] = w_min; s_wmax[warp] = w_max; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mn = INFINITY, mx = -INFINITY;
        for (int w = 0; w < 8; ++w) { mn = fmin(mn, s_wmin[w]); mx = fmax(mx, s_wmax[w]); }
        s_bmin = mn; s_bmax = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float b_min = s_bmin, b_max = s_bmax;
    float inv_span = (b_max > b_min + 1e-6f) ? (63.0f / (b_max - b_min)) : 0.0f;
    for (int32_t b = int32_t(warp); b < n_blocks; b += 8) {
        float sc = qsa_score_block_warp(idx_k_blk, b, s_idx_q, lane);
        if (lane == 0u) {
            int32_t bin = clamp(int32_t((sc - b_min) * inv_span), 0, 63);
            atomic_fetch_add_explicit(&s_hist[bin], 1, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup int32_t s_cut_bin;
    threadgroup int32_t s_tie_budget;
    if (tid == 0u) {
        int32_t acc = 0, cut_bin = 0;
        for (int32_t bin = 63; bin >= 0; --bin) {
            int32_t hc = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
            if (acc + hc >= keep_blocks) { cut_bin = bin; break; }
            acc += hc;
        }
        s_cut_bin = cut_bin;
        s_tie_budget = max(0, keep_blocks - acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int32_t cut_bin = s_cut_bin, tie_budget = s_tie_budget;
    device int32_t* dst_sel = sel_blocks + ulong(r) * ulong(max_keep);
    threadgroup float s_blk_sc[8];
    int32_t kept = 0, ties_taken = 0;
    for (int32_t b0 = 0; b0 < n_blocks && kept < keep_blocks; b0 += 8) {
        int32_t b_mine = b0 + int32_t(warp);
        float sc_mine = (b_mine < n_blocks) ? qsa_score_block_warp(idx_k_blk, b_mine, s_idx_q, lane) : -INFINITY;
        if (lane == 0u) s_blk_sc[warp] = sc_mine;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int32_t cnt = min(8, n_blocks - b0);
        for (int32_t w = 0; w < cnt && kept < keep_blocks; ++w) {
            int32_t bin = clamp(int32_t((s_blk_sc[w] - b_min) * inv_span), 0, 63);
            bool take = (bin > cut_bin) || (bin == cut_bin && ties_taken < tie_budget);
            if (bin == cut_bin && take) ++ties_taken;
            if (take) { if (tid == 0u) dst_sel[kept] = b0 + w; ++kept; }
        }
    }
    if (tid == 0u) sel_counts[r] = kept;
}

// GQA-8 exact FP32 MMA tile helper: attends 8 Q heads against up to 8 KV tokens (ONLY 3 barriers!)
inline void qsa_gqa8_attend_8tokens(
    device const uint8_t* k_cache,
    device const uint8_t* v_cache,
    thread const int32_t (&t_idx)[8],
    int32_t n_valid,
    int32_t n_head_kv,
    int32_t hk,
    uint tid,
    uint warp,
    threadgroup float (&sQ)[8][260],
    threadgroup float (&sK)[8][260],
    threadgroup half (&sV)[8][260],
    threadgroup float (&sScore)[4][8][8],
    threadgroup float (&sP)[8][8],
    threadgroup float (&sAlpha)[8],
    threadgroup float (&sM)[8],
    threadgroup float (&sL)[8],
    thread float (&o0)[8],
    thread float (&o1)[8]
) {
    int32_t tr = int32_t(tid >> 4);         // 0..7 (token row)
    int32_t tc = int32_t(tid & 15u) * 16;   // 0, 16, ..., 240
    ulong kv_base_tr = (tr < n_valid) ? ((ulong(t_idx[tr]) * ulong(n_head_kv) + ulong(hk)) * 256ul + ulong(tc)) : 0ul;

    // Step 1: Load 8 tokens of FP8 K (16 bytes/thread coalesced!) -> sK[8][260]
    if (tr < n_valid) {
        device const uchar4* kp4 = reinterpret_cast<device const uchar4*>(k_cache + kv_base_tr);
        for (int k = 0; k < 4; ++k) {
            uchar4 b4 = kp4[k];
            int32_t cc = tc + k * 4;
            sK[tr][cc + 0] = fp8_e4m3_to_f32(b4.x);
            sK[tr][cc + 1] = fp8_e4m3_to_f32(b4.y);
            sK[tr][cc + 2] = fp8_e4m3_to_f32(b4.z);
            sK[tr][cc + 3] = fp8_e4m3_to_f32(b4.w);
        }
    } else {
        for (int k = 0; k < 16; ++k) sK[tr][tc + k] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier A

    // Step 2: 4 warps compute S = Q @ K^T (exact FP32 simdgroup_float8x8) AND load FP8 V -> half sV!
    simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    int32_t w_d0 = int32_t(warp) * 64;
    for (int ks = 0; ks < 64; ks += 8) {
        simdgroup_float8x8 ma, mb;
        simdgroup_load(ma, &sQ[0][w_d0 + ks], 260);
        simdgroup_load(mb, &sK[0][w_d0 + ks], 260, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s_acc, ma, mb, s_acc);
    }
    simdgroup_store(s_acc, &sScore[warp][0][0], 8);

    if (tr < n_valid) {
        device const uchar4* vp4 = reinterpret_cast<device const uchar4*>(v_cache + kv_base_tr);
        for (int k = 0; k < 4; ++k) {
            uchar4 b4 = vp4[k];
            int32_t cc = tc + k * 4;
            sV[tr][cc + 0] = half(fp8_e4m3_to_f32(b4.x));
            sV[tr][cc + 1] = half(fp8_e4m3_to_f32(b4.y));
            sV[tr][cc + 2] = half(fp8_e4m3_to_f32(b4.z));
            sV[tr][cc + 3] = half(fp8_e4m3_to_f32(b4.w));
        }
    } else {
        for (int k = 0; k < 16; ++k) sV[tr][tc + k] = half(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier B

    // Step 3: Online softmax across 8 tokens for all 8 Q heads (64 threads = 8x8 butterfly!)
    if (tid < 64u) {
        int32_t qh = int32_t(tid >> 3);
        int32_t tk = int32_t(tid & 7u);
        float sc = (tk < n_valid)
            ? (sScore[0][qh][tk] + sScore[1][qh][tk] + sScore[2][qh][tk] + sScore[3][qh][tk])
            : -INFINITY;
        float m_blk = sc;
        m_blk = fmax(m_blk, simd_shuffle_xor(m_blk, 1));
        m_blk = fmax(m_blk, simd_shuffle_xor(m_blk, 2));
        m_blk = fmax(m_blk, simd_shuffle_xor(m_blk, 4));
        float m_old = sM[qh];
        float m_new = fmax(m_old, m_blk);
        float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
        float p = (tk < n_valid) ? exp(sc - m_new) : 0.0f;
        float p_sum = p;
        p_sum += simd_shuffle_xor(p_sum, 1);
        p_sum += simd_shuffle_xor(p_sum, 2);
        p_sum += simd_shuffle_xor(p_sum, 4);
        sP[qh][tk] = p;
        if (tk == 0) {
            sAlpha[qh] = alpha;
            sM[qh] = m_new;
            sL[qh] = sL[qh] * alpha + p_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier C

    // Step 4: Accumulate O = alpha * O + P @ V across 2 columns per thread for all 8 Q heads!
    uint d0 = tid * 2u;
    uint d1 = d0 + 1u;
    float v0_0 = float(sV[0][d0]), v0_1 = float(sV[1][d0]), v0_2 = float(sV[2][d0]), v0_3 = float(sV[3][d0]);
    float v0_4 = float(sV[4][d0]), v0_5 = float(sV[5][d0]), v0_6 = float(sV[6][d0]), v0_7 = float(sV[7][d0]);
    float v1_0 = float(sV[0][d1]), v1_1 = float(sV[1][d1]), v1_2 = float(sV[2][d1]), v1_3 = float(sV[3][d1]);
    float v1_4 = float(sV[4][d1]), v1_5 = float(sV[5][d1]), v1_6 = float(sV[6][d1]), v1_7 = float(sV[7][d1]);

    for (int qh = 0; qh < 8; ++qh) {
        float a = sAlpha[qh];
        float p0 = sP[qh][0], p1 = sP[qh][1], p2 = sP[qh][2], p3 = sP[qh][3];
        float p4 = sP[qh][4], p5 = sP[qh][5], p6 = sP[qh][6], p7 = sP[qh][7];
        float pv0 = fma(p0, v0_0, fma(p1, v0_1, fma(p2, v0_2, fma(p3, v0_3,
                    fma(p4, v0_4, fma(p5, v0_5, fma(p6, v0_6, p7 * v0_7)))))));
        float pv1 = fma(p0, v1_0, fma(p1, v1_1, fma(p2, v1_2, fma(p3, v1_3,
                    fma(p4, v1_4, fma(p5, v1_5, fma(p6, v1_6, p7 * v1_7)))))));
        o0[qh] = fma(a, o0[qh], pv0);
        o1[qh] = fma(a, o1[qh], pv1);
    }
}

// Stage 2a (Fast GQA-8): 8 Q heads share ONE KV load + FP32 MMA! (8x fewer KV reads!)
// Grid: (rows * n_head_kv, split_k, 1), TG: 128 (4 warps)
kernel void qwen4_qsa_splitk_part_gqa8_kernel(
    device const float* q [[buffer(0)]],
    device const uint8_t* k_cache [[buffer(1)]],
    device const uint8_t* v_cache [[buffer(2)]],
    device const int32_t* pos_dev [[buffer(3)]],
    device const int32_t* sel_counts [[buffer(4)]],
    device const int32_t* sel_blocks [[buffer(5)]],
    device float* part_m [[buffer(6)]],
    device float* part_l [[buffer(7)]],
    device float* part_o [[buffer(8)]],
    constant int32_t& pos_start [[buffer(9)]],
    constant uint32_t& use_pos_dev [[buffer(10)]],
    constant int32_t& n_head [[buffer(11)]],
    constant int32_t& n_head_kv [[buffer(12)]],
    constant int32_t& budget [[buffer(13)]],
    constant int32_t& max_keep [[buffer(14)]],
    constant int32_t& split_k [[buffer(15)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t rhk = int32_t(tgp.x);
    int32_t sp = int32_t(tgp.y);
    int32_t pos_base = (use_pos_dev != 0u) ? pos_dev[0] : pos_start;
    int32_t r = rhk / n_head_kv;
    int32_t hk = rhk % n_head_kv;
    int32_t h0 = hk * 8;
    int32_t pos = pos_base + r;
    int32_t seq_len = pos + 1;

    uint d0 = tid * 2u;
    uint d1 = d0 + 1u;

    if (pos < 0) {
        for (int qh = 0; qh < 8; ++qh) {
            ulong slot_idx = ulong(r * n_head + h0 + qh) * ulong(split_k) + ulong(sp);
            if (tid == 0u) { part_m[slot_idx] = -INFINITY; part_l[slot_idx] = 0.0f; }
            part_o[slot_idx * 256ul + d0] = 0.0f;
            part_o[slot_idx * 256ul + d1] = 0.0f;
        }
        return;
    }

    threadgroup float sQ[8][260];
    threadgroup float sK[8][260];
    threadgroup half sV[8][260];
    threadgroup float sScore[4][8][8];
    threadgroup float sP[8][8];
    threadgroup float sAlpha[8];
    threadgroup float sM[8];
    threadgroup float sL[8];

    float scale = rsqrt(256.0f);
    for (int qh = 0; qh < 8; ++qh) {
        ulong qb = (ulong(r) * ulong(n_head) + ulong(h0 + qh)) * 256ul;
        sQ[qh][d0] = q[qb + d0] * scale;
        sQ[qh][d1] = q[qb + d1] * scale;
    }
    if (tid < 8u) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float o0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint warp = tid >> 5;
    int32_t t_idx[8];

    if (seq_len <= budget) {
        int32_t chunk = (seq_len + split_k - 1) / split_k;
        int32_t t_lo = sp * chunk;
        int32_t t_hi = min(seq_len, t_lo + chunk);
        for (int32_t t = t_lo; t < t_hi; t += 8) {
            int32_t nv = min(8, t_hi - t);
            for (int k = 0; k < 8; ++k) t_idx[k] = t + k;
            qsa_gqa8_attend_8tokens(k_cache, v_cache, t_idx, nv, n_head_kv, hk, tid, warp,
                                    sQ, sK, sV, sScore, sP, sAlpha, sM, sL, o0, o1);
        }
    } else {
        int32_t kept = sel_counts[r];
        device const int32_t* row_sel = sel_blocks + ulong(r) * ulong(max_keep);
        int32_t b_chunk = (kept + split_k - 1) / split_k;
        int32_t sb_lo = sp * b_chunk;
        int32_t sb_hi = min(kept, sb_lo + b_chunk);
        for (int32_t bi = sb_lo; bi < sb_hi; bi += 2) {
            int32_t tb0 = row_sel[bi] << 2;
            t_idx[0] = tb0 + 0; t_idx[1] = tb0 + 1; t_idx[2] = tb0 + 2; t_idx[3] = tb0 + 3;
            int32_t nv = 4;
            if (bi + 1 < sb_hi) {
                int32_t tb1 = row_sel[bi + 1] << 2;
                t_idx[4] = tb1 + 0; t_idx[5] = tb1 + 1; t_idx[6] = tb1 + 2; t_idx[7] = tb1 + 3;
                nv = 8;
            }
            qsa_gqa8_attend_8tokens(k_cache, v_cache, t_idx, nv, n_head_kv, hk, tid, warp,
                                    sQ, sK, sV, sScore, sP, sAlpha, sM, sL, o0, o1);
        }

        int32_t local_start = ((pos + 1 - (budget / 2)) & ~3);
        int32_t local_len = (pos + 1) - local_start;
        int32_t l_chunk = (local_len + split_k - 1) / split_k;
        int32_t lt_lo = local_start + sp * l_chunk;
        int32_t lt_hi = min(pos + 1, lt_lo + l_chunk);
        for (int32_t t = lt_lo; t < lt_hi; t += 8) {
            int32_t nv = min(8, lt_hi - t);
            for (int k = 0; k < 8; ++k) t_idx[k] = t + k;
            qsa_gqa8_attend_8tokens(k_cache, v_cache, t_idx, nv, n_head_kv, hk, tid, warp,
                                    sQ, sK, sV, sScore, sP, sAlpha, sM, sL, o0, o1);
        }
    }

    for (int qh = 0; qh < 8; ++qh) {
        ulong slot_idx = ulong(r * n_head + h0 + qh) * ulong(split_k) + ulong(sp);
        if (tid == 0u) {
            part_m[slot_idx] = sM[qh];
            part_l[slot_idx] = sL[qh];
        }
        part_o[slot_idx * 256ul + d0] = o0[qh];
        part_o[slot_idx * 256ul + d1] = o1[qh];
    }
}

// Direct GQA-8 FP32 MMA Attention + Gate (split_k=1 for prefill rows>=16, ZERO part_o scratch!)
// Grid: (rows * n_head_kv, 1, 1), TG: 128 (4 warps)
kernel void qwen4_qsa_gqa8_direct_kernel(
    device const float* q [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const uint8_t* k_cache [[buffer(2)]],
    device const uint8_t* v_cache [[buffer(3)]],
    device const int32_t* pos_dev [[buffer(4)]],
    device const int32_t* sel_counts [[buffer(5)]],
    device const int32_t* sel_blocks [[buffer(6)]],
    device float* out_f32 [[buffer(7)]],
    device SmemQ8_1* out_q8 [[buffer(8)]],
    constant int32_t& pos_start [[buffer(9)]],
    constant uint32_t& use_pos_dev [[buffer(10)]],
    constant int32_t& n_head [[buffer(11)]],
    constant int32_t& n_head_kv [[buffer(12)]],
    constant int32_t& budget [[buffer(13)]],
    constant int32_t& max_keep [[buffer(14)]],
    constant int32_t& row_off [[buffer(15)]],
    constant uint32_t& write_q8 [[buffer(16)]],
    uint rhk [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t r = int32_t(rhk) / n_head_kv;
    int32_t hk = int32_t(rhk) % n_head_kv;
    int32_t h0 = hk * 8;
    int32_t r_glob = row_off + r;
    int32_t pos_base = (use_pos_dev != 0u) ? pos_dev[0] : pos_start;
    int32_t pos = pos_base + r_glob;
    int32_t seq_len = pos + 1;

    uint d0 = tid * 2u;
    uint d1 = d0 + 1u;

    threadgroup float sQ[8][260];
    threadgroup float sK[8][260];
    threadgroup half sV[8][260];
    threadgroup float sScore[4][8][8];
    threadgroup float sP[8][8];
    threadgroup float sAlpha[8];
    threadgroup float sM[8];
    threadgroup float sL[8];

    float o0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (pos >= 0) {
        float scale = rsqrt(256.0f);
        for (int qh = 0; qh < 8; ++qh) {
            ulong qb = (ulong(r_glob) * ulong(n_head) + ulong(h0 + qh)) * 256ul;
            sQ[qh][d0] = q[qb + d0] * scale;
            sQ[qh][d1] = q[qb + d1] * scale;
        }
        if (tid < 8u) { sM[tid] = -INFINITY; sL[tid] = 0.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint warp = tid >> 5;
        int32_t t_idx[8];

        if (seq_len <= budget) {
            for (int32_t t = 0; t < seq_len; t += 8) {
                int32_t nv = min(8, seq_len - t);
                for (int k = 0; k < 8; ++k) t_idx[k] = t + k;
                qsa_gqa8_attend_8tokens(k_cache, v_cache, t_idx, nv, n_head_kv, hk, tid, warp,
                                        sQ, sK, sV, sScore, sP, sAlpha, sM, sL, o0, o1);
            }
        } else {
            int32_t kept = sel_counts[r];
            device const int32_t* row_sel = sel_blocks + ulong(r) * ulong(max_keep);
            for (int32_t bi = 0; bi < kept; bi += 2) {
                int32_t tb0 = row_sel[bi] << 2;
                t_idx[0] = tb0 + 0; t_idx[1] = tb0 + 1; t_idx[2] = tb0 + 2; t_idx[3] = tb0 + 3;
                int32_t nv = 4;
                if (bi + 1 < kept) {
                    int32_t tb1 = row_sel[bi + 1] << 2;
                    t_idx[4] = tb1 + 0; t_idx[5] = tb1 + 1; t_idx[6] = tb1 + 2; t_idx[7] = tb1 + 3;
                    nv = 8;
                }
                qsa_gqa8_attend_8tokens(k_cache, v_cache, t_idx, nv, n_head_kv, hk, tid, warp,
                                        sQ, sK, sV, sScore, sP, sAlpha, sM, sL, o0, o1);
            }
            int32_t local_start = ((pos + 1 - (budget / 2)) & ~3);
            for (int32_t t = local_start; t < seq_len; t += 8) {
                int32_t nv = min(8, seq_len - t);
                for (int k = 0; k < 8; ++k) t_idx[k] = t + k;
                qsa_gqa8_attend_8tokens(k_cache, v_cache, t_idx, nv, n_head_kv, hk, tid, warp,
                                        sQ, sK, sV, sScore, sP, sAlpha, sM, sL, o0, o1);
            }
        }
    }

    if (write_q8 == 0u) {
        for (int qh = 0; qh < 8; ++qh) {
            float inv_l = (pos >= 0 && sL[qh] > 0.0f) ? (1.0f / sL[qh]) : 0.0f;
            ulong qb = (ulong(r_glob) * ulong(n_head) + ulong(h0 + qh)) * 256ul;
            out_f32[qb + d0] = (o0[qh] * inv_l) * sigmoid_exact(gate[qb + d0]);
            out_f32[qb + d1] = (o1[qh] * inv_l) * sigmoid_exact(gate[qb + d1]);
        }
    } else {
        for (int qh = 0; qh < 8; ++qh) {
            float inv_l = (pos >= 0 && sL[qh] > 0.0f) ? (1.0f / sL[qh]) : 0.0f;
            ulong qb = (ulong(r_glob) * ulong(n_head) + ulong(h0 + qh)) * 256ul;
            sQ[qh][d0] = (o0[qh] * inv_l) * sigmoid_exact(gate[qb + d0]);
            sQ[qh][d1] = (o1[qh] * inv_l) * sigmoid_exact(gate[qb + d1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint warp = tid >> 5;
        uint lane = tid & 31u;
        for (int qh = 0; qh < 8; ++qh) {
            for (uint blk = warp; blk < 8u; blk += 4u) {
                float v = sQ[qh][blk * 32u + lane];
                float amax = simd_max(fabs(v));
                float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
                float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                int32_t qi = clamp(int32_t(rint(v * inv_s)), -127, 127);
                device SmemQ8_1* dst = out_q8 + (ulong(r_glob) * ulong(n_head) + ulong(h0 + qh)) * 8ul + ulong(blk);
                dst->qs[lane] = int8_t(qi);
                if (lane == 0u) dst->d = sc;
            }
        }
    }
}

// Batched Stage 1: Shared-indexer per batch slot b (eliminates 16x per-head indexing in batch decode!)
// Grid: (b_len, 1, 1), TG: 256 (8 warps)
kernel void qwen4_qsa_sparse_select_batch_kernel(
    device const float* idx_q [[buffer(0)]],
    constant QsaBatchSlot* slots [[buffer(1)]],
    device const int32_t* pos_dev [[buffer(2)]],
    device int32_t* sel_counts [[buffer(3)]],
    device int32_t* sel_blocks [[buffer(4)]],
    device float* scores_buf [[buffer(5)]],
    constant int32_t& budget [[buffer(6)]],
    constant int32_t& max_keep [[buffer(7)]],
    constant int32_t& max_blocks_per_row [[buffer(8)]],
    uint b_slot [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t pos = pos_dev[b_slot];
    int32_t seq_len = pos + 1;
    if (pos < 0 || seq_len <= budget) {
        if (tid == 0u) sel_counts[b_slot] = 0;
        return;
    }
    int32_t local_start = ((pos + 1 - (budget / 2)) & ~3);
    int32_t n_blocks = local_start >> 2;
    int32_t keep_blocks = min((budget / 2) >> 2, max_keep);
    if (n_blocks <= 0 || keep_blocks <= 0) {
        if (tid == 0u) sel_counts[b_slot] = 0;
        return;
    }
    QsaBatchSlot slot = slots[b_slot];
    device const uint8_t* idx_k_blk = reinterpret_cast<device const uint8_t*>(slot.idx_k_blk_cache);

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    threadgroup float s_idx_q[4][128];
    threadgroup atomic_int s_hist[64];
    threadgroup float s_wmin[8];
    threadgroup float s_wmax[8];

    if (tid < 128u) {
        for (int ih = 0; ih < 4; ++ih) {
            s_idx_q[ih][tid] = idx_q[(ulong(b_slot) * 4ul + ulong(ih)) * 128ul + tid];
        }
    }
    if (tid < 64u) atomic_store_explicit(&s_hist[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool cache_scores = (n_blocks <= max_blocks_per_row);
    device float* row_scores = scores_buf + ulong(b_slot) * ulong(max_blocks_per_row);

    float w_min = INFINITY, w_max = -INFINITY;
    for (int32_t b = int32_t(warp); b < n_blocks; b += 8) {
        float sc = qsa_score_block_warp(idx_k_blk, b, s_idx_q, lane);
        if (lane == 0u) {
            if (cache_scores) row_scores[b] = sc;
            w_min = fmin(w_min, sc);
            w_max = fmax(w_max, sc);
        }
    }
    if (lane == 0u) { s_wmin[warp] = w_min; s_wmax[warp] = w_max; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float s_bmin;
    threadgroup float s_bmax;
    if (tid == 0u) {
        float mn = INFINITY, mx = -INFINITY;
        for (int w = 0; w < 8; ++w) { mn = fmin(mn, s_wmin[w]); mx = fmax(mx, s_wmax[w]); }
        s_bmin = mn; s_bmax = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float b_min = s_bmin, b_max = s_bmax;
    float inv_span = (b_max > b_min + 1e-6f) ? (63.0f / (b_max - b_min)) : 0.0f;

    if (cache_scores) {
        for (int32_t b = int32_t(tid); b < n_blocks; b += 256) {
            int32_t bin = clamp(int32_t((row_scores[b] - b_min) * inv_span), 0, 63);
            atomic_fetch_add_explicit(&s_hist[bin], 1, memory_order_relaxed);
        }
    } else {
        for (int32_t b = int32_t(warp); b < n_blocks; b += 8) {
            float sc = qsa_score_block_warp(idx_k_blk, b, s_idx_q, lane);
            if (lane == 0u) {
                int32_t bin = clamp(int32_t((sc - b_min) * inv_span), 0, 63);
                atomic_fetch_add_explicit(&s_hist[bin], 1, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup int32_t s_cut_bin;
    threadgroup int32_t s_tie_budget;
    if (tid == 0u) {
        int32_t acc = 0, cut_bin = 0;
        for (int32_t bin = 63; bin >= 0; --bin) {
            int32_t hc = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
            if (acc + hc >= keep_blocks) { cut_bin = bin; break; }
            acc += hc;
        }
        s_cut_bin = cut_bin;
        s_tie_budget = max(0, keep_blocks - acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int32_t cut_bin = s_cut_bin, tie_budget = s_tie_budget;
    device int32_t* dst_sel = sel_blocks + ulong(b_slot) * ulong(max_keep);

    if (cache_scores) {
        threadgroup uint s_wsum[8];
        threadgroup uint s_woff[8];
        threadgroup uint s_btot;
        int32_t kept = 0, ties_taken = 0;
        for (int32_t b0 = 0; b0 < n_blocks && kept < keep_blocks; b0 += 256) {
            int32_t b = b0 + int32_t(tid);
            uint is_gt = 0u, is_eq = 0u;
            if (b < n_blocks) {
                int32_t bin = clamp(int32_t((row_scores[b] - b_min) * inv_span), 0, 63);
                is_gt = (bin > cut_bin) ? 1u : 0u;
                is_eq = (bin == cut_bin) ? 1u : 0u;
            }
            uint eq_l = simd_prefix_exclusive_sum(is_eq);
            uint eq_w = simd_sum(is_eq);
            if (lane == 0u) s_wsum[warp] = eq_w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                uint x = (lane < 8u) ? s_wsum[lane] : 0u;
                uint p = simd_prefix_exclusive_sum(x);
                if (lane < 8u) s_woff[lane] = p;
                if (lane == 7u) s_btot = p + x;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_rank = uint(ties_taken) + s_woff[warp] + eq_l;
            ties_taken += int32_t(s_btot);
            uint take = (is_gt != 0u || (is_eq != 0u && int32_t(eq_rank) < tie_budget)) ? 1u : 0u;
            uint tk_l = simd_prefix_exclusive_sum(take);
            uint tk_w = simd_sum(take);
            if (lane == 0u) s_wsum[warp] = tk_w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                uint x = (lane < 8u) ? s_wsum[lane] : 0u;
                uint p = simd_prefix_exclusive_sum(x);
                if (lane < 8u) s_woff[lane] = p;
                if (lane == 7u) s_btot = p + x;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int32_t out_pos = kept + int32_t(s_woff[warp] + tk_l);
            if (take != 0u && out_pos < keep_blocks) dst_sel[out_pos] = b;
            kept = min(keep_blocks, kept + int32_t(s_btot));
        }
        if (tid == 0u) sel_counts[b_slot] = kept;
    } else {
        threadgroup float s_blk_sc[8];
        int32_t kept = 0, ties_taken = 0;
        for (int32_t b0 = 0; b0 < n_blocks && kept < keep_blocks; b0 += 8) {
            int32_t b_mine = b0 + int32_t(warp);
            float sc_mine = (b_mine < n_blocks) ? qsa_score_block_warp(idx_k_blk, b_mine, s_idx_q, lane) : -INFINITY;
            if (lane == 0u) s_blk_sc[warp] = sc_mine;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int32_t cnt = min(8, n_blocks - b0);
            for (int32_t w = 0; w < cnt && kept < keep_blocks; ++w) {
                int32_t bin = clamp(int32_t((s_blk_sc[w] - b_min) * inv_span), 0, 63);
                bool take = (bin > cut_bin) || (bin == cut_bin && ties_taken < tie_budget);
                if (bin == cut_bin && take) ++ties_taken;
                if (take) { if (tid == 0u) dst_sel[kept] = b0 + w; ++kept; }
            }
        }
        if (tid == 0u) sel_counts[b_slot] = kept;
    }
}

// Batched Stage 2a (GQA-8 FP32 MMA Split-KV across b_len independent KV caches!)
// Grid: (b_len * n_head_kv, split_k, 1), TG: 128
kernel void qwen4_qsa_splitk_part_gqa8_batch_kernel(
    device const float* q [[buffer(0)]],
    constant QsaBatchSlot* slots [[buffer(1)]],
    device const int32_t* pos_dev [[buffer(2)]],
    device const int32_t* sel_counts [[buffer(3)]],
    device const int32_t* sel_blocks [[buffer(4)]],
    device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]],
    device float* part_o [[buffer(7)]],
    constant int32_t& n_head [[buffer(8)]],
    constant int32_t& n_head_kv [[buffer(9)]],
    constant int32_t& budget [[buffer(10)]],
    constant int32_t& max_keep [[buffer(11)]],
    constant int32_t& split_k [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t bhk = int32_t(tgp.x);
    int32_t sp = int32_t(tgp.y);
    int32_t b_slot = bhk / n_head_kv;
    int32_t hk = bhk % n_head_kv;
    int32_t h0 = hk * 8;
    int32_t pos = pos_dev[b_slot];
    int32_t seq_len = pos + 1;

    uint d0 = tid * 2u;
    uint d1 = d0 + 1u;

    if (pos < 0) {
        for (int qh = 0; qh < 8; ++qh) {
            ulong slot_idx = ulong(b_slot * n_head + h0 + qh) * ulong(split_k) + ulong(sp);
            if (tid == 0u) { part_m[slot_idx] = -INFINITY; part_l[slot_idx] = 0.0f; }
            part_o[slot_idx * 256ul + d0] = 0.0f;
            part_o[slot_idx * 256ul + d1] = 0.0f;
        }
        return;
    }

    QsaBatchSlot slot = slots[b_slot];
    device const uint8_t* k_cache = reinterpret_cast<device const uint8_t*>(slot.k_cache);
    device const uint8_t* v_cache = reinterpret_cast<device const uint8_t*>(slot.v_cache);

    threadgroup float sQ[8][260];
    threadgroup float sK[8][260];
    threadgroup half sV[8][260];
    threadgroup float sScore[4][8][8];
    threadgroup float sP[8][8];
    threadgroup float sAlpha[8];
    threadgroup float sM[8];
    threadgroup float sL[8];

    float scale = rsqrt(256.0f);
    for (int qh = 0; qh < 8; ++qh) {
        ulong qb = (ulong(b_slot) * ulong(n_head) + ulong(h0 + qh)) * 256ul;
        sQ[qh][d0] = q[qb + d0] * scale;
        sQ[qh][d1] = q[qb + d1] * scale;
    }
    if (tid < 8u) { sM[tid] = -INFINITY; sL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float o0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint warp = tid >> 5;
    int32_t t_idx[8];

    if (seq_len <= budget) {
        int32_t chunk = (seq_len + split_k - 1) / split_k;
        int32_t t_lo = sp * chunk;
        int32_t t_hi = min(seq_len, t_lo + chunk);
        for (int32_t t = t_lo; t < t_hi; t += 8) {
            int32_t nv = min(8, t_hi - t);
            for (int k = 0; k < 8; ++k) t_idx[k] = t + k;
            qsa_gqa8_attend_8tokens(k_cache, v_cache, t_idx, nv, n_head_kv, hk, tid, warp,
                                    sQ, sK, sV, sScore, sP, sAlpha, sM, sL, o0, o1);
        }
    } else {
        int32_t kept = sel_counts[b_slot];
        device const int32_t* row_sel = sel_blocks + ulong(b_slot) * ulong(max_keep);
        int32_t b_chunk = (kept + split_k - 1) / split_k;
        int32_t sb_lo = sp * b_chunk;
        int32_t sb_hi = min(kept, sb_lo + b_chunk);
        for (int32_t bi = sb_lo; bi < sb_hi; bi += 2) {
            int32_t tb0 = row_sel[bi] << 2;
            t_idx[0] = tb0 + 0; t_idx[1] = tb0 + 1; t_idx[2] = tb0 + 2; t_idx[3] = tb0 + 3;
            int32_t nv = 4;
            if (bi + 1 < sb_hi) {
                int32_t tb1 = row_sel[bi + 1] << 2;
                t_idx[4] = tb1 + 0; t_idx[5] = tb1 + 1; t_idx[6] = tb1 + 2; t_idx[7] = tb1 + 3;
                nv = 8;
            }
            qsa_gqa8_attend_8tokens(k_cache, v_cache, t_idx, nv, n_head_kv, hk, tid, warp,
                                    sQ, sK, sV, sScore, sP, sAlpha, sM, sL, o0, o1);
        }

        int32_t local_start = ((pos + 1 - (budget / 2)) & ~3);
        int32_t local_len = (pos + 1) - local_start;
        int32_t l_chunk = (local_len + split_k - 1) / split_k;
        int32_t lt_lo = local_start + sp * l_chunk;
        int32_t lt_hi = min(pos + 1, lt_lo + l_chunk);
        for (int32_t t = lt_lo; t < lt_hi; t += 8) {
            int32_t nv = min(8, lt_hi - t);
            for (int k = 0; k < 8; ++k) t_idx[k] = t + k;
            qsa_gqa8_attend_8tokens(k_cache, v_cache, t_idx, nv, n_head_kv, hk, tid, warp,
                                    sQ, sK, sV, sScore, sP, sAlpha, sM, sL, o0, o1);
        }
    }

    for (int qh = 0; qh < 8; ++qh) {
        ulong slot_idx = ulong(b_slot * n_head + h0 + qh) * ulong(split_k) + ulong(sp);
        if (tid == 0u) { part_m[slot_idx] = sM[qh]; part_l[slot_idx] = sL[qh]; }
        part_o[slot_idx * 256ul + d0] = o0[qh];
        part_o[slot_idx * 256ul + d1] = o1[qh];
    }
}

// ============================================================================
// 2-Stage Shared-Indexer + FlashDecoding Split-KV QSA (generic fallback)
// ============================================================================

// Stage 1: Score sparse blocks ONCE per row (shared across all 16 Q heads) -> sel_blocks[r, 0..kept]
// Grid: (rows, 1, 1), TG: 256 (8 warps)
kernel void qwen4_qsa_sparse_select_kernel(
    device const float* idx_q [[buffer(0)]],
    device const uint8_t* idx_k_blk [[buffer(1)]],
    device const int32_t* pos_dev [[buffer(2)]],
    device int32_t* sel_counts [[buffer(3)]],
    device int32_t* sel_blocks [[buffer(4)]],
    device float* scores_buf [[buffer(5)]],
    constant int32_t& pos_start [[buffer(6)]],
    constant uint32_t& use_pos_dev [[buffer(7)]],
    constant int32_t& budget [[buffer(8)]],
    constant int32_t& max_keep [[buffer(9)]],
    constant int32_t& max_blocks_per_row [[buffer(10)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t pos_base = (use_pos_dev != 0u) ? pos_dev[0] : pos_start;
    int32_t pos = pos_base + int32_t(r);
    int32_t seq_len = pos + 1;
    if (pos < 0 || seq_len <= budget) {
        if (tid == 0u) sel_counts[r] = 0;
        return;
    }

    int32_t local_start = ((pos + 1 - (budget / 2)) & ~3);
    int32_t n_blocks = local_start >> 2;
    int32_t keep_blocks = min((budget / 2) >> 2, max_keep);
    if (n_blocks <= 0 || keep_blocks <= 0) {
        if (tid == 0u) sel_counts[r] = 0;
        return;
    }

    uint warp = tid >> 5;
    uint lane = tid & 31u;

    threadgroup float s_idx_q[4][128];
    threadgroup atomic_int s_hist[64];
    threadgroup float s_wmin[8];
    threadgroup float s_wmax[8];

    if (tid < 128u) {
        for (int ih = 0; ih < 4; ++ih) {
            s_idx_q[ih][tid] = idx_q[(ulong(r) * 4ul + ulong(ih)) * 128ul + tid];
        }
    }
    if (tid < 64u) atomic_store_explicit(&s_hist[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool cache_scores = (n_blocks <= max_blocks_per_row);
    device float* row_scores = scores_buf + ulong(r) * ulong(max_blocks_per_row);

    // Pass 1: 8 warps score 8 blocks in parallel (1 single read of idx_k_blk!)
    float w_min = INFINITY;
    float w_max = -INFINITY;
    for (int32_t b = int32_t(warp); b < n_blocks; b += 8) {
        float sc = qsa_score_block_warp(idx_k_blk, b, s_idx_q, lane);
        if (lane == 0u) {
            if (cache_scores) row_scores[b] = sc;
            w_min = fmin(w_min, sc);
            w_max = fmax(w_max, sc);
        }
    }
    if (lane == 0u) {
        s_wmin[warp] = w_min;
        s_wmax[warp] = w_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float s_bmin;
    threadgroup float s_bmax;
    if (tid == 0u) {
        float mn = INFINITY, mx = -INFINITY;
        for (int w = 0; w < 8; ++w) {
            mn = fmin(mn, s_wmin[w]);
            mx = fmax(mx, s_wmax[w]);
        }
        s_bmin = mn;
        s_bmax = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float b_min = s_bmin;
    float b_max = s_bmax;
    float inv_span = (b_max > b_min + 1e-6f) ? (63.0f / (b_max - b_min)) : 0.0f;

    // Pass 2: Histogram (from L2-cached row_scores when available!)
    if (cache_scores) {
        for (int32_t b = int32_t(tid); b < n_blocks; b += 256) {
            int32_t bin = clamp(int32_t((row_scores[b] - b_min) * inv_span), 0, 63);
            atomic_fetch_add_explicit(&s_hist[bin], 1, memory_order_relaxed);
        }
    } else {
        for (int32_t b = int32_t(warp); b < n_blocks; b += 8) {
            float sc = qsa_score_block_warp(idx_k_blk, b, s_idx_q, lane);
            if (lane == 0u) {
                int32_t bin = clamp(int32_t((sc - b_min) * inv_span), 0, 63);
                atomic_fetch_add_explicit(&s_hist[bin], 1, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup int32_t s_cut_bin;
    threadgroup int32_t s_tie_budget;
    if (tid == 0u) {
        int32_t acc = 0;
        int32_t cut_bin = 0;
        for (int32_t bin = 63; bin >= 0; --bin) {
            int32_t hc = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
            if (acc + hc >= keep_blocks) {
                cut_bin = bin;
                break;
            }
            acc += hc;
        }
        s_cut_bin = cut_bin;
        s_tie_budget = max(0, keep_blocks - acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int32_t cut_bin = s_cut_bin;
    int32_t tie_budget = s_tie_budget;

    device int32_t* dst_sel = sel_blocks + ulong(r) * ulong(max_keep);

    // Pass 3: Collect selected block indices in exact ascending order
    if (cache_scores) {
        threadgroup uint8_t s_cls[256];
        int32_t kept = 0;
        int32_t ties_taken = 0;
        threadgroup int32_t s_kept_next;
        threadgroup int32_t s_ties_next;
        for (int32_t b0 = 0; b0 < n_blocks && kept < keep_blocks; b0 += 256) {
            int32_t b = b0 + int32_t(tid);
            uint8_t cls = 0u;
            if (b < n_blocks) {
                int32_t bin = clamp(int32_t((row_scores[b] - b_min) * inv_span), 0, 63);
                if (bin > cut_bin) cls = 2u;
                else if (bin == cut_bin) cls = 1u;
            }
            s_cls[tid] = cls;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                int32_t cnt = min(256, n_blocks - b0);
                int32_t k_cur = kept;
                int32_t t_cur = ties_taken;
                for (int32_t i = 0; i < cnt && k_cur < keep_blocks; ++i) {
                    uint8_t c = s_cls[i];
                    if (c == 2u) {
                        dst_sel[k_cur++] = b0 + i;
                    } else if (c == 1u && t_cur < tie_budget) {
                        ++t_cur;
                        dst_sel[k_cur++] = b0 + i;
                    }
                }
                s_kept_next = k_cur;
                s_ties_next = t_cur;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            kept = s_kept_next;
            ties_taken = s_ties_next;
        }
        if (tid == 0u) sel_counts[r] = kept;
    } else {
        threadgroup float s_blk_sc[8];
        int32_t kept = 0;
        int32_t ties_taken = 0;
        for (int32_t b0 = 0; b0 < n_blocks && kept < keep_blocks; b0 += 8) {
            int32_t b_mine = b0 + int32_t(warp);
            float sc_mine = (b_mine < n_blocks) ? qsa_score_block_warp(idx_k_blk, b_mine, s_idx_q, lane) : -INFINITY;
            if (lane == 0u) s_blk_sc[warp] = sc_mine;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int32_t cnt = min(8, n_blocks - b0);
            for (int32_t w = 0; w < cnt && kept < keep_blocks; ++w) {
                int32_t bin = clamp(int32_t((s_blk_sc[w] - b_min) * inv_span), 0, 63);
                bool take = (bin > cut_bin) || (bin == cut_bin && ties_taken < tie_budget);
                if (bin == cut_bin && take) ++ties_taken;
                if (take) {
                    if (tid == 0u) dst_sel[kept] = b0 + w;
                    ++kept;
                }
            }
        }
        if (tid == 0u) sel_counts[r] = kept;
    }
}

// Stage 2a: Split-KV Partial Attention over Dense OR Selected-Sparse + Local Window
// Grid: (rows * n_head, split_k, 1), TG: 256
kernel void qwen4_qsa_splitk_part_kernel(
    device const float* q [[buffer(0)]],
    device const uint8_t* k_cache [[buffer(1)]],
    device const uint8_t* v_cache [[buffer(2)]],
    device const int32_t* pos_dev [[buffer(3)]],
    device const int32_t* sel_counts [[buffer(4)]],
    device const int32_t* sel_blocks [[buffer(5)]],
    device float* part_m [[buffer(6)]],
    device float* part_l [[buffer(7)]],
    device float* part_o [[buffer(8)]],
    constant int32_t& pos_start [[buffer(9)]],
    constant uint32_t& use_pos_dev [[buffer(10)]],
    constant int32_t& n_head [[buffer(11)]],
    constant int32_t& n_head_kv [[buffer(12)]],
    constant int32_t& head_dim [[buffer(13)]],
    constant int32_t& budget [[buffer(14)]],
    constant int32_t& max_keep [[buffer(15)]],
    constant int32_t& split_k [[buffer(16)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    int32_t rh = int32_t(tgp.x);
    int32_t sp = int32_t(tgp.y);
    int32_t pos_base = (use_pos_dev != 0u) ? pos_dev[0] : pos_start;
    int32_t r = rh / n_head;
    int32_t h = rh % n_head;
    int32_t hk = h / (n_head / n_head_kv);
    int32_t pos = pos_base + r;
    int32_t seq_len = pos + 1;

    ulong slot_idx = ulong(rh) * ulong(split_k) + ulong(sp);
    if (pos < 0) {
        if (d == 0u) { part_m[slot_idx] = -INFINITY; part_l[slot_idx] = 0.0f; }
        part_o[slot_idx * ulong(head_dim) + d] = 0.0f;
        return;
    }

    float scale = rsqrt(float(head_dim));
    ulong q_base = (ulong(r) * ulong(n_head) + ulong(h)) * ulong(head_dim);
    float qd = q[q_base + d] * scale;
    uint lane = d & 31u;
    uint warp = d >> 5;

    threadgroup float s_red4[4][8];
    threadgroup float s_sc4[4];
    float m_run = -INFINITY;
    float l_run = 0.0f;
    float o_run = 0.0f;

    if (seq_len <= budget) {
        int32_t chunk = (seq_len + split_k - 1) / split_k;
        int32_t t_lo = sp * chunk;
        int32_t t_hi = min(seq_len, t_lo + chunk);
        int32_t t = t_lo;
        for (; t + 3 < t_hi; t += 4) {
            qsa_attend_4tokens(qd, k_cache, v_cache, t, n_head_kv, hk, head_dim, d, lane, warp,
                               s_red4, s_sc4, m_run, l_run, o_run);
        }
        for (; t < t_hi; ++t) {
            ulong kv_base = (ulong(t) * ulong(n_head_kv) + ulong(hk)) * ulong(head_dim);
            float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
            float dot = simd_sum(qd * kd);
            if (lane == 0u) s_red4[0][warp] = dot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                float tot = simd_sum((lane < 8u) ? s_red4[0][lane] : 0.0f);
                if (lane == 0u) s_sc4[0] = tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float score = s_sc4[0];
            float m_new = fmax(m_run, score);
            float alpha = exp(m_run - m_new);
            float p = exp(score - m_new);
            float vd = fp8_e4m3_to_f32(v_cache[kv_base + d]);
            o_run = o_run * alpha + p * vd;
            l_run = l_run * alpha + p;
            m_run = m_new;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        int32_t kept = sel_counts[r];
        device const int32_t* row_sel = sel_blocks + ulong(r) * ulong(max_keep);
        int32_t b_chunk = (kept + split_k - 1) / split_k;
        int32_t sb_lo = sp * b_chunk;
        int32_t sb_hi = min(kept, sb_lo + b_chunk);
        for (int32_t bi = sb_lo; bi < sb_hi; ++bi) {
            int32_t t0 = row_sel[bi] << 2;
            qsa_attend_4tokens(qd, k_cache, v_cache, t0, n_head_kv, hk, head_dim, d, lane, warp,
                               s_red4, s_sc4, m_run, l_run, o_run);
        }

        int32_t local_start = ((pos + 1 - (budget / 2)) & ~3);
        int32_t local_len = (pos + 1) - local_start;
        int32_t l_chunk = (local_len + split_k - 1) / split_k;
        int32_t lt_lo = local_start + sp * l_chunk;
        int32_t lt_hi = min(pos + 1, lt_lo + l_chunk);
        int32_t t = lt_lo;
        for (; t + 3 < lt_hi; t += 4) {
            qsa_attend_4tokens(qd, k_cache, v_cache, t, n_head_kv, hk, head_dim, d, lane, warp,
                               s_red4, s_sc4, m_run, l_run, o_run);
        }
        for (; t < lt_hi; ++t) {
            ulong kv_base = (ulong(t) * ulong(n_head_kv) + ulong(hk)) * ulong(head_dim);
            float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
            float dot = simd_sum(qd * kd);
            if (lane == 0u) s_red4[0][warp] = dot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                float tot = simd_sum((lane < 8u) ? s_red4[0][lane] : 0.0f);
                if (lane == 0u) s_sc4[0] = tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float score = s_sc4[0];
            float m_new = fmax(m_run, score);
            float alpha = exp(m_run - m_new);
            float p = exp(score - m_new);
            float vd = fp8_e4m3_to_f32(v_cache[kv_base + d]);
            o_run = o_run * alpha + p * vd;
            l_run = l_run * alpha + p;
            m_run = m_new;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (d == 0u) {
        part_m[slot_idx] = m_run;
        part_l[slot_idx] = l_run;
    }
    part_o[slot_idx * ulong(head_dim) + d] = o_run;
}

// Stage 2b: Reduce Split-KV partials + apply sigmoid gate -> out_f32 or out_q8
// Grid: (rows * n_head, 1, 1), TG: 256
kernel void qwen4_qsa_splitk_reduce_kernel(
    device const float* gate [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device const float* part_o [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    device SmemQ8_1* out_q8 [[buffer(5)]],
    constant int32_t& n_head [[buffer(6)]],
    constant int32_t& head_dim [[buffer(7)]],
    constant int32_t& split_k [[buffer(8)]],
    constant uint32_t& write_q8 [[buffer(9)]],
    uint rh [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    ulong base_slot = ulong(rh) * ulong(split_k);
    float m_g = -INFINITY;
    for (int32_t sp = 0; sp < split_k; ++sp) {
        if (part_l[base_slot + ulong(sp)] > 0.0f) {
            m_g = fmax(m_g, part_m[base_slot + ulong(sp)]);
        }
    }
    float l_g = 0.0f;
    float o_g = 0.0f;
    for (int32_t sp = 0; sp < split_k; ++sp) {
        float ls = part_l[base_slot + ulong(sp)];
        if (ls > 0.0f) {
            float w = exp(part_m[base_slot + ulong(sp)] - m_g);
            l_g += w * ls;
            o_g = fma(w, part_o[(base_slot + ulong(sp)) * ulong(head_dim) + d], o_g);
        }
    }
    float attn_v = (l_g > 0.0f) ? (o_g / l_g) : 0.0f;
    ulong q_base = ulong(rh) * ulong(head_dim);
    float out_val = attn_v * sigmoid_exact(gate[q_base + d]);

    if (write_q8 == 0u) {
        out_f32[q_base + d] = out_val;
    } else {
        uint lane = d & 31u;
        uint warp = d >> 5;
        float amax = simd_max(fabs(out_val));
        float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        int32_t qi = clamp(int32_t(rint(out_val * inv_s)), -127, 127);
        int32_t blocks_per_head = head_dim >> 5;
        device SmemQ8_1* dst = out_q8 + ulong(rh) * ulong(blocks_per_head) + ulong(warp);
        dst->qs[lane] = int8_t(qi);
        if (lane == 0u) dst->d = sc;
    }
}
