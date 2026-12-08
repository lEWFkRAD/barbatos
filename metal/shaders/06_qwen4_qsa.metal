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
        threadgroup float s_red[8];
        threadgroup float s_score;
        float m_run = -INFINITY;
        float l_run = 0.0f;
        float o_run = 0.0f;

        if (seq_len <= budget) {
            for (int32_t t = 0; t <= pos; ++t) {
                ulong kv_base = (ulong(t) * ulong(n_head_kv) + ulong(hk)) * ulong(head_dim);
                float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
                float dot = simd_sum(qd * kd);
                if (lane == 0u) s_red[warp] = dot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp == 0u) {
                    float tot = (lane < 8u) ? s_red[lane] : 0.0f;
                    tot = simd_sum(tot);
                    if (lane == 0u) s_score = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float score = s_score;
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
            threadgroup int32_t s_hist[64];
            if (d < 128u) {
                for (int ih = 0; ih < 4; ++ih) {
                    s_idx_q[ih][d] = idx_q[(ulong(r) * 4ul + ulong(ih)) * 128ul + d];
                }
            }
            if (d < 64u) s_hist[d] = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float min_sc = INFINITY;
            float max_sc = -INFINITY;
            for (int32_t b = 0; b < n_blocks; ++b) {
                float kb = (d < 128u) ? fp8_e4m3_to_f32(idx_k_blk[ulong(b) * 128ul + d]) : 0.0f;
                float sc_block = 0.0f;
                for (int ih = 0; ih < 4; ++ih) {
                    float prod = (d < 128u) ? (s_idx_q[ih][d] * kb) : 0.0f;
                    float dot = simd_sum(prod);
                    if (lane == 0u) s_red[warp] = dot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (warp == 0u) {
                        float tot = (lane < 4u) ? s_red[lane] : 0.0f;
                        tot = simd_sum(tot);
                        if (lane == 0u) s_score = fmax(tot, 0.0f);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    sc_block += s_score;
                }
                if (d == 0u) {
                    min_sc = fmin(min_sc, sc_block);
                    max_sc = fmax(max_sc, sc_block);
                }
            }
            threadgroup float s_bmin;
            threadgroup float s_bmax;
            if (d == 0u) {
                s_bmin = (n_blocks > 0) ? min_sc : 0.0f;
                s_bmax = (n_blocks > 0) ? max_sc : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float b_min = s_bmin;
            float b_max = s_bmax;
            float inv_span = (b_max > b_min + 1e-6f) ? (63.0f / (b_max - b_min)) : 0.0f;

            for (int32_t b = 0; b < n_blocks; ++b) {
                float kb = (d < 128u) ? fp8_e4m3_to_f32(idx_k_blk[ulong(b) * 128ul + d]) : 0.0f;
                float sc_block = 0.0f;
                for (int ih = 0; ih < 4; ++ih) {
                    float prod = (d < 128u) ? (s_idx_q[ih][d] * kb) : 0.0f;
                    float dot = simd_sum(prod);
                    if (lane == 0u) s_red[warp] = dot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (warp == 0u) {
                        float tot = (lane < 4u) ? s_red[lane] : 0.0f;
                        tot = simd_sum(tot);
                        if (lane == 0u) s_score = fmax(tot, 0.0f);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    sc_block += s_score;
                }
                if (d == 0u) {
                    int32_t bin = clamp(int32_t((sc_block - b_min) * inv_span), 0, 63);
                    s_hist[bin] += 1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup int32_t s_cut_bin;
            threadgroup int32_t s_tie_budget;
            if (d == 0u) {
                int32_t acc = 0;
                int32_t cut_bin = 0;
                for (int32_t bin = 63; bin >= 0; --bin) {
                    if (acc + s_hist[bin] >= keep_blocks) {
                        cut_bin = bin;
                        break;
                    }
                    acc += s_hist[bin];
                }
                s_cut_bin = cut_bin;
                s_tie_budget = max(0, keep_blocks - acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int32_t cut_bin = s_cut_bin;
            int32_t tie_budget = s_tie_budget;

            int32_t kept = 0;
            int32_t ties_taken = 0;
            for (int32_t b = 0; b < n_blocks && kept < keep_blocks; ++b) {
                float kb = (d < 128u) ? fp8_e4m3_to_f32(idx_k_blk[ulong(b) * 128ul + d]) : 0.0f;
                float sc_block = 0.0f;
                for (int ih = 0; ih < 4; ++ih) {
                    float prod = (d < 128u) ? (s_idx_q[ih][d] * kb) : 0.0f;
                    float dot = simd_sum(prod);
                    if (lane == 0u) s_red[warp] = dot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (warp == 0u) {
                        float tot = (lane < 4u) ? s_red[lane] : 0.0f;
                        tot = simd_sum(tot);
                        if (lane == 0u) s_score = fmax(tot, 0.0f);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    sc_block += s_score;
                }
                int32_t bin = clamp(int32_t((sc_block - b_min) * inv_span), 0, 63);
                bool take = false;
                if (bin > cut_bin) {
                    take = true;
                } else if (bin == cut_bin && ties_taken < tie_budget) {
                    take = true;
                    ++ties_taken;
                }
                if (take) {
                    ++kept;
                    for (int32_t u = 0; u < 4; ++u) {
                        int32_t t = (b << 2) + u;
                        ulong kv_base = (ulong(t) * ulong(n_head_kv) + ulong(hk)) * ulong(head_dim);
                        float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
                        float dot = simd_sum(qd * kd);
                        if (lane == 0u) s_red[warp] = dot;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (warp == 0u) {
                            float tot = (lane < 8u) ? s_red[lane] : 0.0f;
                            tot = simd_sum(tot);
                            if (lane == 0u) s_score = tot;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float score = s_score;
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
            }
            for (int32_t t = local_start; t <= pos; ++t) {
                ulong kv_base = (ulong(t) * ulong(n_head_kv) + ulong(hk)) * ulong(head_dim);
                float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
                float dot = simd_sum(qd * kd);
                if (lane == 0u) s_red[warp] = dot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp == 0u) {
                    float tot = (lane < 8u) ? s_red[lane] : 0.0f;
                    tot = simd_sum(tot);
                    if (lane == 0u) s_score = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float score = s_score;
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
        threadgroup float s_red[8];
        threadgroup float s_score;
        float m_run = -INFINITY;
        float l_run = 0.0f;
        float o_run = 0.0f;

        if (seq_len <= budget) {
            for (int32_t t = 0; t <= pos; ++t) {
                ulong kv_base = (ulong(t) * ulong(n_head_kv) + ulong(hk)) * 256ul;
                float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
                float dot = simd_sum(qd * kd);
                if (lane == 0u) s_red[warp] = dot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp == 0u) {
                    float tot = (lane < 8u) ? s_red[lane] : 0.0f;
                    tot = simd_sum(tot);
                    if (lane == 0u) s_score = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float score = s_score;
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
            threadgroup int32_t s_hist[64];
            if (d < 128u) {
                for (int ih = 0; ih < 4; ++ih) {
                    s_idx_q[ih][d] = idx_q[(ulong(b) * 4ul + ulong(ih)) * 128ul + d];
                }
            }
            if (d < 64u) s_hist[d] = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float min_sc = INFINITY, max_sc = -INFINITY;
            for (int32_t blk = 0; blk < n_blocks; ++blk) {
                float kb = (d < 128u) ? fp8_e4m3_to_f32(idx_k_blk[ulong(blk) * 128ul + d]) : 0.0f;
                float sc_block = 0.0f;
                for (int ih = 0; ih < 4; ++ih) {
                    float prod = (d < 128u) ? (s_idx_q[ih][d] * kb) : 0.0f;
                    float dot = simd_sum(prod);
                    if (lane == 0u) s_red[warp] = dot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (warp == 0u) {
                        float tot = (lane < 4u) ? s_red[lane] : 0.0f;
                        tot = simd_sum(tot);
                        if (lane == 0u) s_score = fmax(tot, 0.0f);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    sc_block += s_score;
                }
                if (d == 0u) {
                    min_sc = fmin(min_sc, sc_block);
                    max_sc = fmax(max_sc, sc_block);
                }
            }
            threadgroup float s_bmin;
            threadgroup float s_bmax;
            if (d == 0u) {
                s_bmin = (n_blocks > 0) ? min_sc : 0.0f;
                s_bmax = (n_blocks > 0) ? max_sc : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float b_min = s_bmin, b_max = s_bmax;
            float inv_span = (b_max > b_min + 1e-6f) ? (63.0f / (b_max - b_min)) : 0.0f;

            for (int32_t blk = 0; blk < n_blocks; ++blk) {
                float kb = (d < 128u) ? fp8_e4m3_to_f32(idx_k_blk[ulong(blk) * 128ul + d]) : 0.0f;
                float sc_block = 0.0f;
                for (int ih = 0; ih < 4; ++ih) {
                    float prod = (d < 128u) ? (s_idx_q[ih][d] * kb) : 0.0f;
                    float dot = simd_sum(prod);
                    if (lane == 0u) s_red[warp] = dot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (warp == 0u) {
                        float tot = (lane < 4u) ? s_red[lane] : 0.0f;
                        tot = simd_sum(tot);
                        if (lane == 0u) s_score = fmax(tot, 0.0f);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    sc_block += s_score;
                }
                if (d == 0u) {
                    int32_t bin = clamp(int32_t((sc_block - b_min) * inv_span), 0, 63);
                    s_hist[bin] += 1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup int32_t s_cut_bin, s_tie_budget;
            if (d == 0u) {
                int32_t acc = 0, cut_bin = 0;
                for (int32_t bin = 63; bin >= 0; --bin) {
                    if (acc + s_hist[bin] >= keep_blocks) { cut_bin = bin; break; }
                    acc += s_hist[bin];
                }
                s_cut_bin = cut_bin;
                s_tie_budget = max(0, keep_blocks - acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int32_t cut_bin = s_cut_bin, tie_budget = s_tie_budget;
            int32_t kept = 0, ties_taken = 0;
            for (int32_t blk = 0; blk < n_blocks && kept < keep_blocks; ++blk) {
                float kb = (d < 128u) ? fp8_e4m3_to_f32(idx_k_blk[ulong(blk) * 128ul + d]) : 0.0f;
                float sc_block = 0.0f;
                for (int ih = 0; ih < 4; ++ih) {
                    float prod = (d < 128u) ? (s_idx_q[ih][d] * kb) : 0.0f;
                    float dot = simd_sum(prod);
                    if (lane == 0u) s_red[warp] = dot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (warp == 0u) {
                        float tot = (lane < 4u) ? s_red[lane] : 0.0f;
                        tot = simd_sum(tot);
                        if (lane == 0u) s_score = fmax(tot, 0.0f);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    sc_block += s_score;
                }
                int32_t bin = clamp(int32_t((sc_block - b_min) * inv_span), 0, 63);
                bool take = (bin > cut_bin) || (bin == cut_bin && ties_taken < tie_budget);
                if (bin == cut_bin && take) ++ties_taken;
                if (take) {
                    ++kept;
                    for (int32_t u = 0; u < 4; ++u) {
                        int32_t t = (blk << 2) + u;
                        ulong kv_base = (ulong(t) * ulong(n_head_kv) + ulong(hk)) * 256ul;
                        float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
                        float dot = simd_sum(qd * kd);
                        if (lane == 0u) s_red[warp] = dot;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (warp == 0u) {
                            float tot = (lane < 8u) ? s_red[lane] : 0.0f;
                            tot = simd_sum(tot);
                            if (lane == 0u) s_score = tot;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float score = s_score;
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
            }
            for (int32_t t = local_start; t <= pos; ++t) {
                ulong kv_base = (ulong(t) * ulong(n_head_kv) + ulong(hk)) * 256ul;
                float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
                float dot = simd_sum(qd * kd);
                if (lane == 0u) s_red[warp] = dot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp == 0u) {
                    float tot = (lane < 8u) ? s_red[lane] : 0.0f;
                    tot = simd_sum(tot);
                    if (lane == 0u) s_score = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float score = s_score;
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
