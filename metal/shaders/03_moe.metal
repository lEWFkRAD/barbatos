// ============================================================================
// MoE Routing (Sigmoid + Softmax) & NVFP4 / Q8_0 Expert Forward (moe_overlay.cu)
// ============================================================================

inline float fp4_subblock_dot_f32(
    uint32_t w0, uint32_t w1,
    device const float* xp
) {
    float s = 0.0f;
    uint32_t words[2] = {w0, w1};
    for (int wi = 0; wi < 2; ++wi) {
        uint32_t w = words[wi];
        int base = wi * 4;
        for (int bi = 0; bi < 4; ++bi) {
            uint8_t byte = uint8_t((w >> (bi * 8)) & 0xFFu);
            float lo = kFp4E2M1[byte & 0x0Fu];
            float hi = kFp4E2M1[(byte >> 4) & 0x0Fu];
            s = fma(lo, xp[base + bi], fma(hi, xp[8 + base + bi], s));
        }
    }
    return s;
}

inline void simd_dot_nvfp4_gate_up(
    device const uint8_t* gate_row,
    device const uint8_t* up_row,
    device const float* x,
    int32_t in_dim,
    uint lane,
    thread float& out_g,
    thread float& out_u
) {
    int32_t n_blocks = in_dim >> 6;
    int32_t blk_off = int32_t(lane >> 2); // 0..7
    int32_t s = int32_t(lane & 3u);       // sub-block 0..3

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int32_t b0 = 0; b0 < n_blocks; b0 += 8) {
        int32_t b = b0 + blk_off;
        if (b < n_blocks) {
            device const float* xp = x + (b << 6) + (s << 4);

            device const uint8_t* gblk = gate_row + ulong(b) * 36ul;
            float dg = ue4m3_to_f32(gblk[s]);
            device const uint32_t* gqp = reinterpret_cast<device const uint32_t*>(gblk + 4 + s * 8);
            acc_g = fma(dg, fp4_subblock_dot_f32(gqp[0], gqp[1], xp), acc_g);

            device const uint8_t* ublk = up_row + ulong(b) * 36ul;
            float du = ue4m3_to_f32(ublk[s]);
            device const uint32_t* uqp = reinterpret_cast<device const uint32_t*>(ublk + 4 + s * 8);
            acc_u = fma(du, fp4_subblock_dot_f32(uqp[0], uqp[1], xp), acc_u);
        }
    }
    out_g = simd_sum(acc_g);
    out_u = simd_sum(acc_u);
}

inline float simd_dot_nvfp4_single(
    device const uint8_t* row_ptr,
    device const float* x,
    int32_t in_dim,
    uint lane
) {
    int32_t n_blocks = in_dim >> 6;
    int32_t blk_off = int32_t(lane >> 2);
    int32_t s = int32_t(lane & 3u);

    float acc = 0.0f;
    for (int32_t b0 = 0; b0 < n_blocks; b0 += 8) {
        int32_t b = b0 + blk_off;
        if (b < n_blocks) {
            device const float* xp = x + (b << 6) + (s << 4);
            device const uint8_t* blk = row_ptr + ulong(b) * 36ul;
            float d = ue4m3_to_f32(blk[s]);
            device const uint32_t* qp = reinterpret_cast<device const uint32_t*>(blk + 4 + s * 8);
            acc = fma(d, fp4_subblock_dot_f32(qp[0], qp[1], xp), acc);
        }
    }
    return simd_sum(acc);
}

inline float simd_dot_q8_0_aos_f32(
    device const uint8_t* row_ptr,
    device const float* x,
    int32_t in_dim,
    uint lane
) {
    int32_t n_blocks = in_dim >> 5;
    float acc = 0.0f;
    for (int32_t b = 0; b < n_blocks; ++b) {
        device const uint8_t* blk = row_ptr + ulong(b) * 34ul;
        uint16_t d_bits = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
        float dw = f16_to_f32(d_bits);
        int8_t q = int8_t(blk[2 + lane]);
        acc = fma(dw * float(q), x[(b << 5) + int32_t(lane)], acc);
    }
    return simd_sum(acc);
}

kernel void moe_route_sigmoid_kernel(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device int32_t* out_ids [[buffer(2)]],
    device float* out_weights [[buffer(3)]],
    constant int32_t& n_expert [[buffer(4)]],
    constant int32_t& k [[buffer(5)]],
    constant float& weight_scale [[buffer(6)]],
    constant uint32_t& has_bias [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    float score[16];
    float biased[16];
    int n_local = 0;
    for (int32_t e = int32_t(lane); e < n_expert; e += 32) {
        float p = 1.0f / (1.0f + exp(-logits[ulong(r) * ulong(n_expert) + ulong(e)]));
        score[n_local] = p;
        biased[n_local] = p + ((has_bias != 0u) ? bias[e] : 0.0f);
        ++n_local;
    }

    int32_t ids[16];
    float ws[16];
    float wsum = 0.0f;
    for (int32_t j = 0; j < k; ++j) {
        float best_val = -INFINITY;
        int32_t best_idx = 0x7fffffff;
        float best_sc = 0.0f;
        int best_slot = -1;
        for (int i = 0; i < n_local; ++i) {
            if (biased[i] > best_val) {
                best_val = biased[i];
                best_idx = int32_t(lane) + i * 32;
                best_sc = score[i];
                best_slot = i;
            }
        }
        float cur_val = best_val;
        int32_t cur_idx = best_idx;
        float cur_sc = best_sc;
        for (ushort m = 16; m > 0; m >>= 1) {
            float ov = simd_shuffle_xor(cur_val, m);
            int32_t oi = simd_shuffle_xor(cur_idx, m);
            float os = simd_shuffle_xor(cur_sc, m);
            if (ov > cur_val || (ov == cur_val && oi < cur_idx)) {
                cur_val = ov;
                cur_idx = oi;
                cur_sc = os;
            }
        }
        if (best_idx == cur_idx && best_slot >= 0) {
            biased[best_slot] = -INFINITY;
        }
        if (lane == 0u) {
            ids[j] = (cur_idx >= 0 && cur_idx < n_expert) ? cur_idx : 0;
            ws[j] = cur_sc;
            wsum += cur_sc;
        }
    }
    if (lane == 0u) {
        float norm = (wsum > 1e-12f) ? (weight_scale / wsum) : 0.0f;
        for (int32_t j = 0; j < k; ++j) {
            out_ids[ulong(r) * ulong(k) + ulong(j)] = ids[j];
            out_weights[ulong(r) * ulong(k) + ulong(j)] = ws[j] * norm;
        }
    }
}

kernel void moe_route_softmax_kernel(
    device const float* logits [[buffer(0)]],
    device int32_t* out_ids [[buffer(1)]],
    device float* out_weights [[buffer(2)]],
    constant int32_t& n_expert [[buffer(3)]],
    constant int32_t& k [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    float vals[16];
    int n_local = 0;
    float lmax = -INFINITY;
    for (int32_t e = int32_t(lane); e < n_expert; e += 32) {
        float v = logits[ulong(r) * ulong(n_expert) + ulong(e)];
        vals[n_local++] = v;
        lmax = fmax(lmax, v);
    }
    float gmax = simd_max(lmax);

    float lsum = 0.0f;
    for (int i = 0; i < n_local; ++i) {
        float ex = exp(vals[i] - gmax);
        vals[i] = ex;
        lsum += ex;
    }
    float inv_z = 1.0f / fmax(simd_sum(lsum), 1e-20f);
    for (int i = 0; i < n_local; ++i) {
        vals[i] *= inv_z;
    }

    int32_t ids[16];
    float ws[16];
    float wsum = 0.0f;
    for (int32_t j = 0; j < k; ++j) {
        float best_val = -INFINITY;
        int32_t best_idx = 0x7fffffff;
        int best_slot = -1;
        for (int i = 0; i < n_local; ++i) {
            if (vals[i] > best_val) {
                best_val = vals[i];
                best_idx = int32_t(lane) + i * 32;
                best_slot = i;
            }
        }
        float cur_val = best_val;
        int32_t cur_idx = best_idx;
        simd_argmax_reduce(cur_val, cur_idx);
        if (best_idx == cur_idx && best_slot >= 0) {
            vals[best_slot] = -INFINITY;
        }
        if (lane == 0u) {
            ids[j] = (cur_idx >= 0 && cur_idx < n_expert) ? cur_idx : 0;
            ws[j] = cur_val;
            wsum += cur_val;
        }
    }
    if (lane == 0u) {
        float inv = (wsum > 1e-20f) ? (1.0f / wsum) : 0.0f;
        for (int32_t j = 0; j < k; ++j) {
            out_ids[ulong(r) * ulong(k) + ulong(j)] = ids[j];
            out_weights[ulong(r) * ulong(k) + ulong(j)] = ws[j] * inv;
        }
    }
}

kernel void moe_route_softmax_zero_1row_kernel(
    device const float* logits [[buffer(0)]],
    device int32_t* out_ids [[buffer(1)]],
    device float* out_weights [[buffer(2)]],
    device float* out_zero [[buffer(3)]],
    constant int32_t& zero_elems [[buffer(4)]],
    constant int32_t& n_expert [[buffer(5)]],
    constant int32_t& k [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    if (warp > 0u) {
        int32_t z_tid = int32_t(tid - 32u);
        for (int32_t i = z_tid; i < zero_elems; i += 224) {
            out_zero[i] = 0.0f;
        }
        return;
    }

    float vals[16];
    int n_local = 0;
    float lmax = -INFINITY;
    for (int32_t e = int32_t(lane); e < n_expert; e += 32) {
        float v = logits[e];
        vals[n_local++] = v;
        lmax = fmax(lmax, v);
    }
    float gmax = simd_max(lmax);

    float lsum = 0.0f;
    for (int i = 0; i < n_local; ++i) {
        float ex = exp(vals[i] - gmax);
        vals[i] = ex;
        lsum += ex;
    }
    float inv_z = 1.0f / fmax(simd_sum(lsum), 1e-20f);
    for (int i = 0; i < n_local; ++i) vals[i] *= inv_z;

    int32_t ids[16];
    float ws[16];
    float wsum = 0.0f;
    for (int32_t j = 0; j < k; ++j) {
        float best_val = -INFINITY;
        int32_t best_idx = 0x7fffffff;
        int best_slot = -1;
        for (int i = 0; i < n_local; ++i) {
            if (vals[i] > best_val) {
                best_val = vals[i];
                best_idx = int32_t(lane) + i * 32;
                best_slot = i;
            }
        }
        float cur_val = best_val;
        int32_t cur_idx = best_idx;
        simd_argmax_reduce(cur_val, cur_idx);
        if (best_idx == cur_idx && best_slot >= 0) {
            vals[best_slot] = -INFINITY;
        }
        if (lane == 0u) {
            ids[j] = (cur_idx >= 0 && cur_idx < n_expert) ? cur_idx : 0;
            ws[j] = cur_val;
            wsum += cur_val;
        }
    }
    if (lane == 0u) {
        float inv = (wsum > 1e-20f) ? (1.0f / wsum) : 0.0f;
        for (int32_t j = 0; j < k; ++j) {
            out_ids[j] = ids[j];
            out_weights[j] = ws[j] * inv;
        }
    }
}

// NVFP4 Stage 1: Gate + Up + Softcapped SwiGLU
// Grid: ((n_ff + 3)/4, rows * k, 1), TG: 128
kernel void moe_gate_up_swiglu_nvfp4_kernel(
    device const float* x_f32 [[buffer(0)]],
    device const int32_t* expert_ids [[buffer(1)]],
    constant uint64_t* expert_gpu_addrs [[buffer(2)]],
    device float* h_out [[buffer(3)]],
    constant int32_t& n_embd [[buffer(4)]],
    constant int32_t& n_ff [[buffer(5)]],
    constant int32_t& k [[buffer(6)]],
    constant float& gate_softcap [[buffer(7)]],
    constant float& up_softcap [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t pair = int32_t(tgp.y);
    int32_t j = int32_t(tgp.x * 4u + warp);
    if (j >= n_ff) return;

    int32_t row = pair / k;
    device const float* x = x_f32 + ulong(row) * ulong(n_embd);
    int32_t exp_id = expert_ids[pair];
    device const uint8_t* blob = reinterpret_cast<device const uint8_t*>(expert_gpu_addrs[exp_id]);

    ulong row_bytes = ulong(n_embd >> 6) * 36ul;
    ulong gu_bytes = ulong(n_ff) * row_bytes;
    ulong d_row_bytes = ulong(n_ff >> 6) * 36ul;
    ulong tail_off = 2ul * gu_bytes + ulong(n_embd) * d_row_bytes;
    device const float* tail = reinterpret_cast<device const float*>(blob + tail_off);

    float g_raw = 0.0f, u_raw = 0.0f;
    simd_dot_nvfp4_gate_up(
        blob + ulong(j) * row_bytes,
        blob + gu_bytes + ulong(j) * row_bytes,
        x, n_embd, lane, g_raw, u_raw
    );
    if (lane == 0u) {
        float g_val = g_raw * tail[0];
        float u_val = u_raw * tail[1];
        float sig = 1.0f / (1.0f + exp(-g_val));
        float g_act = (gate_softcap > 0.0f) ? (gate_softcap * tanh(g_val / gate_softcap) * sig) : (g_val * sig);
        float u_act = (up_softcap > 0.0f) ? (up_softcap * tanh(u_val / up_softcap)) : u_val;
        h_out[ulong(pair) * ulong(n_ff) + ulong(j)] = g_act * u_act;
    }
}

// NVFP4 Stage 2: Deterministic Down-proj weighted sum across k experts (no atomics needed!)
// Grid: ((n_embd + 3)/4, rows, 1), TG: 128
kernel void moe_down_sum_nvfp4_kernel(
    device const float* h_in [[buffer(0)]],
    device const int32_t* expert_ids [[buffer(1)]],
    device const float* expert_weights [[buffer(2)]],
    constant uint64_t* expert_gpu_addrs [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant int32_t& n_embd [[buffer(5)]],
    constant int32_t& n_ff [[buffer(6)]],
    constant int32_t& k [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t row = int32_t(tgp.y);
    int32_t c = int32_t(tgp.x * 4u + warp);
    if (c >= n_embd) return;

    ulong gu_row_bytes = ulong(n_embd >> 6) * 36ul;
    ulong d_row_bytes = ulong(n_ff >> 6) * 36ul;
    ulong down_off = 2ul * ulong(n_ff) * gu_row_bytes;
    ulong tail_off = down_off + ulong(n_embd) * d_row_bytes;

    float total = 0.0f;
    for (int32_t s = 0; s < k; ++s) {
        int32_t pair = row * k + s;
        int32_t exp_id = expert_ids[pair];
        float w = expert_weights[pair];
        device const uint8_t* blob = reinterpret_cast<device const uint8_t*>(expert_gpu_addrs[exp_id]);
        device const float* tail = reinterpret_cast<device const float*>(blob + tail_off);
        device const float* h_row = h_in + ulong(pair) * ulong(n_ff);
        float d_raw = simd_dot_nvfp4_single(blob + down_off + ulong(c) * d_row_bytes, h_row, n_ff, lane);
        total = fma(w * tail[2], d_raw, total);
    }
    if (lane == 0u) {
        out_f32[ulong(row) * ulong(n_embd) + ulong(c)] = total;
    }
}

// Q8_0 Stage 1: Gate + Up + Softcapped SwiGLU (L36..39 Q8_0 coda experts)
// Grid: ((n_ff + 3)/4, rows * k, 1), TG: 128
kernel void moe_gate_up_swiglu_q8_0_kernel(
    device const float* x_f32 [[buffer(0)]],
    device const int32_t* expert_ids [[buffer(1)]],
    constant uint64_t* expert_gpu_addrs [[buffer(2)]],
    device float* h_out [[buffer(3)]],
    constant int32_t& n_embd [[buffer(4)]],
    constant int32_t& n_ff [[buffer(5)]],
    constant int32_t& k [[buffer(6)]],
    constant float& gate_softcap [[buffer(7)]],
    constant float& up_softcap [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t pair = int32_t(tgp.y);
    int32_t j = int32_t(tgp.x * 4u + warp);
    if (j >= n_ff) return;

    int32_t row = pair / k;
    device const float* x = x_f32 + ulong(row) * ulong(n_embd);
    int32_t exp_id = expert_ids[pair];
    device const uint8_t* blob = reinterpret_cast<device const uint8_t*>(expert_gpu_addrs[exp_id]);

    ulong row_bytes = ulong(n_embd >> 5) * 34ul;
    ulong gu_bytes = ulong(n_ff) * row_bytes;
    float g_val = simd_dot_q8_0_aos_f32(blob + ulong(j) * row_bytes, x, n_embd, lane);
    float u_val = simd_dot_q8_0_aos_f32(blob + gu_bytes + ulong(j) * row_bytes, x, n_embd, lane);
    if (lane == 0u) {
        float sig = 1.0f / (1.0f + exp(-g_val));
        float g_act = (gate_softcap > 0.0f) ? (gate_softcap * tanh(g_val / gate_softcap) * sig) : (g_val * sig);
        float u_act = (up_softcap > 0.0f) ? (up_softcap * tanh(u_val / up_softcap)) : u_val;
        h_out[ulong(pair) * ulong(n_ff) + ulong(j)] = g_act * u_act;
    }
}

// Q8_0 Stage 2: Deterministic Down-proj weighted sum across k experts
// Grid: ((n_embd + 3)/4, rows, 1), TG: 128
kernel void moe_down_sum_q8_0_kernel(
    device const float* h_in [[buffer(0)]],
    device const int32_t* expert_ids [[buffer(1)]],
    device const float* expert_weights [[buffer(2)]],
    constant uint64_t* expert_gpu_addrs [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant int32_t& n_embd [[buffer(5)]],
    constant int32_t& n_ff [[buffer(6)]],
    constant int32_t& k [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t row = int32_t(tgp.y);
    int32_t c = int32_t(tgp.x * 4u + warp);
    if (c >= n_embd) return;

    ulong gu_row_bytes = ulong(n_embd >> 5) * 34ul;
    ulong d_row_bytes = ulong(n_ff >> 5) * 34ul;
    ulong down_off = 2ul * ulong(n_ff) * gu_row_bytes;

    float total = 0.0f;
    for (int32_t s = 0; s < k; ++s) {
        int32_t pair = row * k + s;
        int32_t exp_id = expert_ids[pair];
        float w = expert_weights[pair];
        device const uint8_t* blob = reinterpret_cast<device const uint8_t*>(expert_gpu_addrs[exp_id]);
        device const float* h_row = h_in + ulong(pair) * ulong(n_ff);
        float d_val = simd_dot_q8_0_aos_f32(blob + down_off + ulong(c) * d_row_bytes, h_row, n_ff, lane);
        total = fma(w, d_val, total);
    }
    if (lane == 0u) {
        out_f32[ulong(row) * ulong(n_embd) + ulong(c)] = total;
    }
}
