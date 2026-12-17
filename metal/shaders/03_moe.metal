// ============================================================================
// MoE Routing (Sigmoid + Softmax) & NVFP4 / Q8_0 Expert Forward (moe_overlay.cu)
// ============================================================================

inline float fp4_subblock_dot_f32(
    uint32_t w0, uint32_t w1,
    device const float* xp
) {
    device const float4* xp4 = reinterpret_cast<device const float4*>(xp);
    float4 x0 = xp4[0];
    float4 x1 = xp4[1];
    float4 x2 = xp4[2];
    float4 x3 = xp4[3];
    float4 g0 = float4(
        kFp4E2M1[w0 & 0x0Fu],
        kFp4E2M1[(w0 >> 8) & 0x0Fu],
        kFp4E2M1[(w0 >> 16) & 0x0Fu],
        kFp4E2M1[(w0 >> 24) & 0x0Fu]
    );
    float4 g2 = float4(
        kFp4E2M1[(w0 >> 4) & 0x0Fu],
        kFp4E2M1[(w0 >> 12) & 0x0Fu],
        kFp4E2M1[(w0 >> 20) & 0x0Fu],
        kFp4E2M1[(w0 >> 28) & 0x0Fu]
    );
    float4 g1 = float4(
        kFp4E2M1[w1 & 0x0Fu],
        kFp4E2M1[(w1 >> 8) & 0x0Fu],
        kFp4E2M1[(w1 >> 16) & 0x0Fu],
        kFp4E2M1[(w1 >> 24) & 0x0Fu]
    );
    float4 g3 = float4(
        kFp4E2M1[(w1 >> 4) & 0x0Fu],
        kFp4E2M1[(w1 >> 12) & 0x0Fu],
        kFp4E2M1[(w1 >> 20) & 0x0Fu],
        kFp4E2M1[(w1 >> 28) & 0x0Fu]
    );
    return (dot(g0, x0) + dot(g1, x1)) + (dot(g2, x2) + dot(g3, x3));
}

inline float fp4_subblock_dot_half4(
    uint32_t w0, uint32_t w1,
    half4 x0, half4 x1, half4 x2, half4 x3
) {
    half4 g0 = half4(
        kFp4E2M1Half[w0 & 0x0Fu],
        kFp4E2M1Half[(w0 >> 8) & 0x0Fu],
        kFp4E2M1Half[(w0 >> 16) & 0x0Fu],
        kFp4E2M1Half[(w0 >> 24) & 0x0Fu]
    );
    half4 g2 = half4(
        kFp4E2M1Half[(w0 >> 4) & 0x0Fu],
        kFp4E2M1Half[(w0 >> 12) & 0x0Fu],
        kFp4E2M1Half[(w0 >> 20) & 0x0Fu],
        kFp4E2M1Half[(w0 >> 28) & 0x0Fu]
    );
    half4 g1 = half4(
        kFp4E2M1Half[w1 & 0x0Fu],
        kFp4E2M1Half[(w1 >> 8) & 0x0Fu],
        kFp4E2M1Half[(w1 >> 16) & 0x0Fu],
        kFp4E2M1Half[(w1 >> 24) & 0x0Fu]
    );
    half4 g3 = half4(
        kFp4E2M1Half[(w1 >> 4) & 0x0Fu],
        kFp4E2M1Half[(w1 >> 12) & 0x0Fu],
        kFp4E2M1Half[(w1 >> 20) & 0x0Fu],
        kFp4E2M1Half[(w1 >> 28) & 0x0Fu]
    );
    return float((dot(g0, x0) + dot(g1, x1)) + (dot(g2, x2) + dot(g3, x3)));
}

inline float fp4_subblock_dot_vec4(
    uint32_t w0, uint32_t w1,
    float4 x0, float4 x1, float4 x2, float4 x3
) {
    float4 g0 = float4(
        kFp4E2M1[w0 & 0x0Fu],
        kFp4E2M1[(w0 >> 8) & 0x0Fu],
        kFp4E2M1[(w0 >> 16) & 0x0Fu],
        kFp4E2M1[(w0 >> 24) & 0x0Fu]
    );
    float4 g2 = float4(
        kFp4E2M1[(w0 >> 4) & 0x0Fu],
        kFp4E2M1[(w0 >> 12) & 0x0Fu],
        kFp4E2M1[(w0 >> 20) & 0x0Fu],
        kFp4E2M1[(w0 >> 28) & 0x0Fu]
    );
    float4 g1 = float4(
        kFp4E2M1[w1 & 0x0Fu],
        kFp4E2M1[(w1 >> 8) & 0x0Fu],
        kFp4E2M1[(w1 >> 16) & 0x0Fu],
        kFp4E2M1[(w1 >> 24) & 0x0Fu]
    );
    float4 g3 = float4(
        kFp4E2M1[(w1 >> 4) & 0x0Fu],
        kFp4E2M1[(w1 >> 12) & 0x0Fu],
        kFp4E2M1[(w1 >> 20) & 0x0Fu],
        kFp4E2M1[(w1 >> 28) & 0x0Fu]
    );
    return (dot(g0, x0) + dot(g1, x1)) + (dot(g2, x2) + dot(g3, x3));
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

// NVFP4 Stage 1: Gate + Up + Softcapped SwiGLU (4 output rows per warp = 16 rows/TG, half4 dual-issue ALU!)
// Grid: ((n_ff + 15)/16, rows * k, 1), TG: 128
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
    int32_t j0 = int32_t(tgp.x * 16u + warp * 4u);
    if (j0 >= n_ff) return;
    int32_t rem = min(4, n_ff - j0);

    int32_t row = pair / k;
    device const float* x = x_f32 + ulong(row) * ulong(n_embd);
    int32_t exp_id = expert_ids[pair];
    device const uint8_t* blob = reinterpret_cast<device const uint8_t*>(expert_gpu_addrs[exp_id]);

    ulong row_bytes = ulong(n_embd >> 6) * 36ul;
    ulong gu_bytes = ulong(n_ff) * row_bytes;
    ulong d_row_bytes = ulong(n_ff >> 6) * 36ul;
    ulong tail_off = 2ul * gu_bytes + ulong(n_embd) * d_row_bytes;
    device const float* tail = reinterpret_cast<device const float*>(blob + tail_off);

    device const uint8_t* g0_row = blob + ulong(j0) * row_bytes;
    device const uint8_t* u0_row = g0_row + gu_bytes;

    int32_t n_blocks = n_embd >> 6;
    int32_t blk_off = int32_t(lane >> 2);
    int32_t s = int32_t(lane & 3u);

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
    for (int32_t b0 = 0; b0 < n_blocks; b0 += 8) {
        int32_t b = b0 + blk_off;
        if (b < n_blocks) {
            device const float4* xp4 = reinterpret_cast<device const float4*>(x + (b << 6) + (s << 4));
            half4 hx0 = half4(xp4[0]), hx1 = half4(xp4[1]), hx2 = half4(xp4[2]), hx3 = half4(xp4[3]);
            ulong boff = ulong(b) * 36ul;

            device const uint8_t* gb0 = g0_row + boff;
            device const uint8_t* ub0 = u0_row + boff;
            device const uint32_t* gq0 = reinterpret_cast<device const uint32_t*>(gb0 + 4 + s * 8);
            device const uint32_t* uq0 = reinterpret_cast<device const uint32_t*>(ub0 + 4 + s * 8);
            ag0 = fma(ue4m3_to_f32(gb0[s]), fp4_subblock_dot_half4(gq0[0], gq0[1], hx0, hx1, hx2, hx3), ag0);
            au0 = fma(ue4m3_to_f32(ub0[s]), fp4_subblock_dot_half4(uq0[0], uq0[1], hx0, hx1, hx2, hx3), au0);

            if (rem > 1) {
                device const uint8_t* gb1 = gb0 + row_bytes;
                device const uint8_t* ub1 = ub0 + row_bytes;
                device const uint32_t* gq1 = reinterpret_cast<device const uint32_t*>(gb1 + 4 + s * 8);
                device const uint32_t* uq1 = reinterpret_cast<device const uint32_t*>(ub1 + 4 + s * 8);
                ag1 = fma(ue4m3_to_f32(gb1[s]), fp4_subblock_dot_half4(gq1[0], gq1[1], hx0, hx1, hx2, hx3), ag1);
                au1 = fma(ue4m3_to_f32(ub1[s]), fp4_subblock_dot_half4(uq1[0], uq1[1], hx0, hx1, hx2, hx3), au1);
            }
            if (rem > 2) {
                device const uint8_t* gb2 = gb0 + 2ul * row_bytes;
                device const uint8_t* ub2 = ub0 + 2ul * row_bytes;
                device const uint32_t* gq2 = reinterpret_cast<device const uint32_t*>(gb2 + 4 + s * 8);
                device const uint32_t* uq2 = reinterpret_cast<device const uint32_t*>(ub2 + 4 + s * 8);
                ag2 = fma(ue4m3_to_f32(gb2[s]), fp4_subblock_dot_half4(gq2[0], gq2[1], hx0, hx1, hx2, hx3), ag2);
                au2 = fma(ue4m3_to_f32(ub2[s]), fp4_subblock_dot_half4(uq2[0], uq2[1], hx0, hx1, hx2, hx3), au2);
            }
            if (rem > 3) {
                device const uint8_t* gb3 = gb0 + 3ul * row_bytes;
                device const uint8_t* ub3 = ub0 + 3ul * row_bytes;
                device const uint32_t* gq3 = reinterpret_cast<device const uint32_t*>(gb3 + 4 + s * 8);
                device const uint32_t* uq3 = reinterpret_cast<device const uint32_t*>(ub3 + 4 + s * 8);
                ag3 = fma(ue4m3_to_f32(gb3[s]), fp4_subblock_dot_half4(gq3[0], gq3[1], hx0, hx1, hx2, hx3), ag3);
                au3 = fma(ue4m3_to_f32(ub3[s]), fp4_subblock_dot_half4(uq3[0], uq3[1], hx0, hx1, hx2, hx3), au3);
            }
        }
    }
    float g0_raw = simd_sum(ag0), u0_raw = simd_sum(au0);
    float g1_raw = (rem > 1) ? simd_sum(ag1) : 0.0f, u1_raw = (rem > 1) ? simd_sum(au1) : 0.0f;
    float g2_raw = (rem > 2) ? simd_sum(ag2) : 0.0f, u2_raw = (rem > 2) ? simd_sum(au2) : 0.0f;
    float g3_raw = (rem > 3) ? simd_sum(ag3) : 0.0f, u3_raw = (rem > 3) ? simd_sum(au3) : 0.0f;

    if (lane == 0u) {
        float t0 = tail[0], t1 = tail[1];
        float gs[4] = {g0_raw, g1_raw, g2_raw, g3_raw};
        float us[4] = {u0_raw, u1_raw, u2_raw, u3_raw};
        ulong out_base = ulong(pair) * ulong(n_ff) + ulong(j0);
        for (int i = 0; i < rem; ++i) {
            float gv = gs[i] * t0;
            float uv = us[i] * t1;
            float sig = 1.0f / (1.0f + exp(-gv));
            float ga = (gate_softcap > 0.0f) ? (gate_softcap * tanh(gv / gate_softcap) * sig) : (gv * sig);
            float ua = (up_softcap > 0.0f) ? (up_softcap * tanh(uv / up_softcap)) : uv;
            h_out[out_base + ulong(i)] = ga * ua;
        }
    }
}

// NVFP4 Stage 2: Deterministic Down-proj weighted sum across k experts (4 channels per warp, half4 ALU + TG-cached expert headers)
// Grid: ((n_embd + 15)/16, rows, 1), TG: 128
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
    int32_t c0 = int32_t(tgp.x * 16u + warp * 4u);
    if (c0 >= n_embd) return;
    int32_t c_cnt = min(4, n_embd - c0);

    ulong gu_row_bytes = ulong(n_embd >> 6) * 36ul;
    ulong d_row_bytes = ulong(n_ff >> 6) * 36ul;
    ulong down_off = 2ul * ulong(n_ff) * gu_row_bytes;
    ulong tail_off = down_off + ulong(n_embd) * d_row_bytes;

    threadgroup uint64_t s_down[16];
    threadgroup float s_wt[16];
    if (int32_t(tid) < k && int32_t(tid) < 16) {
        int32_t pair = row * k + int32_t(tid);
        int32_t exp_id = expert_ids[pair];
        uint64_t baddr = expert_gpu_addrs[exp_id];
        device const float* tail = reinterpret_cast<device const float*>(baddr + tail_off);
        s_down[tid] = baddr + down_off;
        s_wt[tid] = expert_weights[pair] * tail[2];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t n_blocks = n_ff >> 6;
    int32_t blk_off = int32_t(lane >> 2);
    int32_t sb = int32_t(lane & 3u);

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    for (int32_t s = 0; s < k; ++s) {
        int32_t pair = row * k + s;
        uint64_t dbase = (s < 16) ? s_down[s] : (expert_gpu_addrs[expert_ids[pair]] + down_off);
        float wt = (s < 16) ? s_wt[s] : (expert_weights[pair] * reinterpret_cast<device const float*>(expert_gpu_addrs[expert_ids[pair]] + tail_off)[2]);
        device const float* h_row = h_in + ulong(pair) * ulong(n_ff);
        device const uint8_t* d0 = reinterpret_cast<device const uint8_t*>(dbase) + ulong(c0) * d_row_bytes;

        if (n_blocks == 8) {
            device const float4* hp4 = reinterpret_cast<device const float4*>(h_row + (blk_off << 6) + (sb << 4));
            half4 hx0 = half4(hp4[0]), hx1 = half4(hp4[1]), hx2 = half4(hp4[2]), hx3 = half4(hp4[3]);
            device const uint8_t* p0 = d0 + ulong(blk_off) * 36ul;
            device const uint32_t* q0 = reinterpret_cast<device const uint32_t*>(p0 + 4 + sb * 8);
            tot0 = fma(wt * ue4m3_to_f32(p0[sb]), fp4_subblock_dot_half4(q0[0], q0[1], hx0, hx1, hx2, hx3), tot0);
            if (c_cnt > 1) {
                device const uint8_t* p1 = p0 + d_row_bytes;
                device const uint32_t* q1 = reinterpret_cast<device const uint32_t*>(p1 + 4 + sb * 8);
                tot1 = fma(wt * ue4m3_to_f32(p1[sb]), fp4_subblock_dot_half4(q1[0], q1[1], hx0, hx1, hx2, hx3), tot1);
            }
            if (c_cnt > 2) {
                device const uint8_t* p2 = p0 + 2ul * d_row_bytes;
                device const uint32_t* q2 = reinterpret_cast<device const uint32_t*>(p2 + 4 + sb * 8);
                tot2 = fma(wt * ue4m3_to_f32(p2[sb]), fp4_subblock_dot_half4(q2[0], q2[1], hx0, hx1, hx2, hx3), tot2);
            }
            if (c_cnt > 3) {
                device const uint8_t* p3 = p0 + 3ul * d_row_bytes;
                device const uint32_t* q3 = reinterpret_cast<device const uint32_t*>(p3 + 4 + sb * 8);
                tot3 = fma(wt * ue4m3_to_f32(p3[sb]), fp4_subblock_dot_half4(q3[0], q3[1], hx0, hx1, hx2, hx3), tot3);
            }
        } else {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int32_t b0 = 0; b0 < n_blocks; b0 += 8) {
                int32_t b = b0 + blk_off;
                if (b < n_blocks) {
                    device const float4* hp4 = reinterpret_cast<device const float4*>(h_row + (b << 6) + (sb << 4));
                    half4 hx0 = half4(hp4[0]), hx1 = half4(hp4[1]), hx2 = half4(hp4[2]), hx3 = half4(hp4[3]);
                    ulong boff = ulong(b) * 36ul;

                    device const uint8_t* p0 = d0 + boff;
                    device const uint32_t* q0 = reinterpret_cast<device const uint32_t*>(p0 + 4 + sb * 8);
                    a0 = fma(ue4m3_to_f32(p0[sb]), fp4_subblock_dot_half4(q0[0], q0[1], hx0, hx1, hx2, hx3), a0);

                    if (c_cnt > 1) {
                        device const uint8_t* p1 = p0 + d_row_bytes;
                        device const uint32_t* q1 = reinterpret_cast<device const uint32_t*>(p1 + 4 + sb * 8);
                        a1 = fma(ue4m3_to_f32(p1[sb]), fp4_subblock_dot_half4(q1[0], q1[1], hx0, hx1, hx2, hx3), a1);
                    }
                    if (c_cnt > 2) {
                        device const uint8_t* p2 = p0 + 2ul * d_row_bytes;
                        device const uint32_t* q2 = reinterpret_cast<device const uint32_t*>(p2 + 4 + sb * 8);
                        a2 = fma(ue4m3_to_f32(p2[sb]), fp4_subblock_dot_half4(q2[0], q2[1], hx0, hx1, hx2, hx3), a2);
                    }
                    if (c_cnt > 3) {
                        device const uint8_t* p3 = p0 + 3ul * d_row_bytes;
                        device const uint32_t* q3 = reinterpret_cast<device const uint32_t*>(p3 + 4 + sb * 8);
                        a3 = fma(ue4m3_to_f32(p3[sb]), fp4_subblock_dot_half4(q3[0], q3[1], hx0, hx1, hx2, hx3), a3);
                    }
                }
            }
            tot0 = fma(wt, a0, tot0);
            if (c_cnt > 1) tot1 = fma(wt, a1, tot1);
            if (c_cnt > 2) tot2 = fma(wt, a2, tot2);
            if (c_cnt > 3) tot3 = fma(wt, a3, tot3);
        }
    }
    tot0 = simd_sum(tot0);
    if (c_cnt > 1) tot1 = simd_sum(tot1);
    if (c_cnt > 2) tot2 = simd_sum(tot2);
    if (c_cnt > 3) tot3 = simd_sum(tot3);
    if (lane == 0u) {
        device float* out_row = out_f32 + ulong(row) * ulong(n_embd) + ulong(c0);
        out_row[0] = tot0;
        if (c_cnt > 1) out_row[1] = tot1;
        if (c_cnt > 2) out_row[2] = tot2;
        if (c_cnt > 3) out_row[3] = tot3;
    }
}

// Q8_0 Stage 1: Gate + Up + Softcapped SwiGLU (L36..39 Q8_0 coda experts, fused x load)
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
    device const uint8_t* g_row = blob + ulong(j) * row_bytes;
    device const uint8_t* u_row = g_row + gu_bytes;

    int32_t n_blocks = n_embd >> 5;
    float ag = 0.0f, au = 0.0f;
    for (int32_t b = 0; b < n_blocks; ++b) {
        float xv = x[(b << 5) + int32_t(lane)];
        ulong boff = ulong(b) * 34ul;
        device const uint8_t* gb = g_row + boff;
        float dg = f16_to_f32(uint16_t(gb[0]) | (uint16_t(gb[1]) << 8));
        ag = fma(dg * float(int8_t(gb[2 + lane])), xv, ag);

        device const uint8_t* ub = u_row + boff;
        float du = f16_to_f32(uint16_t(ub[0]) | (uint16_t(ub[1]) << 8));
        au = fma(du * float(int8_t(ub[2 + lane])), xv, au);
    }
    float g_val = simd_sum(ag);
    float u_val = simd_sum(au);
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

// ============================================================================
// Expert-Grouped simdgroup_float8x8 Batched MoE (Prefill & Verify, rows >= 8)
// ============================================================================

struct MoeTile {
    int32_t exp_id;
    int32_t start;
    int32_t len;
    int32_t _pad;
};

struct IndirectArgs {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t _pad;
};

kernel void moe_zero_f32_kernel(
    device float* dst [[buffer(0)]],
    constant uint32_t& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx = gid * 4u;
    if (idx + 3u < n) {
        *reinterpret_cast<device float4*>(dst + idx) = float4(0.0f);
    } else {
        for (uint i = idx; i < n; ++i) dst[i] = 0.0f;
    }
}

// 1-threadgroup GPU expert grouper (supports n_exp <= 512, zero CPU sync).
kernel void moe_group_experts_kernel(
    device const int32_t* expert_ids [[buffer(0)]],
    device IndirectArgs* ind_stage1 [[buffer(1)]],
    device IndirectArgs* ind_stage2 [[buffer(2)]],
    device int32_t* sorted_pairs [[buffer(3)]],
    device MoeTile* tiles [[buffer(4)]],
    constant int32_t& total_pairs [[buffer(5)]],
    constant int32_t& n_exp [[buffer(6)]],
    constant int32_t& m_tile [[buffer(7)]],
    constant uint32_t& gx1 [[buffer(8)]],
    constant uint32_t& gx2 [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup uint offsets[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint tile_offsets[512];

    for (int32_t e = int32_t(tid); e < n_exp; e += 256) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int32_t i = int32_t(tid); i < total_pairs; i += 256) {
        int32_t e = expert_ids[i];
        if (e >= 0 && e < n_exp) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc_p = 0u;
        uint acc_t = 0u;
        uint mt = uint(m_tile);
        for (int32_t e = 0; e < n_exp; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = acc_p;
            atomic_store_explicit(&cursors[e], acc_p, memory_order_relaxed);
            tile_offsets[e] = acc_t;
            acc_p += c;
            if (c > 0u) {
                acc_t += (c + mt - 1u) / mt;
            }
        }
        ind_stage1[0] = { gx1, acc_t, 1u, 0u };
        ind_stage2[0] = { gx2, acc_t, 1u, 0u };
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int32_t i = int32_t(tid); i < total_pairs; i += 256) {
        int32_t e = expert_ids[i];
        if (e >= 0 && e < n_exp) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_pairs[pos] = i;
        }
    }

    uint mt = uint(m_tile);
    for (int32_t e = int32_t(tid); e < n_exp; e += 256) {
        uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
        if (c == 0u) continue;
        uint base_p = offsets[e];
        uint base_t = tile_offsets[e];
        uint nt = (c + mt - 1u) / mt;
        for (uint t = 0u; t < nt; ++t) {
            uint s = t * mt;
            uint l = min(mt, c - s);
            tiles[base_t + t] = { e, int32_t(base_p + s), int32_t(l), 0 };
        }
    }
}

inline void dequant_nvfp4_tile32_k64_f16(
    device const uint8_t* mat_base,
    ulong row_bytes,
    int32_t n_base,
    int32_t n_out,
    int32_t blk,
    uint tid,
    threadgroup half (&sB)[32][68]
) {
    int32_t n = int32_t(tid >> 2);      // 0..31 (output row)
    int32_t s = int32_t(tid & 3u);      // 0..3  (1 full 16-elem sub-block per thread!)
    int32_t col = s * 16;

    if (n_base + n < n_out) {
        device const uint8_t* blk_ptr = mat_base + ulong(n_base + n) * row_bytes + ulong(blk) * 36ul;
        half d = half(ue4m3_to_f32(blk_ptr[s]));
        device const uint32_t* qp = reinterpret_cast<device const uint32_t*>(blk_ptr + 4 + s * 8);
        uint32_t w0 = qp[0];
        uint32_t w1 = qp[1];
        half4 h0 = half4(kFp4E2M1Half[w0 & 0x0Fu], kFp4E2M1Half[(w0 >> 8) & 0x0Fu],
                         kFp4E2M1Half[(w0 >> 16) & 0x0Fu], kFp4E2M1Half[(w0 >> 24) & 0x0Fu]) * d;
        half4 h1 = half4(kFp4E2M1Half[w1 & 0x0Fu], kFp4E2M1Half[(w1 >> 8) & 0x0Fu],
                         kFp4E2M1Half[(w1 >> 16) & 0x0Fu], kFp4E2M1Half[(w1 >> 24) & 0x0Fu]) * d;
        half4 h2 = half4(kFp4E2M1Half[(w0 >> 4) & 0x0Fu], kFp4E2M1Half[(w0 >> 12) & 0x0Fu],
                         kFp4E2M1Half[(w0 >> 20) & 0x0Fu], kFp4E2M1Half[(w0 >> 28) & 0x0Fu]) * d;
        half4 h3 = half4(kFp4E2M1Half[(w1 >> 4) & 0x0Fu], kFp4E2M1Half[(w1 >> 12) & 0x0Fu],
                         kFp4E2M1Half[(w1 >> 20) & 0x0Fu], kFp4E2M1Half[(w1 >> 28) & 0x0Fu]) * d;
        *reinterpret_cast<threadgroup half4*>(&sB[n][col + 0]) = h0;
        *reinterpret_cast<threadgroup half4*>(&sB[n][col + 4]) = h1;
        *reinterpret_cast<threadgroup half4*>(&sB[n][col + 8]) = h2;
        *reinterpret_cast<threadgroup half4*>(&sB[n][col + 12]) = h3;
    } else {
        *reinterpret_cast<threadgroup half4*>(&sB[n][col + 0]) = half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(&sB[n][col + 4]) = half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(&sB[n][col + 8]) = half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(&sB[n][col + 12]) = half4(0.0h);
    }
}

inline void dequant_q8_0_tile32_k32_f16(
    device const uint8_t* mat_base,
    ulong row_bytes,
    int32_t n_base,
    int32_t n_out,
    int32_t k0,
    uint tid,
    threadgroup half (&sB)[32][36]
) {
    int32_t n = int32_t(tid >> 2);
    int32_t q_off = int32_t(tid & 3u) * 8;
    if (n_base + n < n_out) {
        int32_t blk = k0 >> 5;
        device const uint8_t* blk_ptr = mat_base + ulong(n_base + n) * row_bytes + ulong(blk) * 34ul;
        uint16_t d_bits = uint16_t(uint32_t(blk_ptr[0]) | (uint32_t(blk_ptr[1]) << 8));
        half d = as_type<half>(d_bits);
        for (int i = 0; i < 8; ++i) {
            sB[n][q_off + i] = half(int8_t(blk_ptr[2 + q_off + i])) * d;
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            sB[n][q_off + i] = half(0.0f);
        }
    }
}

// Grouped NVFP4 Stage 1: Gate + Up + SwiGLU using mixed-precision simdgroup_half8x8 -> float8x8
kernel void moe_gate_up_swiglu_nvfp4_grouped_mma_kernel(
    device const float* x_f32 [[buffer(0)]],
    device const int32_t* sorted_pairs [[buffer(1)]],
    device const MoeTile* tiles [[buffer(2)]],
    constant uint64_t* expert_gpu_addrs [[buffer(3)]],
    device float* h_out [[buffer(4)]],
    constant int32_t& n_embd [[buffer(5)]],
    constant int32_t& n_ff [[buffer(6)]],
    constant int32_t& k [[buffer(7)]],
    constant float& gate_softcap [[buffer(8)]],
    constant float& up_softcap [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    MoeTile tile = tiles[tgp.y];
    int32_t j_base = int32_t(tgp.x) * 32;
    if (j_base >= n_ff || tile.len <= 0) return;

    device const uint8_t* blob = reinterpret_cast<device const uint8_t*>(expert_gpu_addrs[tile.exp_id]);
    ulong row_bytes = ulong(n_embd >> 6) * 36ul;
    ulong gu_bytes = ulong(n_ff) * row_bytes;
    ulong d_row_bytes = ulong(n_ff >> 6) * 36ul;
    ulong tail_off = 2ul * gu_bytes + ulong(n_embd) * d_row_bytes;
    device const float* tail = reinterpret_cast<device const float*>(blob + tail_off);

    threadgroup int32_t s_pairs[32];
    threadgroup int32_t s_rows[32];
    if (int32_t(tid) < tile.len) {
        int32_t p = sorted_pairs[tile.start + int32_t(tid)];
        s_pairs[tid] = p;
        s_rows[tid] = p / k;
    }

    union MoeNvfp4Stage1Smem {
        struct {
            half sA[32][68];
            half sBg[32][68];
            half sBu[32][68];
        } k;
        struct {
            float sG[32][36];
            float sU[32][36];
        } epi;
    };
    threadgroup MoeNvfp4Stage1Smem smem;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint warp = tid >> 5;
    uint sg_m = (warp >> 1) * 16u;
    uint sg_n = (warp & 1u) * 16u;

    simdgroup_float8x8 ag00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 ag01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 ag10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 ag11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int32_t am = int32_t(tid >> 2);
    int32_t ak = int32_t(tid & 3u) * 8;
    int32_t ak64 = int32_t(tid & 3u) * 16;
    int32_t n_blocks = n_embd >> 6;

    for (int32_t blk = 0; blk < n_blocks; ++blk) {
        int32_t k0 = blk << 6;
        if (am < tile.len) {
            device const float4* xp = reinterpret_cast<device const float4*>(
                x_f32 + ulong(s_rows[am]) * ulong(n_embd) + ulong(k0 + ak64)
            );
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 0]) = half4(xp[0]);
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 4]) = half4(xp[1]);
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 8]) = half4(xp[2]);
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 12]) = half4(xp[3]);
        } else {
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 0]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 4]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 8]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 12]) = half4(0.0h);
        }
        dequant_nvfp4_tile32_k64_f16(blob, row_bytes, j_base, n_ff, blk, tid, smem.k.sBg);
        dequant_nvfp4_tile32_k64_f16(blob + gu_bytes, row_bytes, j_base, n_ff, blk, tid, smem.k.sBu);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 64; ks += 8) {
            simdgroup_half8x8 a0, a1, bg0, bg1, bu0, bu1;
            simdgroup_load(a0, &smem.k.sA[sg_m + 0][ks], 68);
            simdgroup_load(a1, &smem.k.sA[sg_m + 8][ks], 68);
            simdgroup_load(bg0, &smem.k.sBg[sg_n + 0][ks], 68, ulong2(0, 0), true);
            simdgroup_load(bg1, &smem.k.sBg[sg_n + 8][ks], 68, ulong2(0, 0), true);
            simdgroup_load(bu0, &smem.k.sBu[sg_n + 0][ks], 68, ulong2(0, 0), true);
            simdgroup_load(bu1, &smem.k.sBu[sg_n + 8][ks], 68, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ag00, a0, bg0, ag00);
            simdgroup_multiply_accumulate(ag01, a0, bg1, ag01);
            simdgroup_multiply_accumulate(ag10, a1, bg0, ag10);
            simdgroup_multiply_accumulate(ag11, a1, bg1, ag11);
            simdgroup_multiply_accumulate(au00, a0, bu0, au00);
            simdgroup_multiply_accumulate(au01, a0, bu1, au01);
            simdgroup_multiply_accumulate(au10, a1, bu0, au10);
            simdgroup_multiply_accumulate(au11, a1, bu1, au11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(ag00, &smem.epi.sG[sg_m + 0][sg_n + 0], 36);
    simdgroup_store(ag01, &smem.epi.sG[sg_m + 0][sg_n + 8], 36);
    simdgroup_store(ag10, &smem.epi.sG[sg_m + 8][sg_n + 0], 36);
    simdgroup_store(ag11, &smem.epi.sG[sg_m + 8][sg_n + 8], 36);
    simdgroup_store(au00, &smem.epi.sU[sg_m + 0][sg_n + 0], 36);
    simdgroup_store(au01, &smem.epi.sU[sg_m + 0][sg_n + 8], 36);
    simdgroup_store(au10, &smem.epi.sU[sg_m + 8][sg_n + 0], 36);
    simdgroup_store(au11, &smem.epi.sU[sg_m + 8][sg_n + 8], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (am < tile.len) {
        int32_t pair = s_pairs[am];
        float t0 = tail[0];
        float t1 = tail[1];
        device float* dst = h_out + ulong(pair) * ulong(n_ff) + ulong(j_base);
        for (int i = 0; i < 8; ++i) {
            int32_t n = ak + i;
            if (j_base + n < n_ff) {
                float gv = smem.epi.sG[am][n] * t0;
                float uv = smem.epi.sU[am][n] * t1;
                float sig = 1.0f / (1.0f + exp(-gv));
                float ga = (gate_softcap > 0.0f) ? (gate_softcap * tanh(gv / gate_softcap) * sig) : (gv * sig);
                float ua = (up_softcap > 0.0f) ? (up_softcap * tanh(uv / up_softcap)) : uv;
                dst[n] = ga * ua;
            }
        }
    }
}

// Grouped NVFP4 Stage 2: Down-proj weighted atomic accumulate using mixed-precision simdgroup_half8x8 -> float8x8
kernel void moe_down_sum_nvfp4_grouped_mma_kernel(
    device const float* h_in [[buffer(0)]],
    device const float* expert_weights [[buffer(1)]],
    device const int32_t* sorted_pairs [[buffer(2)]],
    device const MoeTile* tiles [[buffer(3)]],
    constant uint64_t* expert_gpu_addrs [[buffer(4)]],
    device atomic_float* out_f32 [[buffer(5)]],
    constant int32_t& n_embd [[buffer(6)]],
    constant int32_t& n_ff [[buffer(7)]],
    constant int32_t& k [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    MoeTile tile = tiles[tgp.y];
    int32_t c_base = int32_t(tgp.x) * 32;
    if (c_base >= n_embd || tile.len <= 0) return;

    device const uint8_t* blob = reinterpret_cast<device const uint8_t*>(expert_gpu_addrs[tile.exp_id]);
    ulong gu_row_bytes = ulong(n_embd >> 6) * 36ul;
    ulong d_row_bytes = ulong(n_ff >> 6) * 36ul;
    ulong down_off = 2ul * ulong(n_ff) * gu_row_bytes;
    ulong tail_off = down_off + ulong(n_embd) * d_row_bytes;
    device const float* tail = reinterpret_cast<device const float*>(blob + tail_off);

    threadgroup int32_t s_pairs[32];
    threadgroup int32_t s_rows[32];
    threadgroup float s_wts[32];
    if (int32_t(tid) < tile.len) {
        int32_t p = sorted_pairs[tile.start + int32_t(tid)];
        s_pairs[tid] = p;
        s_rows[tid] = p / k;
        s_wts[tid] = expert_weights[p] * tail[2];
    }

    union MoeNvfp4Stage2Smem {
        struct {
            half sA[32][68];
            half sB[32][68];
        } k;
        float sOut[32][36];
    };
    threadgroup MoeNvfp4Stage2Smem smem;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint warp = tid >> 5;
    uint sg_m = (warp >> 1) * 16u;
    uint sg_n = (warp & 1u) * 16u;

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int32_t am = int32_t(tid >> 2);
    int32_t ak = int32_t(tid & 3u) * 8;
    int32_t ak64 = int32_t(tid & 3u) * 16;
    int32_t n_blocks = n_ff >> 6;

    for (int32_t blk = 0; blk < n_blocks; ++blk) {
        int32_t k0 = blk << 6;
        if (am < tile.len) {
            device const float4* hp = reinterpret_cast<device const float4*>(
                h_in + ulong(s_pairs[am]) * ulong(n_ff) + ulong(k0 + ak64)
            );
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 0]) = half4(hp[0]);
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 4]) = half4(hp[1]);
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 8]) = half4(hp[2]);
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 12]) = half4(hp[3]);
        } else {
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 0]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 4]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 8]) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&smem.k.sA[am][ak64 + 12]) = half4(0.0h);
        }
        dequant_nvfp4_tile32_k64_f16(blob + down_off, d_row_bytes, c_base, n_embd, blk, tid, smem.k.sB);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 64; ks += 8) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &smem.k.sA[sg_m + 0][ks], 68);
            simdgroup_load(ma1, &smem.k.sA[sg_m + 8][ks], 68);
            simdgroup_load(mb0, &smem.k.sB[sg_n + 0][ks], 68, ulong2(0, 0), true);
            simdgroup_load(mb1, &smem.k.sB[sg_n + 8][ks], 68, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
            simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
            simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(a00, &smem.sOut[sg_m + 0][sg_n + 0], 36);
    simdgroup_store(a01, &smem.sOut[sg_m + 0][sg_n + 8], 36);
    simdgroup_store(a10, &smem.sOut[sg_m + 8][sg_n + 0], 36);
    simdgroup_store(a11, &smem.sOut[sg_m + 8][sg_n + 8], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (am < tile.len) {
        ulong base_out = ulong(s_rows[am]) * ulong(n_embd) + ulong(c_base);
        float wt = s_wts[am];
        for (int i = 0; i < 8; ++i) {
            int32_t n = ak + i;
            if (c_base + n < n_embd) {
                atomic_fetch_add_explicit(&out_f32[base_out + ulong(n)], wt * smem.sOut[am][n], memory_order_relaxed);
            }
        }
    }
}

// Grouped Q8_0 Stage 1: Gate + Up + SwiGLU using mixed-precision simdgroup_half8x8 -> float8x8
kernel void moe_gate_up_swiglu_q8_0_grouped_mma_kernel(
    device const float* x_f32 [[buffer(0)]],
    device const int32_t* sorted_pairs [[buffer(1)]],
    device const MoeTile* tiles [[buffer(2)]],
    constant uint64_t* expert_gpu_addrs [[buffer(3)]],
    device float* h_out [[buffer(4)]],
    constant int32_t& n_embd [[buffer(5)]],
    constant int32_t& n_ff [[buffer(6)]],
    constant int32_t& k [[buffer(7)]],
    constant float& gate_softcap [[buffer(8)]],
    constant float& up_softcap [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    MoeTile tile = tiles[tgp.y];
    int32_t j_base = int32_t(tgp.x) * 32;
    if (j_base >= n_ff || tile.len <= 0) return;

    device const uint8_t* blob = reinterpret_cast<device const uint8_t*>(expert_gpu_addrs[tile.exp_id]);
    ulong row_bytes = ulong(n_embd >> 5) * 34ul;
    ulong gu_bytes = ulong(n_ff) * row_bytes;

    threadgroup int32_t s_pairs[32];
    threadgroup int32_t s_rows[32];
    if (int32_t(tid) < tile.len) {
        int32_t p = sorted_pairs[tile.start + int32_t(tid)];
        s_pairs[tid] = p;
        s_rows[tid] = p / k;
    }

    threadgroup half sA[32][36];
    threadgroup half sB[32][36];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint warp = tid >> 5;
    uint sg_m = (warp >> 1) * 16u;
    uint sg_n = (warp & 1u) * 16u;

    simdgroup_float8x8 ag00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 ag01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 ag10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 ag11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int32_t am = int32_t(tid >> 2);
    int32_t ak = int32_t(tid & 3u) * 8;

    for (int32_t k0 = 0; k0 < n_embd; k0 += 32) {
        if (am < tile.len) {
            device const float4* xp = reinterpret_cast<device const float4*>(
                x_f32 + ulong(s_rows[am]) * ulong(n_embd) + ulong(k0 + ak)
            );
            float4 v0 = xp[0];
            float4 v1 = xp[1];
            sA[am][ak + 0] = half(v0.x); sA[am][ak + 1] = half(v0.y); sA[am][ak + 2] = half(v0.z); sA[am][ak + 3] = half(v0.w);
            sA[am][ak + 4] = half(v1.x); sA[am][ak + 5] = half(v1.y); sA[am][ak + 6] = half(v1.z); sA[am][ak + 7] = half(v1.w);
        } else {
            for (int i = 0; i < 8; ++i) sA[am][ak + i] = half(0.0f);
        }
        dequant_q8_0_tile32_k32_f16(blob, row_bytes, j_base, n_ff, k0, tid, sB);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m + 0][ks], 36);
            simdgroup_load(a1, &sA[sg_m + 8][ks], 36);
            simdgroup_load(b0, &sB[sg_n + 0][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[sg_n + 8][ks], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ag00, a0, b0, ag00);
            simdgroup_multiply_accumulate(ag01, a0, b1, ag01);
            simdgroup_multiply_accumulate(ag10, a1, b0, ag10);
            simdgroup_multiply_accumulate(ag11, a1, b1, ag11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dequant_q8_0_tile32_k32_f16(blob + gu_bytes, row_bytes, j_base, n_ff, k0, tid, sB);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m + 0][ks], 36);
            simdgroup_load(a1, &sA[sg_m + 8][ks], 36);
            simdgroup_load(b0, &sB[sg_n + 0][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[sg_n + 8][ks], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(au00, a0, b0, au00);
            simdgroup_multiply_accumulate(au01, a0, b1, au01);
            simdgroup_multiply_accumulate(au10, a1, b0, au10);
            simdgroup_multiply_accumulate(au11, a1, b1, au11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sG[32][36];
    threadgroup float sU[32][36];
    simdgroup_store(ag00, &sG[sg_m + 0][sg_n + 0], 36);
    simdgroup_store(ag01, &sG[sg_m + 0][sg_n + 8], 36);
    simdgroup_store(ag10, &sG[sg_m + 8][sg_n + 0], 36);
    simdgroup_store(ag11, &sG[sg_m + 8][sg_n + 8], 36);
    simdgroup_store(au00, &sU[sg_m + 0][sg_n + 0], 36);
    simdgroup_store(au01, &sU[sg_m + 0][sg_n + 8], 36);
    simdgroup_store(au10, &sU[sg_m + 8][sg_n + 0], 36);
    simdgroup_store(au11, &sU[sg_m + 8][sg_n + 8], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (am < tile.len) {
        int32_t pair = s_pairs[am];
        device float* dst = h_out + ulong(pair) * ulong(n_ff) + ulong(j_base);
        for (int i = 0; i < 8; ++i) {
            int32_t n = ak + i;
            if (j_base + n < n_ff) {
                float gv = sG[am][n];
                float uv = sU[am][n];
                float sig = 1.0f / (1.0f + exp(-gv));
                float ga = (gate_softcap > 0.0f) ? (gate_softcap * tanh(gv / gate_softcap) * sig) : (gv * sig);
                float ua = (up_softcap > 0.0f) ? (up_softcap * tanh(uv / up_softcap)) : uv;
                dst[n] = ga * ua;
            }
        }
    }
}

// Grouped Q8_0 Stage 2: Down-proj weighted atomic accumulate using mixed-precision simdgroup_half8x8 -> float8x8
kernel void moe_down_sum_q8_0_grouped_mma_kernel(
    device const float* h_in [[buffer(0)]],
    device const float* expert_weights [[buffer(1)]],
    device const int32_t* sorted_pairs [[buffer(2)]],
    device const MoeTile* tiles [[buffer(3)]],
    constant uint64_t* expert_gpu_addrs [[buffer(4)]],
    device atomic_float* out_f32 [[buffer(5)]],
    constant int32_t& n_embd [[buffer(6)]],
    constant int32_t& n_ff [[buffer(7)]],
    constant int32_t& k [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    MoeTile tile = tiles[tgp.y];
    int32_t c_base = int32_t(tgp.x) * 32;
    if (c_base >= n_embd || tile.len <= 0) return;

    device const uint8_t* blob = reinterpret_cast<device const uint8_t*>(expert_gpu_addrs[tile.exp_id]);
    ulong gu_row_bytes = ulong(n_embd >> 5) * 34ul;
    ulong d_row_bytes = ulong(n_ff >> 5) * 34ul;
    ulong down_off = 2ul * ulong(n_ff) * gu_row_bytes;

    threadgroup int32_t s_pairs[32];
    threadgroup int32_t s_rows[32];
    threadgroup float s_wts[32];
    if (int32_t(tid) < tile.len) {
        int32_t p = sorted_pairs[tile.start + int32_t(tid)];
        s_pairs[tid] = p;
        s_rows[tid] = p / k;
        s_wts[tid] = expert_weights[p];
    }

    threadgroup half sA[32][36];
    threadgroup half sB[32][36];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint warp = tid >> 5;
    uint sg_m = (warp >> 1) * 16u;
    uint sg_n = (warp & 1u) * 16u;

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int32_t am = int32_t(tid >> 2);
    int32_t ak = int32_t(tid & 3u) * 8;

    for (int32_t k0 = 0; k0 < n_ff; k0 += 32) {
        if (am < tile.len) {
            device const float4* hp = reinterpret_cast<device const float4*>(
                h_in + ulong(s_pairs[am]) * ulong(n_ff) + ulong(k0 + ak)
            );
            float4 v0 = hp[0];
            float4 v1 = hp[1];
            sA[am][ak + 0] = half(v0.x); sA[am][ak + 1] = half(v0.y); sA[am][ak + 2] = half(v0.z); sA[am][ak + 3] = half(v0.w);
            sA[am][ak + 4] = half(v1.x); sA[am][ak + 5] = half(v1.y); sA[am][ak + 6] = half(v1.z); sA[am][ak + 7] = half(v1.w);
        } else {
            for (int i = 0; i < 8; ++i) sA[am][ak + i] = half(0.0f);
        }
        dequant_q8_0_tile32_k32_f16(blob + down_off, d_row_bytes, c_base, n_embd, k0, tid, sB);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &sA[sg_m + 0][ks], 36);
            simdgroup_load(ma1, &sA[sg_m + 8][ks], 36);
            simdgroup_load(mb0, &sB[sg_n + 0][ks], 36, ulong2(0, 0), true);
            simdgroup_load(mb1, &sB[sg_n + 8][ks], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
            simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
            simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[32][36];
    simdgroup_store(a00, &sOut[sg_m + 0][sg_n + 0], 36);
    simdgroup_store(a01, &sOut[sg_m + 0][sg_n + 8], 36);
    simdgroup_store(a10, &sOut[sg_m + 8][sg_n + 0], 36);
    simdgroup_store(a11, &sOut[sg_m + 8][sg_n + 8], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (am < tile.len) {
        ulong base_out = ulong(s_rows[am]) * ulong(n_embd) + ulong(c_base);
        float wt = s_wts[am];
        for (int i = 0; i < 8; ++i) {
            int32_t n = ak + i;
            if (c_base + n < n_embd) {
                atomic_fetch_add_explicit(&out_f32[base_out + ulong(n)], wt * sOut[am][n], memory_order_relaxed);
            }
        }
    }
}
