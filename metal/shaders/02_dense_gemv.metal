// ============================================================================
// Dense, Embedding, RMSNorm, Q8_1 Quant, Q8_0 SoA/AoS, BF16/F32 GEMM, Dual Ops
// ============================================================================

struct SmemQ8_1 {
    int8_t qs[32];
    float d;
    float _pad[3];
};

// Helper: dot product of 4 signed bytes packed as char4
inline int32_t dp4a_char4(char4 a, char4 b) {
    return int32_t(a.x) * int32_t(b.x)
         + int32_t(a.y) * int32_t(b.y)
         + int32_t(a.z) * int32_t(b.z)
         + int32_t(a.w) * int32_t(b.w);
}

// Helper: SIMDGroup dot product for one Q8_0 SoA weight row vs one Q8_1 activation row.
inline float simd_dot_q8_0_soa(
    device const int8_t* w_qs_row,
    device const uint16_t* w_ds_row,
    device const SmemQ8_1* xq,
    int32_t n_blocks,
    uint lane
) {
    uint sub_blk = lane >> 1; // 0..15
    uint half_b = lane & 1u;  // 0 (0..15) or 1 (16..31)
    device const char4* wq4 = reinterpret_cast<device const char4*>(w_qs_row);
    float acc = 0.0f;
    for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
        int32_t b = b0 + int32_t(sub_blk);
        if (b < n_blocks) {
            ulong base4 = ulong(b) * 8ul + ulong(half_b) * 4ul;
            device const char4* xq4 = reinterpret_cast<device const char4*>(xq[b].qs) + ulong(half_b) * 4ul;
            int32_t dot = dp4a_char4(wq4[base4 + 0], xq4[0])
                        + dp4a_char4(wq4[base4 + 1], xq4[1])
                        + dp4a_char4(wq4[base4 + 2], xq4[2])
                        + dp4a_char4(wq4[base4 + 3], xq4[3]);
            float dw = f16_to_f32(w_ds_row[b]);
            acc = fma(dw * xq[b].d, float(dot), acc);
        }
    }
    return simd_sum(acc);
}

// Helper: SIMDGroup dot product for one Q8_0 SoA weight row vs float32 activation row.
inline float simd_dot_q8_0_soa_f32(
    device const int8_t* w_qs_row,
    device const uint16_t* w_ds_row,
    device const float* x_row,
    int32_t n_blocks,
    uint lane
) {
    uint sub_blk = lane >> 1;
    uint half_b = lane & 1u;
    device const char4* wq4 = reinterpret_cast<device const char4*>(w_qs_row);
    float acc = 0.0f;
    for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
        int32_t b = b0 + int32_t(sub_blk);
        if (b < n_blocks) {
            float dw = f16_to_f32(w_ds_row[b]);
            ulong base4 = ulong(b) * 8ul + ulong(half_b) * 4ul;
            int32_t xbase = (b << 5) + int32_t(half_b << 4);
            float sub = 0.0f;
            for (int k = 0; k < 4; ++k) {
                char4 w4 = wq4[base4 + k];
                int32_t xi = xbase + (k << 2);
                sub = fma(float(w4.x), x_row[xi + 0], sub);
                sub = fma(float(w4.y), x_row[xi + 1], sub);
                sub = fma(float(w4.z), x_row[xi + 2], sub);
                sub = fma(float(w4.w), x_row[xi + 3], sub);
            }
            acc = fma(dw, sub, acc);
        }
    }
    return simd_sum(acc);
}

kernel void embed_bf16_f32_kernel(
    device const uint16_t* embed_bf16 [[buffer(0)]],
    device const int32_t* token_ids [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& n_embd [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong idx = ulong(gid);
    ulong total = ulong(rows) * ulong(n_embd);
    if (idx >= total) return;
    int32_t r = int32_t(idx / ulong(n_embd));
    int32_t c = int32_t(idx % ulong(n_embd));
    int32_t tok = token_ids[r];
    if (tok < 0) {
        out_f32[idx] = 0.0f;
        return;
    }
    out_f32[idx] = bf16_to_f32(embed_bf16[ulong(tok) * ulong(n_embd) + ulong(c)]);
}

kernel void embed_rmsnorm_bf16_kernel(
    device const uint16_t* embed_bf16 [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device const int32_t* token_ids [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant int32_t& n_embd [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    int32_t tok = token_ids[r];
    device const uint16_t* row = embed_bf16 + ulong(tok) * ulong(n_embd);
    float ss = 0.0f;
    for (int32_t c = int32_t(tid); c < n_embd; c += int32_t(tg_size)) {
        float v = bf16_to_f32(row[c]);
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint w = 0u; w < (tg_size >> 5); ++w) total += red[w];
        red[0] = rsqrt(total / float(n_embd) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];
    device float* dst = out_f32 + ulong(r) * ulong(n_embd);
    for (int32_t c = int32_t(tid); c < n_embd; c += int32_t(tg_size)) {
        dst[c] = bf16_to_f32(row[c]) * inv * norm_w[c];
    }
}

kernel void rmsnorm_f32_kernel(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint32_t& has_w [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    device const float* src = x + ulong(r) * ulong(dim);
    device float* dst = out + ulong(r) * ulong(dim);
    float ss = 0.0f;
    for (int32_t c = int32_t(tid); c < dim; c += int32_t(tg_size)) {
        float v = src[c];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint wi = 0u; wi < (tg_size >> 5); ++wi) total += red[wi];
        red[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];
    if (has_w != 0u) {
        for (int32_t c = int32_t(tid); c < dim; c += int32_t(tg_size)) {
            dst[c] = src[c] * inv * w[c];
        }
    } else {
        for (int32_t c = int32_t(tid); c < dim; c += int32_t(tg_size)) {
            dst[c] = src[c] * inv;
        }
    }
}

kernel void quantize_q8_1_f32_kernel(
    device const float* x [[buffer(0)]],
    device SmemQ8_1* x_q8_1 [[buffer(1)]],
    constant int32_t& in_dim [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t n_blocks = in_dim >> 5;
    int32_t b = int32_t(tgp.x * 8u + warp);
    if (b >= n_blocks) return;
    int32_t r = int32_t(tgp.y);
    device const float* x_row = x + ulong(r) * ulong(in_dim);
    device SmemQ8_1* dst = x_q8_1 + ulong(r) * ulong(n_blocks);

    float v = x_row[(b << 5) + int32_t(lane)];
    float amax = simd_max(fabs(v));
    float d = amax / 127.0f;
    float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t qi = clamp(int32_t(rint(v * inv_d)), -127, 127);
    dst[b].qs[lane] = int8_t(qi);
    if (lane == 0u) {
        dst[b].d = d;
    }
}

// 4-row weight-reuse SoA Q8_0 GEMV/GEMM against pre-quantized Q8_1 activation!
// Grid: ((out_dim + 3)/4, (rows + 3)/4, 1), TG: 128 (4 simdgroups)
kernel void q8_0_soa_gemm_preq_f32_kernel(
    device const uint8_t* w_soa [[buffer(0)]],
    device const SmemQ8_1* x_q8_1 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& out_dim [[buffer(4)]],
    constant int32_t& in_dim [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t o = int32_t(tgp.x * 4u + warp);
    if (o >= out_dim) return;
    int32_t r0 = int32_t(tgp.y * 4u);
    int32_t r_cnt = min(4, rows - r0);
    if (r_cnt <= 0) return;

    int32_t n_blocks = in_dim >> 5;
    ulong qs_total = ulong(out_dim) * ulong(in_dim);
    device const int8_t* w_qs_row = reinterpret_cast<device const int8_t*>(w_soa) + ulong(o) * ulong(in_dim);
    device const uint16_t* w_ds_row = reinterpret_cast<device const uint16_t*>(w_soa + qs_total) + ulong(o) * ulong(n_blocks);

    uint sub_blk = lane >> 1;
    uint half_b = lane & 1u;
    device const char4* wq4 = reinterpret_cast<device const char4*>(w_qs_row);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const SmemQ8_1* x0 = x_q8_1 + ulong(r0) * ulong(n_blocks);
    device const SmemQ8_1* x1 = x0 + ulong(n_blocks);
    device const SmemQ8_1* x2 = x1 + ulong(n_blocks);
    device const SmemQ8_1* x3 = x2 + ulong(n_blocks);

    for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
        int32_t b = b0 + int32_t(sub_blk);
        if (b < n_blocks) {
            ulong base4 = ulong(b) * 8ul + ulong(half_b) * 4ul;
            char4 w0 = wq4[base4 + 0];
            char4 w1 = wq4[base4 + 1];
            char4 w2 = wq4[base4 + 2];
            char4 w3 = wq4[base4 + 3];
            float dw = f16_to_f32(w_ds_row[b]);
            ulong xoff = ulong(half_b) * 4ul;

            {
                device const char4* q = reinterpret_cast<device const char4*>(x0[b].qs) + xoff;
                int32_t dot = dp4a_char4(w0, q[0]) + dp4a_char4(w1, q[1]) + dp4a_char4(w2, q[2]) + dp4a_char4(w3, q[3]);
                acc0 = fma(dw * x0[b].d, float(dot), acc0);
            }
            if (r_cnt > 1) {
                device const char4* q = reinterpret_cast<device const char4*>(x1[b].qs) + xoff;
                int32_t dot = dp4a_char4(w0, q[0]) + dp4a_char4(w1, q[1]) + dp4a_char4(w2, q[2]) + dp4a_char4(w3, q[3]);
                acc1 = fma(dw * x1[b].d, float(dot), acc1);
            }
            if (r_cnt > 2) {
                device const char4* q = reinterpret_cast<device const char4*>(x2[b].qs) + xoff;
                int32_t dot = dp4a_char4(w0, q[0]) + dp4a_char4(w1, q[1]) + dp4a_char4(w2, q[2]) + dp4a_char4(w3, q[3]);
                acc2 = fma(dw * x2[b].d, float(dot), acc2);
            }
            if (r_cnt > 3) {
                device const char4* q = reinterpret_cast<device const char4*>(x3[b].qs) + xoff;
                int32_t dot = dp4a_char4(w0, q[0]) + dp4a_char4(w1, q[1]) + dp4a_char4(w2, q[2]) + dp4a_char4(w3, q[3]);
                acc3 = fma(dw * x3[b].d, float(dot), acc3);
            }
        }
    }

    acc0 = simd_sum(acc0);
    if (r_cnt > 1) acc1 = simd_sum(acc1);
    if (r_cnt > 2) acc2 = simd_sum(acc2);
    if (r_cnt > 3) acc3 = simd_sum(acc3);

    if (lane == 0u) {
        out_f32[ulong(r0) * ulong(out_dim) + ulong(o)] = acc0;
        if (r_cnt > 1) out_f32[ulong(r0 + 1) * ulong(out_dim) + ulong(o)] = acc1;
        if (r_cnt > 2) out_f32[ulong(r0 + 2) * ulong(out_dim) + ulong(o)] = acc2;
        if (r_cnt > 3) out_f32[ulong(r0 + 3) * ulong(out_dim) + ulong(o)] = acc3;
    }
}

// Fused SoA Q8_0 Gate + Up + SiLU SwiGLU: out[r, o] = silu(gate) * up
kernel void q8_0_soa_swiglu_preq_f32_kernel(
    device const uint8_t* w_gate_soa [[buffer(0)]],
    device const uint8_t* w_up_soa [[buffer(1)]],
    device const SmemQ8_1* x_q8_1 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant int32_t& rows [[buffer(4)]],
    constant int32_t& n_ff [[buffer(5)]],
    constant int32_t& in_dim [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t o = int32_t(tgp.x * 4u + warp);
    if (o >= n_ff) return;
    int32_t r = int32_t(tgp.y);
    if (r >= rows) return;

    int32_t n_blocks = in_dim >> 5;
    ulong qs_total = ulong(n_ff) * ulong(in_dim);
    device const int8_t* wg_qs = reinterpret_cast<device const int8_t*>(w_gate_soa) + ulong(o) * ulong(in_dim);
    device const uint16_t* wg_ds = reinterpret_cast<device const uint16_t*>(w_gate_soa + qs_total) + ulong(o) * ulong(n_blocks);
    device const int8_t* wu_qs = reinterpret_cast<device const int8_t*>(w_up_soa) + ulong(o) * ulong(in_dim);
    device const uint16_t* wu_ds = reinterpret_cast<device const uint16_t*>(w_up_soa + qs_total) + ulong(o) * ulong(n_blocks);
    device const SmemQ8_1* xq = x_q8_1 + ulong(r) * ulong(n_blocks);

    float g = simd_dot_q8_0_soa(wg_qs, wg_ds, xq, n_blocks, lane);
    float u = simd_dot_q8_0_soa(wu_qs, wu_ds, xq, n_blocks, lane);
    if (lane == 0u) {
        out_f32[ulong(r) * ulong(n_ff) + ulong(o)] = silu_f32(g) * u;
    }
}

// AoS Q8_0 (34 bytes per 32-element block: 2B fp16 d + 32B int8 qs) vs F32 or Q8_1
kernel void q8_0_aos_gemm_f32_kernel(
    device const uint8_t* w_q8_0 [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& out_dim [[buffer(4)]],
    constant int32_t& in_dim [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t o = int32_t(tgp.x * 4u + warp);
    if (o >= out_dim) return;
    int32_t r = int32_t(tgp.y);
    if (r >= rows) return;

    int32_t n_blocks = in_dim >> 5;
    device const uint8_t* w_row = w_q8_0 + ulong(o) * ulong(n_blocks) * 34ul;
    device const float* x_row = x_f32 + ulong(r) * ulong(in_dim);

    float acc = 0.0f;
    for (int32_t b = 0; b < n_blocks; ++b) {
        device const uint8_t* blk = w_row + ulong(b) * 34ul;
        uint16_t d_bits = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
        float dw = f16_to_f32(d_bits);
        int8_t q = int8_t(blk[2 + lane]);
        acc = fma(dw * float(q), x_row[(b << 5) + int32_t(lane)], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        out_f32[ulong(r) * ulong(out_dim) + ulong(o)] = acc;
    }
}

kernel void q8_0_aos_gemm_preq_f32_kernel(
    device const uint8_t* w_q8_0 [[buffer(0)]],
    device const SmemQ8_1* x_q8_1 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& out_dim [[buffer(4)]],
    constant int32_t& in_dim [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t o = int32_t(tgp.x * 4u + warp);
    if (o >= out_dim) return;
    int32_t r = int32_t(tgp.y);
    if (r >= rows) return;

    int32_t n_blocks = in_dim >> 5;
    device const uint8_t* w_row = w_q8_0 + ulong(o) * ulong(n_blocks) * 34ul;
    device const SmemQ8_1* xq = x_q8_1 + ulong(r) * ulong(n_blocks);

    float acc = 0.0f;
    for (int32_t b = 0; b < n_blocks; ++b) {
        device const uint8_t* blk = w_row + ulong(b) * 34ul;
        uint16_t d_bits = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
        float dw = f16_to_f32(d_bits);
        int32_t prod = int32_t(int8_t(blk[2 + lane])) * int32_t(xq[b].qs[lane]);
        acc = fma(dw * xq[b].d, float(prod), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        out_f32[ulong(r) * ulong(out_dim) + ulong(o)] = acc;
    }
}

// 4-row weight-reuse BF16 GEMV/GEMM: w_bf16[out_dim, in_dim] * x_f32[rows, in_dim] -> out_f32[rows, out_dim]
kernel void bf16_gemm_f32_kernel(
    device const uint16_t* w_bf16 [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& out_dim [[buffer(4)]],
    constant int32_t& in_dim [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t o = int32_t(tgp.x * 4u + warp);
    if (o >= out_dim) return;
    int32_t r0 = int32_t(tgp.y * 4u);
    int32_t r_cnt = min(4, rows - r0);
    if (r_cnt <= 0) return;

    device const uint16_t* w_row = w_bf16 + ulong(o) * ulong(in_dim);
    device const float* x0 = x_f32 + ulong(r0) * ulong(in_dim);
    device const float* x1 = x0 + ulong(in_dim);
    device const float* x2 = x1 + ulong(in_dim);
    device const float* x3 = x2 + ulong(in_dim);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    bool round_x_bf16 = (rows >= 16 && out_dim >= 16);
    for (int32_t c = int32_t(lane); c < in_dim; c += 32) {
        float w = bf16_to_f32(w_row[c]);
        float v0 = round_x_bf16 ? bf16_to_f32(f32_to_bf16_rn(x0[c])) : x0[c];
        acc0 = fma(w, v0, acc0);
        if (r_cnt > 1) {
            float v1 = round_x_bf16 ? bf16_to_f32(f32_to_bf16_rn(x1[c])) : x1[c];
            acc1 = fma(w, v1, acc1);
        }
        if (r_cnt > 2) {
            float v2 = round_x_bf16 ? bf16_to_f32(f32_to_bf16_rn(x2[c])) : x2[c];
            acc2 = fma(w, v2, acc2);
        }
        if (r_cnt > 3) {
            float v3 = round_x_bf16 ? bf16_to_f32(f32_to_bf16_rn(x3[c])) : x3[c];
            acc3 = fma(w, v3, acc3);
        }
    }
    acc0 = simd_sum(acc0);
    if (r_cnt > 1) acc1 = simd_sum(acc1);
    if (r_cnt > 2) acc2 = simd_sum(acc2);
    if (r_cnt > 3) acc3 = simd_sum(acc3);

    if (lane == 0u) {
        out_f32[ulong(r0) * ulong(out_dim) + ulong(o)] = acc0;
        if (r_cnt > 1) out_f32[ulong(r0 + 1) * ulong(out_dim) + ulong(o)] = acc1;
        if (r_cnt > 2) out_f32[ulong(r0 + 2) * ulong(out_dim) + ulong(o)] = acc2;
        if (r_cnt > 3) out_f32[ulong(r0 + 3) * ulong(out_dim) + ulong(o)] = acc3;
    }
}

kernel void f32_gemm_f32_kernel(
    device const float* w_f32 [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& out_dim [[buffer(4)]],
    constant int32_t& in_dim [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t o = int32_t(tgp.x * 4u + warp);
    if (o >= out_dim) return;
    int32_t r0 = int32_t(tgp.y * 4u);
    int32_t r_cnt = min(4, rows - r0);
    if (r_cnt <= 0) return;

    device const float* w_row = w_f32 + ulong(o) * ulong(in_dim);
    device const float* x0 = x_f32 + ulong(r0) * ulong(in_dim);
    device const float* x1 = x0 + ulong(in_dim);
    device const float* x2 = x1 + ulong(in_dim);
    device const float* x3 = x2 + ulong(in_dim);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int32_t c = int32_t(lane); c < in_dim; c += 32) {
        float w = w_row[c];
        acc0 = fma(w, x0[c], acc0);
        if (r_cnt > 1) acc1 = fma(w, x1[c], acc1);
        if (r_cnt > 2) acc2 = fma(w, x2[c], acc2);
        if (r_cnt > 3) acc3 = fma(w, x3[c], acc3);
    }
    acc0 = simd_sum(acc0);
    if (r_cnt > 1) acc1 = simd_sum(acc1);
    if (r_cnt > 2) acc2 = simd_sum(acc2);
    if (r_cnt > 3) acc3 = simd_sum(acc3);

    if (lane == 0u) {
        out_f32[ulong(r0) * ulong(out_dim) + ulong(o)] = acc0;
        if (r_cnt > 1) out_f32[ulong(r0 + 1) * ulong(out_dim) + ulong(o)] = acc1;
        if (r_cnt > 2) out_f32[ulong(r0 + 2) * ulong(out_dim) + ulong(o)] = acc2;
        if (r_cnt > 3) out_f32[ulong(r0 + 3) * ulong(out_dim) + ulong(o)] = acc3;
    }
}

// Fused Shared Expert 1-row Stage 1: SwiGLU(gate, up) -> shexp_h_buf + sigmoid(dot(w_gate_inp_bf16, x)) -> shexp_sig_buf
kernel void q8_0_soa_shexp_stage1_1row_kernel(
    device const uint8_t* w_gate_soa [[buffer(0)]],
    device const uint8_t* w_up_soa [[buffer(1)]],
    device const uint16_t* w_gate_inp_bf16 [[buffer(2)]],
    device const float* x_f32 [[buffer(3)]],
    device float* shexp_h_buf [[buffer(4)]],
    device float* shexp_sig_buf [[buffer(5)]],
    constant int32_t& n_ff [[buffer(6)]],
    constant int32_t& in_dim [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t idx = int32_t(tgp * 4u + warp);
    if (idx == n_ff) {
        float acc = 0.0f;
        for (int32_t c = int32_t(lane); c < in_dim; c += 32) {
            acc = fma(bf16_to_f32(w_gate_inp_bf16[c]), x_f32[c], acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            shexp_sig_buf[0] = 1.0f / (1.0f + exp(-acc));
        }
        return;
    }
    if (idx > n_ff) return;

    int32_t n_blocks = in_dim >> 5;
    ulong qs_total = ulong(n_ff) * ulong(in_dim);
    device const int8_t* wg_qs = reinterpret_cast<device const int8_t*>(w_gate_soa) + ulong(idx) * ulong(in_dim);
    device const uint16_t* wg_ds = reinterpret_cast<device const uint16_t*>(w_gate_soa + qs_total) + ulong(idx) * ulong(n_blocks);
    device const int8_t* wu_qs = reinterpret_cast<device const int8_t*>(w_up_soa) + ulong(idx) * ulong(in_dim);
    device const uint16_t* wu_ds = reinterpret_cast<device const uint16_t*>(w_up_soa + qs_total) + ulong(idx) * ulong(n_blocks);

    float g = simd_dot_q8_0_soa_f32(wg_qs, wg_ds, x_f32, n_blocks, lane);
    float u = simd_dot_q8_0_soa_f32(wu_qs, wu_ds, x_f32, n_blocks, lane);
    if (lane == 0u) {
        shexp_h_buf[idx] = silu_f32(g) * u;
    }
}

// Fused Shared Expert 1-row Stage 2: branch_out_inout[o] += shexp_sig_buf[0] * dot(w_down_soa[o], shexp_h_buf)
kernel void q8_0_soa_shexp_stage2_1row_kernel(
    device const uint8_t* w_down_soa [[buffer(0)]],
    device const float* shexp_h_buf [[buffer(1)]],
    device const float* shexp_sig_buf [[buffer(2)]],
    device float* branch_out_inout [[buffer(3)]],
    constant int32_t& out_dim [[buffer(4)]],
    constant int32_t& n_ff [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t o = int32_t(tgp * 4u + warp);
    if (o >= out_dim) return;
    int32_t n_blocks = n_ff >> 5;
    ulong qs_total = ulong(out_dim) * ulong(n_ff);
    device const int8_t* wd_qs = reinterpret_cast<device const int8_t*>(w_down_soa) + ulong(o) * ulong(n_ff);
    device const uint16_t* wd_ds = reinterpret_cast<device const uint16_t*>(w_down_soa + qs_total) + ulong(o) * ulong(n_blocks);
    float y = simd_dot_q8_0_soa_f32(wd_qs, wd_ds, shexp_h_buf, n_blocks, lane);
    if (lane == 0u) {
        branch_out_inout[o] += shexp_sig_buf[0] * y;
    }
}

// Fused Shared Expert Multi-Row Stage 1: SwiGLU(gate, up) -> quantized Q8_1 shexp_h_q8_buf + scalar gate sigmoid -> shexp_sig_buf
// Grid: (n_ff / 32 + 1, rows, 1), TG: 256 (8 simdgroups = 8 rows of n_ff per wave, 4 passes = 32 elems -> 1 Q8_1 block!)
kernel void q8_0_soa_shexp_stage1_multi_kernel(
    device const uint8_t* w_gate_soa [[buffer(0)]],
    device const uint8_t* w_up_soa [[buffer(1)]],
    device const uint16_t* w_gate_inp_bf16 [[buffer(2)]],
    device const SmemQ8_1* x_q8_1 [[buffer(3)]],
    device const float* x_f32 [[buffer(4)]],
    device SmemQ8_1* shexp_h_q8_buf [[buffer(5)]],
    device float* shexp_sig_buf [[buffer(6)]],
    constant int32_t& rows [[buffer(7)]],
    constant int32_t& n_ff [[buffer(8)]],
    constant int32_t& in_dim [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t r = int32_t(tgp.y);
    if (r >= rows) return;
    int32_t n_ff_blocks = n_ff >> 5;
    int32_t b_out = int32_t(tgp.x);
    uint warp = tid >> 5;
    uint lane = tid & 31u;

    if (b_out == n_ff_blocks) {
        if (warp == 0u) {
            device const float* x_row = x_f32 + ulong(r) * ulong(in_dim);
            float acc = 0.0f;
            for (int32_t c = int32_t(lane); c < in_dim; c += 32) {
                acc = fma(bf16_to_f32(w_gate_inp_bf16[c]), x_row[c], acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                shexp_sig_buf[r] = 1.0f / (1.0f + exp(-acc));
            }
        }
        return;
    }

    int32_t in_blocks = in_dim >> 5;
    ulong qs_total = ulong(n_ff) * ulong(in_dim);
    device const SmemQ8_1* xq = x_q8_1 + ulong(r) * ulong(in_blocks);

    threadgroup float s_vals[32];
    for (int32_t sub = 0; sub < 32; sub += 8) {
        int32_t o = (b_out << 5) + sub + int32_t(warp);
        device const int8_t* wg_qs = reinterpret_cast<device const int8_t*>(w_gate_soa) + ulong(o) * ulong(in_dim);
        device const uint16_t* wg_ds = reinterpret_cast<device const uint16_t*>(w_gate_soa + qs_total) + ulong(o) * ulong(in_blocks);
        device const int8_t* wu_qs = reinterpret_cast<device const int8_t*>(w_up_soa) + ulong(o) * ulong(in_dim);
        device const uint16_t* wu_ds = reinterpret_cast<device const uint16_t*>(w_up_soa + qs_total) + ulong(o) * ulong(in_blocks);

        float g = simd_dot_q8_0_soa(wg_qs, wg_ds, xq, in_blocks, lane);
        float u = simd_dot_q8_0_soa(wu_qs, wu_ds, xq, in_blocks, lane);
        if (lane == 0u) {
            s_vals[sub + int32_t(warp)] = silu_f32(g) * u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        float v = s_vals[lane];
        float amax = simd_max(fabs(v));
        float d = amax / 127.0f;
        float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t qi = clamp(int32_t(rint(v * inv_d)), -127, 127);
        device SmemQ8_1* dst = shexp_h_q8_buf + ulong(r) * ulong(n_ff_blocks) + ulong(b_out);
        dst->qs[lane] = int8_t(qi);
        if (lane == 0u) {
            dst->d = d;
        }
    }
}

// Fused Shared Expert Multi-Row Stage 2: branch_out_inout[r, o] += shexp_sig_buf[r] * dot(w_down_soa[o], shexp_h_q8[r])
kernel void q8_0_soa_shexp_stage2_multi_kernel(
    device const uint8_t* w_down_soa [[buffer(0)]],
    device const SmemQ8_1* shexp_h_q8_buf [[buffer(1)]],
    device const float* shexp_sig_buf [[buffer(2)]],
    device float* branch_out_inout [[buffer(3)]],
    constant int32_t& rows [[buffer(4)]],
    constant int32_t& out_dim [[buffer(5)]],
    constant int32_t& n_ff [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t o = int32_t(tgp.x * 4u + warp);
    if (o >= out_dim) return;
    int32_t r = int32_t(tgp.y);
    if (r >= rows) return;

    int32_t n_blocks = n_ff >> 5;
    ulong qs_total = ulong(out_dim) * ulong(n_ff);
    device const int8_t* wd_qs = reinterpret_cast<device const int8_t*>(w_down_soa) + ulong(o) * ulong(n_ff);
    device const uint16_t* wd_ds = reinterpret_cast<device const uint16_t*>(w_down_soa + qs_total) + ulong(o) * ulong(n_blocks);
    device const SmemQ8_1* xq = shexp_h_q8_buf + ulong(r) * ulong(n_blocks);

    float y = simd_dot_q8_0_soa(wd_qs, wd_ds, xq, n_blocks, lane);
    if (lane == 0u) {
        branch_out_inout[ulong(r) * ulong(out_dim) + ulong(o)] += shexp_sig_buf[r] * y;
    }
}

kernel void shared_expert_gate_add_kernel(
    device float* out_inout [[buffer(0)]],
    device const float* shexp_out [[buffer(1)]],
    device const float* gate_scalar [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& dim [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    int32_t r = int32_t(tgp.x);
    if (r >= rows) return;
    float g = 1.0f / (1.0f + exp(-gate_scalar[r]));
    int32_t c = int32_t(tgp.y * tg_size.x + tid);
    if (c < dim) {
        ulong idx = ulong(r) * ulong(dim) + ulong(c);
        out_inout[idx] += g * shexp_out[idx];
    }
}

kernel void silu_mul_f32_kernel(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int32_t i = int32_t(gid);
    if (i < n) {
        out[i] = silu_f32(gate[i]) * up[i];
    }
}

kernel void topk_logits_f32_kernel(
    device const float* logits [[buffer(0)]],
    device int32_t* out_ids [[buffer(1)]],
    device float* out_probs [[buffer(2)]],
    device float* out_entropy [[buffer(3)]],
    device float* out_margin [[buffer(4)]],
    constant int32_t& vocab [[buffer(5)]],
    constant int32_t& k [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    device const float* row = logits + ulong(r) * ulong(vocab);

    threadgroup float s_val[256];
    threadgroup int32_t s_idx[256];
    threadgroup float s_red[8];
    threadgroup float s_red2[8];
    threadgroup int32_t s_top_ids[64];
    threadgroup float s_top_vals[64];

    float lmax = -INFINITY;
    for (int32_t j = int32_t(tid); j < vocab; j += 256) {
        lmax = fmax(lmax, row[j]);
    }
    lmax = simd_max(lmax);
    if (lane == 0u) s_red[warp] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float m = (lane < 8u) ? s_red[lane] : -INFINITY;
        m = simd_max(m);
        if (lane == 0u) s_red[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = s_red[0];
    bool valid_max = isfinite(gmax);

    float lsum = 0.0f;
    float lwsum = 0.0f;
    if (valid_max) {
        for (int32_t j = int32_t(tid); j < vocab; j += 256) {
            float dx = row[j] - gmax;
            float e = exp(dx);
            lsum += e;
            if (e > 0.0f) lwsum = fma(dx, e, lwsum);
        }
    }
    lsum = simd_sum(lsum);
    lwsum = simd_sum(lwsum);
    if (lane == 0u) {
        s_red[warp] = lsum;
        s_red2[warp] = lwsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float s = (lane < 8u) ? s_red[lane] : 0.0f;
        float ws = (lane < 8u) ? s_red2[lane] : 0.0f;
        s = simd_sum(s);
        ws = simd_sum(ws);
        if (lane == 0u) {
            s_red[0] = s;
            s_red2[0] = ws;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z_sum = valid_max ? fmax(s_red[0], 1e-30f) : 1.0f;
    float inv_z = valid_max ? (1.0f / z_sum) : 0.0f;
    float exact_entropy = valid_max ? fmax(0.0f, log(z_sum) - s_red2[0] * inv_z) : 0.0f;

    for (int32_t step = 0; step < k; ++step) {
        float best_v = -INFINITY;
        int32_t best_i = 0x7fffffff;
        for (int32_t j = int32_t(tid); j < vocab; j += 256) {
            float v = row[j];
            if (v > best_v || (v == best_v && j < best_i)) {
                bool taken = false;
                for (int32_t p = 0; p < step; ++p) {
                    if (s_top_ids[p] == j) {
                        taken = true;
                        break;
                    }
                }
                if (!taken) {
                    best_v = v;
                    best_i = j;
                }
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1) {
            if (tid < stride) {
                float ov = s_val[tid + stride];
                int32_t oi = s_idx[tid + stride];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            s_top_ids[step] = s_idx[0];
            s_top_vals[step] = s_val[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (int32_t(tid) < k) {
        int32_t oi = s_top_ids[tid];
        float ov = s_top_vals[tid];
        float p = (valid_max && isfinite(ov)) ? (exp(ov - gmax) * inv_z) : 0.0f;
        out_ids[ulong(r) * ulong(k) + ulong(tid)] = (oi >= 0 && oi < vocab) ? oi : 0;
        out_probs[ulong(r) * ulong(k) + ulong(tid)] = p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        out_entropy[r] = exact_entropy;
        float p0 = (k >= 1) ? out_probs[ulong(r) * ulong(k) + 0] : 0.0f;
        float p1 = (k >= 2) ? out_probs[ulong(r) * ulong(k) + 1] : 0.0f;
        out_margin[r] = p0 - p1;
    }
}

kernel void platos_key_inject_kernel(
    device float* h_inout [[buffer(0)]],
    device const float* peer_proj [[buffer(1)]],
    device const float* gate_logit [[buffer(2)]],
    constant int32_t& dim [[buffer(3)]],
    constant float& g_max [[buffer(4)]],
    constant float& bias_g [[buffer(5)]],
    constant float& lambda_div [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    device float* h = h_inout + ulong(r) * ulong(dim);
    device const float* p = peer_proj + ulong(r) * ulong(dim);

    float dot = 0.0f, nh = 0.0f, np = 0.0f;
    for (int32_t c = int32_t(tid); c < dim; c += 256) {
        float hv = h[c];
        float pv = p[c];
        dot = fma(hv, pv, dot);
        nh = fma(hv, hv, nh);
        np = fma(pv, pv, np);
    }
    dot = simd_sum(dot);
    nh = simd_sum(nh);
    np = simd_sum(np);
    threadgroup float s_dot[8], s_nh[8], s_np[8], s_g;
    if (lane == 0u) {
        s_dot[warp] = dot;
        s_nh[warp] = nh;
        s_np[warp] = np;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float d_tot = 0.0f, nh_tot = 0.0f, np_tot = 0.0f;
        for (int w = 0; w < 8; ++w) {
            d_tot += s_dot[w];
            nh_tot += s_nh[w];
            np_tot += s_np[w];
        }
        float cos_sim = (nh_tot > 0.0f && np_tot > 0.0f)
            ? fmin(1.0f, fmax(-1.0f, d_tot * rsqrt(nh_tot) * rsqrt(np_tot)))
            : 0.0f;
        if (cos_sim < -1e-4f) {
            s_g = 0.0f;
        } else {
            float pos_cos = fmax(0.0f, cos_sim);
            float div_damp = fmax(0.0f, 1.0f - lambda_div * pos_cos * pos_cos);
            float sig = 1.0f / (1.0f + exp(-(gate_logit[r] + bias_g)));
            s_g = g_max * sig * div_damp;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = s_g;
    for (int32_t c = int32_t(tid); c < dim; c += 256) {
        h[c] = fma(g, p[c], h[c]);
    }
}
