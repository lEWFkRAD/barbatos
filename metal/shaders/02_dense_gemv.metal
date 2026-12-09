// ============================================================================
// Dense, Embedding, RMSNorm, Q8_1 Quant, Q8_0 SoA/AoS, BF16/F32 GEMM (fast-math)
// ============================================================================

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

// Fused RMSNorm -> optional F32 output + optional Q8_1 output (supports out == nullptr!)
// Grid: (rows, 1, 1), TG: 256 (8 warps; each warp quantizes complete 32-elem Q8_1 blocks in registers!)
kernel void rmsnorm_q8_fused_kernel(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    device SmemQ8_1* out_q8 [[buffer(3)]],
    constant int32_t& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint32_t& has_w [[buffer(6)]],
    constant uint32_t& has_f32 [[buffer(7)]],
    constant uint32_t& has_q8 [[buffer(8)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    device const float* src = x + ulong(r) * ulong(dim);
    device float* dst = out_f32 + ulong(r) * ulong(dim);
    float ss = 0.0f;
    for (int32_t c = int32_t(tid); c < dim; c += 256) {
        float v = src[c];
        ss = fma(v, v, ss);
    }
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    ss = simd_sum(ss);
    threadgroup float red[8];
    if (lane == 0u) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float total = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];

    int32_t n_blocks = dim >> 5;
    device SmemQ8_1* q_dst = out_q8 + ulong(r) * ulong(n_blocks);
    for (int32_t b = int32_t(warp); b < n_blocks; b += 8) {
        int32_t c = (b << 5) + int32_t(lane);
        float y = src[c] * inv * ((has_w != 0u) ? w[c] : 1.0f);
        if (has_f32 != 0u) dst[c] = y;
        if (has_q8 != 0u) {
            float amax = simd_max(fabs(y));
            float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            int32_t qi = clamp(int32_t(rint(y * inv_d)), -127, 127);
            q_dst[b].qs[lane] = int8_t(qi);
            if (lane == 0u) q_dst[b].d = d;
        }
    }
    if (has_f32 != 0u) {
        int32_t rem_start = n_blocks << 5;
        for (int32_t c = rem_start + int32_t(tid); c < dim; c += 256) {
            dst[c] = src[c] * inv * ((has_w != 0u) ? w[c] : 1.0f);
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

// Fast 1-row Q8_0 SoA GEMV (4 output rows per warp = 16 rows/TG, 128-bit int4 loads, native half scale).
// Grid: ((out_dim + 15)/16, 1, 1), TG: 128
kernel void q8_0_soa_gemv_1row_kernel(
    device const uint8_t* w_soa [[buffer(0)]],
    device const SmemQ8_1* x_q8_1 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& out_dim [[buffer(3)]],
    constant int32_t& in_dim [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t o0 = int32_t(tgp * 16u + warp * 4u);
    if (o0 >= out_dim) return;
    int32_t rem = min(4, out_dim - o0);

    int32_t n_blocks = in_dim >> 5;
    ulong row16 = ulong(in_dim >> 4);
    ulong qs_total = ulong(out_dim) * ulong(in_dim);
    device const int4* wq0 = reinterpret_cast<device const int4*>(w_soa + ulong(o0) * ulong(in_dim));
    device const half* wd0 = reinterpret_cast<device const half*>(w_soa + qs_total) + ulong(o0) * ulong(n_blocks);
    device const int4* wq1 = (rem > 1) ? (wq0 + row16) : wq0;
    device const half* wd1 = (rem > 1) ? (wd0 + ulong(n_blocks)) : wd0;
    device const int4* wq2 = (rem > 2) ? (wq0 + row16 * 2ul) : wq0;
    device const half* wd2 = (rem > 2) ? (wd0 + ulong(n_blocks) * 2ul) : wd0;
    device const int4* wq3 = (rem > 3) ? (wq0 + row16 * 3ul) : wq0;
    device const half* wd3 = (rem > 3) ? (wd0 + ulong(n_blocks) * 3ul) : wd0;

    uint sub_blk = lane >> 1;
    uint half_b = lane & 1u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
        int32_t b = b0 + int32_t(sub_blk);
        if (b < n_blocks) {
            int4 xv = reinterpret_cast<device const int4*>(x_q8_1[b].qs)[half_b];
            half4 x0 = half4(as_type<char4>(xv.x)) * half(0.0078125h);
            half4 x1 = half4(as_type<char4>(xv.y)) * half(0.0078125h);
            half4 x2 = half4(as_type<char4>(xv.z)) * half(0.0078125h);
            half4 x3 = half4(as_type<char4>(xv.w)) * half(0.0078125h);
            float dx = x_q8_1[b].d * 128.0f;
            ulong idx16 = (ulong(b) << 1) | ulong(half_b);

            int4 w0 = wq0[idx16];
            half d0 = (dot(half4(as_type<char4>(w0.x)), x0) + dot(half4(as_type<char4>(w0.y)), x1))
                    + (dot(half4(as_type<char4>(w0.z)), x2) + dot(half4(as_type<char4>(w0.w)), x3));
            acc0 = fma(float(wd0[b]) * dx, float(d0), acc0);

            if (rem > 1) {
                int4 w1 = wq1[idx16];
                half d1 = (dot(half4(as_type<char4>(w1.x)), x0) + dot(half4(as_type<char4>(w1.y)), x1))
                        + (dot(half4(as_type<char4>(w1.z)), x2) + dot(half4(as_type<char4>(w1.w)), x3));
                acc1 = fma(float(wd1[b]) * dx, float(d1), acc1);
            }
            if (rem > 2) {
                int4 w2 = wq2[idx16];
                half d2 = (dot(half4(as_type<char4>(w2.x)), x0) + dot(half4(as_type<char4>(w2.y)), x1))
                        + (dot(half4(as_type<char4>(w2.z)), x2) + dot(half4(as_type<char4>(w2.w)), x3));
                acc2 = fma(float(wd2[b]) * dx, float(d2), acc2);
            }
            if (rem > 3) {
                int4 w3 = wq3[idx16];
                half d3 = (dot(half4(as_type<char4>(w3.x)), x0) + dot(half4(as_type<char4>(w3.y)), x1))
                        + (dot(half4(as_type<char4>(w3.z)), x2) + dot(half4(as_type<char4>(w3.w)), x3));
                acc3 = fma(float(wd3[b]) * dx, float(d3), acc3);
            }
        }
    }
    acc0 = simd_sum(acc0);
    if (rem > 1) acc1 = simd_sum(acc1);
    if (rem > 2) acc2 = simd_sum(acc2);
    if (rem > 3) acc3 = simd_sum(acc3);
    if (lane == 0u) {
        out_f32[o0] = acc0;
        if (rem > 1) out_f32[o0 + 1] = acc1;
        if (rem > 2) out_f32[o0 + 2] = acc2;
        if (rem > 3) out_f32[o0 + 3] = acc3;
    }
}

// 64x64 mixed-precision simdgroup_half8x8 -> float8x8 tiled SoA Q8_0 GEMM (Prefill, rows >= 16)
// Grid: ((out_dim + 63)/64, (rows + 63)/64, 1), TG: 128 (4 simdgroups, each 32x32)
kernel void q8_0_soa_gemm_preq_mma64_kernel(
    device const uint8_t* w_soa [[buffer(0)]],
    device const SmemQ8_1* x_q8_1 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& out_dim [[buffer(4)]],
    constant int32_t& in_dim [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t o_base = int32_t(tgp.x) * 64;
    int32_t r_base = int32_t(tgp.y) * 64;
    if (o_base >= out_dim || r_base >= rows) return;

    int32_t n_blocks = in_dim >> 5;
    ulong qs_total = ulong(out_dim) * ulong(in_dim);
    device const char4* w_qs4 = reinterpret_cast<device const char4*>(w_soa);
    device const uint16_t* w_ds = reinterpret_cast<device const uint16_t*>(w_soa + qs_total);

    union Mma64Smem {
        struct {
            half sA[64][36];
            half sB[64][36];
        } k;
        float sEpi[32][36];
    };
    threadgroup Mma64Smem smem;

    uint warp = tid >> 5;
    uint sg_m = (warp >> 1) * 32u;
    uint sg_n = (warp & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    for (int im = 0; im < 4; ++im) {
        for (int in = 0; in < 4; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    int32_t row_l = int32_t(tid >> 1);
    int32_t half_b = int32_t(tid & 1u);
    int32_t col0 = half_b * 16;
    ulong xoff4 = ulong(half_b) * 4ul;

    int32_t r_idx = r_base + row_l;
    int32_t o_idx = o_base + row_l;
    bool r_valid = r_idx < rows;
    bool o_valid = o_idx < out_dim;

    device const SmemQ8_1* x_row = r_valid ? (x_q8_1 + ulong(r_idx) * ulong(n_blocks)) : nullptr;
    device const char4* wq_row = o_valid ? (w_qs4 + ulong(o_idx) * ulong(in_dim >> 2)) : nullptr;
    device const uint16_t* wd_row = o_valid ? (w_ds + ulong(o_idx) * ulong(n_blocks)) : nullptr;

    for (int32_t b = 0; b < n_blocks; ++b) {
        if (r_valid) {
            half hdx = half(x_row[b].d);
            device const char4* q = reinterpret_cast<device const char4*>(x_row[b].qs) + xoff4;
            for (int k = 0; k < 4; ++k) {
                *reinterpret_cast<threadgroup half4*>(&smem.k.sA[row_l][col0 + k * 4]) = half4(q[k]) * hdx;
            }
        } else {
            for (int k = 0; k < 4; ++k) {
                *reinterpret_cast<threadgroup half4*>(&smem.k.sA[row_l][col0 + k * 4]) = half4(0.0h);
            }
        }

        if (o_valid) {
            half hdw = as_type<half>(wd_row[b]);
            device const char4* w = wq_row + ulong(b) * 8ul + xoff4;
            for (int k = 0; k < 4; ++k) {
                *reinterpret_cast<threadgroup half4*>(&smem.k.sB[row_l][col0 + k * 4]) = half4(w[k]) * hdw;
            }
        } else {
            for (int k = 0; k < 4; ++k) {
                *reinterpret_cast<threadgroup half4*>(&smem.k.sB[row_l][col0 + k * 4]) = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, a2, a3;
            simdgroup_half8x8 b0, b1, b2, b3;
            simdgroup_load(a0, &smem.k.sA[sg_m + 0][ks], 36);
            simdgroup_load(a1, &smem.k.sA[sg_m + 8][ks], 36);
            simdgroup_load(a2, &smem.k.sA[sg_m + 16][ks], 36);
            simdgroup_load(a3, &smem.k.sA[sg_m + 24][ks], 36);
            simdgroup_load(b0, &smem.k.sB[sg_n + 0][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b1, &smem.k.sB[sg_n + 8][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b2, &smem.k.sB[sg_n + 16][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b3, &smem.k.sB[sg_n + 24][ks], 36, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);

            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);

            simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]);
            simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]);
            simdgroup_multiply_accumulate(acc[2][2], a2, b2, acc[2][2]);
            simdgroup_multiply_accumulate(acc[2][3], a2, b3, acc[2][3]);

            simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]);
            simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]);
            simdgroup_multiply_accumulate(acc[3][2], a3, b2, acc[3][2]);
            simdgroup_multiply_accumulate(acc[3][3], a3, b3, acc[3][3]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r_base + 64 <= rows && o_base + 64 <= out_dim) {
        for (int im = 0; im < 4; ++im) {
            for (int in = 0; in < 4; ++in) {
                device float* dst = out_f32 + ulong(r_base + int32_t(sg_m) + im * 8) * ulong(out_dim)
                                            + ulong(o_base + int32_t(sg_n) + in * 8);
                simdgroup_store(acc[im][in], dst, ulong(out_dim));
            }
        }
    } else {
        for (uint w = 0u; w < 4u; ++w) {
            if (warp == w) {
                for (int im = 0; im < 4; ++im) {
                    for (int in = 0; in < 4; ++in) {
                        simdgroup_store(acc[im][in], &smem.sEpi[im * 8][in * 8], 36);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int32_t wm = int32_t((w >> 1) * 32u);
            int32_t wn = int32_t((w & 1u) * 32u);
            int32_t er = int32_t(tid >> 2);
            int32_t ec = int32_t(tid & 3u) * 8;
            if (r_base + wm + er < rows) {
                device float* dst = out_f32 + ulong(r_base + wm + er) * ulong(out_dim) + ulong(o_base + wn);
                for (int k = 0; k < 8; ++k) {
                    if (o_base + wn + ec + k < out_dim) dst[ec + k] = smem.sEpi[er][ec + k];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 8x64 mixed-precision simdgroup_half8x8 -> float8x8 tiled SoA Q8_0 GEMM for wide out_dim (LM_HEAD!)
// Grid: ((out_dim + 63)/64, (rows + 7)/8, 1), TG: 128 (4 simdgroups, each 8x16)
kernel void q8_0_soa_gemm_preq_8row64_kernel(
    device const uint8_t* w_soa [[buffer(0)]],
    device const SmemQ8_1* x_q8_1 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& out_dim [[buffer(4)]],
    constant int32_t& in_dim [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t o_base = int32_t(tgp.x) * 64;
    int32_t r_base = int32_t(tgp.y) * 8;
    if (o_base >= out_dim || r_base >= rows) return;

    int32_t n_blocks = in_dim >> 5;
    ulong qs_total = ulong(out_dim) * ulong(in_dim);
    device const char4* w_qs4 = reinterpret_cast<device const char4*>(w_soa);
    device const uint16_t* w_ds = reinterpret_cast<device const uint16_t*>(w_soa + qs_total);

    uint warp = tid >> 5;
    uint sg_n = warp * 16u;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int32_t b_row = int32_t(tid >> 1);
    int32_t half_b = int32_t(tid & 1u);
    int32_t col0 = half_b * 16;

    int32_t o_idx = o_base + b_row;
    bool o_valid = o_idx < out_dim;
    device const int4* wq_row16 = o_valid ? reinterpret_cast<device const int4*>(w_qs4 + ulong(o_idx) * ulong(in_dim >> 2)) : nullptr;
    device const half* wd_row = o_valid ? reinterpret_cast<device const half*>(w_ds + ulong(o_idx) * ulong(n_blocks)) : nullptr;

    int32_t a_row = int32_t(tid >> 3);
    int32_t a_q = int32_t(tid & 7u);
    int32_t r_idx = r_base + a_row;
    bool a_active = (tid < 64u);
    bool r_valid = a_active && (r_idx < rows);
    device const SmemQ8_1* x_row = r_valid ? (x_q8_1 + ulong(r_idx) * ulong(n_blocks)) : nullptr;

    threadgroup half sA[8][36];
    threadgroup half sB[64][36];

    for (int32_t b = 0; b < n_blocks; ++b) {
        if (a_active) {
            if (r_valid) {
                half hdx = half(x_row[b].d);
                char4 c4 = reinterpret_cast<device const char4*>(x_row[b].qs)[a_q];
                *reinterpret_cast<threadgroup half4*>(&sA[a_row][a_q * 4]) = half4(c4) * hdx;
            } else {
                *reinterpret_cast<threadgroup half4*>(&sA[a_row][a_q * 4]) = half4(0.0h);
            }
        }
        if (o_valid) {
            half hdw = wd_row[b];
            int4 wv = wq_row16[(ulong(b) << 1) | ulong(half_b)];
            *reinterpret_cast<threadgroup half4*>(&sB[b_row][col0 + 0]) = half4(as_type<char4>(wv.x)) * hdw;
            *reinterpret_cast<threadgroup half4*>(&sB[b_row][col0 + 4]) = half4(as_type<char4>(wv.y)) * hdw;
            *reinterpret_cast<threadgroup half4*>(&sB[b_row][col0 + 8]) = half4(as_type<char4>(wv.z)) * hdw;
            *reinterpret_cast<threadgroup half4*>(&sB[b_row][col0 + 12]) = half4(as_type<char4>(wv.w)) * hdw;
        } else {
            for (int k = 0; k < 4; ++k) {
                *reinterpret_cast<threadgroup half4*>(&sB[b_row][col0 + k * 4]) = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 ma, mb0, mb1;
            simdgroup_load(ma, &sA[0][ks], 36);
            simdgroup_load(mb0, &sB[sg_n + 0][ks], 36, ulong2(0, 0), true);
            simdgroup_load(mb1, &sB[sg_n + 8][ks], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r_base + 8 <= rows && o_base + 64 <= out_dim) {
        device float* dst0 = out_f32 + ulong(r_base) * ulong(out_dim) + ulong(o_base + int32_t(sg_n));
        simdgroup_store(acc0, dst0, ulong(out_dim));
        simdgroup_store(acc1, dst0 + 8ul, ulong(out_dim));
    } else {
        threadgroup float sOut[8][68];
        simdgroup_store(acc0, &sOut[0][sg_n + 0u], 68);
        simdgroup_store(acc1, &sOut[0][sg_n + 8u], 68);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int32_t out_r = int32_t(tid >> 4);
        int32_t out_c = int32_t(tid & 15u) * 4;
        if (r_base + out_r < rows) {
            device float* dst = out_f32 + ulong(r_base + out_r) * ulong(out_dim) + ulong(o_base);
            for (int k = 0; k < 4; ++k) {
                if (o_base + out_c + k < out_dim) dst[out_c + k] = sOut[out_r][out_c + k];
            }
        }
    }
}

// 8x32 mixed-precision simdgroup_half8x8 -> float8x8 tiled SoA Q8_0 GEMM (K_STEP=64, 2x fewer barriers!)
// Grid: ((out_dim + 31)/32, (rows + 7)/8, 1), TG: 128 (4 simdgroups, each 8x8)
kernel void q8_0_soa_gemm_preq_8row_kernel(
    device const uint8_t* w_soa [[buffer(0)]],
    device const SmemQ8_1* x_q8_1 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& out_dim [[buffer(4)]],
    constant int32_t& in_dim [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t o_base = int32_t(tgp.x) * 32;
    int32_t r_base = int32_t(tgp.y) * 8;
    if (o_base >= out_dim || r_base >= rows) return;

    int32_t n_blocks = in_dim >> 5;
    ulong qs_total = ulong(out_dim) * ulong(in_dim);
    device const char4* w_qs4 = reinterpret_cast<device const char4*>(w_soa);
    device const uint16_t* w_ds = reinterpret_cast<device const uint16_t*>(w_soa + qs_total);

    threadgroup half sA[8][68];
    threadgroup half sB[32][68];

    uint warp = tid >> 5;
    uint sg_n = warp * 8u;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 128 threads load sA[8][64]: 1 char4 per thread!
    int32_t a_row = int32_t(tid >> 4);    // 0..7
    int32_t a_q16 = int32_t(tid & 15u);   // 0..15 (0..7 -> blk b, 8..15 -> blk b+1)
    int32_t a_blk_off = a_q16 >> 3;       // 0 or 1
    int32_t a_q = a_q16 & 7;              // 0..7
    int32_t a_col = a_q16 * 4;            // 0..60
    int32_t r_idx = r_base + a_row;
    bool r_valid = r_idx < rows;
    device const SmemQ8_1* x_row = r_valid ? (x_q8_1 + ulong(r_idx) * ulong(n_blocks)) : nullptr;

    // 128 threads load sB[32][64]: 4 char4s (16 bytes) per thread!
    int32_t b_row = int32_t(tid >> 2);    // 0..31
    int32_t b_chunk = int32_t(tid & 3u);  // 0,1 -> blk b; 2,3 -> blk b+1
    int32_t b_blk_off = b_chunk >> 1;     // 0 or 1
    int32_t b_half = b_chunk & 1;         // 0 or 1
    int32_t b_col = b_chunk * 16;         // 0, 16, 32, 48
    ulong b_xoff4 = ulong(b_half) * 4ul;
    int32_t o_idx = o_base + b_row;
    bool o_valid = o_idx < out_dim;
    device const char4* wq_row = o_valid ? (w_qs4 + ulong(o_idx) * ulong(in_dim >> 2)) : nullptr;
    device const uint16_t* wd_row = o_valid ? (w_ds + ulong(o_idx) * ulong(n_blocks)) : nullptr;

    for (int32_t b = 0; b < n_blocks; b += 2) {
        int32_t ba = b + a_blk_off;
        if (r_valid && ba < n_blocks) {
            float dx = x_row[ba].d;
            char4 c4 = reinterpret_cast<device const char4*>(x_row[ba].qs)[a_q];
            sA[a_row][a_col + 0] = half(float(c4.x) * dx);
            sA[a_row][a_col + 1] = half(float(c4.y) * dx);
            sA[a_row][a_col + 2] = half(float(c4.z) * dx);
            sA[a_row][a_col + 3] = half(float(c4.w) * dx);
        } else {
            sA[a_row][a_col + 0] = half(0.0f); sA[a_row][a_col + 1] = half(0.0f);
            sA[a_row][a_col + 2] = half(0.0f); sA[a_row][a_col + 3] = half(0.0f);
        }

        int32_t bb = b + b_blk_off;
        if (o_valid && bb < n_blocks) {
            float dw = f16_to_f32(wd_row[bb]);
            device const char4* w = wq_row + ulong(bb) * 8ul + b_xoff4;
            for (int k = 0; k < 4; ++k) {
                char4 c4 = w[k];
                int32_t cc = b_col + k * 4;
                sB[b_row][cc + 0] = half(float(c4.x) * dw);
                sB[b_row][cc + 1] = half(float(c4.y) * dw);
                sB[b_row][cc + 2] = half(float(c4.z) * dw);
                sB[b_row][cc + 3] = half(float(c4.w) * dw);
            }
        } else {
            for (int k = 0; k < 16; ++k) sB[b_row][b_col + k] = half(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 64; ks += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sA[0][ks], 68);
            simdgroup_load(mb, &sB[sg_n][ks], 68, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r_base + 8 <= rows && o_base + 32 <= out_dim) {
        device float* dst0 = out_f32 + ulong(r_base) * ulong(out_dim) + ulong(o_base + int32_t(sg_n));
        simdgroup_store(acc, dst0, ulong(out_dim));
    } else {
        threadgroup float sOut[8][36];
        simdgroup_store(acc, &sOut[0][sg_n], 36);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int32_t out_r = int32_t(tid >> 4);
        int32_t out_c = int32_t(tid & 15u) * 2;
        if (r_base + out_r < rows) {
            device float* dst = out_f32 + ulong(r_base + out_r) * ulong(out_dim) + ulong(o_base);
            if (o_base + out_c + 0 < out_dim) dst[out_c + 0] = sOut[out_r][out_c + 0];
            if (o_base + out_c + 1 < out_dim) dst[out_c + 1] = sOut[out_r][out_c + 1];
        }
    }
}

struct Q6GemmDesc {
    int32_t d[6];
    int32_t tile_off[7];
    int32_t rows;
    int32_t in_dim;
};

// Fused 6-projection SoA Q8_0 GEMV for 1-row decode (eliminates 5 launches + small-proj bubbles!)
// Grid: (total_tiles_16, 1, 1), TG: 128 (4 warps x 4 outputs/warp = 16 outputs/TG, 128-bit int4 loads)
kernel void q8_0_soa_gemm_q6_preq_1row_kernel(
    device const uint8_t* w0 [[buffer(0)]],
    device const uint8_t* w1 [[buffer(1)]],
    device const uint8_t* w2 [[buffer(2)]],
    device const uint8_t* w3 [[buffer(3)]],
    device const uint8_t* w4 [[buffer(4)]],
    device const uint8_t* w5 [[buffer(5)]],
    device float* out0 [[buffer(6)]],
    device float* out1 [[buffer(7)]],
    device float* out2 [[buffer(8)]],
    device float* out3 [[buffer(9)]],
    device float* out4 [[buffer(10)]],
    device float* out5 [[buffer(11)]],
    device const SmemQ8_1* x_q8_1 [[buffer(12)]],
    constant Q6GemmDesc& desc [[buffer(13)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t tx = int32_t(tgp);
    int32_t m = 0;
    for (int32_t i = 0; i < 6; ++i) {
        if (tx < desc.tile_off[i + 1]) { m = i; break; }
    }
    int32_t out_dim = desc.d[m];
    int32_t in_dim = desc.in_dim;
    device const uint8_t* w_soa = (m == 0) ? w0 : (m == 1) ? w1 : (m == 2) ? w2 : (m == 3) ? w3 : (m == 4) ? w4 : w5;
    device float* out_f32 = (m == 0) ? out0 : (m == 1) ? out1 : (m == 2) ? out2 : (m == 3) ? out3 : (m == 4) ? out4 : out5;

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t local_tx = tx - desc.tile_off[m];
    int32_t o0 = local_tx * 16 + int32_t(warp) * 4;
    if (o0 >= out_dim) return;
    int32_t rem = min(4, out_dim - o0);

    int32_t n_blocks = in_dim >> 5;
    ulong row16 = ulong(in_dim >> 4);
    ulong qs_total = ulong(out_dim) * ulong(in_dim);
    device const int4* wq0 = reinterpret_cast<device const int4*>(w_soa + ulong(o0) * ulong(in_dim));
    device const half* wd0 = reinterpret_cast<device const half*>(w_soa + qs_total) + ulong(o0) * ulong(n_blocks);
    device const int4* wq1 = (rem > 1) ? (wq0 + row16) : wq0;
    device const half* wd1 = (rem > 1) ? (wd0 + ulong(n_blocks)) : wd0;
    device const int4* wq2 = (rem > 2) ? (wq0 + row16 * 2ul) : wq0;
    device const half* wd2 = (rem > 2) ? (wd0 + ulong(n_blocks) * 2ul) : wd0;
    device const int4* wq3 = (rem > 3) ? (wq0 + row16 * 3ul) : wq0;
    device const half* wd3 = (rem > 3) ? (wd0 + ulong(n_blocks) * 3ul) : wd0;

    uint sub_blk = lane >> 1;
    uint half_b = lane & 1u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
        int32_t b = b0 + int32_t(sub_blk);
        if (b < n_blocks) {
            int4 xv = reinterpret_cast<device const int4*>(x_q8_1[b].qs)[half_b];
            half4 x0 = half4(as_type<char4>(xv.x)) * half(0.0078125h);
            half4 x1 = half4(as_type<char4>(xv.y)) * half(0.0078125h);
            half4 x2 = half4(as_type<char4>(xv.z)) * half(0.0078125h);
            half4 x3 = half4(as_type<char4>(xv.w)) * half(0.0078125h);
            float dx = x_q8_1[b].d * 128.0f;
            ulong idx16 = (ulong(b) << 1) | ulong(half_b);

            int4 v0 = wq0[idx16];
            half d0 = (dot(half4(as_type<char4>(v0.x)), x0) + dot(half4(as_type<char4>(v0.y)), x1))
                    + (dot(half4(as_type<char4>(v0.z)), x2) + dot(half4(as_type<char4>(v0.w)), x3));
            acc0 = fma(float(wd0[b]) * dx, float(d0), acc0);

            if (rem > 1) {
                int4 v1 = wq1[idx16];
                half d1 = (dot(half4(as_type<char4>(v1.x)), x0) + dot(half4(as_type<char4>(v1.y)), x1))
                        + (dot(half4(as_type<char4>(v1.z)), x2) + dot(half4(as_type<char4>(v1.w)), x3));
                acc1 = fma(float(wd1[b]) * dx, float(d1), acc1);
            }
            if (rem > 2) {
                int4 v2 = wq2[idx16];
                half d2 = (dot(half4(as_type<char4>(v2.x)), x0) + dot(half4(as_type<char4>(v2.y)), x1))
                        + (dot(half4(as_type<char4>(v2.z)), x2) + dot(half4(as_type<char4>(v2.w)), x3));
                acc2 = fma(float(wd2[b]) * dx, float(d2), acc2);
            }
            if (rem > 3) {
                int4 v3 = wq3[idx16];
                half d3 = (dot(half4(as_type<char4>(v3.x)), x0) + dot(half4(as_type<char4>(v3.y)), x1))
                        + (dot(half4(as_type<char4>(v3.z)), x2) + dot(half4(as_type<char4>(v3.w)), x3));
                acc3 = fma(float(wd3[b]) * dx, float(d3), acc3);
            }
        }
    }
    acc0 = simd_sum(acc0);
    if (rem > 1) acc1 = simd_sum(acc1);
    if (rem > 2) acc2 = simd_sum(acc2);
    if (rem > 3) acc3 = simd_sum(acc3);
    if (lane == 0u) {
        out_f32[o0] = acc0;
        if (rem > 1) out_f32[o0 + 1] = acc1;
        if (rem > 2) out_f32[o0 + 2] = acc2;
        if (rem > 3) out_f32[o0 + 3] = acc3;
    }
}

// Fused 6-projection 8x64 half8x8 MMA SoA Q8_0 GEMM for verify (rows = 5..15, 1 single launch!)
// Grid: (total_tiles_64, (rows + 7)/8, 1), TG: 128 (4 simdgroups, each 8x16 -> 2x fewer sA reads!)
kernel void q8_0_soa_gemm_q6_preq_8row_kernel(
    device const uint8_t* w0 [[buffer(0)]],
    device const uint8_t* w1 [[buffer(1)]],
    device const uint8_t* w2 [[buffer(2)]],
    device const uint8_t* w3 [[buffer(3)]],
    device const uint8_t* w4 [[buffer(4)]],
    device const uint8_t* w5 [[buffer(5)]],
    device float* out0 [[buffer(6)]],
    device float* out1 [[buffer(7)]],
    device float* out2 [[buffer(8)]],
    device float* out3 [[buffer(9)]],
    device float* out4 [[buffer(10)]],
    device float* out5 [[buffer(11)]],
    device const SmemQ8_1* x_q8_1 [[buffer(12)]],
    constant Q6GemmDesc& desc [[buffer(13)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t tx = int32_t(tgp.x);
    int32_t m = 0;
    for (int32_t i = 0; i < 6; ++i) {
        if (tx < desc.tile_off[i + 1]) { m = i; break; }
    }
    int32_t rows = desc.rows;
    int32_t out_dim = desc.d[m];
    int32_t in_dim = desc.in_dim;
    device const uint8_t* w_soa = (m == 0) ? w0 : (m == 1) ? w1 : (m == 2) ? w2 : (m == 3) ? w3 : (m == 4) ? w4 : w5;
    device float* out_f32 = (m == 0) ? out0 : (m == 1) ? out1 : (m == 2) ? out2 : (m == 3) ? out3 : (m == 4) ? out4 : out5;

    int32_t o_base = (tx - desc.tile_off[m]) * 64;
    int32_t r_base = int32_t(tgp.y) * 8;
    if (o_base >= out_dim || r_base >= rows) return;

    int32_t n_blocks = in_dim >> 5;
    ulong qs_total = ulong(out_dim) * ulong(in_dim);
    device const char4* w_qs4 = reinterpret_cast<device const char4*>(w_soa);
    device const uint16_t* w_ds = reinterpret_cast<device const uint16_t*>(w_soa + qs_total);

    uint warp = tid >> 5;
    uint sg_n = warp * 16u;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int32_t b_row = int32_t(tid >> 1);
    int32_t half_b = int32_t(tid & 1u);
    int32_t col0 = half_b * 16;

    int32_t o_idx = o_base + b_row;
    bool o_valid = o_idx < out_dim;
    device const int4* wq_row16 = o_valid ? reinterpret_cast<device const int4*>(w_qs4 + ulong(o_idx) * ulong(in_dim >> 2)) : nullptr;
    device const half* wd_row = o_valid ? reinterpret_cast<device const half*>(w_ds + ulong(o_idx) * ulong(n_blocks)) : nullptr;

    int32_t a_row = int32_t(tid >> 3);
    int32_t a_q = int32_t(tid & 7u);
    int32_t r_idx = r_base + a_row;
    bool a_active = (tid < 64u);
    bool r_valid = a_active && (r_idx < rows);
    device const SmemQ8_1* x_row = r_valid ? (x_q8_1 + ulong(r_idx) * ulong(n_blocks)) : nullptr;

    threadgroup half sA[8][36];
    threadgroup half sB[64][36];

    for (int32_t b = 0; b < n_blocks; ++b) {
        if (a_active) {
            if (r_valid) {
                half hdx = half(x_row[b].d);
                char4 c4 = reinterpret_cast<device const char4*>(x_row[b].qs)[a_q];
                *reinterpret_cast<threadgroup half4*>(&sA[a_row][a_q * 4]) = half4(c4) * hdx;
            } else {
                *reinterpret_cast<threadgroup half4*>(&sA[a_row][a_q * 4]) = half4(0.0h);
            }
        }
        if (o_valid) {
            half hdw = wd_row[b];
            int4 wv = wq_row16[(ulong(b) << 1) | ulong(half_b)];
            *reinterpret_cast<threadgroup half4*>(&sB[b_row][col0 + 0]) = half4(as_type<char4>(wv.x)) * hdw;
            *reinterpret_cast<threadgroup half4*>(&sB[b_row][col0 + 4]) = half4(as_type<char4>(wv.y)) * hdw;
            *reinterpret_cast<threadgroup half4*>(&sB[b_row][col0 + 8]) = half4(as_type<char4>(wv.z)) * hdw;
            *reinterpret_cast<threadgroup half4*>(&sB[b_row][col0 + 12]) = half4(as_type<char4>(wv.w)) * hdw;
        } else {
            for (int k = 0; k < 4; ++k) {
                *reinterpret_cast<threadgroup half4*>(&sB[b_row][col0 + k * 4]) = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 ma, mb0, mb1;
            simdgroup_load(ma, &sA[0][ks], 36);
            simdgroup_load(mb0, &sB[sg_n + 0][ks], 36, ulong2(0, 0), true);
            simdgroup_load(mb1, &sB[sg_n + 8][ks], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r_base + 8 <= rows && o_base + 64 <= out_dim) {
        device float* dst0 = out_f32 + ulong(r_base) * ulong(out_dim) + ulong(o_base + int32_t(sg_n));
        simdgroup_store(acc0, dst0, ulong(out_dim));
        simdgroup_store(acc1, dst0 + 8ul, ulong(out_dim));
    } else {
        threadgroup float sOut[8][68];
        simdgroup_store(acc0, &sOut[0][sg_n + 0u], 68);
        simdgroup_store(acc1, &sOut[0][sg_n + 8u], 68);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int32_t out_r = int32_t(tid >> 4);
        int32_t out_c = int32_t(tid & 15u) * 4;
        if (r_base + out_r < rows) {
            device float* dst = out_f32 + ulong(r_base + out_r) * ulong(out_dim) + ulong(o_base);
            for (int k = 0; k < 4; ++k) {
                if (o_base + out_c + k < out_dim) dst[out_c + k] = sOut[out_r][out_c + k];
            }
        }
    }
}

// Fused 6-projection 64x64 half8x8 MMA SoA Q8_0 GEMM for Prefill (rows >= 16, 1 single launch!)
// Grid: (total_tiles_64, (rows + 63)/64, 1), TG: 128
kernel void q8_0_soa_gemm_q6_preq_mma64_kernel(
    device const uint8_t* w0 [[buffer(0)]],
    device const uint8_t* w1 [[buffer(1)]],
    device const uint8_t* w2 [[buffer(2)]],
    device const uint8_t* w3 [[buffer(3)]],
    device const uint8_t* w4 [[buffer(4)]],
    device const uint8_t* w5 [[buffer(5)]],
    device float* out0 [[buffer(6)]],
    device float* out1 [[buffer(7)]],
    device float* out2 [[buffer(8)]],
    device float* out3 [[buffer(9)]],
    device float* out4 [[buffer(10)]],
    device float* out5 [[buffer(11)]],
    device const SmemQ8_1* x_q8_1 [[buffer(12)]],
    constant Q6GemmDesc& desc [[buffer(13)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t tx = int32_t(tgp.x);
    int32_t m = 0;
    for (int32_t i = 0; i < 6; ++i) {
        if (tx < desc.tile_off[i + 1]) { m = i; break; }
    }
    int32_t rows = desc.rows;
    int32_t out_dim = desc.d[m];
    int32_t in_dim = desc.in_dim;
    device const uint8_t* w_soa = (m == 0) ? w0 : (m == 1) ? w1 : (m == 2) ? w2 : (m == 3) ? w3 : (m == 4) ? w4 : w5;
    device float* out_f32 = (m == 0) ? out0 : (m == 1) ? out1 : (m == 2) ? out2 : (m == 3) ? out3 : (m == 4) ? out4 : out5;

    int32_t o_base = (tx - desc.tile_off[m]) * 64;
    int32_t r_base = int32_t(tgp.y) * 64;
    if (o_base >= out_dim || r_base >= rows) return;

    int32_t n_blocks = in_dim >> 5;
    ulong qs_total = ulong(out_dim) * ulong(in_dim);
    device const char4* w_qs4 = reinterpret_cast<device const char4*>(w_soa);
    device const uint16_t* w_ds = reinterpret_cast<device const uint16_t*>(w_soa + qs_total);

    union Mma64Smem {
        struct {
            half sA[64][36];
            half sB[64][36];
        } k;
        float sEpi[32][36];
    };
    threadgroup Mma64Smem smem;

    uint warp = tid >> 5;
    uint sg_m = (warp >> 1) * 32u;
    uint sg_n = (warp & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    for (int im = 0; im < 4; ++im) {
        for (int in = 0; in < 4; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    int32_t row_l = int32_t(tid >> 1);
    int32_t half_b = int32_t(tid & 1u);
    int32_t col0 = half_b * 16;
    ulong xoff4 = ulong(half_b) * 4ul;

    int32_t r_idx = r_base + row_l;
    int32_t o_idx = o_base + row_l;
    bool r_valid = r_idx < rows;
    bool o_valid = o_idx < out_dim;

    device const SmemQ8_1* x_row = r_valid ? (x_q8_1 + ulong(r_idx) * ulong(n_blocks)) : nullptr;
    device const char4* wq_row = o_valid ? (w_qs4 + ulong(o_idx) * ulong(in_dim >> 2)) : nullptr;
    device const uint16_t* wd_row = o_valid ? (w_ds + ulong(o_idx) * ulong(n_blocks)) : nullptr;

    for (int32_t b = 0; b < n_blocks; ++b) {
        if (r_valid) {
            half hdx = half(x_row[b].d);
            device const char4* q = reinterpret_cast<device const char4*>(x_row[b].qs) + xoff4;
            for (int k = 0; k < 4; ++k) {
                *reinterpret_cast<threadgroup half4*>(&smem.k.sA[row_l][col0 + k * 4]) = half4(q[k]) * hdx;
            }
        } else {
            for (int k = 0; k < 4; ++k) {
                *reinterpret_cast<threadgroup half4*>(&smem.k.sA[row_l][col0 + k * 4]) = half4(0.0h);
            }
        }

        if (o_valid) {
            half hdw = as_type<half>(wd_row[b]);
            device const char4* w = wq_row + ulong(b) * 8ul + xoff4;
            for (int k = 0; k < 4; ++k) {
                *reinterpret_cast<threadgroup half4*>(&smem.k.sB[row_l][col0 + k * 4]) = half4(w[k]) * hdw;
            }
        } else {
            for (int k = 0; k < 4; ++k) {
                *reinterpret_cast<threadgroup half4*>(&smem.k.sB[row_l][col0 + k * 4]) = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, a2, a3;
            simdgroup_half8x8 b0, b1, b2, b3;
            simdgroup_load(a0, &smem.k.sA[sg_m + 0][ks], 36);
            simdgroup_load(a1, &smem.k.sA[sg_m + 8][ks], 36);
            simdgroup_load(a2, &smem.k.sA[sg_m + 16][ks], 36);
            simdgroup_load(a3, &smem.k.sA[sg_m + 24][ks], 36);
            simdgroup_load(b0, &smem.k.sB[sg_n + 0][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b1, &smem.k.sB[sg_n + 8][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b2, &smem.k.sB[sg_n + 16][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b3, &smem.k.sB[sg_n + 24][ks], 36, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);

            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);

            simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]);
            simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]);
            simdgroup_multiply_accumulate(acc[2][2], a2, b2, acc[2][2]);
            simdgroup_multiply_accumulate(acc[2][3], a2, b3, acc[2][3]);

            simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]);
            simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]);
            simdgroup_multiply_accumulate(acc[3][2], a3, b2, acc[3][2]);
            simdgroup_multiply_accumulate(acc[3][3], a3, b3, acc[3][3]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r_base + 64 <= rows && o_base + 64 <= out_dim) {
        for (int im = 0; im < 4; ++im) {
            for (int in = 0; in < 4; ++in) {
                device float* dst = out_f32 + ulong(r_base + int32_t(sg_m) + im * 8) * ulong(out_dim)
                                            + ulong(o_base + int32_t(sg_n) + in * 8);
                simdgroup_store(acc[im][in], dst, ulong(out_dim));
            }
        }
    } else {
        for (uint w = 0u; w < 4u; ++w) {
            if (warp == w) {
                for (int im = 0; im < 4; ++im) {
                    for (int in = 0; in < 4; ++in) {
                        simdgroup_store(acc[im][in], &smem.sEpi[im * 8][in * 8], 36);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int32_t wm = int32_t((w >> 1) * 32u);
            int32_t wn = int32_t((w & 1u) * 32u);
            int32_t er = int32_t(tid >> 2);
            int32_t ec = int32_t(tid & 3u) * 8;
            if (r_base + wm + er < rows) {
                device float* dst = out_f32 + ulong(r_base + wm + er) * ulong(out_dim) + ulong(o_base + wn);
                for (int k = 0; k < 8; ++k) {
                    if (o_base + wn + ec + k < out_dim) dst[ec + k] = smem.sEpi[er][ec + k];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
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

// Fused SoA Q8_0 Gate + Up + SiLU SwiGLU with 8-row weight reuse (zero-barrier, 128-bit int4 + half4 ALU!)
// Grid: ((n_ff + 3)/4, (rows + 7)/8, 1), TG: 128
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
    int32_t r0 = int32_t(tgp.y * 8u);
    int32_t r_cnt = min(8, rows - r0);
    if (r_cnt <= 0) return;

    int32_t n_blocks = in_dim >> 5;
    ulong qs_total = ulong(n_ff) * ulong(in_dim);
    device const int4* wg_q = reinterpret_cast<device const int4*>(w_gate_soa + ulong(o) * ulong(in_dim));
    device const half* wg_d = reinterpret_cast<device const half*>(w_gate_soa + qs_total) + ulong(o) * ulong(n_blocks);
    device const int4* wu_q = reinterpret_cast<device const int4*>(w_up_soa + ulong(o) * ulong(in_dim));
    device const half* wu_d = reinterpret_cast<device const half*>(w_up_soa + qs_total) + ulong(o) * ulong(n_blocks);

    uint sub_blk = lane >> 1;
    uint half_b = lane & 1u;

    float ag[8];
    float au[8];
    for (int32_t r = 0; r < r_cnt; ++r) {
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }

    for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
        int32_t b = b0 + int32_t(sub_blk);
        if (b < n_blocks) {
            ulong idx16 = (ulong(b) << 1) | ulong(half_b);
            int4 gq = wg_q[idx16];
            float dg = float(wg_d[b]);
            int4 uq = wu_q[idx16];
            float du = float(wu_d[b]);

            for (int32_t r = 0; r < r_cnt; ++r) {
                device const SmemQ8_1& xb = x_q8_1[ulong(r0 + r) * ulong(n_blocks) + ulong(b)];
                int4 xv = reinterpret_cast<device const int4*>(xb.qs)[half_b];
                float4 x0 = float4(as_type<char4>(xv.x));
                float4 x1 = float4(as_type<char4>(xv.y));
                float4 x2 = float4(as_type<char4>(xv.z));
                float4 x3 = float4(as_type<char4>(xv.w));
                float dx = xb.d;
                float dot_g = (dot(float4(as_type<char4>(gq.x)), x0) + dot(float4(as_type<char4>(gq.y)), x1))
                            + (dot(float4(as_type<char4>(gq.z)), x2) + dot(float4(as_type<char4>(gq.w)), x3));
                float dot_u = (dot(float4(as_type<char4>(uq.x)), x0) + dot(float4(as_type<char4>(uq.y)), x1))
                            + (dot(float4(as_type<char4>(uq.z)), x2) + dot(float4(as_type<char4>(uq.w)), x3));
                ag[r] = fma(dg * dx, dot_g, ag[r]);
                au[r] = fma(du * dx, dot_u, au[r]);
            }
        }
    }

    for (int32_t r = 0; r < r_cnt; ++r) {
        float g = simd_sum(ag[r]);
        float u = simd_sum(au[r]);
        if (lane == 0u) {
            out_f32[ulong(r0 + r) * ulong(n_ff) + ulong(o)] = silu_f32(g) * u;
        }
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

// 64x64 simdgroup_float8x8 tiled BF16 GEMM (Prefill, rows >= 16)
kernel void bf16_gemm_f32_mma64_kernel(
    device const uint16_t* w_bf16 [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& out_dim [[buffer(4)]],
    constant int32_t& in_dim [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t o_base = int32_t(tgp.x) * 64;
    int32_t r_base = int32_t(tgp.y) * 64;
    if (o_base >= out_dim || r_base >= rows) return;

    threadgroup float sA[64][36];
    threadgroup float sB[64][36];

    uint warp = tid >> 5;
    uint sg_m = (warp >> 1) * 32u;
    uint sg_n = (warp & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    for (int im = 0; im < 4; ++im) {
        for (int in = 0; in < 4; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    int32_t row_l = int32_t(tid >> 1);
    int32_t half_b = int32_t(tid & 1u);
    int32_t col0 = half_b * 16;

    int32_t r_idx = r_base + row_l;
    int32_t o_idx = o_base + row_l;
    bool r_valid = r_idx < rows;
    bool o_valid = o_idx < out_dim;
    bool round_x_bf16 = (rows >= 16 && out_dim >= 16);

    device const float* x_row = r_valid ? (x_f32 + ulong(r_idx) * ulong(in_dim)) : nullptr;
    device const uint16_t* w_row = o_valid ? (w_bf16 + ulong(o_idx) * ulong(in_dim)) : nullptr;

    for (int32_t k0 = 0; k0 < in_dim; k0 += 32) {
        int32_t kc = k0 + col0;
        if (r_valid) {
            for (int k = 0; k < 16; ++k) {
                float v = (kc + k < in_dim) ? x_row[kc + k] : 0.0f;
                if (round_x_bf16) v = bf16_to_f32(f32_to_bf16_rn(v));
                sA[row_l][col0 + k] = v;
            }
        } else {
            for (int k = 0; k < 16; ++k) sA[row_l][col0 + k] = 0.0f;
        }
        if (o_valid) {
            for (int k = 0; k < 16; ++k) {
                sB[row_l][col0 + k] = (kc + k < in_dim) ? bf16_to_f32(w_row[kc + k]) : 0.0f;
            }
        } else {
            for (int k = 0; k < 16; ++k) sB[row_l][col0 + k] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_float8x8 a0, a1, a2, a3;
            simdgroup_float8x8 b0, b1, b2, b3;
            simdgroup_load(a0, &sA[sg_m + 0][ks], 36);
            simdgroup_load(a1, &sA[sg_m + 8][ks], 36);
            simdgroup_load(a2, &sA[sg_m + 16][ks], 36);
            simdgroup_load(a3, &sA[sg_m + 24][ks], 36);
            simdgroup_load(b0, &sB[sg_n + 0][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[sg_n + 8][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b2, &sB[sg_n + 16][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b3, &sB[sg_n + 24][ks], 36, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);

            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);

            simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]);
            simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]);
            simdgroup_multiply_accumulate(acc[2][2], a2, b2, acc[2][2]);
            simdgroup_multiply_accumulate(acc[2][3], a2, b3, acc[2][3]);

            simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]);
            simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]);
            simdgroup_multiply_accumulate(acc[3][2], a3, b2, acc[3][2]);
            simdgroup_multiply_accumulate(acc[3][3], a3, b3, acc[3][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_n == 0u) {
        for (int im = 0; im < 4; ++im) {
            for (int in = 0; in < 4; ++in) {
                simdgroup_store(acc[im][in], &sA[sg_m + im * 8][in * 8], 36);
            }
        }
    } else {
        for (int im = 0; im < 4; ++im) {
            for (int in = 0; in < 4; ++in) {
                simdgroup_store(acc[im][in], &sB[sg_m + im * 8][in * 8], 36);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r_valid) {
        device float* dst = out_f32 + ulong(r_idx) * ulong(out_dim) + ulong(o_base);
        int32_t c_start = half_b * 32;
        if (half_b == 0) {
            for (int k = 0; k < 32; ++k) {
                if (o_base + k < out_dim) dst[k] = sA[row_l][k];
            }
        } else {
            for (int k = 0; k < 32; ++k) {
                if (o_base + c_start + k < out_dim) dst[c_start + k] = sB[row_l][k];
            }
        }
    }
}

// 64x64 simdgroup_float8x8 tiled F32 GEMM (Prefill, rows >= 16)
kernel void f32_gemm_f32_mma64_kernel(
    device const float* w_f32 [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& out_dim [[buffer(4)]],
    constant int32_t& in_dim [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t o_base = int32_t(tgp.x) * 64;
    int32_t r_base = int32_t(tgp.y) * 64;
    if (o_base >= out_dim || r_base >= rows) return;

    threadgroup float sA[64][36];
    threadgroup float sB[64][36];

    uint warp = tid >> 5;
    uint sg_m = (warp >> 1) * 32u;
    uint sg_n = (warp & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    for (int im = 0; im < 4; ++im) {
        for (int in = 0; in < 4; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    int32_t row_l = int32_t(tid >> 1);
    int32_t half_b = int32_t(tid & 1u);
    int32_t col0 = half_b * 16;

    int32_t r_idx = r_base + row_l;
    int32_t o_idx = o_base + row_l;
    bool r_valid = r_idx < rows;
    bool o_valid = o_idx < out_dim;

    device const float* x_row = r_valid ? (x_f32 + ulong(r_idx) * ulong(in_dim)) : nullptr;
    device const float* w_row = o_valid ? (w_f32 + ulong(o_idx) * ulong(in_dim)) : nullptr;

    for (int32_t k0 = 0; k0 < in_dim; k0 += 32) {
        int32_t kc = k0 + col0;
        if (r_valid) {
            for (int k = 0; k < 16; ++k) sA[row_l][col0 + k] = (kc + k < in_dim) ? x_row[kc + k] : 0.0f;
        } else {
            for (int k = 0; k < 16; ++k) sA[row_l][col0 + k] = 0.0f;
        }
        if (o_valid) {
            for (int k = 0; k < 16; ++k) sB[row_l][col0 + k] = (kc + k < in_dim) ? w_row[kc + k] : 0.0f;
        } else {
            for (int k = 0; k < 16; ++k) sB[row_l][col0 + k] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_float8x8 a0, a1, a2, a3;
            simdgroup_float8x8 b0, b1, b2, b3;
            simdgroup_load(a0, &sA[sg_m + 0][ks], 36);
            simdgroup_load(a1, &sA[sg_m + 8][ks], 36);
            simdgroup_load(a2, &sA[sg_m + 16][ks], 36);
            simdgroup_load(a3, &sA[sg_m + 24][ks], 36);
            simdgroup_load(b0, &sB[sg_n + 0][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[sg_n + 8][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b2, &sB[sg_n + 16][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b3, &sB[sg_n + 24][ks], 36, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);

            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);

            simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]);
            simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]);
            simdgroup_multiply_accumulate(acc[2][2], a2, b2, acc[2][2]);
            simdgroup_multiply_accumulate(acc[2][3], a2, b3, acc[2][3]);

            simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]);
            simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]);
            simdgroup_multiply_accumulate(acc[3][2], a3, b2, acc[3][2]);
            simdgroup_multiply_accumulate(acc[3][3], a3, b3, acc[3][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_n == 0u) {
        for (int im = 0; im < 4; ++im) {
            for (int in = 0; in < 4; ++in) {
                simdgroup_store(acc[im][in], &sA[sg_m + im * 8][in * 8], 36);
            }
        }
    } else {
        for (int im = 0; im < 4; ++im) {
            for (int in = 0; in < 4; ++in) {
                simdgroup_store(acc[im][in], &sB[sg_m + im * 8][in * 8], 36);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r_valid) {
        device float* dst = out_f32 + ulong(r_idx) * ulong(out_dim) + ulong(o_base);
        int32_t c_start = half_b * 32;
        if (half_b == 0) {
            for (int k = 0; k < 32; ++k) {
                if (o_base + k < out_dim) dst[k] = sA[row_l][k];
            }
        } else {
            for (int k = 0; k < 32; ++k) {
                if (o_base + c_start + k < out_dim) dst[c_start + k] = sB[row_l][k];
            }
        }
    }
}

// 8x64 simdgroup_float8x8 tiled BF16 GEMM for speculative verify (rows = 5..15)
kernel void bf16_gemm_f32_8row_kernel(
    device const uint16_t* w_bf16 [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& out_dim [[buffer(4)]],
    constant int32_t& in_dim [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t o_base = int32_t(tgp.x) * 64;
    int32_t r_base = int32_t(tgp.y) * 8;
    if (o_base >= out_dim || r_base >= rows) return;

    threadgroup float sA[8][36];
    threadgroup float sB[64][36];

    uint warp = tid >> 5;
    uint sg_n = warp * 16u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int32_t b_row = int32_t(tid >> 1);
    int32_t half_b = int32_t(tid & 1u);
    int32_t col0 = half_b * 16;
    int32_t o_idx = o_base + b_row;
    bool o_valid = o_idx < out_dim;
    device const uint16_t* w_row = o_valid ? (w_bf16 + ulong(o_idx) * ulong(in_dim)) : nullptr;

    int32_t a_row = int32_t(tid >> 3);
    int32_t a_q = int32_t(tid & 7u);
    int32_t r_idx = r_base + a_row;
    bool a_active = (tid < 64u);
    bool r_valid = a_active && (r_idx < rows);
    device const float* x_row = r_valid ? (x_f32 + ulong(r_idx) * ulong(in_dim)) : nullptr;

    for (int32_t k0 = 0; k0 < in_dim; k0 += 32) {
        if (a_active) {
            int32_t cc = a_q * 4;
            int32_t kc = k0 + cc;
            if (r_valid) {
                for (int k = 0; k < 4; ++k) {
                    sA[a_row][cc + k] = (kc + k < in_dim) ? x_row[kc + k] : 0.0f;
                }
            } else {
                sA[a_row][cc + 0] = 0.0f; sA[a_row][cc + 1] = 0.0f;
                sA[a_row][cc + 2] = 0.0f; sA[a_row][cc + 3] = 0.0f;
            }
        }
        int32_t kcb = k0 + col0;
        if (o_valid) {
            for (int k = 0; k < 16; ++k) {
                sB[b_row][col0 + k] = (kcb + k < in_dim) ? bf16_to_f32(w_row[kcb + k]) : 0.0f;
            }
        } else {
            for (int k = 0; k < 16; ++k) sB[b_row][col0 + k] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_float8x8 ma, mb0, mb1;
            simdgroup_load(ma, &sA[0][ks], 36);
            simdgroup_load(mb0, &sB[sg_n + 0][ks], 36, ulong2(0, 0), true);
            simdgroup_load(mb1, &sB[sg_n + 8][ks], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (warp < 2u) {
        simdgroup_store(acc0, &sB[0][warp * 16u + 0u], 36);
        simdgroup_store(acc1, &sB[0][warp * 16u + 8u], 36);
    } else {
        simdgroup_store(acc0, &sB[8][(warp - 2u) * 16u + 0u], 36);
        simdgroup_store(acc1, &sB[8][(warp - 2u) * 16u + 8u], 36);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t out_r = int32_t(tid >> 4);
    int32_t out_c = int32_t(tid & 15u) * 4;
    if (r_base + out_r < rows) {
        device float* dst = out_f32 + ulong(r_base + out_r) * ulong(out_dim) + ulong(o_base);
        int32_t sr = (out_c < 32) ? out_r : (out_r + 8);
        int32_t sc = out_c & 31;
        for (int k = 0; k < 4; ++k) {
            if (o_base + out_c + k < out_dim) {
                dst[out_c + k] = sB[sr][sc + k];
            }
        }
    }
}

// Fast 1-row BF16 GEMV (4 output rows per warp = 16 rows/TG, shared float4 x loads!)
// Grid: ((out_dim + 15)/16, 1, 1), TG: 128
kernel void bf16_gemv_1row_kernel(
    device const uint16_t* w_bf16 [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant int32_t& out_dim [[buffer(3)]],
    constant int32_t& in_dim [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t o0 = int32_t(tgp * 16u + warp * 4u);
    if (o0 >= out_dim) return;
    int32_t rem = min(4, out_dim - o0);

    int32_t in4 = in_dim >> 2;
    ulong row4 = ulong(in4);
    device const ushort4* w0 = reinterpret_cast<device const ushort4*>(w_bf16 + ulong(o0) * ulong(in_dim));
    device const ushort4* w1 = (rem > 1) ? (w0 + row4) : w0;
    device const ushort4* w2 = (rem > 2) ? (w0 + row4 * 2ul) : w0;
    device const ushort4* w3 = (rem > 3) ? (w0 + row4 * 3ul) : w0;
    device const float4* xp = reinterpret_cast<device const float4*>(x_f32);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int32_t c = int32_t(lane); c < in4; c += 32) {
        float4 x = xp[c];
        ushort4 h0 = w0[c];
        acc0 += dot(float4(bf16_to_f32(h0.x), bf16_to_f32(h0.y), bf16_to_f32(h0.z), bf16_to_f32(h0.w)), x);
        if (rem > 1) {
            ushort4 h1 = w1[c];
            acc1 += dot(float4(bf16_to_f32(h1.x), bf16_to_f32(h1.y), bf16_to_f32(h1.z), bf16_to_f32(h1.w)), x);
        }
        if (rem > 2) {
            ushort4 h2 = w2[c];
            acc2 += dot(float4(bf16_to_f32(h2.x), bf16_to_f32(h2.y), bf16_to_f32(h2.z), bf16_to_f32(h2.w)), x);
        }
        if (rem > 3) {
            ushort4 h3 = w3[c];
            acc3 += dot(float4(bf16_to_f32(h3.x), bf16_to_f32(h3.y), bf16_to_f32(h3.z), bf16_to_f32(h3.w)), x);
        }
    }
    acc0 = simd_sum(acc0);
    if (rem > 1) acc1 = simd_sum(acc1);
    if (rem > 2) acc2 = simd_sum(acc2);
    if (rem > 3) acc3 = simd_sum(acc3);
    if (lane == 0u) {
        out_f32[o0] = acc0;
        if (rem > 1) out_f32[o0 + 1] = acc1;
        if (rem > 2) out_f32[o0 + 2] = acc2;
        if (rem > 3) out_f32[o0 + 3] = acc3;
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
    if (!round_x_bf16 && (in_dim & 3) == 0) {
        int32_t in4 = in_dim >> 2;
        device const ushort4* w4p = reinterpret_cast<device const ushort4*>(w_row);
        device const float4* x0p = reinterpret_cast<device const float4*>(x0);
        device const float4* x1p = reinterpret_cast<device const float4*>(x1);
        device const float4* x2p = reinterpret_cast<device const float4*>(x2);
        device const float4* x3p = reinterpret_cast<device const float4*>(x3);
        for (int32_t c = int32_t(lane); c < in4; c += 32) {
            ushort4 wh = w4p[c];
            float4 w = float4(bf16_to_f32(wh.x), bf16_to_f32(wh.y), bf16_to_f32(wh.z), bf16_to_f32(wh.w));
            acc0 += dot(w, x0p[c]);
            if (r_cnt > 1) acc1 += dot(w, x1p[c]);
            if (r_cnt > 2) acc2 += dot(w, x2p[c]);
            if (r_cnt > 3) acc3 += dot(w, x3p[c]);
        }
    } else {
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
// Grid: (((n_ff + 7)/8) + 1, 1, 1), TG: 128 (4 warps x 2 rows/warp = 8 rows/TG, fused single-pass x load + int4 weights)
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
    uint n_ff_tgs = uint((n_ff + 7) >> 3);
    if (tgp == n_ff_tgs) {
        if (warp == 0u) {
            int32_t in4 = in_dim >> 2;
            device const ushort4* w4p = reinterpret_cast<device const ushort4*>(w_gate_inp_bf16);
            device const float4* x4p = reinterpret_cast<device const float4*>(x_f32);
            float acc = 0.0f;
            for (int32_t c = int32_t(lane); c < in4; c += 32) {
                ushort4 wh = w4p[c];
                float4 w = float4(bf16_to_f32(wh.x), bf16_to_f32(wh.y), bf16_to_f32(wh.z), bf16_to_f32(wh.w));
                acc += dot(w, x4p[c]);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                shexp_sig_buf[0] = 1.0f / (1.0f + exp(-acc));
            }
        }
        return;
    }

    int32_t o0 = int32_t(tgp * 8u + warp * 2u);
    if (o0 >= n_ff) return;
    bool has_o1 = (o0 + 1) < n_ff;

    int32_t n_blocks = in_dim >> 5;
    ulong row16 = ulong(in_dim >> 4);
    ulong qs_total = ulong(n_ff) * ulong(in_dim);
    device const int4* wg0 = reinterpret_cast<device const int4*>(w_gate_soa + ulong(o0) * ulong(in_dim));
    device const half* wgd0 = reinterpret_cast<device const half*>(w_gate_soa + qs_total) + ulong(o0) * ulong(n_blocks);
    device const int4* wu0 = reinterpret_cast<device const int4*>(w_up_soa + ulong(o0) * ulong(in_dim));
    device const half* wud0 = reinterpret_cast<device const half*>(w_up_soa + qs_total) + ulong(o0) * ulong(n_blocks);
    device const int4* wg1 = has_o1 ? (wg0 + row16) : wg0;
    device const half* wgd1 = has_o1 ? (wgd0 + ulong(n_blocks)) : wgd0;
    device const int4* wu1 = has_o1 ? (wu0 + row16) : wu0;
    device const half* wud1 = has_o1 ? (wud0 + ulong(n_blocks)) : wud0;

    uint sub_blk = lane >> 1;
    uint half_b = lane & 1u;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_f32);

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
        int32_t b = b0 + int32_t(sub_blk);
        if (b < n_blocks) {
            ulong xbase = (ulong(b) << 3) + ulong(half_b) * 4ul;
            float4 x0 = x4[xbase + 0], x1 = x4[xbase + 1], x2 = x4[xbase + 2], x3 = x4[xbase + 3];
            ulong idx16 = (ulong(b) << 1) | ulong(half_b);

            int4 vg0 = wg0[idx16];
            float dg0 = dot(float4(as_type<char4>(vg0.x)), x0) + dot(float4(as_type<char4>(vg0.y)), x1)
                      + dot(float4(as_type<char4>(vg0.z)), x2) + dot(float4(as_type<char4>(vg0.w)), x3);
            ag0 = fma(float(wgd0[b]), dg0, ag0);

            int4 vu0 = wu0[idx16];
            float du0 = dot(float4(as_type<char4>(vu0.x)), x0) + dot(float4(as_type<char4>(vu0.y)), x1)
                      + dot(float4(as_type<char4>(vu0.z)), x2) + dot(float4(as_type<char4>(vu0.w)), x3);
            au0 = fma(float(wud0[b]), du0, au0);

            if (has_o1) {
                int4 vg1 = wg1[idx16];
                float dg1 = dot(float4(as_type<char4>(vg1.x)), x0) + dot(float4(as_type<char4>(vg1.y)), x1)
                          + dot(float4(as_type<char4>(vg1.z)), x2) + dot(float4(as_type<char4>(vg1.w)), x3);
                ag1 = fma(float(wgd1[b]), dg1, ag1);

                int4 vu1 = wu1[idx16];
                float du1 = dot(float4(as_type<char4>(vu1.x)), x0) + dot(float4(as_type<char4>(vu1.y)), x1)
                          + dot(float4(as_type<char4>(vu1.z)), x2) + dot(float4(as_type<char4>(vu1.w)), x3);
                au1 = fma(float(wud1[b]), du1, au1);
            }
        }
    }
    ag0 = simd_sum(ag0);
    au0 = simd_sum(au0);
    if (has_o1) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
    if (lane == 0u) {
        shexp_h_buf[o0] = silu_f32(ag0) * au0;
        if (has_o1) shexp_h_buf[o0 + 1] = silu_f32(ag1) * au1;
    }
}

// Fused Shared Expert 1-row Stage 2: branch_out_inout[o] += shexp_sig_buf[0] * dot(w_down_soa[o], shexp_h_buf)
// Grid: ((out_dim + 15)/16, 1, 1), TG: 128 (4 warps x 4 outputs/warp = 16 outputs/TG)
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
    int32_t o0 = int32_t(tgp * 16u + warp * 4u);
    if (o0 >= out_dim) return;
    int32_t rem = min(4, out_dim - o0);

    int32_t n_blocks = n_ff >> 5;
    ulong row16 = ulong(n_ff >> 4);
    ulong qs_total = ulong(out_dim) * ulong(n_ff);
    device const int4* wq0 = reinterpret_cast<device const int4*>(w_down_soa + ulong(o0) * ulong(n_ff));
    device const half* wd0 = reinterpret_cast<device const half*>(w_down_soa + qs_total) + ulong(o0) * ulong(n_blocks);
    device const int4* wq1 = (rem > 1) ? (wq0 + row16) : wq0;
    device const half* wd1 = (rem > 1) ? (wd0 + ulong(n_blocks)) : wd0;
    device const int4* wq2 = (rem > 2) ? (wq0 + row16 * 2ul) : wq0;
    device const half* wd2 = (rem > 2) ? (wd0 + ulong(n_blocks) * 2ul) : wd0;
    device const int4* wq3 = (rem > 3) ? (wq0 + row16 * 3ul) : wq0;
    device const half* wd3 = (rem > 3) ? (wd0 + ulong(n_blocks) * 3ul) : wd0;

    uint sub_blk = lane >> 1;
    uint half_b = lane & 1u;
    device const float4* x4 = reinterpret_cast<device const float4*>(shexp_h_buf);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
        int32_t b = b0 + int32_t(sub_blk);
        if (b < n_blocks) {
            ulong xbase = (ulong(b) << 3) + ulong(half_b) * 4ul;
            float4 x0 = x4[xbase + 0], x1 = x4[xbase + 1], x2 = x4[xbase + 2], x3 = x4[xbase + 3];
            ulong idx16 = (ulong(b) << 1) | ulong(half_b);

            int4 v0 = wq0[idx16];
            float d0 = dot(float4(as_type<char4>(v0.x)), x0) + dot(float4(as_type<char4>(v0.y)), x1)
                     + dot(float4(as_type<char4>(v0.z)), x2) + dot(float4(as_type<char4>(v0.w)), x3);
            acc0 = fma(float(wd0[b]), d0, acc0);

            if (rem > 1) {
                int4 v1 = wq1[idx16];
                float d1 = dot(float4(as_type<char4>(v1.x)), x0) + dot(float4(as_type<char4>(v1.y)), x1)
                         + dot(float4(as_type<char4>(v1.z)), x2) + dot(float4(as_type<char4>(v1.w)), x3);
                acc1 = fma(float(wd1[b]), d1, acc1);
            }
            if (rem > 2) {
                int4 v2 = wq2[idx16];
                float d2 = dot(float4(as_type<char4>(v2.x)), x0) + dot(float4(as_type<char4>(v2.y)), x1)
                         + dot(float4(as_type<char4>(v2.z)), x2) + dot(float4(as_type<char4>(v2.w)), x3);
                acc2 = fma(float(wd2[b]), d2, acc2);
            }
            if (rem > 3) {
                int4 v3 = wq3[idx16];
                float d3 = dot(float4(as_type<char4>(v3.x)), x0) + dot(float4(as_type<char4>(v3.y)), x1)
                         + dot(float4(as_type<char4>(v3.z)), x2) + dot(float4(as_type<char4>(v3.w)), x3);
                acc3 = fma(float(wd3[b]), d3, acc3);
            }
        }
    }
    acc0 = simd_sum(acc0);
    if (rem > 1) acc1 = simd_sum(acc1);
    if (rem > 2) acc2 = simd_sum(acc2);
    if (rem > 3) acc3 = simd_sum(acc3);
    if (lane == 0u) {
        float sig = shexp_sig_buf[0];
        branch_out_inout[o0] += sig * acc0;
        if (rem > 1) branch_out_inout[o0 + 1] += sig * acc1;
        if (rem > 2) branch_out_inout[o0 + 2] += sig * acc2;
        if (rem > 3) branch_out_inout[o0 + 3] += sig * acc3;
    }
}

// MMA 8x32 Fused Shared Expert Multi-Row Stage 1: SwiGLU(gate, up) -> Q8_1 + scalar gate sigmoid!
// Mixed-precision half8x8 -> float8x8 with union-aliased 5.2 KB threadgroup memory!
// Grid: ((n_ff >> 5) + 1, (rows + 7)/8, 1), TG: 128 (4 warps)
kernel void q8_0_soa_shexp_stage1_8row_kernel(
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
    int32_t r_base = int32_t(tgp.y) * 8;
    int32_t r_cnt = min(8, rows - r_base);
    if (r_cnt <= 0) return;

    int32_t n_ff_blocks = n_ff >> 5;
    int32_t b_out = int32_t(tgp.x);
    uint warp = tid >> 5;
    uint lane = tid & 31u;

    if (b_out == n_ff_blocks) {
        int32_t in4 = in_dim >> 2;
        device const ushort4* w4p = reinterpret_cast<device const ushort4*>(w_gate_inp_bf16);
        if (int32_t(warp) < r_cnt) {
            device const float4* xp4 = reinterpret_cast<device const float4*>(x_f32 + ulong(r_base + int32_t(warp)) * ulong(in_dim));
            float acc = 0.0f;
            for (int32_t c = int32_t(lane); c < in4; c += 32) {
                ushort4 wh = w4p[c];
                float4 w = float4(bf16_to_f32(wh.x), bf16_to_f32(wh.y), bf16_to_f32(wh.z), bf16_to_f32(wh.w));
                acc += dot(w, xp4[c]);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                shexp_sig_buf[r_base + int32_t(warp)] = 1.0f / (1.0f + exp(-acc));
            }
        }
        return;
    }

    // 8 warps (256 threads) x 4 outputs/warp = 32 outputs/TG; ZERO K-loop barriers, exact FP32!
    int32_t o_base = b_out << 5;
    int32_t n_blocks = in_dim >> 5;
    ulong row16 = ulong(in_dim >> 4);
    ulong qs_total = ulong(n_ff) * ulong(in_dim);
    device const int4* wg_qs16 = reinterpret_cast<device const int4*>(w_gate_soa);
    device const half* wg_ds = reinterpret_cast<device const half*>(w_gate_soa + qs_total);
    device const int4* wu_qs16 = reinterpret_cast<device const int4*>(w_up_soa);
    device const half* wu_ds = reinterpret_cast<device const half*>(w_up_soa + qs_total);

    threadgroup float sOut[8][32];

    uint sub_blk = lane >> 1;
    uint half_b = lane & 1u;

    for (int32_t j = 0; j < 4; ++j) {
        int32_t local_o = int32_t(warp) * 4 + j;
        int32_t o_idx = o_base + local_o;
        device const int4* wg = wg_qs16 + ulong(o_idx) * row16;
        device const half* wgd = wg_ds + ulong(o_idx) * ulong(n_blocks);
        device const int4* wu = wu_qs16 + ulong(o_idx) * row16;
        device const half* wud = wu_ds + ulong(o_idx) * ulong(n_blocks);

        float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
            int32_t b = b0 + int32_t(sub_blk);
            if (b < n_blocks) {
                ulong idx16 = (ulong(b) << 1) | ulong(half_b);
                int4 vg = wg[idx16];
                int4 vu = wu[idx16];
                float4 g0 = float4(as_type<char4>(vg.x)), g1 = float4(as_type<char4>(vg.y));
                float4 g2 = float4(as_type<char4>(vg.z)), g3 = float4(as_type<char4>(vg.w));
                float4 u0 = float4(as_type<char4>(vu.x)), u1 = float4(as_type<char4>(vu.y));
                float4 u2 = float4(as_type<char4>(vu.z)), u3 = float4(as_type<char4>(vu.w));
                float dwg = float(wgd[b]);
                float dwu = float(wud[b]);

                for (int32_t lr = 0; lr < r_cnt; ++lr) {
                    device const SmemQ8_1* x_blk = x_q8_1 + ulong(r_base + lr) * ulong(n_blocks) + ulong(b);
                    int4 xv = reinterpret_cast<device const int4*>(x_blk->qs)[half_b];
                    float4 x0 = float4(as_type<char4>(xv.x)), x1 = float4(as_type<char4>(xv.y));
                    float4 x2 = float4(as_type<char4>(xv.z)), x3 = float4(as_type<char4>(xv.w));
                    float dx = x_blk->d;
                    float dg = dot(g0, x0) + dot(g1, x1) + dot(g2, x2) + dot(g3, x3);
                    float du = dot(u0, x0) + dot(u1, x1) + dot(u2, x2) + dot(u3, x3);
                    ag[lr] = fma(dwg * dx, dg, ag[lr]);
                    au[lr] = fma(dwu * dx, du, au[lr]);
                }
            }
        }
        for (int32_t lr = 0; lr < r_cnt; ++lr) {
            float gv = simd_sum(ag[lr]);
            float uv = simd_sum(au[lr]);
            if (lane == 0u) {
                sOut[lr][local_o] = silu_f32(gv) * uv;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int32_t(warp) < r_cnt) {
        int32_t lr = int32_t(warp);
        float v = sOut[lr][lane];
        float amax = simd_max(fabs(v));
        float d = amax / 127.0f;
        float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t qi = clamp(int32_t(rint(v * inv_d)), -127, 127);
        device SmemQ8_1* dst = shexp_h_q8_buf + ulong(r_base + lr) * ulong(n_ff_blocks) + ulong(b_out);
        dst->qs[lane] = int8_t(qi);
        if (lane == 0u) dst->d = d;
    }
}

// MMA 8x32 Fused Shared Expert Multi-Row Stage 2: branch_out[r, o] += sig[r] * dot(w_down[o], h_q8[r])
// Grid: ((out_dim + 31)/32, (rows + 7)/8, 1), TG: 128 (4 warps)
kernel void q8_0_soa_shexp_stage2_8row_kernel(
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
    int32_t o_base = int32_t(tgp.x) * 32;
    int32_t r_base = int32_t(tgp.y) * 8;
    int32_t r_cnt = min(8, rows - r_base);
    if (o_base >= out_dim || r_cnt <= 0) return;

    int32_t n_blocks = n_ff >> 5;
    ulong qs_total = ulong(out_dim) * ulong(n_ff);
    device const char4* w_qs4 = reinterpret_cast<device const char4*>(w_down_soa);
    device const uint16_t* w_ds = reinterpret_cast<device const uint16_t*>(w_down_soa + qs_total);

    threadgroup float sA[8][68];
    threadgroup float sB[32][68];

    uint warp = tid >> 5;
    uint sg_n = warp * 8u;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int32_t a_row = int32_t(tid >> 4);
    int32_t a_q16 = int32_t(tid & 15u);
    int32_t a_blk_off = a_q16 >> 3;
    int32_t a_q = a_q16 & 7;
    int32_t a_col = a_q16 * 4;
    bool r_valid = a_row < r_cnt;
    device const SmemQ8_1* x_row = r_valid ? (shexp_h_q8_buf + ulong(r_base + a_row) * ulong(n_blocks)) : nullptr;

    int32_t b_row = int32_t(tid >> 2);
    int32_t b_chunk = int32_t(tid & 3u);
    int32_t b_blk_off = b_chunk >> 1;
    int32_t b_half = b_chunk & 1;
    int32_t b_col = b_chunk * 16;
    ulong b_xoff4 = ulong(b_half) * 4ul;
    int32_t o_idx = o_base + b_row;
    bool o_valid = o_idx < out_dim;
    device const char4* wq_row = o_valid ? (w_qs4 + ulong(o_idx) * ulong(n_ff >> 2)) : nullptr;
    device const uint16_t* wd_row = o_valid ? (w_ds + ulong(o_idx) * ulong(n_blocks)) : nullptr;

    for (int32_t b = 0; b < n_blocks; b += 2) {
        int32_t ba = b + a_blk_off;
        if (r_valid && ba < n_blocks) {
            float dx = x_row[ba].d;
            char4 c4 = reinterpret_cast<device const char4*>(x_row[ba].qs)[a_q];
            sA[a_row][a_col + 0] = float(c4.x) * dx;
            sA[a_row][a_col + 1] = float(c4.y) * dx;
            sA[a_row][a_col + 2] = float(c4.z) * dx;
            sA[a_row][a_col + 3] = float(c4.w) * dx;
        } else {
            sA[a_row][a_col + 0] = 0.0f; sA[a_row][a_col + 1] = 0.0f;
            sA[a_row][a_col + 2] = 0.0f; sA[a_row][a_col + 3] = 0.0f;
        }

        int32_t bb = b + b_blk_off;
        if (o_valid && bb < n_blocks) {
            float dw = f16_to_f32(wd_row[bb]);
            device const char4* w = wq_row + ulong(bb) * 8ul + b_xoff4;
            for (int k = 0; k < 4; ++k) {
                char4 c4 = w[k];
                int32_t cc = b_col + k * 4;
                sB[b_row][cc + 0] = float(c4.x) * dw;
                sB[b_row][cc + 1] = float(c4.y) * dw;
                sB[b_row][cc + 2] = float(c4.z) * dw;
                sB[b_row][cc + 3] = float(c4.w) * dw;
            }
        } else {
            for (int k = 0; k < 16; ++k) sB[b_row][b_col + k] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 64; ks += 8) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, &sA[0][ks], 68);
            simdgroup_load(mb, &sB[sg_n][ks], 68, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[8][36];
    simdgroup_store(acc, &sOut[0][sg_n], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t out_r = int32_t(tid >> 4);
    int32_t out_c = int32_t(tid & 15u) * 2;
    if (out_r < r_cnt) {
        float sig = shexp_sig_buf[r_base + out_r];
        device float* dst = branch_out_inout + ulong(r_base + out_r) * ulong(out_dim) + ulong(o_base);
        if (o_base + out_c + 0 < out_dim) dst[out_c + 0] += sig * sOut[out_r][out_c + 0];
        if (o_base + out_c + 1 < out_dim) dst[out_c + 1] += sig * sOut[out_r][out_c + 1];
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
