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

// Fast 1-row Q8_0 SoA GEMV (2 output rows per warp, shared Q8_1 load, zero row branches).
// Grid: ((out_dim + 7)/8, 1, 1), TG: 128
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
    int32_t o0 = int32_t(tgp * 8u + warp * 2u);
    if (o0 >= out_dim) return;
    bool has_o1 = (o0 + 1) < out_dim;

    int32_t n_blocks = in_dim >> 5;
    ulong qs_total = ulong(out_dim) * ulong(in_dim);
    device const char4* wq0 = reinterpret_cast<device const char4*>(w_soa + ulong(o0) * ulong(in_dim));
    device const uint16_t* wd0 = reinterpret_cast<device const uint16_t*>(w_soa + qs_total) + ulong(o0) * ulong(n_blocks);
    device const char4* wq1 = has_o1 ? (wq0 + ulong(in_dim >> 2)) : wq0;
    device const uint16_t* wd1 = has_o1 ? (wd0 + ulong(n_blocks)) : wd0;

    uint sub_blk = lane >> 1;
    uint half_b = lane & 1u;
    ulong xoff = ulong(half_b) * 4ul;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
        int32_t b = b0 + int32_t(sub_blk);
        if (b < n_blocks) {
            device const char4* q = reinterpret_cast<device const char4*>(x_q8_1[b].qs) + xoff;
            char4 x0 = q[0], x1 = q[1], x2 = q[2], x3 = q[3];
            float dx = x_q8_1[b].d;
            ulong base4 = ulong(b) * 8ul + xoff;

            int32_t dot0 = dp4a_char4(wq0[base4 + 0], x0)
                         + dp4a_char4(wq0[base4 + 1], x1)
                         + dp4a_char4(wq0[base4 + 2], x2)
                         + dp4a_char4(wq0[base4 + 3], x3);
            acc0 = fma(f16_to_f32(wd0[b]) * dx, float(dot0), acc0);

            if (has_o1) {
                int32_t dot1 = dp4a_char4(wq1[base4 + 0], x0)
                             + dp4a_char4(wq1[base4 + 1], x1)
                             + dp4a_char4(wq1[base4 + 2], x2)
                             + dp4a_char4(wq1[base4 + 3], x3);
                acc1 = fma(f16_to_f32(wd1[b]) * dx, float(dot1), acc1);
            }
        }
    }
    acc0 = simd_sum(acc0);
    if (has_o1) acc1 = simd_sum(acc1);
    if (lane == 0u) {
        out_f32[o0] = acc0;
        if (has_o1) out_f32[o0 + 1] = acc1;
    }
}

// 64x64 simdgroup_float8x8 tiled SoA Q8_0 GEMM (Prefill, rows >= 16)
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

    int32_t row_l = int32_t(tid >> 1);    // 0..63
    int32_t half_b = int32_t(tid & 1u);   // 0 or 1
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
            float dx = x_row[b].d;
            device const char4* q = reinterpret_cast<device const char4*>(x_row[b].qs) + xoff4;
            for (int k = 0; k < 4; ++k) {
                char4 c4 = q[k];
                int32_t cc = col0 + k * 4;
                sA[row_l][cc + 0] = float(c4.x) * dx;
                sA[row_l][cc + 1] = float(c4.y) * dx;
                sA[row_l][cc + 2] = float(c4.z) * dx;
                sA[row_l][cc + 3] = float(c4.w) * dx;
            }
        } else {
            for (int k = 0; k < 16; ++k) sA[row_l][col0 + k] = 0.0f;
        }

        if (o_valid) {
            float dw = f16_to_f32(wd_row[b]);
            device const char4* w = wq_row + ulong(b) * 8ul + xoff4;
            for (int k = 0; k < 4; ++k) {
                char4 c4 = w[k];
                int32_t cc = col0 + k * 4;
                sB[row_l][cc + 0] = float(c4.x) * dw;
                sB[row_l][cc + 1] = float(c4.y) * dw;
                sB[row_l][cc + 2] = float(c4.z) * dw;
                sB[row_l][cc + 3] = float(c4.w) * dw;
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

// 8x64 simdgroup_float8x8 tiled SoA Q8_0 GEMM for speculative verify (rows = 5..15)
// Grid: ((out_dim + 63)/64, (rows + 7)/8, 1), TG: 128 (4 simdgroups, each 8x16)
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
    int32_t o_base = int32_t(tgp.x) * 64;
    int32_t r_base = int32_t(tgp.y) * 8;
    if (o_base >= out_dim || r_base >= rows) return;

    int32_t n_blocks = in_dim >> 5;
    ulong qs_total = ulong(out_dim) * ulong(in_dim);
    device const char4* w_qs4 = reinterpret_cast<device const char4*>(w_soa);
    device const uint16_t* w_ds = reinterpret_cast<device const uint16_t*>(w_soa + qs_total);

    threadgroup float sA[8][36];
    threadgroup float sB[64][36];

    uint warp = tid >> 5;
    uint sg_n = warp * 16u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 128 threads load sB[64][32] (16 elems/thread) and first 64 threads load sA[8][32] (4 elems/thread)
    int32_t b_row = int32_t(tid >> 1);    // 0..63
    int32_t half_b = int32_t(tid & 1u);   // 0 or 1
    int32_t col0 = half_b * 16;
    ulong xoff4 = ulong(half_b) * 4ul;

    int32_t o_idx = o_base + b_row;
    bool o_valid = o_idx < out_dim;
    device const char4* wq_row = o_valid ? (w_qs4 + ulong(o_idx) * ulong(in_dim >> 2)) : nullptr;
    device const uint16_t* wd_row = o_valid ? (w_ds + ulong(o_idx) * ulong(n_blocks)) : nullptr;

    int32_t a_row = int32_t(tid >> 3);    // 0..7 when tid < 64
    int32_t a_q = int32_t(tid & 7u);      // 0..7 (each char4)
    int32_t r_idx = r_base + a_row;
    bool a_active = (tid < 64u);
    bool r_valid = a_active && (r_idx < rows);
    device const SmemQ8_1* x_row = r_valid ? (x_q8_1 + ulong(r_idx) * ulong(n_blocks)) : nullptr;

    for (int32_t b = 0; b < n_blocks; ++b) {
        if (a_active) {
            if (r_valid) {
                float dx = x_row[b].d;
                char4 c4 = reinterpret_cast<device const char4*>(x_row[b].qs)[a_q];
                int32_t cc = a_q * 4;
                sA[a_row][cc + 0] = float(c4.x) * dx;
                sA[a_row][cc + 1] = float(c4.y) * dx;
                sA[a_row][cc + 2] = float(c4.z) * dx;
                sA[a_row][cc + 3] = float(c4.w) * dx;
            } else {
                int32_t cc = a_q * 4;
                sA[a_row][cc + 0] = 0.0f; sA[a_row][cc + 1] = 0.0f;
                sA[a_row][cc + 2] = 0.0f; sA[a_row][cc + 3] = 0.0f;
            }
        }
        if (o_valid) {
            float dw = f16_to_f32(wd_row[b]);
            device const char4* w = wq_row + ulong(b) * 8ul + xoff4;
            for (int k = 0; k < 4; ++k) {
                char4 c4 = w[k];
                int32_t cc = col0 + k * 4;
                sB[b_row][cc + 0] = float(c4.x) * dw;
                sB[b_row][cc + 1] = float(c4.y) * dw;
                sB[b_row][cc + 2] = float(c4.z) * dw;
                sB[b_row][cc + 3] = float(c4.w) * dw;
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

    // Store [8, 64] into sB[0..7][0..31] (warps 0,1) and sB[8..15][0..31] (warps 2,3)
    if (warp < 2u) {
        simdgroup_store(acc0, &sB[0][warp * 16u + 0u], 36);
        simdgroup_store(acc1, &sB[0][warp * 16u + 8u], 36);
    } else {
        simdgroup_store(acc0, &sB[8][(warp - 2u) * 16u + 0u], 36);
        simdgroup_store(acc1, &sB[8][(warp - 2u) * 16u + 8u], 36);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads write 8 rows x 64 cols = 512 floats (4 floats/thread)
    int32_t out_r = int32_t(tid >> 4);     // 0..7
    int32_t out_c = int32_t(tid & 15u) * 4; // 0..60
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
