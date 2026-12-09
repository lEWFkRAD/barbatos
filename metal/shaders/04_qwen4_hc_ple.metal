// ============================================================================
// Qwen4 4-Stream Hyper-Connections (HC), PLE, & Loop v4 Kernels
// ============================================================================

inline float sigmoid_exact(float x) {
    return 1.0f / (1.0f + exp(-x));
}

kernel void qwen4_hc_expand_kernel(
    device const float* x [[buffer(0)]],
    device float* h_out [[buffer(1)]],
    constant int32_t& rows [[buffer(2)]],
    constant int32_t& h_dim [[buffer(3)]],
    constant int32_t& hc_count [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong idx = ulong(gid);
    ulong total = ulong(rows) * ulong(hc_count) * ulong(h_dim);
    if (idx >= total) return;
    ulong hc_dim = ulong(hc_count) * ulong(h_dim);
    int32_t r = int32_t(idx / hc_dim);
    int32_t c = int32_t(idx % ulong(h_dim));
    h_out[idx] = x[ulong(r) * ulong(h_dim) + ulong(c)];
}

kernel void qwen4_hc_group_rmsnorm_kernel(
    device const float* h [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& h_dim [[buffer(3)]],
    constant int32_t& hc_count [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint rs [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint s = rs % uint(hc_count);
    device const float* src = h + ulong(rs) * ulong(h_dim);
    device float* dst = out + ulong(rs) * ulong(h_dim);
    device const float* ws = w + ulong(s) * ulong(h_dim);

    float sum_sq = 0.0f;
    for (int32_t c = int32_t(tid); c < h_dim; c += int32_t(tg_size)) {
        float v = src[c];
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float s_warp[8];
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    if (lane == 0u) s_warp[warp] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float acc = (lane < (tg_size >> 5)) ? s_warp[lane] : 0.0f;
        acc = simd_sum(acc);
        if (lane == 0u) s_warp[0] = rsqrt(acc / float(h_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_warp[0];
    for (int32_t c = int32_t(tid); c < h_dim; c += int32_t(tg_size)) {
        dst[c] = src[c] * inv_rms * ws[c];
    }
}

kernel void qwen4_hc_silu_div_kernel(
    device float* z [[buffer(0)]],
    constant int32_t& n [[buffer(1)]],
    constant float& inv_hc [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    int32_t i = int32_t(gid);
    if (i < n) {
        z[i] = silu_f32(z[i] * inv_hc);
    }
}

kernel void qwen4_hc_mix_kernel(
    device const float* h_norm [[buffer(0)]],
    device const float* up_logits [[buffer(1)]],
    device float* mixed_out [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& h_dim [[buffer(4)]],
    constant int32_t& hc_count [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong idx = ulong(gid);
    ulong total = ulong(rows) * ulong(h_dim);
    if (idx >= total) return;
    int32_t r = int32_t(idx / ulong(h_dim));
    int32_t c = int32_t(idx % ulong(h_dim));
    ulong row_off = ulong(r) * ulong(hc_count) * ulong(h_dim);
    float acc = 0.0f;
    for (int32_t s = 0; s < hc_count; ++s) {
        ulong p = row_off + ulong(s) * ulong(h_dim) + ulong(c);
        acc += sigmoid_exact(up_logits[p]) * h_norm[p];
    }
    mixed_out[idx] = acc / float(hc_count);
}

kernel void qwen4_hc_mean_kernel(
    device const float* h [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& rows [[buffer(2)]],
    constant int32_t& h_dim [[buffer(3)]],
    constant int32_t& hc_count [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong idx = ulong(gid);
    ulong total = ulong(rows) * ulong(h_dim);
    if (idx >= total) return;
    int32_t r = int32_t(idx / ulong(h_dim));
    int32_t c = int32_t(idx % ulong(h_dim));
    ulong row_off = ulong(r) * ulong(hc_count) * ulong(h_dim);
    float acc = 0.0f;
    for (int32_t s = 0; s < hc_count; ++s) {
        acc += h[row_off + ulong(s) * ulong(h_dim) + ulong(c)];
    }
    out[idx] = acc / float(hc_count);
}

kernel void qwen4_hc_inject_add_kernel(
    device float* h_inout [[buffer(0)]],
    device const float* branch_out [[buffer(1)]],
    device const float* inj_logits [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& h_dim [[buffer(4)]],
    constant int32_t& hc_count [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    int32_t r = int32_t(tgp.x);
    int32_t s = int32_t(tgp.y);
    if (r >= rows || s >= hc_count) return;
    float w = 2.0f * sigmoid_exact(inj_logits[ulong(r) * ulong(hc_count) + ulong(s)] / float(hc_count));
    device float* h_s = h_inout + (ulong(r) * ulong(hc_count) + ulong(s)) * ulong(h_dim);
    device const float* b_r = branch_out + ulong(r) * ulong(h_dim);
    for (int32_t c = int32_t(tid); c < h_dim; c += int32_t(tg_size.x)) {
        h_s[c] = fma(b_r[c], w, h_s[c]);
    }
}

// Fused HC up_bf16 + sigmoid mix (4 streams) -> mixed_out[rows, h_dim]
kernel void qwen4_hc_up_bf16_mix_kernel(
    device const uint16_t* up_bf16 [[buffer(0)]],
    device const float* hc_z [[buffer(1)]],
    device const float* h_norm [[buffer(2)]],
    device float* mixed_out [[buffer(3)]],
    constant int32_t& rows [[buffer(4)]],
    constant int32_t& h_dim [[buffer(5)]],
    constant int32_t& lowrank [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t c = int32_t(tgp.x * 4u + warp);
    if (c >= h_dim) return;
    int32_t r = int32_t(tgp.y);
    if (r >= rows) return;

    device const float* z_row = hc_z + ulong(r) * ulong(lowrank);
    device const float* hn_row = h_norm + ulong(r) * 4ul * ulong(h_dim);
    float acc = 0.0f;
    for (int32_t s = 0; s < 4; ++s) {
        int32_t out_idx = s * h_dim + c;
        device const uint16_t* w_row = up_bf16 + ulong(out_idx) * ulong(lowrank);
        float dot = 0.0f;
        for (int32_t k = int32_t(lane); k < lowrank; k += 32) {
            dot = fma(bf16_to_f32(w_row[k]), z_row[k], dot);
        }
        dot = simd_sum(dot);
        if (lane == 0u) {
            acc += sigmoid_exact(dot) * hn_row[ulong(s) * ulong(h_dim) + ulong(c)];
        }
    }
    if (lane == 0u) {
        mixed_out[ulong(r) * ulong(h_dim) + ulong(c)] = acc * 0.25f;
    }
}

// Fused HC up_q8_soa + sigmoid mix (4 streams) -> optional mixed_out[rows, h_dim] and/or optional q8_out[rows, h_dim/32]
// Grid: (h_dim / 32, rows, 1), TG: 256 (8 simdgroups, each handles 4 columns of the 32-col block)
kernel void qwen4_hc_up_q8_mix_q8_kernel(
    device const uint8_t* up_q8_soa [[buffer(0)]],
    device const float* hc_z [[buffer(1)]],
    device const float* h_norm [[buffer(2)]],
    device float* mixed_out [[buffer(3)]],
    device SmemQ8_1* q8_out [[buffer(4)]],
    constant int32_t& rows [[buffer(5)]],
    constant int32_t& h_dim [[buffer(6)]],
    constant int32_t& lowrank [[buffer(7)]],
    constant uint32_t& has_mixed [[buffer(8)]],
    constant uint32_t& has_q8 [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t blk = int32_t(tgp.x);
    int32_t r = int32_t(tgp.y);
    if (r >= rows) return;

    int32_t n_blocks_lr = lowrank >> 5;
    int32_t n_blocks_h = h_dim >> 5;
    ulong qs_total = ulong(4 * h_dim) * ulong(lowrank);
    device const float* z_row = hc_z + ulong(r) * ulong(lowrank);
    device const float* hn_row = h_norm + ulong(r) * 4ul * ulong(h_dim);

    threadgroup float s_blk[32];

    for (int32_t j = 0; j < 4; ++j) {
        int32_t local_c = int32_t(warp) * 4 + j;
        int32_t c = (blk << 5) + local_c;
        if (c < h_dim) {
            float acc = 0.0f;
            for (int32_t s = 0; s < 4; ++s) {
                int32_t o = s * h_dim + c;
                device const int8_t* w_qs = reinterpret_cast<device const int8_t*>(up_q8_soa) + ulong(o) * ulong(lowrank);
                device const uint16_t* w_ds = reinterpret_cast<device const uint16_t*>(up_q8_soa + qs_total) + ulong(o) * ulong(n_blocks_lr);
                float dot = simd_dot_q8_0_soa_f32(w_qs, w_ds, z_row, n_blocks_lr, lane);
                if (lane == 0u) {
                    acc += sigmoid_exact(dot) * hn_row[ulong(s) * ulong(h_dim) + ulong(c)];
                }
            }
            if (lane == 0u) {
                s_blk[local_c] = acc * 0.25f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        int32_t c = (blk << 5) + int32_t(lane);
        float v = (c < h_dim) ? s_blk[lane] : 0.0f;
        if (has_mixed != 0u && c < h_dim) {
            mixed_out[ulong(r) * ulong(h_dim) + ulong(c)] = v;
        }
        if (has_q8 != 0u && blk < n_blocks_h) {
            float amax = simd_max(fabs(v));
            float d = amax / 127.0f;
            float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t qi = clamp(int32_t(rint(v * inv_d)), -127, 127);
            device SmemQ8_1* dst = q8_out + ulong(r) * ulong(n_blocks_h) + ulong(blk);
            dst->qs[lane] = int8_t(qi);
            if (lane == 0u) {
                dst->d = d;
            }
        }
    }
}

// Fused HC inject_add (optional) + group_rmsnorm + Q8_1 quantize (1 launch instead of 3!)
// Grid: (rows * hc_count, 1, 1), TG: 256, requires h_dim <= 2048 and (h_dim & 31) == 0
kernel void qwen4_hc_inject_rmsnorm_q8_fused_kernel(
    device float* h_inout [[buffer(0)]],
    device const float* branch_out [[buffer(1)]],
    device const float* inj_logits [[buffer(2)]],
    device const float* norm_w [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    device SmemQ8_1* out_q8 [[buffer(5)]],
    constant int32_t& h_dim [[buffer(6)]],
    constant int32_t& hc_count [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    constant uint32_t& has_inject [[buffer(9)]],
    constant uint32_t& has_q8 [[buffer(10)]],
    uint rs [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint r = rs / uint(hc_count);
    uint s = rs % uint(hc_count);
    device float* h_s = h_inout + ulong(rs) * ulong(h_dim);
    device float* dst = out_f32 + ulong(rs) * ulong(h_dim);
    device const float* ws = norm_w + ulong(s) * ulong(h_dim);
    device const float* b_r = branch_out + ulong(r) * ulong(h_dim);
    float inj_w = (has_inject != 0u)
        ? (2.0f * sigmoid_exact(inj_logits[ulong(rs)] / float(hc_count)))
        : 0.0f;

    float xv[8];
    float ss = 0.0f;
    for (int i = 0; i < 8; ++i) {
        int32_t c = int32_t(tid) + i * 256;
        if (c < h_dim) {
            float v = h_s[c];
            if (has_inject != 0u) {
                v = fma(b_r[c], inj_w, v);
                h_s[c] = v;
            }
            xv[i] = v;
            ss = fma(v, v, ss);
        } else {
            xv[i] = 0.0f;
        }
    }

    uint lane = tid & 31u;
    uint warp = tid >> 5;
    ss = simd_sum(ss);
    threadgroup float s_warp[8];
    if (lane == 0u) s_warp[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = ((s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]))
              + ((s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]));
    float inv_rms = rsqrt(acc / float(h_dim) + eps);

    int32_t n_blocks_s = h_dim >> 5;
    device SmemQ8_1* q_dst = out_q8 + ulong(rs) * ulong(n_blocks_s);
    for (int i = 0; i < 8; ++i) {
        int32_t b = i * 8 + int32_t(warp);
        int32_t c = (b << 5) + int32_t(lane);
        if (c < h_dim) {
            float y = xv[i] * inv_rms * ws[c];
            dst[c] = y;
            if (has_q8 != 0u) {
                float amax = simd_max(fabs(y));
                float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
                float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                int32_t qi = clamp(int32_t(rint(y * inv_d)), -127, 127);
                q_dst[b].qs[lane] = int8_t(qi);
                if (lane == 0u) q_dst[b].d = d;
            }
        }
    }
}

// Fast 1-row register-only dp4a HC down_q8_soa + silu_div + inject_bf16 (zero MMA padding, zero K-barriers!)
// Grid: ((lowrank + 7)/8 + (has_inject ? hc_count : 0), 1, 1), TG: 128 (4 warps x 2 outputs/warp = 8 outputs/TG)
kernel void qwen4_hc_down_q8_silu_inject_1row_kernel(
    device const uint8_t* down_q8_soa [[buffer(0)]],
    device const uint16_t* inject_bf16 [[buffer(1)]],
    device const SmemQ8_1* h_q8 [[buffer(2)]],
    device const float* h_norm [[buffer(3)]],
    device float* z_out [[buffer(4)]],
    device float* inj_out [[buffer(5)]],
    constant int32_t& lowrank [[buffer(6)]],
    constant int32_t& hc_dim [[buffer(7)]],
    constant int32_t& hc_count [[buffer(8)]],
    constant uint32_t& has_inject [[buffer(9)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t n_down_groups = (lowrank + 7) >> 3;

    if (int32_t(tgp) < n_down_groups) {
        int32_t o0 = int32_t(tgp * 8u + warp * 2u);
        if (o0 >= lowrank) return;
        bool has_o1 = (o0 + 1) < lowrank;

        int32_t n_blocks = hc_dim >> 5;
        ulong row16 = ulong(hc_dim >> 4);
        ulong qs_total = ulong(lowrank) * ulong(hc_dim);
        device const int4* wq0 = reinterpret_cast<device const int4*>(down_q8_soa + ulong(o0) * ulong(hc_dim));
        device const half* wd0 = reinterpret_cast<device const half*>(down_q8_soa + qs_total) + ulong(o0) * ulong(n_blocks);
        device const int4* wq1 = has_o1 ? (wq0 + row16) : wq0;
        device const half* wd1 = has_o1 ? (wd0 + ulong(n_blocks)) : wd0;

        uint sub_blk = lane >> 1;
        uint half_b = lane & 1u;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
            int32_t b = b0 + int32_t(sub_blk);
            if (b < n_blocks) {
                int4 xv = reinterpret_cast<device const int4*>(h_q8[b].qs)[half_b];
                half4 x0 = half4(as_type<char4>(xv.x)) * half(0.0078125h);
                half4 x1 = half4(as_type<char4>(xv.y)) * half(0.0078125h);
                half4 x2 = half4(as_type<char4>(xv.z)) * half(0.0078125h);
                half4 x3 = half4(as_type<char4>(xv.w)) * half(0.0078125h);
                float dx = h_q8[b].d * 128.0f;
                ulong idx16 = (ulong(b) << 1) | ulong(half_b);

                int4 v0 = wq0[idx16];
                half d0 = (dot(half4(as_type<char4>(v0.x)), x0) + dot(half4(as_type<char4>(v0.y)), x1))
                        + (dot(half4(as_type<char4>(v0.z)), x2) + dot(half4(as_type<char4>(v0.w)), x3));
                acc0 = fma(float(wd0[b]) * dx, float(d0), acc0);

                if (has_o1) {
                    int4 v1 = wq1[idx16];
                    half d1 = (dot(half4(as_type<char4>(v1.x)), x0) + dot(half4(as_type<char4>(v1.y)), x1))
                            + (dot(half4(as_type<char4>(v1.z)), x2) + dot(half4(as_type<char4>(v1.w)), x3));
                    acc1 = fma(float(wd1[b]) * dx, float(d1), acc1);
                }
            }
        }
        acc0 = simd_sum(acc0);
        if (has_o1) acc1 = simd_sum(acc1);
        if (lane == 0u) {
            float inv_hc = 1.0f / float(hc_count);
            z_out[o0] = silu_f32(acc0 * inv_hc);
            if (has_o1) z_out[o0 + 1] = silu_f32(acc1 * inv_hc);
        }
    } else if (has_inject != 0u) {
        int32_t s = int32_t(tgp) - n_down_groups;
        if (s >= hc_count) return;
        int32_t in4 = hc_dim >> 2;
        device const ushort4* w4p = reinterpret_cast<device const ushort4*>(inject_bf16 + ulong(s) * ulong(hc_dim));
        device const float4* x4p = reinterpret_cast<device const float4*>(h_norm);
        float acc = 0.0f;
        for (int32_t c = int32_t(tid); c < in4; c += 128) {
            ushort4 wh = w4p[c];
            float4 w = float4(bf16_to_f32(wh.x), bf16_to_f32(wh.y), bf16_to_f32(wh.z), bf16_to_f32(wh.w));
            acc += dot(w, x4p[c]);
        }
        acc = simd_sum(acc);
        threadgroup float s_red[4];
        if (lane == 0u) s_red[warp] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            inj_out[s] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        }
    }
}

// Fast 1-row register-only HC up_q8_soa + sigmoid mix + Q8_1 (lowrank == 256, zero MMA padding!)
// Grid: ((h_dim + 31)/32, 1, 1), TG: 128 (4 warps; each half-warp = 16 lanes covers all 256 elems in 1 int4 load!)
kernel void qwen4_hc_up_q8_mix_q8_1row_kernel(
    device const uint8_t* up_q8_soa [[buffer(0)]],
    device const float* hc_z [[buffer(1)]],
    device const float* h_norm [[buffer(2)]],
    device float* mixed_out [[buffer(3)]],
    device SmemQ8_1* q8_out [[buffer(4)]],
    constant int32_t& h_dim [[buffer(5)]],
    constant uint32_t& has_mixed [[buffer(6)]],
    constant uint32_t& has_q8 [[buffer(7)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t n_blocks_h = h_dim >> 5;
    ulong qs_total = ulong(4 * h_dim) * 256ul;

    threadgroup half sZ[256];
    sZ[tid] = half(hc_z[tid]);
    sZ[tid + 128u] = half(hc_z[tid + 128u]);
    threadgroup float s_blk[32];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Split warp into two 16-lane half-warps; each half-warp loads 1 int4 = 16 bytes -> 16*16 = 256 elems!
    uint half_w = lane >> 4;        // 0 or 1
    uint sub = lane & 15u;          // 0..15 (idx16 within 256-elem row)
    uint blk_lr = sub >> 1;         // 0..7 (Q8_0 scale index)
    uint z_off = sub << 4;          // 0, 16, ..., 240

    half4 z0 = *reinterpret_cast<threadgroup const half4*>(&sZ[z_off + 0]);
    half4 z1 = *reinterpret_cast<threadgroup const half4*>(&sZ[z_off + 4]);
    half4 z2 = *reinterpret_cast<threadgroup const half4*>(&sZ[z_off + 8]);
    half4 z3 = *reinterpret_cast<threadgroup const half4*>(&sZ[z_off + 12]);

    device const int4* w_qs16 = reinterpret_cast<device const int4*>(up_q8_soa);
    device const half* w_ds_all = reinterpret_cast<device const half*>(up_q8_soa + qs_total);

    int32_t c_warp = int32_t(blk << 5) + int32_t(warp << 3);
    for (int32_t p = 0; p < 4; ++p) {
        int32_t local_c = int32_t(warp << 3) + p * 2 + int32_t(half_w);
        int32_t c = c_warp + p * 2 + int32_t(half_w);
        if (c < h_dim) {
            float acc = 0.0f;
            for (int32_t s = 0; s < 4; ++s) {
                int32_t o = s * h_dim + c;
                int4 wv = w_qs16[ulong(o) * 16ul + ulong(sub)];
                float dw = float(w_ds_all[ulong(o) * 8ul + ulong(blk_lr)]);
                half hp = (dot(half4(as_type<char4>(wv.x)), z0)
                         + dot(half4(as_type<char4>(wv.y)), z1))
                        + (dot(half4(as_type<char4>(wv.z)), z2)
                         + dot(half4(as_type<char4>(wv.w)), z3));
                float part = float(hp) * dw;
                part += simd_shuffle_xor(part, 8);
                part += simd_shuffle_xor(part, 4);
                part += simd_shuffle_xor(part, 2);
                part += simd_shuffle_xor(part, 1);
                if (sub == 0u) {
                    acc += sigmoid_exact(part) * h_norm[ulong(s) * ulong(h_dim) + ulong(c)];
                }
            }
            if (sub == 0u) {
                s_blk[local_c] = acc * 0.25f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        int32_t c = int32_t(blk << 5) + int32_t(lane);
        float v = (c < h_dim) ? s_blk[lane] : 0.0f;
        if (has_mixed != 0u && c < h_dim) {
            mixed_out[c] = v;
        }
        if (has_q8 != 0u && int32_t(blk) < n_blocks_h) {
            float amax = simd_max(fabs(v));
            float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            int32_t qi = clamp(int32_t(rint(v * inv_d)), -127, 127);
            device SmemQ8_1* dst = q8_out + ulong(blk);
            dst->qs[lane] = int8_t(qi);
            if (lane == 0u) dst->d = d;
        }
    }
}

// Fused high-occupancy HC down_q8_soa + silu_div + inject_bf16 (rows = 2..8)
// Grid: (lowrank/8 + (has_inject ? hc_count : 0), 1, 1), TG: 128 (4 warps split-K, zero K-loop barriers!)
kernel void qwen4_hc_down_q8_silu_inject_fused_kernel(
    device const uint8_t* down_q8_soa [[buffer(0)]],
    device const uint16_t* inject_bf16 [[buffer(1)]],
    device const SmemQ8_1* h_q8 [[buffer(2)]],
    device const float* h_norm [[buffer(3)]],
    device float* z_out [[buffer(4)]],
    device float* inj_out [[buffer(5)]],
    constant int32_t& rows [[buffer(6)]],
    constant int32_t& lowrank [[buffer(7)]],
    constant int32_t& hc_dim [[buffer(8)]],
    constant int32_t& hc_count [[buffer(9)]],
    constant uint32_t& has_inject [[buffer(10)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t n_down_groups = lowrank >> 3;

    if (int32_t(tgp) < n_down_groups) {
        int32_t o0 = int32_t(tgp * 8u + warp * 2u);
        if (o0 >= lowrank) return;
        bool has_o1 = (o0 + 1) < lowrank;

        int32_t n_blocks = hc_dim >> 5;
        ulong row16 = ulong(hc_dim >> 4);
        ulong qs_total = ulong(lowrank) * ulong(hc_dim);
        device const int4* wq0 = reinterpret_cast<device const int4*>(down_q8_soa + ulong(o0) * ulong(hc_dim));
        device const half* wd0 = reinterpret_cast<device const half*>(down_q8_soa + qs_total) + ulong(o0) * ulong(n_blocks);
        device const int4* wq1 = has_o1 ? (wq0 + row16) : wq0;
        device const half* wd1 = has_o1 ? (wd0 + ulong(n_blocks)) : wd0;

        uint sub_blk = lane >> 1;
        uint half_b = lane & 1u;

        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
            int32_t b = b0 + int32_t(sub_blk);
            if (b < n_blocks) {
                ulong idx16 = (ulong(b) << 1) | ulong(half_b);
                int4 v0 = wq0[idx16];
                half4 w00 = half4(as_type<char4>(v0.x)) * half(0.0078125h);
                half4 w01 = half4(as_type<char4>(v0.y)) * half(0.0078125h);
                half4 w02 = half4(as_type<char4>(v0.z)) * half(0.0078125h);
                half4 w03 = half4(as_type<char4>(v0.w)) * half(0.0078125h);
                float sw0 = float(wd0[b]) * 128.0f;

                int4 v1 = has_o1 ? wq1[idx16] : int4(0);
                half4 w10 = half4(as_type<char4>(v1.x)) * half(0.0078125h);
                half4 w11 = half4(as_type<char4>(v1.y)) * half(0.0078125h);
                half4 w12 = half4(as_type<char4>(v1.z)) * half(0.0078125h);
                half4 w13 = half4(as_type<char4>(v1.w)) * half(0.0078125h);
                float sw1 = has_o1 ? (float(wd1[b]) * 128.0f) : 0.0f;

                for (int32_t r = 0; r < rows; ++r) {
                    device const SmemQ8_1* x_blk = h_q8 + ulong(r) * ulong(n_blocks) + ulong(b);
                    int4 xv = reinterpret_cast<device const int4*>(x_blk->qs)[half_b];
                    half4 x0 = half4(as_type<char4>(xv.x));
                    half4 x1 = half4(as_type<char4>(xv.y));
                    half4 x2 = half4(as_type<char4>(xv.z));
                    half4 x3 = half4(as_type<char4>(xv.w));
                    float dx = x_blk->d;
                    half d0 = (dot(w00, x0) + dot(w01, x1)) + (dot(w02, x2) + dot(w03, x3));
                    acc0[r] = fma(sw0 * dx, float(d0), acc0[r]);
                    if (has_o1) {
                        half d1 = (dot(w10, x0) + dot(w11, x1)) + (dot(w12, x2) + dot(w13, x3));
                        acc1[r] = fma(sw1 * dx, float(d1), acc1[r]);
                    }
                }
            }
        }
        float inv_hc = 1.0f / float(hc_count);
        for (int32_t r = 0; r < rows; ++r) {
            float s0 = simd_sum(acc0[r]);
            float s1 = has_o1 ? simd_sum(acc1[r]) : 0.0f;
            if (lane == 0u) {
                z_out[ulong(r) * ulong(lowrank) + ulong(o0)] = silu_f32(s0 * inv_hc);
                if (has_o1) z_out[ulong(r) * ulong(lowrank) + ulong(o0 + 1)] = silu_f32(s1 * inv_hc);
            }
        }
    } else if (has_inject != 0u) {
        int32_t s = int32_t(tgp) - n_down_groups;
        if (s >= hc_count) return;
        int32_t in4 = hc_dim >> 2;
        device const ushort4* w4p = reinterpret_cast<device const ushort4*>(inject_bf16 + ulong(s) * ulong(hc_dim));
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t c = int32_t(tid); c < in4; c += 128) {
            ushort4 wh = w4p[c];
            float4 w = float4(bf16_to_f32(wh.x), bf16_to_f32(wh.y), bf16_to_f32(wh.z), bf16_to_f32(wh.w));
            for (int32_t r = 0; r < rows; ++r) {
                device const float4* xp = reinterpret_cast<device const float4*>(h_norm + ulong(r) * ulong(hc_dim));
                acc[r] += dot(w, xp[c]);
            }
        }
        threadgroup float s_red[4][8];
        for (int32_t r = 0; r < rows; ++r) {
            float v = simd_sum(acc[r]);
            if (lane == 0u) s_red[warp][r] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int32_t(tid) < rows) {
            float tot = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
            inj_out[ulong(tid) * ulong(hc_count) + ulong(s)] = tot;
        }
    }
}

// Multi-row MMA HC up_q8_soa + sigmoid mix + Q8_1 (any rows >= 2, lowrank == 256, tiled gy = (rows+7)/8)
// Grid: ((h_dim + 31)/32, (rows + 7)/8, 1), TG: 128 (4 warps, each warp computes 8 cols x 4 streams via half8x8 MMA!)
kernel void qwen4_hc_up_q8_mix_q8_multirow_kernel(
    device const uint8_t* up_q8_soa [[buffer(0)]],
    device const float* hc_z [[buffer(1)]],
    device const float* h_norm [[buffer(2)]],
    device float* mixed_out [[buffer(3)]],
    device SmemQ8_1* q8_out [[buffer(4)]],
    constant int32_t& rows [[buffer(5)]],
    constant int32_t& h_dim [[buffer(6)]],
    constant uint32_t& has_mixed [[buffer(7)]],
    constant uint32_t& has_q8 [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint blk = tgp.x;
    int32_t r_base = int32_t(tgp.y) * 8;
    int32_t r_cnt = min(8, rows - r_base);
    if (r_cnt <= 0) return;

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    int32_t n_blocks_h = h_dim >> 5;
    ulong qs_total = ulong(4 * h_dim) * 256ul;

    // Cache hc_z[r_base..r_base+7][0..255] in threadgroup half (4.16 KB)
    threadgroup half sZ[8][260];
    for (int32_t lr = 0; lr < 8; ++lr) {
        if (lr < r_cnt) {
            int32_t gr = r_base + lr;
            sZ[lr][tid] = half(hc_z[ulong(gr) * 256ul + tid]);
            sZ[lr][tid + 128u] = half(hc_z[ulong(gr) * 256ul + tid + 128u]);
        } else {
            sZ[lr][tid] = half(0.0f);
            sZ[lr][tid + 128u] = half(0.0f);
        }
    }
    threadgroup half sW[4][8][36];
    threadgroup float sOut[4][8][8];
    threadgroup float s_blk[8][32];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t c_base = int32_t(blk << 5) + int32_t(warp << 3);
    int32_t l_row = int32_t(lane >> 2);    // 0..7 (col offset within warp)
    int32_t l_q = int32_t(lane & 3u) * 2;  // 0, 2, 4, 6 (two char4s = 8 elems)
    int32_t col0 = l_q * 4;                // 0, 8, 16, 24
    int32_t c_load = c_base + l_row;
    bool c_load_valid = c_load < h_dim;

    int32_t r0 = int32_t(lane >> 3);       // 0..3
    int32_t r1 = r0 + 4;                   // 4..7
    int32_t j_col = int32_t(lane & 7u);    // 0..7
    int32_t c_out = c_base + j_col;
    bool c_out_valid = c_out < h_dim;
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    device const char4* w_qs4 = reinterpret_cast<device const char4*>(up_q8_soa);
    device const uint16_t* w_ds_all = reinterpret_cast<device const uint16_t*>(up_q8_soa + qs_total);

    for (int32_t s = 0; s < 4; ++s) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        int32_t o_load = s * h_dim + c_load;
        device const char4* wq_row = c_load_valid ? (w_qs4 + ulong(o_load) * 64ul) : nullptr;
        device const uint16_t* wd_row = c_load_valid ? (w_ds_all + ulong(o_load) * 8ul) : nullptr;

        for (int32_t b = 0; b < 8; ++b) {
            if (c_load_valid) {
                half hdw = as_type<half>(wd_row[b]);
                device const char4* wp = wq_row + ulong(b) * 8ul + ulong(l_q);
                *reinterpret_cast<threadgroup half4*>(&sW[warp][l_row][col0 + 0]) = half4(wp[0]) * hdw;
                *reinterpret_cast<threadgroup half4*>(&sW[warp][l_row][col0 + 4]) = half4(wp[1]) * hdw;
            } else {
                *reinterpret_cast<threadgroup half4*>(&sW[warp][l_row][col0 + 0]) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&sW[warp][l_row][col0 + 4]) = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            int32_t zb = b << 5;
            for (int ks = 0; ks < 32; ks += 8) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &sZ[0][zb + ks], 260);
                simdgroup_load(mb, &sW[warp][0][ks], 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc, &sOut[warp][0][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (c_out_valid) {
            if (r0 < r_cnt) {
                sum0 += sigmoid_exact(sOut[warp][r0][j_col]) * h_norm[(ulong(r_base + r0) * 4ul + ulong(s)) * ulong(h_dim) + ulong(c_out)];
            }
            if (r1 < r_cnt) {
                sum1 += sigmoid_exact(sOut[warp][r1][j_col]) * h_norm[(ulong(r_base + r1) * 4ul + ulong(s)) * ulong(h_dim) + ulong(c_out)];
            }
        }
    }

    if (r0 < r_cnt) s_blk[r0][int32_t(warp << 3) + j_col] = sum0 * 0.25f;
    if (r1 < r_cnt) s_blk[r1][int32_t(warp << 3) + j_col] = sum1 * 0.25f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 warps quantize & write all rows (up to 2 rows per warp)
    for (int32_t lr = int32_t(warp); lr < r_cnt; lr += 4) {
        int32_t gr = r_base + lr;
        int32_t c = int32_t(blk << 5) + int32_t(lane);
        float v = (c < h_dim) ? s_blk[lr][lane] : 0.0f;
        if (has_mixed != 0u && c < h_dim) {
            mixed_out[ulong(gr) * ulong(h_dim) + ulong(c)] = v;
        }
        if (has_q8 != 0u && int32_t(blk) < n_blocks_h) {
            float amax = simd_max(fabs(v));
            float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            int32_t qi = clamp(int32_t(rint(v * inv_d)), -127, 127);
            device SmemQ8_1* dst = q8_out + ulong(gr) * ulong(n_blocks_h) + ulong(blk);
            dst->qs[lane] = int8_t(qi);
            if (lane == 0u) dst->d = d;
        }
    }
}

// Loop exit blend & adaptive contraction blend
kernel void qwen4_loop_exit_blend_kernel(
    device const float* h_pass0 [[buffer(0)]],
    device float* h_pass1_inout [[buffer(1)]],
    constant int32_t& n [[buffer(2)]],
    constant float& alpha [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int32_t i = int32_t(gid);
    if (i < n) {
        h_pass1_inout[i] = (1.0f - alpha) * h_pass0[i] + alpha * h_pass1_inout[i];
    }
}

kernel void qwen4_loop_adaptive_blend_kernel(
    device const float* h_pass0 [[buffer(0)]],
    device float* h_pass1_inout [[buffer(1)]],
    device float* out_drift [[buffer(2)]],
    constant int32_t& h_dim [[buffer(3)]],
    constant float& alpha_base [[buffer(4)]],
    constant uint32_t& has_drift [[buffer(5)]],
    uint rs [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    device const float* a = h_pass0 + ulong(rs) * ulong(h_dim);
    device float* b = h_pass1_inout + ulong(rs) * ulong(h_dim);
    uint lane = tid & 31u;
    uint warp = tid >> 5;

    float s_n0 = 0.0f, s_n1 = 0.0f, s_dot = 0.0f;
    for (int32_t c = int32_t(tid); c < h_dim; c += 256) {
        float v0 = a[c];
        float v1 = b[c];
        s_n0 += v0 * v0;
        s_n1 += v1 * v1;
        s_dot += v0 * v1;
    }
    s_n0 = simd_sum(s_n0);
    s_n1 = simd_sum(s_n1);
    s_dot = simd_sum(s_dot);

    threadgroup float sm_n0[8], sm_n1[8], sm_dot[8], s_alpha_eff, s_rho;
    if (lane == 0u) {
        sm_n0[warp] = s_n0;
        sm_n1[warp] = s_n1;
        sm_dot[warp] = s_dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float tn0 = (lane < 8u) ? sm_n0[lane] : 0.0f;
        float tn1 = (lane < 8u) ? sm_n1[lane] : 0.0f;
        float tdot = (lane < 8u) ? sm_dot[lane] : 0.0f;
        tn0 = simd_sum(tn0);
        tn1 = simd_sum(tn1);
        tdot = simd_sum(tdot);
        if (lane == 0u) {
            float n0 = sqrt(fmax(tn0, 1e-12f));
            float n1 = sqrt(fmax(tn1, 1e-12f));
            float cos_s = fmin(1.0f, fmax(-1.0f, tdot / (n0 * n1 + 1e-12f)));
            float rho = fmin(1.25f, n0 / (n1 + 1e-12f));
            float angular_delta = sqrt(fmax(0.0f, 2.0f * (1.0f - cos_s)));
            float g_stab = (cos_s <= 0.0f) ? 0.0f : sigmoid_exact(6.0f * (cos_s - 0.35f));
            float ex = fmax(0.0f, angular_delta - 0.65f);
            float g_jump = 1.0f / (1.0f + ex * ex);
            float boost = 1.0f + 0.35f * (1.0f - fmax(cos_s, 0.0f));
            float a_max = fmin(0.60f, 1.40f * alpha_base);
            float raw_a = alpha_base * g_stab * g_jump * boost;
            s_alpha_eff = fmin(a_max, fmax(0.0f, raw_a));
            s_rho = rho;
            if (has_drift != 0u) out_drift[rs] = angular_delta;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ae = s_alpha_eff;
    float one_m = 1.0f - ae;
    float ae_rho = ae * s_rho;
    for (int32_t c = int32_t(tid); c < h_dim; c += 256) {
        b[c] = one_m * a[c] + ae_rho * b[c];
    }
}

// Loop v4 kernels
kernel void qwen4_loop_v4_entry_prep_kernel(
    device const float* anchor [[buffer(0)]],
    device const float* s_prev [[buffer(1)]],
    device const float* norm_a_w1p [[buffer(2)]],
    device const float* norm_s_w1p [[buffer(3)]],
    device float* cat_out [[buffer(4)]],
    device float* s_hat_out [[buffer(5)]],
    constant int32_t& h_dim [[buffer(6)]],
    constant int32_t& hc_count [[buffer(7)]],
    constant int32_t& s_hat_rms_match [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint rs [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint r = rs / uint(hc_count);
    uint s = rs % uint(hc_count);
    uint lane = tid & 31u;
    uint warp = tid >> 5;

    device const float* af = anchor + ulong(rs) * ulong(h_dim);
    device const float* sf = s_prev + ulong(rs) * ulong(h_dim);
    device const float* wa = norm_a_w1p + ulong(s) * ulong(h_dim);
    device const float* ws = norm_s_w1p + ulong(s) * ulong(h_dim);
    ulong hc_dim = ulong(hc_count) * ulong(h_dim);
    device float* cat_ns = cat_out + ulong(r) * (2ul * hc_dim) + ulong(s) * ulong(h_dim);
    device float* cat_na = cat_out + ulong(r) * (2ul * hc_dim) + hc_dim + ulong(s) * ulong(h_dim);
    device float* sh_dst = s_hat_out + ulong(rs) * ulong(h_dim);

    float sum_a = 0.0f, sum_s = 0.0f;
    for (int32_t c = int32_t(tid); c < h_dim; c += 256) {
        float va = af[c];
        float vs = sf[c];
        sum_a += va * va;
        sum_s += vs * vs;
    }
    sum_a = simd_sum(sum_a);
    sum_s = simd_sum(sum_s);
    threadgroup float sm_a[8], sm_s[8], s_rms_a, s_inv_a, s_inv_s, s_scale;
    if (lane == 0u) {
        sm_a[warp] = sum_a;
        sm_s[warp] = sum_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float ta = (lane < 8u) ? sm_a[lane] : 0.0f;
        float ts = (lane < 8u) ? sm_s[lane] : 0.0f;
        ta = simd_sum(ta);
        ts = simd_sum(ts);
        if (lane == 0u) {
            float rms_a = sqrt(ta / float(h_dim) + eps);
            s_rms_a = rms_a;
            s_inv_a = 1.0f / rms_a;
            s_inv_s = rsqrt(ts / float(h_dim) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_a = s_inv_a;
    float inv_s = s_inv_s;
    float sum_ns = 0.0f;
    for (int32_t c = int32_t(tid); c < h_dim; c += 256) {
        float ns = sf[c] * inv_s * ws[c];
        float na = af[c] * inv_a * wa[c];
        cat_ns[c] = ns;
        cat_na[c] = na;
        sum_ns += ns * ns;
    }
    if (s_hat_rms_match != 0) {
        sum_ns = simd_sum(sum_ns);
        if (lane == 0u) sm_s[warp] = sum_ns;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float tns = (lane < 8u) ? sm_s[lane] : 0.0f;
            tns = simd_sum(tns);
            if (lane == 0u) {
                float rms_ns = sqrt(tns / float(h_dim) + eps);
                s_scale = s_rms_a / rms_ns;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid == 0u) s_scale = s_rms_a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sc = s_scale;
    for (int32_t c = int32_t(tid); c < h_dim; c += 256) {
        sh_dst[c] = cat_ns[c] * sc;
    }
}

kernel void qwen4_loop_v4_entry_finish_kernel(
    device const float* anchor [[buffer(0)]],
    device const float* s_hat [[buffer(1)]],
    device const float* delta [[buffer(2)]],
    device const float* gs_tanh [[buffer(3)]],
    device const float* gm_eff [[buffer(4)]],
    device float* h_out [[buffer(5)]],
    constant int32_t& h_dim [[buffer(6)]],
    constant int32_t& hc_count [[buffer(7)]],
    constant int32_t& delta_rms_match [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint rs [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint s = rs % uint(hc_count);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    device const float* af = anchor + ulong(rs) * ulong(h_dim);
    device const float* sh = s_hat + ulong(rs) * ulong(h_dim);
    device const float* dl = delta + ulong(rs) * ulong(h_dim);
    device const float* gs = gs_tanh + ulong(s) * ulong(h_dim);
    device const float* gm = gm_eff + ulong(s) * ulong(h_dim);
    device float* dst = h_out + ulong(rs) * ulong(h_dim);

    float scale = 1.0f;
    threadgroup float sm_a[8], sm_d[8], s_sc;
    if (delta_rms_match != 0) {
        float sum_a = 0.0f, sum_d = 0.0f;
        for (int32_t c = int32_t(tid); c < h_dim; c += 256) {
            sum_a += af[c] * af[c];
            sum_d += dl[c] * dl[c];
        }
        sum_a = simd_sum(sum_a);
        sum_d = simd_sum(sum_d);
        if (lane == 0u) {
            sm_a[warp] = sum_a;
            sm_d[warp] = sum_d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float ta = (lane < 8u) ? sm_a[lane] : 0.0f;
            float td = (lane < 8u) ? sm_d[lane] : 0.0f;
            ta = simd_sum(ta);
            td = simd_sum(td);
            if (lane == 0u) s_sc = sqrt(ta / float(h_dim) + eps) / sqrt(td / float(h_dim) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scale = s_sc;
    }
    for (int32_t c = int32_t(tid); c < h_dim; c += 256) {
        float va = af[c];
        dst[c] = va + gs[c] * (sh[c] - va) + gm[c] * (dl[c] * scale);
    }
}

kernel void qwen4_loop_v4_mixer_finish_kernel(
    device float* h_inout [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* one_plus_dk_eff [[buffer(2)]],
    device const float* gamma_eff [[buffer(3)]],
    constant int32_t& h_dim [[buffer(4)]],
    constant int32_t& hc_count [[buffer(5)]],
    constant int32_t& delta_rms_match [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint rs [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint s = rs % uint(hc_count);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    device float* hx = h_inout + ulong(rs) * ulong(h_dim);
    device const float* dl = delta + ulong(rs) * ulong(h_dim);
    device const float* dk = one_plus_dk_eff + ulong(s) * ulong(h_dim);
    device const float* gm = gamma_eff + ulong(s) * ulong(h_dim);

    float scale = 1.0f;
    threadgroup float sm_x[8], sm_d[8], s_sc;
    if (delta_rms_match != 0) {
        float sum_x = 0.0f, sum_d = 0.0f;
        for (int32_t c = int32_t(tid); c < h_dim; c += 256) {
            sum_x += hx[c] * hx[c];
            sum_d += dl[c] * dl[c];
        }
        sum_x = simd_sum(sum_x);
        sum_d = simd_sum(sum_d);
        if (lane == 0u) {
            sm_x[warp] = sum_x;
            sm_d[warp] = sum_d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float tx = (lane < 8u) ? sm_x[lane] : 0.0f;
            float td = (lane < 8u) ? sm_d[lane] : 0.0f;
            tx = simd_sum(tx);
            td = simd_sum(td);
            if (lane == 0u) s_sc = sqrt(tx / float(h_dim) + eps) / sqrt(td / float(h_dim) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scale = s_sc;
    }
    for (int32_t c = int32_t(tid); c < h_dim; c += 256) {
        hx[c] = dk[c] * hx[c] + gm[c] * (dl[c] * scale);
    }
}

kernel void qwen4_loop_v4_loop_cd_kernel(
    device float* h_inout [[buffer(0)]],
    device const float* h_ref [[buffer(1)]],
    constant int32_t& span_dim [[buffer(2)]],
    constant float& omega [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    device float* hx = h_inout + ulong(blk) * ulong(span_dim);
    device const float* hr = h_ref + ulong(blk) * ulong(span_dim);

    float sum_h = 0.0f, sum_ext = 0.0f;
    for (int32_t c = int32_t(tid); c < span_dim; c += 256) {
        float vh = hx[c];
        float ve = vh + omega * (vh - hr[c]);
        sum_h += vh * vh;
        sum_ext += ve * ve;
    }
    sum_h = simd_sum(sum_h);
    sum_ext = simd_sum(sum_ext);
    threadgroup float sm_h[8], sm_e[8], s_sc;
    if (lane == 0u) {
        sm_h[warp] = sum_h;
        sm_e[warp] = sum_ext;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float th = (lane < 8u) ? sm_h[lane] : 0.0f;
        float te = (lane < 8u) ? sm_e[lane] : 0.0f;
        th = simd_sum(th);
        te = simd_sum(te);
        if (lane == 0u) s_sc = sqrt(th / float(span_dim) + eps) / sqrt(te / float(span_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = s_sc;
    for (int32_t c = int32_t(tid); c < span_dim; c += 256) {
        float vh = hx[c];
        hx[c] = (vh + omega * (vh - hr[c])) * sc;
    }
}

// PLE Kernels
kernel void qwen4_ple_gate_kernel(
    device const float* key_normed [[buffer(0)]],
    device const float* query_normed [[buffer(1)]],
    device const float* value [[buffer(2)]],
    device float* gated_out [[buffer(3)]],
    constant int32_t& h_dim [[buffer(4)]],
    constant int32_t& hc_count [[buffer(5)]],
    uint rs [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint r = rs / uint(hc_count);
    device const float* k = key_normed + ulong(rs) * ulong(h_dim);
    device const float* q = query_normed + ulong(rs) * ulong(h_dim);
    device const float* v = value + ulong(r) * ulong(h_dim);
    device float* dst = gated_out + ulong(rs) * ulong(h_dim);

    float dot = 0.0f;
    for (int32_t c = int32_t(tid); c < h_dim; c += 256) {
        dot = fma(k[c], q[c], dot);
    }
    dot = simd_sum(dot);
    threadgroup float s_red[8];
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    if (lane == 0u) s_red[warp] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float tot = (lane < 8u) ? s_red[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) {
            float d_scaled = tot * rsqrt(float(h_dim));
            float mag = sqrt(fmax(fabs(d_scaled), 1e-6f));
            float signed_g = (d_scaled > 0.0f) ? mag : ((d_scaled < 0.0f) ? -mag : 0.0f);
            s_red[0] = sigmoid_exact(signed_g);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = s_red[0];
    for (int32_t c = int32_t(tid); c < h_dim; c += 256) {
        dst[c] = g * v[c];
    }
}

kernel void qwen4_ple_dilated_conv_add_kernel(
    device float* h_inout [[buffer(0)]],
    device const float* gated_raw [[buffer(1)]],
    device const float* gated_normed [[buffer(2)]],
    device const uint16_t* conv_w_f16 [[buffer(3)]],
    device float* hist [[buffer(4)]],
    device float* hist_snaps [[buffer(5)]],
    constant int32_t& rows [[buffer(6)]],
    constant int32_t& C [[buffer(7)]],
    constant uint32_t& has_snaps [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    int32_t c = int32_t(gid);
    if (c >= C) return;
    device const uint16_t* hw = conv_w_f16 + ulong(c) * 4ul;
    float w0 = f16_to_f32(hw[0]);
    float w1 = f16_to_f32(hw[1]);
    float w2 = f16_to_f32(hw[2]);
    float w3 = f16_to_f32(hw[3]);

    device float* st = hist + ulong(c) * 9ul;
    float hbuf[9];
    for (int i = 0; i < 9; ++i) hbuf[i] = st[i];

    for (int32_t r = 0; r < rows; ++r) {
        ulong idx = ulong(r) * ulong(C) + ulong(c);
        float xn = gated_normed[idx];
        float conv_v = hbuf[0] * w0 + hbuf[3] * w1 + hbuf[6] * w2 + xn * w3;
        float conv_silu = silu_f32(conv_v);
        h_inout[idx] += gated_raw[idx] + conv_silu;
        for (int i = 0; i < 8; ++i) hbuf[i] = hbuf[i + 1];
        hbuf[8] = xn;
        if (has_snaps != 0u && r + 1 < rows) {
            device float* sn = hist_snaps + (ulong(r) * ulong(C) + ulong(c)) * 9ul;
            for (int i = 0; i < 9; ++i) sn[i] = hbuf[i];
        }
    }
    for (int i = 0; i < 9; ++i) st[i] = hbuf[i];
}
