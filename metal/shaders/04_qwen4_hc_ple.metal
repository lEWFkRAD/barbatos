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
