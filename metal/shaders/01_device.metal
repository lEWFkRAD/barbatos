// ============================================================================
// Device, Sampling, Penalties, & Contrastive Blend Kernels (device.cu parity)
// ============================================================================

struct GumbelSampleParams {
    float inv_temp;
    uint32_t per_row;
    uint64_t seed;
};

struct SampleTopKpParams {
    float inv_temp;
    float min_p;
    float top_p;
    int32_t top_k;
    uint64_t seed;
    uint32_t per_row;
    uint32_t _pad;
};

struct LogitPenaltyDesc {
    float presence_penalty;
    float frequency_penalty;
    float repetition_penalty;
    int32_t n_entries;
    int32_t entry_offset;
    int32_t _pad0;
    int32_t _pad1;
    int32_t _pad2;
};

kernel void vec_add_f32_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int32_t idx = int32_t(gid);
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

kernel void argmax_f32_kernel(
    device const float* logits [[buffer(0)]],
    device int32_t* out_ids [[buffer(1)]],
    constant int32_t& vocab [[buffer(2)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    device const float* row = logits + ulong(r) * ulong(vocab);
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int32_t i = int32_t(tid); i < vocab; i += int32_t(tg_size)) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    simd_argmax_reduce(best_v, best_i);

    threadgroup float sm_v[8];
    threadgroup int32_t sm_i[8];
    if ((tid & 31u) == 0u) {
        sm_v[tid >> 5] = best_v;
        sm_i[tid >> 5] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sm_v[0];
        int32_t fi = sm_i[0];
        uint n_warps = tg_size >> 5;
        for (uint w = 1u; w < n_warps; ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        out_ids[r] = fi;
    }
}

kernel void sample_gumbel_f32_kernel(
    device const float* logits [[buffer(0)]],
    device int32_t* out_ids [[buffer(1)]],
    device const GumbelSampleParams* params [[buffer(2)]],
    constant int32_t& vocab [[buffer(3)]],
    constant uint32_t& has_params [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    device const float* row = logits + ulong(r) * ulong(vocab);

    float inv_temp = 0.0f;
    uint64_t seed_val = 0ull;
    if (has_params != 0u) {
        uint idx = (params[0].per_row != 0u) ? r : 0u;
        inv_temp = params[idx].inv_temp;
        seed_val = params[idx].seed;
    }

    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int32_t i = int32_t(tid); i < vocab; i += int32_t(tg_size)) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    simd_argmax_reduce(best_v, best_i);

    threadgroup float sm_v[8];
    threadgroup int32_t sm_i[8];
    if ((tid & 31u) == 0u) {
        sm_v[tid >> 5] = best_v;
        sm_i[tid >> 5] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sm_v[0];
        int32_t fi = sm_i[0];
        uint n_warps = tg_size >> 5;
        for (uint w = 1u; w < n_warps; ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        sm_v[0] = fv;
        sm_i[0] = fi;
        if (inv_temp <= 0.0f) {
            out_ids[r] = fi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (inv_temp <= 0.0f) return;

    float row_max = sm_v[0];
    float thresh = row_max - (3.0f / inv_temp);
    uint64_t base_seed = seed_val ^ (uint64_t(r + 1u) * 0x9e3779b97f4a7c15ull);

    float s_best_v = -INFINITY;
    int32_t s_best_i = sm_i[0];
    for (int32_t i = int32_t(tid); i < vocab; i += int32_t(tg_size)) {
        float lv = row[i];
        if (lv >= thresh) {
            uint64_t z = base_seed + uint64_t(i) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            z ^= (z >> 31);
            float g = gumbel_from_u64(z);
            float v = fma(lv - row_max, inv_temp, g);
            if (v > s_best_v) {
                s_best_v = v;
                s_best_i = i;
            }
        }
    }
    simd_argmax_reduce(s_best_v, s_best_i);
    if ((tid & 31u) == 0u) {
        sm_v[tid >> 5] = s_best_v;
        sm_i[tid >> 5] = s_best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sm_v[0];
        int32_t fi = sm_i[0];
        uint n_warps = tg_size >> 5;
        for (uint w = 1u; w < n_warps; ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        out_ids[r] = fi;
    }
}

kernel void apply_penalties_f32_kernel(
    device float* logits [[buffer(0)]],
    device const LogitPenaltyDesc* descs [[buffer(1)]],
    device const int32_t* token_ids [[buffer(2)]],
    device const uint16_t* token_counts [[buffer(3)]],
    constant int32_t& vocab [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    LogitPenaltyDesc d = descs[r];
    int32_t n = d.n_entries;
    if (n <= 0) return;
    float pp = d.presence_penalty;
    float fp = d.frequency_penalty;
    float rp = d.repetition_penalty;
    bool has_rp = (rp > 0.0f && fabs(rp - 1.0f) > 1e-6f);
    if (pp == 0.0f && fp == 0.0f && !has_rp) return;

    device float* row = logits + ulong(r) * ulong(vocab);
    int32_t off = d.entry_offset;
    for (int32_t i = int32_t(tid); i < n; i += int32_t(tg_size)) {
        int32_t tok = token_ids[off + i];
        if (uint32_t(tok) < uint32_t(vocab)) {
            uint16_t cnt = token_counts[off + i];
            if (cnt > 0u) {
                float v = row[tok];
                if (has_rp) {
                    v = (v > 0.0f) ? (v / rp) : (v * rp);
                }
                if (pp != 0.0f) {
                    v -= pp;
                }
                if (fp != 0.0f) {
                    v -= fp * float(cnt);
                }
                row[tok] = v;
            }
        }
    }
}

kernel void sample_topkp_f32_kernel(
    device const float* logits [[buffer(0)]],
    device int32_t* out_ids [[buffer(1)]],
    device const SampleTopKpParams* params [[buffer(2)]],
    constant int32_t& vocab [[buffer(3)]],
    constant uint32_t& has_params [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    device const float* row = logits + ulong(r) * ulong(vocab);

    float inv_temp = 0.0f;
    float min_p = 0.05f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    uint64_t seed_val = 0ull;
    if (has_params != 0u) {
        uint idx = (params[0].per_row != 0u) ? r : 0u;
        inv_temp = params[idx].inv_temp;
        min_p = params[idx].min_p;
        top_p = params[idx].top_p;
        top_k = params[idx].top_k;
        seed_val = params[idx].seed;
    }

    // Pass 1: exact row max & greedy argmax
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int32_t i = int32_t(tid); i < vocab; i += 256) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    simd_argmax_reduce(best_v, best_i);

    threadgroup float sm_v[8];
    threadgroup int32_t sm_i[8];
    if ((tid & 31u) == 0u) {
        sm_v[tid >> 5] = best_v;
        sm_i[tid >> 5] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sm_v[0];
        int32_t fi = sm_i[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        sm_v[0] = fv;
        sm_i[0] = fi;
        if (inv_temp <= 0.0f) {
            out_ids[r] = fi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (inv_temp <= 0.0f) return;

    float row_max = sm_v[0];
    int32_t argmax_id = sm_i[0];
    float min_p_thresh = (min_p >= 1.0f) ? row_max : ((min_p > 0.0f) ? (row_max + log(min_p) / inv_temp) : -INFINITY);
    uint64_t base_seed = seed_val ^ (uint64_t(r + 1u) * 0x9e3779b97f4a7c15ull);

    int32_t eff_k = (top_k > 0) ? min(top_k, 64) : ((top_p > 0.0f && top_p < 1.0f) ? 64 : 0);
    if (eff_k == 0) {
        float s_best_v = -INFINITY;
        int32_t s_best_i = argmax_id;
        for (int32_t i = int32_t(tid); i < vocab; i += 256) {
            float lv = row[i];
            if (lv >= min_p_thresh) {
                uint64_t z = base_seed + uint64_t(i) * 0xbf58476d1ce4e5b9ull;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
                z ^= (z >> 31);
                float g = gumbel_from_u64(z);
                float v = fma(lv - row_max, inv_temp, g);
                if (v > s_best_v) {
                    s_best_v = v;
                    s_best_i = i;
                }
            }
        }
        simd_argmax_reduce(s_best_v, s_best_i);
        if ((tid & 31u) == 0u) {
            sm_v[tid >> 5] = s_best_v;
            sm_i[tid >> 5] = s_best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float fv = sm_v[0];
            int32_t fi = sm_i[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                    fv = sm_v[w];
                    fi = sm_i[w];
                }
            }
            out_ids[r] = fi;
        }
        return;
    }

    // Exact top_k (<=64) + min_p + top_p nucleus filter in threadgroup memory
    threadgroup float s_cv[512];
    threadgroup int32_t s_ci[512];
    threadgroup atomic_int s_hist[64];
    threadgroup atomic_int s_cnt;
    threadgroup float s_thresh2;
    threadgroup float s_topk_v[64];
    threadgroup int32_t s_topk_i[64];

    if (tid == 0u) {
        s_cv[0] = row_max;
        s_ci[0] = argmax_id;
        atomic_store_explicit(&s_cnt, 1, memory_order_relaxed);
    }
    if (tid < 64u) {
        atomic_store_explicit(&s_hist[tid], (tid == 0u) ? 1 : 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float window_thresh = fmax(min_p_thresh, row_max - 8.0f / inv_temp);
    for (int32_t i = int32_t(tid); i < vocab; i += 256) {
        float lv = row[i];
        if (i != argmax_id && lv >= window_thresh) {
            int32_t slot = atomic_fetch_add_explicit(&s_cnt, 1, memory_order_relaxed);
            if (slot < 512) {
                s_cv[slot] = lv;
                s_ci[slot] = i;
            }
            float diff = fmax(0.0f, (row_max - lv) * inv_temp);
            int bin = min(63, int(diff * 8.0f));
            atomic_fetch_add_explicit(&s_hist[bin], 1, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t n_cand = atomic_load_explicit(&s_cnt, memory_order_relaxed);
    if (n_cand > 512) {
        if (tid == 0u) {
            int acc = 0;
            int cut_bin = 63;
            for (int b = 0; b < 64; ++b) {
                acc += atomic_load_explicit(&s_hist[b], memory_order_relaxed);
                if (acc >= eff_k) {
                    cut_bin = b;
                    break;
                }
            }
            s_thresh2 = fmax(min_p_thresh, row_max - (float(cut_bin + 1) * 0.125f) / inv_temp);
            s_cv[0] = row_max;
            s_ci[0] = argmax_id;
            atomic_store_explicit(&s_cnt, 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float th2 = s_thresh2;
        for (int32_t i = int32_t(tid); i < vocab; i += 256) {
            float lv = row[i];
            if (i != argmax_id && lv >= th2) {
                int32_t slot = atomic_fetch_add_explicit(&s_cnt, 1, memory_order_relaxed);
                if (slot < 512) {
                    s_cv[slot] = lv;
                    s_ci[slot] = i;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        n_cand = min(atomic_load_explicit(&s_cnt, memory_order_relaxed), 512);
    }

    if (n_cand <= 0) {
        if (tid == 0u) out_ids[r] = argmax_id;
        return;
    }

    int32_t k_take = min(eff_k, n_cand);
    for (int step = 0; step < k_take; ++step) {
        float lv = -INFINITY;
        int32_t li = -1;
        for (int idx = int(tid); idx < n_cand; idx += 256) {
            float v = s_cv[idx];
            if (v > lv || (v == lv && (li < 0 || s_ci[idx] < s_ci[li]))) {
                lv = v;
                li = idx;
            }
        }
        for (ushort m = 16; m > 0; m >>= 1) {
            float ov = simd_shuffle_xor(lv, m);
            int32_t oi = simd_shuffle_xor(li, m);
            if (ov > lv || (ov == lv && oi >= 0 && (li < 0 || s_ci[oi] < s_ci[li]))) {
                lv = ov;
                li = oi;
            }
        }
        if ((tid & 31u) == 0u) {
            sm_v[tid >> 5] = lv;
            sm_i[tid >> 5] = li;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float fv = sm_v[0];
            int32_t fi = sm_i[0];
            for (int w = 1; w < 8; ++w) {
                float wv = sm_v[w];
                int32_t wi = sm_i[w];
                if (wv > fv || (wv == fv && wi >= 0 && (fi < 0 || s_ci[wi] < s_ci[fi]))) {
                    fv = wv;
                    fi = wi;
                }
            }
            if (fi >= 0) {
                s_topk_v[step] = fv;
                s_topk_i[step] = s_ci[fi];
                s_cv[fi] = -INFINITY;
            } else {
                s_topk_v[step] = -INFINITY;
                s_topk_i[step] = argmax_id;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float probs[64];
        float p_sum = 0.0f;
        for (int j = 0; j < k_take; ++j) {
            float pj = (s_topk_v[j] > -1e30f) ? exp((s_topk_v[j] - row_max) * inv_temp) : 0.0f;
            probs[j] = pj;
            p_sum += pj;
        }
        if (p_sum <= 0.0f) {
            out_ids[r] = argmax_id;
            return;
        }
        float inv_sum = 1.0f / p_sum;
        int32_t n_keep = k_take;
        if (top_p > 0.0f && top_p < 1.0f) {
            float cum = 0.0f;
            n_keep = 1;
            for (int j = 0; j < k_take; ++j) {
                cum += probs[j] * inv_sum;
                n_keep = j + 1;
                if (cum >= top_p) break;
            }
        }
        float keep_sum = 0.0f;
        for (int j = 0; j < n_keep; ++j) keep_sum += probs[j];
        uint64_t z = base_seed + 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= (z >> 31);
        float u = (float(uint32_t(z >> 41)) + 0.5f) * (1.0f / 8388608.0f);
        float target = u * keep_sum;
        float acc = 0.0f;
        int32_t chosen = s_topk_i[0];
        for (int j = 0; j < n_keep; ++j) {
            acc += probs[j];
            if (acc >= target) {
                chosen = s_topk_i[j];
                break;
            }
        }
        out_ids[r] = chosen;
    }
}

kernel void contrastive_blend_f32_kernel(
    device float* dst [[buffer(0)]],
    device const float* early [[buffer(1)]],
    constant int32_t& n [[buffer(2)]],
    constant float& alpha [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    float local_max = -INFINITY;
    for (int32_t i = int32_t(tid); i < n; i += int32_t(tg_size)) {
        local_max = fmax(local_max, dst[i]);
    }
    local_max = simd_max_f32(local_max);
    threadgroup float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = sm[0];
        uint n_warps = tg_size >> 5;
        for (uint w = 1u; w < n_warps; ++w) m = fmax(m, sm[w]);
        sm[0] = m - 2.30258509f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float thresh = sm[0];
    for (int32_t i = int32_t(tid); i < n; i += int32_t(tg_size)) {
        float v = dst[i];
        if (v >= thresh) {
            float e = early[i];
            dst[i] = isfinite(e) ? ((1.0f + alpha) * v - alpha * e) : v;
        } else {
            dst[i] = -1.0e9f;
        }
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

// Fast 2-stage parallel Top-K + exact Shannon entropy (64 TGs/row -> 1 TG/row merge).
// Requires vocab <= 64 * 256 * 16 = 262144 and 1 <= k <= 64.
// Grid: (64, rows, 1), TG: 256
kernel void topk_logits_part_kernel(
    device const float* logits [[buffer(0)]],
    device float* part_stats [[buffer(1)]],
    device float* part_vals [[buffer(2)]],
    device int32_t* part_ids [[buffer(3)]],
    constant int32_t& vocab [[buffer(4)]],
    constant int32_t& k [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint p = tgp.x;
    uint r = tgp.y;
    uint lane = tid & 31u;
    uint warp = tid >> 5;

    int32_t chunk = (vocab + 63) >> 6;
    int32_t start = int32_t(p) * chunk;
    int32_t end = min(start + chunk, vocab);
    device const float* row = logits + ulong(r) * ulong(vocab);

    float lv[16];
    int32_t li[16];
    int n_loc = 0;
    float my_v = -INFINITY;
    int32_t my_i = 0x7fffffff;
    int my_slot = -1;

    for (int32_t j = start + int32_t(tid); j < end && n_loc < 16; j += 256) {
        float v = row[j];
        lv[n_loc] = v;
        li[n_loc] = j;
        if (v > my_v || (v == my_v && j < my_i)) {
            my_v = v;
            my_i = j;
            my_slot = n_loc;
        }
        ++n_loc;
    }

    threadgroup float s_red[8];
    threadgroup float s_red2[8];
    threadgroup int32_t s_widx[8];

    float lmax = simd_max(my_v);
    if (lane == 0u) s_red[warp] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float m = simd_max((lane < 8u) ? s_red[lane] : -INFINITY);
        if (lane == 0u) s_red[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tg_max = s_red[0];
    bool valid_max = isfinite(tg_max);

    float lsum = 0.0f;
    float lwsum = 0.0f;
    if (valid_max) {
        for (int i = 0; i < n_loc; ++i) {
            float dx = lv[i] - tg_max;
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
        float s = simd_sum((lane < 8u) ? s_red[lane] : 0.0f);
        float ws = simd_sum((lane < 8u) ? s_red2[lane] : 0.0f);
        if (lane == 0u) {
            ulong soff = (ulong(r) * 64ul + ulong(p)) * 3ul;
            part_stats[soff + 0] = tg_max;
            part_stats[soff + 1] = s;
            part_stats[soff + 2] = ws;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong out_base = (ulong(r) * 64ul + ulong(p)) * ulong(k);
    for (int32_t step = 0; step < k; ++step) {
        float wv = my_v;
        int32_t wi = my_i;
        simd_argmax_reduce(wv, wi);
        if (lane == 0u) {
            s_red[warp] = wv;
            s_widx[warp] = wi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float bv = (lane < 8u) ? s_red[lane] : -INFINITY;
            int32_t bi = (lane < 8u) ? s_widx[lane] : 0x7fffffff;
            simd_argmax_reduce(bv, bi);
            if (lane == 0u) {
                s_red[0] = bv;
                s_widx[0] = bi;
                part_vals[out_base + ulong(step)] = bv;
                part_ids[out_base + ulong(step)] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int32_t win_i = s_widx[0];
        if (my_slot >= 0 && my_i == win_i) {
            lv[my_slot] = -INFINITY;
            my_v = -INFINITY;
            my_i = 0x7fffffff;
            my_slot = -1;
            for (int i = 0; i < n_loc; ++i) {
                float v = lv[i];
                int32_t idx = li[i];
                if (v > my_v || (v == my_v && idx < my_i)) {
                    my_v = v;
                    my_i = idx;
                    my_slot = i;
                }
            }
        }
    }
}

// Stage 2: Merge 64 partial stats & 64*k candidates per row -> exact top-k, probs, entropy, margin.
// Grid: (rows, 1, 1), TG: 256
kernel void topk_logits_merge_kernel(
    device const float* part_stats [[buffer(0)]],
    device const float* part_vals [[buffer(1)]],
    device const int32_t* part_ids [[buffer(2)]],
    device int32_t* out_ids [[buffer(3)]],
    device float* out_probs [[buffer(4)]],
    device float* out_entropy [[buffer(5)]],
    device float* out_margin [[buffer(6)]],
    constant int32_t& vocab [[buffer(7)]],
    constant int32_t& k [[buffer(8)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint lane = tid & 31u;
    uint warp = tid >> 5;

    threadgroup float s_red[8];
    threadgroup float s_red2[8];
    threadgroup int32_t s_widx[8];
    threadgroup float s_top_vals[64];
    threadgroup int32_t s_top_ids[64];

    // 1. Exact log-sum-exp & entropy merge across 64 parts (first 64 threads)
    float pm = -INFINITY;
    float ps = 0.0f;
    float pws = 0.0f;
    if (tid < 64u) {
        ulong soff = (ulong(r) * 64ul + ulong(tid)) * 3ul;
        pm = part_stats[soff + 0];
        ps = part_stats[soff + 1];
        pws = part_stats[soff + 2];
    }
    float lm = simd_max(pm);
    if (lane == 0u) s_red[warp] = lm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float m = simd_max((lane < 2u) ? s_red[lane] : -INFINITY);
        if (lane == 0u) s_red[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = s_red[0];
    bool valid_max = isfinite(gmax);

    float cs = 0.0f;
    float cws = 0.0f;
    if (tid < 64u && valid_max && isfinite(pm)) {
        float dm = pm - gmax;
        float sc = exp(dm);
        cs = ps * sc;
        cws = (pws + dm * ps) * sc;
    }
    cs = simd_sum(cs);
    cws = simd_sum(cws);
    if (lane == 0u) {
        s_red[warp] = cs;
        s_red2[warp] = cws;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float z = simd_sum((lane < 2u) ? s_red[lane] : 0.0f);
        float wz = simd_sum((lane < 2u) ? s_red2[lane] : 0.0f);
        if (lane == 0u) {
            s_red[0] = z;
            s_red2[0] = wz;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z_sum = valid_max ? fmax(s_red[0], 1e-30f) : 1.0f;
    float inv_z = valid_max ? (1.0f / z_sum) : 0.0f;
    float exact_entropy = valid_max ? fmax(0.0f, log(z_sum) - s_red2[0] * inv_z) : 0.0f;

    // 2. Load 64 * k <= 4096 candidates (<= 16 per thread) into registers and merge top-k!
    int32_t n_cand = 64 * k;
    ulong cbase = ulong(r) * ulong(n_cand);
    float lv[16];
    int32_t li[16];
    int n_loc = 0;
    float my_v = -INFINITY;
    int32_t my_i = 0x7fffffff;
    int my_slot = -1;
    for (int32_t j = int32_t(tid); j < n_cand && n_loc < 16; j += 256) {
        float v = part_vals[cbase + ulong(j)];
        int32_t idx = part_ids[cbase + ulong(j)];
        lv[n_loc] = v;
        li[n_loc] = idx;
        if (v > my_v || (v == my_v && idx < my_i)) {
            my_v = v;
            my_i = idx;
            my_slot = n_loc;
        }
        ++n_loc;
    }

    for (int32_t step = 0; step < k; ++step) {
        float wv = my_v;
        int32_t wi = my_i;
        simd_argmax_reduce(wv, wi);
        if (lane == 0u) {
            s_red[warp] = wv;
            s_widx[warp] = wi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float bv = (lane < 8u) ? s_red[lane] : -INFINITY;
            int32_t bi = (lane < 8u) ? s_widx[lane] : 0x7fffffff;
            simd_argmax_reduce(bv, bi);
            if (lane == 0u) {
                s_top_vals[step] = bv;
                s_top_ids[step] = bi;
                s_widx[0] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int32_t win_i = s_widx[0];
        if (my_slot >= 0 && my_i == win_i) {
            lv[my_slot] = -INFINITY;
            my_v = -INFINITY;
            my_i = 0x7fffffff;
            my_slot = -1;
            for (int i = 0; i < n_loc; ++i) {
                float v = lv[i];
                int32_t idx = li[i];
                if (v > my_v || (v == my_v && idx < my_i)) {
                    my_v = v;
                    my_i = idx;
                    my_slot = i;
                }
            }
        }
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
