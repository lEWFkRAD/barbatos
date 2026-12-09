// ============================================================================
// Qwen4 Gated DeltaNet (GDN) Linear-Attention Kernels (qwen4_gdn.cu parity)
// ============================================================================

inline float softplus_exact(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

// Single-lane causal depthwise conv1d (K=4) + SiLU + optional snapshot capture
kernel void qwen4_gdn_conv1d_silu_kernel(
    device const float* qkv_in [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device float* conv_snaps [[buffer(3)]],
    device float* qkv_out [[buffer(4)]],
    constant int32_t& rows [[buffer(5)]],
    constant int32_t& C [[buffer(6)]],
    constant uint32_t& has_snaps [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    int32_t c = int32_t(gid);
    if (c >= C) return;
    device const float* w = conv_w + ulong(c) * 4ul;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    device float* st = conv_state + ulong(c) * 3ul;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int32_t r = 0; r < rows; ++r) {
        float x = qkv_in[ulong(r) * ulong(C) + ulong(c)];
        float y = fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3)));
        qkv_out[ulong(r) * ulong(C) + ulong(c)] = silu_f32(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (has_snaps != 0u && r + 1 < rows) {
            device float* sn = conv_snaps + (ulong(r) * ulong(C) + ulong(c)) * 3ul;
            sn[0] = s0;
            sn[1] = s1;
            sn[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// Batched K-step causal depthwise conv1d + SiLU + optional snapshot capture across `batch` slots
kernel void qwen4_gdn_conv1d_silu_batch_kernel(
    device const float* qkv_in [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    constant uint64_t* conv_gpu_addrs [[buffer(2)]],
    device float* conv_snaps_visit [[buffer(3)]],
    device float* qkv_out [[buffer(4)]],
    constant int32_t& batch [[buffer(5)]],
    constant int32_t& k_steps [[buffer(6)]],
    constant int32_t& C [[buffer(7)]],
    constant uint32_t& has_snaps [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t c = int32_t(tgp.x * 256u + tid);
    int32_t b = int32_t(tgp.y);
    if (c >= C || b >= batch) return;

    device const float* w = conv_w + ulong(c) * 4ul;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    device float* st = reinterpret_cast<device float*>(conv_gpu_addrs[b]) + ulong(c) * 3ul;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    int32_t n_snaps = k_steps - 1;

    for (int32_t r = 0; r < k_steps; ++r) {
        ulong row = ulong(b) * ulong(k_steps) + ulong(r);
        float x = qkv_in[row * ulong(C) + ulong(c)];
        float y = fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3)));
        qkv_out[row * ulong(C) + ulong(c)] = silu_f32(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (has_snaps != 0u && r < n_snaps) {
            device float* sn = conv_snaps_visit + ((ulong(b) * ulong(n_snaps) + ulong(r)) * ulong(C) + ulong(c)) * 3ul;
            sn[0] = s0;
            sn[1] = s1;
            sn[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// Unified single-lane GDN recurrence (head_dim == 128):
// mode 0 = in-place update ssm_state (prefill & decode)
// mode 1 = in-place update + intermediate ssm_snaps (snap)
// mode 2 = read-only ssm_state + compact gdn_log_visit (log)
// Grid: (num_v_heads, 4, 1), TG: 128
kernel void qwen4_gdn_recurrence_128_kernel(
    device const float* qkv_silu [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* beta_raw [[buffer(2)]],
    device const float* ssm_a [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* ssm_state [[buffer(5)]],
    device float* aux_out [[buffer(6)]], // ssm_snaps (mode 1) or gdn_log_visit (mode 2)
    device float* out [[buffer(7)]],
    constant int32_t& rows [[buffer(8)]],
    constant int32_t& num_k_heads [[buffer(9)]],
    constant int32_t& num_v_heads [[buffer(10)]],
    constant int32_t& mode [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t hv = int32_t(tgp.x);
    int32_t v_blk = int32_t(tgp.y);
    if (hv >= num_v_heads || v_blk >= 4) return;
    int32_t hk = hv % num_k_heads;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    int32_t v = v_blk * 32 + int32_t(lane);
    int32_t k_base = int32_t(warp) * 32;
    int32_t conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    int32_t q_off = hk * 128;
    int32_t k_off = num_k_heads * 128 + hk * 128;
    int32_t v_off = num_k_heads * 2 * 128 + hv * 128;
    float a_val = ssm_a[hv];
    float dt_b = dt_bias[hv];
    float q_scale = rsqrt(128.0f);

    int32_t log_k_elems = num_k_heads * 128;
    int32_t log_v_elems = num_v_heads * 128;
    int32_t log_row_stride = log_k_elems + log_v_elems + 2 * num_v_heads;

    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_red_q[4];
    threadgroup float s_red_k[4];
    threadgroup float s_part_kv[4][32];
    threadgroup float s_part_ov[4][32];
    threadgroup float s_q_inv;
    threadgroup float s_k_inv;

    device float* st_head = ssm_state + ulong(hv) * 16384ul;
    float col[32];
    for (int kk = 0; kk < 32; ++kk) {
        col[kk] = st_head[ulong(k_base + kk) * 128ul + ulong(v)];
    }

    for (int32_t r = 0; r < rows; ++r) {
        device const float* row_qkv = qkv_silu + ulong(r) * ulong(conv_dim);
        float qv = row_qkv[q_off + int32_t(tid)];
        float kv = row_qkv[k_off + int32_t(tid)];

        float q_sq = simd_sum(qv * qv);
        float k_sq = simd_sum(kv * kv);
        if (lane == 0u) {
            s_red_q[warp] = q_sq;
            s_red_k[warp] = k_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float tq = (lane < 4u) ? s_red_q[lane] : 0.0f;
            float tk = (lane < 4u) ? s_red_k[lane] : 0.0f;
            tq = simd_sum(tq);
            tk = simd_sum(tk);
            if (lane == 0u) {
                s_q_inv = rsqrt(tq + 1e-6f) * q_scale;
                s_k_inv = rsqrt(tk + 1e-6f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sk_val = kv * s_k_inv;
        s_q[tid] = qv * s_q_inv;
        s_k[tid] = sk_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float decay = exp(a_val * softplus_exact(alpha[ulong(r) * ulong(num_v_heads) + ulong(hv)] + dt_b));
        float beta = sigmoid_exact(beta_raw[ulong(r) * ulong(num_v_heads) + ulong(hv)]);
        float vt = row_qkv[v_off + v];

        if (mode == 2) {
            device float* log_row = aux_out + ulong(r) * ulong(log_row_stride);
            if (hv < num_k_heads && v_blk == 0) {
                log_row[hk * 128 + int32_t(tid)] = sk_val;
            }
            if (warp == 0u) {
                log_row[log_k_elems + hv * 128 + v] = vt;
                if (v_blk == 0 && lane == 0u) {
                    log_row[log_k_elems + log_v_elems + hv] = decay;
                    log_row[log_k_elems + log_v_elems + num_v_heads + hv] = beta;
                }
            }
        }

        float kv_p = 0.0f;
        for (int kk = 0; kk < 32; ++kk) {
            float sv = col[kk] * decay;
            col[kk] = sv;
            kv_p = fma(sv, s_k[k_base + kk], kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kv_mem = s_part_kv[0][lane] + s_part_kv[1][lane] + s_part_kv[2][lane] + s_part_kv[3][lane];

        float delta = (vt - kv_mem) * beta;
        float ov_p = 0.0f;
        for (int kk = 0; kk < 32; ++kk) {
            float sv = fma(s_k[k_base + kk], delta, col[kk]);
            col[kk] = sv;
            ov_p = fma(sv, s_q[k_base + kk], ov_p);
        }
        s_part_ov[warp][lane] = ov_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            out[ulong(r) * ulong(num_v_heads) * 128ul + ulong(hv) * 128ul + ulong(v)] =
                s_part_ov[0][lane] + s_part_ov[1][lane] + s_part_ov[2][lane] + s_part_ov[3][lane];
        }
        if (mode == 1 && r + 1 < rows) {
            device float* sn_head = aux_out + (ulong(r) * ulong(num_v_heads) + ulong(hv)) * 16384ul;
            for (int kk = 0; kk < 32; ++kk) {
                sn_head[ulong(k_base + kk) * 128ul + ulong(v)] = col[kk];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (mode != 2) {
        for (int kk = 0; kk < 32; ++kk) {
            st_head[ulong(k_base + kk) * 128ul + ulong(v)] = col[kk];
        }
    }
}

// Chunked V-Split WY-8 Exact FP32 simdgroup_float8x8 GDN Prefill Recurrence (rows >= 32, head_dim == 128)
// Only ~11 KB TG memory (3x higher occupancy!), 5 barriers per 8 tokens, ZERO sPart/sO/sDelta reductions!
// Grid: (num_v_heads, 4, 1), TG: 128 (4 warps; warp w holds S[0..127][v_base + w*8 .. +7] in 16 float8x8 regs!)
kernel void qwen4_gdn_recurrence_128_wy16_kernel(
    device const float* qkv_silu [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* beta_raw [[buffer(2)]],
    device const float* ssm_a [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* ssm_state [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant int32_t& rows [[buffer(7)]],
    constant int32_t& num_k_heads [[buffer(8)]],
    constant int32_t& num_v_heads [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t hv = int32_t(tgp.x);
    int32_t v_blk = int32_t(tgp.y);
    if (hv >= num_v_heads || v_blk >= 4) return;
    int32_t hk = hv % num_k_heads;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    int32_t v_base = v_blk * 32;
    int32_t vc = int32_t(warp) * 8;
    int32_t conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    int32_t q_off = hk * 128;
    int32_t k_off = num_k_heads * 128 + hk * 128;
    int32_t v_off = num_k_heads * 2 * 128 + hv * 128;
    float a_val = ssm_a[hv];
    float dt_b = dt_bias[hv];
    float q_scale = rsqrt(128.0f);

    // Total TG memory: 4224*2 + 1152 + 256*8 + 64 = 11,712 B (< 12 KB, zero bank conflicts!)
    threadgroup float sQ[8][132];
    threadgroup float sK[8][132];
    threadgroup float sV[8][36];
    threadgroup float sGram[4][8][8]; // [0,1]=K@K^T halves, [2,3]=Q@K^T halves -> reused for T_bk, T_bv, A_qk, DiagK!
    threadgroup float sL[8][8];
    threadgroup float sDiag[8][8];
    threadgroup float sDiagQ[8][8];
    threadgroup float sG[8];
    threadgroup float sBeta[8];

    // Each warp holds S[0..127][v_base + warp*8 .. +7] in 16 simdgroup_float8x8 regs (32 floats/thread!)
    device float* st_head = ssm_state + ulong(hv) * 16384ul;
    simdgroup_float8x8 S_reg[16];
    for (int ik = 0; ik < 16; ++ik) {
        simdgroup_load(S_reg[ik], st_head + ulong(ik * 8) * 128ul + ulong(v_base + vc), 128ul);
    }

    for (int32_t r0 = 0; r0 < rows; r0 += 8) {
        int32_t C = min(8, rows - r0);

        // Step 1: Load & L2-normalize 8 rows of q, k (2 rows/warp, zero barriers!), plus v, g, beta
        if (warp == 0u && lane < 8u) {
            int32_t rl = int32_t(lane);
            float g_val = 0.0f;
            float b_val = 0.0f;
            if (rl < C) {
                ulong idx = ulong(r0 + rl) * ulong(num_v_heads) + ulong(hv);
                g_val = a_val * softplus_exact(alpha[idx] + dt_b);
                b_val = sigmoid_exact(beta_raw[idx]);
            }
            sG[rl] = simd_prefix_inclusive_sum(g_val);
            sBeta[rl] = b_val;
        }
        for (int i = 0; i < 2; ++i) {
            int32_t rl = int32_t(warp) * 2 + i;
            if (rl < C) {
                device const float* row_qkv = qkv_silu + ulong(r0 + rl) * ulong(conv_dim);
                uint c0 = lane, c1 = lane + 32u, c2 = lane + 64u, c3 = lane + 96u;
                float q0 = row_qkv[q_off + int32_t(c0)], q1 = row_qkv[q_off + int32_t(c1)];
                float q2 = row_qkv[q_off + int32_t(c2)], q3 = row_qkv[q_off + int32_t(c3)];
                float k0 = row_qkv[k_off + int32_t(c0)], k1 = row_qkv[k_off + int32_t(c1)];
                float k2 = row_qkv[k_off + int32_t(c2)], k3 = row_qkv[k_off + int32_t(c3)];
                float q_inv = rsqrt(simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + 1e-6f) * q_scale;
                float k_inv = rsqrt(simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + 1e-6f);
                sQ[rl][c0] = q0 * q_inv; sQ[rl][c1] = q1 * q_inv;
                sQ[rl][c2] = q2 * q_inv; sQ[rl][c3] = q3 * q_inv;
                sK[rl][c0] = k0 * k_inv; sK[rl][c1] = k1 * k_inv;
                sK[rl][c2] = k2 * k_inv; sK[rl][c3] = k3 * k_inv;
                sV[rl][lane] = row_qkv[v_off + v_base + int32_t(lane)];
            } else {
                sQ[rl][lane + 0u] = 0.0f; sQ[rl][lane + 32u] = 0.0f;
                sQ[rl][lane + 64u] = 0.0f; sQ[rl][lane + 96u] = 0.0f;
                sK[rl][lane + 0u] = 0.0f; sK[rl][lane + 32u] = 0.0f;
                sK[rl][lane + 64u] = 0.0f; sK[rl][lane + 96u] = 0.0f;
                sV[rl][lane] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 1

        // Step 2: 4 warps compute 8x8 Gram matrices + o_acc = Q @ S_reg (kept in registers!)
        {
            int32_t k0 = int32_t(warp & 1u) * 64;
            simdgroup_float8x8 g_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int ks = 0; ks < 64; ks += 8) {
                simdgroup_float8x8 ma, mb;
                if (warp < 2u) {
                    simdgroup_load(ma, &sK[0][k0 + ks], 132);
                } else {
                    simdgroup_load(ma, &sQ[0][k0 + ks], 132);
                }
                simdgroup_load(mb, &sK[0][k0 + ks], 132, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(g_acc, ma, mb, g_acc);
            }
            simdgroup_store(g_acc, &sGram[warp][0][0], 8);
        }

        simdgroup_float8x8 o_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int ik = 0; ik < 16; ++ik) {
            simdgroup_float8x8 mq;
            simdgroup_load(mq, &sQ[0][ik * 8], 132);
            simdgroup_multiply_accumulate(o_acc, mq, S_reg[ik], o_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 2

        // Step 3 (Zero inner TG barrier!):
        // Warp 0 reduces sL, inverts T=(I+L)^{-1}, writes -T_bk (sGram[0]) & T_bv (sGram[1])
        // Warp 1 reduces sAqk (sGram[2])
        // Warp 2 fills sDiag, sDiagQ, sGram[3]=DiagK (Wait: wait until Warp 1 reads sGram[3]!)
        // -> Even cleaner: Warp 0 does sL + T + T_bk + T_bv; Warp 1 does sAqk + DiagK (after reading sGram[3]); Warp 2 does sDiag + sDiagQ!
        if (warp == 0u) {
            for (int k = 0; k < 2; ++k) {
                uint idx = lane + uint(k * 32);
                int32_t ti = int32_t(idx >> 3);
                int32_t tj = int32_t(idx & 7u);
                float kk = sGram[0][ti][tj] + sGram[1][ti][tj];
                sL[ti][tj] = (ti > tj && ti < C) ? (kk * sBeta[ti] * exp(sG[ti] - sG[tj])) : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 8u) {
                int32_t j = int32_t(lane);
                float t_col[8];
                for (int i = 0; i < 8; ++i) t_col[i] = (i == j) ? 1.0f : 0.0f;
                for (int i = 1; i < 8; ++i) {
                    float sum = 0.0f;
                    for (int m = j; m < i; ++m) sum = fma(sL[i][m], t_col[m], sum);
                    if (i > j) t_col[i] = -sum;
                }
                float bj = sBeta[j];
                float egj = exp(sG[j]);
                for (int i = 0; i < 8; ++i) {
                    float tv = t_col[i] * bj;
                    sGram[0][i][j] = -tv * egj; // -T_bk
                    sGram[1][i][j] = tv;        //  T_bv
                }
            }
        } else if (warp == 1u) {
            float g_end = sG[7];
            for (int k = 0; k < 2; ++k) {
                uint idx = lane + uint(k * 32);
                int32_t ti = int32_t(idx >> 3);
                int32_t tj = int32_t(idx & 7u);
                float qk = sGram[2][ti][tj] + sGram[3][ti][tj];
                if (ti > tj && ti < C) {
                    sGram[2][ti][tj] = qk * exp(sG[ti] - sG[tj]);
                } else if (ti == tj && ti < C) {
                    sGram[2][ti][tj] = qk;
                } else {
                    sGram[2][ti][tj] = 0.0f;
                }
                sGram[3][ti][tj] = (ti == tj) ? exp(g_end - sG[ti]) : 0.0f; // DiagK
            }
        } else if (warp == 2u) {
            float g_end = sG[7];
            float e_end = exp(g_end);
            for (int k = 0; k < 2; ++k) {
                uint idx = lane + uint(k * 32);
                uint dr = idx >> 3;
                uint dc = idx & 7u;
                sDiag[dr][dc] = (dr == dc) ? e_end : 0.0f;
                sDiagQ[dr][dc] = (dr == dc) ? exp(sG[dr]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 3

        // Step 4: 4 warps compute W_neg = (-T_bk) @ sK -> overwrite sQ[8][132]
        {
            simdgroup_float8x8 mtbk;
            simdgroup_load(mtbk, &sGram[0][0][0], 8);
            int32_t k_w = int32_t(warp) * 32;
            for (int ik = 0; ik < 4; ++ik) {
                simdgroup_float8x8 mk;
                simdgroup_load(mk, &sK[0][k_w + ik * 8], 132);
                simdgroup_float8x8 mw = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(mw, mtbk, mk, mw);
                simdgroup_store(mw, &sQ[0][k_w + ik * 8], 132);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 4

        // Step 5: 100% Warp-independent MMA! ZERO BARRIERS!
        simdgroup_float8x8 mtbv, mv;
        simdgroup_load(mtbv, &sGram[1][0][0], 8);
        simdgroup_load(mv, &sV[0][vc], 36);
        simdgroup_float8x8 d_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(d_acc, mtbv, mv, d_acc);
        for (int ik = 0; ik < 16; ++ik) {
            simdgroup_float8x8 mw;
            simdgroup_load(mw, &sQ[0][ik * 8], 132);
            simdgroup_multiply_accumulate(d_acc, mw, S_reg[ik], d_acc);
        }

        simdgroup_float8x8 mDiagQ, mAqk;
        simdgroup_load(mDiagQ, &sDiagQ[0][0], 8);
        simdgroup_load(mAqk, &sGram[2][0][0], 8);
        simdgroup_float8x8 o_final = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(o_final, mDiagQ, o_acc, o_final);
        simdgroup_multiply_accumulate(o_final, mAqk, d_acc, o_final);

        if (C == 8) {
            ulong out_stride = ulong(num_v_heads) * 128ul;
            device float* dst = out + ulong(r0) * out_stride + ulong(hv) * 128ul + ulong(v_base + vc);
            simdgroup_store(o_final, dst, out_stride);
        } else {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(o_final, &sV[0][vc], 36);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = 0; i < 2; ++i) {
                int32_t rl = int32_t(lane >> 3) + i * 4;
                int32_t col = int32_t(lane & 7u);
                if (rl < C) {
                    out[(ulong(r0 + rl) * ulong(num_v_heads) + ulong(hv)) * 128ul + ulong(v_base + vc + col)] = sV[rl][vc + col];
                }
            }
        }

        simdgroup_float8x8 mDiag, mDiagK;
        simdgroup_load(mDiag, &sDiag[0][0], 8);
        simdgroup_load(mDiagK, &sGram[3][0][0], 8);
        simdgroup_float8x8 d_scaled = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(d_scaled, mDiagK, d_acc, d_scaled);
        for (int ik = 0; ik < 16; ++ik) {
            simdgroup_float8x8 mk_t;
            simdgroup_load(mk_t, &sK[0][ik * 8], 132, ulong2(0, 0), true);
            simdgroup_float8x8 s_new = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(s_new, mDiag, S_reg[ik], s_new);
            simdgroup_multiply_accumulate(s_new, mk_t, d_scaled, s_new);
            S_reg[ik] = s_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 5
    }

    // Store final S_reg back to ssm_state
    for (int ik = 0; ik < 16; ++ik) {
        simdgroup_store(S_reg[ik], st_head + ulong(ik * 8) * 128ul + ulong(v_base + vc), 128ul);
    }
}

// Batched GDN recurrence across `batch` slots (write_back=1 for 1-step decode, write_back=0 + log for batch_log)
// Grid: (num_v_heads, 4, batch), TG: 128
kernel void qwen4_gdn_recurrence_128_batch_kernel(
    device const float* qkv_silu [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* beta_raw [[buffer(2)]],
    device const float* ssm_a [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    constant uint64_t* ssm_gpu_addrs [[buffer(5)]],
    device float* gdn_log_visit [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant int32_t& batch [[buffer(8)]],
    constant int32_t& k_steps [[buffer(9)]],
    constant int32_t& num_k_heads [[buffer(10)]],
    constant int32_t& num_v_heads [[buffer(11)]],
    constant int32_t& write_log [[buffer(12)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t hv = int32_t(tgp.x);
    int32_t v_blk = int32_t(tgp.y);
    int32_t b = int32_t(tgp.z);
    if (hv >= num_v_heads || v_blk >= 4 || b >= batch) return;
    int32_t hk = hv % num_k_heads;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    int32_t v = v_blk * 32 + int32_t(lane);
    int32_t k_base = int32_t(warp) * 32;
    int32_t conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    int32_t q_off = hk * 128;
    int32_t k_off = num_k_heads * 128 + hk * 128;
    int32_t v_off = num_k_heads * 2 * 128 + hv * 128;
    float a_val = ssm_a[hv];
    float dt_b = dt_bias[hv];
    float q_scale = rsqrt(128.0f);

    int32_t log_k_elems = num_k_heads * 128;
    int32_t log_v_elems = num_v_heads * 128;
    int32_t log_row_stride = log_k_elems + log_v_elems + 2 * num_v_heads;

    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_red_q[4];
    threadgroup float s_red_k[4];
    threadgroup float s_part_kv[4][32];
    threadgroup float s_part_ov[4][32];
    threadgroup float s_q_inv;
    threadgroup float s_k_inv;

    device float* st_head = reinterpret_cast<device float*>(ssm_gpu_addrs[b]) + ulong(hv) * 16384ul;
    float col[32];
    for (int kk = 0; kk < 32; ++kk) {
        col[kk] = st_head[ulong(k_base + kk) * 128ul + ulong(v)];
    }

    for (int32_t r = 0; r < k_steps; ++r) {
        ulong row = ulong(b) * ulong(k_steps) + ulong(r);
        device const float* row_qkv = qkv_silu + row * ulong(conv_dim);
        float qv = row_qkv[q_off + int32_t(tid)];
        float kv = row_qkv[k_off + int32_t(tid)];

        float q_sq = simd_sum(qv * qv);
        float k_sq = simd_sum(kv * kv);
        if (lane == 0u) {
            s_red_q[warp] = q_sq;
            s_red_k[warp] = k_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float tq = (lane < 4u) ? s_red_q[lane] : 0.0f;
            float tk = (lane < 4u) ? s_red_k[lane] : 0.0f;
            tq = simd_sum(tq);
            tk = simd_sum(tk);
            if (lane == 0u) {
                s_q_inv = rsqrt(tq + 1e-6f) * q_scale;
                s_k_inv = rsqrt(tk + 1e-6f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sk_val = kv * s_k_inv;
        s_q[tid] = qv * s_q_inv;
        s_k[tid] = sk_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float decay = exp(a_val * softplus_exact(alpha[row * ulong(num_v_heads) + ulong(hv)] + dt_b));
        float beta = sigmoid_exact(beta_raw[row * ulong(num_v_heads) + ulong(hv)]);
        float vt = row_qkv[v_off + v];

        if (write_log != 0) {
            device float* log_row = gdn_log_visit + row * ulong(log_row_stride);
            if (hv < num_k_heads && v_blk == 0) {
                log_row[hk * 128 + int32_t(tid)] = sk_val;
            }
            if (warp == 0u) {
                log_row[log_k_elems + hv * 128 + v] = vt;
                if (v_blk == 0 && lane == 0u) {
                    log_row[log_k_elems + log_v_elems + hv] = decay;
                    log_row[log_k_elems + log_v_elems + num_v_heads + hv] = beta;
                }
            }
        }

        float kv_p = 0.0f;
        for (int kk = 0; kk < 32; ++kk) {
            float sv = col[kk] * decay;
            col[kk] = sv;
            kv_p = fma(sv, s_k[k_base + kk], kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kv_mem = s_part_kv[0][lane] + s_part_kv[1][lane] + s_part_kv[2][lane] + s_part_kv[3][lane];

        float delta = (vt - kv_mem) * beta;
        float ov_p = 0.0f;
        for (int kk = 0; kk < 32; ++kk) {
            float sv = fma(s_k[k_base + kk], delta, col[kk]);
            col[kk] = sv;
            ov_p = fma(sv, s_q[k_base + kk], ov_p);
        }
        s_part_ov[warp][lane] = ov_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            out[row * ulong(num_v_heads) * 128ul + ulong(hv) * 128ul + ulong(v)] =
                s_part_ov[0][lane] + s_part_ov[1][lane] + s_part_ov[2][lane] + s_part_ov[3][lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (write_log == 0) {
        for (int kk = 0; kk < 32; ++kk) {
            st_head[ulong(k_base + kk) * 128ul + ulong(v)] = col[kk];
        }
    }
}

// Single-lane multi-visit GDN commit/replay
kernel void qwen4_gdn_commit_all_128_kernel(
    constant uint64_t* ssm_gpu_addrs [[buffer(0)]],
    device float* ssm_base_all [[buffer(1)]],
    device const float* gdn_log_all [[buffer(2)]],
    constant int32_t& n_lin [[buffer(3)]],
    constant int32_t& max_rows [[buffer(4)]],
    constant int32_t& keep_len [[buffer(5)]],
    constant int32_t& from_base [[buffer(6)]],
    constant int32_t& num_k_heads [[buffer(7)]],
    constant int32_t& num_v_heads [[buffer(8)]],
    constant uint32_t& has_base [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t hv = int32_t(tgp.x);
    int32_t v_blk = int32_t(tgp.y);
    int32_t lin = int32_t(tgp.z);
    if (hv >= num_v_heads || v_blk >= 4 || lin >= n_lin) return;
    int32_t hk = hv % num_k_heads;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    int32_t v = v_blk * 32 + int32_t(lane);
    int32_t k_base = int32_t(warp) * 32;

    ulong state_stride = ulong(num_v_heads) * 16384ul;
    int32_t log_k_elems = num_k_heads * 128;
    int32_t log_v_elems = num_v_heads * 128;
    int32_t log_row_stride = log_k_elems + log_v_elems + 2 * num_v_heads;
    ulong log_visit_stride = ulong(max_rows) * ulong(log_row_stride);

    device float* st_dst = reinterpret_cast<device float*>(ssm_gpu_addrs[lin]) + ulong(hv) * 16384ul;
    device float* st_base = (has_base != 0u)
        ? (ssm_base_all + ulong(lin) * state_stride + ulong(hv) * 16384ul)
        : nullptr;
    device const float* st_src = (from_base != 0 && has_base != 0u) ? st_base : st_dst;
    device const float* log_visit = gdn_log_all + ulong(lin) * log_visit_stride;

    threadgroup float s_k[128];
    threadgroup float s_part_kv[4][32];

    float col[32];
    for (int kk = 0; kk < 32; ++kk) {
        float sv = st_src[ulong(k_base + kk) * 128ul + ulong(v)];
        col[kk] = sv;
        if (from_base == 0 && has_base != 0u) {
            st_base[ulong(k_base + kk) * 128ul + ulong(v)] = sv;
        }
    }

    for (int32_t r = 0; r < keep_len; ++r) {
        device const float* log_row = log_visit + ulong(r) * ulong(log_row_stride);
        s_k[tid] = log_row[hk * 128 + int32_t(tid)];
        float vt = log_row[log_k_elems + hv * 128 + v];
        float decay = log_row[log_k_elems + log_v_elems + hv];
        float beta = log_row[log_k_elems + log_v_elems + num_v_heads + hv];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_p = 0.0f;
        for (int kk = 0; kk < 32; ++kk) {
            float sv = col[kk] * decay;
            col[kk] = sv;
            kv_p = fma(sv, s_k[k_base + kk], kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kv_mem = s_part_kv[0][lane] + s_part_kv[1][lane] + s_part_kv[2][lane] + s_part_kv[3][lane];
        float delta = (vt - kv_mem) * beta;
        for (int kk = 0; kk < 32; ++kk) {
            col[kk] = fma(s_k[k_base + kk], delta, col[kk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int kk = 0; kk < 32; ++kk) {
        st_dst[ulong(k_base + kk) * 128ul + ulong(v)] = col[kk];
    }
}

// Batched multi-visit GDN commit/replay
kernel void qwen4_gdn_commit_batch_all_128_kernel(
    constant uint64_t* ssm_gpu_addrs_all [[buffer(0)]],
    device const float* gdn_log_all [[buffer(1)]],
    device const int32_t* keep_lens [[buffer(2)]],
    constant int32_t& n_lin [[buffer(3)]],
    constant int32_t& batch [[buffer(4)]],
    constant int32_t& k_steps [[buffer(5)]],
    constant int32_t& num_k_heads [[buffer(6)]],
    constant int32_t& num_v_heads [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t hv = int32_t(tgp.x);
    int32_t v_blk = int32_t(tgp.y);
    int32_t lin_b = int32_t(tgp.z);
    int32_t lin = lin_b / batch;
    int32_t b = lin_b % batch;
    if (hv >= num_v_heads || v_blk >= 4 || lin >= n_lin) return;
    int32_t keep_len = keep_lens[b];
    if (keep_len <= 0) return;

    int32_t hk = hv % num_k_heads;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    int32_t v = v_blk * 32 + int32_t(lane);
    int32_t k_base = int32_t(warp) * 32;

    int32_t log_k_elems = num_k_heads * 128;
    int32_t log_v_elems = num_v_heads * 128;
    int32_t log_row_stride = log_k_elems + log_v_elems + 2 * num_v_heads;
    ulong log_visit_stride = ulong(batch) * ulong(k_steps) * ulong(log_row_stride);

    device float* st_dst = reinterpret_cast<device float*>(ssm_gpu_addrs_all[lin * batch + b]) + ulong(hv) * 16384ul;
    device const float* log_lane = gdn_log_all + ulong(lin) * log_visit_stride + (ulong(b) * ulong(k_steps)) * ulong(log_row_stride);

    threadgroup float s_k[128];
    threadgroup float s_part_kv[4][32];

    float col[32];
    for (int kk = 0; kk < 32; ++kk) {
        col[kk] = st_dst[ulong(k_base + kk) * 128ul + ulong(v)];
    }

    for (int32_t r = 0; r < keep_len; ++r) {
        device const float* log_row = log_lane + ulong(r) * ulong(log_row_stride);
        s_k[tid] = log_row[hk * 128 + int32_t(tid)];
        float vt = log_row[log_k_elems + hv * 128 + v];
        float decay = log_row[log_k_elems + log_v_elems + hv];
        float beta = log_row[log_k_elems + log_v_elems + num_v_heads + hv];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_p = 0.0f;
        for (int kk = 0; kk < 32; ++kk) {
            float sv = col[kk] * decay;
            col[kk] = sv;
            kv_p = fma(sv, s_k[k_base + kk], kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kv_mem = s_part_kv[0][lane] + s_part_kv[1][lane] + s_part_kv[2][lane] + s_part_kv[3][lane];
        float delta = (vt - kv_mem) * beta;
        for (int kk = 0; kk < 32; ++kk) {
            col[kk] = fma(s_k[k_base + kk], delta, col[kk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int kk = 0; kk < 32; ++kk) {
        st_dst[ulong(k_base + kk) * 128ul + ulong(v)] = col[kk];
    }
}

kernel void qwen4_gdn_conv_commit_all_kernel(
    constant uint64_t* conv_gpu_addrs [[buffer(0)]],
    device const float* conv_snaps_all [[buffer(1)]],
    constant int32_t& n_lin [[buffer(2)]],
    constant int32_t& max_snaps [[buffer(3)]],
    constant int32_t& snap_idx [[buffer(4)]],
    constant int32_t& conv_elems [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t idx = int32_t(tgp.x * 256u + tid);
    int32_t lin = int32_t(tgp.y);
    if (idx >= conv_elems || lin >= n_lin) return;
    device float* dst = reinterpret_cast<device float*>(conv_gpu_addrs[lin]);
    device const float* src = conv_snaps_all + (ulong(lin) * ulong(max_snaps) + ulong(snap_idx)) * ulong(conv_elems);
    dst[idx] = src[idx];
}

kernel void qwen4_gdn_conv_commit_batch_all_kernel(
    constant uint64_t* conv_gpu_addrs_all [[buffer(0)]],
    device const float* conv_snaps_all [[buffer(1)]],
    device const int32_t* keep_lens [[buffer(2)]],
    constant int32_t& n_lin [[buffer(3)]],
    constant int32_t& batch [[buffer(4)]],
    constant int32_t& k_steps [[buffer(5)]],
    constant int32_t& conv_elems [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int32_t idx = int32_t(tgp.x * 256u + tid);
    int32_t lin_b = int32_t(tgp.y);
    int32_t lin = lin_b / batch;
    int32_t b = lin_b % batch;
    if (idx >= conv_elems || lin >= n_lin) return;
    int32_t keep_len = keep_lens[b];
    if (keep_len <= 0 || keep_len >= k_steps) return;
    int32_t n_snaps = k_steps - 1;
    int32_t snap_idx = keep_len - 1;
    device float* dst = reinterpret_cast<device float*>(conv_gpu_addrs_all[lin * batch + b]);
    device const float* src = conv_snaps_all
        + ((ulong(lin) * ulong(batch) + ulong(b)) * ulong(n_snaps) + ulong(snap_idx)) * ulong(conv_elems);
    dst[idx] = src[idx];
}

kernel void qwen4_gdn_norm_gate_kernel(
    device float* x_inout [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    constant int32_t& head_dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint rh [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    ulong base = ulong(rh) * ulong(head_dim);
    float xv = (int32_t(d) < head_dim) ? x_inout[base + d] : 0.0f;
    threadgroup float s_red[4];
    uint lane = d & 31u;
    uint warp = d >> 5;
    float sq = simd_sum(xv * xv);
    if (lane == 0u) s_red[warp] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float tot = (lane < 4u) ? s_red[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) s_red[0] = rsqrt(tot / float(head_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int32_t(d) < head_dim) {
        float normed = xv * s_red[0] * norm_w[d];
        x_inout[base + d] = normed * sigmoid_exact(z[base + d]);
    }
}

kernel void qwen4_gdn_norm_gate_q8_1row_kernel(
    device const float* x_in [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device SmemQ8_1* out_q8 [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint hv [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    ulong base = ulong(hv) * 128ul;
    float xv = x_in[base + d];
    threadgroup float s_red[4];
    uint lane = d & 31u;
    uint warp = d >> 5;
    float sq = simd_sum(xv * xv);
    if (lane == 0u) s_red[warp] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float tot = (lane < 4u) ? s_red[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) s_red[0] = rsqrt(tot / 128.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y = (xv * s_red[0] * norm_w[d]) * sigmoid_exact(z[base + d]);
    float amax = simd_max(fabs(y));
    float scale = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    int32_t qi = clamp(int32_t(rint(y * inv_s)), -127, 127);
    device SmemQ8_1* dst = out_q8 + ulong(hv) * 4ul + ulong(warp);
    dst->qs[lane] = int8_t(qi);
    if (lane == 0u) dst->d = scale;
}
