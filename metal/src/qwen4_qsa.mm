#include "barbatos_metal_internal.h"

#include <cmath>
#include <unordered_set>

using namespace barbatos_metal;

namespace {

struct QsaRopeTurns {
    float hi[64];
    float lo[64];
};

struct QsaBatchSlotHost {
    uint64_t k_cache;
    uint64_t v_cache;
    uint64_t idx_k_raw_cache;
    uint64_t idx_k_blk_cache;
    int32_t max_ctx;
    int32_t _pad;
    uint64_t k_scl;
    uint64_t v_scl;
};

QsaRopeTurns make_rope_turns(int32_t n_rot, float rope_theta) {
    QsaRopeTurns t{};
    int32_t half = n_rot >> 1;
    if (half > 64) half = 64;
    constexpr double kInv2Pi = 0.15915494309189533576888376337251;
    for (int32_t i = 0; i < half; ++i) {
        double inv_freq = std::pow(static_cast<double>(rope_theta), -static_cast<double>(2 * i) / static_cast<double>(n_rot));
        double turns = inv_freq * kInv2Pi;
        float hi = static_cast<float>(turns);
        float lo = static_cast<float>(turns - static_cast<double>(hi));
        t.hi[i] = hi;
        t.lo[i] = lo;
    }
    return t;
}

bool translate_qsa_slots(
    const void* slots_dev,
    int32_t b_len,
    std::vector<QsaBatchSlotHost>& out_slots,
    std::vector<id<MTLBuffer>>& out_res
) {
    auto& rt = MetalRuntime::instance();
    const auto* src = reinterpret_cast<const QsaBatchSlotHost*>(slots_dev);
    out_slots.resize(b_len);
    out_res.clear();
    std::unordered_set<uintptr_t> seen;
    auto translate_one = [&](uint64_t cpu_ptr, uint64_t* gpu_out) -> bool {
        if (!cpu_ptr) { *gpu_out = 0; return true; }
        BufferSlice s;
        if (!rt.resolve(reinterpret_cast<const void*>(static_cast<uintptr_t>(cpu_ptr)), &s)) {
            set_error(-1, "translate_qsa_slots: untracked pointer 0x%llx", (unsigned long long)cpu_ptr);
            return false;
        }
        *gpu_out = s.gpu_addr;
        uintptr_t key = reinterpret_cast<uintptr_t>((__bridge void*)s.buf);
        if (seen.insert(key).second) out_res.push_back(s.buf);
        return true;
    };
    for (int32_t b = 0; b < b_len; ++b) {
        out_slots[b] = src[b];
        if (!translate_one(src[b].k_cache, &out_slots[b].k_cache) ||
            !translate_one(src[b].v_cache, &out_slots[b].v_cache) ||
            !translate_one(src[b].idx_k_raw_cache, &out_slots[b].idx_k_raw_cache) ||
            !translate_one(src[b].idx_k_blk_cache, &out_slots[b].idx_k_blk_cache) ||
            !translate_one(src[b].k_scl, &out_slots[b].k_scl) ||
            !translate_one(src[b].v_scl, &out_slots[b].v_scl)) {
            return false;
        }
    }
    return true;
}

int32_t qsa_q_prep_impl(
    const float* q_proj,
    const float* q_norm,
    float* q_out,
    float* gate_out,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows <= 0 || n_head <= 0 || head_dim <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sqp, sqn, sqo, sgo, spd;
    if (!rt.resolve(q_proj, &sqp) || !rt.resolve(q_norm, &sqn) || !rt.resolve(q_out, &sqo) ||
        !rt.resolve(gate_out, &sgo) || !rt.resolve_or_dummy(pos_dev, &spd)) {
        return set_error(-1, "qsa_q_prep: untracked pointer");
    }
    QsaRopeTurns turns = make_rope_turns(n_rot, rope_theta);
    uint32_t use_pd = pos_dev ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "qwen4_qsa_q_prep_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(n_head), 1, 1),
        MTLSizeMake(static_cast<NSUInteger>(head_dim), 1, 1),
        {
            MetalArg::buffer(0, sqp),
            MetalArg::buffer(1, sqn),
            MetalArg::buffer(2, sqo),
            MetalArg::buffer(3, sgo),
            MetalArg::buffer(4, spd),
            MetalArg::value(5, turns),
            MetalArg::value(6, pos_start),
            MetalArg::value(7, use_pd),
            MetalArg::value(8, n_head),
            MetalArg::value(9, head_dim),
            MetalArg::value(10, n_rot),
            MetalArg::value(11, eps),
        }
    );
}

int32_t qsa_kv_commit_impl(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows <= 0 || n_head_kv <= 0 || head_dim <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice skp, svp, skn, skc, svc, spd;
    if (!rt.resolve(k_proj, &skp) || !rt.resolve(v_proj, &svp) || !rt.resolve(k_norm, &skn) ||
        !rt.resolve(k_cache, &skc) || !rt.resolve(v_cache, &svc) || !rt.resolve_or_dummy(pos_dev, &spd)) {
        return set_error(-1, "qsa_kv_commit: untracked pointer");
    }
    QsaRopeTurns turns = make_rope_turns(n_rot, rope_theta);
    uint32_t use_pd = pos_dev ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "qwen4_qsa_kv_commit_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(n_head_kv), 1, 1),
        MTLSizeMake(static_cast<NSUInteger>(head_dim), 1, 1),
        {
            MetalArg::buffer(0, skp),
            MetalArg::buffer(1, svp),
            MetalArg::buffer(2, skn),
            MetalArg::buffer(3, skc),
            MetalArg::buffer(4, svc),
            MetalArg::buffer(5, spd),
            MetalArg::value(6, turns),
            MetalArg::value(7, pos_start),
            MetalArg::value(8, use_pd),
            MetalArg::value(9, max_ctx),
            MetalArg::value(10, n_head_kv),
            MetalArg::value(11, head_dim),
            MetalArg::value(12, n_rot),
            MetalArg::value(13, eps),
        }
    );
}

int32_t qsa_indexer_prep_impl(
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sqi, ski, sqn, skn, sqo, skr, skb, spd;
    if (!rt.resolve(idx_q_in, &sqi) || !rt.resolve(idx_k_in, &ski) ||
        !rt.resolve(idx_q_norm, &sqn) || !rt.resolve(idx_k_norm, &skn) ||
        !rt.resolve(idx_q_out, &sqo) || !rt.resolve(idx_k_raw_cache, &skr) ||
        !rt.resolve(idx_k_blk_cache, &skb) || !rt.resolve_or_dummy(pos_dev, &spd)) {
        return set_error(-1, "qsa_indexer_prep: untracked pointer");
    }
    QsaRopeTurns turns = make_rope_turns(n_rot, rope_theta);
    uint32_t use_pd = pos_dev ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "qwen4_qsa_indexer_prep_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows) * 4 + 1, 1, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sqi),
            MetalArg::buffer(1, ski),
            MetalArg::buffer(2, sqn),
            MetalArg::buffer(3, skn),
            MetalArg::buffer(4, sqo),
            MetalArg::buffer(5, skr),
            MetalArg::buffer(6, skb),
            MetalArg::buffer(7, spd),
            MetalArg::value(8, turns),
            MetalArg::value(9, pos_start),
            MetalArg::value(10, use_pd),
            MetalArg::value(11, rows),
            MetalArg::value(12, max_ctx),
            MetalArg::value(13, n_rot),
            MetalArg::value(14, eps),
        }
    );
}

int32_t qsa_attn_gate_impl(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out_f32,
    void* out_q8,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    if (rows <= 0 || n_head <= 0 || n_head_kv <= 0 || head_dim <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sq, sg, skc, svc, siq, sik, sof, soq, spd;
    if (!rt.resolve(q, &sq) || !rt.resolve(gate, &sg) ||
        !rt.resolve(k_cache, &skc) || !rt.resolve(v_cache, &svc) ||
        !rt.resolve(idx_q, &siq) || !rt.resolve(idx_k_blk, &sik) ||
        !rt.resolve_or_dummy(out_f32, &sof) || !rt.resolve_or_dummy(out_q8, &soq) ||
        !rt.resolve_or_dummy(pos_dev, &spd)) {
        return set_error(-1, "qsa_attn_gate: untracked pointer");
    }
    uint32_t use_pd = pos_dev ? 1u : 0u;
    uint32_t write_q8 = out_q8 ? 1u : 0u;

    // Fast 2-stage shared-indexer + GQA-8 FP32 MMA FlashDecoding path
    BufferSlice s_scr;
    if (split_scratch != nullptr && head_dim == 256 && budget >= 8 && rt.resolve(split_scratch, &s_scr)) {
        bool use_gqa8 = (n_head == n_head_kv * 8);
        int32_t max_keep = std::max<int32_t>(1, (budget / 2) >> 2);
        auto align16 = [](size_t v) -> size_t { return (v + 15) & ~size_t(15); };

        // Prefill Direct GQA-8 chunked path for rows >= 16 (ZERO part_o scratch -> fits 512+ rows in 12 MB!)
        if (use_gqa8 && rows >= 16) {
            int32_t n_chunks = 32;
            int32_t chunk_rows = std::min<int32_t>(rows, 128);
            while (chunk_rows > 16) {
                size_t meta = align16(static_cast<size_t>(chunk_rows) * sizeof(int32_t))
                            + align16(static_cast<size_t>(chunk_rows) * static_cast<size_t>(max_keep) * sizeof(int32_t))
                            + align16(static_cast<size_t>(n_chunks) * static_cast<size_t>(chunk_rows) * sizeof(float)) * 2;
                if (s_scr.remaining > meta + static_cast<size_t>(chunk_rows) * 16384 * sizeof(float)) break;
                chunk_rows >>= 1;
            }
            size_t counts_off = 0;
            size_t sel_off = align16(static_cast<size_t>(chunk_rows) * sizeof(int32_t));
            size_t cmin_off = align16(sel_off + static_cast<size_t>(chunk_rows) * static_cast<size_t>(max_keep) * sizeof(int32_t));
            size_t cmax_off = align16(cmin_off + static_cast<size_t>(n_chunks) * static_cast<size_t>(chunk_rows) * sizeof(float));
            size_t sc_off = align16(cmax_off + static_cast<size_t>(n_chunks) * static_cast<size_t>(chunk_rows) * sizeof(float));

            if (s_scr.remaining > sc_off + 256) {
                auto sub_slice = [&](size_t off) -> BufferSlice {
                    BufferSlice sub = s_scr;
                    sub.offset += static_cast<NSUInteger>(off);
                    sub.gpu_addr += off;
                    sub.remaining = s_scr.remaining - off;
                    return sub;
                };
                BufferSlice s_counts = sub_slice(counts_off);
                BufferSlice s_sel = sub_slice(sel_off);
                BufferSlice s_cmin = sub_slice(cmin_off);
                BufferSlice s_cmax = sub_slice(cmax_off);
                BufferSlice s_scores = sub_slice(sc_off);

                for (int32_t r_off = 0; r_off < rows; r_off += chunk_rows) {
                    int32_t c_rows = std::min<int32_t>(chunk_rows, rows - r_off);
                    int32_t max_blocks_per_row = static_cast<int32_t>((s_scr.remaining - sc_off) / (static_cast<size_t>(c_rows) * sizeof(float)));
                    NSUInteger r_groups = static_cast<NSUInteger>((c_rows + 7) / 8);

                    int32_t rc = dispatch_kernel(
                        stream,
                        "qwen4_qsa_score_blocks_kernel",
                        MTLSizeMake(static_cast<NSUInteger>(n_chunks), r_groups, 1),
                        MTLSizeMake(256, 1, 1),
                        {
                            MetalArg::buffer(0, siq),
                            MetalArg::buffer(1, sik),
                            MetalArg::buffer(2, spd),
                            MetalArg::buffer(3, s_scores),
                            MetalArg::buffer(4, s_cmin),
                            MetalArg::buffer(5, s_cmax),
                            MetalArg::value(6, c_rows),
                            MetalArg::value(7, pos_start),
                            MetalArg::value(8, use_pd),
                            MetalArg::value(9, budget),
                            MetalArg::value(10, max_blocks_per_row),
                            MetalArg::value(11, n_chunks),
                            MetalArg::value(12, r_off),
                        }
                    );
                    if (rc != 0) return rc;

                    rc = dispatch_kernel(
                        stream,
                        "qwen4_qsa_select_from_scores_kernel",
                        MTLSizeMake(static_cast<NSUInteger>(c_rows), 1, 1),
                        MTLSizeMake(256, 1, 1),
                        {
                            MetalArg::buffer(0, siq),
                            MetalArg::buffer(1, sik),
                            MetalArg::buffer(2, spd),
                            MetalArg::buffer(3, s_counts),
                            MetalArg::buffer(4, s_sel),
                            MetalArg::buffer(5, s_scores),
                            MetalArg::buffer(6, s_cmin),
                            MetalArg::buffer(7, s_cmax),
                            MetalArg::value(8, c_rows),
                            MetalArg::value(9, pos_start),
                            MetalArg::value(10, use_pd),
                            MetalArg::value(11, budget),
                            MetalArg::value(12, max_keep),
                            MetalArg::value(13, max_blocks_per_row),
                            MetalArg::value(14, n_chunks),
                            MetalArg::value(15, r_off),
                        }
                    );
                    if (rc != 0) return rc;

                    rc = dispatch_kernel(
                        stream,
                        "qwen4_qsa_gqa8_direct_kernel",
                        MTLSizeMake(static_cast<NSUInteger>(c_rows) * static_cast<NSUInteger>(n_head_kv), 1, 1),
                        MTLSizeMake(128, 1, 1),
                        {
                            MetalArg::buffer(0, sq),
                            MetalArg::buffer(1, sg),
                            MetalArg::buffer(2, skc),
                            MetalArg::buffer(3, svc),
                            MetalArg::buffer(4, spd),
                            MetalArg::buffer(5, s_counts),
                            MetalArg::buffer(6, s_sel),
                            MetalArg::buffer(7, sof),
                            MetalArg::buffer(8, soq),
                            MetalArg::value(9, pos_start),
                            MetalArg::value(10, use_pd),
                            MetalArg::value(11, n_head),
                            MetalArg::value(12, n_head_kv),
                            MetalArg::value(13, budget),
                            MetalArg::value(14, max_keep),
                            MetalArg::value(15, r_off),
                            MetalArg::value(16, write_q8),
                        }
                    );
                    if (rc != 0) return rc;
                }
                return 0;
            }
        }

        int32_t split_k = use_gqa8
            ? ((rows <= 2) ? 32 : ((rows <= 8) ? 16 : 8))
            : ((rows <= 2) ? 16 : ((rows <= 8) ? 8 : 4));
        int32_t n_chunks = 64;
        while (split_k > 4) {
            size_t need = align16(static_cast<size_t>(rows) * sizeof(int32_t))
                        + align16(static_cast<size_t>(rows) * static_cast<size_t>(max_keep) * sizeof(int32_t))
                        + align16(static_cast<size_t>(rows) * static_cast<size_t>(n_head) * static_cast<size_t>(split_k) * sizeof(float)) * 2
                        + align16(static_cast<size_t>(rows) * static_cast<size_t>(n_head) * static_cast<size_t>(split_k) * static_cast<size_t>(head_dim) * sizeof(float))
                        + align16(static_cast<size_t>(n_chunks) * static_cast<size_t>(rows) * sizeof(float)) * 2;
            if (s_scr.remaining > need + static_cast<size_t>(rows) * 16384 * sizeof(float)) break;
            split_k >>= 1;
        }
        size_t counts_off = 0;
        size_t sel_off = align16(static_cast<size_t>(rows) * sizeof(int32_t));
        size_t pm_off = align16(sel_off + static_cast<size_t>(rows) * static_cast<size_t>(max_keep) * sizeof(int32_t));
        size_t pl_off = align16(pm_off + static_cast<size_t>(rows) * static_cast<size_t>(n_head) * static_cast<size_t>(split_k) * sizeof(float));
        size_t po_off = align16(pl_off + static_cast<size_t>(rows) * static_cast<size_t>(n_head) * static_cast<size_t>(split_k) * sizeof(float));
        size_t cmin_off = align16(po_off + static_cast<size_t>(rows) * static_cast<size_t>(n_head) * static_cast<size_t>(split_k) * static_cast<size_t>(head_dim) * sizeof(float));
        size_t cmax_off = align16(cmin_off + static_cast<size_t>(n_chunks) * static_cast<size_t>(rows) * sizeof(float));
        size_t sc_off = align16(cmax_off + static_cast<size_t>(n_chunks) * static_cast<size_t>(rows) * sizeof(float));

        if (s_scr.remaining > sc_off + 256) {
            int32_t max_blocks_per_row = static_cast<int32_t>((s_scr.remaining - sc_off) / (static_cast<size_t>(rows) * sizeof(float)));
            auto sub_slice = [&](size_t off) -> BufferSlice {
                BufferSlice sub = s_scr;
                sub.offset += static_cast<NSUInteger>(off);
                sub.gpu_addr += off;
                sub.remaining = s_scr.remaining - off;
                return sub;
            };
            BufferSlice s_counts = sub_slice(counts_off);
            BufferSlice s_sel = sub_slice(sel_off);
            BufferSlice s_pm = sub_slice(pm_off);
            BufferSlice s_pl = sub_slice(pl_off);
            BufferSlice s_po = sub_slice(po_off);
            BufferSlice s_cmin = sub_slice(cmin_off);
            BufferSlice s_cmax = sub_slice(cmax_off);
            BufferSlice s_scores = sub_slice(sc_off);

            int32_t rc = 0;
            if (rows <= 8) {
                int32_t row_off0 = 0;
                rc = dispatch_kernel(
                    stream,
                    "qwen4_qsa_score_blocks_kernel",
                    MTLSizeMake(static_cast<NSUInteger>(n_chunks), 1, 1),
                    MTLSizeMake(256, 1, 1),
                    {
                        MetalArg::buffer(0, siq),
                        MetalArg::buffer(1, sik),
                        MetalArg::buffer(2, spd),
                        MetalArg::buffer(3, s_scores),
                        MetalArg::buffer(4, s_cmin),
                        MetalArg::buffer(5, s_cmax),
                        MetalArg::value(6, rows),
                        MetalArg::value(7, pos_start),
                        MetalArg::value(8, use_pd),
                        MetalArg::value(9, budget),
                        MetalArg::value(10, max_blocks_per_row),
                        MetalArg::value(11, n_chunks),
                        MetalArg::value(12, row_off0),
                    }
                );
                if (rc != 0) return rc;

                rc = dispatch_kernel(
                    stream,
                    "qwen4_qsa_select_from_scores_kernel",
                    MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                    MTLSizeMake(256, 1, 1),
                    {
                        MetalArg::buffer(0, siq),
                        MetalArg::buffer(1, sik),
                        MetalArg::buffer(2, spd),
                        MetalArg::buffer(3, s_counts),
                        MetalArg::buffer(4, s_sel),
                        MetalArg::buffer(5, s_scores),
                        MetalArg::buffer(6, s_cmin),
                        MetalArg::buffer(7, s_cmax),
                        MetalArg::value(8, rows),
                        MetalArg::value(9, pos_start),
                        MetalArg::value(10, use_pd),
                        MetalArg::value(11, budget),
                        MetalArg::value(12, max_keep),
                        MetalArg::value(13, max_blocks_per_row),
                        MetalArg::value(14, n_chunks),
                        MetalArg::value(15, row_off0),
                    }
                );
            } else {
                rc = dispatch_kernel(
                    stream,
                    "qwen4_qsa_sparse_select_kernel",
                    MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                    MTLSizeMake(256, 1, 1),
                    {
                        MetalArg::buffer(0, siq),
                        MetalArg::buffer(1, sik),
                        MetalArg::buffer(2, spd),
                        MetalArg::buffer(3, s_counts),
                        MetalArg::buffer(4, s_sel),
                        MetalArg::buffer(5, s_scores),
                        MetalArg::value(6, pos_start),
                        MetalArg::value(7, use_pd),
                        MetalArg::value(8, budget),
                        MetalArg::value(9, max_keep),
                        MetalArg::value(10, max_blocks_per_row),
                    }
                );
            }
            if (rc != 0) return rc;

            if (use_gqa8) {
                rc = dispatch_kernel(
                    stream,
                    "qwen4_qsa_splitk_part_gqa8_kernel",
                    MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(n_head_kv), static_cast<NSUInteger>(split_k), 1),
                    MTLSizeMake(128, 1, 1),
                    {
                        MetalArg::buffer(0, sq),
                        MetalArg::buffer(1, skc),
                        MetalArg::buffer(2, svc),
                        MetalArg::buffer(3, spd),
                        MetalArg::buffer(4, s_counts),
                        MetalArg::buffer(5, s_sel),
                        MetalArg::buffer(6, s_pm),
                        MetalArg::buffer(7, s_pl),
                        MetalArg::buffer(8, s_po),
                        MetalArg::value(9, pos_start),
                        MetalArg::value(10, use_pd),
                        MetalArg::value(11, n_head),
                        MetalArg::value(12, n_head_kv),
                        MetalArg::value(13, budget),
                        MetalArg::value(14, max_keep),
                        MetalArg::value(15, split_k),
                    }
                );
            } else {
                rc = dispatch_kernel(
                    stream,
                    "qwen4_qsa_splitk_part_kernel",
                    MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(n_head), static_cast<NSUInteger>(split_k), 1),
                    MTLSizeMake(static_cast<NSUInteger>(head_dim), 1, 1),
                    {
                        MetalArg::buffer(0, sq),
                        MetalArg::buffer(1, skc),
                        MetalArg::buffer(2, svc),
                        MetalArg::buffer(3, spd),
                        MetalArg::buffer(4, s_counts),
                        MetalArg::buffer(5, s_sel),
                        MetalArg::buffer(6, s_pm),
                        MetalArg::buffer(7, s_pl),
                        MetalArg::buffer(8, s_po),
                        MetalArg::value(9, pos_start),
                        MetalArg::value(10, use_pd),
                        MetalArg::value(11, n_head),
                        MetalArg::value(12, n_head_kv),
                        MetalArg::value(13, head_dim),
                        MetalArg::value(14, budget),
                        MetalArg::value(15, max_keep),
                        MetalArg::value(16, split_k),
                    }
                );
            }
            if (rc != 0) return rc;

            return dispatch_kernel(
                stream,
                "qwen4_qsa_splitk_reduce_kernel",
                MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(n_head), 1, 1),
                MTLSizeMake(static_cast<NSUInteger>(head_dim), 1, 1),
                {
                    MetalArg::buffer(0, sg),
                    MetalArg::buffer(1, s_pm),
                    MetalArg::buffer(2, s_pl),
                    MetalArg::buffer(3, s_po),
                    MetalArg::buffer(4, sof),
                    MetalArg::buffer(5, soq),
                    MetalArg::value(6, n_head),
                    MetalArg::value(7, head_dim),
                    MetalArg::value(8, split_k),
                    MetalArg::value(9, write_q8),
                }
            );
        }
    }

    return dispatch_kernel(
        stream,
        "qwen4_qsa_attn_gate_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(n_head), 1, 1),
        MTLSizeMake(static_cast<NSUInteger>(head_dim), 1, 1),
        {
            MetalArg::buffer(0, sq),
            MetalArg::buffer(1, sg),
            MetalArg::buffer(2, skc),
            MetalArg::buffer(3, svc),
            MetalArg::buffer(4, siq),
            MetalArg::buffer(5, sik),
            MetalArg::buffer(6, sof),
            MetalArg::buffer(7, soq),
            MetalArg::buffer(8, spd),
            MetalArg::value(9, pos_start),
            MetalArg::value(10, use_pd),
            MetalArg::value(11, n_head),
            MetalArg::value(12, n_head_kv),
            MetalArg::value(13, head_dim),
            MetalArg::value(14, budget),
            MetalArg::value(15, write_q8),
        }
    );
}

} // namespace

extern "C" {

int32_t barbatos_qwen4_qsa_q_prep_f32(
    const float* q_proj,
    const float* q_norm,
    float* q_out,
    float* gate_out,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    return qsa_q_prep_impl(q_proj, q_norm, q_out, gate_out, rows, pos_start, nullptr, n_head, head_dim, n_rot, rope_theta, eps, stream);
}

int32_t barbatos_qwen4_qsa_q_prep_dpos_f32(
    const float* q_proj,
    const float* q_norm,
    float* q_out,
    float* gate_out,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    return qsa_q_prep_impl(q_proj, q_norm, q_out, gate_out, rows, 0, pos_dev, n_head, head_dim, n_rot, rope_theta, eps, stream);
}

int32_t barbatos_qwen4_qsa_kv_commit_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    int32_t rows,
    int32_t pos_start,
    int32_t max_ctx,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    return qsa_kv_commit_impl(k_proj, v_proj, k_norm, k_cache, v_cache, rows, pos_start, nullptr, max_ctx, n_head_kv, head_dim, n_rot, rope_theta, eps, stream);
}

int32_t barbatos_qwen4_qsa_kv_commit_dpos_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    return qsa_kv_commit_impl(k_proj, v_proj, k_norm, k_cache, v_cache, rows, 0, pos_dev, max_ctx, n_head_kv, head_dim, n_rot, rope_theta, eps, stream);
}

int32_t barbatos_qwen4_qsa_indexer_prep_f32(
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    int32_t rows,
    int32_t pos_start,
    int32_t max_ctx,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    return qsa_indexer_prep_impl(idx_q_in, idx_k_in, idx_q_norm, idx_k_norm, idx_q_out, idx_k_raw_cache, idx_k_blk_cache, rows, pos_start, nullptr, max_ctx, n_rot, rope_theta, eps, stream);
}

int32_t barbatos_qwen4_qsa_indexer_prep_dpos_f32(
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    return qsa_indexer_prep_impl(idx_q_in, idx_k_in, idx_q_norm, idx_k_norm, idx_q_out, idx_k_raw_cache, idx_k_blk_cache, rows, 0, pos_dev, max_ctx, n_rot, rope_theta, eps, stream);
}

int32_t barbatos_qwen4_qsa_prep_all_1row_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    int32_t rc = qsa_q_prep_impl(q_proj, q_norm, q_out, gate_out, 1, pos_start, pos_dev, n_head, head_dim, n_rot, rope_theta, eps, stream);
    if (rc != 0) return rc;
    rc = qsa_kv_commit_impl(k_proj, v_proj, k_norm, k_cache, v_cache, 1, pos_start, pos_dev, max_ctx, n_head_kv, head_dim, n_rot, rope_theta, eps, stream);
    if (rc != 0) return rc;
    return qsa_indexer_prep_impl(idx_q_in, idx_k_in, idx_q_norm, idx_k_norm, idx_q_out, idx_k_raw_cache, idx_k_blk_cache, 1, pos_start, pos_dev, max_ctx, n_rot, rope_theta, eps, stream);
}

int32_t barbatos_qwen4_qsa_prep_all_batch_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    float* idx_q_out,
    const void* slots_dev,
    const int32_t* pos_dev,
    int32_t b_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (b_len <= 0) return 0;
    if (b_len > 16 || head_dim != 256 || !slots_dev || !pos_dev) {
        return set_error(-1, "qwen4_qsa_prep_all_batch_f32: invalid args");
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice sqp, skp, svp, sqn, skn, siqi, siki, siqn, sikn, sqo, sgo, siqo, spd;
    if (!rt.resolve(q_proj, &sqp) || !rt.resolve(k_proj, &skp) || !rt.resolve(v_proj, &svp) ||
        !rt.resolve(q_norm, &sqn) || !rt.resolve(k_norm, &skn) ||
        !rt.resolve(idx_q_in, &siqi) || !rt.resolve(idx_k_in, &siki) ||
        !rt.resolve(idx_q_norm, &siqn) || !rt.resolve(idx_k_norm, &sikn) ||
        !rt.resolve(q_out, &sqo) || !rt.resolve(gate_out, &sgo) ||
        !rt.resolve(idx_q_out, &siqo) || !rt.resolve(pos_dev, &spd)) {
        return set_error(-1, "qwen4_qsa_prep_all_batch_f32: untracked pointer");
    }
    if (stream_sync_if_h2d_pending(stream, slots_dev) != 0) return -1;
    std::vector<QsaBatchSlotHost> slots;
    std::vector<id<MTLBuffer>> rw_res;
    if (!translate_qsa_slots(slots_dev, b_len, slots, rw_res)) return -1;

    MetalArg slots_arg;
    slots_arg.kind = MetalArg::Kind::Bytes;
    slots_arg.index = 12;
    slots_arg.bytes.resize(slots.size() * sizeof(QsaBatchSlotHost));
    std::memcpy(slots_arg.bytes.data(), slots.data(), slots_arg.bytes.size());

    QsaRopeTurns turns = make_rope_turns(n_rot, rope_theta);
    NSUInteger gx = static_cast<NSUInteger>(n_head + n_head_kv + 5);
    return dispatch_kernel(
        stream,
        "qwen4_qsa_prep_all_batch_kernel",
        MTLSizeMake(gx, static_cast<NSUInteger>(b_len), 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sqp),
            MetalArg::buffer(1, skp),
            MetalArg::buffer(2, svp),
            MetalArg::buffer(3, sqn),
            MetalArg::buffer(4, skn),
            MetalArg::buffer(5, siqi),
            MetalArg::buffer(6, siki),
            MetalArg::buffer(7, siqn),
            MetalArg::buffer(8, sikn),
            MetalArg::buffer(9, sqo),
            MetalArg::buffer(10, sgo),
            MetalArg::buffer(11, siqo),
            slots_arg,
            MetalArg::buffer(13, spd),
            MetalArg::value(14, turns),
            MetalArg::value(15, n_head),
            MetalArg::value(16, n_head_kv),
            MetalArg::value(17, head_dim),
            MetalArg::value(18, n_rot),
            MetalArg::value(19, eps),
        },
        {},
        0,
        rw_res
    );
}

int32_t barbatos_qwen4_qsa_attn_gate_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    return qsa_attn_gate_impl(q, gate, k_cache, v_cache, idx_q, idx_k_blk, out, nullptr, nullptr, rows, pos_start, nullptr, n_head, n_head_kv, head_dim, budget, stream);
}

int32_t barbatos_qwen4_qsa_attn_gate_dpos_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    return qsa_attn_gate_impl(q, gate, k_cache, v_cache, idx_q, idx_k_blk, out, nullptr, nullptr, rows, 0, pos_dev, n_head, n_head_kv, head_dim, budget, stream);
}
int32_t barbatos_qwen4_qsa_attn_gate_splitk_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    return qsa_attn_gate_impl(q, gate, k_cache, v_cache, idx_q, idx_k_blk, out, nullptr, split_scratch, rows, pos_start, nullptr, n_head, n_head_kv, head_dim, budget, stream);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_dpos_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    return qsa_attn_gate_impl(q, gate, k_cache, v_cache, idx_q, idx_k_blk, out, nullptr, split_scratch, rows, 0, pos_dev, n_head, n_head_kv, head_dim, budget, stream);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    return qsa_attn_gate_impl(q, gate, k_cache, v_cache, idx_q, idx_k_blk, nullptr, out_q8, split_scratch, 1, pos_start, pos_dev, n_head, n_head_kv, 256, budget, stream);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    return qsa_attn_gate_impl(q, gate, k_cache, v_cache, idx_q, idx_k_blk, nullptr, out_q8, split_scratch, rows, 0, pos_dev, n_head, n_head_kv, 256, budget, stream);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slots_dev,
    void* out_q8,
    void* split_scratch,
    const int32_t* pos_dev,
    int32_t b_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    if (b_len <= 0) return 0;
    if (b_len > 16 || !slots_dev || !pos_dev) {
        return set_error(-1, "qwen4_qsa_attn_gate_splitk_q8_batch_f32: invalid args");
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice sq, sg, siq, soq, spd;
    if (!rt.resolve(q, &sq) || !rt.resolve(gate, &sg) || !rt.resolve(idx_q, &siq) ||
        !rt.resolve(out_q8, &soq) || !rt.resolve(pos_dev, &spd)) {
        return set_error(-1, "qwen4_qsa_attn_gate_splitk_q8_batch_f32: untracked pointer");
    }
    if (stream_sync_if_h2d_pending(stream, slots_dev) != 0) return -1;
    std::vector<QsaBatchSlotHost> slots;
    std::vector<id<MTLBuffer>> ro_res;
    if (!translate_qsa_slots(slots_dev, b_len, slots, ro_res)) return -1;

    BufferSlice s_scr;
    if (split_scratch != nullptr && n_head == n_head_kv * 8 && budget >= 8 && rt.resolve(split_scratch, &s_scr)) {
        int32_t split_k = (b_len <= 4) ? 16 : 8;
        int32_t max_keep = std::max<int32_t>(1, (budget / 2) >> 2);
        auto align16 = [](size_t v) -> size_t { return (v + 15) & ~size_t(15); };
        while (split_k > 4) {
            size_t need = align16(static_cast<size_t>(b_len) * sizeof(int32_t))
                        + align16(static_cast<size_t>(b_len) * static_cast<size_t>(max_keep) * sizeof(int32_t))
                        + align16(static_cast<size_t>(b_len) * static_cast<size_t>(n_head) * static_cast<size_t>(split_k) * sizeof(float)) * 2
                        + align16(static_cast<size_t>(b_len) * static_cast<size_t>(n_head) * static_cast<size_t>(split_k) * 256 * sizeof(float));
            if (s_scr.remaining > need + static_cast<size_t>(b_len) * 8192 * sizeof(float)) break;
            split_k >>= 1;
        }
        size_t counts_off = 0;
        size_t sel_off = align16(static_cast<size_t>(b_len) * sizeof(int32_t));
        size_t pm_off = align16(sel_off + static_cast<size_t>(b_len) * static_cast<size_t>(max_keep) * sizeof(int32_t));
        size_t pl_off = align16(pm_off + static_cast<size_t>(b_len) * static_cast<size_t>(n_head) * static_cast<size_t>(split_k) * sizeof(float));
        size_t po_off = align16(pl_off + static_cast<size_t>(b_len) * static_cast<size_t>(n_head) * static_cast<size_t>(split_k) * sizeof(float));
        size_t sc_off = align16(po_off + static_cast<size_t>(b_len) * static_cast<size_t>(n_head) * static_cast<size_t>(split_k) * 256 * sizeof(float));

        if (s_scr.remaining > sc_off + 256) {
            int32_t max_blocks_per_row = static_cast<int32_t>((s_scr.remaining - sc_off) / (static_cast<size_t>(b_len) * sizeof(float)));
            auto sub_slice = [&](size_t off) -> BufferSlice {
                BufferSlice sub = s_scr;
                sub.offset += static_cast<NSUInteger>(off);
                sub.gpu_addr += off;
                sub.remaining = s_scr.remaining - off;
                return sub;
            };
            BufferSlice s_counts = sub_slice(counts_off);
            BufferSlice s_sel = sub_slice(sel_off);
            BufferSlice s_pm = sub_slice(pm_off);
            BufferSlice s_pl = sub_slice(pl_off);
            BufferSlice s_po = sub_slice(po_off);
            BufferSlice s_scores = sub_slice(sc_off);

            MetalArg slots_arg;
            slots_arg.kind = MetalArg::Kind::Bytes;
            slots_arg.index = 1;
            slots_arg.bytes.resize(slots.size() * sizeof(QsaBatchSlotHost));
            std::memcpy(slots_arg.bytes.data(), slots.data(), slots_arg.bytes.size());

            int32_t rc = dispatch_kernel(
                stream,
                "qwen4_qsa_sparse_select_batch_kernel",
                MTLSizeMake(static_cast<NSUInteger>(b_len), 1, 1),
                MTLSizeMake(256, 1, 1),
                {
                    MetalArg::buffer(0, siq),
                    slots_arg,
                    MetalArg::buffer(2, spd),
                    MetalArg::buffer(3, s_counts),
                    MetalArg::buffer(4, s_sel),
                    MetalArg::buffer(5, s_scores),
                    MetalArg::value(6, budget),
                    MetalArg::value(7, max_keep),
                    MetalArg::value(8, max_blocks_per_row),
                },
                ro_res
            );
            if (rc != 0) return rc;

            rc = dispatch_kernel(
                stream,
                "qwen4_qsa_splitk_part_gqa8_batch_kernel",
                MTLSizeMake(static_cast<NSUInteger>(b_len) * static_cast<NSUInteger>(n_head_kv), static_cast<NSUInteger>(split_k), 1),
                MTLSizeMake(128, 1, 1),
                {
                    MetalArg::buffer(0, sq),
                    slots_arg,
                    MetalArg::buffer(2, spd),
                    MetalArg::buffer(3, s_counts),
                    MetalArg::buffer(4, s_sel),
                    MetalArg::buffer(5, s_pm),
                    MetalArg::buffer(6, s_pl),
                    MetalArg::buffer(7, s_po),
                    MetalArg::value(8, n_head),
                    MetalArg::value(9, n_head_kv),
                    MetalArg::value(10, budget),
                    MetalArg::value(11, max_keep),
                    MetalArg::value(12, split_k),
                },
                ro_res
            );
            if (rc != 0) return rc;

            BufferSlice dummy_f32;
            rt.resolve_or_dummy(nullptr, &dummy_f32);
            int32_t head_dim = 256;
            uint32_t write_q8 = 1u;
            return dispatch_kernel(
                stream,
                "qwen4_qsa_splitk_reduce_kernel",
                MTLSizeMake(static_cast<NSUInteger>(b_len) * static_cast<NSUInteger>(n_head), 1, 1),
                MTLSizeMake(256, 1, 1),
                {
                    MetalArg::buffer(0, sg),
                    MetalArg::buffer(1, s_pm),
                    MetalArg::buffer(2, s_pl),
                    MetalArg::buffer(3, s_po),
                    MetalArg::buffer(4, dummy_f32),
                    MetalArg::buffer(5, soq),
                    MetalArg::value(6, n_head),
                    MetalArg::value(7, head_dim),
                    MetalArg::value(8, split_k),
                    MetalArg::value(9, write_q8),
                }
            );
        }
    }

    MetalArg slots_arg;
    slots_arg.kind = MetalArg::Kind::Bytes;
    slots_arg.index = 3;
    slots_arg.bytes.resize(slots.size() * sizeof(QsaBatchSlotHost));
    std::memcpy(slots_arg.bytes.data(), slots.data(), slots_arg.bytes.size());

    return dispatch_kernel(
        stream,
        "qwen4_qsa_attn_gate_q8_batch_kernel",
        MTLSizeMake(static_cast<NSUInteger>(n_head), static_cast<NSUInteger>(b_len), 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sq),
            MetalArg::buffer(1, sg),
            MetalArg::buffer(2, siq),
            slots_arg,
            MetalArg::buffer(4, soq),
            MetalArg::buffer(5, spd),
            MetalArg::value(6, n_head),
            MetalArg::value(7, n_head_kv),
            MetalArg::value(8, budget),
        },
        ro_res
    );
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slots_dev,
    void* out_q8,
    void* split_scratch,
    const int32_t* pos_dev,
    int32_t total_rows,
    int32_t k_steps,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    if (total_rows <= 0) return 0;
    if (k_steps <= 0 || k_steps > 8 || (total_rows % k_steps) != 0) {
        return set_error(-1, "qwen4_qsa_attn_gate_splitk_q8_batch_multi_f32: invalid k_steps");
    }
    return barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
        q, gate, idx_q, slots_dev, out_q8, split_scratch, pos_dev,
        total_rows, n_head, n_head_kv, budget, stream);
}

} // extern "C"
