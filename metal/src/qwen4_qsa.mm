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
            !translate_one(src[b].idx_k_blk_cache, &out_slots[b].idx_k_blk_cache)) {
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
    return qsa_attn_gate_impl(q, gate, k_cache, v_cache, idx_q, idx_k_blk, out, nullptr, rows, pos_start, nullptr, n_head, n_head_kv, head_dim, budget, stream);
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
    return qsa_attn_gate_impl(q, gate, k_cache, v_cache, idx_q, idx_k_blk, out, nullptr, rows, 0, pos_dev, n_head, n_head_kv, head_dim, budget, stream);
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
    (void)split_scratch;
    return qsa_attn_gate_impl(q, gate, k_cache, v_cache, idx_q, idx_k_blk, out, nullptr, rows, pos_start, nullptr, n_head, n_head_kv, head_dim, budget, stream);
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
    (void)split_scratch;
    return qsa_attn_gate_impl(q, gate, k_cache, v_cache, idx_q, idx_k_blk, out, nullptr, rows, 0, pos_dev, n_head, n_head_kv, head_dim, budget, stream);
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
    (void)split_scratch;
    return qsa_attn_gate_impl(q, gate, k_cache, v_cache, idx_q, idx_k_blk, nullptr, out_q8, 1, pos_start, pos_dev, n_head, n_head_kv, 256, budget, stream);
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
    (void)split_scratch;
    return qsa_attn_gate_impl(q, gate, k_cache, v_cache, idx_q, idx_k_blk, nullptr, out_q8, rows, 0, pos_dev, n_head, n_head_kv, 256, budget, stream);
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
    (void)split_scratch;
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
    std::vector<QsaBatchSlotHost> slots;
    std::vector<id<MTLBuffer>> ro_res;
    if (!translate_qsa_slots(slots_dev, b_len, slots, ro_res)) return -1;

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

} // extern "C"
