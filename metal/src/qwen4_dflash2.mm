#include "barbatos_metal_internal.h"

#include <cmath>
#include <cstdint>

using namespace barbatos_metal;

namespace {

constexpr int32_t kQdfWidth = 2048;
constexpr int32_t kQdfTaps = 5;
constexpr int32_t kQdfBlock = 8;
constexpr int32_t kQdfHeads = 16;
constexpr int32_t kQdfKvHeads = 2;
constexpr int32_t kQdfHeadDim = 128;
constexpr int32_t kQdfTopK = 16;
constexpr int32_t kQdfTopChunk = 4096;
constexpr int32_t kQdfBlocksPerRow = kQdfWidth / 32; // 64
constexpr int32_t kQdfMaxBatch = 8;

struct QdfRopeTurns {
    float hi[64];
    float lo[64];
};

QdfRopeTurns make_qdf_rope_turns(float rope_base) {
    thread_local float s_last_base = -1.0f;
    thread_local QdfRopeTurns s_cached{};
    if (s_last_base != rope_base) {
        constexpr double kInvTwoPi = 0.159154943091895335768883763372514362;
        for (int i = 0; i < 64; ++i) {
            double inv = std::pow(static_cast<double>(rope_base), -2.0 * static_cast<double>(i) / 128.0);
            double turns = inv * kInvTwoPi;
            float hi = static_cast<float>(turns);
            float lo = static_cast<float>(turns - static_cast<double>(hi));
            s_cached.hi[i] = hi;
            s_cached.lo[i] = lo;
        }
        s_last_base = rope_base;
    }
    return s_cached;
}

} // namespace

extern "C" {

int32_t barbatos_qdf2_quantize_bf16_to_q8_soa(
    const uint16_t* src_bf16,
    void* dst_q8_soa,
    int32_t n_rows,
    int32_t dim,
    void* stream
) {
    if (n_rows <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice ss, sd;
    if (!rt.resolve(src_bf16, &ss) || !rt.resolve(dst_q8_soa, &sd)) {
        return set_error(-1, "qdf2_quantize_bf16_to_q8_soa: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "qdf2_quantize_bf16_to_q8_soa_kernel",
        MTLSizeMake(static_cast<NSUInteger>(n_rows), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, ss),
            MetalArg::buffer(1, sd),
            MetalArg::value(2, n_rows),
            MetalArg::value(3, dim),
        }
    );
}

int32_t barbatos_qdf2_make_mask(
    const uint16_t* emb_bf16,
    int32_t mask_id,
    float* mask_out,
    void* stream
) {
    if (mask_id < 0) return set_error(-1, "qdf2_make_mask: invalid mask_id %d", mask_id);
    auto& rt = MetalRuntime::instance();
    BufferSlice se, sm;
    if (!rt.resolve(emb_bf16, &se) || !rt.resolve(mask_out, &sm)) {
        return set_error(-1, "qdf2_make_mask: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "qdf2_make_mask_kernel",
        MTLSizeMake(1, 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, se),
            MetalArg::value(1, mask_id),
            MetalArg::buffer(2, sm),
        }
    );
}

int32_t barbatos_qdf2_pack_taps_q8_1(
    const float* tap,
    int32_t tap_stride_rows,
    int32_t row0,
    int32_t rows,
    void* out_q8_1,
    void* stream
) {
    if (rows <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice st, so;
    if (!rt.resolve(tap, &st) || !rt.resolve(out_q8_1, &so)) {
        return set_error(-1, "qdf2_pack_taps_q8_1: untracked pointer");
    }
    constexpr int32_t kTotalBlocks = kQdfTaps * kQdfBlocksPerRow; // 320
    return dispatch_kernel(
        stream,
        "qdf2_pack_taps_q8_1_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), static_cast<NSUInteger>((kTotalBlocks + 7) / 8), 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, st),
            MetalArg::buffer(1, so),
            MetalArg::value(2, tap_stride_rows),
            MetalArg::value(3, row0),
        }
    );
}

int32_t barbatos_qdf2_pack_taps_q8_1_indexed(
    const float* tap,
    int32_t tap_stride_rows,
    const int32_t* commit_meta,
    int32_t total_rows,
    void* out_q8_1,
    void* stream
) {
    if (total_rows <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice st, sm, so;
    if (!rt.resolve(tap, &st) || !rt.resolve(commit_meta, &sm) || !rt.resolve(out_q8_1, &so)) {
        return set_error(-1, "qdf2_pack_taps_q8_1_indexed: untracked pointer");
    }
    constexpr int32_t kTotalBlocks = kQdfTaps * kQdfBlocksPerRow; // 320
    return dispatch_kernel(
        stream,
        "qdf2_pack_taps_q8_1_indexed_kernel",
        MTLSizeMake(static_cast<NSUInteger>(total_rows), static_cast<NSUInteger>((kTotalBlocks + 7) / 8), 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, st),
            MetalArg::buffer(1, sm),
            MetalArg::buffer(2, so),
            MetalArg::value(3, tap_stride_rows),
        }
    );
}

int32_t barbatos_qdf2_kv_commit(
    const float* kb,
    const float* vb,
    const float* k_norm,
    float eps,
    float rope_base,
    int32_t pos0,
    int32_t rows,
    uint16_t* k_ring,
    uint16_t* v_ring,
    int32_t cap,
    void* stream
) {
    if (rows <= 0) return 0;
    if (cap <= 0 || (cap & (cap - 1)) != 0 || cap < kQdfBlock) {
        return set_error(-1, "qdf2_kv_commit: invalid ring cap %d", cap);
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice skb, svb, skn, skr, svr;
    if (!rt.resolve(kb, &skb) || !rt.resolve(vb, &svb) || !rt.resolve(k_norm, &skn) ||
        !rt.resolve(k_ring, &skr) || !rt.resolve(v_ring, &svr)) {
        return set_error(-1, "qdf2_kv_commit: untracked pointer");
    }
    QdfRopeTurns turns = make_qdf_rope_turns(rope_base);
    int32_t cap_mask = cap - 1;
    return dispatch_kernel(
        stream,
        "qdf2_kv_commit_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), static_cast<NSUInteger>(kQdfKvHeads), 1),
        MTLSizeMake(static_cast<NSUInteger>(kQdfHeadDim), 1, 1),
        {
            MetalArg::buffer(0, skb),
            MetalArg::buffer(1, svb),
            MetalArg::buffer(2, skn),
            MetalArg::buffer(3, skr),
            MetalArg::buffer(4, svr),
            MetalArg::value(5, turns),
            MetalArg::value(6, eps),
            MetalArg::value(7, pos0),
            MetalArg::value(8, cap_mask),
        }
    );
}

int32_t barbatos_qdf2_kv_commit_all_layers_batch(
    const float* kb,
    const float* vb,
    const uint64_t* k_norm_ptrs,
    float eps,
    float rope_base,
    const int32_t* commit_meta,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    int32_t n_layers,
    int32_t batch,
    int32_t total_rows,
    int32_t cap,
    void* stream
) {
    if (total_rows <= 0 || n_layers <= 0 || batch <= 0) return 0;
    if (batch > kQdfMaxBatch || cap <= 0 || (cap & (cap - 1)) != 0 || cap < kQdfBlock) {
        return set_error(-1, "qdf2_kv_commit_all_layers_batch: invalid batch=%d cap=%d", batch, cap);
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice skb, svb, sm;
    if (!rt.resolve(kb, &skb) || !rt.resolve(vb, &svb) || !rt.resolve(commit_meta, &sm)) {
        return set_error(-1, "qdf2_kv_commit_all_layers_batch: untracked pointer");
    }
    QdfRopeTurns turns = make_qdf_rope_turns(rope_base);
    int32_t cap_mask = cap - 1;
    int32_t n_rings = n_layers * batch;
    return dispatch_kernel(
        stream,
        "qdf2_kv_commit_all_layers_batch_kernel",
        MTLSizeMake(static_cast<NSUInteger>(total_rows), static_cast<NSUInteger>(n_layers * kQdfKvHeads), 1),
        MTLSizeMake(static_cast<NSUInteger>(kQdfHeadDim), 1, 1),
        {
            MetalArg::buffer(0, skb),
            MetalArg::buffer(1, svb),
            MetalArg::ptr_array(2, k_norm_ptrs, n_layers, false),
            MetalArg::buffer(3, sm),
            MetalArg::ptr_array(4, k_rings_dev, n_rings, true),
            MetalArg::ptr_array(5, v_rings_dev, n_rings, true),
            MetalArg::value(6, turns),
            MetalArg::value(7, eps),
            MetalArg::value(8, batch),
            MetalArg::value(9, total_rows),
            MetalArg::value(10, cap_mask),
        }
    );
}

int32_t barbatos_qdf2_block_inputs_norm_q8_batch(
    const uint16_t* emb_bf16,
    const int32_t* meta_dev,
    const float* mask_vec,
    const float* l0_attn_norm,
    float df2_eps,
    int32_t batch,
    float* x_out,
    float* xn_out,
    void* act_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kQdfMaxBatch) {
        return set_error(-1, "qdf2_block_inputs_norm_q8_batch: invalid batch %d", batch);
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice se, sm, smv, snw, sx, sxn, sq;
    if (!rt.resolve(emb_bf16, &se) || !rt.resolve(meta_dev, &sm) || !rt.resolve(mask_vec, &smv) ||
        !rt.resolve(l0_attn_norm, &snw) || !rt.resolve(x_out, &sx) || !rt.resolve(xn_out, &sxn) ||
        !rt.resolve(act_q8_out, &sq)) {
        return set_error(-1, "qdf2_block_inputs_norm_q8_batch: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "qdf2_block_inputs_norm_q8_kernel",
        MTLSizeMake(static_cast<NSUInteger>(batch * kQdfBlock), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, se),
            MetalArg::buffer(1, sm),
            MetalArg::buffer(2, smv),
            MetalArg::buffer(3, snw),
            MetalArg::buffer(4, sx),
            MetalArg::buffer(5, sxn),
            MetalArg::buffer(6, sq),
            MetalArg::value(7, df2_eps),
        }
    );
}

int32_t barbatos_qdf2_block_inputs_norm_q8(
    const uint16_t* emb_bf16,
    const int32_t* meta_dev,
    const float* mask_vec,
    const float* l0_attn_norm,
    float df2_eps,
    float* x_out,
    float* xn_out,
    void* act_q8_out,
    void* stream
) {
    return barbatos_qdf2_block_inputs_norm_q8_batch(
        emb_bf16, meta_dev, mask_vec, l0_attn_norm, df2_eps, 1, x_out, xn_out, act_q8_out, stream
    );
}

int32_t barbatos_qdf2_conv2_pre_q8_batch(
    const float* z,
    const float* dyn,
    const float* base,
    int32_t batch,
    void* act_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kQdfMaxBatch) {
        return set_error(-1, "qdf2_conv2_pre_q8_batch: invalid batch %d", batch);
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice sz, sd, sb, sq;
    if (!rt.resolve(z, &sz) || !rt.resolve(dyn, &sd) || !rt.resolve(base, &sb) || !rt.resolve(act_q8_out, &sq)) {
        return set_error(-1, "qdf2_conv2_pre_q8_batch: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "qdf2_conv2_pre_q8_kernel",
        MTLSizeMake(static_cast<NSUInteger>(batch * kQdfBlock), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sz),
            MetalArg::buffer(1, sd),
            MetalArg::buffer(2, sb),
            MetalArg::buffer(3, sq),
        }
    );
}

int32_t barbatos_qdf2_conv2_pre_q8(
    const float* z,
    const float* dyn,
    const float* base,
    void* act_q8_out,
    void* stream
) {
    return barbatos_qdf2_conv2_pre_q8_batch(z, dyn, base, 1, act_q8_out, stream);
}

int32_t barbatos_qdf2_conv2_post_add_norm_q8_batch(
    const float* z,
    const float* dyn,
    const float* base,
    float* x,
    const float* norm_w,
    float eps,
    int32_t batch,
    float* xn_out,
    void* act_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kQdfMaxBatch) {
        return set_error(-1, "qdf2_conv2_post_add_norm_q8_batch: invalid batch %d", batch);
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice sz, sd, sb, sx, snw, sxn, sq;
    if (!rt.resolve(z, &sz) || !rt.resolve(dyn, &sd) || !rt.resolve(base, &sb) || !rt.resolve(x, &sx) ||
        !rt.resolve_or_dummy(norm_w, &snw) || !rt.resolve_or_dummy(xn_out, &sxn) || !rt.resolve_or_dummy(act_q8_out, &sq)) {
        return set_error(-1, "qdf2_conv2_post_add_norm_q8_batch: untracked pointer");
    }
    uint32_t has_norm = norm_w ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "qdf2_conv2_post_add_norm_q8_kernel",
        MTLSizeMake(static_cast<NSUInteger>(batch * kQdfBlock), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sz),
            MetalArg::buffer(1, sd),
            MetalArg::buffer(2, sb),
            MetalArg::buffer(3, sx),
            MetalArg::buffer(4, snw),
            MetalArg::buffer(5, sxn),
            MetalArg::buffer(6, sq),
            MetalArg::value(7, eps),
            MetalArg::value(8, has_norm),
        }
    );
}

int32_t barbatos_qdf2_conv2_post_add_norm_q8(
    const float* z,
    const float* dyn,
    const float* base,
    float* x,
    const float* norm_w,
    float eps,
    float* xn_out,
    void* act_q8_out,
    void* stream
) {
    return barbatos_qdf2_conv2_post_add_norm_q8_batch(
        z, dyn, base, x, norm_w, eps, 1, xn_out, act_q8_out, stream
    );
}

int32_t barbatos_qdf2_block_qk_prep_batch(
    const float* q,
    const float* kb,
    const float* vb,
    const float* q_norm,
    const float* k_norm,
    float eps,
    float rope_base,
    const int32_t* meta_dev,
    float* q_rot_out,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    int32_t batch,
    int32_t cap,
    void* stream
) {
    if (batch <= 0 || batch > kQdfMaxBatch || cap <= 0 || (cap & (cap - 1)) != 0 || cap < kQdfBlock) {
        return set_error(-1, "qdf2_block_qk_prep_batch: invalid batch=%d cap=%d", batch, cap);
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice sq, skb, svb, sqn, skn, sm, sqr, dummy;
    if (!rt.resolve(q, &sq) || !rt.resolve(kb, &skb) || !rt.resolve(vb, &svb) ||
        !rt.resolve(q_norm, &sqn) || !rt.resolve(k_norm, &skn) || !rt.resolve(meta_dev, &sm) ||
        !rt.resolve(q_rot_out, &sqr) || !rt.resolve_or_dummy(nullptr, &dummy)) {
        return set_error(-1, "qdf2_block_qk_prep_batch: untracked pointer");
    }
    QdfRopeTurns turns = make_qdf_rope_turns(rope_base);
    int32_t cap_mask = cap - 1;
    uint32_t use_rings_dev = 1u;
    return dispatch_kernel(
        stream,
        "qdf2_block_qk_prep_kernel",
        MTLSizeMake(static_cast<NSUInteger>(batch * kQdfBlock), static_cast<NSUInteger>(kQdfHeads + kQdfKvHeads), 1),
        MTLSizeMake(static_cast<NSUInteger>(kQdfHeadDim), 1, 1),
        {
            MetalArg::buffer(0, sq),
            MetalArg::buffer(1, skb),
            MetalArg::buffer(2, svb),
            MetalArg::buffer(3, sqn),
            MetalArg::buffer(4, skn),
            MetalArg::buffer(5, sm),
            MetalArg::buffer(6, sqr),
            MetalArg::buffer(7, dummy),
            MetalArg::buffer(8, dummy),
            MetalArg::value(9, turns),
            MetalArg::value(10, eps),
            MetalArg::value(11, cap_mask),
            MetalArg::ptr_array(12, k_rings_dev, batch, true),
            MetalArg::ptr_array(13, v_rings_dev, batch, true),
            MetalArg::value(14, use_rings_dev),
        }
    );
}

int32_t barbatos_qdf2_block_qk_prep(
    const float* q,
    const float* kb,
    const float* vb,
    const float* q_norm,
    const float* k_norm,
    float eps,
    float rope_base,
    const int32_t* meta_dev,
    float* q_rot_out,
    uint16_t* k_ring,
    uint16_t* v_ring,
    int32_t cap,
    void* stream
) {
    if (cap <= 0 || (cap & (cap - 1)) != 0 || cap < kQdfBlock) {
        return set_error(-1, "qdf2_block_qk_prep: invalid ring cap %d", cap);
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice sq, skb, svb, sqn, skn, sm, sqr, skr, svr;
    if (!rt.resolve(q, &sq) || !rt.resolve(kb, &skb) || !rt.resolve(vb, &svb) ||
        !rt.resolve(q_norm, &sqn) || !rt.resolve(k_norm, &skn) || !rt.resolve(meta_dev, &sm) ||
        !rt.resolve(q_rot_out, &sqr) || !rt.resolve(k_ring, &skr) || !rt.resolve(v_ring, &svr)) {
        return set_error(-1, "qdf2_block_qk_prep: untracked pointer");
    }
    QdfRopeTurns turns = make_qdf_rope_turns(rope_base);
    int32_t cap_mask = cap - 1;
    uint32_t use_rings_dev = 0u;
    return dispatch_kernel(
        stream,
        "qdf2_block_qk_prep_kernel",
        MTLSizeMake(static_cast<NSUInteger>(kQdfBlock), static_cast<NSUInteger>(kQdfHeads + kQdfKvHeads), 1),
        MTLSizeMake(static_cast<NSUInteger>(kQdfHeadDim), 1, 1),
        {
            MetalArg::buffer(0, sq),
            MetalArg::buffer(1, skb),
            MetalArg::buffer(2, svb),
            MetalArg::buffer(3, sqn),
            MetalArg::buffer(4, skn),
            MetalArg::buffer(5, sm),
            MetalArg::buffer(6, sqr),
            MetalArg::buffer(7, skr),
            MetalArg::buffer(8, svr),
            MetalArg::value(9, turns),
            MetalArg::value(10, eps),
            MetalArg::value(11, cap_mask),
            MetalArg::ptr_array(12, nullptr, 0, false),
            MetalArg::ptr_array(13, nullptr, 0, false),
            MetalArg::value(14, use_rings_dev),
        }
    );
}

int32_t barbatos_qdf2_block_attn_q8_batch(
    const float* q_rot,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    const int32_t* meta_dev,
    int32_t batch,
    int32_t cap,
    int32_t window,
    void* out_q8,
    void* stream
) {
    if (batch <= 0 || batch > kQdfMaxBatch || window <= 0 || cap <= 0 || (cap & (cap - 1)) != 0 || cap < window + kQdfBlock) {
        return set_error(-1, "qdf2_block_attn_q8_batch: invalid batch=%d cap=%d window=%d", batch, cap, window);
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice sqr, sm, so, dummy;
    if (!rt.resolve(q_rot, &sqr) || !rt.resolve(meta_dev, &sm) ||
        !rt.resolve(out_q8, &so) || !rt.resolve_or_dummy(nullptr, &dummy)) {
        return set_error(-1, "qdf2_block_attn_q8_batch: untracked pointer");
    }
    int32_t cap_mask = cap - 1;
    uint32_t use_rings_dev = 1u;
    return dispatch_kernel(
        stream,
        "qdf2_block_attn_q8_kernel",
        MTLSizeMake(static_cast<NSUInteger>(kQdfHeads), static_cast<NSUInteger>(kQdfBlock), static_cast<NSUInteger>(batch)),
        MTLSizeMake(512, 1, 1),
        {
            MetalArg::buffer(0, sqr),
            MetalArg::buffer(1, dummy),
            MetalArg::buffer(2, dummy),
            MetalArg::buffer(3, sm),
            MetalArg::buffer(4, so),
            MetalArg::value(5, cap_mask),
            MetalArg::value(6, window),
            MetalArg::ptr_array(7, k_rings_dev, batch, false),
            MetalArg::ptr_array(8, v_rings_dev, batch, false),
            MetalArg::value(9, use_rings_dev),
        }
    );
}

int32_t barbatos_qdf2_block_attn_q8(
    const float* q_rot,
    const uint16_t* k_ring,
    const uint16_t* v_ring,
    const int32_t* meta_dev,
    int32_t cap,
    int32_t window,
    void* out_q8,
    void* stream
) {
    if (window <= 0 || cap <= 0 || (cap & (cap - 1)) != 0 || cap < window + kQdfBlock) {
        return set_error(-1, "qdf2_block_attn_q8: invalid cap=%d window=%d", cap, window);
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice sqr, skr, svr, sm, so;
    if (!rt.resolve(q_rot, &sqr) || !rt.resolve(k_ring, &skr) || !rt.resolve(v_ring, &svr) ||
        !rt.resolve(meta_dev, &sm) || !rt.resolve(out_q8, &so)) {
        return set_error(-1, "qdf2_block_attn_q8: untracked pointer");
    }
    int32_t cap_mask = cap - 1;
    uint32_t use_rings_dev = 0u;
    return dispatch_kernel(
        stream,
        "qdf2_block_attn_q8_kernel",
        MTLSizeMake(static_cast<NSUInteger>(kQdfHeads), static_cast<NSUInteger>(kQdfBlock), 1),
        MTLSizeMake(512, 1, 1),
        {
            MetalArg::buffer(0, sqr),
            MetalArg::buffer(1, skr),
            MetalArg::buffer(2, svr),
            MetalArg::buffer(3, sm),
            MetalArg::buffer(4, so),
            MetalArg::value(5, cap_mask),
            MetalArg::value(6, window),
            MetalArg::ptr_array(7, nullptr, 0, false),
            MetalArg::ptr_array(8, nullptr, 0, false),
            MetalArg::value(9, use_rings_dev),
        }
    );
}

int32_t barbatos_qdf2_norm_draft_rows_batch(
    const float* x,
    const float* norm_w,
    float eps,
    int32_t batch,
    int32_t n_drafts,
    float* hd_out,
    void* hd_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kQdfMaxBatch || n_drafts <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sx, snw, shd, sq;
    if (!rt.resolve(x, &sx) || !rt.resolve(norm_w, &snw) || !rt.resolve(hd_out, &shd) ||
        !rt.resolve_or_dummy(hd_q8_out, &sq)) {
        return set_error(-1, "qdf2_norm_draft_rows_batch: untracked pointer");
    }
    uint32_t has_q8 = hd_q8_out ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "qdf2_norm_draft_rows_kernel",
        MTLSizeMake(static_cast<NSUInteger>(n_drafts), static_cast<NSUInteger>(batch), 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sx),
            MetalArg::buffer(1, snw),
            MetalArg::buffer(2, shd),
            MetalArg::buffer(3, sq),
            MetalArg::value(4, eps),
            MetalArg::value(5, has_q8),
            MetalArg::value(6, n_drafts),
        }
    );
}

int32_t barbatos_qdf2_norm_draft_rows(
    const float* x,
    const float* norm_w,
    float eps,
    int32_t n_drafts,
    float* hd_out,
    void* hd_q8_out,
    void* stream
) {
    return barbatos_qdf2_norm_draft_rows_batch(x, norm_w, eps, 1, n_drafts, hd_out, hd_q8_out, stream);
}

static int32_t qdf2_top16_impl(
    const float* logits,
    int32_t n_drafts,
    int32_t n_vocab,
    int32_t n_cols,
    const int32_t* col_map,
    float cap,
    void* scratch,
    int32_t* cand_out,
    float* tail_lse_out,
    void* stream
) {
    if (n_drafts <= 0 || n_cols <= 0) return 0;
    int32_t chunks = (n_cols + kQdfTopChunk - 1) / kQdfTopChunk;
    if (chunks > 64) {
        return set_error(-1, "qdf2_top16: chunks %d > 64 (n_cols=%d)", chunks, n_cols);
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice sl, spart, scand, stail, scol;
    if (!rt.resolve(logits, &sl) || !rt.resolve(scratch, &spart) ||
        !rt.resolve(cand_out, &scand) || !rt.resolve(tail_lse_out, &stail) ||
        !rt.resolve_or_dummy(col_map, &scol)) {
        return set_error(-1, "qdf2_top16: untracked pointer");
    }
    size_t lse_byte_off = static_cast<size_t>(n_drafts) * static_cast<size_t>(chunks) * static_cast<size_t>(kQdfTopK) * 8;
    BufferSlice splse = spart;
    splse.offset += static_cast<NSUInteger>(lse_byte_off);
    splse.gpu_addr += lse_byte_off;

    int32_t rc = dispatch_kernel(
        stream,
        "qdf2_top16_part_kernel",
        MTLSizeMake(static_cast<NSUInteger>(n_drafts), static_cast<NSUInteger>(chunks), 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sl),
            MetalArg::buffer(1, spart),
            MetalArg::buffer(2, splse),
            MetalArg::value(3, n_cols),
            MetalArg::value(4, cap),
            MetalArg::value(5, chunks),
        }
    );
    if (rc != 0) return rc;

    uint32_t has_col_map = col_map ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "qdf2_top16_merge_kernel",
        MTLSizeMake(static_cast<NSUInteger>(n_drafts), 1, 1),
        MTLSizeMake(512, 1, 1),
        {
            MetalArg::buffer(0, spart),
            MetalArg::buffer(1, splse),
            MetalArg::buffer(2, scand),
            MetalArg::buffer(3, stail),
            MetalArg::value(4, chunks),
            MetalArg::value(5, n_vocab),
            MetalArg::value(6, cap),
            MetalArg::buffer(7, scol),
            MetalArg::value(8, n_cols),
            MetalArg::value(9, has_col_map),
        }
    );
}

int32_t barbatos_qdf2_top16(
    const float* logits,
    int32_t n_drafts,
    int32_t n_vocab,
    float cap,
    void* scratch,
    int32_t* cand_out,
    float* tail_lse_out,
    void* stream
) {
    return qdf2_top16_impl(logits, n_drafts, n_vocab, n_vocab, nullptr, cap, scratch, cand_out, tail_lse_out, stream);
}

int32_t barbatos_qdf2_top16_mapped(
    const float* logits,
    int32_t n_drafts,
    int32_t n_vocab,
    int32_t n_cols,
    const int32_t* col_map,
    float cap,
    void* scratch,
    int32_t* cand_out,
    float* tail_lse_out,
    void* stream
) {
    return qdf2_top16_impl(logits, n_drafts, n_vocab, n_cols, col_map, cap, scratch, cand_out, tail_lse_out, stream);
}

int32_t barbatos_qdf2_select_batch(
    const int32_t* meta_dev,
    const int32_t* cand,
    const float* tail_lse,
    const float* g,
    const uint16_t* pred,
    const uint16_t* succ,
    int32_t batch,
    int32_t n_drafts,
    float cap,
    int32_t* ids_out,
    float* conf_out,
    void* stream
) {
    if (batch <= 0 || n_drafts <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sm, scand, stail, sg, spred, ssucc, sids, sconf;
    if (!rt.resolve(meta_dev, &sm) || !rt.resolve(cand, &scand) || !rt.resolve_or_dummy(tail_lse, &stail) ||
        !rt.resolve(g, &sg) || !rt.resolve(pred, &spred) || !rt.resolve(succ, &ssucc) ||
        !rt.resolve(ids_out, &sids) || !rt.resolve(conf_out, &sconf)) {
        return set_error(-1, "qdf2_select_batch: untracked pointer");
    }
    uint32_t has_tail = tail_lse ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "qdf2_select_kernel",
        MTLSizeMake(static_cast<NSUInteger>(batch), 1, 1),
        MTLSizeMake(512, 1, 1),
        {
            MetalArg::buffer(0, sm),
            MetalArg::buffer(1, scand),
            MetalArg::buffer(2, stail),
            MetalArg::buffer(3, sg),
            MetalArg::buffer(4, spred),
            MetalArg::buffer(5, ssucc),
            MetalArg::buffer(6, sids),
            MetalArg::buffer(7, sconf),
            MetalArg::value(8, n_drafts),
            MetalArg::value(9, cap),
            MetalArg::value(10, has_tail),
        }
    );
}

int32_t barbatos_qdf2_select(
    const int32_t* meta_dev,
    const int32_t* cand,
    const float* tail_lse,
    const float* g,
    const uint16_t* pred,
    const uint16_t* succ,
    int32_t n_drafts,
    float cap,
    int32_t* ids_out,
    float* conf_out,
    void* stream
) {
    return barbatos_qdf2_select_batch(
        meta_dev, cand, tail_lse, g, pred, succ, 1, n_drafts, cap, ids_out, conf_out, stream
    );
}

} // extern "C"
