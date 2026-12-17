#include "barbatos_metal_internal.h"

#include <algorithm>

using namespace barbatos_metal;

namespace {

int32_t build_expert_gpu_addrs(
    const uint64_t* expert_ptrs,
    const int32_t* expert_ids,
    int32_t n_active_ids,
    void* stream,
    std::vector<uint64_t>& out_addrs,
    std::vector<id<MTLBuffer>>& out_res
) {
    auto& rt = MetalRuntime::instance();
    BufferSlice s_ptrs;
    if (!rt.resolve(expert_ptrs, &s_ptrs)) {
        return set_error(-1, "moe_forward: expert_ptrs %p not tracked", expert_ptrs);
    }
    int32_t max_entries = static_cast<int32_t>(std::min<size_t>(s_ptrs.remaining / sizeof(uint64_t), 512));
    if (max_entries <= 0) {
        return set_error(-1, "moe_forward: empty expert_ptrs buffer");
    }
    const int32_t* active_ptr = nullptr;
    int32_t active_cnt = 0;
    if (expert_ids != nullptr && n_active_ids > 0 && !is_stream_capturing(stream)) {
        const void* first_exp = reinterpret_cast<const void*>(static_cast<uintptr_t>(expert_ptrs[0]));
        if (rt.is_expert_slab_ptr(first_exp)) {
            int32_t rc = stream_sync_internal(stream);
            if (rc != 0) return rc;
            active_ptr = expert_ids;
            active_cnt = n_active_ids;
        }
    }
    if (!rt.resolve_ptr_array(expert_ptrs, max_entries, out_addrs, out_res, active_ptr, active_cnt)) {
        return -1;
    }
    return 0;
}

MetalArg bytes_vec_arg(uint32_t idx, const std::vector<uint64_t>& addrs) {
    MetalArg a;
    a.kind = MetalArg::Kind::Bytes;
    a.index = idx;
    size_t nbytes = addrs.size() * sizeof(uint64_t);
    a.bytes.resize(nbytes);
    std::memcpy(a.bytes.data(), addrs.data(), nbytes);
    return a;
}

} // namespace

extern "C" {

int32_t barbatos_moe_route_sigmoid(
    const float* logits,
    const float* bias,
    int32_t* out_ids,
    float* out_weights,
    int32_t rows,
    int32_t n_expert,
    int32_t k,
    float weight_scale,
    void* stream
) {
    if (rows <= 0 || n_expert <= 0 || k <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sl, sb, si, sw;
    if (!rt.resolve(logits, &sl) || !rt.resolve_or_dummy(bias, &sb) ||
        !rt.resolve(out_ids, &si) || !rt.resolve(out_weights, &sw)) {
        return set_error(-1, "moe_route_sigmoid: untracked pointer");
    }
    uint32_t has_bias = bias ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "moe_route_sigmoid_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
        MTLSizeMake(32, 1, 1),
        {
            MetalArg::buffer(0, sl),
            MetalArg::buffer(1, sb),
            MetalArg::buffer(2, si),
            MetalArg::buffer(3, sw),
            MetalArg::value(4, n_expert),
            MetalArg::value(5, k),
            MetalArg::value(6, weight_scale),
            MetalArg::value(7, has_bias),
        }
    );
}

int32_t barbatos_moe_route_softmax(
    const float* logits,
    int32_t* out_ids,
    float* out_weights,
    int32_t rows,
    int32_t n_expert,
    int32_t k,
    void* stream
) {
    if (rows <= 0 || n_expert <= 0 || k <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sl, si, sw;
    if (!rt.resolve(logits, &sl) || !rt.resolve(out_ids, &si) || !rt.resolve(out_weights, &sw)) {
        return set_error(-1, "moe_route_softmax: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "moe_route_softmax_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
        MTLSizeMake(32, 1, 1),
        {
            MetalArg::buffer(0, sl),
            MetalArg::buffer(1, si),
            MetalArg::buffer(2, sw),
            MetalArg::value(3, n_expert),
            MetalArg::value(4, k),
        }
    );
}

int32_t barbatos_moe_route_softmax_zero_1row(
    const float* logits,
    int32_t* out_ids,
    float* out_weights,
    float* out_zero,
    int32_t zero_elems,
    int32_t n_expert,
    int32_t k,
    void* stream
) {
    if (n_expert <= 0 || k <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sl, si, sw, sz;
    if (!rt.resolve(logits, &sl) || !rt.resolve(out_ids, &si) ||
        !rt.resolve(out_weights, &sw) || !rt.resolve(out_zero, &sz)) {
        return set_error(-1, "moe_route_softmax_zero_1row: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "moe_route_softmax_zero_1row_kernel",
        MTLSizeMake(1, 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sl),
            MetalArg::buffer(1, si),
            MetalArg::buffer(2, sw),
            MetalArg::buffer(3, sz),
            MetalArg::value(4, zero_elems),
            MetalArg::value(5, n_expert),
            MetalArg::value(6, k),
        }
    );
}

int32_t barbatos_moe_forward_overlay(
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint64_t* expert_ptrs,
    float* scratch_gu,
    float* out_f32,
    void* scratch_q8_1,
    int32_t rows,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    int32_t quant_type,
    float gate_softcap,
    float up_softcap,
    void* stream
) {
    (void)scratch_q8_1;
    if (rows <= 0) return 0;
    if (n_embd <= 0 || n_ff <= 0 || k <= 0) {
        return set_error(-1, "moe_forward_overlay: invalid dimensions");
    }
    if (quant_type != 40 && quant_type != 8) {
        return set_error(-1, "moe_forward_overlay: unsupported quant_type %d", quant_type);
    }
    if (quant_type == 40 && ((n_embd & 63) != 0 || (n_ff & 63) != 0)) {
        return set_error(-1, "moe_forward_overlay: NVFP4 requires n_embd/n_ff multiple of 64");
    }
    if (quant_type == 8 && ((n_embd & 31) != 0 || (n_ff & 31) != 0)) {
        return set_error(-1, "moe_forward_overlay: Q8_0 requires n_embd/n_ff multiple of 32");
    }

    auto& rt = MetalRuntime::instance();
    BufferSlice sx, si, sw, sh, so;
    if (!rt.resolve(x_f32, &sx) || !rt.resolve(expert_ids, &si) || !rt.resolve(expert_weights, &sw) ||
        !rt.resolve(scratch_gu, &sh) || !rt.resolve(out_f32, &so)) {
        return set_error(-1, "moe_forward_overlay: untracked pointer");
    }

    std::vector<uint64_t> gpu_addrs;
    std::vector<id<MTLBuffer>> res;
    int32_t rc = build_expert_gpu_addrs(expert_ptrs, expert_ids, rows * k, stream, gpu_addrs, res);
    if (rc != 0) return rc;

    int32_t n_exp = static_cast<int32_t>(gpu_addrs.size());
    bool use_grouped_mma = (scratch_q8_1 != nullptr)
                        && (rows >= 32)
                        && (n_exp <= 512)
                        && ((n_ff & 31) == 0)
                        && ((n_embd & 31) == 0);

    size_t req_h_bytes = static_cast<size_t>(rows) * static_cast<size_t>(k) * static_cast<size_t>(n_ff) * sizeof(float);
    BufferSlice sh_use = sh;
    if (sh_use.remaining < req_h_bytes) {
        BufferSlice saux;
        if (scratch_q8_1 != nullptr && rt.resolve(scratch_q8_1, &saux) && saux.remaining >= req_h_bytes) {
            sh_use = saux;
        } else {
            return set_error(-1, "moe_forward_overlay: scratch_gu (%zu B) too small for %zu B",
                             sh_use.remaining, req_h_bytes);
        }
    }

    if (use_grouped_mma) {
        int32_t total_pairs = rows * k;
        int32_t m_tile = 32;
        size_t ind1_off = 0;
        size_t ind2_off = 16;
        size_t pairs_off = 32;
        size_t pairs_bytes = ((static_cast<size_t>(total_pairs) * sizeof(int32_t) + 15) & ~size_t(15));
        size_t tiles_off = pairs_off + pairs_bytes;
        size_t max_tiles = static_cast<size_t>(total_pairs + n_exp);
        size_t ws_bytes = tiles_off + max_tiles * 16;

        id<MTLBuffer> ws_buf = rt.ensure_moe_workspace(ws_bytes);
        if (ws_buf == nil) return -1;

        BufferSlice s_ind1{ws_buf, static_cast<NSUInteger>(ind1_off), 0, 16};
        BufferSlice s_ind2{ws_buf, static_cast<NSUInteger>(ind2_off), 0, 16};
        BufferSlice s_pairs{ws_buf, static_cast<NSUInteger>(pairs_off), 0, pairs_bytes};
        BufferSlice s_tiles{ws_buf, static_cast<NSUInteger>(tiles_off), 0, max_tiles * 16};

        uint32_t gx1 = static_cast<uint32_t>((n_ff + 31) / 32);
        uint32_t gx2 = static_cast<uint32_t>((n_embd + 31) / 32);

        rc = dispatch_kernel(
            stream,
            "moe_group_experts_kernel",
            MTLSizeMake(1, 1, 1),
            MTLSizeMake(256, 1, 1),
            {
                MetalArg::buffer(0, si),
                MetalArg::buffer(1, s_ind1),
                MetalArg::buffer(2, s_ind2),
                MetalArg::buffer(3, s_pairs),
                MetalArg::buffer(4, s_tiles),
                MetalArg::value(5, total_pairs),
                MetalArg::value(6, n_exp),
                MetalArg::value(7, m_tile),
                MetalArg::value(8, gx1),
                MetalArg::value(9, gx2),
            }
        );
        if (rc != 0) return rc;

        uint32_t out_elems = static_cast<uint32_t>(rows) * static_cast<uint32_t>(n_embd);
        uint32_t zero_groups = (out_elems + 1023u) / 1024u;
        rc = dispatch_kernel(
            stream,
            "moe_zero_f32_kernel",
            MTLSizeMake(zero_groups, 1, 1),
            MTLSizeMake(256, 1, 1),
            {
                MetalArg::buffer(0, so),
                MetalArg::value(1, out_elems),
            }
        );
        if (rc != 0) return rc;

        const char* k1 = (quant_type == 40)
            ? "moe_gate_up_swiglu_nvfp4_grouped_mma_kernel"
            : "moe_gate_up_swiglu_q8_0_grouped_mma_kernel";
        const char* k2 = (quant_type == 40)
            ? "moe_down_sum_nvfp4_grouped_mma_kernel"
            : "moe_down_sum_q8_0_grouped_mma_kernel";

        rc = dispatch_kernel_indirect(
            stream,
            k1,
            ws_buf,
            static_cast<NSUInteger>(ind1_off),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sx),
                MetalArg::buffer(1, s_pairs),
                MetalArg::buffer(2, s_tiles),
                bytes_vec_arg(3, gpu_addrs),
                MetalArg::buffer(4, sh_use),
                MetalArg::value(5, n_embd),
                MetalArg::value(6, n_ff),
                MetalArg::value(7, k),
                MetalArg::value(8, gate_softcap),
                MetalArg::value(9, up_softcap),
            },
            res
        );
        if (rc != 0) return rc;

        return dispatch_kernel_indirect(
            stream,
            k2,
            ws_buf,
            static_cast<NSUInteger>(ind2_off),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sh_use),
                MetalArg::buffer(1, sw),
                MetalArg::buffer(2, s_pairs),
                MetalArg::buffer(3, s_tiles),
                bytes_vec_arg(4, gpu_addrs),
                MetalArg::buffer(5, so),
                MetalArg::value(6, n_embd),
                MetalArg::value(7, n_ff),
                MetalArg::value(8, k),
            },
            res
        );
    }

    const char* k1 = (quant_type == 40) ? "moe_gate_up_swiglu_nvfp4_kernel" : "moe_gate_up_swiglu_q8_0_kernel";
    const char* k2 = (quant_type == 40) ? "moe_down_sum_nvfp4_kernel" : "moe_down_sum_q8_0_kernel";

    NSUInteger gx1 = (quant_type == 40)
        ? static_cast<NSUInteger>((n_ff + 15) / 16)
        : static_cast<NSUInteger>((n_ff + 3) / 4);
    NSUInteger gy1 = static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(k);
    rc = dispatch_kernel(
        stream,
        k1,
        MTLSizeMake(gx1, gy1, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sx),
            MetalArg::buffer(1, si),
            bytes_vec_arg(2, gpu_addrs),
            MetalArg::buffer(3, sh_use),
            MetalArg::value(4, n_embd),
            MetalArg::value(5, n_ff),
            MetalArg::value(6, k),
            MetalArg::value(7, gate_softcap),
            MetalArg::value(8, up_softcap),
        },
        res
    );
    if (rc != 0) return rc;

    NSUInteger gx2 = (quant_type == 40)
        ? static_cast<NSUInteger>((n_embd + 15) / 16)
        : static_cast<NSUInteger>((n_embd + 3) / 4);
    return dispatch_kernel(
        stream,
        k2,
        MTLSizeMake(gx2, static_cast<NSUInteger>(rows), 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sh_use),
            MetalArg::buffer(1, si),
            MetalArg::buffer(2, sw),
            bytes_vec_arg(3, gpu_addrs),
            MetalArg::buffer(4, so),
            MetalArg::value(5, n_embd),
            MetalArg::value(6, n_ff),
            MetalArg::value(7, k),
        },
        res
    );
}

int32_t barbatos_moe_forward_nvfp4_1row_prezeroed(
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint64_t* expert_ptrs,
    float* scratch_gu,
    float* out_f32,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap,
    void* stream
) {
    return barbatos_moe_forward_overlay(
        x_f32, expert_ids, expert_weights, expert_ptrs, scratch_gu, out_f32,
        nullptr, 1, n_embd, n_ff, k, 40, gate_softcap, up_softcap, stream
    );
}

} // extern "C"
