#include "barbatos_metal_internal.h"

using namespace barbatos_metal;

extern "C" {

int32_t barbatos_argmax_rows_f32(
    const float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    void* stream
) {
    return barbatos_argmax_f32(logits, out_ids, rows, vocab, stream);
}

int32_t barbatos_qwen4_hc_expand_f32(
    const float* x,
    float* h_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sx, so;
    if (!rt.resolve(x, &sx) || !rt.resolve(h_out, &so)) {
        return set_error(-1, "qwen4_hc_expand_f32: untracked pointer");
    }
    uint64_t total = static_cast<uint64_t>(rows) * hc_count * h_dim;
    NSUInteger gx = static_cast<NSUInteger>((total + 255) / 256);
    return dispatch_kernel(
        stream,
        "qwen4_hc_expand_kernel",
        MTLSizeMake(gx, 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sx),
            MetalArg::buffer(1, so),
            MetalArg::value(2, rows),
            MetalArg::value(3, h_dim),
            MetalArg::value(4, hc_count),
        }
    );
}

int32_t barbatos_qwen4_hc_group_rmsnorm_f32(
    const float* h,
    const float* w,
    float* out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sh, sw, so;
    if (!rt.resolve(h, &sh) || !rt.resolve(w, &sw) || !rt.resolve(out, &so)) {
        return set_error(-1, "qwen4_hc_group_rmsnorm_f32: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "qwen4_hc_group_rmsnorm_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(hc_count), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sh),
            MetalArg::buffer(1, sw),
            MetalArg::buffer(2, so),
            MetalArg::value(3, h_dim),
            MetalArg::value(4, hc_count),
            MetalArg::value(5, eps),
        }
    );
}

int32_t barbatos_qwen4_hc_silu_div_f32(
    float* z,
    int32_t rows,
    int32_t lowrank,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0 || lowrank <= 0 || hc_count <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sz;
    if (!rt.resolve(z, &sz)) return set_error(-1, "qwen4_hc_silu_div_f32: untracked pointer");
    int32_t n = rows * lowrank;
    float inv_hc = 1.0f / static_cast<float>(hc_count);
    return dispatch_kernel(
        stream,
        "qwen4_hc_silu_div_kernel",
        MTLSizeMake(static_cast<NSUInteger>((n + 255) / 256), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sz),
            MetalArg::value(1, n),
            MetalArg::value(2, inv_hc),
        }
    );
}

int32_t barbatos_qwen4_hc_mix_f32(
    const float* h_norm,
    const float* up_logits,
    float* mixed_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sh, su, so;
    if (!rt.resolve(h_norm, &sh) || !rt.resolve(up_logits, &su) || !rt.resolve(mixed_out, &so)) {
        return set_error(-1, "qwen4_hc_mix_f32: untracked pointer");
    }
    uint64_t total = static_cast<uint64_t>(rows) * h_dim;
    return dispatch_kernel(
        stream,
        "qwen4_hc_mix_kernel",
        MTLSizeMake(static_cast<NSUInteger>((total + 255) / 256), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sh),
            MetalArg::buffer(1, su),
            MetalArg::buffer(2, so),
            MetalArg::value(3, rows),
            MetalArg::value(4, h_dim),
            MetalArg::value(5, hc_count),
        }
    );
}

int32_t barbatos_qwen4_hc_mean_f32(
    const float* h,
    float* out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sh, so;
    if (!rt.resolve(h, &sh) || !rt.resolve(out, &so)) {
        return set_error(-1, "qwen4_hc_mean_f32: untracked pointer");
    }
    uint64_t total = static_cast<uint64_t>(rows) * h_dim;
    return dispatch_kernel(
        stream,
        "qwen4_hc_mean_kernel",
        MTLSizeMake(static_cast<NSUInteger>((total + 255) / 256), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sh),
            MetalArg::buffer(1, so),
            MetalArg::value(2, rows),
            MetalArg::value(3, h_dim),
            MetalArg::value(4, hc_count),
        }
    );
}

int32_t barbatos_qwen4_hc_inject_add_f32(
    float* h_inout,
    const float* branch_out,
    const float* inj_logits,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sh, sb, si;
    if (!rt.resolve(h_inout, &sh) || !rt.resolve(branch_out, &sb) || !rt.resolve(inj_logits, &si)) {
        return set_error(-1, "qwen4_hc_inject_add_f32: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "qwen4_hc_inject_add_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), static_cast<NSUInteger>(hc_count), 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sh),
            MetalArg::buffer(1, sb),
            MetalArg::buffer(2, si),
            MetalArg::value(3, rows),
            MetalArg::value(4, h_dim),
            MetalArg::value(5, hc_count),
        }
    );
}

int32_t barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32(
    const float* h,
    const float* w,
    float* out_f32,
    void* out_q8,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
) {
    return barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(h, w, out_f32, out_q8, 1, h_dim, hc_count, eps, stream);
}

int32_t barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
    const float* h,
    const float* w,
    float* out_f32,
    void* out_q8,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    if (h_dim <= 2048 && (h_dim & 31) == 0) {
        auto& rt = MetalRuntime::instance();
        BufferSlice sh, sw, so, sq, dummy;
        if (!rt.resolve(h, &sh) || !rt.resolve(w, &sw) || !rt.resolve(out_f32, &so) ||
            !rt.resolve_or_dummy(out_q8, &sq) || !rt.resolve_or_dummy(nullptr, &dummy)) {
            return set_error(-1, "qwen4_hc_group_rmsnorm_q8_multi_f32: untracked pointer");
        }
        uint32_t has_inject = 0u;
        uint32_t has_q8 = out_q8 ? 1u : 0u;
        return dispatch_kernel(
            stream,
            "qwen4_hc_inject_rmsnorm_q8_fused_kernel",
            MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(hc_count), 1, 1),
            MTLSizeMake(256, 1, 1),
            {
                MetalArg::buffer(0, sh),
                MetalArg::buffer(1, dummy),
                MetalArg::buffer(2, dummy),
                MetalArg::buffer(3, sw),
                MetalArg::buffer(4, so),
                MetalArg::buffer(5, sq),
                MetalArg::value(6, h_dim),
                MetalArg::value(7, hc_count),
                MetalArg::value(8, eps),
                MetalArg::value(9, has_inject),
                MetalArg::value(10, has_q8),
            }
        );
    }
    int32_t rc = barbatos_qwen4_hc_group_rmsnorm_f32(h, w, out_f32, rows, h_dim, hc_count, eps, stream);
    if (rc != 0) return rc;
    if (out_q8) {
        return barbatos_quantize_q8_1_f32(out_f32, out_q8, rows, hc_count * h_dim, stream);
    }
    return 0;
}

int32_t barbatos_qwen4_hc_inject_rmsnorm_q8_1row_f32(
    float* h_inout,
    const float* branch_out,
    const float* inj_logits,
    const float* next_norm_w,
    float* out_f32,
    void* out_q8,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
) {
    return barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
        h_inout, branch_out, inj_logits, next_norm_w, out_f32, out_q8, 1, h_dim, hc_count, eps, stream
    );
}

int32_t barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
    float* h_inout,
    const float* branch_out,
    const float* inj_logits,
    const float* next_norm_w,
    float* out_f32,
    void* out_q8,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    if (h_dim <= 2048 && (h_dim & 31) == 0) {
        auto& rt = MetalRuntime::instance();
        BufferSlice sh, sb, si, sw, so, sq;
        if (!rt.resolve(h_inout, &sh) || !rt.resolve(branch_out, &sb) || !rt.resolve(inj_logits, &si) ||
            !rt.resolve(next_norm_w, &sw) || !rt.resolve(out_f32, &so) || !rt.resolve_or_dummy(out_q8, &sq)) {
            return set_error(-1, "qwen4_hc_inject_rmsnorm_q8_multi_f32: untracked pointer");
        }
        uint32_t has_inject = 1u;
        uint32_t has_q8 = out_q8 ? 1u : 0u;
        return dispatch_kernel(
            stream,
            "qwen4_hc_inject_rmsnorm_q8_fused_kernel",
            MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(hc_count), 1, 1),
            MTLSizeMake(256, 1, 1),
            {
                MetalArg::buffer(0, sh),
                MetalArg::buffer(1, sb),
                MetalArg::buffer(2, si),
                MetalArg::buffer(3, sw),
                MetalArg::buffer(4, so),
                MetalArg::buffer(5, sq),
                MetalArg::value(6, h_dim),
                MetalArg::value(7, hc_count),
                MetalArg::value(8, eps),
                MetalArg::value(9, has_inject),
                MetalArg::value(10, has_q8),
            }
        );
    }
    int32_t rc = barbatos_qwen4_hc_inject_add_f32(h_inout, branch_out, inj_logits, rows, h_dim, hc_count, stream);
    if (rc != 0) return rc;
    return barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(h_inout, next_norm_w, out_f32, out_q8, rows, h_dim, hc_count, eps, stream);
}

int32_t barbatos_qwen4_hc_down_silu_inject_1row_f32(
    const uint16_t* down_bf16,
    const uint16_t* inject_bf16,
    const float* h_norm,
    float* z_out,
    float* inj_out,
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count,
    void* stream
) {
    int32_t rc = barbatos_bf16_gemm_f32(down_bf16, h_norm, z_out, 1, lowrank, hc_dim, stream);
    if (rc != 0) return rc;
    rc = barbatos_qwen4_hc_silu_div_f32(z_out, 1, lowrank, hc_count, stream);
    if (rc != 0) return rc;
    if (inject_bf16 && inj_out) {
        rc = barbatos_bf16_gemm_f32(inject_bf16, h_norm, inj_out, 1, hc_count, hc_dim, stream);
    }
    return rc;
}

int32_t barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
    const void* down_q8_soa,
    const uint16_t* inject_bf16,
    const void* h_q8,
    const float* h_norm,
    float* z_out,
    float* inj_out,
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count,
    void* stream
) {
    return barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
        down_q8_soa, inject_bf16, h_q8, h_norm, z_out, inj_out, 1, lowrank, hc_dim, hc_count, stream
    );
}

int32_t barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
    const void* down_q8_soa,
    const uint16_t* inject_bf16,
    const void* h_q8,
    const float* h_norm,
    float* z_out,
    float* inj_out,
    int32_t rows,
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0 || lowrank <= 0 || hc_dim <= 0) return 0;
    if (rows == 1 && (hc_dim & 31) == 0) {
        auto& rt = MetalRuntime::instance();
        BufferSlice sd, si, sq, sh, sz, sio;
        if (!rt.resolve(down_q8_soa, &sd) || !rt.resolve_or_dummy(inject_bf16, &si) ||
            !rt.resolve(h_q8, &sq) || !rt.resolve_or_dummy(h_norm, &sh) ||
            !rt.resolve(z_out, &sz) || !rt.resolve_or_dummy(inj_out, &sio)) {
            return set_error(-1, "qwen4_hc_down_q8_silu_inject_multi_f32: untracked pointer");
        }
        uint32_t has_inj = (inject_bf16 && inj_out) ? 1u : 0u;
        NSUInteger gx = static_cast<NSUInteger>((lowrank + 7) >> 3) + (has_inj ? static_cast<NSUInteger>(hc_count) : 0);
        return dispatch_kernel(
            stream,
            "qwen4_hc_down_q8_silu_inject_1row_kernel",
            MTLSizeMake(gx, 1, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sd),
                MetalArg::buffer(1, si),
                MetalArg::buffer(2, sq),
                MetalArg::buffer(3, sh),
                MetalArg::buffer(4, sz),
                MetalArg::buffer(5, sio),
                MetalArg::value(6, lowrank),
                MetalArg::value(7, hc_dim),
                MetalArg::value(8, hc_count),
                MetalArg::value(9, has_inj),
            }
        );
    }
    if (rows <= 8 && (lowrank & 7) == 0 && (hc_dim & 31) == 0) {
        auto& rt = MetalRuntime::instance();
        BufferSlice sd, si, sq, sh, sz, sio;
        if (!rt.resolve(down_q8_soa, &sd) || !rt.resolve_or_dummy(inject_bf16, &si) ||
            !rt.resolve(h_q8, &sq) || !rt.resolve_or_dummy(h_norm, &sh) ||
            !rt.resolve(z_out, &sz) || !rt.resolve_or_dummy(inj_out, &sio)) {
            return set_error(-1, "qwen4_hc_down_q8_silu_inject_multi_f32: untracked pointer");
        }
        uint32_t has_inj = (inject_bf16 && inj_out) ? 1u : 0u;
        NSUInteger gx = static_cast<NSUInteger>(lowrank >> 3) + (has_inj ? static_cast<NSUInteger>(hc_count) : 0);
        return dispatch_kernel(
            stream,
            "qwen4_hc_down_q8_silu_inject_fused_kernel",
            MTLSizeMake(gx, 1, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sd),
                MetalArg::buffer(1, si),
                MetalArg::buffer(2, sq),
                MetalArg::buffer(3, sh),
                MetalArg::buffer(4, sz),
                MetalArg::buffer(5, sio),
                MetalArg::value(6, rows),
                MetalArg::value(7, lowrank),
                MetalArg::value(8, hc_dim),
                MetalArg::value(9, hc_count),
                MetalArg::value(10, has_inj),
            }
        );
    }
    int32_t rc = barbatos_q8_0_soa_gemm_preq_f32(down_q8_soa, h_q8, z_out, rows, lowrank, hc_dim, stream);
    if (rc != 0) return rc;
    rc = barbatos_qwen4_hc_silu_div_f32(z_out, rows, lowrank, hc_count, stream);
    if (rc != 0) return rc;
    if (inject_bf16 && inj_out) {
        rc = barbatos_bf16_gemm_f32(inject_bf16, h_norm, inj_out, rows, hc_count, hc_dim, stream);
    }
    return rc;
}

int32_t barbatos_qwen4_hc_up_mix_1row_f32(
    const uint16_t* up_bf16,
    const float* hc_z,
    const float* h_norm,
    float* mixed_out,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
) {
    if (h_dim <= 0 || lowrank <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice su, sz, sh, so;
    if (!rt.resolve(up_bf16, &su) || !rt.resolve(hc_z, &sz) ||
        !rt.resolve(h_norm, &sh) || !rt.resolve(mixed_out, &so)) {
        return set_error(-1, "qwen4_hc_up_mix_1row_f32: untracked pointer");
    }
    int32_t rows = 1;
    NSUInteger gx = static_cast<NSUInteger>((h_dim + 3) / 4);
    return dispatch_kernel(
        stream,
        "qwen4_hc_up_bf16_mix_kernel",
        MTLSizeMake(gx, 1, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, su),
            MetalArg::buffer(1, sz),
            MetalArg::buffer(2, sh),
            MetalArg::buffer(3, so),
            MetalArg::value(4, rows),
            MetalArg::value(5, h_dim),
            MetalArg::value(6, lowrank),
        }
    );
}

int32_t barbatos_qwen4_hc_up_q8_mix_1row_f32(
    const void* up_q8_soa,
    const float* hc_z,
    const float* h_norm,
    float* mixed_out,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
) {
    return barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(up_q8_soa, hc_z, h_norm, mixed_out, nullptr, 1, h_dim, lowrank, stream);
}

int32_t barbatos_qwen4_hc_up_q8_mix_q8_1row_f32(
    const void* up_q8_soa,
    const float* hc_z,
    const float* h_norm,
    float* mixed_out,
    void* q8_out,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
) {
    return barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(up_q8_soa, hc_z, h_norm, mixed_out, q8_out, 1, h_dim, lowrank, stream);
}

int32_t barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
    const void* up_q8_soa,
    const float* hc_z,
    const float* h_norm,
    float* mixed_out,
    void* q8_out,
    int32_t rows,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || lowrank <= 0) return 0;
    if (!mixed_out && !q8_out) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice su, sz, sh, so, sq;
    if (!rt.resolve(up_q8_soa, &su) || !rt.resolve(hc_z, &sz) ||
        !rt.resolve(h_norm, &sh) || !rt.resolve_or_dummy(mixed_out, &so) ||
        !rt.resolve_or_dummy(q8_out, &sq)) {
        return set_error(-1, "qwen4_hc_up_q8_mix_q8_multi_f32: untracked pointer");
    }
    uint32_t has_mixed = mixed_out ? 1u : 0u;
    uint32_t has_q8 = q8_out ? 1u : 0u;
    NSUInteger gx = static_cast<NSUInteger>((h_dim + 31) / 32);
    if (rows == 1 && lowrank == 256) {
        return dispatch_kernel(
            stream,
            "qwen4_hc_up_q8_mix_q8_1row_kernel",
            MTLSizeMake(gx, 1, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, su),
                MetalArg::buffer(1, sz),
                MetalArg::buffer(2, sh),
                MetalArg::buffer(3, so),
                MetalArg::buffer(4, sq),
                MetalArg::value(5, h_dim),
                MetalArg::value(6, has_mixed),
                MetalArg::value(7, has_q8),
            }
        );
    }
    if (lowrank == 256) {
        NSUInteger gy = static_cast<NSUInteger>((rows + 7) / 8);
        return dispatch_kernel(
            stream,
            "qwen4_hc_up_q8_mix_q8_multirow_kernel",
            MTLSizeMake(gx, gy, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, su),
                MetalArg::buffer(1, sz),
                MetalArg::buffer(2, sh),
                MetalArg::buffer(3, so),
                MetalArg::buffer(4, sq),
                MetalArg::value(5, rows),
                MetalArg::value(6, h_dim),
                MetalArg::value(7, has_mixed),
                MetalArg::value(8, has_q8),
            }
        );
    }
    return dispatch_kernel(
        stream,
        "qwen4_hc_up_q8_mix_q8_kernel",
        MTLSizeMake(gx, static_cast<NSUInteger>(rows), 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, su),
            MetalArg::buffer(1, sz),
            MetalArg::buffer(2, sh),
            MetalArg::buffer(3, so),
            MetalArg::buffer(4, sq),
            MetalArg::value(5, rows),
            MetalArg::value(6, h_dim),
            MetalArg::value(7, lowrank),
            MetalArg::value(8, has_mixed),
            MetalArg::value(9, has_q8),
        }
    );
}

int32_t barbatos_qwen4_loop_exit_blend_f32(
    const float* h_pass0,
    float* h_pass1_inout,
    int32_t n_elems,
    float alpha,
    void* stream
) {
    if (n_elems <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice s0, s1;
    if (!rt.resolve(h_pass0, &s0) || !rt.resolve(h_pass1_inout, &s1)) {
        return set_error(-1, "qwen4_loop_exit_blend_f32: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "qwen4_loop_exit_blend_kernel",
        MTLSizeMake(static_cast<NSUInteger>((n_elems + 255) / 256), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, s0),
            MetalArg::buffer(1, s1),
            MetalArg::value(2, n_elems),
            MetalArg::value(3, alpha),
        }
    );
}

int32_t barbatos_qwen4_loop_adaptive_blend_f32(
    const float* h_pass0,
    float* h_pass1_inout,
    float* out_drift,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float alpha_base,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice s0, s1, sd;
    if (!rt.resolve(h_pass0, &s0) || !rt.resolve(h_pass1_inout, &s1) || !rt.resolve_or_dummy(out_drift, &sd)) {
        return set_error(-1, "qwen4_loop_adaptive_blend_f32: untracked pointer");
    }
    uint32_t has_drift = out_drift ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "qwen4_loop_adaptive_blend_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(hc_count), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, s0),
            MetalArg::buffer(1, s1),
            MetalArg::buffer(2, sd),
            MetalArg::value(3, h_dim),
            MetalArg::value(4, alpha_base),
            MetalArg::value(5, has_drift),
        }
    );
}

int32_t barbatos_qwen4_loop_v4_entry_prep_f32(
    const float* anchor,
    const float* s_prev,
    const float* norm_a_w1p,
    const float* norm_s_w1p,
    float* cat_out,
    float* s_hat_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    int32_t s_hat_rms_match,
    float eps,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sa, ss, swa, sws, sc, sh;
    if (!rt.resolve(anchor, &sa) || !rt.resolve(s_prev, &ss) || !rt.resolve(norm_a_w1p, &swa) ||
        !rt.resolve(norm_s_w1p, &sws) || !rt.resolve(cat_out, &sc) || !rt.resolve(s_hat_out, &sh)) {
        return set_error(-1, "qwen4_loop_v4_entry_prep_f32: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "qwen4_loop_v4_entry_prep_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(hc_count), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sa),
            MetalArg::buffer(1, ss),
            MetalArg::buffer(2, swa),
            MetalArg::buffer(3, sws),
            MetalArg::buffer(4, sc),
            MetalArg::buffer(5, sh),
            MetalArg::value(6, h_dim),
            MetalArg::value(7, hc_count),
            MetalArg::value(8, s_hat_rms_match),
            MetalArg::value(9, eps),
        }
    );
}

int32_t barbatos_qwen4_loop_v4_entry_finish_f32(
    const float* anchor,
    const float* s_hat,
    const float* delta,
    const float* gs_tanh,
    const float* gm_eff,
    float* h_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    int32_t delta_rms_match,
    float eps,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sa, ss, sd, sgs, sgm, so;
    if (!rt.resolve(anchor, &sa) || !rt.resolve(s_hat, &ss) || !rt.resolve(delta, &sd) ||
        !rt.resolve(gs_tanh, &sgs) || !rt.resolve(gm_eff, &sgm) || !rt.resolve(h_out, &so)) {
        return set_error(-1, "qwen4_loop_v4_entry_finish_f32: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "qwen4_loop_v4_entry_finish_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(hc_count), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sa),
            MetalArg::buffer(1, ss),
            MetalArg::buffer(2, sd),
            MetalArg::buffer(3, sgs),
            MetalArg::buffer(4, sgm),
            MetalArg::buffer(5, so),
            MetalArg::value(6, h_dim),
            MetalArg::value(7, hc_count),
            MetalArg::value(8, delta_rms_match),
            MetalArg::value(9, eps),
        }
    );
}

int32_t barbatos_qwen4_loop_v4_mixer_finish_f32(
    float* h_inout,
    const float* delta,
    const float* one_plus_dk_eff,
    const float* gamma_eff,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    int32_t delta_rms_match,
    float eps,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sh, sd, sdk, sgm;
    if (!rt.resolve(h_inout, &sh) || !rt.resolve(delta, &sd) ||
        !rt.resolve(one_plus_dk_eff, &sdk) || !rt.resolve(gamma_eff, &sgm)) {
        return set_error(-1, "qwen4_loop_v4_mixer_finish_f32: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "qwen4_loop_v4_mixer_finish_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(hc_count), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sh),
            MetalArg::buffer(1, sd),
            MetalArg::buffer(2, sdk),
            MetalArg::buffer(3, sgm),
            MetalArg::value(4, h_dim),
            MetalArg::value(5, hc_count),
            MetalArg::value(6, delta_rms_match),
            MetalArg::value(7, eps),
        }
    );
}

int32_t barbatos_qwen4_loop_v4_loop_cd_f32(
    float* h_inout,
    const float* h_ref,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    int32_t per_stream,
    float omega,
    float eps,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sh, sr;
    if (!rt.resolve(h_inout, &sh) || !rt.resolve(h_ref, &sr)) {
        return set_error(-1, "qwen4_loop_v4_loop_cd_f32: untracked pointer");
    }
    int32_t blocks = per_stream ? (rows * hc_count) : rows;
    int32_t span_dim = per_stream ? h_dim : (hc_count * h_dim);
    return dispatch_kernel(
        stream,
        "qwen4_loop_v4_loop_cd_kernel",
        MTLSizeMake(static_cast<NSUInteger>(blocks), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sh),
            MetalArg::buffer(1, sr),
            MetalArg::value(2, span_dim),
            MetalArg::value(3, omega),
            MetalArg::value(4, eps),
        }
    );
}

int32_t barbatos_qwen4_ple_gate_f32(
    const float* key_normed,
    const float* query_normed,
    const float* value,
    float* gated_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sk, sq, sv, so;
    if (!rt.resolve(key_normed, &sk) || !rt.resolve(query_normed, &sq) ||
        !rt.resolve(value, &sv) || !rt.resolve(gated_out, &so)) {
        return set_error(-1, "qwen4_ple_gate_f32: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "qwen4_ple_gate_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(hc_count), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sk),
            MetalArg::buffer(1, sq),
            MetalArg::buffer(2, sv),
            MetalArg::buffer(3, so),
            MetalArg::value(4, h_dim),
            MetalArg::value(5, hc_count),
        }
    );
}

int32_t barbatos_qwen4_ple_dilated_conv_add_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    float* hist,
    int32_t rows,
    int32_t C,
    void* stream
) {
    return barbatos_qwen4_ple_dilated_conv_add_snap_f32(
        h_inout, gated_raw, gated_normed, conv_w_f16, hist, nullptr, rows, C, stream
    );
}

int32_t barbatos_qwen4_ple_dilated_conv_add_snap_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    float* hist,
    float* hist_snaps,
    int32_t rows,
    int32_t C,
    void* stream
) {
    if (rows <= 0 || C <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sh, sgr, sgn, sw, shist, ssnap;
    if (!rt.resolve(h_inout, &sh) || !rt.resolve(gated_raw, &sgr) || !rt.resolve(gated_normed, &sgn) ||
        !rt.resolve(conv_w_f16, &sw) || !rt.resolve(hist, &shist) || !rt.resolve_or_dummy(hist_snaps, &ssnap)) {
        return set_error(-1, "qwen4_ple_dilated_conv_add_snap_f32: untracked pointer");
    }
    uint32_t has_snaps = hist_snaps ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "qwen4_ple_dilated_conv_add_kernel",
        MTLSizeMake(static_cast<NSUInteger>((C + 255) / 256), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sh),
            MetalArg::buffer(1, sgr),
            MetalArg::buffer(2, sgn),
            MetalArg::buffer(3, sw),
            MetalArg::buffer(4, shist),
            MetalArg::buffer(5, ssnap),
            MetalArg::value(6, rows),
            MetalArg::value(7, C),
            MetalArg::value(8, has_snaps),
        }
    );
}

} // extern "C"
