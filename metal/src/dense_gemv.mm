#include "barbatos_metal_internal.h"

using namespace barbatos_metal;

extern "C" {

int32_t barbatos_embed_bf16_f32(
    const uint16_t* embed_bf16,
    const int32_t* token_ids,
    float* out_f32,
    int32_t rows,
    int32_t n_embd,
    void* stream
) {
    if (rows <= 0 || n_embd <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice se, st, so;
    if (!rt.resolve(embed_bf16, &se) || !rt.resolve(token_ids, &st) || !rt.resolve(out_f32, &so)) {
        return set_error(-1, "embed_bf16_f32: untracked pointer");
    }
    uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(n_embd);
    uint64_t groups = (total + 255) / 256;
    return dispatch_kernel(
        stream,
        "embed_bf16_f32_kernel",
        MTLSizeMake(static_cast<NSUInteger>(groups), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, se),
            MetalArg::buffer(1, st),
            MetalArg::buffer(2, so),
            MetalArg::value(3, rows),
            MetalArg::value(4, n_embd),
        }
    );
}

int32_t barbatos_embed_rmsnorm_bf16(
    const uint16_t* embed_bf16,
    const float* norm_w,
    const int32_t* token_ids,
    float* out_f32,
    int32_t rows,
    int32_t n_embd,
    float eps,
    void* stream
) {
    if (rows <= 0 || n_embd <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice se, sw, st, so;
    if (!rt.resolve(embed_bf16, &se) || !rt.resolve(norm_w, &sw) ||
        !rt.resolve(token_ids, &st) || !rt.resolve(out_f32, &so)) {
        return set_error(-1, "embed_rmsnorm_bf16: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "embed_rmsnorm_bf16_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, se),
            MetalArg::buffer(1, sw),
            MetalArg::buffer(2, st),
            MetalArg::buffer(3, so),
            MetalArg::value(4, n_embd),
            MetalArg::value(5, eps),
        }
    );
}

int32_t barbatos_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
) {
    if (rows <= 0 || dim <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sx, sw, so;
    if (!rt.resolve(x, &sx) || !rt.resolve_or_dummy(w, &sw) || !rt.resolve(out, &so)) {
        return set_error(-1, "rmsnorm_f32: untracked pointer");
    }
    uint32_t has_w = w ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "rmsnorm_f32_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sx),
            MetalArg::buffer(1, sw),
            MetalArg::buffer(2, so),
            MetalArg::value(3, dim),
            MetalArg::value(4, eps),
            MetalArg::value(5, has_w),
        }
    );
}

int32_t barbatos_rmsnorm_multi_f32(
    const float* x_base,
    const float* w0,
    const float* w1,
    const float* w2,
    float* out_base,
    void* q8_1_out_base,
    int32_t n_slots,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
) {
    if (n_slots <= 0 || rows <= 0 || dim <= 0) return 0;
    if (!out_base && !q8_1_out_base) return 0;
    if (q8_1_out_base && (dim & 31) != 0) {
        return set_error(-1, "rmsnorm_multi_f32: dim %d not multiple of 32 for Q8_1", dim);
    }
    auto& rt = MetalRuntime::instance();
    const float* ws[3] = {w0, w1, w2};
    size_t slot_elems = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    size_t q8_slot_bytes = static_cast<size_t>(rows) * static_cast<size_t>(dim / 32) * 48;
    uint32_t has_f32 = out_base ? 1u : 0u;
    uint32_t has_q8 = q8_1_out_base ? 1u : 0u;
    for (int32_t s = 0; s < n_slots && s < 3; ++s) {
        const float* xs = x_base + static_cast<size_t>(s) * slot_elems;
        float* os = out_base ? (out_base + static_cast<size_t>(s) * slot_elems) : nullptr;
        void* qs = q8_1_out_base ? (static_cast<uint8_t*>(q8_1_out_base) + static_cast<size_t>(s) * q8_slot_bytes) : nullptr;
        BufferSlice sx, sw, so, sq;
        if (!rt.resolve(xs, &sx) || !rt.resolve_or_dummy(ws[s], &sw) ||
            !rt.resolve_or_dummy(os, &so) || !rt.resolve_or_dummy(qs, &sq)) {
            return set_error(-1, "rmsnorm_multi_f32: untracked pointer");
        }
        uint32_t has_w = ws[s] ? 1u : 0u;
        int32_t rc = dispatch_kernel(
            stream,
            "rmsnorm_q8_fused_kernel",
            MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
            MTLSizeMake(256, 1, 1),
            {
                MetalArg::buffer(0, sx),
                MetalArg::buffer(1, sw),
                MetalArg::buffer(2, so),
                MetalArg::buffer(3, sq),
                MetalArg::value(4, dim),
                MetalArg::value(5, eps),
                MetalArg::value(6, has_w),
                MetalArg::value(7, has_f32),
                MetalArg::value(8, has_q8),
            }
        );
        if (rc != 0) return rc;
    }
    return 0;
}

int32_t barbatos_quantize_q8_1_f32(
    const float* x_f32,
    void* x_q8_1,
    int32_t rows,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || in_dim <= 0) return 0;
    if ((in_dim & 31) != 0) return set_error(-1, "quantize_q8_1_f32: in_dim %d not multiple of 32", in_dim);
    auto& rt = MetalRuntime::instance();
    BufferSlice sx, sq;
    if (!rt.resolve(x_f32, &sx) || !rt.resolve(x_q8_1, &sq)) {
        return set_error(-1, "quantize_q8_1_f32: untracked pointer");
    }
    int32_t n_blocks = in_dim >> 5;
    NSUInteger gx = static_cast<NSUInteger>((n_blocks + 7) / 8);
    return dispatch_kernel(
        stream,
        "quantize_q8_1_f32_kernel",
        MTLSizeMake(gx, static_cast<NSUInteger>(rows), 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sx),
            MetalArg::buffer(1, sq),
            MetalArg::value(2, in_dim),
        }
    );
}

int32_t barbatos_q8_0_soa_gemm_preq_f32(
    const void* w_q8_soa,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0) return 0;
    if ((in_dim & 31) != 0) return set_error(-1, "q8_0_soa_gemm_preq_f32: in_dim %d not multiple of 32", in_dim);
    auto& rt = MetalRuntime::instance();
    BufferSlice sw, sx, so;
    if (!rt.resolve(w_q8_soa, &sw) || !rt.resolve(x_q8_1, &sx) || !rt.resolve(out_f32, &so)) {
        return set_error(-1, "q8_0_soa_gemm_preq_f32: untracked pointer");
    }
    if (rows == 1) {
        NSUInteger gx = static_cast<NSUInteger>((out_dim + 15) / 16);
        return dispatch_kernel(
            stream,
            "q8_0_soa_gemv_1row_kernel",
            MTLSizeMake(gx, 1, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sw),
                MetalArg::buffer(1, sx),
                MetalArg::buffer(2, so),
                MetalArg::value(3, out_dim),
                MetalArg::value(4, in_dim),
            }
        );
    }
    if (rows >= 16) {
        NSUInteger gx = static_cast<NSUInteger>((out_dim + 63) / 64);
        NSUInteger gy = static_cast<NSUInteger>((rows + 63) / 64);
        return dispatch_kernel(
            stream,
            "q8_0_soa_gemm_preq_mma64_kernel",
            MTLSizeMake(gx, gy, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sw),
                MetalArg::buffer(1, sx),
                MetalArg::buffer(2, so),
                MetalArg::value(3, rows),
                MetalArg::value(4, out_dim),
                MetalArg::value(5, in_dim),
            }
        );
    }
    if (rows >= 2 && rows < 16) {
        bool wide = (out_dim >= 16384);
        NSUInteger gx = static_cast<NSUInteger>(wide ? ((out_dim + 63) / 64) : ((out_dim + 31) / 32));
        NSUInteger gy = static_cast<NSUInteger>((rows + 7) / 8);
        return dispatch_kernel(
            stream,
            wide ? "q8_0_soa_gemm_preq_8row64_kernel" : "q8_0_soa_gemm_preq_8row_kernel",
            MTLSizeMake(gx, gy, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sw),
                MetalArg::buffer(1, sx),
                MetalArg::buffer(2, so),
                MetalArg::value(3, rows),
                MetalArg::value(4, out_dim),
                MetalArg::value(5, in_dim),
            }
        );
    }
    NSUInteger gx = static_cast<NSUInteger>((out_dim + 3) / 4);
    NSUInteger gy = static_cast<NSUInteger>((rows + 3) / 4);
    return dispatch_kernel(
        stream,
        "q8_0_soa_gemm_preq_f32_kernel",
        MTLSizeMake(gx, gy, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sw),
            MetalArg::buffer(1, sx),
            MetalArg::buffer(2, so),
            MetalArg::value(3, rows),
            MetalArg::value(4, out_dim),
            MetalArg::value(5, in_dim),
        }
    );
}

struct Q6GemmDescHost {
    int32_t d[6];
    int32_t tile_off[7];
    int32_t rows;
    int32_t in_dim;
};

int32_t barbatos_q8_0_soa_gemm_q6_preq_f32(
    const void* w0, float* out0, int32_t d0,
    const void* w1, float* out1, int32_t d1,
    const void* w2, float* out2, int32_t d2,
    const void* w3, float* out3, int32_t d3,
    const void* w4, float* out4, int32_t d4,
    const void* w5, float* out5, int32_t d5,
    const void* x_q8_1,
    int32_t rows,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || in_dim <= 0) return 0;
    if ((in_dim & 31) != 0) return set_error(-1, "q8_0_soa_gemm_q6_preq_f32: in_dim %d not multiple of 32", in_dim);
    const void* ws[6] = {w0, w1, w2, w3, w4, w5};
    float* outs[6] = {out0, out1, out2, out3, out4, out5};
    int32_t ds[6] = {d0, d1, d2, d3, d4, d5};

    // Fused single-dispatch path for ALL rows (rows==1, rows=2..15, and rows>=16)!
    if (rows >= 1) {
        auto& rt = MetalRuntime::instance();
        BufferSlice sw[6], so[6], sx;
        if (!rt.resolve(x_q8_1, &sx)) {
            return set_error(-1, "q8_0_soa_gemm_q6_preq_f32: untracked x pointer");
        }
        int32_t tile_n = (rows == 1) ? 16 : 64;
        Q6GemmDescHost desc{};
        desc.rows = rows;
        desc.in_dim = in_dim;
        desc.tile_off[0] = 0;
        for (int i = 0; i < 6; ++i) {
            if (ds[i] > 0 && ws[i] && outs[i]) {
                if (!rt.resolve(ws[i], &sw[i]) || !rt.resolve(outs[i], &so[i])) {
                    return set_error(-1, "q8_0_soa_gemm_q6_preq_f32: untracked pointer %d", i);
                }
                desc.d[i] = ds[i];
                desc.tile_off[i + 1] = desc.tile_off[i] + (ds[i] + tile_n - 1) / tile_n;
            } else {
                rt.resolve_or_dummy(nullptr, &sw[i]);
                rt.resolve_or_dummy(nullptr, &so[i]);
                desc.d[i] = 0;
                desc.tile_off[i + 1] = desc.tile_off[i];
            }
        }
        int32_t total_tiles = desc.tile_off[6];
        if (total_tiles <= 0) return 0;
        const char* kname = (rows == 1) ? "q8_0_soa_gemm_q6_preq_1row_kernel"
                          : ((rows >= 16) ? "q8_0_soa_gemm_q6_preq_mma64_kernel"
                                          : "q8_0_soa_gemm_q6_preq_8row_kernel");
        NSUInteger gy = (rows == 1) ? 1 : static_cast<NSUInteger>((rows >= 16) ? ((rows + 63) / 64) : ((rows + 7) / 8));
        return dispatch_kernel(
            stream,
            kname,
            MTLSizeMake(static_cast<NSUInteger>(total_tiles), gy, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sw[0]),
                MetalArg::buffer(1, sw[1]),
                MetalArg::buffer(2, sw[2]),
                MetalArg::buffer(3, sw[3]),
                MetalArg::buffer(4, sw[4]),
                MetalArg::buffer(5, sw[5]),
                MetalArg::buffer(6, so[0]),
                MetalArg::buffer(7, so[1]),
                MetalArg::buffer(8, so[2]),
                MetalArg::buffer(9, so[3]),
                MetalArg::buffer(10, so[4]),
                MetalArg::buffer(11, so[5]),
                MetalArg::buffer(12, sx),
                MetalArg::value(13, desc),
            }
        );
    }

    for (int i = 0; i < 6; ++i) {
        if (ds[i] > 0 && ws[i] && outs[i]) {
            int32_t rc = barbatos_q8_0_soa_gemm_preq_f32(ws[i], x_q8_1, outs[i], rows, ds[i], in_dim, stream);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

int32_t barbatos_q8_0_soa_swiglu_preq_f32(
    const void* w_gate_soa,
    const void* w_up_soa,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t n_ff,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || n_ff <= 0 || in_dim <= 0) return 0;
    if ((in_dim & 31) != 0) return set_error(-1, "q8_0_soa_swiglu_preq_f32: in_dim not multiple of 32");
    auto& rt = MetalRuntime::instance();
    BufferSlice sg, su, sx, so;
    if (!rt.resolve(w_gate_soa, &sg) || !rt.resolve(w_up_soa, &su) ||
        !rt.resolve(x_q8_1, &sx) || !rt.resolve(out_f32, &so)) {
        return set_error(-1, "q8_0_soa_swiglu_preq_f32: untracked pointer");
    }
    NSUInteger gx = static_cast<NSUInteger>((n_ff + 3) / 4);
    NSUInteger gy = static_cast<NSUInteger>((rows + 7) / 8);
    return dispatch_kernel(
        stream,
        "q8_0_soa_swiglu_preq_f32_kernel",
        MTLSizeMake(gx, gy, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sg),
            MetalArg::buffer(1, su),
            MetalArg::buffer(2, sx),
            MetalArg::buffer(3, so),
            MetalArg::value(4, rows),
            MetalArg::value(5, n_ff),
            MetalArg::value(6, in_dim),
        }
    );
}

int32_t barbatos_q8_0_gemm_f32(
    const void* w_q8_0,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0) return 0;
    if ((in_dim & 31) != 0) return set_error(-1, "q8_0_gemm_f32: in_dim not multiple of 32");
    auto& rt = MetalRuntime::instance();
    BufferSlice sw, sx, so;
    if (!rt.resolve(w_q8_0, &sw) || !rt.resolve(x_f32, &sx) || !rt.resolve(out_f32, &so)) {
        return set_error(-1, "q8_0_gemm_f32: untracked pointer");
    }
    NSUInteger gx = static_cast<NSUInteger>((out_dim + 3) / 4);
    return dispatch_kernel(
        stream,
        "q8_0_aos_gemm_f32_kernel",
        MTLSizeMake(gx, static_cast<NSUInteger>(rows), 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sw),
            MetalArg::buffer(1, sx),
            MetalArg::buffer(2, so),
            MetalArg::value(3, rows),
            MetalArg::value(4, out_dim),
            MetalArg::value(5, in_dim),
        }
    );
}

int32_t barbatos_q8_0_gemm_preq_f32(
    const void* w_q8_0,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0) return 0;
    if ((in_dim & 31) != 0) return set_error(-1, "q8_0_gemm_preq_f32: in_dim not multiple of 32");
    auto& rt = MetalRuntime::instance();
    BufferSlice sw, sx, so;
    if (!rt.resolve(w_q8_0, &sw) || !rt.resolve(x_q8_1, &sx) || !rt.resolve(out_f32, &so)) {
        return set_error(-1, "q8_0_gemm_preq_f32: untracked pointer");
    }
    NSUInteger gx = static_cast<NSUInteger>((out_dim + 3) / 4);
    return dispatch_kernel(
        stream,
        "q8_0_aos_gemm_preq_f32_kernel",
        MTLSizeMake(gx, static_cast<NSUInteger>(rows), 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sw),
            MetalArg::buffer(1, sx),
            MetalArg::buffer(2, so),
            MetalArg::value(3, rows),
            MetalArg::value(4, out_dim),
            MetalArg::value(5, in_dim),
        }
    );
}

int32_t barbatos_q8_0_gemm_q4_preq_f32(
    const void* w0, float* out0, int32_t d0,
    const void* w1, float* out1, int32_t d1,
    const void* w2, float* out2, int32_t d2,
    const void* w3, float* out3, int32_t d3,
    const void* x_q8_1,
    int32_t rows,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || in_dim <= 0) return 0;
    const void* ws[4] = {w0, w1, w2, w3};
    float* outs[4] = {out0, out1, out2, out3};
    int32_t ds[4] = {d0, d1, d2, d3};
    for (int i = 0; i < 4; ++i) {
        if (ds[i] > 0 && ws[i] && outs[i]) {
            int32_t rc = barbatos_q8_0_gemm_preq_f32(ws[i], x_q8_1, outs[i], rows, ds[i], in_dim, stream);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

int32_t barbatos_bf16_gemm_f32(
    const uint16_t* w_bf16,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sw, sx, so;
    if (!rt.resolve(w_bf16, &sw) || !rt.resolve(x_f32, &sx) || !rt.resolve(out_f32, &so)) {
        return set_error(-1, "bf16_gemm_f32: untracked pointer");
    }
    if (rows >= 16) {
        NSUInteger gx = static_cast<NSUInteger>((out_dim + 63) / 64);
        NSUInteger gy = static_cast<NSUInteger>((rows + 63) / 64);
        return dispatch_kernel(
            stream,
            "bf16_gemm_f32_mma64_kernel",
            MTLSizeMake(gx, gy, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sw),
                MetalArg::buffer(1, sx),
                MetalArg::buffer(2, so),
                MetalArg::value(3, rows),
                MetalArg::value(4, out_dim),
                MetalArg::value(5, in_dim),
            }
        );
    }
    if (rows >= 5 && rows < 16 && out_dim >= 1024) {
        NSUInteger gx = static_cast<NSUInteger>((out_dim + 63) / 64);
        NSUInteger gy = static_cast<NSUInteger>((rows + 7) / 8);
        return dispatch_kernel(
            stream,
            "bf16_gemm_f32_8row_kernel",
            MTLSizeMake(gx, gy, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sw),
                MetalArg::buffer(1, sx),
                MetalArg::buffer(2, so),
                MetalArg::value(3, rows),
                MetalArg::value(4, out_dim),
                MetalArg::value(5, in_dim),
            }
        );
    }
    if (rows == 1 && (in_dim & 3) == 0 && out_dim >= 16) {
        NSUInteger gx = static_cast<NSUInteger>((out_dim + 15) / 16);
        return dispatch_kernel(
            stream,
            "bf16_gemv_1row_kernel",
            MTLSizeMake(gx, 1, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sw),
                MetalArg::buffer(1, sx),
                MetalArg::buffer(2, so),
                MetalArg::value(3, out_dim),
                MetalArg::value(4, in_dim),
            }
        );
    }
    NSUInteger gx = static_cast<NSUInteger>((out_dim + 3) / 4);
    NSUInteger gy = static_cast<NSUInteger>((rows + 3) / 4);
    return dispatch_kernel(
        stream,
        "bf16_gemm_f32_kernel",
        MTLSizeMake(gx, gy, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sw),
            MetalArg::buffer(1, sx),
            MetalArg::buffer(2, so),
            MetalArg::value(3, rows),
            MetalArg::value(4, out_dim),
            MetalArg::value(5, in_dim),
        }
    );
}

int32_t barbatos_f32_gemm_f32(
    const float* w_f32,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sw, sx, so;
    if (!rt.resolve(w_f32, &sw) || !rt.resolve(x_f32, &sx) || !rt.resolve(out_f32, &so)) {
        return set_error(-1, "f32_gemm_f32: untracked pointer");
    }
    if (rows >= 16) {
        NSUInteger gx = static_cast<NSUInteger>((out_dim + 63) / 64);
        NSUInteger gy = static_cast<NSUInteger>((rows + 63) / 64);
        return dispatch_kernel(
            stream,
            "f32_gemm_f32_mma64_kernel",
            MTLSizeMake(gx, gy, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sw),
                MetalArg::buffer(1, sx),
                MetalArg::buffer(2, so),
                MetalArg::value(3, rows),
                MetalArg::value(4, out_dim),
                MetalArg::value(5, in_dim),
            }
        );
    }
    NSUInteger gx = static_cast<NSUInteger>((out_dim + 3) / 4);
    NSUInteger gy = static_cast<NSUInteger>((rows + 3) / 4);
    return dispatch_kernel(
        stream,
        "f32_gemm_f32_kernel",
        MTLSizeMake(gx, gy, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sw),
            MetalArg::buffer(1, sx),
            MetalArg::buffer(2, so),
            MetalArg::value(3, rows),
            MetalArg::value(4, out_dim),
            MetalArg::value(5, in_dim),
        }
    );
}

int32_t barbatos_q8_0_soa_shexp_fused_1row_f32(
    const void* w_gate_soa,
    const void* w_up_soa,
    const void* w_down_soa,
    const uint16_t* w_gate_inp_bf16,
    const float* x_f32,
    float* shexp_h_buf,
    float* shexp_sig_buf,
    float* branch_out_inout,
    int32_t out_dim,
    int32_t n_ff,
    int32_t in_dim,
    void* stream
) {
    if (in_dim <= 0 || n_ff <= 0 || out_dim <= 0 || (in_dim & 31) != 0 || (n_ff & 31) != 0) {
        return set_error(-1, "q8_0_soa_shexp_fused_1row_f32: invalid dimensions");
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice sg, su, sd, sgi, sx, sh, ssig, so;
    if (!rt.resolve(w_gate_soa, &sg) || !rt.resolve(w_up_soa, &su) || !rt.resolve(w_down_soa, &sd) ||
        !rt.resolve(w_gate_inp_bf16, &sgi) || !rt.resolve(x_f32, &sx) ||
        !rt.resolve(shexp_h_buf, &sh) || !rt.resolve(shexp_sig_buf, &ssig) ||
        !rt.resolve(branch_out_inout, &so)) {
        return set_error(-1, "q8_0_soa_shexp_fused_1row_f32: untracked pointer");
    }
    NSUInteger g1 = static_cast<NSUInteger>(((n_ff + 7) / 8) + 1);
    int32_t rc = dispatch_kernel(
        stream,
        "q8_0_soa_shexp_stage1_1row_kernel",
        MTLSizeMake(g1, 1, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sg),
            MetalArg::buffer(1, su),
            MetalArg::buffer(2, sgi),
            MetalArg::buffer(3, sx),
            MetalArg::buffer(4, sh),
            MetalArg::buffer(5, ssig),
            MetalArg::value(6, n_ff),
            MetalArg::value(7, in_dim),
        }
    );
    if (rc != 0) return rc;
    NSUInteger g2 = static_cast<NSUInteger>((out_dim + 15) / 16);
    return dispatch_kernel(
        stream,
        "q8_0_soa_shexp_stage2_1row_kernel",
        MTLSizeMake(g2, 1, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sd),
            MetalArg::buffer(1, sh),
            MetalArg::buffer(2, ssig),
            MetalArg::buffer(3, so),
            MetalArg::value(4, out_dim),
            MetalArg::value(5, n_ff),
        }
    );
}

int32_t barbatos_q8_0_soa_shexp_fused_multi_f32(
    const void* w_gate_soa,
    const void* w_up_soa,
    const void* w_down_soa,
    const uint16_t* w_gate_inp_bf16,
    const void* x_q8_1,
    const float* x_f32,
    void* shexp_h_q8_buf,
    float* shexp_sig_buf,
    float* branch_out_inout,
    int32_t rows,
    int32_t out_dim,
    int32_t n_ff,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0) return 0;
    if (in_dim <= 0 || n_ff <= 0 || out_dim <= 0 || (in_dim & 31) != 0 || (n_ff & 31) != 0) {
        return set_error(-1, "q8_0_soa_shexp_fused_multi_f32: invalid dimensions");
    }
    auto& rt = MetalRuntime::instance();
    BufferSlice sg, su, sd, sgi, sxq, sxf, sh, ssig, so;
    if (!rt.resolve(w_gate_soa, &sg) || !rt.resolve(w_up_soa, &su) || !rt.resolve(w_down_soa, &sd) ||
        !rt.resolve(w_gate_inp_bf16, &sgi) || !rt.resolve(x_q8_1, &sxq) || !rt.resolve(x_f32, &sxf) ||
        !rt.resolve(shexp_h_q8_buf, &sh) || !rt.resolve(shexp_sig_buf, &ssig) ||
        !rt.resolve(branch_out_inout, &so)) {
        return set_error(-1, "q8_0_soa_shexp_fused_multi_f32: untracked pointer");
    }
    if (rows >= 2) {
        NSUInteger gy = static_cast<NSUInteger>((rows + 7) / 8);
        NSUInteger g1 = static_cast<NSUInteger>((n_ff >> 5) + 1);
        int32_t rc = dispatch_kernel(
            stream,
            "q8_0_soa_shexp_stage1_8row_kernel",
            MTLSizeMake(g1, gy, 1),
            MTLSizeMake(256, 1, 1),
            {
                MetalArg::buffer(0, sg),
                MetalArg::buffer(1, su),
                MetalArg::buffer(2, sgi),
                MetalArg::buffer(3, sxq),
                MetalArg::buffer(4, sxf),
                MetalArg::buffer(5, sh),
                MetalArg::buffer(6, ssig),
                MetalArg::value(7, rows),
                MetalArg::value(8, n_ff),
                MetalArg::value(9, in_dim),
            }
        );
        if (rc != 0) return rc;
        NSUInteger g2 = static_cast<NSUInteger>((out_dim + 31) / 32);
        return dispatch_kernel(
            stream,
            "q8_0_soa_shexp_stage2_8row_kernel",
            MTLSizeMake(g2, gy, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sd),
                MetalArg::buffer(1, sh),
                MetalArg::buffer(2, ssig),
                MetalArg::buffer(3, so),
                MetalArg::value(4, rows),
                MetalArg::value(5, out_dim),
                MetalArg::value(6, n_ff),
            }
        );
    }
    NSUInteger g1 = static_cast<NSUInteger>((n_ff >> 5) + 1);
    int32_t rc = dispatch_kernel(
        stream,
        "q8_0_soa_shexp_stage1_multi_kernel",
        MTLSizeMake(g1, static_cast<NSUInteger>(rows), 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sg),
            MetalArg::buffer(1, su),
            MetalArg::buffer(2, sgi),
            MetalArg::buffer(3, sxq),
            MetalArg::buffer(4, sxf),
            MetalArg::buffer(5, sh),
            MetalArg::buffer(6, ssig),
            MetalArg::value(7, rows),
            MetalArg::value(8, n_ff),
            MetalArg::value(9, in_dim),
        }
    );
    if (rc != 0) return rc;
    NSUInteger g2 = static_cast<NSUInteger>((out_dim + 3) / 4);
    return dispatch_kernel(
        stream,
        "q8_0_soa_shexp_stage2_multi_kernel",
        MTLSizeMake(g2, static_cast<NSUInteger>(rows), 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sd),
            MetalArg::buffer(1, sh),
            MetalArg::buffer(2, ssig),
            MetalArg::buffer(3, so),
            MetalArg::value(4, rows),
            MetalArg::value(5, out_dim),
            MetalArg::value(6, n_ff),
        }
    );
}

int32_t barbatos_shared_expert_gate_add_f32(
    float* out_inout,
    const float* shexp_out,
    const float* gate_scalar,
    int32_t rows,
    int32_t dim,
    void* stream
) {
    if (rows <= 0 || dim <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice so, ss, sg;
    if (!rt.resolve(out_inout, &so) || !rt.resolve(shexp_out, &ss) || !rt.resolve(gate_scalar, &sg)) {
        return set_error(-1, "shared_expert_gate_add_f32: untracked pointer");
    }
    NSUInteger gy = static_cast<NSUInteger>((dim + 255) / 256);
    return dispatch_kernel(
        stream,
        "shared_expert_gate_add_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), gy, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, so),
            MetalArg::buffer(1, ss),
            MetalArg::buffer(2, sg),
            MetalArg::value(3, rows),
            MetalArg::value(4, dim),
        }
    );
}

int32_t barbatos_silu_mul_f32(
    const float* gate,
    const float* up,
    float* out,
    int32_t n,
    void* stream
) {
    if (n <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sg, su, so;
    if (!rt.resolve(gate, &sg) || !rt.resolve(up, &su) || !rt.resolve(out, &so)) {
        return set_error(-1, "silu_mul_f32: untracked pointer");
    }
    NSUInteger gx = static_cast<NSUInteger>((n + 255) / 256);
    return dispatch_kernel(
        stream,
        "silu_mul_f32_kernel",
        MTLSizeMake(gx, 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sg),
            MetalArg::buffer(1, su),
            MetalArg::buffer(2, so),
            MetalArg::value(3, n),
        }
    );
}

int32_t barbatos_topk_logits_f32(
    const float* logits,
    int32_t* out_ids,
    float* out_probs,
    float* out_entropy,
    float* out_margin,
    int32_t rows,
    int32_t vocab,
    int32_t k,
    void* stream
) {
    if (rows <= 0 || vocab <= 0 || k <= 0) return 0;
    if (k > 64) k = 64;
    auto& rt = MetalRuntime::instance();
    BufferSlice sl, si, sp, se, sm;
    if (!rt.resolve(logits, &sl) || !rt.resolve(out_ids, &si) || !rt.resolve(out_probs, &sp) ||
        !rt.resolve(out_entropy, &se) || !rt.resolve(out_margin, &sm)) {
        return set_error(-1, "topk_logits_f32: untracked pointer");
    }
    if (vocab >= 8192 && vocab <= 262144 && k <= 64) {
        size_t stats_bytes = ((static_cast<size_t>(rows) * 64 * 3 * sizeof(float) + 255) & ~size_t(255));
        size_t vals_bytes = ((static_cast<size_t>(rows) * 64 * static_cast<size_t>(k) * sizeof(float) + 255) & ~size_t(255));
        size_t ids_bytes = ((static_cast<size_t>(rows) * 64 * static_cast<size_t>(k) * sizeof(int32_t) + 255) & ~size_t(255));
        id<MTLBuffer> ws_buf = rt.ensure_moe_workspace(stats_bytes + vals_bytes + ids_bytes);
        if (ws_buf == nil) return -1;
        BufferSlice s_stats{ws_buf, 0, 0, stats_bytes};
        BufferSlice s_vals{ws_buf, static_cast<NSUInteger>(stats_bytes), 0, vals_bytes};
        BufferSlice s_ids{ws_buf, static_cast<NSUInteger>(stats_bytes + vals_bytes), 0, ids_bytes};
        int32_t rc = dispatch_kernel(
            stream,
            "topk_logits_part_kernel",
            MTLSizeMake(64, static_cast<NSUInteger>(rows), 1),
            MTLSizeMake(256, 1, 1),
            {
                MetalArg::buffer(0, sl),
                MetalArg::buffer(1, s_stats),
                MetalArg::buffer(2, s_vals),
                MetalArg::buffer(3, s_ids),
                MetalArg::value(4, vocab),
                MetalArg::value(5, k),
            }
        );
        if (rc != 0) return rc;
        return dispatch_kernel(
            stream,
            "topk_logits_merge_kernel",
            MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
            MTLSizeMake(256, 1, 1),
            {
                MetalArg::buffer(0, s_stats),
                MetalArg::buffer(1, s_vals),
                MetalArg::buffer(2, s_ids),
                MetalArg::buffer(3, si),
                MetalArg::buffer(4, sp),
                MetalArg::buffer(5, se),
                MetalArg::buffer(6, sm),
                MetalArg::value(7, vocab),
                MetalArg::value(8, k),
            }
        );
    }
    return dispatch_kernel(
        stream,
        "topk_logits_f32_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sl),
            MetalArg::buffer(1, si),
            MetalArg::buffer(2, sp),
            MetalArg::buffer(3, se),
            MetalArg::buffer(4, sm),
            MetalArg::value(5, vocab),
            MetalArg::value(6, k),
        }
    );
}

int32_t barbatos_platos_key_inject_f32(
    float* h_inout,
    const float* peer_proj,
    const float* gate_logit,
    int32_t rows,
    int32_t dim,
    float g_max,
    float bias_g,
    float lambda_div,
    void* stream
) {
    if (rows <= 0 || dim <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sh, sp, sg;
    if (!rt.resolve(h_inout, &sh) || !rt.resolve(peer_proj, &sp) || !rt.resolve(gate_logit, &sg)) {
        return set_error(-1, "platos_key_inject_f32: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "platos_key_inject_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sh),
            MetalArg::buffer(1, sp),
            MetalArg::buffer(2, sg),
            MetalArg::value(3, dim),
            MetalArg::value(4, g_max),
            MetalArg::value(5, bias_g),
            MetalArg::value(6, lambda_div),
        }
    );
}

} // extern "C"
