#include "barbatos_metal_internal.h"

using namespace barbatos_metal;

namespace {

MetalArg u64_bytes_arg(uint32_t idx, const std::vector<uint64_t>& v) {
    MetalArg a;
    a.kind = MetalArg::Kind::Bytes;
    a.index = idx;
    a.bytes.resize(v.size() * sizeof(uint64_t));
    std::memcpy(a.bytes.data(), v.data(), a.bytes.size());
    return a;
}

} // namespace

extern "C" {

int32_t barbatos_qwen4_gdn_conv1d_silu_f32(
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* qkv_out,
    int32_t rows,
    int32_t conv_dim,
    void* stream
) {
    return barbatos_qwen4_gdn_conv1d_silu_snap_f32(qkv_in, conv_w, conv_state, nullptr, qkv_out, rows, conv_dim, stream);
}

int32_t barbatos_qwen4_gdn_conv1d_silu_snap_f32(
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* conv_snaps,
    float* qkv_out,
    int32_t rows,
    int32_t conv_dim,
    void* stream
) {
    if (rows <= 0 || conv_dim <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice si, sw, ss, ssnap, so;
    if (!rt.resolve(qkv_in, &si) || !rt.resolve(conv_w, &sw) || !rt.resolve(conv_state, &ss) ||
        !rt.resolve_or_dummy(conv_snaps, &ssnap) || !rt.resolve(qkv_out, &so)) {
        return set_error(-1, "qwen4_gdn_conv1d_silu_snap_f32: untracked pointer");
    }
    uint32_t has_snaps = conv_snaps ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "qwen4_gdn_conv1d_silu_kernel",
        MTLSizeMake(static_cast<NSUInteger>((conv_dim + 255) / 256), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, si),
            MetalArg::buffer(1, sw),
            MetalArg::buffer(2, ss),
            MetalArg::buffer(3, ssnap),
            MetalArg::buffer(4, so),
            MetalArg::value(5, rows),
            MetalArg::value(6, conv_dim),
            MetalArg::value(7, has_snaps),
        }
    );
}

int32_t barbatos_qwen4_gdn_conv1d_silu_batch_f32(
    const float* qkv_in,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    float* qkv_out,
    int32_t batch,
    int32_t conv_dim,
    void* stream
) {
    return barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
        qkv_in, conv_w, conv_ptrs, nullptr, qkv_out, batch, 1, conv_dim, stream
    );
}

int32_t barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
    const float* qkv_in,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    float* conv_snaps_visit,
    float* qkv_out,
    int32_t batch,
    int32_t k_steps,
    int32_t conv_dim,
    void* stream
) {
    if (batch <= 0 || k_steps <= 0 || conv_dim <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice si, sw, ssnap, so;
    if (!rt.resolve(qkv_in, &si) || !rt.resolve(conv_w, &sw) ||
        !rt.resolve_or_dummy(conv_snaps_visit, &ssnap) || !rt.resolve(qkv_out, &so)) {
        return set_error(-1, "qwen4_gdn_conv1d_silu_batch_snap_f32: untracked pointer");
    }
    std::vector<uint64_t> addrs;
    std::vector<id<MTLBuffer>> rw_res;
    if (stream_sync_if_h2d_pending(stream, conv_ptrs) != 0) return -1;
    if (!rt.resolve_ptr_array(conv_ptrs, batch, addrs, rw_res)) return -1;
    uint32_t has_snaps = (conv_snaps_visit && k_steps > 1) ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "qwen4_gdn_conv1d_silu_batch_kernel",
        MTLSizeMake(static_cast<NSUInteger>((conv_dim + 255) / 256), static_cast<NSUInteger>(batch), 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, si),
            MetalArg::buffer(1, sw),
            u64_bytes_arg(2, addrs),
            MetalArg::buffer(3, ssnap),
            MetalArg::buffer(4, so),
            MetalArg::value(5, batch),
            MetalArg::value(6, k_steps),
            MetalArg::value(7, conv_dim),
            MetalArg::value(8, has_snaps),
        },
        {},
        0,
        rw_res
    );
}

int32_t barbatos_qwen4_gdn_recurrence_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_k_heads <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128) return set_error(-1, "qwen4_gdn_recurrence_f32: only head_dim=128 supported (got %d)", head_dim);
    auto& rt = MetalRuntime::instance();
    BufferSlice sqkv, sa, sb, ssma, sdt, sst, saux, so;
    if (!rt.resolve(qkv_silu, &sqkv) || !rt.resolve(alpha, &sa) || !rt.resolve(beta_raw, &sb) ||
        !rt.resolve(ssm_a, &ssma) || !rt.resolve(dt_bias, &sdt) || !rt.resolve(ssm_state, &sst) ||
        !rt.resolve_or_dummy(nullptr, &saux) || !rt.resolve(out, &so)) {
        return set_error(-1, "qwen4_gdn_recurrence_f32: untracked pointer");
    }
    if (rows >= 32) {
        return dispatch_kernel(
            stream,
            "qwen4_gdn_recurrence_128_wy16_kernel",
            MTLSizeMake(static_cast<NSUInteger>(num_v_heads), 4, 1),
            MTLSizeMake(128, 1, 1),
            {
                MetalArg::buffer(0, sqkv),
                MetalArg::buffer(1, sa),
                MetalArg::buffer(2, sb),
                MetalArg::buffer(3, ssma),
                MetalArg::buffer(4, sdt),
                MetalArg::buffer(5, sst),
                MetalArg::buffer(6, so),
                MetalArg::value(7, rows),
                MetalArg::value(8, num_k_heads),
                MetalArg::value(9, num_v_heads),
            }
        );
    }
    int32_t mode = 0;
    return dispatch_kernel(
        stream,
        "qwen4_gdn_recurrence_128_kernel",
        MTLSizeMake(static_cast<NSUInteger>(num_v_heads), 4, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sqkv),
            MetalArg::buffer(1, sa),
            MetalArg::buffer(2, sb),
            MetalArg::buffer(3, ssma),
            MetalArg::buffer(4, sdt),
            MetalArg::buffer(5, sst),
            MetalArg::buffer(6, saux),
            MetalArg::buffer(7, so),
            MetalArg::value(8, rows),
            MetalArg::value(9, num_k_heads),
            MetalArg::value(10, num_v_heads),
            MetalArg::value(11, mode),
        }
    );
}

int32_t barbatos_qwen4_gdn_recurrence_snap_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* ssm_snaps,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_k_heads <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128) return set_error(-1, "qwen4_gdn_recurrence_snap_f32: head_dim != 128");
    auto& rt = MetalRuntime::instance();
    BufferSlice sqkv, sa, sb, ssma, sdt, sst, ssnap, so;
    if (!rt.resolve(qkv_silu, &sqkv) || !rt.resolve(alpha, &sa) || !rt.resolve(beta_raw, &sb) ||
        !rt.resolve(ssm_a, &ssma) || !rt.resolve(dt_bias, &sdt) || !rt.resolve(ssm_state, &sst) ||
        !rt.resolve_or_dummy(ssm_snaps, &ssnap) || !rt.resolve(out, &so)) {
        return set_error(-1, "qwen4_gdn_recurrence_snap_f32: untracked pointer");
    }
    int32_t mode = ssm_snaps ? 1 : 0;
    return dispatch_kernel(
        stream,
        "qwen4_gdn_recurrence_128_kernel",
        MTLSizeMake(static_cast<NSUInteger>(num_v_heads), 4, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sqkv),
            MetalArg::buffer(1, sa),
            MetalArg::buffer(2, sb),
            MetalArg::buffer(3, ssma),
            MetalArg::buffer(4, sdt),
            MetalArg::buffer(5, sst),
            MetalArg::buffer(6, ssnap),
            MetalArg::buffer(7, so),
            MetalArg::value(8, rows),
            MetalArg::value(9, num_k_heads),
            MetalArg::value(10, num_v_heads),
            MetalArg::value(11, mode),
        }
    );
}

int32_t barbatos_qwen4_gdn_recurrence_log_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    float* gdn_log_visit,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_k_heads <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128) return set_error(-1, "qwen4_gdn_recurrence_log_f32: head_dim != 128");
    auto& rt = MetalRuntime::instance();
    BufferSlice sqkv, sa, sb, ssma, sdt, sst, slog, so;
    if (!rt.resolve(qkv_silu, &sqkv) || !rt.resolve(alpha, &sa) || !rt.resolve(beta_raw, &sb) ||
        !rt.resolve(ssm_a, &ssma) || !rt.resolve(dt_bias, &sdt) || !rt.resolve(ssm_state, &sst) ||
        !rt.resolve(gdn_log_visit, &slog) || !rt.resolve(out, &so)) {
        return set_error(-1, "qwen4_gdn_recurrence_log_f32: untracked pointer");
    }
    int32_t mode = 2;
    return dispatch_kernel(
        stream,
        "qwen4_gdn_recurrence_128_kernel",
        MTLSizeMake(static_cast<NSUInteger>(num_v_heads), 4, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sqkv),
            MetalArg::buffer(1, sa),
            MetalArg::buffer(2, sb),
            MetalArg::buffer(3, ssma),
            MetalArg::buffer(4, sdt),
            MetalArg::buffer(5, sst),
            MetalArg::buffer(6, slog),
            MetalArg::buffer(7, so),
            MetalArg::value(8, rows),
            MetalArg::value(9, num_k_heads),
            MetalArg::value(10, num_v_heads),
            MetalArg::value(11, mode),
        }
    );
}

int32_t barbatos_qwen4_gdn_recurrence_batch_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (batch <= 0 || num_k_heads <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128) return set_error(-1, "qwen4_gdn_recurrence_batch_f32: head_dim != 128");
    auto& rt = MetalRuntime::instance();
    BufferSlice sqkv, sa, sb, ssma, sdt, slog, so;
    if (!rt.resolve(qkv_silu, &sqkv) || !rt.resolve(alpha, &sa) || !rt.resolve(beta_raw, &sb) ||
        !rt.resolve(ssm_a, &ssma) || !rt.resolve(dt_bias, &sdt) ||
        !rt.resolve_or_dummy(nullptr, &slog) || !rt.resolve(out, &so)) {
        return set_error(-1, "qwen4_gdn_recurrence_batch_f32: untracked pointer");
    }
    std::vector<uint64_t> addrs;
    std::vector<id<MTLBuffer>> rw_res;
    if (stream_sync_if_h2d_pending(stream, ssm_ptrs) != 0) return -1;
    if (!rt.resolve_ptr_array(ssm_ptrs, batch, addrs, rw_res)) return -1;
    int32_t k_steps = 1;
    int32_t write_log = 0;
    return dispatch_kernel(
        stream,
        "qwen4_gdn_recurrence_128_batch_kernel",
        MTLSizeMake(static_cast<NSUInteger>(num_v_heads), 4, static_cast<NSUInteger>(batch)),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sqkv),
            MetalArg::buffer(1, sa),
            MetalArg::buffer(2, sb),
            MetalArg::buffer(3, ssma),
            MetalArg::buffer(4, sdt),
            u64_bytes_arg(5, addrs),
            MetalArg::buffer(6, slog),
            MetalArg::buffer(7, so),
            MetalArg::value(8, batch),
            MetalArg::value(9, k_steps),
            MetalArg::value(10, num_k_heads),
            MetalArg::value(11, num_v_heads),
            MetalArg::value(12, write_log),
        },
        {},
        0,
        rw_res
    );
}

int32_t barbatos_qwen4_gdn_recurrence_batch_log_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    float* out,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (batch <= 0 || k_steps <= 0 || num_k_heads <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128) return set_error(-1, "qwen4_gdn_recurrence_batch_log_f32: head_dim != 128");
    auto& rt = MetalRuntime::instance();
    BufferSlice sqkv, sa, sb, ssma, sdt, slog, so;
    if (!rt.resolve(qkv_silu, &sqkv) || !rt.resolve(alpha, &sa) || !rt.resolve(beta_raw, &sb) ||
        !rt.resolve(ssm_a, &ssma) || !rt.resolve(dt_bias, &sdt) ||
        !rt.resolve(gdn_log_visit, &slog) || !rt.resolve(out, &so)) {
        return set_error(-1, "qwen4_gdn_recurrence_batch_log_f32: untracked pointer");
    }
    std::vector<uint64_t> addrs;
    std::vector<id<MTLBuffer>> ro_res;
    if (stream_sync_if_h2d_pending(stream, ssm_ptrs) != 0) return -1;
    if (!rt.resolve_ptr_array(ssm_ptrs, batch, addrs, ro_res)) return -1;
    int32_t write_log = 1;
    return dispatch_kernel(
        stream,
        "qwen4_gdn_recurrence_128_batch_kernel",
        MTLSizeMake(static_cast<NSUInteger>(num_v_heads), 4, static_cast<NSUInteger>(batch)),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sqkv),
            MetalArg::buffer(1, sa),
            MetalArg::buffer(2, sb),
            MetalArg::buffer(3, ssma),
            MetalArg::buffer(4, sdt),
            u64_bytes_arg(5, addrs),
            MetalArg::buffer(6, slog),
            MetalArg::buffer(7, so),
            MetalArg::value(8, batch),
            MetalArg::value(9, k_steps),
            MetalArg::value(10, num_k_heads),
            MetalArg::value(11, num_v_heads),
            MetalArg::value(12, write_log),
        },
        ro_res
    );
}

int32_t barbatos_qwen4_gdn_commit_all_f32(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    int32_t n_lin,
    int32_t max_rows,
    int32_t keep_len,
    int32_t from_base,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
) {
    if (n_lin <= 0 || num_k_heads <= 0 || num_v_heads <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sbase, slog;
    if (!rt.resolve_or_dummy(ssm_base_all, &sbase) || !rt.resolve(gdn_log_all, &slog)) {
        return set_error(-1, "qwen4_gdn_commit_all_f32: untracked pointer");
    }
    std::vector<uint64_t> addrs;
    std::vector<id<MTLBuffer>> rw_res;
    if (!rt.resolve_ptr_array(ssm_ptrs, n_lin, addrs, rw_res)) return -1;
    uint32_t has_base = ssm_base_all ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "qwen4_gdn_commit_all_128_kernel",
        MTLSizeMake(static_cast<NSUInteger>(num_v_heads), 4, static_cast<NSUInteger>(n_lin)),
        MTLSizeMake(128, 1, 1),
        {
            u64_bytes_arg(0, addrs),
            MetalArg::buffer(1, sbase),
            MetalArg::buffer(2, slog),
            MetalArg::value(3, n_lin),
            MetalArg::value(4, max_rows),
            MetalArg::value(5, keep_len),
            MetalArg::value(6, from_base),
            MetalArg::value(7, num_k_heads),
            MetalArg::value(8, num_v_heads),
            MetalArg::value(9, has_base),
        },
        {},
        0,
        rw_res
    );
}

int32_t barbatos_qwen4_gdn_commit_batch_all_f32(
    const uint64_t* ssm_ptrs_all,
    const float* gdn_log_all,
    const int32_t* keep_lens,
    int32_t n_lin,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
) {
    if (n_lin <= 0 || batch <= 0 || k_steps <= 0 || num_k_heads <= 0 || num_v_heads <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice slog, sk;
    if (!rt.resolve(gdn_log_all, &slog) || !rt.resolve(keep_lens, &sk)) {
        return set_error(-1, "qwen4_gdn_commit_batch_all_f32: untracked pointer");
    }
    std::vector<uint64_t> addrs;
    std::vector<id<MTLBuffer>> rw_res;
    if (stream_sync_if_h2d_pending(stream, ssm_ptrs_all) != 0) return -1;
    if (!rt.resolve_ptr_array(ssm_ptrs_all, n_lin * batch, addrs, rw_res)) return -1;
    return dispatch_kernel(
        stream,
        "qwen4_gdn_commit_batch_all_128_kernel",
        MTLSizeMake(static_cast<NSUInteger>(num_v_heads), 4, static_cast<NSUInteger>(n_lin * batch)),
        MTLSizeMake(128, 1, 1),
        {
            u64_bytes_arg(0, addrs),
            MetalArg::buffer(1, slog),
            MetalArg::buffer(2, sk),
            MetalArg::value(3, n_lin),
            MetalArg::value(4, batch),
            MetalArg::value(5, k_steps),
            MetalArg::value(6, num_k_heads),
            MetalArg::value(7, num_v_heads),
        },
        {},
        0,
        rw_res
    );
}

int32_t barbatos_qwen4_gdn_conv_commit_all_f32(
    const uint64_t* conv_ptrs,
    const float* conv_snaps_all,
    int32_t n_lin,
    int32_t max_snaps,
    int32_t snap_idx,
    int32_t conv_elems,
    void* stream
) {
    if (n_lin <= 0 || conv_elems <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice ssnap;
    if (!rt.resolve(conv_snaps_all, &ssnap)) {
        return set_error(-1, "qwen4_gdn_conv_commit_all_f32: untracked pointer");
    }
    std::vector<uint64_t> addrs;
    std::vector<id<MTLBuffer>> rw_res;
    if (!rt.resolve_ptr_array(conv_ptrs, n_lin, addrs, rw_res)) return -1;
    return dispatch_kernel(
        stream,
        "qwen4_gdn_conv_commit_all_kernel",
        MTLSizeMake(static_cast<NSUInteger>((conv_elems + 255) / 256), static_cast<NSUInteger>(n_lin), 1),
        MTLSizeMake(256, 1, 1),
        {
            u64_bytes_arg(0, addrs),
            MetalArg::buffer(1, ssnap),
            MetalArg::value(2, n_lin),
            MetalArg::value(3, max_snaps),
            MetalArg::value(4, snap_idx),
            MetalArg::value(5, conv_elems),
        },
        {},
        0,
        rw_res
    );
}

int32_t barbatos_qwen4_gdn_conv_commit_batch_all_f32(
    const uint64_t* conv_ptrs_all,
    const float* conv_snaps_all,
    const int32_t* keep_lens,
    int32_t n_lin,
    int32_t batch,
    int32_t k_steps,
    int32_t conv_elems,
    void* stream
) {
    if (n_lin <= 0 || batch <= 0 || k_steps <= 1 || conv_elems <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice ssnap, sk;
    if (!rt.resolve(conv_snaps_all, &ssnap) || !rt.resolve(keep_lens, &sk)) {
        return set_error(-1, "qwen4_gdn_conv_commit_batch_all_f32: untracked pointer");
    }
    std::vector<uint64_t> addrs;
    std::vector<id<MTLBuffer>> rw_res;
    if (stream_sync_if_h2d_pending(stream, conv_ptrs_all) != 0) return -1;
    if (!rt.resolve_ptr_array(conv_ptrs_all, n_lin * batch, addrs, rw_res)) return -1;
    return dispatch_kernel(
        stream,
        "qwen4_gdn_conv_commit_batch_all_kernel",
        MTLSizeMake(static_cast<NSUInteger>((conv_elems + 255) / 256), static_cast<NSUInteger>(n_lin * batch), 1),
        MTLSizeMake(256, 1, 1),
        {
            u64_bytes_arg(0, addrs),
            MetalArg::buffer(1, ssnap),
            MetalArg::buffer(2, sk),
            MetalArg::value(3, n_lin),
            MetalArg::value(4, batch),
            MetalArg::value(5, k_steps),
            MetalArg::value(6, conv_elems),
        },
        {},
        0,
        rw_res
    );
}

int32_t barbatos_qwen4_gdn_norm_gate_f32(
    float* x_inout,
    const float* z,
    const float* norm_w,
    int32_t rows,
    int32_t num_v_heads,
    int32_t head_dim,
    float eps,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0 || head_dim <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sx, sz, sw;
    if (!rt.resolve(x_inout, &sx) || !rt.resolve(z, &sz) || !rt.resolve(norm_w, &sw)) {
        return set_error(-1, "qwen4_gdn_norm_gate_f32: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "qwen4_gdn_norm_gate_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows) * static_cast<NSUInteger>(num_v_heads), 1, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sx),
            MetalArg::buffer(1, sz),
            MetalArg::buffer(2, sw),
            MetalArg::value(3, head_dim),
            MetalArg::value(4, eps),
        }
    );
}

int32_t barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
    const float* x_in,
    const float* z,
    const float* norm_w,
    void* out_q8,
    int32_t num_v_heads,
    float eps,
    void* stream
) {
    if (num_v_heads <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sx, sz, sw, so;
    if (!rt.resolve(x_in, &sx) || !rt.resolve(z, &sz) || !rt.resolve(norm_w, &sw) || !rt.resolve(out_q8, &so)) {
        return set_error(-1, "qwen4_gdn_norm_gate_q8_1row_f32: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "qwen4_gdn_norm_gate_q8_1row_kernel",
        MTLSizeMake(static_cast<NSUInteger>(num_v_heads), 1, 1),
        MTLSizeMake(128, 1, 1),
        {
            MetalArg::buffer(0, sx),
            MetalArg::buffer(1, sz),
            MetalArg::buffer(2, sw),
            MetalArg::buffer(3, so),
            MetalArg::value(4, eps),
        }
    );
}

} // extern "C"
