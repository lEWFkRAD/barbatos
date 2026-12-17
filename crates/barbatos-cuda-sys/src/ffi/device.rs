//! Device management, streams, memory, CUDA graphs, events, sampling, and penalties FFI.

use std::ffi::{c_char, c_void};
use crate::wrappers::RawGpuInfo;

extern "C" {
    pub fn barbatos_cuda_device_count() -> i32;
    pub fn barbatos_cuda_init(device_id: i32, out_info: *mut RawGpuInfo) -> i32;
    pub fn barbatos_cuda_mem_info(
        device_id: i32,
        out_free: *mut u64,
        out_total: *mut u64,
    ) -> i32;
    pub fn barbatos_cuda_stream_create(out_stream: *mut *mut c_void) -> i32;
    pub fn barbatos_cuda_stream_destroy(stream: *mut c_void) -> i32;
    pub fn barbatos_cuda_stream_sync(stream: *mut c_void) -> i32;
    pub fn barbatos_cuda_malloc(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
    #[cfg(target_os = "macos")]
    pub fn barbatos_metal_mmap_file_buf(
        fd: i32,
        file_offset: u64,
        bytes: usize,
        out_ptr: *mut *mut c_void,
    ) -> i32;
    #[cfg(target_os = "macos")]
    pub fn barbatos_metal_mmap_expert_slab(
        fd: i32,
        file_offset: u64,
        n_expert: usize,
        blob_bytes: usize,
        out_ptr: *mut *mut c_void,
    ) -> i32;
    pub fn barbatos_cuda_free(ptr: *mut c_void) -> i32;
    pub fn barbatos_cuda_malloc_pinned(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn barbatos_cuda_free_pinned(ptr: *mut c_void) -> i32;
    pub fn barbatos_cuda_memset_async(
        ptr: *mut c_void,
        value: i32,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_cuda_memcpy_h2d_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_cuda_memcpy_d2h_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_cuda_memcpy_d2d_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_cuda_last_error() -> *const c_char;
    pub fn barbatos_vmm_granularity(device_id: i32, out_granularity: *mut usize) -> i32;
    pub fn barbatos_vmm_reserve(aligned_bytes: usize, alignment: usize, out_va: *mut u64) -> i32;
    pub fn barbatos_vmm_free_va(va: u64, aligned_bytes: usize) -> i32;
    pub fn barbatos_vmm_alloc_chunk(device_id: i32, chunk_bytes: usize, out_handle: *mut u64) -> i32;
    pub fn barbatos_vmm_release_chunk(handle: u64) -> i32;
    pub fn barbatos_vmm_map(
        va: u64,
        offset: usize,
        chunk_bytes: usize,
        handle: u64,
        device_id: i32,
        read_only: i32,
    ) -> i32;
    pub fn barbatos_vmm_set_access(
        va: u64,
        offset: usize,
        chunk_bytes: usize,
        device_id: i32,
        read_only: i32,
    ) -> i32;
    pub fn barbatos_vmm_unmap(va: u64, offset: usize, chunk_bytes: usize) -> i32;
    pub fn barbatos_cuda_vec_add_f32(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_argmax_f32(
        logits: *const f32,
        out_ids: *mut i32,
        rows: i32,
        vocab: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_sample_gumbel_f32(
        logits: *const f32,
        out_ids: *mut i32,
        rows: i32,
        vocab: i32,
        sample_params_dev: *const c_void,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_sample_topkp_f32(
        logits: *const f32,
        out_ids: *mut i32,
        rows: i32,
        vocab: i32,
        params_dev: *const c_void,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_apply_penalties_f32(
        logits: *mut f32,
        rows: i32,
        vocab: i32,
        descs_dev: *const c_void,
        token_ids_dev: *const i32,
        token_counts_dev: *const u16,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(target_os = "linux")]
    pub fn barbatos_apply_penalties_and_argmax_part_f32(
        logits: *mut f32,
        out_ids: *mut i32,
        rows: i32,
        vocab: i32,
        descs_dev: *const c_void,
        token_ids_dev: *const i32,
        token_counts_dev: *const u16,
        sample_params_dev: *const c_void,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(not(target_os = "macos"))]
    pub fn barbatos_spec_reject_verify_f32(
        verify_logits: *const f32,
        draft_ids: *const i32,
        draft_q_ids: *const i32,
        draft_q_probs: *const f32,
        valid_drafts_dev: *const i32,
        sample_params_dev: *const c_void,
        batch: i32,
        k_steps: i32,
        vocab: i32,
        out_tokens: *mut i32,
        out_keep_lens: *mut i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_graph_begin_capture(stream: *mut c_void) -> i32;
    pub fn barbatos_graph_end_capture(stream: *mut c_void, out_exec: *mut *mut c_void) -> i32;
    pub fn barbatos_graph_launch(exec: *mut c_void, stream: *mut c_void) -> i32;
    pub fn barbatos_graph_destroy(exec: *mut c_void) -> i32;
    pub fn barbatos_cuda_event_create(out_event: *mut *mut c_void) -> i32;
    pub fn barbatos_cuda_event_create_notiming(out_event: *mut *mut c_void) -> i32;
    pub fn barbatos_cuda_event_destroy(event: *mut c_void) -> i32;
    pub fn barbatos_cuda_event_record(event: *mut c_void, stream: *mut c_void) -> i32;
    pub fn barbatos_cuda_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> i32;
    pub fn barbatos_cuda_event_elapsed_ms(
        out_ms: *mut f32,
        start_event: *mut c_void,
        end_event: *mut c_void,
    ) -> i32;
    pub fn barbatos_cuda_set_l2_persist(
        stream: *mut c_void,
        base_ptr: *mut c_void,
        num_bytes: usize,
        hit_ratio: f32,
    ) -> i32;
    pub fn barbatos_cuda_set_l2_persist_limit(bytes: usize) -> i32;
}
