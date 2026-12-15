#include "barbatos_metal_internal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach_time.h>
#import <sys/mman.h>
#import <sys/sysctl.h>
#import <unistd.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>

namespace barbatos_metal {

std::atomic<int32_t> g_moe_m_tile{0};
std::atomic<int32_t> g_qsa_split_k{32};

namespace {

thread_local char g_last_err[512] = {0};

struct AllocEntry {
    uintptr_t base = 0;
    uintptr_t end = 0;
    uintptr_t user_ptr = 0;
    id<MTLBuffer> buf = nil;
    uint64_t gpu_addr = 0;
    bool in_residency_set = false;
    // Optional per-expert sub-view mmap slab (for sparse active-expert-only residency).
    void* mmap_addr = nullptr;
    size_t mmap_len = 0;
    size_t slab_n_expert = 0;
    size_t slab_blob_bytes = 0;
    std::vector<id<MTLBuffer>> slab_bufs;
    std::vector<size_t> slab_deltas;
    std::vector<uint64_t> slab_gpu_addrs;
};

struct RecordedOp {
    enum class Kind : uint8_t {
        Compute,
        ComputeIndirect,
        BlitCopy,
        BlitFill,
    };
    Kind kind = Kind::Compute;
    id<MTLComputePipelineState> pso = nil;
    MTLSize grid_groups = MTLSizeMake(1, 1, 1);
    MTLSize tg_threads = MTLSizeMake(1, 1, 1);
    id<MTLBuffer> indirect_buf = nil;
    NSUInteger indirect_off = 0;
    std::vector<MetalArg> args;
    std::vector<id<MTLBuffer>> extra_ro;
    std::vector<id<MTLBuffer>> extra_rw;
    NSUInteger tg_mem_bytes = 0;

    // Blit fields
    id<MTLBuffer> dst_buf = nil;
    NSUInteger dst_off = 0;
    id<MTLBuffer> src_buf = nil;
    NSUInteger src_off = 0;
    size_t bytes = 0;
    uint8_t fill_val = 0;
};

struct MetalGraphExec {
    std::vector<RecordedOp> ops;
};

struct MetalEvent {
    std::mutex mu;
    id<MTLCommandBuffer> cmd = nil;
    id<MTLEvent> mtl_event = nil;
    uint64_t signal_val = 0;
    MetalStream* capture_owner = nullptr;
    double fallback_sec = 0.0;
};

double monotonic_seconds() {
    static mach_timebase_info_data_t tb = []() {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    uint64_t t = mach_absolute_time();
    return double(t) * double(tb.numer) / double(tb.denom) * 1e-9;
}

struct MetalStats {
    bool enabled = false;
    bool per_kernel = false;
    std::atomic<uint64_t> commits{0};
    std::atomic<uint64_t> syncs{0};
    std::atomic<uint64_t> dispatches{0};
    std::atomic<uint64_t> use_res{0};
    std::atomic<uint64_t> gpu_ns{0};
    std::atomic<uint64_t> kern_ns{0};
    std::atomic<uint64_t> sched_gap_ns{0};
    std::atomic<uint64_t> wait_wall_ns{0};
    std::atomic<uint64_t> encode_wall_ns{0};
    std::atomic<uint64_t> peak_alloc_bytes{0};

    void record_alloc(id<MTLDevice> dev) {
        if (!enabled || dev == nil) return;
        uint64_t cur = static_cast<uint64_t>([dev currentAllocatedSize]);
        uint64_t prev = peak_alloc_bytes.load(std::memory_order_relaxed);
        while (cur > prev && !peak_alloc_bytes.compare_exchange_weak(prev, cur, std::memory_order_relaxed)) {}
    }

    std::mutex kmu;
    struct KStat { uint64_t calls = 0; uint64_t gpu_ns = 0; };
    std::unordered_map<std::string, KStat> kstats;

    MetalStats() {
        const char* v = std::getenv("BARBATOS_METAL_STATS");
        enabled = (v != nullptr && (v[0] == '1' || v[0] == '2'));
        per_kernel = (v != nullptr && v[0] == '2');
        if (enabled) {
            std::atexit([]() {
                auto& s = instance();
                id<MTLDevice> dev = MetalRuntime::instance().device();
                double rec_gib = dev ? (double)[dev recommendedMaxWorkingSetSize] / (1024.0 * 1024.0 * 1024.0) : 0.0;
                double peak_gib = (double)s.peak_alloc_bytes.load() / (1024.0 * 1024.0 * 1024.0);
                double cur_gib = dev ? (double)[dev currentAllocatedSize] / (1024.0 * 1024.0 * 1024.0) : 0.0;
                std::fprintf(
                    stderr,
                    "[metal-stats] commits=%llu syncs=%llu dispatches=%llu useRes=%llu recMaxWS=%.2fGiB peakAlloc=%.2fGiB curAlloc=%.2fGiB | "
                    "gpu=%.2fms kern=%.2fms sched_gap=%.2fms wait_wall=%.2fms encode_wall=%.2fms\n",
                    (unsigned long long)s.commits.load(),
                    (unsigned long long)s.syncs.load(),
                    (unsigned long long)s.dispatches.load(),
                    (unsigned long long)s.use_res.load(),
                    rec_gib, peak_gib, cur_gib,
                    s.gpu_ns.load() * 1e-6,
                    s.kern_ns.load() * 1e-6,
                    s.sched_gap_ns.load() * 1e-6,
                    s.wait_wall_ns.load() * 1e-6,
                    s.encode_wall_ns.load() * 1e-6
                );
                if (s.per_kernel) {
                    std::lock_guard<std::mutex> lk(s.kmu);
                    std::vector<std::pair<std::string, KStat>> rows(s.kstats.begin(), s.kstats.end());
                    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
                        return a.second.gpu_ns > b.second.gpu_ns;
                    });
                    double tot = 0.0;
                    for (const auto& r : rows) tot += r.second.gpu_ns * 1e-6;
                    std::fprintf(stderr, "[metal-kernel-prof] total_gpu=%.2fms (top 25 kernels):\n", tot);
                    for (size_t i = 0; i < rows.size() && i < 25; ++i) {
                        double ms = rows[i].second.gpu_ns * 1e-6;
                        double us = rows[i].second.calls ? (ms * 1000.0 / rows[i].second.calls) : 0.0;
                        std::fprintf(stderr, "  %-46s calls=%5llu  total=%7.2fms (%5.1f%%)  avg=%7.1fus\n",
                                     rows[i].first.c_str(),
                                     (unsigned long long)rows[i].second.calls,
                                     ms, tot > 0.0 ? (100.0 * ms / tot) : 0.0, us);
                    }
                }
            });
        }
    }

    static MetalStats& instance() {
        static MetalStats* p = new MetalStats();
        return *p;
    }
};

void query_macos_mem(id<MTLDevice> dev, uint64_t* out_free, uint64_t* out_total) {
    uint64_t total = 0;
    size_t sz = sizeof(total);
    if (sysctlbyname("hw.memsize", &total, &sz, nullptr, 0) != 0 || total == 0) {
        total = (uint64_t)[dev recommendedMaxWorkingSetSize];
    }
    uint64_t working = (uint64_t)[dev recommendedMaxWorkingSetSize];
    uint64_t current = (uint64_t)[dev currentAllocatedSize];
    uint64_t budget = working > 0 ? working : total;
    uint64_t free_b = (budget > current) ? (budget - current) : 0;
    if (out_total) *out_total = budget;
    if (out_free) *out_free = free_b;
}

} // namespace

static void commit_residency_if_dirty();

struct MetalStream {
    std::mutex mu;
    id<MTLCommandQueue> queue = nil;
    id<MTLCommandBuffer> active_cmd = nil;
    id<MTLComputeCommandEncoder> active_compute = nil;
    id<MTLBlitCommandEncoder> active_blit = nil;
    id<MTLCommandBuffer> last_committed = nil;
    id<MTLBuffer> h2d_ring = nil;
    uint8_t* h2d_ring_ptr = nullptr;
    size_t h2d_ring_off = 0;
    static constexpr size_t kH2DRingBytes = 2 * 1024 * 1024;
    bool capturing = false;
    std::atomic<MetalStream*> capture_redirect{nullptr};
    std::vector<RecordedOp> captured_ops;
    std::unordered_set<const void*> h2d_pending_dsts;
    std::unordered_set<const void*> h2d_pending_bufs;

    void end_encoders_locked() {
        if (active_compute != nil) {
            [active_compute endEncoding];
            active_compute = nil;
        }
        if (active_blit != nil) {
            [active_blit endEncoding];
            active_blit = nil;
        }
    }

    id<MTLCommandBuffer> ensure_cmd_locked() {
        if (active_cmd == nil) {
            active_cmd = [queue commandBuffer];
        }
        return active_cmd;
    }

    id<MTLComputeCommandEncoder> ensure_compute_locked() {
        if (active_blit != nil) {
            [active_blit endEncoding];
            active_blit = nil;
        }
        if (active_compute == nil) {
            id<MTLCommandBuffer> cmd = ensure_cmd_locked();
            active_compute = [cmd computeCommandEncoder];
        }
        return active_compute;
    }

    id<MTLBlitCommandEncoder> ensure_blit_locked() {
        if (active_compute != nil) {
            [active_compute endEncoding];
            active_compute = nil;
        }
        if (active_blit == nil) {
            id<MTLCommandBuffer> cmd = ensure_cmd_locked();
            active_blit = [cmd blitCommandEncoder];
        }
        return active_blit;
    }

    id<MTLCommandBuffer> flush_locked() {
        end_encoders_locked();
        if (active_cmd != nil) {
            commit_residency_if_dirty();
            id<MTLCommandBuffer> cmd = active_cmd;
            active_cmd = nil;
            auto& st = MetalStats::instance();
            if (st.enabled) {
                st.commits.fetch_add(1, std::memory_order_relaxed);
                [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                    auto& ms = MetalStats::instance();
                    double gs = cb.GPUStartTime;
                    double ge = cb.GPUEndTime;
                    double ks = cb.kernelStartTime;
                    double ke = cb.kernelEndTime;
                    if (ge > gs) ms.gpu_ns.fetch_add(static_cast<uint64_t>((ge - gs) * 1e9), std::memory_order_relaxed);
                    if (ke > ks) ms.kern_ns.fetch_add(static_cast<uint64_t>((ke - ks) * 1e9), std::memory_order_relaxed);
                    if (gs > ks) ms.sched_gap_ns.fetch_add(static_cast<uint64_t>((gs - ks) * 1e9), std::memory_order_relaxed);
                }];
            }
            [cmd commit];
            last_committed = cmd;
            return cmd;
        }
        return last_committed;
    }

    int32_t sync_locked() {
        auto& st = MetalStats::instance();
        double t0 = st.enabled ? monotonic_seconds() : 0.0;
        id<MTLCommandBuffer> cmd = flush_locked();
        if (cmd != nil) {
            [cmd waitUntilCompleted];
            last_committed = nil;
            h2d_ring_off = 0;
            h2d_pending_dsts.clear();
            h2d_pending_bufs.clear();
            if (st.enabled) {
                st.syncs.fetch_add(1, std::memory_order_relaxed);
                st.wait_wall_ns.fetch_add(static_cast<uint64_t>((monotonic_seconds() - t0) * 1e9), std::memory_order_relaxed);
            }
            if (cmd.status == MTLCommandBufferStatusError) {
                NSString* desc = cmd.error ? cmd.error.localizedDescription : @"unknown Metal error";
                return set_error(-1, "Metal command buffer failed: %s", desc.UTF8String);
            }
        }
        return 0;
    }

    int32_t encode_compute_locked(
        id<MTLComputePipelineState> pso,
        MTLSize grid_groups,
        MTLSize tg_threads,
        const std::vector<MetalArg>& args,
        const std::vector<id<MTLBuffer>>& extra_ro,
        const std::vector<id<MTLBuffer>>& extra_rw,
        NSUInteger tg_mem_bytes
    ) {
        auto& st = MetalStats::instance();
        double t0 = st.enabled ? monotonic_seconds() : 0.0;
        if (!h2d_pending_bufs.empty()) {
            auto& rt = MetalRuntime::instance();
            bool need_sync = false;
            for (const auto& a : args) {
                if (a.kind == MetalArg::Kind::PtrArray && a.ptr_src != nullptr && a.ptr_count > 0) {
                    BufferSlice ps;
                    if (rt.resolve(a.ptr_src, &ps) &&
                        h2d_pending_bufs.find((__bridge const void*)ps.buf) != h2d_pending_bufs.end()) {
                        need_sync = true;
                        break;
                    }
                }
            }
            if (need_sync) {
                int32_t rc = sync_locked();
                if (rc != 0) return rc;
            }
        }
        id<MTLComputeCommandEncoder> enc = ensure_compute_locked();
        [enc setComputePipelineState:pso];
        size_t dyn_use_res = 0;
        for (const auto& a : args) {
            if (a.kind == MetalArg::Kind::Buffer) {
                [enc setBuffer:a.buf offset:a.offset atIndex:a.index];
            } else if (a.kind == MetalArg::Kind::PtrArray) {
                if (a.ptr_src == nullptr || a.ptr_count <= 0) {
                    uint64_t zero = 0;
                    [enc setBytes:&zero length:sizeof(zero) atIndex:a.index];
                } else {
                    std::vector<uint64_t> addrs;
                    std::vector<id<MTLBuffer>> res;
                    if (!MetalRuntime::instance().resolve_ptr_array(a.ptr_src, a.ptr_count, addrs, res)) {
                        return -1;
                    }
                    [enc setBytes:addrs.data() length:addrs.size() * sizeof(uint64_t) atIndex:a.index];
                    if (!res.empty()) {
                        MTLResourceUsage usage = a.ptr_rw ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
                        [enc useResources:res.data() count:res.size() usage:usage];
                        dyn_use_res += res.size();
                    }
                }
            } else {
                [enc setBytes:a.bytes.data() length:a.bytes.size() atIndex:a.index];
            }
        }
        if (!extra_ro.empty()) {
            [enc useResources:extra_ro.data() count:extra_ro.size() usage:MTLResourceUsageRead];
        }
        if (!extra_rw.empty()) {
            [enc useResources:extra_rw.data() count:extra_rw.size() usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
        }
        if (tg_mem_bytes > 0) {
            [enc setThreadgroupMemoryLength:tg_mem_bytes atIndex:0];
        }
        [enc dispatchThreadgroups:grid_groups threadsPerThreadgroup:tg_threads];
        if (st.enabled) {
            st.dispatches.fetch_add(1, std::memory_order_relaxed);
            st.use_res.fetch_add(extra_ro.size() + extra_rw.size() + dyn_use_res, std::memory_order_relaxed);
            st.encode_wall_ns.fetch_add(static_cast<uint64_t>((monotonic_seconds() - t0) * 1e9), std::memory_order_relaxed);
        }
        return 0;
    }

    void encode_compute_indirect_locked(
        id<MTLComputePipelineState> pso,
        id<MTLBuffer> indirect_buf,
        NSUInteger indirect_off,
        MTLSize tg_threads,
        const std::vector<MetalArg>& args,
        const std::vector<id<MTLBuffer>>& extra_ro,
        const std::vector<id<MTLBuffer>>& extra_rw,
        NSUInteger tg_mem_bytes
    ) {
        id<MTLComputeCommandEncoder> enc = ensure_compute_locked();
        [enc setComputePipelineState:pso];
        for (const auto& a : args) {
            if (a.kind == MetalArg::Kind::Buffer) {
                [enc setBuffer:a.buf offset:a.offset atIndex:a.index];
            } else {
                [enc setBytes:a.bytes.data() length:a.bytes.size() atIndex:a.index];
            }
        }
        if (!extra_ro.empty()) {
            [enc useResources:extra_ro.data() count:extra_ro.size() usage:MTLResourceUsageRead];
        }
        if (!extra_rw.empty()) {
            [enc useResources:extra_rw.data() count:extra_rw.size() usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
        }
        if (tg_mem_bytes > 0) {
            [enc setThreadgroupMemoryLength:tg_mem_bytes atIndex:0];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc dispatchThreadgroupsWithIndirectBuffer:indirect_buf
                               indirectBufferOffset:indirect_off
                              threadsPerThreadgroup:tg_threads];
    }

    void encode_blit_copy_locked(id<MTLBuffer> dst_buf, NSUInteger dst_off, id<MTLBuffer> src_buf, NSUInteger src_off, size_t bytes) {
        if (bytes == 0) return;
        id<MTLBlitCommandEncoder> blit = ensure_blit_locked();
        [blit copyFromBuffer:src_buf sourceOffset:src_off toBuffer:dst_buf destinationOffset:dst_off size:bytes];
    }

    void encode_blit_fill_locked(id<MTLBuffer> dst_buf, NSUInteger dst_off, uint8_t val, size_t bytes) {
        if (bytes == 0) return;
        id<MTLBlitCommandEncoder> blit = ensure_blit_locked();
        [blit fillBuffer:dst_buf range:NSMakeRange(dst_off, bytes) value:val];
    }
};

struct RuntimeState {
    std::mutex init_mu;
    bool initialized = false;
    id<MTLDevice> dev = nil;
    id<MTLLibrary> lib_strict = nil;
    id<MTLLibrary> lib_fast = nil;
    id<MTLBuffer> dummy = nil;
    MetalStream* default_s = nullptr;

    std::shared_mutex pipe_mu;
    std::unordered_map<const char*, id<MTLComputePipelineState>> ptr_pipelines;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    std::shared_mutex alloc_mu;
    std::vector<AllocEntry> allocs;

    std::mutex moe_ws_mu;
    id<MTLBuffer> moe_ws_buf = nil;
    size_t moe_ws_bytes = 0;

    std::mutex res_mu;
    id res_set = nil; // id<MTLResidencySet> on macOS 15+
    std::atomic<bool> res_dirty{false};
};

static RuntimeState& state() {
    static RuntimeState* s = new RuntimeState();
    return *s;
}

static void commit_residency_if_dirty() {
    auto& st = state();
    if (!st.res_dirty.load(std::memory_order_acquire)) return;
    if (@available(macOS 15.0, *)) {
        std::lock_guard<std::mutex> lk(st.res_mu);
        if (st.res_set != nil && st.res_dirty.load(std::memory_order_relaxed)) {
            id<MTLResidencySet> rs = (id<MTLResidencySet>)st.res_set;
            [rs commit];
            [rs requestResidency];
            st.res_dirty.store(false, std::memory_order_release);
        }
    }
}

int32_t set_error(int32_t code, const char* fmt, ...) {
    if (code == 0) return 0;
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(g_last_err, sizeof(g_last_err), fmt, ap);
    va_end(ap);
    return code;
}

const char* last_error() {
    return g_last_err;
}

MetalRuntime& MetalRuntime::instance() {
    static MetalRuntime* inst = new MetalRuntime();
    return *inst;
}

bool MetalRuntime::ensure_init() {
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.init_mu);
    if (st.initialized) return st.dev != nil && st.lib_strict != nil && st.lib_fast != nil;

    @autoreleasepool {
        st.dev = MTLCreateSystemDefaultDevice();
        if (st.dev == nil) {
            std::fprintf(stderr, "[barbatos-metal] MTLCreateSystemDefaultDevice returned nil\n");
            set_error(-1, "MTLCreateSystemDefaultDevice returned nil");
            st.initialized = true;
            return false;
        }
        st.dummy = [st.dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (st.dummy != nil) {
            std::memset([st.dummy contents], 0, 256);
        }

        auto compile_lib = [&](const char* bytes, size_t len, bool fast_math, const char* tag) -> id<MTLLibrary> {
            NSString* src = [[NSString alloc] initWithBytesNoCopy:(void*)bytes
                                                           length:len
                                                         encoding:NSUTF8StringEncoding
                                                     freeWhenDone:NO];
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion3_1;
            if (@available(macOS 15.0, *)) {
                opts.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = fast_math ? YES : NO;
#pragma clang diagnostic pop
            }
            NSError* err = nil;
            id<MTLLibrary> lib = [st.dev newLibraryWithSource:src options:opts error:&err];
            if (lib == nil) {
                const char* msg = err ? err.localizedDescription.UTF8String : "unknown shader compile error";
                std::fprintf(stderr, "[barbatos-metal] %s shader compile failed:\n%s\n", tag, msg);
                set_error(-1, "Metal %s shader library compile failed: %s", tag, msg);
            }
            return lib;
        };

        st.lib_strict = compile_lib(
            barbatos_metal_shader_strict_source,
            barbatos_metal_shader_strict_source_len,
            false,
            "strict"
        );
        if (st.lib_strict == nil) {
            st.initialized = true;
            return false;
        }

        st.lib_fast = compile_lib(
            barbatos_metal_shader_fast_source,
            barbatos_metal_shader_fast_source_len,
            true,
            "fast"
        );
        if (st.lib_fast == nil) {
            st.initialized = true;
            return false;
        }

        st.default_s = new MetalStream();
        st.default_s->queue = [st.dev newCommandQueue];
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
            rdesc.initialCapacity = 64;
            NSError* rerr = nil;
            id<MTLResidencySet> rs = [st.dev newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rs != nil) {
                [st.default_s->queue addResidencySet:rs];
                st.res_set = rs;
            }
        }
        st.initialized = true;
        return true;
    }
}

id<MTLDevice> MetalRuntime::device() {
    ensure_init();
    return state().dev;
}

id<MTLLibrary> MetalRuntime::library() {
    ensure_init();
    return state().lib_strict;
}

id<MTLBuffer> MetalRuntime::dummy_buffer() {
    ensure_init();
    return state().dummy;
}

MetalStream* MetalRuntime::default_stream() {
    ensure_init();
    return state().default_s;
}

id<MTLComputePipelineState> MetalRuntime::pipeline(const char* kernel_name) {
    if (!ensure_init()) return nil;
    auto& st = state();
    {
        std::shared_lock<std::shared_mutex> lk(st.pipe_mu);
        auto pit = st.ptr_pipelines.find(kernel_name);
        if (pit != st.ptr_pipelines.end()) return pit->second;
        auto it = st.pipelines.find(kernel_name);
        if (it != st.pipelines.end()) return it->second;
    }

    @autoreleasepool {
        NSString* name = [NSString stringWithUTF8String:kernel_name];
        id<MTLFunction> fn = [st.lib_fast newFunctionWithName:name];
        if (fn == nil) {
            fn = [st.lib_strict newFunctionWithName:name];
        }
        if (fn == nil) {
            set_error(-1, "Metal kernel function not found: %s", kernel_name);
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [st.dev newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            const char* msg = err ? err.localizedDescription.UTF8String : "unknown PSO error";
            set_error(-1, "Metal pipeline creation failed for %s: %s", kernel_name, msg);
            return nil;
        }
        std::unique_lock<std::shared_mutex> lk(st.pipe_mu);
        st.pipelines.emplace(kernel_name, pso);
        st.ptr_pipelines.emplace(kernel_name, pso);
        return pso;
    }
}

int32_t MetalRuntime::alloc_shared(size_t bytes, void** out_ptr) {
    if (!out_ptr) return set_error(-1, "alloc_shared: null out_ptr");
    if (!ensure_init()) return -1;

    size_t actual = bytes == 0 ? 16 : bytes;
    @autoreleasepool {
        id<MTLBuffer> buf = [state().dev newBufferWithLength:actual options:MTLResourceStorageModeShared];
        if (buf == nil) {
            return set_error(-1, "Metal newBufferWithLength(%zu) failed (OOM)", actual);
        }
        void* p = [buf contents];
        uintptr_t base = reinterpret_cast<uintptr_t>(p);
        AllocEntry entry;
        entry.base = base;
        entry.end = base + actual;
        entry.user_ptr = base;
        entry.buf = buf;
        entry.gpu_addr = [buf gpuAddress];

        auto& st = state();
        std::unique_lock<std::shared_mutex> lk(st.alloc_mu);
        auto it = std::lower_bound(
            st.allocs.begin(),
            st.allocs.end(),
            base,
            [](const AllocEntry& e, uintptr_t b) { return e.base < b; }
        );
        st.allocs.insert(it, std::move(entry));
        MetalStats::instance().record_alloc(st.dev);
        *out_ptr = p;
        return 0;
    }
}

int32_t MetalRuntime::alloc_mmap_file(int fd, uint64_t file_offset, size_t bytes, void** out_ptr) {
    if (!out_ptr || fd < 0 || bytes == 0) {
        return set_error(-1, "alloc_mmap_file: invalid args");
    }
    if (!ensure_init()) return -1;

    long page_sz_l = sysconf(_SC_PAGESIZE);
    size_t page_sz = page_sz_l > 0 ? static_cast<size_t>(page_sz_l) : 16384;
    uint64_t map_off = file_offset & ~(static_cast<uint64_t>(page_sz) - 1);
    size_t delta = static_cast<size_t>(file_offset - map_off);
    size_t map_len = ((delta + bytes + page_sz - 1) / page_sz) * page_sz;
    id<MTLDevice> dev = state().dev;
    if (map_len > [dev maxBufferLength]) {
        return set_error(-1, "alloc_mmap_file: map_len %zu exceeds maxBufferLength %llu",
                         map_len, static_cast<unsigned long long>([dev maxBufferLength]));
    }
    void* addr = mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(map_off));
    if (addr == MAP_FAILED) {
        return set_error(-1, "alloc_mmap_file: mmap failed");
    }
    madvise(addr, map_len, MADV_RANDOM);

    @autoreleasepool {
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:addr
                                                   length:map_len
                                                  options:MTLResourceStorageModeShared
                                              deallocator:^(void* pointer, NSUInteger length) {
                                                  munmap(pointer, length);
                                              }];
        if (buf == nil) {
            munmap(addr, map_len);
            return set_error(-1, "alloc_mmap_file: newBufferWithBytesNoCopy returned nil");
        }
        uintptr_t base = reinterpret_cast<uintptr_t>(addr);
        uintptr_t uptr = base + delta;
        AllocEntry entry;
        entry.base = base;
        entry.end = base + map_len;
        entry.user_ptr = uptr;
        entry.buf = buf;
        entry.gpu_addr = [buf gpuAddress];

        auto& st = state();
        if (@available(macOS 15.0, *)) {
            if (st.res_set != nil) {
                std::lock_guard<std::mutex> rlk(st.res_mu);
                id<MTLResidencySet> rs = (id<MTLResidencySet>)st.res_set;
                [rs addAllocation:buf];
                st.res_dirty.store(true, std::memory_order_release);
                entry.in_residency_set = true;
            }
        }
        std::unique_lock<std::shared_mutex> lk(st.alloc_mu);
        auto it = std::lower_bound(
            st.allocs.begin(),
            st.allocs.end(),
            base,
            [](const AllocEntry& e, uintptr_t b) { return e.base < b; }
        );
        st.allocs.insert(it, std::move(entry));
        MetalStats::instance().record_alloc(dev);
        *out_ptr = reinterpret_cast<void*>(uptr);
        return 0;
    }
}

int32_t MetalRuntime::alloc_mmap_expert_slab(
    int fd,
    uint64_t file_offset,
    size_t n_expert,
    size_t blob_bytes,
    void** out_ptr
) {
    if (!out_ptr || fd < 0 || n_expert == 0 || blob_bytes == 0) {
        return set_error(-1, "alloc_mmap_expert_slab: invalid args");
    }
    if (!ensure_init()) return -1;

    long page_sz_l = sysconf(_SC_PAGESIZE);
    size_t page_sz = page_sz_l > 0 ? static_cast<size_t>(page_sz_l) : 16384;
    size_t total_bytes = n_expert * blob_bytes;
    uint64_t map_off = file_offset & ~(static_cast<uint64_t>(page_sz) - 1);
    size_t delta = static_cast<size_t>(file_offset - map_off);
    size_t map_len = ((delta + total_bytes + page_sz - 1) / page_sz) * page_sz;
    void* addr = mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(map_off));
    if (addr == MAP_FAILED) {
        return set_error(-1, "alloc_mmap_expert_slab: mmap failed");
    }
    madvise(addr, map_len, MADV_RANDOM);

    id<MTLDevice> dev = state().dev;
    uintptr_t base = reinterpret_cast<uintptr_t>(addr);
    uintptr_t uptr = base + delta;

    AllocEntry entry;
    entry.base = base;
    entry.end = base + map_len;
    entry.user_ptr = uptr;
    entry.mmap_addr = addr;
    entry.mmap_len = map_len;
    entry.slab_n_expert = n_expert;
    entry.slab_blob_bytes = blob_bytes;
    entry.slab_bufs.reserve(n_expert);
    entry.slab_deltas.reserve(n_expert);
    entry.slab_gpu_addrs.reserve(n_expert);

    @autoreleasepool {
        for (size_t e = 0; e < n_expert; ++e) {
            uintptr_t ep = uptr + e * blob_bytes;
            uintptr_t ap = ep & ~(static_cast<uintptr_t>(page_sz) - 1);
            size_t edelta = static_cast<size_t>(ep - ap);
            size_t elen = ((edelta + blob_bytes + page_sz - 1) / page_sz) * page_sz;
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:reinterpret_cast<void*>(ap)
                                                     length:elen
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
            if (b == nil) {
                entry.slab_bufs.clear();
                munmap(addr, map_len);
                return set_error(-1, "alloc_mmap_expert_slab: sub-view %zu nil", e);
            }
            entry.slab_bufs.push_back(b);
            entry.slab_deltas.push_back(edelta);
            entry.slab_gpu_addrs.push_back([b gpuAddress] + edelta);
        }
    }

    auto& st = state();
    std::unique_lock<std::shared_mutex> lk(st.alloc_mu);
    auto it = std::lower_bound(
        st.allocs.begin(),
        st.allocs.end(),
        base,
        [](const AllocEntry& e, uintptr_t b) { return e.base < b; }
    );
    st.allocs.insert(it, std::move(entry));
    MetalStats::instance().record_alloc(dev);
    *out_ptr = reinterpret_cast<void*>(uptr);
    return 0;
}

int32_t MetalRuntime::free_shared(void* ptr) {
    if (!ptr) return 0;
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    auto& st = state();
    std::unique_lock<std::shared_mutex> lk(st.alloc_mu);
    auto it = std::upper_bound(
        st.allocs.begin(),
        st.allocs.end(),
        addr,
        [](uintptr_t a, const AllocEntry& e) { return a < e.base; }
    );
    if (it != st.allocs.begin()) {
        --it;
        if (it->user_ptr == addr) {
            void* m_addr = it->mmap_addr;
            size_t m_len = it->mmap_len;
            id<MTLBuffer> res_rm = it->in_residency_set ? it->buf : nil;
            it->slab_bufs.clear();
            st.allocs.erase(it);
            lk.unlock();
            if (res_rm != nil) {
                if (@available(macOS 15.0, *)) {
                    if (st.res_set != nil) {
                        std::lock_guard<std::mutex> rlk(st.res_mu);
                        id<MTLResidencySet> rs = (id<MTLResidencySet>)st.res_set;
                        [rs removeAllocation:res_rm];
                        [rs commit];
                    }
                }
            }
            if (m_addr && m_len > 0) {
                munmap(m_addr, m_len);
            }
            return 0;
        }
    }
    return set_error(-1, "free_shared: unknown pointer %p", ptr);
}

bool MetalRuntime::resolve(const void* ptr, BufferSlice* out) {
    if (!ptr || !out) return false;
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    auto& st = state();
    std::shared_lock<std::shared_mutex> lk(st.alloc_mu);
    auto it = std::upper_bound(
        st.allocs.begin(),
        st.allocs.end(),
        addr,
        [](uintptr_t a, const AllocEntry& e) { return a < e.base; }
    );
    if (it == st.allocs.begin()) return false;
    --it;
    if (addr >= it->base && addr < it->end) {
        if (it->slab_blob_bytes > 0 && addr >= it->user_ptr) {
            size_t rel = static_cast<size_t>(addr - it->user_ptr);
            size_t e = rel / it->slab_blob_bytes;
            size_t in_e = rel % it->slab_blob_bytes;
            if (e < it->slab_n_expert) {
                out->buf = it->slab_bufs[e];
                out->offset = static_cast<NSUInteger>(it->slab_deltas[e] + in_e);
                out->gpu_addr = it->slab_gpu_addrs[e] + in_e;
                out->remaining = it->slab_blob_bytes - in_e;
                return true;
            }
            return false;
        }
        NSUInteger off = static_cast<NSUInteger>(addr - it->base);
        out->buf = it->buf;
        out->offset = off;
        out->gpu_addr = it->gpu_addr + off;
        out->remaining = static_cast<size_t>(it->end - addr);
        return true;
    }
    return false;
}

bool MetalRuntime::is_expert_slab_ptr(const void* ptr) {
    if (!ptr) return false;
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    auto& st = state();
    std::shared_lock<std::shared_mutex> lk(st.alloc_mu);
    auto it = std::upper_bound(
        st.allocs.begin(),
        st.allocs.end(),
        addr,
        [](uintptr_t a, const AllocEntry& e) { return a < e.base; }
    );
    if (it == st.allocs.begin()) return false;
    --it;
    return (addr >= it->base && addr < it->end && it->slab_n_expert > 1 && it->slab_blob_bytes > 0);
}

bool MetalRuntime::resolve_or_dummy(const void* ptr, BufferSlice* out) {
    if (!ptr) {
        id<MTLBuffer> d = dummy_buffer();
        out->buf = d;
        out->offset = 0;
        out->gpu_addr = [d gpuAddress];
        out->remaining = 256;
        return true;
    }
    return resolve(ptr, out);
}

id<MTLBuffer> MetalRuntime::ensure_moe_workspace(size_t bytes) {
    if (!ensure_init()) return nil;
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.moe_ws_mu);
    if (st.moe_ws_buf != nil && st.moe_ws_bytes >= bytes) {
        return st.moe_ws_buf;
    }
    size_t alloc_sz = std::max<size_t>(bytes, 256 * 1024);
    @autoreleasepool {
        id<MTLBuffer> b = [st.dev newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
        if (b == nil) {
            set_error(-1, "ensure_moe_workspace(%zu): Metal allocation failed", alloc_sz);
            return nil;
        }
        st.moe_ws_buf = b;
        st.moe_ws_bytes = alloc_sz;
        return b;
    }
}

bool MetalRuntime::resolve_ptr_array(
    const uint64_t* host_readable_ptrs,
    int32_t count,
    std::vector<uint64_t>& out_gpu_addrs,
    std::vector<id<MTLBuffer>>& out_unique_bufs,
    const int32_t* active_ids,
    int32_t n_active
) {
    out_gpu_addrs.resize(count);
    out_unique_bufs.clear();

    bool filter_active = (active_ids != nullptr && n_active > 0);
    uint8_t active_mask[512];
    std::vector<uint8_t> active_vec;
    uint8_t* is_active = nullptr;
    if (filter_active) {
        if (count <= 512) {
            std::memset(active_mask, 0, static_cast<size_t>(count));
            is_active = active_mask;
        } else {
            active_vec.assign(static_cast<size_t>(count), 0);
            is_active = active_vec.data();
        }
        for (int32_t a = 0; a < n_active; ++a) {
            int32_t id = active_ids[a];
            if (id >= 0 && id < count) {
                is_active[id] = 1;
            }
        }
    }

    auto& st = state();
    std::shared_lock<std::shared_mutex> lk(st.alloc_mu);

    const AllocEntry* cached = nullptr;
    uintptr_t seen_small[16];
    int32_t seen_small_cnt = 0;
    std::unordered_set<uintptr_t> seen_large;

    auto record_unique = [&](id<MTLBuffer> buf) {
        uintptr_t key = reinterpret_cast<uintptr_t>((__bridge void*)buf);
        if (seen_large.empty()) {
            for (int32_t k = 0; k < seen_small_cnt; ++k) {
                if (seen_small[k] == key) return;
            }
            if (seen_small_cnt < 16) {
                seen_small[seen_small_cnt++] = key;
                out_unique_bufs.push_back(buf);
                return;
            }
            seen_large.reserve(32);
            for (int32_t k = 0; k < seen_small_cnt; ++k) {
                seen_large.insert(seen_small[k]);
            }
        }
        if (seen_large.insert(key).second) {
            out_unique_bufs.push_back(buf);
        }
    };

    for (int32_t i = 0; i < count; ++i) {
        uintptr_t addr = static_cast<uintptr_t>(host_readable_ptrs[i]);
        if (addr == 0) {
            out_gpu_addrs[i] = 0;
            continue;
        }
        const AllocEntry* entry = cached;
        if (!(entry != nullptr && addr >= entry->base && addr < entry->end)) {
            auto it = std::upper_bound(
                st.allocs.begin(),
                st.allocs.end(),
                addr,
                [](uintptr_t a, const AllocEntry& e) { return a < e.base; }
            );
            if (it == st.allocs.begin()) {
                set_error(-1, "resolve_ptr_array: pointer %d (%p) not in Metal allocation table", i, reinterpret_cast<const void*>(addr));
                return false;
            }
            --it;
            if (!(addr >= it->base && addr < it->end)) {
                set_error(-1, "resolve_ptr_array: pointer %d (%p) not in Metal allocation table", i, reinterpret_cast<const void*>(addr));
                return false;
            }
            entry = &(*it);
            cached = entry;
        }

        id<MTLBuffer> buf = nil;
        uint64_t gpu_addr = 0;
        if (entry->slab_blob_bytes > 0 && addr >= entry->user_ptr) {
            size_t rel = static_cast<size_t>(addr - entry->user_ptr);
            size_t e = rel / entry->slab_blob_bytes;
            size_t in_e = rel % entry->slab_blob_bytes;
            if (e >= entry->slab_n_expert) {
                set_error(-1, "resolve_ptr_array: expert slab index %zu out of bounds", e);
                return false;
            }
            buf = entry->slab_bufs[e];
            gpu_addr = entry->slab_gpu_addrs[e] + in_e;
        } else {
            NSUInteger off = static_cast<NSUInteger>(addr - entry->base);
            buf = entry->buf;
            gpu_addr = entry->gpu_addr + off;
        }
        out_gpu_addrs[i] = gpu_addr;
        if (!entry->in_residency_set && (!filter_active || is_active[i])) {
            record_unique(buf);
        }
    }
    return true;
}

MetalStream* unwrap_stream(void* stream) {
    if (stream) return reinterpret_cast<MetalStream*>(stream);
    return MetalRuntime::instance().default_stream();
}

static MetalStream* resolve_capture_stream(MetalStream* s) {
    MetalStream* redir = s->capture_redirect.load(std::memory_order_acquire);
    return redir ? redir : s;
}

int32_t dispatch_kernel(
    void* stream,
    const char* kernel_name,
    MTLSize grid_groups,
    MTLSize tg_threads,
    const std::vector<MetalArg>& args,
    const std::vector<id<MTLBuffer>>& extra_read_resources,
    NSUInteger threadgroup_mem_bytes,
    const std::vector<id<MTLBuffer>>& extra_rw_resources
) {
    if (grid_groups.width == 0 || grid_groups.height == 0 || grid_groups.depth == 0) return 0;
    id<MTLComputePipelineState> pso = MetalRuntime::instance().pipeline(kernel_name);
    if (pso == nil) return -1;

    MetalStream* s = resolve_capture_stream(unwrap_stream(stream));
    std::lock_guard<std::mutex> lk(s->mu);
    if (s->capturing) {
        RecordedOp op;
        op.kind = RecordedOp::Kind::Compute;
        op.pso = pso;
        op.grid_groups = grid_groups;
        op.tg_threads = tg_threads;
        op.args = args;
        op.extra_ro = extra_read_resources;
        op.extra_rw = extra_rw_resources;
        op.tg_mem_bytes = threadgroup_mem_bytes;
        s->captured_ops.push_back(std::move(op));
        return 0;
    }
    @autoreleasepool {
        auto& ms = MetalStats::instance();
        if (ms.per_kernel) {
            s->flush_locked();
            int32_t rc = s->encode_compute_locked(pso, grid_groups, tg_threads, args, extra_read_resources, extra_rw_resources, threadgroup_mem_bytes);
            if (rc != 0) return rc;
            std::string kname(kernel_name);
            s->end_encoders_locked();
            id<MTLCommandBuffer> cb = s->active_cmd;
            s->active_cmd = nil;
            if (cb != nil) {
                [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
                    double gs = c.GPUStartTime, ge = c.GPUEndTime;
                    uint64_t ns = (ge > gs) ? static_cast<uint64_t>((ge - gs) * 1e9) : 0;
                    auto& st = MetalStats::instance();
                    std::lock_guard<std::mutex> klk(st.kmu);
                    auto& ks = st.kstats[kname];
                    ks.calls += 1;
                    ks.gpu_ns += ns;
                }];
                [cb commit];
                s->last_committed = cb;
            }
        } else {
            int32_t rc = s->encode_compute_locked(pso, grid_groups, tg_threads, args, extra_read_resources, extra_rw_resources, threadgroup_mem_bytes);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

int32_t dispatch_kernel_indirect(
    void* stream,
    const char* kernel_name,
    id<MTLBuffer> indirect_buf,
    NSUInteger indirect_offset,
    MTLSize tg_threads,
    const std::vector<MetalArg>& args,
    const std::vector<id<MTLBuffer>>& extra_read_resources,
    NSUInteger threadgroup_mem_bytes,
    const std::vector<id<MTLBuffer>>& extra_rw_resources
) {
    if (indirect_buf == nil) return set_error(-1, "dispatch_kernel_indirect: null indirect_buf");
    id<MTLComputePipelineState> pso = MetalRuntime::instance().pipeline(kernel_name);
    if (pso == nil) return -1;

    MetalStream* s = resolve_capture_stream(unwrap_stream(stream));
    std::lock_guard<std::mutex> lk(s->mu);
    if (s->capturing) {
        RecordedOp op;
        op.kind = RecordedOp::Kind::ComputeIndirect;
        op.pso = pso;
        op.indirect_buf = indirect_buf;
        op.indirect_off = indirect_offset;
        op.tg_threads = tg_threads;
        op.args = args;
        op.extra_ro = extra_read_resources;
        op.extra_rw = extra_rw_resources;
        op.tg_mem_bytes = threadgroup_mem_bytes;
        s->captured_ops.push_back(std::move(op));
        return 0;
    }
    @autoreleasepool {
        s->encode_compute_indirect_locked(pso, indirect_buf, indirect_offset, tg_threads, args, extra_read_resources, extra_rw_resources, threadgroup_mem_bytes);
    }
    return 0;
}

int32_t stream_blit_copy(void* stream, const BufferSlice& dst, const BufferSlice& src, size_t bytes) {
    if (bytes == 0) return 0;
    MetalStream* s = resolve_capture_stream(unwrap_stream(stream));
    std::lock_guard<std::mutex> lk(s->mu);
    if (s->capturing) {
        RecordedOp op;
        op.kind = RecordedOp::Kind::BlitCopy;
        op.dst_buf = dst.buf;
        op.dst_off = dst.offset;
        op.src_buf = src.buf;
        op.src_off = src.offset;
        op.bytes = bytes;
        s->captured_ops.push_back(std::move(op));
        return 0;
    }
    @autoreleasepool {
        s->encode_blit_copy_locked(dst.buf, dst.offset, src.buf, src.offset, bytes);
    }
    return 0;
}

int32_t stream_blit_fill(void* stream, const BufferSlice& dst, uint8_t value, size_t bytes) {
    if (bytes == 0) return 0;
    MetalStream* s = resolve_capture_stream(unwrap_stream(stream));
    std::lock_guard<std::mutex> lk(s->mu);
    if (s->capturing) {
        RecordedOp op;
        op.kind = RecordedOp::Kind::BlitFill;
        op.dst_buf = dst.buf;
        op.dst_off = dst.offset;
        op.fill_val = value;
        op.bytes = bytes;
        s->captured_ops.push_back(std::move(op));
        return 0;
    }
    @autoreleasepool {
        s->encode_blit_fill_locked(dst.buf, dst.offset, value, bytes);
    }
    return 0;
}

int32_t stream_sync_internal(void* stream) {
    MetalStream* s = unwrap_stream(stream);
    std::lock_guard<std::mutex> lk(s->mu);
    @autoreleasepool {
        return s->sync_locked();
    }
}

int32_t stream_sync_if_h2d_pending(void* stream, const void* ptr) {
    if (!ptr) return 0;
    MetalStream* s = unwrap_stream(stream);
    std::lock_guard<std::mutex> lk(s->mu);
    bool pending = (s->h2d_pending_dsts.find(ptr) != s->h2d_pending_dsts.end());
    if (!pending && !s->h2d_pending_bufs.empty()) {
        BufferSlice ps;
        if (MetalRuntime::instance().resolve(ptr, &ps)) {
            pending = (s->h2d_pending_bufs.find((__bridge const void*)ps.buf) != s->h2d_pending_bufs.end());
        }
    }
    if (!pending) return 0;
    @autoreleasepool {
        return s->sync_locked();
    }
}

bool is_stream_capturing(void* stream) {
    MetalStream* s = resolve_capture_stream(unwrap_stream(stream));
    std::lock_guard<std::mutex> lk(s->mu);
    return s->capturing;
}

} // namespace barbatos_metal

using namespace barbatos_metal;

extern "C" {

int32_t barbatos_cuda_device_count(void) {
    return MetalRuntime::instance().ensure_init() ? 1 : 0;
}

int32_t barbatos_cuda_init(int32_t device_id, BarbatosGpuInfo* out_info) {
    if (device_id != 0) {
        return set_error(-1, "Metal backend only supports device_id=0 (got %d)", device_id);
    }
    if (!MetalRuntime::instance().ensure_init()) return -1;
    id<MTLDevice> dev = MetalRuntime::instance().device();
    uint64_t free_b = 0, total_b = 0;
    query_macos_mem(dev, &free_b, &total_b);

    if (out_info) {
        std::memset(out_info, 0, sizeof(*out_info));
        out_info->device_id = 0;
        int32_t fam = 8;
        if (@available(macOS 14.0, *)) {
            if ([dev supportsFamily:MTLGPUFamilyApple9]) fam = 9;
        }
        out_info->compute_major = fam;
        out_info->compute_minor = 0;
        out_info->total_vram_bytes = total_b;
        out_info->free_vram_bytes = free_b;
        const char* name = dev.name ? dev.name.UTF8String : "Apple Silicon Metal";
        std::strncpy(out_info->name, name, sizeof(out_info->name) - 1);
    }
    return 0;
}

int32_t barbatos_cuda_mem_info(int32_t device_id, uint64_t* out_free, uint64_t* out_total) {
    if (device_id != 0) {
        return set_error(-1, "Metal backend only supports device_id=0 (got %d)", device_id);
    }
    if (!MetalRuntime::instance().ensure_init()) return -1;
    query_macos_mem(MetalRuntime::instance().device(), out_free, out_total);
    return 0;
}

int32_t barbatos_cuda_stream_create(void** out_stream) {
    if (!out_stream) return set_error(-1, "stream_create: null out_stream");
    if (!MetalRuntime::instance().ensure_init()) return -1;
    @autoreleasepool {
        auto* s = new MetalStream();
        s->queue = [MetalRuntime::instance().device() newCommandQueue];
        if (s->queue == nil) {
            delete s;
            return set_error(-1, "newCommandQueue returned nil");
        }
        if (@available(macOS 15.0, *)) {
            auto& st = state();
            if (st.res_set != nil) {
                [s->queue addResidencySet:(id<MTLResidencySet>)st.res_set];
            }
        }
        *out_stream = reinterpret_cast<void*>(s);
        return 0;
    }
}

int32_t barbatos_cuda_stream_destroy(void* stream) {
    if (!stream) return 0;
    auto* s = reinterpret_cast<MetalStream*>(stream);
    {
        std::lock_guard<std::mutex> lk(s->mu);
        @autoreleasepool {
            s->sync_locked();
        }
    }
    delete s;
    return 0;
}

int32_t barbatos_cuda_stream_sync(void* stream) {
    return stream_sync_internal(stream);
}

int32_t barbatos_cuda_malloc(void** out_ptr, size_t bytes) {
    return MetalRuntime::instance().alloc_shared(bytes, out_ptr);
}

int32_t barbatos_metal_mmap_file_buf(int32_t fd, uint64_t file_offset, size_t bytes, void** out_ptr) {
    return MetalRuntime::instance().alloc_mmap_file(fd, file_offset, bytes, out_ptr);
}

int32_t barbatos_metal_mmap_expert_slab(
    int32_t fd,
    uint64_t file_offset,
    size_t n_expert,
    size_t blob_bytes,
    void** out_ptr
) {
    return MetalRuntime::instance().alloc_mmap_expert_slab(fd, file_offset, n_expert, blob_bytes, out_ptr);
}

int32_t barbatos_cuda_free(void* ptr) {
    return MetalRuntime::instance().free_shared(ptr);
}

int32_t barbatos_cuda_malloc_pinned(void** out_ptr, size_t bytes) {
    return MetalRuntime::instance().alloc_shared(bytes, out_ptr);
}

int32_t barbatos_cuda_free_pinned(void* ptr) {
    return MetalRuntime::instance().free_shared(ptr);
}

int32_t barbatos_cuda_memset_async(void* ptr, int32_t value, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    BufferSlice dst;
    if (!MetalRuntime::instance().resolve(ptr, &dst)) {
        return set_error(-1, "memset_async: pointer %p not tracked", ptr);
    }
    return stream_blit_fill(stream, dst, static_cast<uint8_t>(value & 0xFF), bytes);
}

int32_t barbatos_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice dst_s, src_s;
    if (!rt.resolve(dst, &dst_s)) {
        return set_error(-1, "memcpy_h2d_async: dst %p not tracked", dst);
    }
    if (rt.resolve(src, &src_s)) {
        MetalStream* s = resolve_capture_stream(unwrap_stream(stream));
        {
            std::lock_guard<std::mutex> lk(s->mu);
            if (!s->capturing && s->active_cmd == nil && s->last_committed == nil) {
                std::memcpy(dst, src, bytes);
                return 0;
            }
            if (!s->capturing) {
                s->h2d_pending_dsts.insert(dst);
                s->h2d_pending_bufs.insert((__bridge const void*)dst_s.buf);
            }
        }
        return stream_blit_copy(stream, dst_s, src_s, bytes);
    }
    // Untracked host source: if GPU is already idle just memcpy; otherwise stage small H2D
    // inline via the per-stream ring buffer + blit encoder (ZERO GPU sync / pipeline bubble!).
    MetalStream* s = unwrap_stream(stream);
    std::lock_guard<std::mutex> lk(s->mu);
    if (!s->capturing) {
        if (s->active_cmd == nil && s->last_committed == nil) {
            std::memcpy(dst, src, bytes);
            return 0;
        }
        if (bytes <= 256 * 1024) {
            @autoreleasepool {
                if (s->h2d_ring == nil) {
                    s->h2d_ring = [rt.device() newBufferWithLength:MetalStream::kH2DRingBytes
                                                           options:MTLResourceStorageModeShared];
                    s->h2d_ring_ptr = s->h2d_ring ? static_cast<uint8_t*>([s->h2d_ring contents]) : nullptr;
                    s->h2d_ring_off = 0;
                }
                size_t aligned = (bytes + 15) & ~size_t(15);
                if (s->h2d_ring != nil && s->h2d_ring_off + aligned <= MetalStream::kH2DRingBytes) {
                    size_t off = s->h2d_ring_off;
                    s->h2d_ring_off += aligned;
                    std::memcpy(s->h2d_ring_ptr + off, src, bytes);
                    s->h2d_pending_dsts.insert(dst);
                    s->h2d_pending_bufs.insert((__bridge const void*)dst_s.buf);
                    s->encode_blit_copy_locked(dst_s.buf, dst_s.offset, s->h2d_ring, off, bytes);
                    return 0;
                }
            }
        }
    }
    @autoreleasepool {
        int32_t rc = s->sync_locked();
        if (rc != 0) return rc;
    }
    std::memcpy(dst, src, bytes);
    return 0;
}

int32_t barbatos_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice dst_s, src_s;
    if (!rt.resolve(src, &src_s)) {
        return set_error(-1, "memcpy_d2h_async: src %p not tracked", src);
    }
    if (rt.resolve(dst, &dst_s)) {
        return stream_blit_copy(stream, dst_s, src_s, bytes);
    }
    int32_t rc = stream_sync_internal(stream);
    if (rc != 0) return rc;
    std::memcpy(dst, src, bytes);
    return 0;
}

int32_t barbatos_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice dst_s, src_s;
    if (!rt.resolve(dst, &dst_s) || !rt.resolve(src, &src_s)) {
        return set_error(-1, "memcpy_d2d_async: untracked pointer dst=%p src=%p", dst, src);
    }
    // Handle overlapping copy within the same buffer safely.
    if (dst_s.buf == src_s.buf) {
        NSUInteger d0 = dst_s.offset, d1 = dst_s.offset + bytes;
        NSUInteger s0 = src_s.offset, s1 = src_s.offset + bytes;
        if (d0 < s1 && s0 < d1) {
            int32_t rc = stream_sync_internal(stream);
            if (rc != 0) return rc;
            std::memmove(dst, src, bytes);
            return 0;
        }
    }
    return stream_blit_copy(stream, dst_s, src_s, bytes);
}

const char* barbatos_cuda_last_error(void) {
    return last_error();
}

int32_t barbatos_cuda_vec_add_f32(const float* a, const float* b, float* out, int32_t n, void* stream) {
    if (n <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sa, sb, so;
    if (!rt.resolve(a, &sa) || !rt.resolve(b, &sb) || !rt.resolve(out, &so)) {
        return set_error(-1, "vec_add_f32: untracked pointer");
    }
    uint32_t threads = 256;
    uint32_t groups = (static_cast<uint32_t>(n) + threads - 1) / threads;
    return dispatch_kernel(
        stream,
        "vec_add_f32_kernel",
        MTLSizeMake(groups, 1, 1),
        MTLSizeMake(threads, 1, 1),
        {
            MetalArg::buffer(0, sa),
            MetalArg::buffer(1, sb),
            MetalArg::buffer(2, so),
            MetalArg::value(3, n),
        }
    );
}

int32_t barbatos_argmax_f32(const float* logits, int32_t* out_ids, int32_t rows, int32_t vocab, void* stream) {
    if (rows <= 0 || vocab <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sl, so;
    if (!rt.resolve(logits, &sl) || !rt.resolve(out_ids, &so)) {
        return set_error(-1, "argmax_f32: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "argmax_f32_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sl),
            MetalArg::buffer(1, so),
            MetalArg::value(2, vocab),
        }
    );
}

int32_t barbatos_sample_gumbel_f32(
    const float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    const void* sample_params_dev,
    void* stream
) {
    if (rows <= 0 || vocab <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sl, so, sp;
    if (!rt.resolve(logits, &sl) || !rt.resolve(out_ids, &so) || !rt.resolve_or_dummy(sample_params_dev, &sp)) {
        return set_error(-1, "sample_gumbel_f32: untracked pointer");
    }
    uint32_t has_params = sample_params_dev ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "sample_gumbel_f32_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sl),
            MetalArg::buffer(1, so),
            MetalArg::buffer(2, sp),
            MetalArg::value(3, vocab),
            MetalArg::value(4, has_params),
        }
    );
}

int32_t barbatos_sample_topkp_f32(
    const float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    const void* params_dev,
    void* stream
) {
    if (rows <= 0 || vocab <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sl, so, sp;
    if (!rt.resolve(logits, &sl) || !rt.resolve(out_ids, &so) || !rt.resolve_or_dummy(params_dev, &sp)) {
        return set_error(-1, "sample_topkp_f32: untracked pointer");
    }
    uint32_t has_params = params_dev ? 1u : 0u;
    return dispatch_kernel(
        stream,
        "sample_topkp_f32_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sl),
            MetalArg::buffer(1, so),
            MetalArg::buffer(2, sp),
            MetalArg::value(3, vocab),
            MetalArg::value(4, has_params),
        }
    );
}

int32_t barbatos_apply_penalties_f32(
    float* logits,
    int32_t rows,
    int32_t vocab,
    const void* descs_dev,
    const int32_t* token_ids_dev,
    const uint16_t* token_counts_dev,
    void* stream
) {
    if (rows <= 0 || vocab <= 0 || !descs_dev || !token_ids_dev || !token_counts_dev) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sl, sd, si, sc;
    if (!rt.resolve(logits, &sl) || !rt.resolve(descs_dev, &sd) ||
        !rt.resolve(token_ids_dev, &si) || !rt.resolve(token_counts_dev, &sc)) {
        return set_error(-1, "apply_penalties_f32: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "apply_penalties_f32_kernel",
        MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sl),
            MetalArg::buffer(1, sd),
            MetalArg::buffer(2, si),
            MetalArg::buffer(3, sc),
            MetalArg::value(4, vocab),
        }
    );
}

int32_t barbatos_graph_begin_capture(void* stream) {
    MetalStream* s = unwrap_stream(stream);
    std::lock_guard<std::mutex> lk(s->mu);
    if (s->capturing) return set_error(-1, "graph_begin_capture: already capturing");
    s->capturing = true;
    s->captured_ops.clear();
    return 0;
}

int32_t barbatos_graph_end_capture(void* stream, void** out_exec) {
    if (!out_exec) return set_error(-1, "graph_end_capture: null out_exec");
    MetalStream* s = unwrap_stream(stream);
    std::lock_guard<std::mutex> lk(s->mu);
    if (!s->capturing) return set_error(-1, "graph_end_capture: not capturing");
    s->capturing = false;
    auto* exec = new MetalGraphExec();
    exec->ops = std::move(s->captured_ops);
    s->captured_ops.clear();
    *out_exec = reinterpret_cast<void*>(exec);
    return 0;
}

int32_t barbatos_graph_launch(void* exec, void* stream) {
    if (!exec) return set_error(-1, "graph_launch: null exec");
    auto* g = reinterpret_cast<MetalGraphExec*>(exec);
    MetalStream* s = resolve_capture_stream(unwrap_stream(stream));
    std::lock_guard<std::mutex> lk(s->mu);
    if (s->capturing) {
        s->captured_ops.insert(s->captured_ops.end(), g->ops.begin(), g->ops.end());
        return 0;
    }
    @autoreleasepool {
        for (const auto& op : g->ops) {
            if (op.kind == RecordedOp::Kind::Compute) {
                int32_t rc = s->encode_compute_locked(op.pso, op.grid_groups, op.tg_threads, op.args, op.extra_ro, op.extra_rw, op.tg_mem_bytes);
                if (rc != 0) return rc;
            } else if (op.kind == RecordedOp::Kind::ComputeIndirect) {
                s->encode_compute_indirect_locked(op.pso, op.indirect_buf, op.indirect_off, op.tg_threads, op.args, op.extra_ro, op.extra_rw, op.tg_mem_bytes);
            } else if (op.kind == RecordedOp::Kind::BlitCopy) {
                s->encode_blit_copy_locked(op.dst_buf, op.dst_off, op.src_buf, op.src_off, op.bytes);
            } else if (op.kind == RecordedOp::Kind::BlitFill) {
                s->encode_blit_fill_locked(op.dst_buf, op.dst_off, op.fill_val, op.bytes);
            }
        }
    }
    return 0;
}

int32_t barbatos_graph_destroy(void* exec) {
    if (!exec) return 0;
    delete reinterpret_cast<MetalGraphExec*>(exec);
    return 0;
}

int32_t barbatos_cuda_event_create(void** out_event) {
    if (!out_event) return set_error(-1, "event_create: null out_event");
    *out_event = reinterpret_cast<void*>(new MetalEvent());
    return 0;
}

int32_t barbatos_cuda_event_create_notiming(void** out_event) {
    return barbatos_cuda_event_create(out_event);
}

int32_t barbatos_cuda_event_destroy(void* event) {
    if (!event) return 0;
    delete reinterpret_cast<MetalEvent*>(event);
    return 0;
}

int32_t barbatos_cuda_event_record(void* event, void* stream) {
    if (!event) return set_error(-1, "event_record: null event");
    auto* ev = reinterpret_cast<MetalEvent*>(event);
    MetalStream* raw_s = unwrap_stream(stream);
    // If this stream was temporarily redirected into a capturing stream via stream_wait_event,
    // propagate the capture owner onto `event` and clear the redirect on join!
    MetalStream* redir = raw_s->capture_redirect.exchange(nullptr, std::memory_order_acq_rel);
    if (redir != nullptr) {
        std::lock_guard<std::mutex> elk(ev->mu);
        ev->capture_owner = redir;
        ev->cmd = nil;
        ev->fallback_sec = monotonic_seconds();
        return 0;
    }

    id<MTLCommandBuffer> cmd = nil;
    id<MTLEvent> mtl_ev = nil;
    uint64_t val = 0;
    {
        std::lock_guard<std::mutex> lk(raw_s->mu);
        if (raw_s->capturing) {
            std::lock_guard<std::mutex> elk(ev->mu);
            ev->capture_owner = raw_s;
            ev->cmd = nil;
            ev->fallback_sec = monotonic_seconds();
            return 0;
        }
        @autoreleasepool {
            {
                std::lock_guard<std::mutex> elk(ev->mu);
                if (ev->mtl_event == nil && MetalRuntime::instance().device() != nil) {
                    ev->mtl_event = [MetalRuntime::instance().device() newEvent];
                }
                mtl_ev = ev->mtl_event;
                val = ++ev->signal_val;
            }
            if (mtl_ev != nil) {
                raw_s->end_encoders_locked();
                id<MTLCommandBuffer> cb = raw_s->ensure_cmd_locked();
                [cb encodeSignalEvent:mtl_ev value:val];
            }
            cmd = raw_s->flush_locked();
        }
    }
    std::lock_guard<std::mutex> elk(ev->mu);
    ev->capture_owner = nullptr;
    ev->cmd = cmd;
    ev->fallback_sec = monotonic_seconds();
    return 0;
}

int32_t barbatos_cuda_stream_wait_event(void* stream, void* event) {
    if (!event) return set_error(-1, "stream_wait_event: null event");
    auto* ev = reinterpret_cast<MetalEvent*>(event);
    MetalStream* s = unwrap_stream(stream);

    MetalStream* cap_owner = nullptr;
    id<MTLEvent> mtl_ev = nil;
    uint64_t val = 0;
    {
        std::lock_guard<std::mutex> elk(ev->mu);
        cap_owner = ev->capture_owner;
        mtl_ev = ev->mtl_event;
        val = ev->signal_val;
        if (cap_owner == s) {
            ev->capture_owner = nullptr;
        }
    }
    if (cap_owner != nullptr) {
        if (cap_owner != s) {
            // Forked side stream joins the capturing stream's op list cleanly.
            s->capture_redirect.store(cap_owner, std::memory_order_release);
        }
        return 0;
    }
    if (mtl_ev != nil && val > 0) {
        std::lock_guard<std::mutex> lk(s->mu);
        @autoreleasepool {
            s->end_encoders_locked();
            id<MTLCommandBuffer> cb = s->ensure_cmd_locked();
            [cb encodeWaitForEvent:mtl_ev value:val];
        }
    }
    return 0;
}

int32_t barbatos_cuda_set_l2_persist(void* stream, void* base_ptr, size_t num_bytes, float hit_ratio) {
    (void)stream;
    (void)base_ptr;
    (void)num_bytes;
    (void)hit_ratio;
    return 0;
}

int32_t barbatos_cuda_set_l2_persist_limit(size_t bytes) {
    (void)bytes;
    return 0;
}

int32_t barbatos_cuda_event_elapsed_ms(float* out_ms, void* start_event, void* end_event) {
    if (!out_ms || !start_event || !end_event) {
        return set_error(-1, "event_elapsed_ms: null argument");
    }
    auto* s_ev = reinterpret_cast<MetalEvent*>(start_event);
    auto* e_ev = reinterpret_cast<MetalEvent*>(end_event);
    auto get_ts = [](MetalEvent* ev) -> double {
        id<MTLCommandBuffer> cmd = nil;
        double fb = 0.0;
        {
            std::lock_guard<std::mutex> lk(ev->mu);
            cmd = ev->cmd;
            fb = ev->fallback_sec;
        }
        if (cmd != nil) {
            [cmd waitUntilCompleted];
            double gpu_end = cmd.GPUEndTime;
            if (gpu_end > 0.0) return gpu_end;
        }
        return fb;
    };
    double t0 = get_ts(s_ev);
    double t1 = get_ts(e_ev);
    *out_ms = static_cast<float>((t1 - t0) * 1000.0);
    return 0;
}

int32_t barbatos_contrastive_blend_f32(float* dst_logits, const float* early_logits, int32_t n, float alpha, void* stream) {
    if (n <= 0) return 0;
    auto& rt = MetalRuntime::instance();
    BufferSlice sd, se;
    if (!rt.resolve(dst_logits, &sd) || !rt.resolve(early_logits, &se)) {
        return set_error(-1, "contrastive_blend_f32: untracked pointer");
    }
    return dispatch_kernel(
        stream,
        "contrastive_blend_f32_kernel",
        MTLSizeMake(1, 1, 1),
        MTLSizeMake(256, 1, 1),
        {
            MetalArg::buffer(0, sd),
            MetalArg::buffer(1, se),
            MetalArg::value(2, n),
            MetalArg::value(3, alpha),
        }
    );
}

void barbatos_set_moe_m_tile(int32_t m_tile) {
    g_moe_m_tile.store(m_tile, std::memory_order_relaxed);
}

void barbatos_set_qsa_split_k(int32_t split_k) {
    int32_t clamped = split_k <= 0 ? 0 : (split_k <= 8 ? 8 : (split_k <= 16 ? 16 : (split_k <= 32 ? 32 : 64)));
    g_qsa_split_k.store(clamped, std::memory_order_relaxed);
}

void barbatos_set_qsa_radix_decode(int32_t enabled) {
    (void)enabled;
}

void barbatos_qwen4_qsa_scratch_sel_layout(size_t* row_stride, size_t* off_sel_blk, size_t* off_sel_cnt) {
    if (row_stride) *row_stride = 1536u * 1024u;
    if (off_sel_blk) *off_sel_blk = 0;
    if (off_sel_cnt) *off_sel_cnt = 0;
}

} // extern "C"
