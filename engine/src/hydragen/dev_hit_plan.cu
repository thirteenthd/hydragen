// engine/src/hydragen/dev_hit_plan.cu - M7-B / M9-C / M15 1-warp device hit-plan + conditional signal kernel.
//
// ONE warp, deterministic, zero atomics, zero spin-waits, zero dynamic memory: 100 pct CUDA-graph capturable.
// Shared memory: s_ids[160] + s_grp[160] = 1,280 B (covers T=1..16, K up to 10).
#include "hydragen/dev_hit_plan.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace hydragen {
namespace {

constexpr int kMaxEntries = kDevHitPlanMaxEntries;

__device__ __forceinline__ int build_plan_warp(const int32_t* __restrict__ ids,
                                               const int32_t* __restrict__ res_layer,
                                               unsigned long long cache_base,
                                               const uint64_t* __restrict__ slot_off,
                                               int n_tok, int K, int n_expert, int cap,
                                               int32_t* __restrict__ plan, int ptr_off,
                                               int32_t* __restrict__ all_hit_flag) {
    __shared__ int32_t s_ids[kMaxEntries];
    __shared__ int32_t s_grp[kMaxEntries];
    const int n = n_tok * K;
    const int lane = (int) threadIdx.x;
    for (int r = lane; r < n; r += 32) s_ids[r] = ids[r];
    __syncwarp();
    if (lane != 0) return -1;
    int ng = 0;
    for (int r = 0; r < n; ++r) {
        const int32_t e = s_ids[r];
        if (e < 0 || e >= n_expert) continue;
        if (res_layer[e] < 0) continue;
        int q = 0;
        while (q < ng && s_grp[q] != e) ++q;
        if (q == ng) s_grp[ng++] = e;
    }
    int32_t* cnt = plan;
    int32_t* gs = plan + 4;
    int32_t* dst = plan + 4 + (cap + 1);
    int32_t* tok = dst + cap;
    unsigned long long* gp = (unsigned long long*) (plan + ptr_off);
    int ne = 0;
    for (int q = 0; q < ng; ++q) {
        gs[q] = ne;
        for (int r = 0; r < n; ++r) {
            if (s_ids[r] != s_grp[q]) continue;
            dst[ne] = r;
            tok[ne] = r / K;
            ++ne;
        }
    }
    gs[ng] = ne;
    cnt[0] = ng; cnt[1] = ne; cnt[2] = 0; cnt[3] = 0;
    for (int q = 0; q < ng; ++q)
        gp[q] = cache_base + (unsigned long long) slot_off[res_layer[s_grp[q]]];
    if (all_hit_flag) *all_hit_flag = (ne == n) ? 1 : 0;
    return ne;
}

__global__ void dev_hit_plan_kernel(const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ res_layer,
                                    unsigned long long cache_base,
                                    const uint64_t* __restrict__ slot_off,
                                    int n_tok, int K, int n_expert, int cap,
                                    int32_t* __restrict__ plan, int ptr_off,
                                    int32_t* __restrict__ all_hit_flag) {
    (void) build_plan_warp(ids, res_layer, cache_base, slot_off, n_tok, K, n_expert, cap, plan, ptr_off, all_hit_flag);
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
__global__ void dev_hit_plan_signal_kernel(const int32_t* __restrict__ ids,
                                           const int32_t* __restrict__ res_layer,
                                           unsigned long long cache_base,
                                           const uint64_t* __restrict__ slot_off,
                                           int n_tok, int K, int n_expert, int cap,
                                           int32_t* __restrict__ plan, int ptr_off,
                                           int32_t* __restrict__ all_hit_flag,
                                           cudaGraphConditionalHandle cond_handle,
                                           volatile uint32_t* doorbell_dev,
                                           volatile uint32_t* reply_dev) {
    const int ne = build_plan_warp(ids, res_layer, cache_base, slot_off, n_tok, K, n_expert, cap,
                                   plan, ptr_off, all_hit_flag);
    if (threadIdx.x != 0) return;
    const int n = n_tok * K;
    const uint32_t has_miss = (ne < n) ? 1u : 0u;
    if (cond_handle != (cudaGraphConditionalHandle) 0) {
        cudaGraphSetConditional(cond_handle, has_miss);
    }
    if (has_miss == 0u) {
        // All-hit: write reply=1 from GPU so the subsequent top-level WAIT_VALUE_32 passes immediately in
        // hardware with zero CPU wakeup.
        if (reply_dev) {
            *reply_dev = 1u;
            __threadfence_system();
        }
    } else {
        // Has miss(es): fence prior D2H h_x_/h_ids_ writes globally before ringing the CPU worker doorbell.
        if (doorbell_dev) {
            __threadfence_system();
            *doorbell_dev = 1u;
            __threadfence_system();
        }
    }
}
#endif

void validate_params(const DevHitPlanParams& p) {
    if (!p.ids_dev || !p.res_layer_dev || !p.slot_off_dev || !p.plan_dev)
        throw std::invalid_argument("dev_hit_plan: ids/res/slot_off/plan must be device pointers");
    if (p.n_tok < 1 || p.K < 1 || p.n_expert < 1 || p.cap < 1)
        throw std::invalid_argument("dev_hit_plan: n_tok >= 1, K >= 1, n_expert >= 1, cap >= 1");
    const int n = p.n_tok * p.K;
    if (n > kMaxEntries || n > p.cap)
        throw std::invalid_argument("dev_hit_plan: n_tok*K must fit both the 160-entry ceiling and the plan cap");
}

}  // namespace

void build_dev_hit_plan_cuda(const DevHitPlanParams& p) {
    validate_params(p);
    dev_hit_plan_kernel<<<1, 32, 0, (cudaStream_t) p.stream>>>(
        p.ids_dev, p.res_layer_dev, (unsigned long long) p.cache_base_addr, p.slot_off_dev,
        p.n_tok, p.K, p.n_expert, p.cap, p.plan_dev, p.ptr_off, p.all_hit_flag_dev);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

bool build_dev_hit_plan_and_signal_cuda(const DevHitPlanParams& p,
                                        uint64_t cond_handle,
                                        volatile uint32_t* doorbell_dev,
                                        volatile uint32_t* reply_dev) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    validate_params(p);
    dev_hit_plan_signal_kernel<<<1, 32, 0, (cudaStream_t) p.stream>>>(
        p.ids_dev, p.res_layer_dev, (unsigned long long) p.cache_base_addr, p.slot_off_dev,
        p.n_tok, p.K, p.n_expert, p.cap, p.plan_dev, p.ptr_off, p.all_hit_flag_dev,
        (cudaGraphConditionalHandle) cond_handle, doorbell_dev, reply_dev);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    return true;
#else
    (void) p; (void) cond_handle; (void) doorbell_dev; (void) reply_dev;
    return false;
#endif
}

namespace {

__global__ void ws_wait_and_reset_kernel(volatile uint32_t* reply_dev) {
    while (*reply_dev == 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
    __threadfence_system();
    *reply_dev = 0u;
    __threadfence_system();
}

__global__ void ws_signal_done_kernel(volatile uint32_t* done_dev) {
    __threadfence_system();
    *done_dev = 1u;
    __threadfence_system();
}

}  // namespace

void ws_wait_and_reset_cuda(volatile uint32_t* reply_dev, void* stream) {
    ws_wait_and_reset_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(reply_dev);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void ws_signal_done_cuda(volatile uint32_t* done_dev, void* stream) {
    ws_signal_done_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(done_dev);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

}  // namespace hydragen
