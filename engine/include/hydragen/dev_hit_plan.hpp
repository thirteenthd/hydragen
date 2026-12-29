// engine/include/hydragen/dev_hit_plan.hpp - M7-B / M9-C / M15 1-warp device hit-plan + conditional signal kernel.
//
// Builds the EXACT plan_dev_ block consumed by native_expert_grouped / copy_rows_from_mapped /
// native_moe_combine_multi_hits_added:
//     int32_t* cnt = plan_dev_;                                   // [0]=groups [1]=entries [2]=[3]=0
//     int32_t* gs  = plan_dev_ + 4;                               // cap+1 CSR group offsets
//     int32_t* dst = plan_dev_ + 4 + (cap + 1);                   // cap: entry row (tok*K + slot)
//     int32_t* tok = dst + cap;                                   // cap: entry token
//     unsigned long long* gp = (unsigned long long*)(plan_dev_ + ptr_off);   // cap: group blob addresses
//
// M9-C extension (`build_dev_hit_plan_and_signal_cuda`):
//   In the same 1-warp kernel (zero extra launch, zero spin-wait), sets the CUDA 12.4+ conditional graph
//   handle `cond_handle` to `(ne < n) ? 1u : 0u`, and either:
//     * all-hit (ne == n): writes `*reply_dev = 1u` with `__threadfence_system()` so the subsequent top-level
//       CU_STREAM_MEM_OP_WAIT_VALUE_32 passes immediately in hardware with zero CPU wakeup, OR
//     * has-miss (ne < n): issues `__threadfence_system()` (making prior D2H h_x_/h_ids_ writes visible to host)
//       and rings `*doorbell_dev = 1u` with `__threadfence_system()` to wake the CPU miss-dispatch worker.
//
// M15 T=16 upgrade:
//   Maximum entries raised from 80 (8 * 10) to 160 (16 * 10), covering K = 8 (Qwen3.6 / Qwen4) and
//   K = 10 (Flash-Next) across n_tok = 1 .. 16.
#pragma once

#include <cstdint>

namespace hydragen {

/// Maximum n_tok * K entries supported by the 1-warp device hit-plan kernel and host reference.
constexpr int kDevHitPlanMaxEntries = 160;

/// The kernel's inputs/outputs. Every pointer is a DEVICE pointer.
struct DevHitPlanParams {
    const int32_t* ids_dev = nullptr;        ///< n_tok*K expert ids, routing order
    const int32_t* res_layer_dev = nullptr;  ///< n_expert residency slots: >= 0 = slot index, < 0 = kNotResident
    uint64_t cache_base_addr = 0;            ///< (uint64_t)(uintptr_t) xc.device_slot(0)
    const uint64_t* slot_off_dev = nullptr;  ///< per-slot arena byte offsets (xc.slot_offsets()'s element type)
    int n_tok = 0;                           ///< 1..16
    int K = 0;                               ///< top-k (up to 10; n_tok*K <= kDevHitPlanMaxEntries)
    int n_expert = 0;
    int cap = 0;                             ///< the plan arrays' capacity (sink_.cap); must be >= n_tok*K
    int32_t* plan_dev = nullptr;             ///< the plan block (fixed address, the publish_hit_plan layout)
    int ptr_off = 0;                         ///< the int32 index where the u64 group-pointer array starts
    int32_t* all_hit_flag_dev = nullptr;     ///< optional: written 1 when n_entries == n_tok*K, else 0
    void* stream = nullptr;                  ///< cudaStream_t
};

/// Launch the 1-warp device hit-plan kernel (M7-B base contract, zero conditional/doorbell side effects).
void build_dev_hit_plan_cuda(const DevHitPlanParams& p);

/// Launch the M9-C 1-warp device hit-plan + conditional handle + mapped-pinned doorbell/reply signal kernel.
/// `cond_handle` is a `cudaGraphConditionalHandle` passed as uint64_t (0 = skip conditional set).
/// `doorbell_dev` and `reply_dev` are device pointers to mapped-pinned uint32_t cells for this layer.
/// Returns false if CUDA runtime < 12.4 (conditional graph API unavailable).
bool build_dev_hit_plan_and_signal_cuda(const DevHitPlanParams& p,
                                        uint64_t cond_handle,
                                        volatile uint32_t* doorbell_dev,
                                        volatile uint32_t* reply_dev);

/// M9-D D3: 1-thread SM poll wait-and-reset on mapped-pinned reply cell (runs ONLY inside THEN miss branch,
/// zero wait on all-hit ELSE layers, zero Command-Processor stall so sh_stream_ runs concurrently on SMs).
void ws_wait_and_reset_cuda(volatile uint32_t* reply_dev, void* stream);

/// M9-D D3: 1-thread GPU completion fence signaling mapped-pinned done cell at the end of layer L-1.
void ws_signal_done_cuda(volatile uint32_t* done_dev, void* stream);

/// Pure-CPU reference producing the byte-identical plan block (for [m9c whole_step_graph] unit tests).
inline void build_host_hit_plan_ref(const int32_t* ids, const int32_t* res_layer, uint64_t cache_base_addr,
                                    const uint64_t* slot_off, int n_tok, int K, int n_expert, int cap,
                                    int32_t* plan_host, int ptr_off, int32_t* all_hit_flag) {
    int32_t* cnt = plan_host;
    int32_t* gs = plan_host + 4;
    int32_t* dst = plan_host + 4 + (cap + 1);
    int32_t* tok = dst + cap;
    unsigned long long* gp = (unsigned long long*) (plan_host + ptr_off);
    const int n = n_tok * K;
    if (n <= 0 || n > kDevHitPlanMaxEntries || n > cap || K <= 0) {
        gs[0] = 0;
        cnt[0] = 0; cnt[1] = 0; cnt[2] = 0; cnt[3] = 0;
        if (all_hit_flag) *all_hit_flag = (n == 0) ? 1 : 0;
        return;
    }
    int32_t grp[kDevHitPlanMaxEntries];
    int ng = 0;
    for (int r = 0; r < n; ++r) {
        const int32_t e = ids[r];
        if (e < 0 || e >= n_expert) continue;
        if (res_layer[e] < 0) continue;
        bool seen = false;
        for (int q = 0; q < ng; ++q)
            if (grp[q] == e) { seen = true; break; }
        if (!seen) grp[ng++] = e;
    }
    int ne = 0;
    for (int q = 0; q < ng; ++q) {
        gs[q] = ne;
        for (int r = 0; r < n; ++r) {
            if (ids[r] != grp[q]) continue;
            dst[ne] = r;
            tok[ne] = r / K;
            ++ne;
        }
    }
    gs[ng] = ne;
    cnt[0] = ng; cnt[1] = ne; cnt[2] = 0; cnt[3] = 0;
    for (int q = 0; q < ng; ++q)
        gp[q] = (unsigned long long) (cache_base_addr + slot_off[res_layer[grp[q]]]);
    if (all_hit_flag) *all_hit_flag = (ne == n) ? 1 : 0;
}

}  // namespace hydragen
