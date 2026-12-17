// engine/include/hydragen/dev_hit_plan.hpp - the M7-B device hit-plan scaffold (§362 D2, §452).
//
// The decode path's hit plan is built on the CPU today: the pool's plan walk (expert_source.cpp:4992-5152)
// decides residency per layer-window, publish_hit_plan copies the block H2D (composition.cpp:3392) and
// native_expert_grouped consumes it (composition.cpp:3408). M7-B's target is to build the HIT subset of
// that block ON DEVICE from ids_dev_/res_dev_ (both already in VRAM), inside the §337 decode graph.
// This stage is the scaffold only: the kernel, its exact plan layout, and a pure-CPU reference that
// produces the byte-identical block for unit tests. Nothing calls the kernel unless HG_DEV_HIT_PLAN=1
// (hg_dev_hit_plan_on, default OFF), and even then this stage wires no call site into the window.
//
// THE PLAN LAYOUT, VERBATIM from the shipped consumer (composition.cpp:3402-3405, publish_hit_plan):
//     int32_t* cnt = plan_dev_;                                   // [0]=groups [1]=entries [2]=[3]=0
//     int32_t* gs  = plan_dev_ + 4;                               // cap+1 CSR group offsets
//     int32_t* dst = plan_dev_ + 4 + (cap + 1);                   // cap: the entry's row (tok*K + slot)
//     int32_t* tok = dst + cap;                                   // cap: the entry's token
//     unsigned long long* gp = (unsigned long long*)(plan_dev_ + ptr_off);   // cap: group blob addresses
// cnt[0] = n_groups, cnt[1] = n_entries, cnt[2] = cnt[3] = 0 (no PCIe share in a device plan);
// gs[0] = 0, gs[n_groups] = n_entries; dst[i] = tok*K + slot_in_tok (the exact hit_out_ row, proof in
// docs/reports/report-m7-scaffold.md); tok[i] = dst[i]/K; gp[q] = cache_base_addr + slot_off[res_slot].
//
// GROUPING ORDER is the pool's own: distinct resident experts in FIRST-APPEARANCE order across
// r = 0..n_tok*K-1 (expert_source.cpp:5008-5018 builds `distinct[]` exactly that way), and per group
// every matching (tok,slot) occurrence appended in ascending r (expert_source.cpp:5130-5135). Entries
// are therefore grouped: all of group 0's rows, then group 1's, and so on.
//
// The kernel is ONE warp (32 threads), deterministic, zero atomics, zero spin-waits, zero dynamic
// memory: 100 pct CUDA-graph capturable. T = 1..8, K = 10 (n_tok*K <= 80).
#pragma once

#include <cstdint>

namespace hydragen {

/// The kernel's inputs/outputs. Every pointer is a DEVICE pointer.
struct DevHitPlanParams {
    const int32_t* ids_dev = nullptr;        ///< n_tok*K expert ids, routing order
    const int32_t* res_layer_dev = nullptr;  ///< n_expert residency slots: >= 0 = slot index, < 0 = kNotResident
    uint64_t cache_base_addr = 0;            ///< (uint64_t)(uintptr_t) xc.device_slot(0)
    const uint64_t* slot_off_dev = nullptr;  ///< per-slot arena byte offsets (xc.slot_offsets()'s element type)
    int n_tok = 0;                           ///< 1..8
    int K = 0;                               ///< top-k (10)
    int n_expert = 0;
    int cap = 0;                             ///< the plan arrays' capacity (sink_.cap); must be >= n_tok*K
    int32_t* plan_dev = nullptr;             ///< the plan block (fixed address, the publish_hit_plan layout)
    int ptr_off = 0;                         ///< the int32 index where the u64 group-pointer array starts
    int32_t* all_hit_flag_dev = nullptr;     ///< written 1 when n_entries == n_tok*K, else 0
    void* stream = nullptr;                  ///< cudaStream_t
};

/// Launch the 1-warp device kernel (defined in dev_hit_plan.cu). Throws std::invalid_argument when the
/// contract (non-null pointers, 1 <= n_tok, K >= 1, n_tok*K <= cap, n_tok*K <= 80) is violated.
void build_dev_hit_plan_cuda(const DevHitPlanParams& p);

/// The pure-CPU reference: the SAME plan block, byte-identical to what the kernel writes, over host
/// arrays. The unit tests ([m7b dev_hit_plan]) diff the kernel's block against this memcmp-for-byte;
/// the zero-CUDA probe grades this function directly. Like the kernel it writes ONLY the used prefix
/// (cnt[0..3], gs[0..n_groups], dst/tok[0..n_entries), gp[0..n_groups)) and leaves the rest of the
/// block untouched, so a pre-filled buffer compares byte-for-byte on both sides.
inline void build_host_hit_plan_ref(const int32_t* ids, const int32_t* res_layer, uint64_t cache_base_addr,
                                    const uint64_t* slot_off, int n_tok, int K, int n_expert, int cap,
                                    int32_t* plan_host, int ptr_off, int32_t* all_hit_flag) {
    int32_t* cnt = plan_host;
    int32_t* gs = plan_host + 4;
    int32_t* dst = plan_host + 4 + (cap + 1);
    int32_t* tok = dst + cap;
    unsigned long long* gp = (unsigned long long*) (plan_host + ptr_off);
    const int n = n_tok * K;
    // Pass 1: distinct resident experts, first-appearance order (expert_source.cpp:5008-5018's `distinct`).
    int32_t grp[80];
    int ng = 0;
    for (int r = 0; r < n; ++r) {
        const int32_t e = ids[r];
        if (e < 0 || e >= n_expert) continue;      // out of range is never resident (expert_source.cpp:5097)
        if (res_layer[e] < 0) continue;            // kNotResident: a CPU miss, not in the device plan
        bool seen = false;
        for (int q = 0; q < ng; ++q)
            if (grp[q] == e) { seen = true; break; }
        if (!seen) grp[ng++] = e;
    }
    // Pass 2: per group, every matching entry in ascending r (expert_source.cpp:5130-5135).
    int ne = 0;
    for (int q = 0; q < ng; ++q) {
        gs[q] = ne;
        for (int r = 0; r < n; ++r) {
            if (ids[r] != grp[q]) continue;        // grp holds only resident experts, so res needs no re-check
            dst[ne] = r;                           // the exact hit_out_ row: tok*K + slot_in_tok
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
