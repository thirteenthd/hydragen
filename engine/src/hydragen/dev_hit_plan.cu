// engine/src/hydragen/dev_hit_plan.cu - the M7-B device hit-plan kernel (§362 D2, §452 scaffold).
//
// ONE warp, deterministic, zero atomics, zero spin-waits, zero dynamic memory: CUDA-graph capturable
// with zero wait nodes (v007 §5 law). It writes the EXACT plan_dev_ block publish_hit_plan /
// native_expert_grouped consume (composition.cpp:3402-3409) - the layout and grouping-order contract
// is documented in dev_hit_plan.hpp and graded byte-for-byte against build_host_hit_plan_ref by the
// [m7b dev_hit_plan] unit. Default posture: nothing calls this kernel (HG_DEV_HIT_PLAN, default OFF).
//
// The lane-0 serial walk is deliberate at this stage: n_tok*K <= 80 and n_groups <= 80, so the whole
// plan is a few thousand shared-memory steps - correctness and determinism first, the warp-parallel
// retune is the integration stage's job (roadmap §2 D2).
#include "hydragen/dev_hit_plan.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace hydragen {
namespace {

// The contract's entry ceiling: T = 1..8, K = 10 -> n_tok*K <= 80 (the plan's dst/tok arrays carry
// sink_.cap >= 16*10 entries in the shipped hook; the kernel's shared arrays match the ceiling).
constexpr int kMaxEntries = 80;

__global__ void dev_hit_plan_kernel(const int32_t* __restrict__ ids,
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
    for (int r = lane; r < n; r += 32) s_ids[r] = ids[r];   // cooperative load, no ordering dependency
    __syncwarp();
    if (lane != 0) return;   // one lane builds the whole block: deterministic by construction
    // Pass 1: distinct resident experts in first-appearance order (expert_source.cpp:5008-5018).
    int ng = 0;
    for (int r = 0; r < n; ++r) {
        const int32_t e = s_ids[r];
        if (e < 0 || e >= n_expert) continue;      // out of range is never resident (expert_source.cpp:5097)
        if (res_layer[e] < 0) continue;            // kNotResident: a CPU miss, not in the device plan
        int q = 0;
        while (q < ng && s_grp[q] != e) ++q;
        if (q == ng) s_grp[ng++] = e;
    }
    // The shipped consumer's layout, VERBATIM (composition.cpp:3402-3406).
    int32_t* cnt = plan;
    int32_t* gs = plan + 4;
    int32_t* dst = plan + 4 + (cap + 1);
    int32_t* tok = dst + cap;
    unsigned long long* gp = (unsigned long long*) (plan + ptr_off);
    // Pass 2: per group, every matching entry in ascending r (expert_source.cpp:5130-5135).
    int ne = 0;
    for (int q = 0; q < ng; ++q) {
        gs[q] = ne;
        for (int r = 0; r < n; ++r) {
            if (s_ids[r] != s_grp[q]) continue;    // grp holds only resident experts, so res needs no re-check
            dst[ne] = r;                           // the exact hit_out_ row: tok*K + slot_in_tok
            tok[ne] = r / K;
            ++ne;
        }
    }
    gs[ng] = ne;
    cnt[0] = ng; cnt[1] = ne; cnt[2] = 0; cnt[3] = 0;
    for (int q = 0; q < ng; ++q)
        gp[q] = cache_base + (unsigned long long) slot_off[res_layer[s_grp[q]]];
    if (all_hit_flag) *all_hit_flag = (ne == n) ? 1 : 0;
}

}  // namespace

void build_dev_hit_plan_cuda(const DevHitPlanParams& p) {
    if (!p.ids_dev || !p.res_layer_dev || !p.slot_off_dev || !p.plan_dev)
        throw std::invalid_argument("dev_hit_plan: ids/res/slot_off/plan must be device pointers");
    if (p.n_tok < 1 || p.K < 1 || p.n_expert < 1 || p.cap < 1)
        throw std::invalid_argument("dev_hit_plan: n_tok >= 1, K >= 1, n_expert >= 1, cap >= 1");
    const int n = p.n_tok * p.K;
    if (n > kMaxEntries || n > p.cap)
        throw std::invalid_argument("dev_hit_plan: n_tok*K must fit both the 80-entry ceiling and the plan cap");
    dev_hit_plan_kernel<<<1, 32, 0, (cudaStream_t) p.stream>>>(
        p.ids_dev, p.res_layer_dev, (unsigned long long) p.cache_base_addr, p.slot_off_dev,
        p.n_tok, p.K, p.n_expert, p.cap, p.plan_dev, p.ptr_off, p.all_hit_flag_dev);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

}  // namespace hydragen
