// hg_env.hpp - the unified HydraGen environment lookup (M6, §357, deliverable 2).
//
// ONE rule for every HydraGen knob: the operator sets HG_<NAME>; the legacy names HYDRAGEN_V2_<NAME> and
// STRATA_<NAME> still resolve, in that precedence order:
//
//     HG_<NAME>  >  HYDRAGEN_V2_<NAME>  >  STRATA_<NAME>
//
// A legacy name that resolves prints ONE deprecation warning per variable name to stderr (the first
// resolution of that name in this process) and keeps working - the v0.1.0 release cut renames the surface,
// it does not break it.  The warning state has a test reset hook (hg_env_reset_warnings).
//
// Thread safety: the lookup itself reads the process environment exactly like std::getenv (the posture is
// fixed before the threads start, the same law every getenv in this tree already relies on); the
// once-per-name warning state is guarded by a mutex, so concurrent first lookups print exactly one line.
//
// The typed helpers keep the resolution rules the migrated call sites already had:
//   hg_env_bool  - set and not starting with '0' is ON; unset/absent is the default (the shipped
//                  env_bool/pf_env_on rule: an explicit =0 always reverts a default-ON knob).
//   hg_env_i64   - set and non-empty parses with atoll; unset or empty is the default.
//   hg_env_f64   - set and non-empty parses with atof; unset or empty is the default.
//   hg_env_str   - set (even empty) returns the value; unset is the default.
// Call sites whose shipped rule differs on the empty-string edge (composition.cpp's atoi rule,
// bulk_prefill.cpp's pf_env_i64) keep their exact rule by calling hg_env() and resolving locally.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>

namespace hydragen {

namespace hg_env_detail {

inline std::mutex& warn_mtx() {
    static std::mutex m;
    return m;
}
inline std::unordered_set<std::string>& warned_names() {
    static std::unordered_set<std::string> w;
    return w;
}

// One warning per legacy variable name, ever (per process). Returns true when this call is the first.
// M6-Win (§358): [[maybe_unused]] on the documentation-only 'modern' parameter - warning-only, zero
// codegen change on either platform (MSVC C4100 / GCC -Wunused-parameter under -Wextra).
inline bool warn_once(const std::string& legacy, [[maybe_unused]] const char* modern) {
    std::lock_guard<std::mutex> lk(warn_mtx());
    return warned_names().insert(legacy).second;
}

}  // namespace hg_env_detail

// Test hook: forget which legacy names have already warned, so a unit can assert the one-time rule again.
inline void hg_env_reset_warnings() {
    std::lock_guard<std::mutex> lk(hg_env_detail::warn_mtx());
    hg_env_detail::warned_names().clear();
}

// The raw lookup. `name` is the modern HG_* spelling; when it is unset the legacy spellings
// HYDRAGEN_V2_<rest> and STRATA_<rest> are tried in order, and the first hit wins (with its one-time
// deprecation warning). Returns nullptr when nothing is set. A name outside the HG_* family resolves to
// itself only - the fallback chain is derived from the HG_ prefix and nothing else.
inline const char* hg_env(const char* name) {
    if (const char* v = std::getenv(name)) return v;
    if (std::strncmp(name, "HG_", 3) != 0) return nullptr;
    const char* rest = name + 3;
    static const char* const kLegacyPrefixes[] = {"HYDRAGEN_V2_", "STRATA_"};
    for (const char* pfx : kLegacyPrefixes) {
        const std::string legacy = std::string(pfx) + rest;
        if (const char* v = std::getenv(legacy.c_str())) {
            if (hg_env_detail::warn_once(legacy, name))
                std::fprintf(stderr, "hydragen: %s is deprecated, set %s instead\n", legacy.c_str(), name);
            return v;
        }
    }
    return nullptr;
}

inline const char* hg_env(const std::string& name) { return hg_env(name.c_str()); }

inline std::string hg_env_str(const char* name, const char* def) {
    const char* v = hg_env(name);
    return v ? std::string(v) : std::string(def);
}

inline bool hg_env_bool(const char* name, bool def) {
    const char* v = hg_env(name);
    return v ? (v[0] != '0') : def;
}

inline long long hg_env_i64(const char* name, long long def) {
    const char* v = hg_env(name);
    return (v && *v) ? (long long) std::atoll(v) : def;
}

inline double hg_env_f64(const char* name, double def) {
    const char* v = hg_env(name);
    return (v && *v) ? std::atof(v) : def;
}

// ------------------------------------------------------------------ the v0.1.0 default posture (§436 deliverable 3)
// The shipped defaults of the flipped knobs live HERE so the serve path and the [m6 hg_env] unit grade the
// same predicate - the same "free functions so the unit grades the shipped code" precedent bulk_prefill.cpp
// records for the bulk headroom guard.  Every one honors an explicit =0; the explicit-OFF contract
// (HG_PINGPONG=0 HG_COALESCE_PREFILL=0 HG_STATE_IO=0 HG_BASINKV=0 --batch 4) restores the pre-M6 posture.

// §351: the 2-lane graphed ping-pong. ON by default since the M6 cut; min window width 4 (never splits C=1..3).
inline bool hg_pingpong_on() { return hg_env_bool("HG_PINGPONG", true); }
inline long long hg_pingpong_min_t() { return hg_env_i64("HG_PINGPONG_MIN_T", 4); }

// §347: coalesced multi-slot prefill. The figure is the request count a wave may lead (server.py's
// COALESCE_PREFILL and the engine's defer gate read the same key); 4 is the posture every §347-§353 board
// validated. 0 or 1: off, byte-identical to the pre-M6 shipped path.
inline long long hg_coalesce_prefill_n() { return hg_env_i64("HG_COALESCE_PREFILL", 4); }

// §352: the StateIOService posture. ON by default since the M6 cut (host tier 2,048 MiB); the disk spill
// stays gated on --park / HG_PARK_DISK exactly as before. The shipped arm rule is "set, non-empty, and not
// starting with '0'" - kept exactly, with the default now ON.
inline bool hg_state_io_on() {
    const char* e = hg_env("HG_STATE_IO");
    return e ? (e[0] != '\0' && e[0] != '0') : true;
}

// §353: BasinKV, the active-stream KV spill. ON by default since the M6 cut.
inline bool hg_basinkv_on() { return hg_env_bool("HG_BASINKV", true); }

// §355: the host expert tier posture stays `arena` (the M2-C guidance); HG_SPECPILOT stays 0 (the M4-3B
// 12 GB ruling). Both unchanged by the M6 cut.
inline std::string hg_host_expert_mode() { return hg_env_str("HG_HOST_EXPERT_MODE", "arena"); }
inline bool hg_specpilot_on() { return hg_env_bool("HG_SPECPILOT", false); }

// ------------------------------------------------------------------ M9-A prefill lane (§541)
// Every lever in this block is OPT-IN and default OFF: with none of these set, the engine's decision path is
// the shipped one, byte for byte (the §541 G2 toggle-OFF arms grade that against the 8c14097c/5994c3dc banks).
//
// ITEM 2 (A-P1): the fused cross-layer ring streams the whole 48 x 512 blob set per chunk whatever the row
// count (bulk_prefill.cpp:496-502), so a 1.3K-2.4K remainder chunk pays ~36-38 GiB of PCIe for rows the
// routed wave arm serves out of the borrowed tier tail.  The shipped floor is HG_PF_FUSED_MIN_ROWS=1024; this
// lever raises the floor to the §334-C1 measured wash point (1,024 rows +48.0% worse on the ring, 2,048
// +9.9%, 3,072 a wash, 4,096 -3.3% better), so the remainder chunks take the wave arm.  The sign is a
// posture question, not a settled one: §336-B1 promoted 1,024 because with the zero-copy tail borrow the ring
// looked dominant at every width, so this lever exists to be measured, and it is graded same-shape at a fixed
// 7,168 chunk where no window shape changes (0.000e+00 against B0).
// The stretch is a SEPARATE knob and default 0: raising the per-chunk row cap changes the window shape, so it
// is graded by 12/12 needles + self-repro across boots + quality sanity, never as a same-shape arm.
inline bool hg_m9a_pf_chunk_opt() { return hg_env_bool("HG_M9A_PF_CHUNK_OPT", false); }
inline long long hg_m9a_pf_chunk_min_rows() { return hg_env_i64("HG_M9A_PF_CHUNK_MIN_ROWS", 3072); }
inline long long hg_m9a_pf_chunk_stretch() { return hg_env_i64("HG_M9A_PF_CHUNK_STRETCH", 0); }

// ITEM 3 (A-P2.3): the GDN input block is cast twice per tile - sk::f32_to_f16_bulk and sk::f32_to_bf16_bulk
// each read the whole nb x n_embd f32 tile and write their own image - and the two gate projections (ssm_alpha,
// ssm_beta) run as two cuBLAS calls against the same bf16 image.  The lever casts once (v2k::f32_to_f16_bf16_bulk,
// strata's own converters, so bit-identical by construction) and runs one GEMM against a stacked
// [ssm_alpha; ssm_beta] weight image (p.gdn_wab, one buffer reused per layer: the ~11.25 MiB the item names is
// the per-layer-live figure).  OFF by default: the fused CAST is bit-identical, but cuBLAS may pick a different
// kernel for n = 2*HV than for n = HV, so the stacked GEMM's 0.000e+00 is a same-shape perf-arm claim, and the
// perf arms are not run in this dispatch.
inline bool hg_m9a_gdn_fuse() { return hg_env_bool("HG_M9A_GDN_FUSE", false); }

// ITEM 4 (A-P3): three admission-path costs sit inside the time-to-first-token span and none of them has to.
// (a) the BULK_TAIL boundary snapshot pays a fresh cudaHostAlloc per chunk while ck_save's own free list
//     (E.ckpt_free) is full of exactly that shape of block; (b) the pinned prompt-tap buffer is allocated and
//     freed around every prompt of a conversation that will immediately want the same size again; (c) the
//     bulk-end checkpoint and the expert tier's grow+refill (bulk_close's "grow X + refill Y" line) both run
//     BEFORE the first token is flushed.  With the lever on, (a) takes from the free list first, (b) keeps the
//     buffer on the slot (end_slot still frees it, so the exit census's leaks term stays at 0), and (c) moves
//     both to the first row that emits a token - the slot is still live and its state still resident there.
//     The deferral is offered only for a pass that opened the tier for ONE prompt (pend.size() == 1, no
//     coalesced wave), because a second pass opening against a tier that is still released would mis-price its
//     own release.  Unset: every one of those lines runs exactly as shipped.  Target -150..-250 ms of C1 TTFT;
//     the perf arms are not run by this dispatch, so no number is claimed here.
inline bool hg_m9a_ttft_opt() { return hg_env_bool("HG_M9A_TTFT_OPT", false); }

}  // namespace hydragen
