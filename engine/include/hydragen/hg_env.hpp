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

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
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

inline std::string to_lower_ascii(const char* s) {
    std::string out;
    if (!s) return out;
    for (; *s; ++s) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*s))));
    return out;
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
inline long long hg_pingpong_min_t() {
    const char* v = hg_env("HG_PINGPONG_MIN_T");
    if (!v || !*v) return 4;
    if (hg_env_detail::to_lower_ascii(v) == "auto") return 4;
    return (long long) std::atoll(v);
}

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

// §v0.3.3 Stage A 3b: the S2-MoE lossless miss gate.  DEFAULT ON under SpecPilot (the R3 posture):
// serve arms it only when SpecPilot is enabled, so this knob never arms a gate on a non-SpecPilot
// boot; HG_SPECPILOT_MISS_GATE=0 is the kill switch that restores the un-gated plans bit-identically
// (the A/B arms of the Phase 2 measurement).  Declared HERE so the unit suite and the serve path
// grade the same predicate.
inline bool hg_specpilot_miss_gate() { return hg_env_bool("HG_SPECPILOT_MISS_GATE", true); }

// v0.4.6 Stage C2: engine-side kill switch for T > 0 Leviathan/Chen stochastic speculative sampling.
// Default ON; HG_SPEC_SAMPLING=0 restores the pre-C2 greedy-match verify at both solo and multi sites.
inline bool hg_spec_sampling_on() { return hg_env_bool("HG_SPEC_SAMPLING", true); }

// §v0.3.3 Stage B: the MTP adapter's routed-expert residency posture - "auto" (default: host when
// the card's free VRAM does not cover the routed bytes plus a 1 GiB headroom), "1" (force VRAM),
// "0" (force host).  Declared HERE so the unit suite and the adapter grade the same predicate
// (the mtp_adapter.hpp residency law reads this value at open()).
inline std::string hg_mtp_experts_vram() { return hg_env_str("HG_MTP_EXPERTS_VRAM", "auto"); }

// ------------------------------------------------------------------ M9-B (B1-B3, v0.2.0 default ON)
// The M9-B BasinKV levers, shipped DEFAULT ON for v0.2.0 after Phase 3 / Option A verification (18.2x-35.8x
// D2H reduction, 3.99x active-spill host RAM, 99.96 pct >24K warm reuse, 0.00000 top-5 logit parity across B1/B2/B3).
// Setting any HG_M9B_*=0 restores the pre-M9-B path for that lever (all three =0 matches `main @ b076e979`).
// Declared HERE (not at the call sites) so the unit suite and the serve path grade the same predicate.
//
// B1: content-addressed, refcounted BasinKV host slots - a page whose content is already resident in the host
// arena is shared (refcount++) instead of copied, so N streams over one shared prefix pay ONE D2H.
inline bool hg_m9b_basin_dedup() { return hg_env_bool("HG_M9B_BASIN_DEDUP", true); }

// B2: hybrid VRAM + BasinKV checkpointing - a spilled conversation keeps its boundary, pinning its hot pages
// in VRAM and its spilled pages in the host arena, instead of the save being refused outright.
inline bool hg_m9b_basin_ckpt() { return hg_env_bool("HG_M9B_BASIN_CKPT", true); }

// B3: the hybrid restore - a StateIO boundary deeper than HG_BASINKV_SPILL_AFTER lands split across the host
// arena (oldest pages) and fresh VRAM pages (hot tail) instead of being refused on a 12 GB card.
inline bool hg_m9b_basin_hybrid_restore() { return hg_env_bool("HG_M9B_BASIN_HYBRID_RESTORE", true); }

// ------------------------------------------------------------------ v0.2.1 (F5, default ON)
// Declared HERE so the engine and the [m6 hg_env] / [v021 f4_f5] unit arms grade the same predicate.
//
// F5: single-layer BasinKV H2D staging into the idle ST_QSA transient arena slack during bulk_prefill so
// >24K QSA prompt attention reads spilled KV pages from VRAM instead of random-gathering over PCIe
// (v0.2.1 Phase 2: +30.6% 64K cold prefill, -39.6% 64K warm TTFT, +50.2% 126K cold prefill, 0-bit diff,
// +0 MiB VRAM delta, 12/12 needles).  Explicit HG_V021_PF_STAGE_BASIN=0 restores the un-staged PCIe path.
inline bool hg_v021_pf_stage_basin() { return hg_env_bool("HG_V021_PF_STAGE_BASIN", true); }

// ------------------------------------------------------------------ v0.3.0 M10-A3 (SSD-wear minimization)
// Lazy NVMe write-back is the default when --park is enabled: StateIOService keeps spilled pages/manifests
// in RAM and writes to park-disk only on HostPagePool/manifest LRU eviction or graceful close().
// Setting HG_PARK_WRITE_THROUGH=1 opts back into immediate eager write-through on every spill.
inline bool hg_park_write_through() { return hg_env_bool("HG_PARK_WRITE_THROUGH", false); }

// ------------------------------------------------------------------ v0.3.4 C3 (park-tier page-cache isolation)
// A --park spill writes its artifacts (page .bin files, checkpoint manifests) through StateIOService's write_atomic.
// On Linux the bytes it just wrote stay in the OS page cache afterwards: a duplicate of RAM the engine has no reason
// to keep warm, sitting beside the pinned expert complement and the host KV pools, and the park tier writes far
// more than it reads.  OFF by default - AGENTS.md changes a default only where it measured one, and this landed
// with no measurement in this phase.  HG_PARK_PAGECACHE_ISOLATION=1 arms it: once the write is flushed and synced
// the file's pages are released (posix_fadvise POSIX_FADV_DONTNEED).  The READ path is deliberately not isolated: a
// restored artifact lands in HostPagePool, and dropping the cache of data that gets read again is the pattern
// core/expert_source.cpp's ArenaExpertSource::release measured and rejected (~200 major faults a second, +8 ms a
// window).  Knob unset or =0 - the shipped posture - every call is v0.3.3 byte-identical: no sync, no advise.
inline bool hg_park_pagecache_isolation() { return hg_env_bool("HG_PARK_PAGECACHE_ISOLATION", false); }

// ------------------------------------------------------------------ v0.3.0 M11-A1 (M8 S2 GDN commit CUDA graph)
// Captures the n_gdn_ layers' commit pass (gdn_conv_commit + gdn_step_norm_multi + gdn_state_out) in
// CompositionHook::commit_speculative into per-stream commit_graph[spec_k], keeping synchronous H2D
// upload of keep_dev ahead of cudaGraphLaunch (M8 b7014a4c law). Default ON; HG_COMMIT_GRAPH=0 (or legacy
// HG_M8_COMMIT_GRAPH=0 when HG_COMMIT_GRAPH is unset) restores the eager commit loop cleanly.
inline bool hg_commit_graph_on() {
    if (const char* v = hg_env("HG_COMMIT_GRAPH")) return v[0] != '0';
    if (const char* v = hg_env("HG_M8_COMMIT_GRAPH")) return v[0] != '0';
    return true;
}

// ------------------------------------------------------------------ v0.4.0 M15 (residency auto-tiering & env law)
/// v0.4.0 M15: hardware-capability auto-tiering for high-VRAM MoE residency (>= 85% of routed experts
/// resident in VRAM at boot).  `env_val` accepts:
///   - "1" / "true" / "on"   -> force ON (used for 12 GB forced-ON bit-exactness gates)
///   - "0" / "false" / "off" -> force OFF (kill switch / A/B baseline)
///   - "" / "auto" (default) -> ON iff total_routed_experts > 0 &&
///                              vram_expert_slots * 100 >= 85 * total_routed_experts.
/// Keeps < 85% hosts (e.g. 12 GB Flash-Next at 16.4%) 100% untouched (0 B extra VRAM, 0 log/launch diff).
inline bool v2_resolve_high_vram_fastpath(int64_t vram_expert_slots,
                                          int64_t total_routed_experts,
                                          const std::string& env_val) {
    if (!env_val.empty() && env_val != "auto" && env_val != "AUTO") {
        if (env_val == "0" || env_val == "false" || env_val == "FALSE" ||
            env_val == "off" || env_val == "OFF") return false;
        return true;
    }
    if (total_routed_experts <= 0 || vram_expert_slots <= 0) return false;
    return (vram_expert_slots * 100) >= (85 * total_routed_experts);
}

// M7-A fast MoE combine mode: "auto" (default), "1"/"true"/"on", or "0"/"false"/"off".
inline std::string hg_m7a_fast_combine_mode() { return hg_env_str("HG_M7A_FAST_COMBINE", "auto"); }

// Whole-step SM-wait mode: HG_WS_SM_WAIT takes precedence; falls back to legacy HG_M9D_WS_SM_WAIT when
// unset or empty; defaults to "auto".
inline std::string hg_ws_sm_wait_mode() {
    const char* v = hg_env("HG_WS_SM_WAIT");
    if (v && *v) return std::string(v);
    const char* legacy = hg_env("HG_M9D_WS_SM_WAIT");
    if (legacy && *legacy) return std::string(legacy);
    return "auto";
}

// Fused LoRA path toggle. Default ON; HG_LORA_FUSED=0 selects the 2-stage LoRA path for A/B testing.
inline bool hg_lora_fused_on() { return hg_env_bool("HG_LORA_FUSED", true); }

// ------------------------------------------------------------------ v0.4.0 M16 (chaining & ngram corpus)
// Hybrid neural-tail lookup chaining: extends confident neural draft prefixes with read-only n-gram
// suffix continuations (default ON).
inline bool hg_hybrid_lookup_chain_on() { return hg_env_bool("HG_HYBRID_LOOKUP_CHAIN", true); }
inline long long hg_hybrid_chain_min_match() { return hg_env_i64("HG_HYBRID_CHAIN_MIN_MATCH", 3); }
inline double hg_hybrid_chain_conf() { return hg_env_f64("HG_HYBRID_CHAIN_CONF", 0.35); }

// Cross-slot verified reply corpus ring for zero-VRAM n-gram suffix lookup (default ON).
inline bool hg_ngram_corpus_on() { return hg_env_bool("HG_NGRAM_CORPUS", true); }
inline long long hg_ngram_corpus_cap() { return hg_env_i64("HG_NGRAM_CORPUS_TOKENS", 65536); }

// ------------------------------------------------------------------ v0.4.0 M17-1 (async warmup & two-timescale rerank)
inline bool hg_async_warmup_mode(bool has_ranking, bool is_hybrid_host_mode,
                                 bool res_async_on, float route_prior) {
    if (!has_ranking || is_hybrid_host_mode) return false;
    const char* raw = hg_env("HG_ASYNC_WARMUP");
    if (!raw || !*raw) return res_async_on && (route_prior == 0.0f);
    const std::string v = hg_env_detail::to_lower_ascii(raw);
    if (v == "auto") return res_async_on && (route_prior == 0.0f);
    if (v == "1" || v == "true" || v == "on" || v == "yes") return true;
    if (v == "0" || v == "false" || v == "off" || v == "no") return false;
    return res_async_on && (route_prior == 0.0f);
}

inline int64_t hg_async_warmup_slice_slots() {
    const long long v = hg_env_i64("HG_ASYNC_WARMUP_SLOTS", 128);
    return static_cast<int64_t>(std::max<long long>(16, std::min<long long>(4096, v)));
}

inline int64_t hg_expert_rerank_law(bool has_offline_profile, bool res_async_on, float route_prior) {
    (void) has_offline_profile;
    (void) res_async_on;
    (void) route_prior;
    if (const char* raw_law = hg_env("HG_RES_ADAPT_LAW"); raw_law && *raw_law) {
        return std::max<int64_t>(0, std::min<int64_t>(2, static_cast<int64_t>(std::atoll(raw_law))));
    }
    const char* rr = hg_env("HG_EXPERT_RERANK");
    if (!rr || !*rr) return 1;
    const std::string v = hg_env_detail::to_lower_ascii(rr);
    if (v == "auto" || v == "1" || v == "true" || v == "on" || v == "yes" || v == "legacy") return 1;
    if (v == "2" || v == "twoscale") return 2;
    if (v == "0" || v == "false" || v == "off" || v == "no" || v == "static" || v == "none") return 0;
    return 1;
}

// ------------------------------------------------------------------ v0.4.0 M17-D (auto PCIe expert share)
enum class PcieFracMode : uint8_t { kOff = 0, kFixed = 1, kAuto = 2 };
struct PcieFracSpec {
    PcieFracMode mode = PcieFracMode::kOff;
    double fixed_frac = 0.0;
    bool cli_numeric_held_off = false;
    double held_off_cli_val = 0.0;
};

inline PcieFracSpec hg_resolve_pcie_frac(const std::string& cli_arg, bool levers_on) {
    const char* env_raw = hg_env("HG_PCIE_FRAC");
    if (env_raw && *env_raw) {
        const std::string ev = hg_env_detail::to_lower_ascii(env_raw);
        if (ev == "auto") return {PcieFracMode::kAuto, 0.0, false, 0.0};
        if (ev == "0" || ev == "0.0" || ev == "off" || ev == "false" || ev == "no")
            return {PcieFracMode::kOff, 0.0, false, 0.0};
        const double f = std::atof(env_raw);
        if (f > 0.0) return {PcieFracMode::kFixed, std::min(1.0, f), false, 0.0};
        return {PcieFracMode::kOff, 0.0, false, 0.0};
    }
    if (cli_arg.empty()) return {PcieFracMode::kOff, 0.0, false, 0.0};
    const std::string cv = hg_env_detail::to_lower_ascii(cli_arg.c_str());
    if (cv == "0" || cv == "0.0" || cv == "off" || cv == "false" || cv == "no")
        return {PcieFracMode::kOff, 0.0, false, 0.0};
    if (cv == "auto") return {PcieFracMode::kAuto, 0.0, false, 0.0};
    const double cf = std::atof(cli_arg.c_str());
    if (cf <= 0.0) return {PcieFracMode::kOff, 0.0, false, 0.0};
    if (levers_on) return {PcieFracMode::kFixed, std::min(1.0, cf), false, 0.0};
    return {PcieFracMode::kOff, 0.0, true, cf};
}

inline PcieFracSpec hg_resolve_pcie_frac(const std::string& cli_arg) {
    return hg_resolve_pcie_frac(cli_arg, hg_env("HG_LEVERS") != nullptr);
}

inline double hg_pcie_auto_max_frac() {
    const double v = hg_env_f64("HG_PCIE_AUTO_MAX", 0.55);
    return std::max(0.05, std::min(0.85, v));
}

// ------------------------------------------------------------------ v0.4.0 M18-A (tap flight recorder & watch mode)
inline std::string hg_tap_capture_dir() { return hg_env_str("HG_TAP_CAPTURE", ""); }

inline int64_t hg_tap_capture_budget_bytes() {
    const int64_t mib = std::max<int64_t>(
        8, std::min<int64_t>(64LL << 10, static_cast<int64_t>(hg_env_i64("HG_TAP_CAPTURE_BUDGET_MIB", 512))));
    return mib << 20;
}

inline int64_t hg_tap_capture_shard_bytes() {
    const int64_t mib = std::max<int64_t>(
        1, std::min<int64_t>(1024, static_cast<int64_t>(hg_env_i64("HG_TAP_CAPTURE_SHARD_MIB", 32))));
    return mib << 20;
}

inline int hg_tap_capture_stride(int active_c) {
    const char* raw = hg_env("HG_TAP_CAPTURE_STRIDE");
    if (raw && *raw) {
        const std::string v = hg_env_detail::to_lower_ascii(raw);
        if (v != "auto") {
            const long long s = std::atoll(raw);
            if (s >= 1) return static_cast<int>(std::min<long long>(s, 1024));
        }
    }
    return (active_c <= 3) ? 1 : std::max(2, active_c / 2);
}

inline bool hg_watch_draft_model_on() { return hg_env_bool("HG_WATCH_DRAFT_MODEL", false); }

// ------------------------------------------------------------------ v0.4.0 M19-1 (adaptive auto controllers)
inline bool hg_specpilot_crossover_auto(bool cli_specpilot_auto = false) {
    const char* pp = hg_env("HG_PINGPONG_MIN_T");
    if (pp && *pp) return hg_env_detail::to_lower_ascii(pp) == "auto";
    if (cli_specpilot_auto) return true;
    const char* sp = hg_env("HG_SPECPILOT");
    return sp && hg_env_detail::to_lower_ascii(sp) == "auto";
}

inline bool hg_draft_conf_auto(bool cli_auto = false) {
    const char* raw = hg_env("HG_DRAFT_CONF");
    if (raw && *raw) return hg_env_detail::to_lower_ascii(raw) == "auto";
    return cli_auto;
}

inline bool hg_hybrid_chain_conf_auto() {
    const char* raw = hg_env("HG_HYBRID_CHAIN_CONF");
    if (!raw || !*raw) return true;
    return hg_env_detail::to_lower_ascii(raw) == "auto";
}

inline bool hg_res_cadence_auto(bool cli_auto = false) {
    const char* raw = hg_env("HG_RES_CADENCE");
    if (raw && *raw) {
        const std::string v = hg_env_detail::to_lower_ascii(raw);
        if (v == "auto" || v == "1" || v == "on" || v == "true" || v == "yes") return true;
        if (v == "0" || v == "off" || v == "false" || v == "no") return false;
    }
    const char* ep = hg_env("HG_RES_EPOCH");
    if (ep && *ep && hg_env_detail::to_lower_ascii(ep) == "auto") return true;
    const char* sw = hg_env("HG_RES_SWAPS");
    if (sw && *sw && hg_env_detail::to_lower_ascii(sw) == "auto") return true;
    return cli_auto;
}

inline bool hg_prefix_tokens_auto(bool cli_auto = false) {
    const char* raw = hg_env("HG_PREFIX_TOKENS");
    if (raw && *raw) return hg_env_detail::to_lower_ascii(raw) == "auto";
    return cli_auto;
}

inline bool hg_qasplit_smin_auto() {
    const char* raw = hg_env("HG_QASPLIT_SMIN");
    return raw && hg_env_detail::to_lower_ascii(raw) == "auto";
}

inline bool hg_coalesce_defer_auto() {
    const char* raw = hg_env("HG_COALESCE_DEFER");
    return raw && hg_env_detail::to_lower_ascii(raw) == "auto";
}

// Explicit operator interleave slice override (returns true only for a positive integer).
inline bool hg_interleave_chunk_tokens_env(int64_t& out_explicit_tokens) {
    out_explicit_tokens = 0;
    const char* raw = hg_env("HG_INTERLEAVE_CHUNK_TOKENS");
    if (!raw || !*raw) return false;
    if (hg_env_detail::to_lower_ascii(raw) == "auto") return false;
    const long long val = std::atoll(raw);
    if (val > 0) {
        out_explicit_tokens = static_cast<int64_t>(val);
        return true;
    }
    return false;
}

inline int hg_pool_auto_tasks_min_rows() {
    const char* raw = hg_env("HG_POOL_AUTO_TASKS");
    if (!raw || !*raw) return 0;
    const std::string v = hg_env_detail::to_lower_ascii(raw);
    if (v == "0" || v == "off" || v == "false" || v == "no") return 0;
    if (v == "auto" || v == "1" || v == "on" || v == "true" || v == "yes") return 32;
    const long long n = std::atoll(raw);
    if (n <= 0) return 0;
    return static_cast<int>(std::max<long long>(16, std::min<long long>(4096, n)));
}

inline int hg_pool_auto_tasks_for_pool_threads(int64_t pool_threads) {
    const char* raw = hg_env("HG_POOL_AUTO_TASKS");
    if (!raw || !*raw) return 0;
    const std::string v = hg_env_detail::to_lower_ascii(raw);
    if (v == "0" || v == "off" || v == "false" || v == "no") return 0;
    if (v == "auto" || v == "1" || v == "on" || v == "true" || v == "yes")
        return (pool_threads >= 16) ? 32 : 0;
    return hg_pool_auto_tasks_min_rows();
}

inline bool hg_pool_hybrid_ecores_on() {
    const char* raw = hg_env("HG_POOL_HYBRID_ECORES");
    if (!raw || !*raw) return true;
    const std::string v = hg_env_detail::to_lower_ascii(raw);
    if (v == "0" || v == "off" || v == "false" || v == "no") return false;
    return true;
}

inline void v2_resolve_hybrid_pool_open(int explicit_threads, bool is_hybrid, int p_cores, int e_cores,
                                        int affinity_enum, bool explicit_affinity_set, bool hybrid_ecores_on,
                                        int default_non_hybrid, int& out_nw, int& out_affinity_enum) {
    constexpr int kAffAuto = 0;
    constexpr int kAffAll = 2;
    if (is_hybrid && e_cores > p_cores && explicit_threads <= 0 &&
        affinity_enum == kAffAuto && !explicit_affinity_set && hybrid_ecores_on) {
        out_nw = 0;
        out_affinity_enum = kAffAll;
        return;
    }
    out_affinity_enum = affinity_enum;
    if (explicit_threads > 0) {
        out_nw = explicit_threads;
    } else if (is_hybrid && affinity_enum != kAffAll) {
        out_nw = 0;
    } else {
        out_nw = default_non_hybrid;
    }
}

inline int64_t v2_compute_auto_prefix_tokens(int64_t kv_free_bytes, int64_t kv_bytes_per_tok,
                                             int active_c, int64_t live_expert_slots,
                                             int64_t alloc_expert_slots, int64_t free_vram_mib,
                                             int64_t reserve_mib) {
    const int64_t bpt = std::max<int64_t>(1, kv_bytes_per_tok);
    const int64_t half_kv_toks = (std::max<int64_t>(0, kv_free_bytes) / (2 * bpt)) & ~63LL;
    if (active_c <= 2 && live_expert_slots >= alloc_expert_slots && free_vram_mib >= reserve_mib + 384) {
        return std::max<int64_t>(65536LL, std::min<int64_t>(131072LL, half_kv_toks));
    }
    if (active_c >= 4 || live_expert_slots < alloc_expert_slots || free_vram_mib < reserve_mib + 192) {
        return std::max<int64_t>(16384LL, std::min<int64_t>(49152LL, half_kv_toks));
    }
    return 65536LL;
}

inline int64_t v2_resolve_serve_auto_prefix_tokens(
    int64_t total_vram_mib, int64_t kv_bytes_per_tok, int64_t basin_spill_after,
    int active_c, int64_t live_expert_slots, int64_t alloc_expert_slots,
    int64_t slot_bytes, int64_t pool_free_bytes, int64_t pinned_kv_bytes) {
    const int64_t admit_floor_slots = (std::max<int64_t>(0, alloc_expert_slots) * 3) / 4;
    const int64_t elastic_tier_bytes =
        std::max<int64_t>(0, live_expert_slots - admit_floor_slots) * std::max<int64_t>(0, slot_bytes);
    const int64_t eff_kv_bytes =
        std::max<int64_t>(0, pool_free_bytes) + std::max<int64_t>(0, pinned_kv_bytes) + elastic_tier_bytes;
    const int64_t bpt = std::max<int64_t>(1, kv_bytes_per_tok);
    const int64_t half_toks = (eff_kv_bytes / (2 * bpt)) & ~63LL;
    const int64_t spill_aligned = (basin_spill_after > 0) ? ((basin_spill_after + 63LL) & ~63LL) : 16384LL;
    const int64_t single_conv_floor = std::max<int64_t>(16384LL, spill_aligned);
    if (active_c <= 2) {
        const int64_t hi = (total_vram_mib >= 20000) ? 131072LL : 65536LL;
        const int64_t base_lo = (total_vram_mib >= 20000) ? 98304LL : 32768LL;
        const int64_t lo = std::min<int64_t>(hi, std::max<int64_t>(base_lo, single_conv_floor));
        return std::min<int64_t>(hi, std::max<int64_t>(lo, half_toks)) & ~63LL;
    }
    if (active_c == 3 && live_expert_slots >= admit_floor_slots) {
        return ((total_vram_mib >= 20000) ? std::max<int64_t>(65536LL, single_conv_floor)
                                          : std::max<int64_t>(32768LL, single_conv_floor)) & ~63LL;
    }
    const int64_t hi_p = (total_vram_mib >= 20000) ? 65536LL : 32768LL;
    const int64_t lo_p = std::min<int64_t>(hi_p, single_conv_floor);
    return std::min<int64_t>(hi_p, std::max<int64_t>(lo_p, half_toks)) & ~63LL;
}

inline void v2_reclaim_kv_targets(int64_t want_bytes, int64_t page_bytes, int64_t free_cached,
                                  int64_t pool_free_bytes, int64_t& out_evict_pages,
                                  int64_t& out_release_bytes) {
    if (want_bytes <= 0) {
        out_evict_pages = 0;
        out_release_bytes = 0;
        return;
    }
    const int64_t pb = page_bytes > 0 ? page_bytes : 1;
    const int64_t want_pages = (want_bytes + pb - 1) / pb;
    out_evict_pages = std::min<int64_t>(std::max<int64_t>(0, free_cached), want_pages);
    out_release_bytes = std::min<int64_t>(want_bytes, std::max<int64_t>(0, pool_free_bytes));
}

inline int hg_mtp_max_steps_cap(bool experts_in_vram) {
    const char* raw = hg_env("HG_MTP_MAX_STEPS");
    if (!raw || !*raw) return experts_in_vram ? 3 : 2;
    if (hg_env_detail::to_lower_ascii(raw) == "auto") return experts_in_vram ? 3 : 2;
    return std::max(1, std::min(7, static_cast<int>(std::atoll(raw))));
}

inline double v2_compute_auto_qasplit_smin(double ewma_tpot_ms, double sla_ms = 40.0) {
    const double sla = std::max(1.0, sla_ms);
    if (ewma_tpot_ms <= 0.5 * sla) return 0.12;
    const double v = 0.12 + 0.33 * (ewma_tpot_ms - 0.5 * sla) / (0.5 * sla);
    return std::max(0.12, std::min(0.45, v));
}

inline int64_t v2_compute_auto_coalesce_defer_ms(double inter_arrival_ewma_ms) {
    if (inter_arrival_ewma_ms > 120.0) return 0;
    const int64_t ms = (int64_t) std::llround(25.0 * (120.0 - inter_arrival_ewma_ms) / 90.0);
    return std::max<int64_t>(4LL, std::min<int64_t>(25LL, ms));
}

// ------------------------------------------------------------------ v0.4.4 M19-R (rank-major tier & usage override)
inline bool hg_env_bool_words(const char* name, bool def) {
    const char* raw = hg_env(name);
    if (!raw || !*raw) return def;
    const std::string v = hg_env_detail::to_lower_ascii(raw);
    if (v == "0" || v == "false" || v == "off" || v == "no") return false;
    if (v == "1" || v == "true" || v == "on" || v == "yes") return true;
    return def;
}
inline bool hg_rank_major_tier_on() { return hg_env_bool_words("HG_RANK_MAJOR_TIER", true); }
inline bool hg_usage_override_profile_on() { return hg_env_bool_words("HG_USAGE_OVERRIDE_PROFILE", true); }
inline int64_t hg_usage_override_min_windows() {
    return std::max<int64_t>(1, (int64_t) hg_env_i64("HG_USAGE_OVERRIDE_MIN_WINDOWS", 64));
}
inline bool hg_pcie_wddm_auto_on() { return hg_env_bool_words("HG_PCIE_WDDM_AUTO", false); }

// ------------------------------------------------------------------ v0.4.5 M19-S (auto state-io host MiB & concurrent prefill chunk)
inline int64_t v2_compute_auto_state_io_host_mib(int64_t host_ram_mib, int64_t model_host_arena_mib) {
    if (host_ram_mib <= 0) return 2048;
    const int64_t avail_mib = host_ram_mib - std::max<int64_t>(0, model_host_arena_mib) - 8192;
    const int64_t cap = (host_ram_mib >= 90000) ? 16384 : ((host_ram_mib >= 56000) ? 8192 : 4096);
    const int64_t half = (avail_mib > 0) ? (avail_mib / 2) : 0;
    const int64_t clamped = std::max<int64_t>(2048, std::min<int64_t>(cap, half));
    return (clamped / 256) * 256;
}

inline bool hg_state_io_host_mib_env(bool& out_auto, int64_t& out_explicit_mib) {
    out_auto = false;
    out_explicit_mib = 0;
    const char* raw = hg_env("HG_STATE_IO_HOST_MIB");
    if (!raw || !*raw) return false;
    const std::string v = hg_env_detail::to_lower_ascii(raw);
    if (v == "auto") {
        out_auto = true;
        return true;
    }
    const long long val = std::atoll(raw);
    if (val > 0) {
        out_explicit_mib = static_cast<int64_t>(val);
        return true;
    }
    return false;
}

inline int64_t hg_concurrent_prefill_chunk_tokens() {
    const char* raw = hg_env("HG_CONCURRENT_PREFILL_CHUNK_TOKENS");
    if (!raw || !*raw) return -1;
    const std::string v = hg_env_detail::to_lower_ascii(raw);
    if (v == "auto") return -1;
    if (v == "0" || v == "off" || v == "false" || v == "no") return 0;
    const long long val = std::atoll(raw);
    if (val > 0) {
        return static_cast<int64_t>(std::max<long long>(256, std::min<long long>(65536, val)));
    }
    return -1;
}

inline int64_t v2_resolve_concurrent_prefill_chunk(int64_t configured_chunk, int64_t total_vram_mib,
                                                   int active_non_hold, int64_t env_setting,
                                                   bool is_coalesced_wave = false) {
    if (configured_chunk <= 0 || env_setting == 0 || active_non_hold < 2) return configured_chunk;
    if (env_setting > 0) return std::min<int64_t>(configured_chunk, env_setting);
    // M19-Y: a coalesced wave (BCO prompts read in ONE layer-major pass) is not the per-slot concurrent prefill this
    // resolver caps: its rows share one streamed expert read, so the sub-15500 MiB 4096 cap does not apply.  An
    // explicit HG_CONCURRENT_PREFILL_CHUNK_TOKENS still wins above.
    if (is_coalesced_wave) return configured_chunk;
    if (total_vram_mib > 0 && total_vram_mib < 15500) {
        return std::min<int64_t>(configured_chunk, 4096);
    }
    return configured_chunk;
}

inline int64_t hg_state_io_min_free_ram_mib() {
    const char* raw = hg_env("HG_STATE_IO_MIN_FREE_RAM_MIB");
    if (!raw || !*raw) return 8192;
    char* end = nullptr;
    const long long val = std::strtoll(raw, &end, 10);
    if (end == raw) return 8192;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0' || val <= 0) return 8192;
    return static_cast<int64_t>(std::max<long long>(1024, std::min<long long>(65536, val)));
}

inline int64_t v2_recalibrate_auto_state_io_host_mib(int64_t current_budget_mib, int64_t held_mib,
                                                     int64_t avail_mib, int64_t total_host_ram_mib,
                                                     int64_t reserve_floor_mib) {
    if (avail_mib <= 0) return current_budget_mib > 0 ? current_budget_mib : 2048;
    const int64_t max_cap_mib = (total_host_ram_mib >= 90000) ? 24576 : 16384;
    const int64_t floor_mib = std::max<int64_t>(1024, reserve_floor_mib);
    const int64_t cur_mib = (current_budget_mib > 0) ? current_budget_mib : 2048;
    const int64_t h_mib = std::max<int64_t>(0, held_mib);
    if (avail_mib < floor_mib) {
        const int64_t raw = h_mib - (floor_mib - avail_mib);
        const int64_t clamped = std::max<int64_t>(1024, std::min<int64_t>(max_cap_mib, raw));
        return (clamped / 64) * 64;
    }
    const int64_t raw = h_mib + (avail_mib - floor_mib) / 2;
    const int64_t clamped = std::max<int64_t>(2048, std::min<int64_t>(max_cap_mib, raw));
    const int64_t target_mib = (clamped / 256) * 256;
    const int64_t delta = (target_mib > cur_mib) ? (target_mib - cur_mib) : (cur_mib - target_mib);
    if (delta >= 256) return target_mib;
    return cur_mib;
}

}  // namespace hydragen
