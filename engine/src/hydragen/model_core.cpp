// src/hydragen/model_core.cpp - the load order that makes a live capacity census mean what it says.
//
// The order is the point.  On a 12 GB card the tiers compete for the same bytes, and a census taken in the
// wrong order reports slots the card does not have:
//
//   1. the dense weights (the fixed cost - 4.5 GiB of engine-form weights, native projections included),
//   2. the caller's conversation pool (KV pages + per-stream GDN/PLE state), which the caller has already
//      taken by the time open_expert_tier runs,
//   3. the expert tier, sized from cudaMemGetInfo AFTER step 2, minus the reserve the engine never spends.
//
// Step 3 therefore measures the card, not a plan.  `expert_slots_live()` is what M1-G1 reads.
#include "hydragen/model_core.hpp"
#include "hydragen/hg_env.hpp"        // M6 (§357): unified env lookup (HG_* > HYDRAGEN_V2_* > STRATA_*)

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>

#ifdef _WIN32
// M6-Win (§358): NOMINMAX keeps windows.h's min/max macros from breaking the std::min call below
// (C2589). Guarded: the non-Windows branch is untouched.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>   // PROCESS_MEMORY_COUNTERS; K32GetProcessMemoryInfo itself lives in kernel32
#endif

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"   // the pack's expert blob layout: native or canonical

namespace hydragen {
namespace nib = strata::core::nibble;

namespace {
std::string cuda_err(const std::string& what, cudaError_t e) {
    return what + ": " + cudaGetErrorString(e);
}
std::string free_mib(int64_t& free_b, int64_t& total_b) {
    cudaMemGetInfo(reinterpret_cast<size_t*>(&free_b), reinterpret_cast<size_t*>(&total_b));
    return "free " + std::to_string(free_b >> 20) + " MiB of " + std::to_string(total_b >> 20) + " MiB";
}
}  // namespace

ModelCore::~ModelCore() { close(); }

bool ModelCore::open(const Config& cfg, std::string& err) {
    if (loaded_) { err = "ModelCore::open: already loaded"; return false; }
    if (cfg.native_shards.empty()) { err = "ModelCore::open: no model shards given"; return false; }

    // ---- 0. shard discovery + geometry & architecture adapter, from the model file itself -----
    // M10-B1 / v0.3.1: resolve multi-shard GGUF paths before reading shard-0 metadata so passing
    // either 00001-of-0000N or 00002-of-0000N works seamlessly; the resolved IModelArchAdapter
    // owns derive_geometry + validate_kernel_support (no kCompiledGeometry single-shape lock).
    const bool direct_gguf = cfg.pack_dir.empty();
    std::vector<std::string> shards = cfg.native_shards;
    if (direct_gguf && shards.size() == 1) {
        try {
            shards = strata::gguf_split_paths(shards[0]);
        } catch (const std::exception& e) {
            err = std::string("ModelCore: direct GGUF shard discovery: ") + e.what();
            return false;
        }
    }
    std::string general_arch;
    try {
        strata::GgufFile f(shards[0]);
        std::string gerr;
        if (!strata::core::read_model_geometry(f, g_, gerr)) {
            err = "ModelCore: geometry: " + gerr;
            return false;
        }
        if (const strata::MetaValue* v = f.get("general.architecture")) general_arch = v->s;
    } catch (const std::exception& e) {
        err = std::string("ModelCore: cannot read the model header ") + shards[0] + ": " + e.what();
        return false;
    }
    adapter_ = ArchAdapterRegistry::create_for_arch(general_arch);
    if (!adapter_) {
        const ArchFamily fam = g_.family == strata::ModelFamily::Qwen4Exp ? ArchFamily::kQwen4Exp
                             : g_.family == strata::ModelFamily::Qwen35Moe ? ArchFamily::kQwen35Moe
                             : ArchFamily::kUnknown;
        adapter_ = ArchAdapterRegistry::create(fam);
    }
    if (!adapter_) {
        err = "ModelCore: no IModelArchAdapter registered for architecture '" + general_arch + "'";
        return false;
    }
    if (!adapter_->derive_geometry(g_, rg_, err)) {
        err = "ModelCore: adapter derive_geometry: " + err;
        adapter_.reset();
        return false;
    }
    if (!adapter_->validate_kernel_support(rg_, err)) {
        err = "ModelCore: unsupported kernel geometry: " + err;
        adapter_.reset();
        return false;
    }

    // ---- 1. the expert layout, then the dense weights ---------------------------------------
    // M10-A2: when pack_dir is empty, load directly from the GGUF shards (zero offline --pack).
    if (direct_gguf) {
        if (!strata::kernels::cpu::expert_layout_load_from_gguf(shards, g_.n_layers, g_.n_expert, err)) {
            err = "ModelCore: direct GGUF expert layout: " + err;
            return false;
        }
    } else if (!strata::kernels::cpu::expert_layout_load(cfg.pack_dir, g_.n_layers, g_.n_expert, err)) {
        err = "ModelCore: expert layout: " + err;
        return false;
    }
    std::set<std::string> skip;
    const bool inc_ple_key = cfg.include_ple_key && rg_.has_ple;
    if (!strata::core::NativeDense::served_names(shards, inc_ple_key, skip, err, g_.n_layers)) {
        err = "ModelCore: native projection survey: " + err;
        return false;
    }
    // The rest of the skip set is the same law the shipped engine applies, and for the same reason: a native
    // pack holds these tensors ONLY in GGUF form, so loading them canonically is impossible, not wasteful.
    // `output.weight` belongs to NativeHead, `token_embd.weight` to NativeEmbed, and the PLE key's canonical
    // copy exists only in a non-native pack.
    const bool native_pack = strata::kernels::cpu::expert_layout().native;
    skip.insert("output.weight");
    if (!native_pack) skip.erase("blk.1.ple_key.weight");
    if (direct_gguf && rg_.has_ple) {
        // Check directly from GGUF whether blk.1.ple_key.weight is unquantized float (F32/F16/BF16).
        try {
            strata::GgufModel gm(shards);
            if (const strata::TensorInfo* pt = gm.find("blk.1.ple_key.weight")) {
                if (pt->type == 0 || pt->type == 1 || pt->type == 30) skip.erase("blk.1.ple_key.weight");
            }
        } catch (const std::exception& e) {
            err = std::string("ModelCore: direct GGUF PLE key survey: ") + e.what();
            return false;
        }
    } else if (!direct_gguf && native_pack && rg_.has_ple &&
               !strata::core::NativeDense::keep_unquantized_ple_key(cfg.pack_dir, skip, err)) {
        err = "ModelCore: PLE key survey: " + err;
        return false;
    }
    if (native_pack) skip.insert("token_embd.weight");
    if (!direct_gguf && rg_.has_hc && strata::core::NativeDense::hc_q8_requested())
        strata::core::NativeDense::add_hc_skip(cfg.pack_dir, skip);

    uint64_t pool_bytes = 0;
    const bool sized_ok = direct_gguf
        ? strata::core::WeightTable::pool_bytes_gguf(shards, pool_bytes, err, skip.empty() ? nullptr : &skip, g_.n_layers)
        : strata::core::WeightTable::pool_bytes(cfg.pack_dir, pool_bytes, err, skip.empty() ? nullptr : &skip);
    if (!sized_ok) {
        err = "ModelCore: arena size: " + err;
        return false;
    }
    {
        int64_t fb = 0, tb = 0;
        const cudaError_t ce = pool_bytes > 0 ? cudaMalloc(&weight_arena_, pool_bytes) : cudaSuccess;
        if (ce != cudaSuccess) {
            weight_arena_ = nullptr;
            cudaGetLastError();
            err = cuda_err("ModelCore: cudaMalloc(" + std::to_string(pool_bytes >> 20) + " MiB for the weight arena)",
                           ce) + " while " + free_mib(fb, tb);
            return false;
        }
    }
    weight_arena_bytes_ = pool_bytes;
    const bool loaded_wt = direct_gguf
        ? wt_.load_gguf(shards, weight_arena_, pool_bytes, err, skip.empty() ? nullptr : &skip, g_.n_layers)
        : wt_.load(cfg.pack_dir, weight_arena_, pool_bytes, err, skip.empty() ? nullptr : &skip);
    if (!loaded_wt) {
        err = "ModelCore: weights: " + err;
        return false;
    }
    if (!dense_.load(shards, wt_, err, inc_ple_key, 0, g_.n_layers, /*skip_arch_guard=*/true)) {
        err = "ModelCore: native projections: " + err;
        return false;
    }

    // ---- 2. the host expert source -----------------------------------------------------------
    // Host memory, not VRAM.  kArena (the shipped posture): the 39.97 GiB IQ3 arena the CPU pool reads
    // for the experts VRAM does not hold.  kHybrid/kMmap (§355 M2-C): the FileExpertSource instead -
    // experts.bin mapped read-only, or (native packs, set_gguf) the GGUF shards in place - which costs
    // 0 B of anonymous pinned RAM at open; kHybrid's pinned-hot complement arrives in
    // pin_host_expert_tier, after the VRAM tier has filled.
    host_mode_ = cfg.host_expert_mode;
    host_expert_pin_bytes_ = cfg.host_expert_pin_bytes;
    host_expert_headroom_bytes_ = cfg.host_expert_headroom_bytes;
    if (host_mode_ == HostExpertMode::kArena) {
        arena_src_.reset(new strata::core::ArenaExpertSource());
        arena_src_->set_gguf(shards[0]);
        if (!arena_src_->open(cfg.pack_dir, g_.n_layers, g_.n_expert, cfg.threads, err)) {
            arena_src_.reset();
            err = "ModelCore: expert arena: " + err;
            return false;
        }
        src_ = arena_src_.get();
    } else {
        file_src_.reset(new strata::core::FileExpertSource());
        file_src_->set_gguf(shards[0]);
        if (!file_src_->open(cfg.pack_dir, g_.n_layers, g_.n_expert, err)) {
            file_src_.reset();
            err = "ModelCore: expert file source: " + err;
            return false;
        }
        src_ = file_src_.get();
        // The shipped Linux file-tier posture, mirrored (generate.cpp:8092, :8119-8128): with the GGUF in place the
        // tier reads whole blobs with pread on I/O threads instead of faulting the mapping, and a RAM budget first
        // asks whether the file cache could keep the experts beside it at all (#286).  ModelCore has to make these
        // calls because the v2 core never opened a FileExpertSource before: without them the VRAM fill and the
        // complement copy would fault ~22 GiB of shard pages into THIS process, and VmHWM - the number the host-tier
        // bars are written against - would read the file cache as if it were a second pinned arena.
        if (host_mode_ == HostExpertMode::kHybrid && host_expert_pin_bytes_ > 0) {
            std::string why;
            const bool ub = file_src_->set_unbuffered((uint64_t) host_expert_pin_bytes_, why);
            std::fprintf(stderr, "hydragen v2 host tier: the file tier reads %s (%s)\n",
                         ub ? "unbuffered" : "through the file cache", why.c_str());
        }
        // §406(a): io prefetch is OFF unless HG_IO_PREFETCH=1 says otherwise (M6 §357: the legacy
        // STRATA_IO_PREFETCH spelling still resolves through hg_env with a one-time deprecation warning).
        // v2 never calls prefetch(), so the io_pf_ path only ever taxed the read that was already in hand:
        // three mincore() probes per cold blob (~1.24M mmap_lock syscalls per board) AND blob_parts()
        // returning 0 (expert_source.cpp:4694), which forces every staging copy through blob()'s pageable
        // stage_buf_.  The Linux file-tier default stays available to operators verbatim; it is simply no
        // longer the engine's default.
        const char* io_env = hg_env("HG_IO_PREFETCH");
        const bool io_on = io_env != nullptr && io_env[0] != '\0' && std::atoi(io_env) != 0;
        if (io_on) {
            const char* th = hg_env("HG_IO_PF_THREADS");
            file_src_->set_io_prefetch(true, th != nullptr ? std::atoi(th) : 0);
            std::fprintf(stderr, "hydragen v2 host tier: io prefetch %s (the Linux file-tier default)\n",
                         file_src_->io_prefetch() ? "on" : "unavailable");
        }
        std::fprintf(stderr, "hydragen v2 host tier: %s source, gguf_mode=%d (0 B pinned at open)\n",
                     host_expert_mode_name(host_mode_), (int) file_src_->gguf_mode());
    }

    // ---- 3. embed + head --------------------------------------------------------------------
    if (!embed_.load(shards, g_.n_embd, g_.n_vocab, err, /*skip_arch_guard=*/true)) {
        err = "ModelCore: token embedding: " + err;
        return false;
    }
    strata::core::set_native_embed(&embed_);
    if (!head_.load(shards, g_.n_embd, g_.n_vocab, err, /*skip_arch_guard=*/true)) {
        err = "ModelCore: output projection: " + err;
        return false;
    }

    // ---- 4. the static residency plan (the tier itself opens in open_expert_tier) ----------
    if (!cfg.expert_profile.empty()) {
        if (!strata::core::read_expert_profile(cfg.expert_profile, g_.n_layers, g_.n_expert, ranked_, profile_slots_, err)) {
            err = "ModelCore: expert profile: " + err;
            return false;
        }
    }

    fixed_bytes_ = (int64_t) weight_arena_bytes_ + (int64_t) dense_.weight_bytes() +
                   (int64_t) head_.weight_bytes() + (int64_t) embed_.bytes();
    loaded_ = true;
    return true;
}

bool ModelCore::open_expert_tier(int64_t budget_bytes, int64_t reserve_bytes, std::string& err,
                                 bool rebalance, int min_slots_per_layer,
                                 const std::vector<int64_t>* visit_weights) {
    if (!loaded_) { err = "ModelCore::open_expert_tier: the model is not loaded"; return false; }
    if (cache_.valid()) { err = "ModelCore::open_expert_tier: the tier is already open"; return false; }

    // Ask the card, not the plan.  Whatever the caller intended, the tier can only be as large as the VRAM
    // that is free NOW (the conversation pool has already taken its share) minus the reserve.
    int64_t fb = 0, tb = 0;
    cudaMemGetInfo(reinterpret_cast<size_t*>(&fb), reinterpret_cast<size_t*>(&tb));
    int64_t want = std::min(budget_bytes, (int64_t) fb - reserve_bytes);
    if (want <= 0) {
        err = "ModelCore::open_expert_tier: no room beside the conversation pool (" + free_mib(fb, tb) +
              ", reserve " + std::to_string(reserve_bytes >> 20) + " MiB)";
        return false;
    }

    // Per-layer slots: every layer gets the same number of slots, each sized by ITS OWN blob (a native pack's
    // blobs differ per layer, and a profile-filled tier never moves an expert into another layer's slot).  The
    // count comes from the card: q = what fits / the cost of one slot in every layer, capped at n_expert so a
    // tier never claims more slots than the layer has experts.
    int64_t sum = 0;
    std::vector<int64_t> stride((size_t) g_.n_layers);
    std::vector<int64_t> sbytes((size_t) g_.n_layers);
    for (int64_t l = 0; l < g_.n_layers; ++l) {
        stride[(size_t) l] = (int64_t) nib::slot_bytes(l);
        sbytes[(size_t) l] = strata::core::ExpertCache::slot_stride(stride[(size_t) l], 0);
        sum += sbytes[(size_t) l];
    }
    const int64_t q = std::min<int64_t>(want / sum, g_.n_expert);
    if (q < 1) {
        err = "ModelCore::open_expert_tier: " + std::to_string(want >> 20) +
              " MiB is less than one slot in every layer (" + std::to_string(sum >> 20) + " MiB)";
        return false;
    }
    std::vector<int64_t> slots;
    /// §328f (HydraGen v2 tier rebalance): the equal split is the shape the A1 anatomy named - every layer gets
    /// `q` slots whatever its traffic does, so a layer whose working set is wider than `q` sits near a 15% hit
    /// while a layer that would use more cannot get it.  With `rebalance`, the profile's rank order decides the
    /// split: the k-th hottest pair of a layer carries mass ~1/(global rank + 1), a slot costs that layer's
    /// stride, and the next slot goes to the layer with the best mass per byte until the budget is gone.  Every
    /// layer keeps a floor, so a cold layer still holds its top few.  This is the STATIC split; the residency
    /// service's epoch is where a LIVE split would refine it.  Default off: the equal division above is shipped.
    bool has_visit_weights = false;
    if (visit_weights != nullptr && (int64_t) visit_weights->size() == g_.n_layers && g_.n_layers > 0) {
        int64_t mn = (*visit_weights)[0], mx = (*visit_weights)[0];
        for (int64_t w : *visit_weights) {
            if (w < mn) mn = w;
            if (w > mx) mx = w;
        }
        has_visit_weights = (mn >= 1 && mx > mn);
    }
    std::vector<int32_t> counts;
    if (hg_rank_major_tier_on()) {
        const size_t total_pairs = (size_t) g_.n_layers * (size_t) g_.n_expert;
        double total_mass = 0.0;
        if (usage_scores_.size() == total_pairs) {
            for (float s : usage_scores_) {
                if (std::isfinite(s) && s > 0.0f) total_mass += (double) s;
            }
        }
        const bool has_usage_mass = (usage_scores_.size() == total_pairs && total_mass > 0.0);
        const bool do_waterfill = has_usage_mass || (rebalance && !ranked_.empty()) || has_visit_weights;
        if (do_waterfill) {
            std::vector<std::vector<double>> by_layer_w((size_t) g_.n_layers,
                                                        std::vector<double>((size_t) g_.n_expert, 0.0));
            if (has_usage_mass) {
                const double eps = std::max(1e-9, 1e-5 * (total_mass / (double) total_pairs));
                std::vector<float> s_sorted((size_t) g_.n_expert);
                for (int64_t l = 0; l < g_.n_layers; ++l) {
                    const double vw = has_visit_weights ? (double) (*visit_weights)[(size_t) l] : 1.0;
                    const size_t base = (size_t) l * (size_t) g_.n_expert;
                    for (int64_t e = 0; e < g_.n_expert; ++e) {
                        const float s = usage_scores_[base + (size_t) e];
                        s_sorted[(size_t) e] = (std::isfinite(s) && s > 0.0f) ? s : 0.0f;
                    }
                    std::sort(s_sorted.begin(), s_sorted.end(), std::greater<float>());
                    for (int64_t k = 0; k < g_.n_expert; ++k) {
                        by_layer_w[(size_t) l][(size_t) k] =
                            vw * ((double) s_sorted[(size_t) k] + eps / (double) (k + 1));
                    }
                }
            } else if (!ranked_.empty()) {
                std::vector<std::vector<int64_t>> global_ranks((size_t) g_.n_layers);
                for (size_t idx = 0; idx < ranked_.size(); ++idx) {
                    const int64_t l = ranked_[idx].first;
                    if (l >= 0 && l < g_.n_layers) global_ranks[(size_t) l].push_back((int64_t) idx);
                }
                for (int64_t l = 0; l < g_.n_layers; ++l) {
                    const double vw = has_visit_weights ? (double) (*visit_weights)[(size_t) l] : 1.0;
                    const auto& gr_l = global_ranks[(size_t) l];
                    for (int64_t k = 0; k < g_.n_expert; ++k) {
                        const double gr = (k < (int64_t) gr_l.size()) ? (double) gr_l[(size_t) k]
                                                                      : (double) (ranked_.size() + (size_t) k);
                        by_layer_w[(size_t) l][(size_t) k] = vw / (gr + 1.0);
                    }
                }
            } else {
                for (int64_t l = 0; l < g_.n_layers; ++l) {
                    const double vw = has_visit_weights ? (double) (*visit_weights)[(size_t) l] : 1.0;
                    for (int64_t k = 0; k < g_.n_expert; ++k) {
                        by_layer_w[(size_t) l][(size_t) k] = vw / (double) (k + 1);
                    }
                }
            }

            const int64_t wf_want = std::min<int64_t>(want, q * sum);
            int64_t floor_slots = std::min<int64_t>(
                q, std::max<int64_t>(1, std::max<int64_t>((int64_t) min_slots_per_layer, q / 4)));
            while (floor_slots > 1 && floor_slots * sum > wf_want) --floor_slots;
            counts.assign((size_t) g_.n_layers, 0);
            std::vector<int32_t> slot_layers;
            int64_t used = 0;
            for (int64_t k = 0; k < floor_slots; ++k) {
                for (int64_t l = 0; l < g_.n_layers; ++l) {
                    slots.push_back(stride[(size_t) l]);
                    slot_layers.push_back((int32_t) l);
                    counts[(size_t) l]++;
                    used += sbytes[(size_t) l];
                }
            }

            std::priority_queue<std::pair<double, int32_t>> pq;
            for (int64_t l = 0; l < g_.n_layers; ++l) {
                if (counts[(size_t) l] < g_.n_expert) {
                    const double util =
                        by_layer_w[(size_t) l][(size_t) counts[(size_t) l]] / (double) sbytes[(size_t) l];
                    pq.emplace(util, -(int32_t) l);
                }
            }
            while (!pq.empty()) {
                const auto top = pq.top();
                pq.pop();
                const int64_t l = -(int64_t) top.second;
                if (used + sbytes[(size_t) l] <= wf_want) {
                    slots.push_back(stride[(size_t) l]);
                    slot_layers.push_back((int32_t) l);
                    counts[(size_t) l]++;
                    used += sbytes[(size_t) l];
                    if (counts[(size_t) l] < g_.n_expert) {
                        const double util =
                            by_layer_w[(size_t) l][(size_t) counts[(size_t) l]] / (double) sbytes[(size_t) l];
                        pq.emplace(util, -(int32_t) l);
                    }
                }
            }

            if (!cache_.set_slot_layer_owners(std::move(slot_layers), err)) {
                err = "ModelCore::open_expert_tier: " + err;
                return false;
            }
            int32_t min_c = counts.empty() ? 0 : counts[0];
            int32_t max_c = counts.empty() ? 0 : counts[0];
            for (int32_t c : counts) {
                if (c < min_c) min_c = c;
                if (c > max_c) max_c = c;
            }
            std::fprintf(stderr,
                         "hydragen v2 tier: rank-major waterfill - %zu slots (floor %lld, min/max %d/%d per layer, "
                         "%lld of %lld MiB placed)\n",
                         slots.size(), (long long) floor_slots, min_c, max_c,
                         (long long) (used >> 20), (long long) (wf_want >> 20));
        } else {
            std::vector<int32_t> slot_layers;
            slots.reserve((size_t) q * (size_t) g_.n_layers);
            slot_layers.reserve((size_t) q * (size_t) g_.n_layers);
            for (int64_t s = 0; s < q; ++s) {
                for (int64_t l = 0; l < g_.n_layers; ++l) {
                    slots.push_back(stride[(size_t) l]);
                    slot_layers.push_back((int32_t) l);
                }
            }
            if (!cache_.set_slot_layer_owners(std::move(slot_layers), err)) {
                err = "ModelCore::open_expert_tier: " + err;
                return false;
            }
        }
    } else {
        (void) cache_.set_slot_layer_owners({}, err);
        if (rebalance && !ranked_.empty()) {
            const int64_t floor_slots = std::max<int64_t>(1, std::min<int64_t>((int64_t) min_slots_per_layer, g_.n_expert));
            counts.assign((size_t) g_.n_layers, (int32_t) floor_slots);
            int64_t used = 0;
            for (int64_t l = 0; l < g_.n_layers; ++l) used += (int64_t) counts[(size_t) l] * stride[(size_t) l];
            if (used > want) {
                err = "ModelCore::open_expert_tier: the rebalance floor needs " + std::to_string(used >> 20) +
                      " MiB, the tier budget is " + std::to_string(want >> 20) + " MiB";
                return false;
            }
            std::vector<std::vector<int>> by_layer((size_t) g_.n_layers);
            for (size_t i = 0; i < ranked_.size(); ++i) {
                const int64_t l = ranked_[i].first;
                if (l >= 0 && l < g_.n_layers) by_layer[(size_t) l].push_back((int) i);
            }
            auto weight = [&](int64_t l, int64_t k) -> double {
                const std::vector<int>& v = by_layer[(size_t) l];
                if (k >= (int64_t) v.size()) return 0.0;
                const double vw = has_visit_weights ? (double) (*visit_weights)[(size_t) l] : 1.0;
                return vw / (double) (v[(size_t) k] + 1);
            };
            for (;;) {
                int best = -1;
                double bestw = 0.0;
                for (int64_t l = 0; l < g_.n_layers; ++l) {
                    if (counts[(size_t) l] >= g_.n_expert) continue;
                    if (used + stride[(size_t) l] > want) continue;
                    const double w = weight(l, counts[(size_t) l]) / (double) stride[(size_t) l];
                    if (w > bestw) { bestw = w; best = (int) l; }
                }
                if (best < 0) break;
                counts[(size_t) best]++;
                used += stride[(size_t) best];
            }
            slots.reserve((size_t) (used / (sum / g_.n_layers)));
            for (int64_t l = 0; l < g_.n_layers; ++l)
                for (int32_t s = 0; s < counts[(size_t) l]; ++s) slots.push_back(stride[(size_t) l]);
            if (!cache_.set_layer_slot_counts(counts, err)) {
                err = "ModelCore::open_expert_tier: " + err;
                return false;
            }
            std::string shown;
            for (int64_t l = 0; l < g_.n_layers; ++l) {
                if (l) shown += " ";
                shown += std::to_string(counts[(size_t) l]);
            }
            std::fprintf(stderr, "hydragen v2 tier: rebalanced by profile mass - %zu slots, per-layer counts %s "
                                 "(floor %lld, %lld of %lld MiB placed)\n",
                         slots.size(), shown.c_str(), (long long) floor_slots,
                         (long long) (used >> 20), (long long) (want >> 20));
        } else if (has_visit_weights) {
            // M12-A: allocate per-physical-layer slots proportionally to visit_count(phys) so looped core
            // layers pin more experts once in VRAM without duplicating any physical expert slot.
            counts.assign((size_t) g_.n_layers, 1);
            int64_t used = 0;
            for (int64_t l = 0; l < g_.n_layers; ++l) used += strata::core::ExpertCache::slot_stride(stride[(size_t) l], 0);
            for (;;) {
                int best = -1;
                double bestw = 0.0;
                for (int64_t l = 0; l < g_.n_layers; ++l) {
                    if (counts[(size_t) l] >= g_.n_expert) continue;
                    const int64_t cs = strata::core::ExpertCache::slot_stride(stride[(size_t) l], 0);
                    if (used + cs > want) continue;
                    const double w = (double) (*visit_weights)[(size_t) l] / (double) (counts[(size_t) l] + 1);
                    if (w > bestw) { bestw = w; best = (int) l; }
                }
                if (best < 0) break;
                counts[(size_t) best]++;
                used += strata::core::ExpertCache::slot_stride(stride[(size_t) best], 0);
            }
            int64_t total_slots = 0;
            for (int32_t c : counts) total_slots += c;
            slots.reserve((size_t) total_slots);
            for (int64_t l = 0; l < g_.n_layers; ++l)
                for (int32_t s = 0; s < counts[(size_t) l]; ++s) slots.push_back(stride[(size_t) l]);
            if (!cache_.set_layer_slot_counts(counts, err)) {
                err = "ModelCore::open_expert_tier: " + err;
                return false;
            }
            std::fprintf(stderr, "hydragen v2 tier: M12-A visit-weighted allocation - %zu slots across %lld physical layers\n",
                         slots.size(), (long long) g_.n_layers);
        } else {
            slots.reserve((size_t) q * (size_t) g_.n_layers);
            for (int64_t l = 0; l < g_.n_layers; ++l)
                for (int64_t s = 0; s < q; ++s) slots.push_back((int64_t) nib::slot_bytes(l));
        }
    }

    // VMM-backed in 2 MiB segments - the same granularity as VramPool - so the residency service can hand the
    // tier's tail back to the pool without moving a single slot address.
    strata::core::ExpertCache::set_vmm(true);
    // The slots are sized per layer (a native pack's blobs differ per layer), so admission must be per layer
    // too: a global cursor hands a hot layer-28 pair slot 0, which is sized for layer 0's blob, and the copy
    // spills into the next slot - the read-back then differs deep inside the blob.
    cache_.set_per_layer_admission(true);
    cache_.set_segment_bytes(2 << 20);
    if (!cache_.open_sized(slots, g_.n_layers, g_.n_expert, err)) {
        err = "ModelCore::open_expert_tier: " + err + " (" + free_mib(fb, tb) + ")";
        return false;
    }
    return true;
}

int64_t ModelCore::host_expert_arena_bytes() const {
    if (arena_src_) {
        const uint64_t lay_total = strata::kernels::cpu::expert_layout().total;
        return lay_total > 0 ? (int64_t) lay_total : (int64_t) arena_src_->pinned_arena_bytes();
    }
    return host_expert_census().resident_bytes;
}

bool ModelCore::fill_expert_tier(std::string& err) {
    return fill_expert_tier_with_ranking(ranked_, err);
}

bool ModelCore::fill_expert_tier_with_ranking(const std::vector<std::pair<int32_t, int32_t>>& ranking,
                                              std::string& err) {
    if (!loaded_) { err = "ModelCore::fill_expert_tier: the model is not loaded"; return false; }
    if (!cache_.valid()) { err = "ModelCore::fill_expert_tier: the tier is not open"; return false; }
    // "Already filled" is a question about the live ceiling, not about zero.  A §329 partial keep leaves the
    // kept slice resident and the regrown range EMPTY (bulk_prefill.cpp:323), and this early return on
    // resident() > 0 skipped the refill outright: the restore banner printed the full slot count while the
    // regrown slots held nothing, so decode streamed them from RAM (measured 329e: refill 0.0 ms, C4 keep
    // 24.4 tok/s against the control's 25.5, prime keep 26.3 against 34.2).  admit() only hands out free
    // slots, so a tier already at its ceiling still takes the same no-op exit as before.
    if (cache_.resident() >= cache_.slots()) {
        warmup_done_ = true;
        return true;   // already filled
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    // The arena is one mmap of the pack (open_expert_tier sized the tier to fit its RAM); touch the ranking in
    // blocks so the page cache has the blobs before each copy.  Without this the fill crawls at fault speed.
    std::vector<std::pair<int32_t, int32_t>> fill_order;
    if (g_.n_layers > 0 && !ranking.empty()) {
        std::vector<std::vector<std::pair<int32_t, int32_t>>> by_layer((size_t) g_.n_layers);
        size_t max_len = 0;
        for (const auto& pr : ranking) {
            if (pr.first >= 0 && pr.first < g_.n_layers) {
                auto& bucket = by_layer[(size_t) pr.first];
                bucket.push_back(pr);
                if (bucket.size() > max_len) max_len = bucket.size();
            }
        }
        fill_order.reserve(ranking.size());
        for (size_t rank = 0; rank < max_len; ++rank) {
            for (int64_t l = 0; l < g_.n_layers; ++l) {
                const auto& bucket = by_layer[(size_t) l];
                if (rank < bucket.size()) {
                    fill_order.push_back(bucket[rank]);
                }
            }
        }
    }
    const auto& order = fill_order.empty() ? ranking : fill_order;
    std::vector<std::pair<int32_t, int32_t>> block;
    std::pair<int32_t, int32_t> probe_pair{-1, -1};   // the first slot THIS call wrote
    int64_t filled = 0, bytes = 0;
    for (size_t i = 0; i < order.size(); ++i) {
        const auto& pr = order[i];
        // A refill runs beside a warm kept slice, and admit() hands an already-resident pair back its existing
        // slot: re-copying it would put the kept bytes on the wire again (2,625 slots = 4.4 GB on the measured
        // c4 keep).  The kept slice needs nothing; only the empty range does.
        if (cache_.slot_of(pr.first, pr.second) != strata::core::kNotResident) continue;
        const int32_t slot = cache_.admit(pr.first, pr.second);
        if (slot == strata::core::kNotResident) continue;   // this layer's quota is full; other layers still have slots
        if ((int64_t) block.size() >= 256) {
            src_->advise_pairs(block.data(), (int64_t) block.size());
            block.clear();
        }
        block.push_back(pr);
        const uint8_t* b = src_->blob_stable(pr.first, pr.second);
        if (b == nullptr) { err = "ModelCore::fill_expert_tier: the source has no blob for (" +
                                  std::to_string(pr.first) + ", " + std::to_string(pr.second) + ")"; return false; }
        if (!cache_.fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(pr.first))) {
            err = "ModelCore::fill_expert_tier: " + err; return false;
        }
        bytes += (int64_t) lay.blob_bytes(pr.first);
        ++filled;
        if (probe_pair.first < 0) probe_pair = pr;
    }
    if (!block.empty()) src_->advise_pairs(block.data(), (int64_t) block.size());
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "ModelCore::fill_expert_tier: the fills did not land"; return false; }
    // One slot read back and compared (the shipped law): a residency table right about indices and wrong about
    // bytes produces a plausible token, the most expensive failure mode this project keeps paying for.
    if (filled > 0) {
        // Read back a slot THIS call wrote, not ranked_[0]: on a refill the first ranked pair can belong to a
        // layer whose quota was already full, so it was never written here and comparing it against its blob
        // would fail the law by accident.  On a cold fill probe_pair IS ranked_[0], so the shipped check stands.
        const auto& pr = probe_pair;
        const int32_t slot = cache_.slot_of(pr.first, pr.second);
        const int64_t nb = (int64_t) lay.blob_bytes(pr.first);
        std::vector<uint8_t> back((size_t) nb);
        if (slot < 0 || cudaMemcpy(back.data(), cache_.device_slot(slot), (size_t) nb, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "ModelCore::fill_expert_tier: the slot read-back failed"; return false;
        }
        const uint8_t* b = src_->blob_stable(pr.first, pr.second);
        if (b == nullptr || std::memcmp(back.data(), b, (size_t) nb) != 0) {
            err = "ModelCore::fill_expert_tier: the read-back slot does not match its blob"; return false;
        }
    }
    // Same law as the serve banner: stdout is the protocol pipe.  This runs at boot AND on
    // every tier restore inside bulk_close (bulk_prefill.cpp:271), so mid-run it would land
    // between a BGEN and its BADM - non-protocol bytes on the protocol pipe.
    std::fprintf(stderr, "expert tier fill: %lld slots claimed, %lld MiB of blobs, live %lld\n",
                 (long long) filled, (long long) (bytes >> 20), (long long) cache_.resident());
    warmup_done_ = true;
    return true;
}

bool ModelCore::seed_ranking_from_usage(const std::vector<float>& scores, std::string& err) {
    if (!loaded_) {
        err = "ModelCore::seed_ranking_from_usage: the model is not loaded";
        return false;
    }
    const int64_t expected = g_.n_layers * g_.n_expert;
    if (g_.n_layers <= 0 || g_.n_expert <= 0 || (int64_t) scores.size() != expected) {
        err = "ModelCore::seed_ranking_from_usage: score count mismatch (got " +
              std::to_string(scores.size()) + ", expected " + std::to_string(expected) + ")";
        return false;
    }
    usage_scores_ = scores;
    const int64_t kNoPrior = std::numeric_limits<int64_t>::max();
    std::vector<int64_t> prior_rank((size_t) expected, kNoPrior);
    for (size_t i = 0; i < ranked_.size(); ++i) {
        const auto& pr = ranked_[i];
        if (pr.first >= 0 && pr.first < g_.n_layers && pr.second >= 0 && pr.second < g_.n_expert) {
            const size_t idx = (size_t) pr.first * (size_t) g_.n_expert + (size_t) pr.second;
            if (prior_rank[idx] == kNoPrior) prior_rank[idx] = (int64_t) i;
        }
    }
    struct RankedEntry {
        bool has_pos;
        float score;
        int64_t prior_r;
        int32_t expert;
    };
    std::vector<std::vector<RankedEntry>> by_layer((size_t) g_.n_layers);
    for (int64_t l = 0; l < g_.n_layers; ++l) {
        auto& bucket = by_layer[(size_t) l];
        bucket.reserve((size_t) g_.n_expert);
        const size_t base = (size_t) l * (size_t) g_.n_expert;
        for (int64_t e = 0; e < g_.n_expert; ++e) {
            const size_t idx = base + (size_t) e;
            const float s = scores[idx];
            const bool has_pos = std::isfinite(s) && s > 0.0f;
            bucket.push_back({has_pos, has_pos ? s : 0.0f, prior_rank[idx], (int32_t) e});
        }
        std::sort(bucket.begin(), bucket.end(),
                  [](const RankedEntry& a, const RankedEntry& b) {
                      if (a.has_pos != b.has_pos) return a.has_pos;
                      if (a.has_pos && a.score != b.score) return a.score > b.score;
                      if (a.prior_r != b.prior_r) return a.prior_r < b.prior_r;
                      return a.expert < b.expert;
                  });
    }
    ranked_.clear();
    ranked_.reserve((size_t) expected);
    for (int64_t rank = 0; rank < g_.n_expert; ++rank) {
        for (int64_t l = 0; l < g_.n_layers; ++l) {
            ranked_.emplace_back((int32_t) l, by_layer[(size_t) l][(size_t) rank].expert);
        }
    }
    profile_slots_ = (int64_t) ranked_.size();
    return true;
}

void ModelCore::begin_async_warmup() {
    warmup_order_.clear();
    if (g_.n_layers > 0 && !ranked_.empty()) {
        std::vector<std::vector<std::pair<int32_t, int32_t>>> by_layer((size_t) g_.n_layers);
        size_t max_len = 0;
        for (const auto& pr : ranked_) {
            if (pr.first >= 0 && pr.first < g_.n_layers) {
                auto& bucket = by_layer[(size_t) pr.first];
                bucket.push_back(pr);
                if (bucket.size() > max_len) max_len = bucket.size();
            }
        }
        warmup_order_.reserve(ranked_.size());
        for (size_t rank = 0; rank < max_len; ++rank) {
            for (int64_t l = 0; l < g_.n_layers; ++l) {
                const auto& bucket = by_layer[(size_t) l];
                if (rank < bucket.size()) {
                    warmup_order_.push_back(bucket[rank]);
                }
            }
        }
    }
    warmup_cursor_ = 0;
    warmup_verified_ = false;
    warmup_wrapped_ = false;
    warmup_filled_slots_ = 0;
    warmup_filled_bytes_ = 0;
    warmup_last_resident_ = cache_.valid() ? cache_.resident() : 0;
    warmup_ms_ = 0.0;
    warmup_done_ = (!loaded_ || !cache_.valid() || warmup_order_.empty() ||
                    (cache_.slots() > 0 && cache_.resident() >= cache_.slots()));
}

bool ModelCore::warmup_complete() const {
    return warmup_done_ || !cache_.valid() ||
           (cache_.slots() > 0 && cache_.resident() >= cache_.slots());
}

bool ModelCore::warmup_expert_tier_slice(int64_t max_slots,
                                         std::vector<std::pair<int32_t, int32_t>>* newly_seated,
                                         std::string& err) {
    if (newly_seated != nullptr) newly_seated->clear();
    if (warmup_complete() || max_slots <= 0) return true;
    const int64_t live = cache_.slots();
    if (live <= 0) return true;
    if (src_ == nullptr) {
        err = "ModelCore::warmup_expert_tier_slice: expert source is not open";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int64_t cur_res = cache_.resident();
    if (cur_res < warmup_last_resident_) {
        warmup_cursor_ = 0;
        warmup_wrapped_ = false;
    }

    std::vector<uint8_t> slot_used((size_t) live, 0);
    int64_t live_claimed = 0;
    for (int64_t l = 0; l < g_.n_layers; ++l) {
        for (int64_t e = 0; e < g_.n_expert; ++e) {
            const int32_t s = cache_.slot_of(l, e);
            if (s >= 0 && s < live && !slot_used[(size_t) s]) {
                slot_used[(size_t) s] = 1;
                ++live_claimed;
            }
        }
    }
    if (live_claimed >= live) {
        warmup_done_ = true;
        return true;
    }

    const bool interleaved = cache_.has_interleaved_layer_slots();
    std::vector<int64_t> layer_cur((size_t) g_.n_layers, 0);
    std::vector<int64_t> layer_hi((size_t) g_.n_layers, 0);
    for (int64_t l = 0; l < g_.n_layers; ++l) {
        if (interleaved) {
            layer_cur[(size_t) l] = 0;
            layer_hi[(size_t) l] = (int64_t) cache_.layer_slots(l).size();
        } else {
            int64_t lo = 0, hi = 0;
            cache_.layer_slot_range(l, lo, hi);
            lo = std::max<int64_t>(0, lo);
            hi = std::max<int64_t>(lo, std::min<int64_t>(hi, live));
            layer_cur[(size_t) l] = lo;
            layer_hi[(size_t) l] = hi;
        }
    }

    struct AdmittedItem {
        int32_t layer;
        int32_t expert;
        int32_t slot;
    };
    const size_t n_order = warmup_order_.size();
    std::vector<AdmittedItem> admitted;
    admitted.reserve((size_t) std::min<int64_t>(max_slots, (int64_t) n_order));
    std::vector<std::pair<int32_t, int32_t>> advise_block;
    advise_block.reserve(admitted.capacity());

    const auto& lay = strata::kernels::cpu::expert_layout();
    while ((int64_t) admitted.size() < max_slots) {
        if (warmup_cursor_ >= n_order) {
            if (!admitted.empty()) {
                break;
            } else if (live_claimed < live && !warmup_wrapped_) {
                warmup_wrapped_ = true;
                warmup_cursor_ = 0;
            } else {
                warmup_done_ = true;
                break;
            }
        }
        const auto& pr = warmup_order_[warmup_cursor_++];
        if (pr.first < 0 || pr.first >= g_.n_layers || pr.second < 0 || pr.second >= g_.n_expert) continue;
        if (cache_.slot_of(pr.first, pr.second) != strata::core::kNotResident) continue;
        const int64_t nb = (int64_t) lay.blob_bytes(pr.first);
        int64_t& cur = layer_cur[(size_t) pr.first];
        const int64_t hi_l = layer_hi[(size_t) pr.first];
        int32_t slot = -1;
        if (interleaved) {
            const auto& ls = cache_.layer_slots(pr.first);
            while (cur < hi_l) {
                const int32_t cand = ls[(size_t) cur];
                if (cand < 0 || (int64_t) cand >= live) { cur = hi_l; break; }
                ++cur;
                if (!slot_used[(size_t) cand] && (int64_t) cache_.slot_room(cand) >= nb) {
                    slot = cand;
                    break;
                }
            }
            if (slot < 0) continue;
        } else {
            while (cur < hi_l && (slot_used[(size_t) cur] || (int64_t) cache_.slot_room((int32_t) cur) < nb)) ++cur;
            if (cur >= hi_l) continue;
            slot = (int32_t) cur++;
        }
        slot_used[(size_t) slot] = 1;
        ++live_claimed;
        admitted.push_back({pr.first, pr.second, slot});
        advise_block.push_back(pr);
        if (live_claimed >= live) break;
    }

    if (!advise_block.empty()) {
        src_->advise_pairs(advise_block.data(), (int64_t) advise_block.size());
    }
    for (const auto& item : admitted) {
        const int64_t nb = (int64_t) lay.blob_bytes(item.layer);
        const uint8_t* b = src_->blob_stable(item.layer, item.expert);
        if (b == nullptr) {
            err = "ModelCore::warmup_expert_tier_slice: the source has no blob for (" +
                  std::to_string(item.layer) + ", " + std::to_string(item.expert) + ")";
            return false;
        }
        if (!cache_.fill_slot_blocking(item.slot, b, err, nb)) {
            err = "ModelCore::warmup_expert_tier_slice: " + err;
            return false;
        }
        if (!warmup_verified_) {
            std::string verr;
            if (!cache_.verify_slot(item.slot, b, verr, nb)) {
                err = "ModelCore::warmup_expert_tier_slice: verify_slot failed for (" +
                      std::to_string(item.layer) + ", " + std::to_string(item.expert) + "): " + verr;
                return false;
            }
            warmup_verified_ = true;
        }
        if (!cache_.assign_slot(item.layer, item.expert, item.slot)) {
            err = "ModelCore::warmup_expert_tier_slice: assign_slot rejected slot " + std::to_string(item.slot);
            return false;
        }
        if (newly_seated != nullptr) {
            newly_seated->emplace_back(item.layer, item.expert);
        }
        warmup_filled_bytes_ += nb;
        ++warmup_filled_slots_;
    }

    warmup_last_resident_ = cache_.resident();
    if (cache_.resident() >= cache_.slots()) {
        warmup_done_ = true;
    }
    const auto t1 = std::chrono::steady_clock::now();
    warmup_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

// v0.3.4 C2: the shape of the elastic shrink guard on a cache (the header carries the law).  The tail slots
// `guard_mib` MiB of blob bytes covers are the ones ExpertCache::shrink hands back first, counted with the cache's
// own slot offsets; `max(slots / 2, slots - guard_slots)` keeps a guard from ever naming more than half the tier.
// A knob of 0 - or a cache with no slots, or too little VRAM for the guard to cover one whole slot - returns
// `slots`: an empty region, which pin_cache_complement refuses with the same `lend_from_slot < n_slots` test that
// refused today's `-1`, and no guard slot is asked for.  That is v0.3.3's behaviour, byte for byte.
int64_t ModelCore::shrink_guard_lend_from_slot(const strata::core::ExpertCache& cache, int64_t guard_mib,
                                               int64_t& guard_slots) {
    const int64_t slots = cache.slots();
    guard_slots = 0;
    if (slots <= 0 || guard_mib <= 0) return slots;
    guard_slots = slots - cache.slots_within(std::max<int64_t>(0, cache.bytes() - (guard_mib << 20)));
    if (guard_slots <= 0) return slots;
    return std::max<int64_t>(slots / 2, slots - guard_slots);
}

bool ModelCore::pin_host_expert_tier(std::string& err) {
    // kArena keeps every expert in the arena already; kMmap is the pure-mmap posture with no pinned
    // complement.  Both are no-ops that report success, so the serve call site stays unconditional.
    if (host_mode_ != HostExpertMode::kHybrid) { err.clear(); return true; }
    if (!loaded_) { err = "ModelCore::pin_host_expert_tier: the model is not loaded"; return false; }
    if (!file_src_) { err = "ModelCore::pin_host_expert_tier: the host tier is not a FileExpertSource"; return false; }
    if (!cache_.valid()) { err = "ModelCore::pin_host_expert_tier: the expert tier is not open"; return false; }
    // The complement is the experts NO VRAM slot holds, so pin_cache_complement requires the tier fully
    // filled (expert_source.cpp:3583) - hence the strict ordering after fill_expert_tier.  The budget is
    // the operator's PIN_MIB (0 = what fits available RAM minus headroom), the rank is the profile's, so
    // the pinned prefix is the hottest experts the VRAM tier could not seat and the cold tail stays in
    // the mmap.  `pin = true`: page-locked, so the residency service's H2D and the prompt path's copies
    // go by DMA and `pinned()` answers true for exactly this prefix.
    // v0.3.4 C2: the elastic shrink guard's ask, sized from the cache the tier really has.  A VRAM shrink hands
    // back the cache's TAIL slots (ExpertCache::shrink, §533), and on a kHybrid boot the RAM budget bought the
    // experts hottest-first, so exactly those tail slots' experts were the last bytes the complement bought - the
    // ones a shrink then dropped back onto the mapped files.  The knob names the tail in MiB of blob bytes; the
    // helper turns it into the tail's slot count and the lend region to hand the complement.  Both are set BEFORE
    // the call, which is what the guard arm in pin_cache_complement's budget block (the
    // `host_shrink_guard_slots_` test) honours, and only the kHybrid path reaches here at all.
    // `HG_HYBRID_SHRINK_GUARD_MIB=0` - or a tier too small for the guard to
    // cover one slot - asks for 0 slots and returns `cache_.slots()`, which that arm refuses with the same
    // `lend_from_slot < n_slots` test that refused the `-1` below: no guard, and today's behaviour byte for byte.
    int64_t guard_slots = 0;
    const int64_t guard_mib = hg_env_i64("HG_HYBRID_SHRINK_GUARD_MIB", kShrinkGuardDefaultMib);
    const int64_t guard_lend_from_slot = shrink_guard_lend_from_slot(cache_, guard_mib, guard_slots);
    file_src_->set_host_shrink_guard(guard_slots);
    if (guard_slots > 0)
        std::fprintf(stderr, "hydragen v2 host tier: shrink guard sized to the last %lld of %lld tier slots "
                             "(HG_HYBRID_SHRINK_GUARD_MIB=%lld MiB)\n",
                     (long long) guard_slots, (long long) cache_.slots(), (long long) guard_mib);
    const bool pinned_ok = file_src_->pin_cache_complement(
        cache_, err, /*pin=*/true, /*additional_gpu_pairs=*/{}, guard_lend_from_slot,
        (uint64_t) host_expert_headroom_bytes_,
        host_expert_pin_bytes_ > 0 ? (uint64_t) host_expert_pin_bytes_
                                   : strata::core::FileExpertSource::kResidentWhatFits,
        ranked_.empty() ? nullptr : &ranked_);
    if (!pinned_ok) return false;
    // §401: right after pin_cache_complement copied the hot prefix into anonymous pinned RAM, the
    // identical bytes still sit in the OS page cache behind the mapping, and complement_ready_ will
    // never read them from the mapping again - one release is free.  keep() is true for every expert
    // the complement did NOT pin: the cold tail and the lend-tail stay warm, because discarding cold
    // pages per read would throw away free page-cache hits in multi-turn serving.  NOT a bar-relief
    // instrument - the §400 bars stand verbatim; this is a genuine duplicate-page win.
    host_pages_released_bytes_ = (int64_t) file_src_->drop_cached_pages(
        [this](int64_t layer, int64_t expert) { return !file_src_->pinned(layer, expert); });
    std::fprintf(stderr, "hydragen v2 host tier: released %lld MiB of page-cache duplicates behind the pinned complement\n",
                 (long long) (host_pages_released_bytes_ >> 20));
    // #577, mirrored from the shipped path (generate.cpp:11358): the buffered/unbuffered choice was made before
    // the complement existed; decide again from the RAM it really holds and the expert bytes outside it.  On a
    // 64 GiB rig this keeps the file cache (the decision prints why); on a small-RAM box it switches the tier to
    // unbuffered reads so the cold tail never re-enters the working set beside the pinned copy.
    std::string ub_why;
    const bool ub = file_src_->recheck_unbuffered(ub_why);
    std::fprintf(stderr, "hydragen v2 host tier: with the complement built, the file tier reads %s (%s)\n",
                 ub ? "unbuffered" : "through the file cache", ub_why.c_str());
    return true;
}

ModelCore::HostExpertCensus ModelCore::host_expert_census() const {
    HostExpertCensus c;
    c.mode = host_mode_;
    c.pin_budget_bytes = host_expert_pin_bytes_;
    c.pages_released_mib = host_pages_released_bytes_ >> 20;
    if (file_src_) {
        c.pinned_bytes = (int64_t) file_src_->pinned_bytes();
        c.resident_bytes = (int64_t) file_src_->resident_bytes();
        c.complement_pinned = file_src_->complement_pinned();
        c.gguf_mode = file_src_->gguf_mode();
        c.ram_reads = file_src_->ram_reads();
        c.file_reads = file_src_->file_reads();
        c.file_read_bytes = file_src_->file_read_bytes();
    }
    // §400: the live process-memory fields, sampled here - the sampling law is the caller's, and
    // both the serve census and the probe legs call this while the tier is still open.
    const ProcessMemMiB pm = process_mem_mib();
    c.rss_anon_mib = pm.rss_anon;
    c.rss_file_mib = pm.rss_file;
    c.vm_lck_mib = pm.vm_lck;
    return c;
}

const char* host_expert_mode_name(ModelCore::HostExpertMode m) {
    switch (m) {
        case ModelCore::HostExpertMode::kHybrid: return "hybrid";
        case ModelCore::HostExpertMode::kMmap:   return "mmap";
        case ModelCore::HostExpertMode::kArena:  break;
    }
    return "arena";
}

bool parse_host_expert_mode(const std::string& s, ModelCore::HostExpertMode& out) {
    if (s == "arena")  { out = ModelCore::HostExpertMode::kArena;  return true; }
    if (s == "hybrid") { out = ModelCore::HostExpertMode::kHybrid; return true; }
    if (s == "mmap")   { out = ModelCore::HostExpertMode::kMmap;   return true; }
    return false;
}

ProcessMemMiB process_mem_mib() {
    ProcessMemMiB m;
#if defined(__linux__)
    // One pass over /proc/self/status.  VmHWM is the peak the kernel latched for the whole process
    // lifetime; RssAnon/RssFile/VmLck/VmSwap are the live values at this instant - which is why the
    // §400 sampling law puts the census (and the probe legs) while the tier is open, after serving
    // work, strictly before close(): a post-close sample would report the torn-down tier.
    std::FILE* f = std::fopen("/proc/self/status", "r");
    if (f == nullptr) return m;
    char line[256];
    while (std::fgets(line, sizeof line, f)) {
        int64_t* out = nullptr;
        if      (std::strncmp(line, "VmHWM:",    6) == 0) out = &m.vm_hwm;
        else if (std::strncmp(line, "RssAnon:",  8) == 0) out = &m.rss_anon;
        else if (std::strncmp(line, "RssFile:",  8) == 0) out = &m.rss_file;
        else if (std::strncmp(line, "VmLck:",    6) == 0) out = &m.vm_lck;
        else if (std::strncmp(line, "VmSwap:",   7) == 0) out = &m.vm_swap;
        if (out != nullptr) *out = std::atoll(line + std::strcspn(line, "0123456789")) / 1024;
    }
    std::fclose(f);
    return m;
#elif defined(_WIN32)
    // K32GetProcessMemoryInfo lives in kernel32 - no psapi import library needed.  The gates
    // instrument Linux builds; Windows reports the working-set pair and zeroes the rest.
    PROCESS_MEMORY_COUNTERS pmc{};
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) return m;
    m.vm_hwm   = (int64_t) (pmc.PeakWorkingSetSize >> 20);
    m.rss_anon = (int64_t) (pmc.WorkingSetSize >> 20);
    m.rss_file = 0;
    m.vm_lck   = 0;
    m.vm_swap  = 0;
    return m;
#else
    return m;
#endif
}

int64_t process_peak_rss_mib() {
    // VmHWM: the peak resident set the KERNEL accounted for this process - anonymous pinned pages AND
    // the mapped expert files' resident pages.  That is the number the host-tier census line reports.
    return process_mem_mib().vm_hwm;
}

std::string ModelCore::describe_census() const {
    int64_t fb = 0, tb = 0;
    cudaMemGetInfo(reinterpret_cast<size_t*>(&fb), reinterpret_cast<size_t*>(&tb));
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "model census: dense+native+head+embed %lld MiB, expert tier %lld MiB (allocated %lld slots, "
                  "live %lld), card free %lld MiB of %lld MiB",
                  (long long) (fixed_bytes_ >> 20), (long long) (cache_.bytes() >> 20),
                  (long long) cache_.full_slots(), (long long) cache_.slots(), (long long) (fb >> 20),
                  (long long) (tb >> 20));
    return buf;
}

void ModelCore::close() {
    if (!loaded_) {
        if (weight_arena_) { cudaFree(weight_arena_); weight_arena_ = nullptr; }
        return;
    }
    cache_.close();
    head_.unload();
    strata::core::set_native_embed(nullptr);
    // §355 M2-C: exactly one source is open; close the one that is and drop it, so a re-open on the
    // same object (the core_test probe arms) builds the tier the Config asks for, not the last one.
    if (arena_src_) { arena_src_->close(); arena_src_.reset(); }
    if (file_src_) { file_src_->close(); file_src_.reset(); }
    src_ = nullptr;
    dense_.release();
    if (weight_arena_) { cudaFree(weight_arena_); weight_arena_ = nullptr; }
    weight_arena_bytes_ = 0;
    fixed_bytes_ = 0;
    adapter_.reset();
    rg_ = RuntimeGeometry{};
    usage_scores_.clear();
    warmup_order_.clear();
    warmup_cursor_ = 0;
    warmup_done_ = false;
    warmup_verified_ = false;
    warmup_wrapped_ = false;
    warmup_filled_slots_ = 0;
    warmup_filled_bytes_ = 0;
    warmup_last_resident_ = 0;
    warmup_ms_ = 0.0;
    loaded_ = false;
}

}  // namespace hydragen
