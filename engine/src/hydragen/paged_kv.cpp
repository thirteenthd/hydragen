// engine/src/hydragen/paged_kv.cpp - see paged_kv.hpp for the contract.
//
// M1 re-layout (the §307 geometry correction): a page slot is no longer one interleaved region.  The engine's
// paged kernels address a pool as `base + page * stride(component)` - the stride is fixed by the shapes and is
// not negotiable - so each component (K codes, V codes, K scales, V scales, pooled indexer rows) lives in its
// own contiguous arena, and slot L sits at exactly `L * comp_stride` inside its component.  Every stride divides
// the 2 MiB physical chunk exactly, so there is no packing slack anywhere: the M0 layout's 81,920 B of dead
// space per chunk is gone, and one shared slot index keeps the dedup law (a page is ONE id, backed and evicted
// across all five components together).
//
// The indexer component holds the POOLED FP16 rows - one row of `idx_key_dim` per idx_block cells - which is
// byte-for-byte what the oracle's STRATA_IDX_POOL_F16 pool stores.  §308: zero indexer quantization, zero top-K
// recall risk.  The raw per-token key form M0 priced (256 B/token/layer) was 4x the engine's own pooled form
// (64 B/token/layer); the blueprint's ~65 B line was right and plan.hpp's constant was the 4x error.
#include "hydragen/paged_kv.hpp"

#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>

namespace hydragen {

using strata::core::VmmChunk;
using strata::core::VmmRange;

// ---------------------------------------------------------------- geometry

KvPageGeometry KvPageGeometry::for_model(const strata::core::ModelGeometry& g, int64_t page_tokens, std::string& err,
                                         const ILayerSchedule* sched) {
    KvPageGeometry s;
    s.native_granule = g.idx_block > 0 ? g.idx_block : 4;      // the QSA native granule IS one indexer block
    if (page_tokens <= 0) page_tokens = 64;
    if (page_tokens % s.native_granule != 0) {
        char buf[192];
        std::snprintf(buf, sizeof buf, "KvPageGeometry: the page (%lld tokens) must be a whole multiple of the QSA "
                                       "native granule (%lld cells)", (long long) page_tokens, (long long) s.native_granule);
        err = buf;
        return s;
    }
    s.page_tokens = page_tokens;
    if (g.qsa_interval <= 0) { err = "KvPageGeometry: the model has no QSA layers"; return s; }
    if (sched != nullptr) {
        int64_t nq = 0;
        for (int64_t v = 0; v < sched->n_visits(); ++v) {
            if (strata::core::is_qsa_layer(g, sched->weight_layer(v))) ++nq;
        }
        if (nq <= 0) { err = "KvPageGeometry: schedule has no QSA visits"; return s; }
        s.n_qsa_layers = nq;
    } else {
        s.n_qsa_layers = g.n_layers / g.qsa_interval;
    }
    s.has_indexer = g.has_indexer();
    const int64_t kv_cells = g.n_head_kv * g.head_dim;                 // 2 x 256 = 512 values per token, PER TENSOR
    s.kv_codes_bytes = page_tokens * kv_cells * 2;                     // INT8 codes: K and V
    s.kv_scale_bytes = page_tokens * (kv_cells * 2 / 64) * 2;          // one FP16 scale per 64 values
    const int64_t idx_cells = g.idx_key_dim;                           // one pooled row per block, NOT per head
    s.idx_key_bytes = s.has_indexer ? (page_tokens / s.native_granule) * idx_cells * 2 : 0;  // FP16 rows, one per granule
    s.page_bytes = s.kv_codes_bytes + s.kv_scale_bytes + s.idx_key_bytes;
    const uint64_t G = VramPool::granularity();
    if (G == 0) { err = "KvPageGeometry: CUDA VMM is unavailable"; return s; }
    if ((uint64_t) s.page_bytes > G) {
        char buf[192];
        std::snprintf(buf, sizeof buf, "KvPageGeometry: a page (%lld B) exceeds the 2 MiB physical chunk", (long long) s.page_bytes);
        err = buf;
        return s;
    }
    // The kernel stride law, per component.  Each active component must divide the chunk exactly, or the arena
    // would carry slack the kernels cannot address - refused loudly rather than silently mis-addressed.
    s.comp_stride[kCompK]  = page_tokens * kv_cells;                    // INT8 codes: 1 B each
    s.comp_stride[kCompV]  = page_tokens * kv_cells;
    s.comp_stride[kCompKS] = page_tokens * (kv_cells / 64) * 2;         // FP16 scales
    s.comp_stride[kCompVS] = page_tokens * (kv_cells / 64) * 2;
    s.comp_stride[kCompIdx] = s.has_indexer ? s.idx_key_bytes : 0;
    s.pages_per_chunk = 0;
    for (int c = 0; c < kCompCount; ++c) {
        if (c == kCompIdx && !s.has_indexer) {
            s.comp_ppc[c] = 0;
            continue;
        }
        if (s.comp_stride[c] <= 0 || G % (uint64_t) s.comp_stride[c] != 0) {
            char buf[192];
            std::snprintf(buf, sizeof buf, "KvPageGeometry: component %d's stride (%lld B) does not divide the 2 MiB "
                                           "chunk - the kernels could not address the arena", c, (long long) s.comp_stride[c]);
            err = buf;
            return s;
        }
        s.comp_ppc[c] = (int64_t) (G / (uint64_t) s.comp_stride[c]);
        if (c == kCompK || c == kCompV)
            s.pages_per_chunk = s.pages_per_chunk == 0 ? s.comp_ppc[c]
                                                       : std::min(s.pages_per_chunk, s.comp_ppc[c]);
    }
    return s;
}

KvPageGeometry KvPageGeometry::from_spec(const KvPageSpec& spec, std::string& err) {
    KvPageGeometry s;
    if (spec.page_tokens <= 0 || spec.native_granule <= 0 || spec.n_kv_layers <= 0 || spec.page_bytes <= 0) {
        err = "KvPageGeometry::from_spec: incomplete KvPageSpec";
        return s;
    }
    if (spec.page_tokens % spec.native_granule != 0) {
        err = "KvPageGeometry::from_spec: page_tokens is not a multiple of native_granule";
        return s;
    }
    s.native_granule = spec.native_granule;
    s.page_tokens = spec.page_tokens;
    s.n_qsa_layers = spec.n_kv_layers;
    s.has_indexer = spec.has_indexer;
    s.kv_format = spec.kv_format;                         // M14 (§590): int8 / k8v4 / q4
    s.kv_codes_bytes = spec.kv_codes_bytes;
    s.kv_scale_bytes = spec.kv_scale_bytes;
    s.idx_key_bytes = spec.has_indexer ? spec.idx_key_bytes : 0;
    s.page_bytes = spec.page_bytes;
    const uint64_t G = VramPool::granularity();
    if (G == 0) { err = "KvPageGeometry::from_spec: CUDA VMM is unavailable"; return s; }
    if ((uint64_t) s.page_bytes > G) {
        char buf[192];
        std::snprintf(buf, sizeof buf, "KvPageGeometry::from_spec: a page (%lld B) exceeds the 2 MiB physical chunk",
                      (long long) s.page_bytes);
        err = buf;
        return s;
    }
    // M14 (§590): the four KV planes are taken from the spec, not assumed symmetric.  The INT8 posture answers the
    // eff_* accessors with half of each total (the shipped law, paged_kv.cpp:123-126 unchanged for it); a 4-bit
    // posture answers them with its own plane widths.
    s.comp_stride[kCompK]   = spec.eff_k_codes();
    s.comp_stride[kCompV]   = spec.eff_v_codes();
    s.comp_stride[kCompKS]  = spec.eff_k_scale();
    s.comp_stride[kCompVS]  = spec.eff_v_scale();
    s.comp_stride[kCompIdx] = spec.has_indexer ? spec.idx_key_bytes : 0;
    s.pages_per_chunk = 0;
    for (int c = 0; c < kCompCount; ++c) {
        if (c == kCompIdx && !s.has_indexer) {
            s.comp_ppc[c] = 0;
            continue;
        }
        if (s.comp_stride[c] <= 0 || G % (uint64_t) s.comp_stride[c] != 0) {
            char buf[192];
            std::snprintf(buf, sizeof buf, "KvPageGeometry::from_spec: component %d's stride (%lld B) does not divide "
                                           "the 2 MiB chunk", c, (long long) s.comp_stride[c]);
            err = buf;
            return s;
        }
        s.comp_ppc[c] = (int64_t) (G / (uint64_t) s.comp_stride[c]);
        // The group unit is the BINDING code plane - the one whose stride fills a chunk soonest.  With symmetric
        // INT8 planes that is K and V at the same number (64 for the real geometry); with an asymmetric page (K8V4)
        // it is K at 64 while V's half-size plane packs 128 slots per chunk, and V becomes a fractional component
        // (PagedKvPool::is_whole_group_comp).
        if (c == kCompK || c == kCompV)
            s.pages_per_chunk = s.pages_per_chunk == 0 ? s.comp_ppc[c]
                                                       : std::min(s.pages_per_chunk, s.comp_ppc[c]);
    }
    return s;
}

std::string KvPageGeometry::describe() const {
    // M14 (§590): the format name and the four planes are spelled out.  Printed by the boot census and the unit's
    // geometry arm; nothing parses this string, so the shape may grow - the numbers are the point.
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "QSA pages (%s): %lld tokens (native granule %lld), %lld B per page per layer (K codes %lld, "
                  "V codes %lld, K scales %lld, V scales %lld, pooled FP16 indexer rows %lld), %lld pages per "
                  "2 MiB chunk (K %lld, V %lld, K scales %lld, V scales %lld, indexer %lld per component chunk), "
                  "%lld QSA layers, %lld B per token across all layers",
                  kv_format_name(kv_format),
                  (long long) page_tokens, (long long) native_granule, (long long) page_bytes,
                  (long long) comp_stride[kCompK], (long long) comp_stride[kCompV],
                  (long long) comp_stride[kCompKS], (long long) comp_stride[kCompVS], (long long) idx_key_bytes,
                  (long long) pages_per_chunk, (long long) comp_ppc[kCompK], (long long) comp_ppc[kCompV],
                  (long long) comp_ppc[kCompKS], (long long) comp_ppc[kCompVS], (long long) comp_ppc[kCompIdx],
                  (long long) n_qsa_layers, (long long) bytes_per_token_all_layers());
    return buf;
}

// ---------------------------------------------------------------- PagedKvPool

bool PagedKvPool::open(const KvPageGeometry& geo, VramPool& pool, int64_t max_pages_per_layer, std::string& err) {
    if (open_) { err = "PagedKvPool::open: already open"; return false; }
    if (geo.page_bytes <= 0 || geo.pages_per_chunk <= 0) { err = "PagedKvPool::open: bad geometry"; return false; }
    if (max_pages_per_layer <= 0) { err = "PagedKvPool::open: the arena must hold at least one page"; return false; }
    geo_ = geo;
    pool_ = &pool;
    max_slots_per_layer_ = max_pages_per_layer;
    const uint64_t G = VramPool::granularity();
    group_slots_ = geo_.pages_per_chunk;                 // the backing unit: the binding code plane's slots per chunk
    n_groups_ = (max_slots_per_layer_ + group_slots_ - 1) / group_slots_;
    for (int c = 0; c < kCompCount; ++c)
        n_frac_[c] = geo_.comp_active(c) ? (max_slots_per_layer_ + geo_.comp_ppc[c] - 1) / geo_.comp_ppc[c] : 0;
    // M14 (§590): a fractional component is mapped one chunk per group (frac_ordinal), which is sound only while
    // one chunk covers a whole group.  Every shipped stride satisfies it (a scale plane is 2 B per 32 or 64 values,
    // an indexer row 2 B per cell, so both pack MORE slots per chunk than the code plane does); an asymmetric page
    // must not be able to under-map silently, so a geometry that breaks the law is refused here.
    for (int c = 0; c < kCompCount; ++c) {
        if (!geo_.comp_active(c) || is_whole_group_comp(c)) continue;
        if (geo_.comp_ppc[c] < group_slots_) {
            err = "PagedKvPool::open: component " + std::to_string(c) + "'s chunk holds " +
                  std::to_string(geo_.comp_ppc[c]) + " slots, fewer than one group (" + std::to_string(group_slots_) +
                  ")";
            return false;
        }
    }
    comp_ranges_.resize((size_t) geo_.n_qsa_layers * kCompCount);
    for (int64_t l = 0; l < geo_.n_qsa_layers; ++l) {
        for (int c = 0; c < kCompCount; ++c) {
            if (!geo_.comp_active(c)) continue;
            auto r = std::make_unique<VmmRange>();
            if (!r->reserve((uint64_t) n_frac_[c] * G)) {
                err = "PagedKvPool::open: the driver refused the arena's virtual address space";
                return false;
            }
            comp_ranges_[(size_t) (l * kCompCount + c)] = std::move(r);
        }
    }
    const int64_t slots = max_slots_per_layer_ * geo_.n_qsa_layers;
    slot_state_.assign((size_t) slots, 0);
    refs_.assign((size_t) slots, 0);
    slot_gen_.assign((size_t) slots, 0);
    group_live_.assign((size_t) n_groups_ * geo_.n_qsa_layers, 0);
    group_mapped_.assign((size_t) n_groups_ * geo_.n_qsa_layers, 0);
    // Fractional-chunk refcounts cover every component whose chunk is NOT one group (the scale and indexer planes,
    // and in an asymmetric page the half-size V codes plane).  Whole-group components are tracked by group_mapped_.
    int64_t frac_per_layer = 0;
    for (int c = 0; c < kCompCount; ++c)
        if (geo_.comp_active(c) && !is_whole_group_comp(c)) frac_per_layer += n_frac_[c];
    frac_base_ = frac_per_layer;
    frac_refs_.assign((size_t) frac_per_layer * geo_.n_qsa_layers, 0);
    next_local_.assign((size_t) geo_.n_qsa_layers, 0);
    open_ = true;
    return true;
}

int64_t PagedKvPool::close() {
    if (!open_) return 0;
    int64_t leaked = 0;
    for (size_t i = 0; i < slot_state_.size(); ++i)
        if (slot_state_[i] == 1) ++leaked;          // claimed and never released
    for (size_t g = 0; g < group_mapped_.size(); ++g) {
        if (!group_mapped_[g]) continue;
        const int64_t layer = (int64_t) g / n_groups_, group = (int64_t) g % n_groups_;
        unmap_group_components(layer, group);
        group_mapped_[g] = 0;
    }
    if (moment_range_) {
        if (moments_chunks_held() > 0) cudaDeviceSynchronize();
        for (int64_t c = 0; c < moment_chunks_; ++c) {
            if (c < (int64_t) moment_chunk_mapped_.size() && moment_chunk_mapped_[(size_t) c]) {
                pool_->unmap(*moment_range_, c, Consumer::Kv);
                moment_chunk_mapped_[(size_t) c] = 0;
            }
        }
        moment_range_.reset();
    }
    moment_chunk_mapped_.clear();
    moment_n_head_kv_ = 0;
    moment_page_bytes_ = 0;
    moment_chunks_ = 0;
    comp_ranges_.clear();
    slot_state_.clear(); refs_.clear(); group_live_.clear(); group_mapped_.clear(); frac_refs_.clear();
    lru_groups_.clear(); in_lru_.clear();
    free_cached_ = 0;
    open_ = false;
    return leaked;
}

// The fractional chunk of component `comp` covering `group`'s slots, as a global frac ordinal.  The ordinal space
// counts exactly the components open() treats as fractional (its frac_per_layer loop), in KvComp order.
int64_t PagedKvPool::frac_ordinal(int64_t layer, int comp, int64_t group) const {
    int64_t comp_off = 0;
    for (int c = 0; c < comp; ++c)
        if (geo_.comp_active(c) && !is_whole_group_comp(c)) comp_off += n_frac_[c];
    return layer * frac_base_ + comp_off + (group * group_slots_) / geo_.comp_ppc[comp];
}

bool PagedKvPool::map_frac(int64_t layer, int comp, int64_t group) {
    if (!geo_.comp_active(comp)) return true;
    const int64_t go = frac_ordinal(layer, comp, group);
    if (frac_refs_[go]++ > 0) return true;                       // already mapped by a sibling group
    const int64_t chunk = (group * group_slots_) / geo_.comp_ppc[comp];
    auto& range = *comp_ranges_[(size_t) (layer * kCompCount + comp)];
    if (!pool_->map_range(range, chunk, chunk + 1, Consumer::Kv)) { --frac_refs_[go]; return false; }
    if (!pool_->zero_mapped(range, chunk, chunk + 1)) {
        pool_->unmap(range, chunk, Consumer::Kv);
        --frac_refs_[go];
        return false;
    }
    return true;
}

void PagedKvPool::unmap_frac(int64_t layer, int comp, int64_t group) {
    if (!geo_.comp_active(comp)) return;
    const int64_t go = frac_ordinal(layer, comp, group);
    if (frac_refs_[go] <= 0) return;
    if (--frac_refs_[go] != 0) return;                           // a sibling group still needs it
    const int64_t chunk = (group * group_slots_) / geo_.comp_ppc[comp];
    pool_->unmap(*comp_ranges_[(size_t) (layer * kCompCount + comp)], chunk, Consumer::Kv);
}

void PagedKvPool::unmap_group_components(int64_t layer, int64_t group) {
    for (int c = 0; c < kCompCount; ++c) {
        if (!geo_.comp_active(c)) continue;
        if (is_whole_group_comp(c))
            pool_->unmap(*comp_ranges_[(size_t) (layer * kCompCount + c)], group, Consumer::Kv);
        else
            unmap_frac(layer, c, group);
    }
}

bool PagedKvPool::ensure_group_backed(int64_t layer, int64_t group) {
    const int64_t ggroup = layer * n_groups_ + group;
    if (group_mapped_[ggroup]) return true;
    // M14 (§590): the pass is DERIVED from the geometry instead of naming K and V.  Whole-group components - the K
    // and V code planes of an INT8 page, the K plane alone of a K8V4 page - are mapped whole-chunk-first, exactly
    // as before; every other component (the scale planes, the indexer plane, and a K8V4 page's half-size V plane)
    // rides the fractional refcounts.  A refusal anywhere unwinds everything this group mapped, so a failed
    // backing never leaves a physical chunk mapped that no group holds.
    bool mapped[kCompCount] = {};
    for (int c = 0; c < kCompCount; ++c) {
        if (!is_whole_group_comp(c)) continue;
        auto& range = *comp_ranges_[(size_t) (layer * kCompCount + c)];
        if (!pool_->map_range(range, group, group + 1, Consumer::Kv)) {
            for (int d = 0; d < c; ++d)
                if (mapped[d]) pool_->unmap(*comp_ranges_[(size_t) (layer * kCompCount + d)], group, Consumer::Kv);
            return false;
        }
        mapped[c] = true;
        // A chunk the pool hands over may have held another consumer's bytes (an expert, evicted KV): zero it,
        // the same law as Strata's elastic pool (layer.cpp `pool_grow`).  The pool issues the write so it can
        // keep the unmap behind it.
        if (!pool_->zero_mapped(range, group, group + 1)) {
            pool_->unmap(range, group, Consumer::Kv);
            mapped[c] = false;
            for (int d = 0; d < c; ++d)
                if (mapped[d]) pool_->unmap(*comp_ranges_[(size_t) (layer * kCompCount + d)], group, Consumer::Kv);
            return false;
        }
    }
    for (int c = 0; c < kCompCount; ++c) {
        if (!geo_.comp_active(c) || is_whole_group_comp(c)) continue;
        if (!map_frac(layer, c, group)) {
            for (int d = 0; d < kCompCount; ++d) {                // unwind what this group just mapped
                if (!mapped[d]) continue;
                if (is_whole_group_comp(d))
                    pool_->unmap(*comp_ranges_[(size_t) (layer * kCompCount + d)], group, Consumer::Kv);
                else
                    unmap_frac(layer, d, group);
            }
            return false;
        }
        mapped[c] = true;
    }
    group_mapped_[ggroup] = 1;
    in_lru_.erase(ggroup);
    cudaStreamSynchronize((cudaStream_t) 0);
    return true;
}

void PagedKvPool::touch_group(int64_t ggroup) {
    if (group_live_[ggroup] != 0 || in_lru_[ggroup]) return;
    lru_groups_.push_back(ggroup);
    in_lru_[ggroup] = true;
}

PageId PagedKvPool::alloc_page(int layer, void* stream) {
    if (!open_ || layer < 0 || layer >= geo_.n_qsa_layers) return kNoPage;
    auto clear_moment_if_mapped = [&](PageId pid) {
        if (!moments_enabled() || pid < 0 || pid >= slots_total()) return;
        const int64_t G = (int64_t) VramPool::granularity();
        if (G <= 0) return;
        const int64_t off = (local_of(pid) * geo_.n_qsa_layers + layer_of(pid)) * moment_page_bytes_;
        const int64_t c0 = off / G;
        const int64_t c1 = (off + moment_page_bytes_ - 1) / G;
        if (c0 < 0 || c1 >= moment_chunks_) return;
        for (int64_t c = c0; c <= c1; ++c) {
            if (c >= (int64_t) moment_chunk_mapped_.size() || !moment_chunk_mapped_[(size_t) c]) return;
        }
        if (stream != nullptr) {
            if (cudaMemsetAsync(moment_addr(pid), 0, (size_t) moment_page_bytes_,
                                static_cast<cudaStream_t>(stream)) != cudaSuccess) {
                cudaGetLastError();
            }
        } else {
            if (cudaMemsetAsync(moment_addr(pid), 0, (size_t) moment_page_bytes_, (cudaStream_t) 0) != cudaSuccess) {
                cudaGetLastError();
            }
            cudaStreamSynchronize((cudaStream_t) 0);
        }
    };
    // Reuse a cached slot in this layer first: its bytes are stale, so the owner overwrites them, but its
    // physical backing is already paid for.
    int64_t& nl = next_local_[(size_t) layer];
        // §472 fix 4: a cached slot in this layer is reusable - its bytes are stale, so the owner overwrites them,
        // but its physical backing is already paid for.  Pass 0 takes the mapped+cached slots; pass 1 takes the
        // cached+unmapped slots a spill or evict_cached left behind (slot_state 3) and maps their group back with
        // ensure_group_backed before reusing the slot.  Without that second pass, a 128k solo stream that spilled
        // its oldest pages burned a fresh group per chunk even though the spilled groups were free, and hit
        // max_slots_per_layer_ with the arena full of reusable slots (the 78,848/130,880 exhaustion).
        for (int64_t pass = 0; pass < 2; ++pass) {
            const int want_state = pass == 0 ? 2 : 3;
            for (int64_t local = 0; local < nl; ++local) {
                const int64_t id = layer * max_slots_per_layer_ + local;
                if (slot_state_[id] != want_state) continue;
                if (want_state == 3 && !ensure_group_backed(layer, local / group_slots_)) continue;
                if (want_state == 3) {
                    // §498 fix 2: the remap zeroed the whole group, so siblings still at 3 are mapped+cached now -
                    // promote them to 2 (free_cached_ unchanged: 2 and 3 both count) and keep their radix entries stale.
                    const int64_t gbase = layer * max_slots_per_layer_ + (local / group_slots_) * group_slots_;
                    const int64_t gend = std::min<int64_t>(gbase + group_slots_, (layer + 1) * max_slots_per_layer_);
                    for (int64_t sid = gbase; sid < gend; ++sid)
                        if (slot_state_[sid] == 3) slot_state_[sid] = 2;
                }
                slot_state_[id] = 1; refs_[id] = 1; ++slot_gen_[id]; --free_cached_;   // §358 (b): new incarnation
                const int64_t ggroup = layer * n_groups_ + local / group_slots_;
                ++group_live_[ggroup];
                in_lru_.erase(ggroup);
                std::erase(lru_groups_, ggroup);
                clear_moment_if_mapped((PageId) id);
                return (PageId) id;
            }
        }
    if (nl >= max_slots_per_layer_) return kNoPage;      // the arena is exhausted (a policy line, not VRAM)
    const int64_t local = nl++;
    const int64_t group = local / group_slots_;
    if (!ensure_group_backed(layer, group)) { --nl; return kNoPage; }
    const int64_t id = layer * max_slots_per_layer_ + local;
    slot_state_[id] = 1; refs_[id] = 1; ++slot_gen_[id];   // §358 (b): a fresh slot is still an incarnation
    ++group_live_[layer * n_groups_ + group];
    return (PageId) id;
}

bool PagedKvPool::claim(PageId id) {
    if (!open_ || id < 0 || id >= (int64_t) refs_.size()) return false;
    if (slot_state_[id] == 0) return false;                       // never allocated: not ours to claim
    const int64_t layer = layer_of(id), local = local_of(id);
    const int64_t ggroup = layer * n_groups_ + local / group_slots_;
    if (refs_[id] == 0) {                                         // it was cached: it needs a holder again
        if (!group_mapped_[ggroup] && !ensure_group_backed(layer, local / group_slots_)) return false;
        --free_cached_;
        ++group_live_[ggroup];
        in_lru_.erase(ggroup);
        std::erase(lru_groups_, ggroup);
    }
    ++refs_[id];
    slot_state_[id] = 1;
    return true;
}

void PagedKvPool::release_page(PageId id) {
    if (!open_ || id < 0 || id >= (int64_t) refs_.size()) { ++leaks_; return; }
    if (refs_[id] <= 0) { ++leaks_; return; }             // released twice: counted, never a phantom free
    if (--refs_[id] != 0) return;
    const int64_t layer = layer_of(id), local = local_of(id);
    const int64_t ggroup = layer * n_groups_ + local / group_slots_;
    --group_live_[ggroup];
    slot_state_[id] = group_mapped_[ggroup] ? 2 : 3;
    ++free_cached_;
    touch_group(ggroup);
}

bool PagedKvPool::is_mapped(PageId id) const {
    if (id < 0 || id >= (int64_t) slot_state_.size()) return false;
    return group_mapped_[(size_t) group_of(id)] != 0;
}

uint8_t* PagedKvPool::comp_addr(PageId id, int comp) const {
    if (!open_ || id < 0 || id >= (int64_t) slot_state_.size() || !geo_.comp_active(comp)) return nullptr;
    const auto& r = comp_ranges_[(size_t) (layer_of(id) * kCompCount + comp)];
    if (!r) return nullptr;
    const int64_t local = local_of(id);
    // The kernel's own addressing: slot L at L * stride inside its component's contiguous arena.
    return r->base() + (uint64_t) local * (uint64_t) geo_.comp_stride[comp];
}

void* PagedKvPool::arena_base(int layer, KvComp comp) const {
    if (!open_ || layer < 0 || (size_t) layer * kCompCount >= comp_ranges_.size() || !geo_.comp_active(comp))
        return nullptr;
    const auto& r = comp_ranges_[(size_t) layer * kCompCount + (size_t) comp];
    return r ? r->base() : nullptr;
}

bool PagedKvPool::enable_moments(int64_t n_head_kv, std::string& err) {
    if (!open_ || !pool_) {
        err = "PagedKvPool::enable_moments: pool is not open";
        return false;
    }
    if (n_head_kv <= 0) {
        err = "PagedKvPool::enable_moments: n_head_kv must be positive";
        return false;
    }
    if (moments_enabled()) {
        if (moment_n_head_kv_ == n_head_kv) return true;
        err = "PagedKvPool::enable_moments: already enabled with a different n_head_kv";
        return false;
    }
    const uint64_t G = VramPool::granularity();
    if (G == 0) {
        err = "PagedKvPool::enable_moments: CUDA VMM is unavailable";
        return false;
    }
    const int64_t page_bytes = n_head_kv * (int64_t) sizeof(strata::kernels::QsaHeadMoment);
    const uint64_t raw_va =
        (uint64_t) max_slots_per_layer_ * (uint64_t) geo_.n_qsa_layers * (uint64_t) page_bytes;
    const uint64_t total_va = ((raw_va + G - 1) / G) * G;
    auto r = std::make_unique<VmmRange>();
    if (!r->reserve(total_va)) {
        err = "PagedKvPool::enable_moments: failed to reserve moment virtual address space";
        return false;
    }
    moment_range_ = std::move(r);
    moment_n_head_kv_ = n_head_kv;
    moment_page_bytes_ = page_bytes;
    moment_chunks_ = (int64_t) (total_va / G);
    moment_chunk_mapped_.assign((size_t) moment_chunks_, 0);
    return true;
}

const strata::kernels::QsaHeadMoment* PagedKvPool::moments_base() const {
    if (!moment_range_) return nullptr;
    return reinterpret_cast<const strata::kernels::QsaHeadMoment*>(moment_range_->base());
}

strata::kernels::QsaHeadMoment* PagedKvPool::moment_addr(PageId id) const {
    if (!moments_enabled() || id < 0 || id >= slots_total()) return nullptr;
    auto* base = reinterpret_cast<strata::kernels::QsaHeadMoment*>(moment_range_->base());
    return base + (local_of(id) * geo_.n_qsa_layers + layer_of(id)) * moment_n_head_kv_;
}

bool PagedKvPool::ensure_moment_mapped(PageId id) {
    if (!open_ || !moments_enabled() || !pool_ || id < 0 || id >= slots_total()) return false;
    const int64_t G = (int64_t) VramPool::granularity();
    if (G <= 0) return false;
    const int64_t off = (local_of(id) * geo_.n_qsa_layers + layer_of(id)) * moment_page_bytes_;
    const int64_t c0 = off / G;
    const int64_t c1 = (off + moment_page_bytes_ - 1) / G;
    if (c0 < 0 || c1 >= moment_chunks_) return false;
    std::vector<int64_t> mapped_now;
    for (int64_t c = c0; c <= c1; ++c) {
        if (moment_chunk_mapped_[(size_t) c]) continue;
        if (!pool_->probe(1, Consumer::Kv) || !pool_->map_range(*moment_range_, c, c + 1, Consumer::Kv)) {
            for (int64_t mc : mapped_now) {
                pool_->unmap(*moment_range_, mc, Consumer::Kv);
                moment_chunk_mapped_[(size_t) mc] = 0;
            }
            return false;
        }
        if (!pool_->zero_mapped(*moment_range_, c, c + 1)) {
            pool_->unmap(*moment_range_, c, Consumer::Kv);
            for (int64_t mc : mapped_now) {
                pool_->unmap(*moment_range_, mc, Consumer::Kv);
                moment_chunk_mapped_[(size_t) mc] = 0;
            }
            return false;
        }
        moment_chunk_mapped_[(size_t) c] = 1;
        mapped_now.push_back(c);
    }
    if (!mapped_now.empty()) cudaStreamSynchronize((cudaStream_t) 0);
    return true;
}

bool PagedKvPool::compute_page_moment(PageId id, void* stream) {
    if (!moments_enabled()) return true;
    if (id < 0 || id >= slots_total() || !is_mapped(id)) return false;
    if (!ensure_moment_mapped(id)) return false;
    int kv_mode = 1;
    switch (geo_.kv_format) {
        case KvFormat::kInt8: kv_mode = 1; break;
        case KvFormat::kK8V4: kv_mode = 5; break;
        case KvFormat::kQ4:   kv_mode = 4; break;
        default:              kv_mode = 1; break;
    }
    const int layer = (int) layer_of(id);
    strata::kernels::qsa_compute_page_moment(
        arena_base(layer, kCompK),
        arena_base(layer, kCompV),
        reinterpret_cast<const uint16_t*>(arena_base(layer, kCompKS)),
        reinterpret_cast<const uint16_t*>(arena_base(layer, kCompVS)),
        kv_mode,
        local_of(id),
        geo_.page_tokens,
        geo_.native_granule,
        moment_n_head_kv_,
        moment_addr(id),
        stream);
    return true;
}

int64_t PagedKvPool::moments_chunks_held() const {
    int64_t n = 0;
    for (uint8_t m : moment_chunk_mapped_) n += m != 0;
    return n;
}

int64_t PagedKvPool::evict_cached(int64_t pages_wanted) {
    if (!open_) return 0;
    int64_t evicted = 0;
    while (evicted < pages_wanted && !lru_groups_.empty()) {
        const int64_t ggroup = lru_groups_.front();
        lru_groups_.pop_front();
        in_lru_.erase(ggroup);
        if (group_live_[ggroup] != 0 || !group_mapped_[ggroup]) continue;   // raced back into use
        const int64_t layer = ggroup / n_groups_, group = ggroup % n_groups_;
        unmap_group_components(layer, group);
        group_mapped_[ggroup] = 0;
        int64_t freed = 0;
        for (int64_t s = 0; s < group_slots_; ++s) {
            const int64_t id = layer * max_slots_per_layer_ + group * group_slots_ + s;
            if (id >= (int64_t) slot_state_.size()) break;
            // §498 fix 1: the 2->3 flip is an incarnation change - bump the gen or a sibling's filed key still matches
            // and attach_prefix adopts the zeroed group bytes as a prefix hit after the next remap.
            if (slot_state_[id] == 2) { slot_state_[id] = 3; ++slot_gen_[id]; ++freed; }
        }
        evicted += freed;
    }
    return evicted;
}

PagedKvPool::Census PagedKvPool::census() const {
    Census c;
    for (size_t i = 0; i < slot_state_.size(); ++i) {
        if (slot_state_[i] == 1) ++c.slots_live;
        else if (slot_state_[i] == 2) ++c.slots_cached_mapped;
        else if (slot_state_[i] == 3) ++c.slots_cached_unmapped;
    }
    c.leaks = leaks_;
    return c;
}

// ---------------------------------------------------------------- PrefixRadixIndex

uint64_t PrefixRadixIndex::page_hash(uint64_t parent, const int32_t* tokens, int64_t n) {
    uint64_t h = 1469598103934665603ull;          // FNV-1a 64
    auto mix = [&h](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    mix(parent);
    for (int64_t i = 0; i < n; ++i) mix((uint64_t) (uint32_t) tokens[i]);
    mix((uint64_t) n);
    return h;
}

PrefixRadixIndex::AttachResult PrefixRadixIndex::attach_prefix(PagedKvPool& pool, const std::vector<int32_t>& tokens,
                                                               int64_t upto, std::vector<PageId>& out_pages,
                                                               std::vector<uint64_t>& out_keys,
                                                               uint64_t root_seed) {
    AttachResult r;
    const int64_t P = pool.geometry().page_tokens;
    if (upto > (int64_t) tokens.size()) upto = (int64_t) tokens.size();
    out_pages.clear();
    out_keys.clear();
    uint64_t parent = root_seed;
    for (int64_t off = 0; off + P <= upto; off += P) {
        const uint64_t key = page_hash(parent, tokens.data() + off, P);
        for (int64_t l = 0; l < pool.geometry().n_qsa_layers; ++l) {
            Hash64PageKey k{key, (int32_t) l};
            auto it = by_key_.find(k);
            PageId page;
            // §358 (b): the entry is only live while it still names THIS incarnation of the slot.
            if (it != by_key_.end() && pool.is_mapped(it->second.id)
                    && pool.slot_gen(it->second.id) == it->second.gen) {
                page = it->second.id;
                pool.claim(page);                       // a second holder for the same content
                ++r.pages_hit;
            } else {
                if (it != by_key_.end()) by_key_.erase(it);            // evicted or recycled under us: stale
                page = pool.alloc_page((int) l);
                if (page == kNoPage) return r;                          // the pool refused: the caller unwinds
                by_key_[k] = {page, pool.slot_gen(page)};
                ++r.pages_new;
            }
            out_pages.push_back(page);
            out_keys.push_back(key);
        }
        r.tokens_covered += P;
        parent = key;
    }
    return r;
}

int64_t PrefixRadixIndex::lookup_prefix(PagedKvPool& pool, const std::vector<int32_t>& tokens, int64_t upto,
                                        std::vector<PageId>& out_pages, std::vector<uint64_t>& out_keys,
                                        uint64_t root_seed) {
    const int64_t P = pool.geometry().page_tokens;
    if (upto > (int64_t) tokens.size()) upto = (int64_t) tokens.size();
    out_pages.clear();
    out_keys.clear();
    uint64_t parent = root_seed;
    int64_t cells = 0;
    for (int64_t off = 0; off + P <= upto; off += P) {
        const uint64_t key = page_hash(parent, tokens.data() + off, P);
        // A logical page is only reusable when EVERY QSA layer's page for it is here and mapped: a partial hit
        // would hand the attention half a prefix, which is the wrong-logits failure mode in another costume.
        const int64_t Q = pool.geometry().n_qsa_layers;
        if (Q <= 0) return cells;
        std::vector<PageId> hit((size_t) Q, kNoPage);
        bool ok = true;
        for (int64_t l = 0; l < Q; ++l) {
            Hash64PageKey k{key, (int32_t) l};
            auto it = by_key_.find(k);
            // §358 (b): a filed key whose slot was recycled (gen moved) is a miss, not a hit.
            if (it == by_key_.end() || !pool.is_mapped(it->second.id)
                    || pool.slot_gen(it->second.id) != it->second.gen) {
                if (it != by_key_.end()) by_key_.erase(it);          // evicted or recycled under us: stale
                ok = false;
                break;
            }
            hit[l] = it->second.id;
        }
        if (!ok) break;
        for (int64_t l = 0; l < Q; ++l) {
            pool.claim(hit[l]);
            out_pages.push_back(hit[l]);
            out_keys.push_back(key);
        }
        cells += P;
        parent = key;
    }
    return cells;
}

PageId PrefixRadixIndex::seal_page(PagedKvPool& pool, int layer, uint64_t parent, const int32_t* tokens, PageId mine,
                                   bool& deduped) {
    deduped = false;
    const uint64_t key = page_hash(parent, tokens, pool.geometry().page_tokens);
    Hash64PageKey k{key, layer};
    auto it = by_key_.find(k);
    // §358 (b): dedup only against a LIVE incarnation.  The 352 Gate 4 failure was exactly this line trusting a
    // filed key whose slot had been released and recycled by another conversation: the "owner" was that other
    // conversation's bytes, and the sealed page was handed to the wrong prefix.
    if (it != by_key_.end() && it->second.id != mine && pool.is_mapped(it->second.id)
            && pool.slot_gen(it->second.id) == it->second.gen) {
        // The content already exists: claim the shared page and hand the duplicate back.  This is the seal-time
        // dedup - two streams that grew the same tokens independently end on one physical page.
        pool.claim(it->second.id);
        pool.release_page(mine);
        ++dedups_;
        deduped = true;
        return it->second.id;
    }
    if (it != by_key_.end()) by_key_.erase(it);                        // stale (evicted or recycled slot)
    by_key_[k] = {mine, pool.slot_gen(mine)};
    return mine;
}

void PrefixRadixIndex::release(PagedKvPool& pool, int layer, uint64_t key, PageId id) {
    pool.release_page(id);
    if (pool.refcount(id) != 0) return;                                // other holders keep it alive
    const auto it = by_key_.find(Hash64PageKey{key, layer});
    if (it != by_key_.end() && it->second.id == id) by_key_.erase(it); // the key stops naming a dead page
}

int64_t PrefixRadixIndex::prune(PagedKvPool& pool) {
    int64_t dropped = 0;
    for (auto it = by_key_.begin(); it != by_key_.end();) {
        // §358 (b): a gen mismatch means the slot was recycled under the entry - stale even if still mapped.
        if (pool.slot_gen(it->second.id) != it->second.gen
                || (!pool.is_mapped(it->second.id) && pool.refcount(it->second.id) <= 0)) {
            it = by_key_.erase(it); ++dropped;
        }
        else ++it;
    }
    return dropped;
}

// ---------------------------------------------------------------- StreamStatePool

StreamStateBytes StreamStateBytes::for_model(const strata::core::ModelGeometry& g, bool gdn_bf16,
                                             const ILayerSchedule* sched) {
    StreamStateBytes b;
    if (sched != nullptr) {
        int64_t ng = 0;
        for (int64_t v = 0; v < sched->n_visits(); ++v) {
            if (!strata::core::is_qsa_layer(g, sched->weight_layer(v))) ++ng;
        }
        b.n_gdn_layers = ng;
    } else {
        b.n_gdn_layers = g.qsa_interval > 0 ? (g.n_layers - g.n_layers / g.qsa_interval) : 0;  // the non-QSA layers run GDN
    }
    b.state_floats_per_layer = g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    b.conv_floats_per_layer = g.ssm_conv_channels * (g.ssm_d_conv > 0 ? (g.ssm_d_conv - 1) : 0);
    b.gdn_floats_per_layer = b.state_floats_per_layer + b.conv_floats_per_layer;   // session.cpp `gdn_state_floats`
    // §308: the recurrent state is BF16 by default (FP32 inner accumulation happens inside the kernels); the
    // conv history stays FP32 in both modes.  fp32 mode is the oracle/debug form, bit-identical to build-303.
    const int64_t esz = gdn_bf16 ? 2 : 4;
    b.gdn_bf16 = gdn_bf16;
    b.state_bytes = b.n_gdn_layers * b.state_floats_per_layer * esz;
    b.conv_bytes = b.n_gdn_layers * b.conv_floats_per_layer * 4;
    b.gdn_bytes = b.state_bytes + b.conv_bytes;
    // The PLE history: the n-gram window of `hc_dim`-wide embeddings, FP32 (conversation_park_disk.cpp layout).
    // M10-A: gated on has_hyper_connections() so non-PLE families (e.g., qwen35moe / pure-attention MoE) get 0.
    const int64_t ple_rows = 128;
    b.ple_bytes = g.has_hyper_connections() ? (ple_rows * g.hc * g.n_embd * 4) : 0;
    b.total = b.gdn_bytes + b.ple_bytes;
    return b;
}

StreamStateBytes StreamStateBytes::from_spec(const RuntimeGeometry& rg, const StreamStateSpec& spec) {
    StreamStateBytes b;
    b.n_gdn_layers = spec.n_gdn_layers;
    b.state_floats_per_layer = rg.gdn_state_floats_per_layer;
    b.conv_floats_per_layer = rg.gdn_conv_floats_per_layer;
    b.gdn_floats_per_layer = b.state_floats_per_layer + b.conv_floats_per_layer;
    b.gdn_bf16 = spec.gdn_bf16;
    b.state_bytes = spec.state_bytes;
    b.conv_bytes = spec.conv_bytes;
    b.gdn_bytes = spec.gdn_bytes;
    b.ple_bytes = spec.ple_bytes;
    b.total = spec.total_bytes;
    return b;
}

bool StreamStatePool::open(const strata::core::ModelGeometry& g, VramPool& pool, std::string& err, bool gdn_bf16,
                           const ILayerSchedule* sched) {
    if (open_) { err = "StreamStatePool::open: already open"; return false; }
    bytes_ = StreamStateBytes::for_model(g, gdn_bf16, sched);
    if (bytes_.total < 0) { err = "StreamStatePool::open: invalid state size"; return false; }
    pool_ = &pool;
    open_ = true;
    return true;
}

bool StreamStatePool::open(const RuntimeGeometry& rg, const StreamStateSpec& spec, VramPool& pool, std::string& err) {
    if (open_) { err = "StreamStatePool::open: already open"; return false; }
    bytes_ = StreamStateBytes::from_spec(rg, spec);
    if (bytes_.total < 0) { err = "StreamStatePool::open: invalid StreamStateSpec"; return false; }
    pool_ = &pool;
    open_ = true;
    return true;
}

int64_t StreamStatePool::close() {
    if (!open_) return 0;
    for (auto& kv : active_ranges_)
        if (kv.second)
            for (int64_t i = 0; i < kv.second->chunks(); ++i) pool_->unmap(*kv.second, i, Consumer::StreamState);
    active_ranges_.clear();
    for (auto& kv : checkpoints_)
        if (kv.second.range) {
            for (int64_t i = 0; i < kv.second.range->chunks(); ++i) pool_->unmap(*kv.second.range, i, Consumer::StreamState);
            kv.second.range.reset();
        }
    checkpoints_.clear();
    const int64_t still = active_;
    active_ = peak_active_ = 0;
    open_ = false;
    return still;
}

StreamStatePool::Handle StreamStatePool::acquire(int64_t stream_id) {
    Handle h;
    if (!open_) return h;
    // M10-A: pure-attention families have 0 B recurrent state (total == 0) - valid handle, 0 VRAM chunks.
    if (bytes_.total == 0) {
        h.stream_id = stream_id;
        active_ranges_[stream_id] = nullptr;
        ++active_;
        if (active_ > peak_active_) peak_active_ = active_;
        return h;
    }
    const uint64_t G = VramPool::granularity();
    auto r = std::make_unique<VmmRange>();
    if (!r->reserve((uint64_t) ((bytes_.total + (int64_t) G - 1) / G) * G)) return h;
    const int64_t need = r->chunks();
    if (!pool_->probe(need, Consumer::StreamState)) { return h; }      // the floor/budget refused: loud, clean
    if (!pool_->map_range(*r, 0, need, Consumer::StreamState)) { return h; }
    if (!pool_->zero_mapped(*r, 0, need)) {
        for (int64_t i = 0; i < need; ++i) pool_->unmap(*r, i, Consumer::StreamState);
        return h;
    }
    h.stream_id = stream_id;
    h.gdn_state = bytes_.state_bytes > 0 ? r->base() : nullptr;                                       // (n_gdn, state_floats) BF16 or FP32
    h.gdn_conv = bytes_.conv_bytes > 0 ? (r->base() + (uint64_t) bytes_.state_bytes) : nullptr;       // (n_gdn, conv_floats) FP32, always
    h.ple_hist = bytes_.ple_bytes > 0 ? (r->base() + (uint64_t) bytes_.gdn_bytes) : nullptr;
    h.chunks = need;
    active_ranges_[stream_id] = std::move(r);      // the range outlives the handle; release() unmaps exactly it
    ++active_;
    if (active_ > peak_active_) peak_active_ = active_;
    return h;
}

bool StreamStatePool::release(Handle& h) {
    if (!open_ || h.stream_id < 0) return false;
    auto it = active_ranges_.find(h.stream_id);
    if (it == active_ranges_.end()) return false;
    if (it->second)
        for (int64_t i = 0; i < it->second->chunks(); ++i) pool_->unmap(*it->second, i, Consumer::StreamState);
    active_ranges_.erase(it);
    h = Handle{};
    --active_;
    return true;
}

int64_t StreamStatePool::save_checkpoint(uint64_t node_key, const Handle& h, void* /*stream*/) {
    if (!open_ || h.stream_id < 0) return -1;
    if (bytes_.total == 0) {
        auto& slot = checkpoints_[node_key];
        slot.range.reset();
        slot.refs = 1;
        return 0;
    }
    auto r = std::make_unique<VmmRange>();
    const uint64_t G = VramPool::granularity();
    if (!r->reserve((uint64_t) ((bytes_.total + (int64_t) G - 1) / G) * G)) return -1;
    if (!pool_->map_range(*r, 0, r->chunks(), Consumer::StreamState)) return -1;
    if (bytes_.gdn_bytes > 0 &&
        cudaMemcpy(r->base(), h.gdn_state, (size_t) bytes_.gdn_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
        for (int64_t i = 0; i < r->chunks(); ++i) pool_->unmap(*r, i, Consumer::StreamState);
        return -1;
    }
    if (bytes_.ple_bytes > 0 &&
        cudaMemcpy(r->base() + (uint64_t) bytes_.gdn_bytes, h.ple_hist, (size_t) bytes_.ple_bytes,
                   cudaMemcpyDeviceToDevice) != cudaSuccess) {
        for (int64_t i = 0; i < r->chunks(); ++i) pool_->unmap(*r, i, Consumer::StreamState);
        return -1;
    }
    auto& slot = checkpoints_[node_key];
    if (slot.range)
        for (int64_t i = 0; i < slot.range->chunks(); ++i) pool_->unmap(*slot.range, i, Consumer::StreamState);
    slot.range = std::move(r);
    slot.refs = 1;
    return 0;
}

int64_t StreamStatePool::load_checkpoint(uint64_t node_key, Handle& h, void* /*stream*/) const {
    if (!open_ || h.stream_id < 0) return -1;
    auto it = checkpoints_.find(node_key);
    if (it == checkpoints_.end()) return -1;
    if (bytes_.total == 0) return 0;
    if (!it->second.range) return -1;
    if (bytes_.gdn_bytes > 0 &&
        cudaMemcpy(h.gdn_state, it->second.range->base(), (size_t) bytes_.gdn_bytes, cudaMemcpyDeviceToDevice)
            != cudaSuccess) return -1;
    if (bytes_.ple_bytes > 0 &&
        cudaMemcpy(h.ple_hist, it->second.range->base() + (uint64_t) bytes_.gdn_bytes, (size_t) bytes_.ple_bytes,
                   cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;
    return 0;
}

int64_t StreamStatePool::drop_checkpoint(uint64_t node_key) {
    auto it = checkpoints_.find(node_key);
    if (it == checkpoints_.end()) return 0;
    if (it->second.range)
        for (int64_t i = 0; i < it->second.range->chunks(); ++i) pool_->unmap(*it->second.range, i, Consumer::StreamState);
    checkpoints_.erase(it);
    return 1;
}

// ---------------------------------------------------------------- AdmissionGate

void AdmissionGate::report_step(double ms, int64_t rows) {
    if (rows <= 0) return;
    last_step_ms_ = ms;
    last_rows_ = rows;
    // A rolling, lightly damped per-row cost: the wide-batch step is linear in rows once the miss union is taken
    // (§298's measurement), so one number carries the projection.
    const double pr = ms / (double) rows;
    per_row_ms_ = per_row_ms_ <= 0.0 ? pr : 0.7 * per_row_ms_ + 0.3 * pr;
}

AdmissionDecision AdmissionGate::check(const PagedKvPool& kv, const StreamStatePool& states, const VramPool& pool,
                                       const KvPageGeometry& geo, int64_t new_stream_tokens) const {
    AdmissionDecision d;
    const uint64_t G = VramPool::granularity();
    // What the arriving stream needs: its KV pages (whole pages only - the tail is private) plus one running
    // state, both in 2 MiB chunks.
    const int64_t pages = (new_stream_tokens + geo.page_tokens - 1) / geo.page_tokens;
    const int64_t kv_bytes = pages * geo.n_qsa_layers * geo.page_bytes;
    const int64_t kv_chunks = (kv_bytes + (int64_t) G - 1) / (int64_t) G;
    const int64_t state_chunks = (states.bytes().total + (int64_t) G - 1) / (int64_t) G;
    d.need_chunks = kv_chunks + state_chunks;
    d.free_chunks = pool.free_chunks();
    d.floor_chunks = pool.floor_chunks();
    if (!pool.probe(d.need_chunks, Consumer::Kv)) {
        // Distinguish the two refusals: the mint budget is spent, or the expert-cache floor is.  The capacity the
        // cache can still reach is its parked free chunks plus the unminted headroom against the budget.
        const auto& ps = pool.stats();
        const int64_t capacity = ps.free_chunks + (ps.budget_chunks - ps.minted_chunks);
        if (capacity >= d.need_chunks) { d.reason = AdmissionDecision::Reason::OverloadedVramFloor; d.admit = false; return d; }
        d.reason = AdmissionDecision::Reason::OverloadedBudget;
        d.admit = false;
        return d;
    }
    // The SLA line: project the next step with this stream added.  With no measurement yet, the first streams
    // are admitted (nothing to project from) - the line becomes real as soon as the executor reports.
    if (per_row_ms_ > 0.0) {
        const int64_t rows_next = std::max<int64_t>(1, states.active() + 1);
        d.est_step_ms = per_row_ms_ * (double) rows_next;
        if (d.est_step_ms > (double) cfg_.max_interactive_step_ms * cfg_.sla_headroom) {
            d.reason = AdmissionDecision::Reason::OverloadedSla;
            d.admit = false;
            return d;
        }
    }
    d.admit = true;
    d.reason = AdmissionDecision::Reason::Admit;
    (void) kv;
    return d;
}

std::string AdmissionDecision::describe() const {
    char buf[256];
    const char* why = reason == Reason::Admit ? "ADMIT"
                    : reason == Reason::OverloadedVramFloor ? "OVERLOADED_VRAM_FLOOR"
                    : reason == Reason::OverloadedSla ? "OVERLOADED_SLA" : "OVERLOADED_BUDGET";
    std::snprintf(buf, sizeof buf, "%s need=%lld free=%lld floor=%lld est_step_ms=%.1f", why,
                  (long long) need_chunks, (long long) free_chunks, (long long) floor_chunks, est_step_ms);
    return buf;
}

}  // namespace hydragen
