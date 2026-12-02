// engine/src/hydragen/composition.cpp - the real per-layer composition (M1a-3).  See composition.hpp for the
// laws this file enforces; the numbers it must reproduce are the §308 M1-G2 gates, and the arithmetic it runs
// is layer.cpp's, unmodified, on the v2 paged pools.
//
// WHY THE CPU POOL PATH IS THE PARITY PATH: the frozen oracle config (§308, recorded in status-m1a.txt) makes
// GPU hits and CPU-pool experts bit-identical (`--expert-cache-cpu-order`, R4.2h's parity quantizer), so the
// parity runs route every routed expert through the same CPU pool and compare sums.  `use_hits` exists for the
// speed runs; it changes residency, not arithmetic.
#include "hydragen/composition.hpp"

#include "strata/core/layout.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope.hpp"
#include "hydragen/v2_kernels.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hydragen {

namespace sk = strata::kernels;
namespace sc = strata::core;

// The pool's parts staging and the doorbell are pinned at FIXED addresses; the upload kernel reads the pinned
// device mapping, exactly like the shipped token graph's `copy_from_mapped`.
static bool host_pin(void** p, size_t bytes, const char* what, std::string& err) {
    if (cudaHostAlloc(p, bytes, cudaHostAllocDefault | cudaHostAllocPortable) != cudaSuccess) {
        err = std::string("composition: pinning ") + what + " failed";
        return false;
    }
    return true;
}

CompositionHook::~CompositionHook() { close(); }

bool CompositionHook::open(ModelCore& model, PagedKvPool& kv, StreamStatePool& states, const Config& cfg,
                           std::string& err) {
    if (open_) { err = "CompositionHook::open: already open"; return false; }
    model_ = &model; kv_ = &kv; states_ = &states; cfg_ = cfg;
    const sc::ModelGeometry& g = model.geometry();

    // The co-paged indexer stores POOLED FP16 rows (§308); the kernels read the flag from the environment at
    // first use, so it must be set before any QSA shape is asked for.
    setenv("STRATA_IDX_POOL_F16", "1", 1);
    sc::qsa_set_kv_int8(true);

    // Parity contract with the build-303 oracle: the oracle runs the native pack, and `--native` pins the whole
    // arithmetic toggle set (generate.cpp:4782-4783 applied at 5693-5711/5730).  The v2 core must run the SAME
    // pinned kernels or the dlogit gate compares different math.  Defaults not touched by --native keep their
    // shipped values (fast_attn/fast_select/publish_kernel/fused_gdn ON, native_flash_attn_short OFF).
    sk::gr_set_fp32_activations(false);
    sk::gr_set_native_mmvf(true);
    sc::layer_set_fused_gr(true);
    sc::layer_set_native_bf16(true);
    sk::ple_set_native_bf16(true);
    sk::shared_expert_set_native_bf16(true);
    sk::native_moe_combine_set_enabled(true);
    sk::native_gdn_set_enabled(true);
    sk::native_router_set_enabled(true);
    sk::native_qsa_set_enabled(true);
    sk::native_qsa_indexer_set_enabled(true);
    sk::native_rope_set_enabled(true);
    sk::ple_set_native_postops(true);

    sh_ = sc::qsa_shapes(g);
    if (!sh_.idx_pool_f16) { err = "CompositionHook: the indexer pool did not come up FP16"; return false; }

    // The PLE hash constants and the rope config come from the model file, exactly as the oracle resolves
    // them (generate.cpp:5272-5294): artifact defaults, overridden by the shard's own metadata keys.  Zeroed
    // PleConsts is a divide-by-zero in ngram_rows - the SIGFPE this replaced.
    ple_consts_ = sk::ple_artifact_consts();
    rope_ = sk::rope_scaling();
    if (!cfg_.native_gguf.empty()) {
        try {
            strata::GgufFile mg(cfg_.native_gguf);
            const std::string pfx = std::string(strata::model_family_arch(g.family)) + ".";
            if (const strata::MetaValue* v = mg.get(pfx + "rope.freq_base")) rope_.freq_base = v->num();
            if (const strata::MetaValue* v = mg.get(pfx + "rope.scaling.type")) {
                const std::string t = v->s;
                if (t == "none") rope_.type = sk::RopeScalingType::None;
                else if (t == "linear") rope_.type = sk::RopeScalingType::Linear;
                else if (t == "yarn") rope_.type = sk::RopeScalingType::YaRN;
                else { err = "CompositionHook: unknown rope.scaling.type '" + t + "'"; return false; }
            }
            if (const strata::MetaValue* v = mg.get(pfx + "rope.scaling.factor")) rope_.factor = v->num();
            if (const strata::MetaValue* v = mg.get(pfx + "rope.scaling.original_context_length")) rope_.orig_ctx = v->num();
            auto arr = [&](const char* k, std::vector<uint64_t>& out) {
                const strata::MetaValue* v = mg.get(pfx + k);
                if (v == nullptr || v->type != strata::MetaType::ARRAY) return false;
                for (const strata::MetaValue& e : v->items) out.push_back(e.u);
                return true;
            };
            std::vector<uint64_t> pm, pv, po;
            const bool a1 = arr("ple.layer_multipliers", pm), a2 = arr("ple.head_vocab_sizes", pv),
                         a3 = arr("ple.head_offsets", po);
            if (a1 || a2 || a3) {
                std::string perr;
                if (!(a1 && a2 && a3) ||
                    !sk::ple_consts_from_arrays(pm, pv, po, 0, ple_consts_, perr)) {
                    err = "CompositionHook: the PLE hash constants in the model file are not usable: " +
                          ((a1 && a2 && a3) ? perr : std::string("one of the three arrays is missing"));
                    return false;
                }
            }
        } catch (const std::exception& e) { err = std::string("CompositionHook: metadata shard: ") + e.what(); return false; }
    }

    n_qsa_ = 0; n_gdn_ = 0;
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (sc::is_qsa_layer(g, l)) ++n_qsa_; else ++n_gdn_;
    topk_ = g.n_expert_used;

    // The CPU expert pool: the same adapter the shipped drive uses, minus the tier (parity: no cache, no
    // residency - every routed expert is computed by the pool).
    pool_ = new sk::cpu::ExpertPool(cfg.pool_threads);
    disp_.pool = pool_;
    disp_.src = &model.expert_source();
    disp_.n_expert = g.n_expert;
    disp_.hit_cpu_order = true;
    disp_.jobs.resize((size_t) g.n_expert);

    if (!cfg_.ple_gguf.empty()) {
        sk::PleIoOptions pio;   // default: mmap the second shard
        if (!ple_table_.open(cfg_.ple_gguf, err, pio)) {
            err = "CompositionHook: PLE table open: " + err;
            delete pool_; pool_ = nullptr;
            return false;
        }
    }

    // One RoPE table for the hook's capacity, shared by every stream's QsaStates (float64-built on the host).
    if (cudaMalloc((void**) &rope_cos_, (size_t) cfg.max_cells * (sh_.n_rot / 2) * 4) != cudaSuccess ||
        cudaMalloc((void**) &rope_sin_, (size_t) cfg.max_cells * (sh_.n_rot / 2) * 4) != cudaSuccess) {
        err = "CompositionHook: the RoPE tables failed"; close(); return false;
    }
    {
        std::vector<float> hc((size_t) cfg.max_cells * (sh_.n_rot / 2)), hs((size_t) cfg.max_cells * (sh_.n_rot / 2));
        sk::build_rope_table((int) sh_.n_rot, rope_, (int) cfg.max_cells, hc.data(), hs.data());
        cudaMemcpy(rope_cos_, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(rope_sin_, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        if (sh_.n_rot == 64) sk::rope_table_set(rope_cos_, rope_sin_, (int) cfg.max_cells, rope_);
    }
    open_ = true;
    return true;
}

void CompositionHook::close() {
    for (auto& e : streams_) free_stream(e.second);
    streams_.clear();
    if (rope_cos_) { cudaFree(rope_cos_); rope_cos_ = nullptr; }
    if (rope_sin_) { cudaFree(rope_sin_); rope_sin_ = nullptr; }
    if (ple_table_.is_open()) ple_table_.close();
    delete pool_; pool_ = nullptr;
    disp_ = sc::ExpertDispatch{};
    open_ = false;
}

bool CompositionHook::bind_stream(int64_t stream_id, std::vector<PageId> pages, std::string& err) {
    if (!open_) { err = "CompositionHook::bind_stream: not open"; return false; }
    if (streams_.count(stream_id)) { err = "CompositionHook::bind_stream: already bound"; return false; }
    const sc::ModelGeometry& g = model_->geometry();
    StreamCtx c{};
    c.id = stream_id;
    c.handle = states_->acquire(stream_id);
    if (c.handle.stream_id < 0) { err = "CompositionHook: the state pool refused a handle"; return false; }

    // Buffer arenas, sized by the same helpers the shipped session uses (k = 1 row per stream per window).
    const uint64_t gdn_b = sc::gdn_buffers_bytes(g);
    const uint64_t qb_b = sc::qsa_buffers_bytes(g, cfg_.max_cells);
    const uint64_t mb_b = sc::moe_buffers_bytes(g, 1);
    const uint64_t bb_b = sc::block_buffers_bytes(g);
    uint8_t* arena = nullptr;
    if (cudaMalloc((void**) &arena, gdn_b + qb_b + mb_b + bb_b) != cudaSuccess) {
        err = "CompositionHook: the buffer arena failed"; states_->release(c.handle); return false;
    }
    c.arena = arena;
    uint8_t* p = arena;
    p += sc::gdn_buffers_init(g, p, c.gb);
    p += sc::qsa_buffers_init(g, cfg_.max_cells, p, c.qb);
    p += sc::moe_buffers_init(g, 1, p, c.mb);
    p += sc::block_buffers_init(g, p, c.bb);

    if (sc::doorbell_init(g, topk_, c.db) == 0) {
        err = "CompositionHook: doorbell_init failed"; cudaFree(arena); states_->release(c.handle); return false;
    }

    // The GDN running state: the StreamStatePool block is the durable copy.  Mode A (fp32) runs the kernels
    // directly on it; Mode B (bf16, §308 default) keeps the durable block bf16 and runs the kernels on an fp32
    // scratch slice, swapped around each gdn_layer call - the toggle changes the STORED precision, not the math.
    const StreamStateBytes sb = StreamStateBytes::for_model(g, cfg_.gdn_bf16);
    if (cfg_.gdn_bf16) {
        if (cudaMalloc((void**) &c.gdn_state_f32, (size_t) sb.state_floats_per_layer * (size_t) n_gdn_ * 4) != cudaSuccess) {
            err = "CompositionHook: the GDN fp32 scratch failed"; free_stream(c); return false;
        }
        cudaMemset(c.gdn_state_f32, 0, (size_t) sb.state_floats_per_layer * (size_t) n_gdn_ * 4);
        c.gdn_state_bf16 = (uint16_t*) c.handle.gdn_state;
    } else {
        c.gdn_state_f32 = (float*) c.handle.gdn_state;   // the durable block IS fp32
        c.gdn_state_bf16 = nullptr;
    }
    // conv history: FP32 always; the handle's block is the durable copy and the kernels' own store.
    c.gb.conv_state = (float*) c.handle.gdn_conv;

    // Per-QSA-layer states on the paged arenas.  The kernels address at GRANULE granularity (s.page_size = 4
    // cells, kv_q8.cu: `page = table[cell / page_size]; row = (page*kv_heads + h)*page_size + off`), and one
    // pool page (64 cells) is exactly 16 consecutive granule pages inside its slot.  So the kernel-visible
    // table entry for granule j is `slot_local * 16 + (j % 16)`, and the arena's per-slot byte layout
    // ([slot][granule][head][cell]) matches the kernel's row arithmetic exactly: 16 granules x kv_heads x 4 x
    // head_dim = comp_stride[kCompK].  A second, slot-granular table feeds the indexer gather/scatter.
    const int64_t granules = cfg_.max_cells / sh_.page_size;          // 4-cell entries, the kernel's table
    c.slot_slots = cfg_.max_cells / 64 + 2;                           // 64-cell pool pages
    const int64_t pooled_rows = cfg_.max_cells / sh_.idx_block + 2;
    std::vector<int64_t> qsa_layers;
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (sc::is_qsa_layer(g, l)) qsa_layers.push_back(l);
    for (int64_t qi = 0; qi < n_qsa_; ++qi) {
        sc::QsaState st{};
        st.kv_int8 = true;
        st.k_q = (int8_t*) kv_->arena_base((int) qi, kCompK);
        st.v_q = (int8_t*) kv_->arena_base((int) qi, kCompV);
        st.k_scale = (uint16_t*) kv_->arena_base((int) qi, kCompKS);
        st.v_scale = (uint16_t*) kv_->arena_base((int) qi, kCompVS);
        if (!st.k_q || !st.v_q || !st.k_scale || !st.v_scale) {
            err = "CompositionHook: the paged arena has no base for QSA ordinal " + std::to_string(qi);
            free_stream(c); return false;
        }
        int32_t* slot_tab = nullptr;
        if (cudaMalloc((void**) &st.page_table, (size_t) granules * 4) != cudaSuccess ||
            cudaMalloc((void**) &slot_tab, (size_t) c.slot_slots * 4) != cudaSuccess ||
            cudaMalloc((void**) &st.idx_tail, (size_t) (sh_.idx_block - 1) * sh_.idx_dim * 4) != cudaSuccess ||
            cudaMalloc((void**) &st.idx_dead, (size_t) sh_.idx_dim * 4) != cudaSuccess ||
            cudaMalloc((void**) &st.idx_pooled, (size_t) pooled_rows * sh_.idx_dim * 2) != cudaSuccess ||
            cudaMalloc((void**) &st.idx_block_pos, 4) != cudaSuccess ||
            cudaMalloc((void**) &st.step, (size_t) sk::kStepCount * 4) != cudaSuccess ||
            cudaMalloc((void**) &st.attention_status, 4) != cudaSuccess ||
            cudaMalloc((void**) &st.pos_dev, (size_t) g.n_head * 4) != cudaSuccess) {
            err = "CompositionHook: per-state staging failed"; free_stream(c); return false;
        }
        cudaMemset(st.idx_tail, 0, (size_t) (sh_.idx_block - 1) * sh_.idx_dim * 4);
        cudaMemset(st.idx_dead, 0, (size_t) sh_.idx_dim * 4);
        cudaMemset(st.idx_pooled, 0, (size_t) pooled_rows * sh_.idx_dim * 2);
        std::vector<int32_t> pt((size_t) granules, -1);
        cudaMemcpy(st.page_table, pt.data(), (size_t) granules * 4, cudaMemcpyHostToDevice);
        if (!host_pin((void**) &st.host_step, sk::qsa_step_bytes() + sizeof(int32_t), "host_step", err) ||
            !host_pin((void**) &st.host_pos, (size_t) g.n_head * 4, "host_pos", err)) { free_stream(c); return false; }
        st.host_step[sk::kStepCount] = 0;
        st.n_pages = granules;
        st.max_cells = cfg_.max_cells;
        st.idx_pooled_rows = pooled_rows;
        st.kv_mode = 0;
        st.cos_tab = rope_cos_;
        st.sin_tab = rope_sin_;
        st.owns_rope = false;
        st.map = sk::KvStreamMap{};
        st.host = sk::KvHostPools{};
        c.qsa.push_back(st);
        c.slot_tab.push_back(slot_tab);
        c.qsa_layers.push_back(qsa_layers[(size_t) qi]);
    }

    // PLE: the durable history lives in the state handle; the staging is per stream at fixed addresses.
    if (ple_table_.is_open()) {
        c.ple.table = &ple_table_;
        const sc::WeightTable& wt = model_->weights();
        const sc::WeightRef* wk = wt.find("blk.1.ple_key.weight");
        const sc::WeightRef* wv = wt.find("blk.1.ple_value.weight");
        const sc::WeightRef* wnk = wt.find("blk.1.ple_norm_key.weight");
        const sc::WeightRef* wnq = wt.find("blk.1.ple_norm_query.weight");
        const sc::WeightRef* wnc = wt.find("blk.1.ple_norm_conv.weight");
        const sc::WeightRef* wc = wt.find("blk.1.ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
            err = "CompositionHook: the pack has no blk.1.ple_* tensors but a PLE table was opened";
            free_stream(c); return false;
        }
        if (!wk->quantized()) c.ple.w.key_bf16 = (const uint16_t*) wk->data;
        else {
            c.ple.w.key_codes = (const uint8_t*) wk->data;
            c.ple.w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
            if (wk->native_data) {
                c.ple.w.key_native_data = wk->native_data;
                c.ple.w.key_native_type = wk->native_type;
                c.ple.w.key_native_q8_1 = wk->native_q8_1;
            }
        }
        c.ple.w.value_bf16 = (const uint16_t*) wv->data;
        c.ple.w.norm_key = (const float*) wnk->data;
        c.ple.w.norm_query = (const float*) wnq->data;
        c.ple.w.norm_conv = (const float*) wnc->data;
        c.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
        c.ple.hist = (float*) c.handle.ple_hist;
        if (!host_pin((void**) &c.ple_token_host, 4, "ple_token", err) ||
            !host_pin((void**) &c.ple_prev_host, 8, "ple_prev", err) ||
            !host_pin((void**) &c.ple_emb_host, (size_t) sk::NG_N_EMBD * 4, "ple_emb", err) ||
            cudaMalloc((void**) &c.ple_emb_dev, (size_t) sk::NG_N_EMBD * 4) != cudaSuccess ||
            cudaMalloc((void**) &c.ple_scratch, sc::ple_run_scratch_bytes()) != cudaSuccess) {
            free_stream(c); return false;
        }
        cudaMemset(c.ple.hist, 0, (size_t) sk::NG_HIST * sk::NG_HC_DIM * 4);
        c.ple.token = c.ple_token_host;
        c.ple.prev = c.ple_prev_host;
        c.ple.emb_dev = c.ple_emb_dev;
        c.ple.emb_host = c.ple_emb_host;
        c.ple.scratch = c.ple_scratch;
        c.ple.consts = ple_consts_;
    }

    // Parts staging: pinned host -> device, at fixed addresses (the graph/upload law).
    const size_t parts_floats = (size_t) topk_ * (size_t) g.n_embd;
    if (!host_pin((void**) &c.y_miss, parts_floats * 4, "y_miss", err) ||
        cudaMalloc((void**) &c.parts_dev, parts_floats * 4) != cudaSuccess ||
        cudaMalloc((void**) &c.logits, (size_t) g.n_vocab * 4) != cudaSuccess ||
        cudaMalloc((void**) &c.d_emb, (size_t) g.n_embd * 4) != cudaSuccess) {
        free_stream(c); return false;
    }
    auto [it, ok] = streams_.emplace(stream_id, c);
    if (!ok) { free_stream(it->second); err = "CompositionHook::bind_stream: emplace failed"; return false; }
    if (!update_pages(stream_id, pages, err)) { free_stream(it->second); streams_.erase(it); return false; }
    return true;
}

void CompositionHook::free_stream(StreamCtx& c) {
    for (auto& st : c.qsa) {
        if (st.page_table) cudaFree(st.page_table);
        if (st.idx_tail) cudaFree(st.idx_tail);
        if (st.idx_dead) cudaFree(st.idx_dead);
        if (st.idx_pooled) cudaFree(st.idx_pooled);
        if (st.idx_block_pos) cudaFree(st.idx_block_pos);
        if (st.step) cudaFree(st.step);
        if (st.attention_status) cudaFree(st.attention_status);
        if (st.pos_dev) cudaFree(st.pos_dev);
        if (st.host_step) cudaFreeHost(st.host_step);
        if (st.host_pos) cudaFreeHost(st.host_pos);
    }
    c.qsa.clear();
    for (int32_t* t : c.slot_tab) if (t) cudaFree(t);
    c.slot_tab.clear();
    sc::doorbell_free(c.db);
    if (c.arena) cudaFree(c.arena);
    if (c.gdn_state_f32 && cfg_.gdn_bf16) cudaFree(c.gdn_state_f32);   // fp32 mode: owned by the state pool
    c.gdn_state_f32 = nullptr;
    if (c.ple_token_host) cudaFreeHost(c.ple_token_host);
    if (c.ple_prev_host) cudaFreeHost(c.ple_prev_host);
    if (c.ple_emb_host) cudaFreeHost(c.ple_emb_host);
    if (c.ple_emb_dev) cudaFree(c.ple_emb_dev);
    if (c.ple_scratch) cudaFree(c.ple_scratch);
    if (c.y_miss) cudaFreeHost(c.y_miss);
    if (c.parts_dev) cudaFree(c.parts_dev);
    if (c.logits) cudaFree(c.logits);
    if (c.d_emb) cudaFree(c.d_emb);
    if (c.handle.stream_id >= 0 && states_) states_->release(c.handle);
    c.handle = StreamStatePool::Handle{};
}

void CompositionHook::unbind_stream(int64_t stream_id) {
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) return;
    free_stream(it->second);
    streams_.erase(it);
}

bool CompositionHook::update_pages(int64_t stream_id, const std::vector<PageId>& pages, std::string& err) {
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) { err = "update_pages: unknown stream"; return false; }
    StreamCtx& c = it->second;
    const int64_t n_logical = (int64_t) pages.size() / n_qsa_;
    if (n_logical > c.slot_slots) { err = "update_pages: the slot table overflowed"; return false; }
    const int64_t gpp = 64 / sh_.page_size;                    // granules per pool page (16)
    for (int64_t qi = 0; qi < n_qsa_; ++qi) {
        std::vector<int32_t> gt((size_t) c.qsa[(size_t) qi].n_pages, -1);
        std::vector<int32_t> st_tab((size_t) c.slot_slots, -1);
        for (int64_t i = 0; i < n_logical; ++i) {
            const PageId pg = pages[(size_t) i * (size_t) n_qsa_ + (size_t) qi];
            const int32_t slot = (int32_t) kv_->slot_local(pg);
            st_tab[(size_t) i] = slot;
            for (int64_t g = 0; g < gpp; ++g) gt[(size_t) i * (size_t) gpp + (size_t) g] = slot * (int32_t) gpp + (int32_t) g;
        }
        if (cudaMemcpyAsync(c.qsa[(size_t) qi].page_table, gt.data(), (size_t) c.qsa[(size_t) qi].n_pages * 4,
                            cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpyAsync(c.slot_tab[(size_t) qi], st_tab.data(), (size_t) c.slot_slots * 4,
                            cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "update_pages: a table upload failed"; return false;
        }
    }
    return true;
}

bool CompositionHook::begin_window(const std::vector<WindowRow>& rows, cudaStream_t s, std::string& err) {
    rows_ = rows;
    row_ctx_.clear();
    const sc::ModelGeometry& g = model_->geometry();
    for (const auto& r : rows) {
        auto it = streams_.find(r.stream_id);
        if (it == streams_.end()) { err = "begin_window: stream is not bound"; return false; }
        StreamCtx& c = it->second;
        row_ctx_.push_back(r.stream_id);
        if (r.pos != c.pos_next) {
            err = "begin_window: stream " + std::to_string(r.stream_id) + " is at cell " +
                  std::to_string(c.pos_next) + ", the window asked for " + std::to_string(r.pos);
            return false;
        }
        // The PLE token window advances before the stage: prev = the two tokens behind this one.
        if (c.ple.ready()) {
            c.ple_prev_host[0] = c.ple_prev[0];
            c.ple_prev_host[1] = c.ple_prev[1];
            *c.ple_token_host = (int32_t) r.token;
            if (!sc::ple_stage_token(c.ple, (void*) s, err)) { err = "begin_window PLE: " + err; return false; }
            c.ple_prev[0] = c.ple_prev[1];
            c.ple_prev[1] = (int32_t) r.token;
        }
        if (!sc::embed_row(model_->weights(), g, r.token, c.d_emb, (void*) s, err)) {
            err = "begin_window embed: " + err; return false;
        }
        for (int64_t h = 0; h < g.hc; ++h)
            if (cudaMemcpyAsync(c.bb.R + (size_t) h * g.n_embd, c.d_emb, (size_t) g.n_embd * 4,
                                cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                err = "begin_window: the residual broadcast failed"; return false;
            }
        // Step records and rope positions, in the pinned staging the captured uploads read.
        for (auto& st : c.qsa) {
            sk::qsa_step_fill(st.host_step, r.pos, sh_);
            st.host_step[sk::kStepCount] = 0;
            for (int64_t h = 0; h < g.n_head; ++h) st.host_pos[h] = (int32_t) r.pos;
        }
        sc::doorbell_reset(c.db);
        c.pos_next = r.pos + 1;
    }
    return true;
}

bool CompositionHook::gather_indexer(StreamCtx& c, int64_t qsa_i, int64_t pos, cudaStream_t s) {
    const int64_t n_bid = pos / sh_.idx_block;          // sealed blocks behind this token
    if (n_bid <= 0) return true;
    const int64_t rows_per_page = sh_.page_size / sh_.idx_block;
    const int32_t* pt = c.slot_tab[(size_t) qsa_i];     // slot-granular (one entry per 64-cell pool page)
    const uint16_t* arena = (const uint16_t*) kv_->arena_base((int) qsa_i, kCompIdx);
    uint16_t* dense = (uint16_t*) c.qsa[(size_t) qsa_i].idx_pooled;
    return v2k::idx_gather_f16(arena, pt, dense, (int) n_bid, (int) sh_.idx_dim, (int) rows_per_page, s);
}

bool CompositionHook::scatter_indexer(StreamCtx& c, int64_t qsa_i, int64_t pos, cudaStream_t s) {
    if ((pos + 1) % sh_.idx_block != 0) return true;    // no block sealed on this token
    const int64_t b = (pos + 1) / sh_.idx_block - 1;    // the row indexer_key_append just wrote
    const int64_t rows_per_page = sh_.page_size / sh_.idx_block;
    const uint16_t* dense = (const uint16_t*) c.qsa[(size_t) qsa_i].idx_pooled;
    uint16_t* arena = (uint16_t*) kv_->arena_base((int) qsa_i, kCompIdx);
    const int32_t* pt = c.slot_tab[(size_t) qsa_i];
    return v2k::idx_scatter_f16(dense, arena, pt, (int) b, (int) sh_.idx_dim, (int) rows_per_page, s);
}

bool CompositionHook::gdn_state_in(StreamCtx& c, int64_t gdn_i, cudaStream_t s) {
    if (!cfg_.gdn_bf16) return true;
    const StreamStateBytes sb = StreamStateBytes::for_model(model_->geometry(), true);
    return v2k::cvt_bf16_to_f32(c.gdn_state_bf16 + (size_t) gdn_i * (size_t) sb.state_floats_per_layer * 2,
                                c.gdn_state_f32 + (size_t) gdn_i * sb.state_floats_per_layer,
                                (size_t) sb.state_floats_per_layer, s);
}

bool CompositionHook::gdn_state_out(StreamCtx& c, int64_t gdn_i, cudaStream_t s) {
    if (!cfg_.gdn_bf16) return true;
    const StreamStateBytes sb = StreamStateBytes::for_model(model_->geometry(), true);
    return v2k::cvt_f32_to_bf16(c.gdn_state_f32 + (size_t) gdn_i * sb.state_floats_per_layer,
                                c.gdn_state_bf16 + (size_t) gdn_i * (size_t) sb.state_floats_per_layer * 2,
                                (size_t) sb.state_floats_per_layer, s);
}

void CompositionHook::execute(int layer, const StreamDeviceTable& table, cudaStream_t s) {
    (void) table;
    if (failed_) return;
    const sc::ModelGeometry& g = model_->geometry();
    const bool qsa = sc::is_qsa_layer(g, layer);
    int64_t qsa_i = -1, gdn_i = -1;
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < layer; ++l)
            if (sc::is_qsa_layer(g, l)) ++qi; else ++gi;
        qsa_i = qsa ? qi : -1;
        gdn_i = qsa ? -1 : gi;
    }
    for (size_t r = 0; r < rows_.size(); ++r) {
        StreamCtx& c = streams_.at(rows_[r].stream_id);
        std::string lerr;
        if (qsa) {
            if (!gather_indexer(c, qsa_i, rows_[r].pos, s)) { failed_ = true; err_ = "gather_indexer failed"; return; }
        } else {
            // point the GDN buffers at this layer's fp32 state slice (scratch in bf16 mode, the durable
            // block itself in fp32 mode), and bring the durable state in when it is bf16.
            const StreamStateBytes sb = StreamStateBytes::for_model(g, cfg_.gdn_bf16);
            c.gb.state = c.gdn_state_f32 + (size_t) gdn_i * sb.state_floats_per_layer;
            c.gb.conv_state = (float*) c.handle.gdn_conv + (size_t) gdn_i * sb.conv_floats_per_layer;
            if (!gdn_state_in(c, gdn_i, s)) { failed_ = true; err_ = "gdn_state_in failed"; return; }
        }
        sc::QsaState& st = qsa ? c.qsa[(size_t) qsa_i] : c.qsa[0];
        if (layer == 0) {   // diagnostic: the guard inputs of gdn_layer at execute time
            auto* wq = model_->weights().find("blk.0.attn_qkv.weight");
            auto* wg = model_->weights().find("blk.0.attn_gate.weight");
            std::fprintf(stderr, "exec-diag qkv native=%p codes=%llu | gate native=%p codes=%llu\n",
                         wq ? wq->native_data : nullptr, wq ? (unsigned long long) wq->codes_bytes : 0ull,
                         wg ? wg->native_data : nullptr, wg ? (unsigned long long) wg->codes_bytes : 0ull);
        }
        if (!sc::block_layer_pre(model_->weights(), g, layer, rows_[r].pos, 0, c.gb, st, c.qb, c.mb, 1, c.bb,
                                 (void*) s, lerr, &c.db, c.ple.ready() ? &c.ple : nullptr, 0, 0)) {
            failed_ = true; err_ = "execute layer " + std::to_string(layer) + ": " + lerr;
            ++st_.gpu_errors;
            return;
        }
        if (!qsa && !gdn_state_out(c, gdn_i, s)) { failed_ = true; err_ = "gdn_state_out failed"; return; }
    }
}

void CompositionHook::fetch(int layer, const StreamDeviceTable& table, cudaStream_t s) {
    (void) table;
    if (failed_) return;
    const sc::ModelGeometry& g = model_->geometry();
    const bool qsa = sc::is_qsa_layer(g, layer);
    int64_t qsa_i = -1;
    if (qsa) { int64_t qi = 0; for (int64_t l = 0; l < layer; ++l) if (sc::is_qsa_layer(g, l)) ++qi; qsa_i = qi; }

    for (size_t r = 0; r < rows_.size(); ++r) {
        StreamCtx& c = streams_.at(rows_[r].stream_id);
        // Wait for the router's publish: a CPU wait on pinned memory, never a GPU node.
        volatile uint32_t* seq = c.db.h_seq;
        const uint32_t want = (uint32_t) (layer + 1);
        auto t0 = std::chrono::steady_clock::now();
        while (*seq < want) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(30)) {
                failed_ = true; err_ = "fetch layer " + std::to_string(layer) + ": the router never rang";
                return;
            }
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        const auto tp0 = std::chrono::steady_clock::now();
        disp_.layers = layer;
        strata::core::expert_pool_dispatch(&disp_, c.db.h_x_f, c.db.h_ids, c.db.h_weights, g.n_embd, 1, c.y_miss);
        st_.ms_pool += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        ++st_.pool_calls;
        st_.routed_entries += topk_;
        std::atomic_thread_fence(std::memory_order_seq_cst);

        // The parts ride to the device with the same mapped-copy kernel the shipped graph captures, then the
        // block tail runs on the side stream and rejoins by the executor's event.
        float* y_dev = nullptr;
        if (cudaHostGetDevicePointer((void**) &y_dev, c.y_miss, 0) != cudaSuccess || !y_dev) {
            failed_ = true; err_ = "fetch: the parts staging is not pinned"; return;
        }
        sk::copy_from_mapped(c.parts_dev, y_dev, (int64_t) topk_ * g.n_embd, (void*) s);
        std::string lerr;
        if (!sc::block_layer_post(model_->weights(), g, layer, 1, c.mb, c.bb, c.parts_dev, (void*) s, lerr)) {
            failed_ = true; err_ = "fetch layer " + std::to_string(layer) + ": " + lerr; return;
        }
        if (qsa && !scatter_indexer(c, qsa_i, rows_[r].pos, s)) { failed_ = true; err_ = "scatter_indexer failed"; return; }
    }
}

bool CompositionHook::finish_window(const std::vector<WindowRow>& rows, cudaStream_t s, std::string& err) {
    const sc::ModelGeometry& g = model_->geometry();
    for (const auto& r : rows) {
        StreamCtx& c = streams_.at(r.stream_id);
        if (!sc::lm_head_mix(model_->weights(), g, c.bb, (void*) s, err)) {
            err = "finish_window lm_head_mix: " + err; return false;
        }
        if (!model_->head().run(c.bb.mixed, c.logits, (void*) s, err)) { err = "finish_window head: " + err; return false; }
    }
    return true;
}

const float* CompositionHook::logits_dev(int64_t stream_id) const {
    auto it = streams_.find(stream_id);
    return it == streams_.end() ? nullptr : it->second.logits;
}

}  // namespace hydragen
