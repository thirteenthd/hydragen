#pragma once
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope_scaling.hpp"

namespace strata::kernels {

// Configure before session construction/capture. Disabled independently of the
// native QSA norm/gate switch; existing captures retain their selected kernels.
void native_qsa_indexer_set_enabled(bool enabled);
bool native_qsa_indexer_enabled();

// Pinned F16 raw-key cache / F32 pooling / weighted RMSNorm / text IMRoPE.
// Fixed single-sequence geometry: idx_dim=128, idx_block=4, n_rot=64.
// Uses the existing buffers: tail[3,128] stores half-rounded raw values expanded
// to F32; dead[128] is the repeated-cell0 spare key; pooled[max_cells/4+1,128]
// contains completed blocks followed by the spare; block_pos[1] changes only on
// completion and records that block's first absolute position.
//
// relative_pos_device is a cell index, advancing 0..max_cells-1 (use kStepPos,
// not the absolute RoPE position vector). The sequence is text,
// contiguous, with nonnegative pos_base divisible by four. Clear state before
// starting a new sequence. Completed block b rotates at pos_base+4*b; the spare
// always rotates at zero, including nonzero sequence bases, as in the oracle.
// Under rope scaling (rope_scaling.hpp) the zero angle keeps the spare's
// rotation an identity; YaRN's mscale rides in through cos(0) on both the pooled
// keys and the indexer queries, so selection is unchanged.
//
// Explicit nonnull stream; no allocation or synchronization. All spans must be
// aligned and disjoint, remain valid through replay, and contain finite values;
// raw values must round to finite F16 and epsilon must be finite and positive.
// max_cells is a positive fixed capacity; pos_base+max_cells must fit int32.
// Out-of-range device positions are ignored defensively, not host-validated.
// This adapter does not alter score accumulation, top-k, or finite 1e9 tail bias.
// perf-review C-2: the appends of cells [p0, p0 + n) at once, leaving the buffers exactly as n calls of the
// single append in order would (the prompt path appends a chunk before any query reads the state). raw [n, 128].
// Host-side positions (not for a captured graph).
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream);
// v0.3.5 Lane 1b (V1c): the batch append with the M-RoPE chunk table (mrope.hpp: DEVICE int32 [cells][3]) as an
// argument instead of a read of the process-global slot mrope_table(); null is the shipped pure-text law.  Same
// separate-overload rule as rope_pos_dev above - the shipped eleven-parameter symbol stays declared and defined as a
// thin forwarder of the slot's value, so the core prefill lines, the migrated SYCL copy and the Metal stubs are
// untouched, while the bulk pass names its own chunk table per call.
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream, const int32_t* mrope_tab);

// v0.3.5 V1.1: rope_pos_dev (null = the shipped law, and the pure-text path never reads it) is a DEVICE int32
// vector holding the RoPE position of every row relative_pos_device names as a CELL index, laid out at
// relative_pos_device's own stride.  With it non-null the completed block's rotary base is taken from the row's
// own position, eff_pos_base = pos_base + (rope_pos_dev[row] - pos), so a stream whose rotary positions are
// shifted by interleaved M-RoPE (an image behind it) rotates its pooled keys at cell + mrope_delta while the cell
// indices, the range checks and the pos_base % idx_block law stay the KV cells.  With it null the kernel runs the
// expression it ran in 0.3.4, byte for byte.  The buffer is caller-owned and must stay valid through replay.
//
// v0.3.5 scope ruling (SYCL/Metal link safety): the rope_pos_dev form is a SEPARATE overload, not a defaulted
// trailing parameter.  A default would make every shipped 10/12-argument call site - the core decode/verify/
// prefill lines and the migrated copies (native_qsa_indexer.dp.cpp, the generated Metal stubs) that define ONLY
// the shipped arity - reference the 11/13-parameter symbol those backends never define.  Both arities are
// therefore declared explicitly: the old one keeps the exact 0.3.4 signature, and the CUDA .cu defines it as a
// thin forwarder that passes null - the same kernel expression 0.3.4 ran.
void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device,
                               int32_t pos_base, const float* gamma, float epsilon,
                               const QsaIndexerBuffers& buffers, const QsaShapes& shapes,
                               int64_t max_cells, const RopeScaling& scaling, void* stream);
void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device,
                               int32_t pos_base, const float* gamma, float epsilon,
                               const QsaIndexerBuffers& buffers, const QsaShapes& shapes,
                               int64_t max_cells, const RopeScaling& scaling, void* stream,
                               const int32_t* rope_pos_dev);
// v0.3.5 Lane 1b (V1c): the same call with the M-RoPE chunk table (mrope.hpp: DEVICE int32 [cells][3]) named as an
// argument instead of read from the process-global slot mrope_table(); null is the shipped pure-text law.  Same
// separate-overload rule as rope_pos_dev above, and for the same reason: the shipped 10/11-parameter symbols stay
// declared and defined as thin forwarders of the slot, so the core decode/verify lines, the migrated SYCL copy and
// the generated Metal stubs link unchanged, while the hydragen_v2 decode/commit appends name their own table.
void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device,
                               int32_t pos_base, const float* gamma, float epsilon,
                               const QsaIndexerBuffers& buffers, const QsaShapes& shapes,
                               int64_t max_cells, const RopeScaling& scaling, void* stream,
                               const int32_t* rope_pos_dev, const int32_t* mrope_tab);

void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device,
                                     int pos_stride, int n_steps, int32_t pos_base,
                                     const float* gamma, float epsilon,
                                     const QsaIndexerBuffers& buffers, const QsaShapes& shapes,
                                     int64_t max_cells, const RopeScaling& scaling, void* stream);
void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device,
                                     int pos_stride, int n_steps, int32_t pos_base,
                                     const float* gamma, float epsilon,
                                     const QsaIndexerBuffers& buffers, const QsaShapes& shapes,
                                     int64_t max_cells, const RopeScaling& scaling, void* stream,
                                     const int32_t* rope_pos_dev);
// v0.3.5 Lane 1b (V1c): the window append with the M-RoPE chunk table as an argument rather than a read of the
// process-global slot mrope_table(); null is the shipped pure-text law, and both shipped arities above stay distinct
// symbols defined as thin forwarders of the slot (see the scope ruling on native_qsa_indexer_append).
void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device,
                                     int pos_stride, int n_steps, int32_t pos_base,
                                     const float* gamma, float epsilon,
                                     const QsaIndexerBuffers& buffers, const QsaShapes& shapes,
                                     int64_t max_cells, const RopeScaling& scaling, void* stream,
                                     const int32_t* rope_pos_dev, const int32_t* mrope_tab);

// engine-latency: the commit's append of the same window rows into several QSA layers in one launch.  Layer i reads
// raw0 + i * raw_stride and its own gamma/buffers; with tail_src[i] set its tail is first restored from there (the
// commit's snapshot, mapped memory), as copy_from_mapped did before the per-layer append.  Bitwise the per-layer calls.
struct QsaIndexerLayers {
    static constexpr int kMax = 16;
    const float* gamma[kMax] = {};
    const float* tail_src[kMax] = {};
    float* tail[kMax] = {};
    float* dead[kMax] = {};
    float* pooled[kMax] = {};
    int32_t* block_pos[kMax] = {};
};
void native_qsa_indexer_append_steps_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                                            int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                                            const QsaIndexerLayers& layers, int n_layers, const QsaShapes& shapes,
                                            int64_t max_cells, const RopeScaling& scaling, void* stream);
// v0.3.5 Lane 1b (V1c): the layered commit append with the M-RoPE chunk table as an argument rather than a read of
// the process-global slot mrope_table(); null is the shipped pure-text law.  The twelve-parameter symbol above stays
// declared and defined as a thin forwarder of the slot, so the core verify commit line and the generated Metal stub
// keep the symbol they reference.
void native_qsa_indexer_append_steps_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                                            int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                                            const QsaIndexerLayers& layers, int n_layers, const QsaShapes& shapes,
                                            int64_t max_cells, const RopeScaling& scaling, void* stream,
                                            const int32_t* mrope_tab);

} // namespace strata::kernels
