# HydraGen v0.4.0 M18 — Tap Flight Recorder, Zero-Recapture Hot-Reload & Drafter Micro-Trainer (Phase 1)

**Status:** Phase 1 complete (NO-BUILD code, unit suite, and offline contract suite). GPU build, unit execution, and live benchmarks are `PENDING — Phase 2`.

**Target models:** `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B` (DF2P v1 drafter packs).

**Version invariant:** `HYDRAGEN_VERSION == "0.3.6"` (untouched).

---

## 1. 19-File Topology (vs `ea0ca7c4`)

| Area | Files |
|---|---|
| Build & CMake | `engine/CMakeLists.txt`, `engine/cmake/hydragen_v2.cmake` |
| M18-A (Tap Recorder & Env) | `engine/include/hydragen/hg_env.hpp`, `engine/include/hydragen/tap_recorder.hpp`, `engine/src/hydragen/tap_recorder.cpp` |
| M18-B (Hot-Reload, Trainer & CLI) | `engine/include/hydragen/drafter_adapter.hpp`, `engine/include/hydragen/dflash2_drafter.hpp`, `engine/include/hydragen/dflash2_adapter.hpp`, `engine/include/hydragen/hybrid_drafter_adapter.hpp`, `engine/include/hydragen/drafter_trainer.hpp`, `engine/src/hydragen/dflash2_drafter.cpp`, `engine/src/hydragen/dflash2_adapter.cpp`, `engine/src/hydragen/hybrid_drafter_adapter.cpp`, `engine/src/hydragen/drafter_trainer.cu`, `engine/src/hydragen/hydragen_train_drafter.cpp` |
| M18-C (Serve Plumbing) | `engine/src/hydragen/hydragen_serve.cpp` |
| Wave 2 Verification & Report | `engine/src/hydragen/hydragen_v2_core_test.cpp`, `engine/serve/test_v040_m18_tap_and_trainer.py`, `docs/reports/report-m18-tap-recorder-and-trainer.md` |

All four public headers (`hg_env.hpp`, `tap_recorder.hpp`, `drafter_adapter.hpp`, `drafter_trainer.hpp`) remain 100% CUDA-header-free. `hydragen_train_drafter` links `hydragen_v2_core` (which compiles `drafter_trainer.cu` and `tap_recorder.cpp`) without duplicating `drafter_trainer.cu` in `add_executable(...)`, and attaches `strata_utf8_manifest(hydragen_train_drafter)`.

---

## 2. M18-A — `HGTD` v1 Async Tap Flight Recorder

- **Header (`kHgtdHeaderBytes = 64`, little-endian):**
  - `[0..4)` magic `HGTD` (`kHgtdMagic`)
  - `[4..8)` `version = 1`
  - `[8..12)` `n_taps` (1..8)
  - `[12..16)` `n_embd`
  - `[16..48)` `tap_layers[8]` (`int32_t`, unused entries `-1`)
  - `[48..56)` `n_records` (`uint64_t`, patched on shard close; `0` triggers EOF-bounded recovery on load)
  - `[56..60)` `vocab_size`
  - `[60..64)` `flags`
- **Record (`hgtd_record_bytes(n_taps, n_embd) = 28 + 4 * n_taps + n_taps * n_embd`):**
  - `stream_uid` (u64), `pos` (i32), `token_id` (i32), `next_token_id` (i32), `greedy_teacher_id` (i32), `is_assistant` (u8), 3 pad bytes, per-tap `scales[n_taps]` (`f32`), per-tap INT8 `q_taps[n_taps * n_embd]`.
- **Crash/truncation recovery:** `load_hgtd_file` computes `avail = (fsize - 64) / record_bytes` and reads `min(n_records, avail)` when `n_records > 0`, or `avail` when `n_records == 0`, recovering every complete record cleanly even with trailing partial bytes.
- **Rotation & budget eviction:** `TapFlightRecorder` rotates `tap-XXXXXX.hgtd` shards at `max(64 KiB, shard_bytes)` and evicts oldest shards to stay under `max(1 MiB, budget_bytes)`.
- **Env helpers (`hg_env.hpp`):** `hg_tap_capture_dir()`, `hg_tap_capture_budget_bytes()` (default 512 MiB, clamped `[8 MiB, 64 GiB]`), `hg_tap_capture_shard_bytes()` (default 32 MiB, clamped `[1 MiB, 1024 MiB]`), `hg_tap_capture_stride(active_c)` (`1` for `C <= 3`, `max(2, active_c / 2)` otherwise, or explicit override), and `hg_watch_draft_model_on()` (default `false`).

---

## 3. M18-B — Zero-Recapture `reload_weights`, CUDA Micro-Trainer & CLI

- **In-place hot-reload (`reload_weights`):** Implemented across `DrafterAdapter`, `Dflash2Drafter`, `Dflash2Adapter`, and `HybridDrafterAdapter`. Validates DF2P v1 header, exact geometry, tensor table descriptors, and file size before mutating device state. Drains `cs_`/`cs2_`, re-tiles `q8_0`/`q4_0` weights (keeping `_codebook` raw) directly into `blob_`, bumps every ring's `epoch` and clears `have_ctx`/`toks`, and increments `reloads`. Performs **0 B** persistent VRAM change and **0** `cudaGraphInstantiate` recaptures.
- **Causal alignment & step-0 parity:** Training windows align strictly causally (`row d -> position s + d`), supervised by `greedy_teacher_id` at `s + d - 1`. The trainer computes `attn_in = idx.NH * idx.HD` for `self_attn.o_proj`, verifies step-0 parity against `Dflash2Drafter::extract_last_layer_features` (`step0_parity_max_abs < 1e-4`), and keeps peak VRAM budget `< 1.5 GiB` with `0 B` expert-arena allocation.
- **Atomic pack merger (`df2_merge_pack_deltas`):** Merges low-rank adapters into `layers.{L-1}.mlp.down_proj.weight` (`q8_0`/`q4_0`) and `layers.{L-1}.self_attn.o_proj.weight` (`q4_0`/`q8_0`) plus `delta_gamma` into `norm.weight` (`f32`), preserving identical DF2P geometry, tensor table, offsets, and untouched tensor bytes via temp-file write and atomic rename.
- **`hydragen_train_drafter` CLI:** Flags `--base-drafter`, `--taps`, `--out`, `[--gguf|--ple-gguf|--pack]`, `[--steps]`, `[--lr]`, `[--weight-decay]`, `[--rank]`, `[--max-vocab-sub]`, `[--val-frac]`, `[--seed]`, `[--device]`. Emits single-line JSON with `status`, `steps`, `n_records`, `train_windows`, `val_windows`, `vocab_sub`, `step0_parity_max_abs`, `train_loss_{init,final}`, `val_loss_{init,final}`, `val_top1_{init,final}`, `peak_vram_mib`, and `elapsed_ms`.

---

## 4. M18-C — `hydragen_serve.cpp` Plumbing (Default OFF)

- CLI flags: `--record-draft-taps <dir>`, `--tap-capture-budget <mib>`, `--tap-capture-shard <mib>`, `--tap-capture-stride <n|auto>`, `--watch-draft-model`.
- Control command: `RELOAD_DRAFTER [path]` dispatches to `perform_drafter_reload(...)`.
- Hook points: `record_verified_window_taps(...)` captures verified rows with exact `token_id`, short-prompt handling, and ping-pong support; `poll_watch_draft_model(...)` watches the active draft pack path when armed.
- **Default-OFF invariance:** When `--record-draft-taps` / `HG_TAP_CAPTURE` and `--watch-draft-model` / `HG_WATCH_DRAFT_MODEL` are unset, zero recorder threads spawn, zero shards are opened, and zero file polling occurs.

---

## 5. Verification Matrix (Phase 2 Placeholders)

### Stage 2.1 — Build & Unit Verification (`PENDING`)

| Gate | Requirement | Status |
|---|---|---|
| Build (`hydragen_v2_core_test`, `hydragen_serve`, `hydragen_train_drafter`) | Clean CMake/Ninja/CUDA compile, zero warnings in M18 TUs | `PENDING — Phase 2` |
| `hydragen_v2_core_test --unit` `[m18 tap_recorder_and_trainer]` | Parts (a)-(d): env helpers, HGTD round-trip/truncation/eviction, Q8_0/Q4_0/merge, GPU `reload_weights` 0 B VRAM / 0 recaptures | `PENDING — Phase 2` |
| `hydragen_train_drafter` smoke | `step0_parity_max_abs < 1e-4`, `peak_vram_mib < 1536`, `val_loss_final <= val_loss_init` | `PENDING — Phase 2` |

### Stage 2.2 — Live End-to-End Legs on `Qwen3.8-Flash-Next` (`PENDING`)

| Leg | Description | Status |
|---|---|---|
| **Leg A** | Default-OFF invariance vs `ea0ca7c4` baseline (`0 B` VRAM delta, `0` tap files, identical throughput) | `PENDING — Phase 2` |
| **Leg B** | Capture -> `hydragen_train_drafter` -> `RELOAD_DRAFTER` hot-reload (0 graph recaptures, 0 B VRAM delta, acceptance gain on domain prompts) | `PENDING — Phase 2` |
| **Leg C** | Concurrency crossover matrix (`C = 1, 2, 3, 4, 8`) with `HG_TAP_CAPTURE_STRIDE=auto` on `Qwen3.8-Flash-Next` | `PENDING — Phase 2` |

| Concurrency (`C`) | Stride (`auto`) | Baseline tok/s | Capture tok/s | Dropped Rows | Status |
|---:|---:|---:|---:|---:|---|
| 1 | 1 | `PENDING` | `PENDING` | `PENDING` | `PENDING — Phase 2` |
| 2 | 1 | `PENDING` | `PENDING` | `PENDING` | `PENDING — Phase 2` |
| 3 | 1 | `PENDING` | `PENDING` | `PENDING` | `PENDING — Phase 2` |
| 4 | 2 | `PENDING` | `PENDING` | `PENDING` | `PENDING — Phase 2` |
| 8 | 4 | `PENDING` | `PENDING` | `PENDING` | `PENDING — Phase 2` |
