# HydraGen v0.4.0 M18 - Tap Flight Recorder, Zero-Recapture Hot-Reload & Drafter Micro-Trainer (Certified)

**Status:** Phase 2b CERTIFIED on dual-platform GPUs at code tip `0b5235c901e8cdc7ac2bcba6e15d605d533638c8` (`19`-file fence, `0` code bytes modified after certification). M19 automatic scheduler consumption of the Leg C crossover calibration table remains `PENDING` for Stage 7.

**Target models:** `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B` (DF2P v1 drafter packs).

**Version invariant:** `HYDRAGEN_VERSION == "0.3.6"` (untouched; zero git tags cut).

---

## 1. 19-File Topology (vs `ea0ca7c4`)

| Area | Files |
|---|---|
| Build & CMake | `engine/CMakeLists.txt`, `engine/cmake/hydragen_v2.cmake` |
| M18-A (Tap Recorder & Env) | `engine/include/hydragen/hg_env.hpp`, `engine/include/hydragen/tap_recorder.hpp`, `engine/src/hydragen/tap_recorder.cpp` |
| M18-B (Hot-Reload, Trainer & CLI) | `engine/include/hydragen/drafter_adapter.hpp`, `engine/include/hydragen/dflash2_drafter.hpp`, `engine/include/hydragen/dflash2_adapter.hpp`, `engine/include/hydragen/hybrid_drafter_adapter.hpp`, `engine/include/hydragen/drafter_trainer.hpp`, `engine/src/hydragen/dflash2_drafter.cpp`, `engine/src/hydragen/dflash2_adapter.cpp`, `engine/src/hydragen/hybrid_drafter_adapter.cpp`, `engine/src/hydragen/drafter_trainer.cu`, `engine/src/hydragen/hydragen_train_drafter.cpp` |
| M18-C (Serve Plumbing) | `engine/src/hydragen/hydragen_serve.cpp` |
| Wave 2 Verification & Report | `engine/src/hydragen/hydragen_v2_core_test.cpp`, `engine/serve/test_v040_m18_tap_and_trainer.py`, `docs/reports/report-m18-tap-recorder-and-trainer.md` |

All four public headers (`hg_env.hpp`, `tap_recorder.hpp`, `drafter_adapter.hpp`, `drafter_trainer.hpp`) remain 100% CUDA-header-free. `hydragen_train_drafter` links `hydragen_v2_core` (which compiles `drafter_trainer.cu` and `tap_recorder.cpp` once) and attaches `strata_utf8_manifest(hydragen_train_drafter)`.

---

## 2. M18-A - `HGTD` v1 Async Tap Flight Recorder

- **Header (`kHgtdHeaderBytes = 64`, little-endian):** magic `HGTD` (`kHgtdMagic`), `version = 1`, `n_taps` (`1..8`), `n_embd`, `tap_layers[8]` (`int32_t`, unused `-1`), `n_records` (`uint64_t`, patched on shard close; `0` triggers EOF-bounded recovery on load), `vocab_size`, `flags`.
- **Record (`hgtd_record_bytes(n_taps, n_embd) = 28 + 4 * n_taps + n_taps * n_embd`):** `stream_uid` (u64), `pos` (i32), `token_id` (i32), `next_token_id` (i32), `greedy_teacher_id` (i32), `is_assistant` (u8), 3 pad bytes, per-tap `scales[n_taps]` (`f32`), per-tap INT8 `q_taps[n_taps * n_embd]`.
- **Crash/truncation recovery:** `load_hgtd_file` computes `avail = (fsize - 64) / record_bytes` and recovers every complete record cleanly even with trailing partial bytes.
- **Rotation & budget eviction:** `TapFlightRecorder` rotates `tap-XXXXXX.hgtd` shards at `max(64 KiB, shard_bytes)` and evicts oldest shards to stay under `max(1 MiB, budget_bytes)`.
- **Env helpers (`hg_env.hpp`):** `hg_tap_capture_dir()`, `hg_tap_capture_budget_bytes()` (default 512 MiB, clamped `[8 MiB, 64 GiB]`), `hg_tap_capture_shard_bytes()` (default 32 MiB, clamped `[1 MiB, 1024 MiB]`), `hg_tap_capture_stride(active_c)` (`1` for `C <= 3`, `max(2, active_c / 2)` otherwise, or explicit override), and `hg_watch_draft_model_on()` (default `false`).

---

## 3. M18-B - Zero-Recapture, Zero-`cudaMalloc` `reload_weights`, CUDA Micro-Trainer & CLI

- **In-place hot-reload (`reload_weights`):** Implemented across `DrafterAdapter`, `Dflash2Drafter`, `Dflash2Adapter`, and `HybridDrafterAdapter`. Validates DF2P v1 header, exact geometry, tensor table descriptors, and file size before mutating device state. Drains `cs_`/`cs2_`, reuses `kring_[0]` as a double-buffered device staging slot (`slot_cap = min(kring0_bytes / 2, 2 MiB)`, **0 B GPU `cudaMalloc`**) paired with double-buffered pinned host bounce buffers (`cudaHostAlloc` + RAII stream sync + pageable fallback) and 8-row-group chunked `df2_q8_tile` / `df2_q4_tile` uploads (keeping `_codebook` raw), bumps every ring's `epoch` and clears `have_ctx`/`toks`, and increments `reloads`. Performs **0 B** persistent and transient GPU allocation and **0** `cudaGraphInstantiate` recaptures.
- **Causal alignment & step-0 parity:** Training windows align strictly causally (`row d -> position s + d`), supervised by `greedy_teacher_id` at `s + d - 1`. The trainer computes `attn_in = idx.NH * idx.HD` for `self_attn.o_proj`, verifies step-0 parity against `Dflash2Drafter::extract_last_layer_features` (`step0_parity_max_abs < 1e-4`), and keeps peak VRAM `< 1.5 GiB` with `0 B` expert-arena allocation.
- **Atomic pack merger (`df2_merge_pack_deltas`):** Merges low-rank adapters into `layers.{L-1}.mlp.down_proj.weight` (`q8_0`/`q4_0`) and `layers.{L-1}.self_attn.o_proj.weight` (`q4_0`/`q8_0`) plus `delta_gamma` into `norm.weight` (`f32`), preserving identical DF2P geometry, tensor table, offsets, and untouched tensor bytes via temp-file write and atomic rename.
- **`hydragen_train_drafter` CLI:** Flags `--base-drafter`, `--taps`, `--out`, `[--gguf|--ple-gguf|--pack]`, `[--steps]`, `[--lr]`, `[--weight-decay]`, `[--rank]`, `[--max-vocab-sub]`, `[--val-frac]`, `[--seed]`, `[--device]`. Deduplicates `--ple-gguf` against `gguf_split_paths(--gguf)` via `weakly_canonical`/`lexically_normal`. Emits single-line JSON with `status`, `steps`, `n_records`, `train_windows`, `val_windows`, `vocab_sub`, `step0_parity_max_abs`, `train_loss_{init,final}`, `val_loss_{init,final}`, `val_top1_{init,final}`, `peak_vram_mib`, and `elapsed_ms`.

---

## 4. M18-C - `hydragen_serve.cpp` Plumbing (Default OFF)

- CLI flags: `--record-draft-taps <dir>`, `--tap-capture-budget <mib>`, `--tap-capture-shard <mib>`, `--tap-capture-stride <n|auto>`, `--watch-draft-model`.
- Control command: `RELOAD_DRAFTER [path]` dispatches to `perform_drafter_reload(...)`.
- Hook points: `record_verified_window_taps(...)` captures verified rows with exact `token_id`, short-prompt handling, and ping-pong support; `poll_watch_draft_model(...)` watches the active draft pack path when armed.
- **Default-OFF invariance:** When `--record-draft-taps` / `HG_TAP_CAPTURE` and `--watch-draft-model` / `HG_WATCH_DRAFT_MODEL` are unset, zero recorder threads spawn, zero shards are opened, zero file polling occurs, and zero M18 stderr lines are emitted.

---

## 5. Certified Verification Matrix (Code Tip `0b5235c901e8cdc7ac2bcba6e15d605d533638c8`)

### Stage 2.1 - Dual-Platform Build, Unit & Parity Gates (`PASS`)

| Platform / Gate | Certified Artifact / Result | Status |
|---|---|---|
| Windows x64 `W1-Rel` (`T=16`, `sm_86`, Release) | `hydragen_serve.exe` (`50,105,856 B`, md5 `ed01941f19e9309641e1f9e368900680`), `hydragen_v2_core_test.exe` (`51,611,648 B`, md5 `9a172b7cc240729f601bce51c1724d99`), `hydragen_train_drafter.exe` (`19,725,312 B`, md5 `2693ee0476cc04cefd91fb757305bc12`, `--help` `RC=0`) | `PASS` |
| Windows `--unit` (`[m18 tap_recorder_and_trainer]`) | Parts (a)-(d) including byte-exact `copy_tensor_bytes_to_host` reload parity on `down_proj` (`q8_0`), `o_proj` (`q4_0`), `fc.weight`, and `predecessor_codebook`: `== unit: PASS (0 failures) ==` | `PASS` |
| Linux x64 `Release` (`T=16`, `sm_86`) | `hydragen_serve` (`59,383,736 B`, md5 `ac26cc95ab23001c102e6318e275c467`), `hydragen_v2_core_test` (`62,035,496 B`, md5 `5df9335b81ef83bc93aba2c389428690`), `hydragen_train_drafter` (`25,254,632 B`, md5 `c208c097192b53689d05b31890c67418`, `--help` `RC=0`) | `PASS` |
| Linux `2x HG_RES_ASYNC=0 --unit` + `--mtp-pool-latch` | `UNIT1_RC=0`, `UNIT2_RC=0` (`0` failures both runs), `MTP_RC=0` | `PASS` |
| Linux `Gate 2 (8/8)` + default-OFF stderr check | `PASS (8/8)` exact banked hashes (`8c14097c925655ef` pinned / `5994c3dc0af604fc` unpinned), `nan=0`, `leaks=0`, `M18_STDERR_LINES=0` | `PASS` |
| Linux `ctest -L cpu -j 8` | `162/162` (`RC=0`, expected skips only) | `PASS` |
| Linux `Gate 1` vs `ea0ca7c4` | `GATE1 PASS`: `282` registered (`gpu=120`, `cpu=162`), failing set exact `{cuda_spill_guard, ple_parity}`, `RC=0` | `PASS` |
| Offline Python contract suites (`14` suites) | `14/14` suites (`177` tests, `1` skipped, `0` failures; `test_v040_m18_tap_and_trainer.py` `7/7 OK`) | `PASS` |

### Stage 2.2 - Live 12 GB GPU Certification on `Qwen3.8-Flash-Next-IQ3_XXS` (`STRATA_ROUTE_PRIOR=0.0`)

#### Leg A - Live `.hgtd` Capture Overhead, Bit-Exactness & Budget Eviction (`PASS`)

| Arm | Baseline tok/s | Capture tok/s | TPOT Overhead | Greedy Parity | Dropped | Disk / Eviction | Leaks |
|---|---:|---:|---:|---|---:|---|---:|
| `C=1`, `stride=1`, `DFlash2` | `73.12` | `72.92` | `+0.272%` (`<= 1%`) | `True` (100%) | `0` | `1` shard, `602` rec, `bad=0` | `0` |
| `budget=8 MiB`, `shard=1 MiB` | - | - | - | - | `0` | `10` opened, `2` evicted, `8` files, `7.94 MiB <= 8.0 MiB` | `0` |
| `C=4` Ping-Pong, `stride=auto` (`2`) | `54.96` | `55.29` | `-0.608%` (`<= 1%`) | `True` (100%) | `0` | `1` shard, `1905` rec, `bad=0` | `0` |

#### Leg B - Local `hydragen_train_drafter` Adaptation & Live Zero-Recapture `RELOAD_DRAFTER` (`PASS`)

- **Domain capture (`14` JSON tool-call + C++20 prompts, `stride=1`):** `4,491` verified rows (`55.03 MiB`), `dropped=0`, `leaks=0`.
- **`hydragen_train_drafter` (`--gguf` + `--ple-gguf` dedup verified, `--steps 120 --lr 2e-3 --rank 16`):**
  - `status=ok`, `elapsed_ms=2907.2 ms` (`2.68-2.91 s`), `peak_vram_mib=1246.75 MiB` (`< 1536 MiB`), `vocab_sub=8192`, `train_windows=435`, `val_windows=77`.
  - `step0_parity_max_abs = 7.629e-06` (`< 1e-4` by `13x`).
  - `train_loss: 1.710279 -> 0.717794` (`-58.0%`); `val_loss: 1.761812 -> 1.031976` (`-41.4%`); `val_top1: 0.625232 -> 0.679035` (`+5.38 pp`).
  - Output DF2P size `339,694,592 B == base 339,694,592 B` (exact).
- **Live `RELOAD_DRAFTER` inside running `hydragen_serve` (Phase 2b `0 B` `cudaMalloc` `kring_[0]` double-buffered pinned reload):**
  - Warm reload latency: **`36.0 ms`** (`< 100 ms`; cold NVMe first-read `158.5 ms`), `reloads=1 -> 2`.
  - Persistent & transient GPU VRAM delta: **`0 B`** (`Dflash2Drafter::vram_bytes() == 417 MiB`; post-reload card ceiling identical `11,573 MiB == 11,573 MiB` across consecutive reloads; `vram_guard` lines per request identical to `noreload`, zero reload-induced shrinks).
  - CUDA graph recaptures: **`0`** (`df2_graphs = 752` vs `noreload = 752`).
  - Held-out domain lift (normal residency): `C=1` `64.11 -> 67.42 tok/s` (`+5.16%`), `C=2 SpecPilot` `24.31 -> 27.04 tok/s` (`+11.23%`, `taken/off 21/24 -> 41/47`); frozen-residency (`--residency-swaps 0`) confirm: `C=1` `45.91 -> 47.75 tok/s` (`+4.01%`), `mean_acc 2.034 -> 2.104` (`+0.070`), `accept 74.8% -> 76.6%`, `leaks=0`.

#### Leg C - `C = 1, 2, 3, 4, 8` Crossover Matrix on `Qwen3.8-Flash-Next` (`HG_RES_ASYNC=1`, `STRATA_ROUTE_PRIOR=0.0`, `--batch 8`, `leaks=0`)

| Concurrency (`C`) | Base `DF2P` + `SpecPilot` (dec / wall tok/s, `mean_acc`) | Adapted `DF2P` + `SpecPilot` (dec / wall tok/s, `mean_acc`) | `2-Lane Ping-Pong` (dec / wall tok/s) | Winner |
|---:|---:|---:|---:|---|
| 1 | `66.15` / `21.96` (`1.833`) | `69.11` / `22.75` (`1.833`, `+4.47%`) | `49.13` / `19.82` | `SpecPilot` (`+40.7%`) |
| 2 | `30.67` / `13.16` (`0.182`) | `32.52` / `13.50` (`0.238`, `+6.03%`) | `36.41` / `14.05` | `Ping-Pong` (`+12.0%`) |
| 3 | `30.39` / `40.50` (`0.184`) | `30.82` / `40.50` (`0.146`, `+1.41%`) | `30.86` / `39.35` | Tie (`+0.1%`) |
| 4 | `26.40` / `36.79` (`0.109`) | `26.06` / `36.32` (`0.045`) | `28.98` / `42.28` | `Ping-Pong` (`+11.2%`) |
| 8 | `52.79` / `45.44` (`0.007`) | `53.73` / `46.18` (`0.004`) | `62.87` / `55.44` | `Ping-Pong` (`+17.0%`) |

`W_multi` (`base_sp`): `[20.0, 30.4, 41.7, 52.1, 75.4, 68.8, 77.1, 110.2] ms`; `W_multi` (`adapted_sp`): `[20.0, 30.7, 39.2, 51.9, 74.6, 69.9, 67.3, 107.2] ms`.
