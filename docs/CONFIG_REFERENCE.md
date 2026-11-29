# HydraGen Configuration Reference

Complete reference of HydraGen / Strata configuration parameters across JSON configs (`hydragen-local.json`, [configs/strata-iq3xxs-m25-0213-ctx131k.json](file:///C:/DevOps/HydraGen/configs/strata-iq3xxs-m25-0213-ctx131k.json)), engine CLI flags ([generate.cpp](file:///C:/DevOps/HydraGen/engine/src/program/generate.cpp)), and environment variables, organized into **Regular** and **Concurrency-Related** groups plus an **Interactions, Overrides & Conflicts** guide.

---

## Configuration Layers & Precedence

Parameters enter at three layers, evaluated in this order during startup:

1. **JSON Run Config** (`terminal/serve/server.py` reads top-level keys, `args`, `user_args`, and `env`):
   - `user_args` overlays `args` (`terminal/strata_control/user_args.py`): any flag in `user_args` replaces the same flag in `args`. Hand-edited differences between `args` and `args_written` are also captured as `user_args`.
   - `drafting.apply()` ([drafting.py](file:///C:/DevOps/HydraGen/terminal/strata_control/drafting.py)) rewrites drafter flags (`--draft`, `--draft-model`, `--draft-conf`, `--spec`, `--mtp`) according to `"drafting"` and `"parallel"`.
   - `vram_fit.fit_start()` ([vram_fit.py](file:///C:/DevOps/HydraGen/terminal/strata_control/vram_fit.py)) may step down `--kv-resident` (CUDA/HIP) or `--prefill`/`--vram-reserve-mib` (Intel/other) on tight GPUs **unless** the flag is pinned in `user_args`.
   - `_apply_cfg_env()` (§255): wrapper-side env knobs (`STRATA_ADMIT_SHORT_FIRST`, `STRATA_ADMIT_MAX_WAIT_S`, `STRATA_YIELD_AFTER_S`/`STRATA_YIELD_UNREAD`, `STRATA_COALESCE_*`, stream-write / engine-stall / ready / peer-stall timeouts) set in `env` are lifted into the server's own process env at start and re-applied to the constants it read at import — the config wins over the launch shell, exactly as it does for the engine. Engine-side knobs need no lift: the subprocess env carries them.
   - `server.py` injects `--batch` (from `parallel`), `--min-stream-tps` (from `min_stream_tps`), `--pool-cores`, `--vram-elastic`, `--layer-split`, and `--conversation-cache-min-tokens 1024` (when `--conversation-cache-mib > 0` and unset).
2. **Environment Variables (`HG_*` vs `STRATA_*`)**:
   - Fork-added knobs read through `hg_getenv()` ([hg_env.hpp](file:///C:/DevOps/HydraGen/engine/include/strata/core/hg_env.hpp)), which checks **`HG_<NAME>` first** and falls back to `STRATA_<NAME>` (e.g., `HG_UNIFIED_POOL` beats `STRATA_UNIFIED_POOL`).
   - Upstream-derived knobs read `STRATA_*` directly.
   - `cfg["env"]` entries in JSON are injected into the engine subprocess environment.
3. **Engine Architecture Defaults** ([arch_defaults.cpp](file:///C:/DevOps/HydraGen/engine/src/core/arch_defaults.cpp)):
   - After CLI parsing, Linux CUDA (`--batch >= 2`) and Windows Strix Halo (`gfx1151`, `--batch >= 2`) auto-set the 9-knob parallel execution stack and CUDA GDN defaults **only if unset** — any explicit env var (including `=0`) wins.

---

## Part 1 — Regular Parameters (Model, Single-Stream Execution, Memory & Server)

### 1.1 Model, Hardware & Runtime Paths

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `exe` | JSON (string) | Built binary path | Path to `hydragen` / `hydragen.exe`. | `server.py` probes binary strings (e.g. `--conversation-cache-min-tokens`, `--draft-costs`) before passing optional flags. |
| `args` / `user_args` / `args_written` | JSON (lists) | `[]` | Generated engine CLI args (`args`), manual persistent overrides (`user_args`), and last-written snapshot (`args_written`). | **Critical:** `user_args` (or manual edits inside `args` vs `args_written`) pins flags against `drafting.apply()` and `vram_fit.fit_start()`. Pin `--kv-resident`, `--spec`, `--draft-conf`, `--draft-model` there if you don't want auto-tuning to change them. |
| `cwd`, `log`, `tokenizer`, `model_name`, `lib_dirs` | JSON | — | Engine working dir, engine log file path, tokenizer dir, `/v1/models` served ID, extra dynamic library search dirs (`PATH` / `LD_LIBRARY_PATH`). | Setting `"log"` separates engine stderr logs from `serve/server.py` output. |
| `gpu`, `gpus_asked`, `--gpu LIST` | JSON / CLI | All visible | Comma-separated GPU indices (e.g. `"0"`). Sets `CUDA_VISIBLE_DEVICES` / `CUDA_DEVICE_ORDER` inside engine. | On multi-GPU AMD Windows, JSON `"hip_ordinal"` overrides `"gpu"` for HIP visibility order. |
| `backend` | JSON (string) | Auto-detected | Hint engine family (`cuda`, `hip`, `metal`, `sycl`) for hardware classification. | Ensures `drafting.apply()` classifies only that vendor's GPUs when multiple vendor GPUs exist. |
| `--pack DIR` | CLI (path) | Required | Directory containing packed model weights & tokenizer metadata. | Native shard `--native` works alongside `--pack`. |
| `--native SHARD1` | CLI (path) | Unset | Enables all full-context native CUDA/HIP kernels at once (`--stream-token`, BF16 projections, native head/router/GDN/QSA/indexer/RoPE/MoE combine/PLE). | Unless expert cache holds all experts, also enables CPU `q8_0` contract. Required for `--prefill`. |
| `--native-dense-gguf PATH`, `--native-head-gguf PATH`, `--embd-gguf PATH` | CLI (paths) | Unset | Override shards for native GDN/QSA projections, LM head, or mapped BF16 token embeddings (no VRAM). | `--native-head-gguf` requires `--stream-token` (implied by `--native`). `--native-ple-key` requires `--native-dense-gguf`. |
| `--ple-gguf PATH`, `--no-ple` | CLI | Required (`--ple-gguf`) | Path to PLE n-gram table shard (shard 2); `--no-ple` ablates PLE layer. | Omitting `--ple-gguf` silently skips Layer 1 PLE and changes downstream logits. |
| `--ple-io direct\|mmap\|ram` | CLI | `direct` | How PLE n-gram rows are read: `direct` (unbuffered SSD), `mmap` (OS page cache), `ram` (locked in host RAM via `mlock`/`VirtualLock`). | `ram` eliminates SSD latency on PLE lookups at the cost of ~27 GB host RAM (`--ram-keep-gib` checks free RAM). |
| `--ple-row-cache N`, `--ple-inflight N`, `--ple-delay-us U`, `--ple-sync-submit`, `--no-ple-prefetch` | CLI | `1048576` / `256` / `0` / off | PLE row cache (90 B/row, `0`=off), async SSD queue depth, fault-injection delay, sync submit on token thread, disable batched VirtualMemory prefetch. | Tuning/A-B knobs; defaults (`1M` rows, `256` inflight) are tuned for NVMe prompt throughput. |
| `--max-context N` | CLI (int) | `4096` (configs: `131072`) | Maximum context capacity (KV / state cells per conversation). | With `--kv-resident N > 0`, VRAM only holds `N` cells per QSA layer while full `max-context` lives in host RAM (or grows demand-paged under `HG_HOST_KV_DEMAND=1`). |
| `--rope-scaling none\|linear\|yarn`, `--rope-scale F`, `--rope-freq-base N`, `--rope-freq-scale F`, `--yarn-*` | CLI | Model GGUF defaults | RoPE context-extension geometry fixed at startup (K in cache is post-RoPE). | Cannot change per request because cached K is post-RoPE. |
| `--vision` | CLI / JSON `vision` | Off | Enables multimodal image embeddings (`GENI`/`BGENI` via `strata-vision`). | If JSON `"vision": {"gpu": true}` is set without `--vram-reserve-mib`, `server.py` adds `--vision` and `--vram-reserve-mib 700`. |
| `--control-vector-scaled FILE:S`, `--control-vector-layer-range A B`, `--cvec-mode add\|project`, `--cvec-dir per-layer\|single:L` | CLI | Off | Loads steering/control vector on residual stream; `--serve` allows per-request toggle (`cvec=0\|1`). | Preserved across setup by `user_args.USER_KEPT_FLAGS`. |
| `CUDA_MODULE_LOADING` | Env | Driver default (`LAZY` in configs) | NVIDIA driver lazy kernel loading (`LAZY`). | Strongly recommended (`LAZY`) on 12 GB GPUs to save ~100+ MiB CUDA context VRAM at boot. |
| `STRATA_ENGINE_NICE` | Env (int, Linux) | Auto (`+5` on Linux APU) | Niceness for CPU-heavy engine process on Linux desktops. | `0` disables renicing; ignored on Windows/macOS. |

---

### 1.2 KV Cache Precision & Streaming

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `--kv fp16\|int8\|k8v4\|q4_0` | CLI | `fp16` (`int8` in configs) | KV storage precision: `fp16` (~2,112 B/cell), `int8` (~1,056 B/cell, recommended balance), `k8v4` (816 B/cell, INT8 K + rotated Q4_0 V), `q4_0` (~576 B/cell). | **Required for CoW:** `STRATA_COW_ARENA=1` **requires `--kv int8`**. `fp16`/`q4_0` silently bypass CoW arena mode. |
| `--kv-resident N` | CLI (int) | `0` (`8192` in `--batch 8` configs, pinned in `user_args`; `20480` in `--batch 2` live) | Number of recent KV cells per QSA layer kept resident in VRAM; full KV streams from pinned host RAM (`0` = all KV in VRAM). Minimum clamped to `4096`. | **Major Interactions:** (1) Required (`> 0`) with `--kv int8` for `STRATA_COW_ARENA=1`. (2) On 12 GB CUDA/HIP, `vram_fit.py` **silently shrinks `20480 -> 8192`** unless pinned in `user_args`. (3) Contexts larger than `N` stream missing KV blocks over PCIe (`20480` halves solo 16K–22K RAM reads vs `8192`, zero `OVERFLOW`, but drops `vram_cap` `3 -> 2` under `--batch 8` — §250). (4) The window sizes the ACTIVE KV streaming tail every decode window — the parked RAM/SSD tiers carry conversation restore only (§256). `6144` (6 GiB) boots `+58` expert slots and wins at `C<=2` but costs `C=4` fleet `-15.8%` with `OVERFLOW`; `8192` is the fleet-best default (§256). |
| `--kv-grow` / `STRATA_KV_GROW` | CLI / Env | `0` (off) | Solo-session elastic KV growth on single GPU (`kvg_ensure`). | **Exclusive with `CowExpertPool`:** when active, owns the VMM loan range, so `CowExpertPool` (`HG_UNIFIED_POOL`) stands down. Do not confuse with `STRATA_SLOT_KV_GROW` (multi-slot CoW arena growth). |
| `STRATA_IDX_POOL_F16` | Env (`0\|1`) | `0` (`1` in shipped `v0.0.2` configs) | Stores pooled QSA indexer keys as FP16 instead of FP32, halving indexer pool footprint (snapshot flag `+32`). | Default `1` in shipped `v0.0.2` presets (§252–§253): drops per-slot VRAM from `411.74 -> 315.73 MiB`, lifts 12 GB `ExpertCache` from `3,706 -> 3,809` slots (`vram_cap 3 -> 4`), boosts `C=4` agentic fleet `26.5 -> 43.1 tok/s` (`+63%`), and cuts warm TTFT T2-4 p50 `15,688 -> 2,785 ms` (`-82%`). |

---

### 1.3 Expert Cache, RAM Tier & Adaptive Swapping

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `--expert-cache N` | CLI (int) | `0` (`auto` in server/configs when unset or profiled) | Expert cache slots in VRAM (`0` = CPU-only unless auto-sized at serve). With `--expert-cache-per-layer`, distributes slots evenly across all 48 layers instead of greedy arrival order. | Leave at `0`/omitted in serve configs so engine auto-fills remaining VRAM after weights/sessions/reserve; `--vram-reserve-mib` sets the headroom. |
| `--expert-profile PATH`, `--expert-profile-save PATH`, `--expert-profile-save-every MIN` | CLI | Unset / `10` min | Seeds VRAM `ExpertCache` from hottest routed experts; periodically saves learned frequency profile on `QUIT` and every `MIN` minutes (`0` = `QUIT` only). | **Must match model geometry:** profile save files are keyed by model hash; a geometry mismatch aborts boot. |
| `--vram-reserve-mib N`, `--vram-reserve-later-mib N` | CLI (int) | `700` (`512` in `12 GB` configs) | VRAM MiB kept free above weights, sessions, and `ExpertCache` for CUDA graphs, scratch, and head buffers. `-later-mib` sets reserve on non-display split GPUs. | Lowering to `512` gives ~188 MiB (~115 expert slots) more cache on dedicated GPUs; `vram_fit.py` may lower to `100` MiB on tight Intel GPUs unless fixed in `user_args`. **Raising it is not a clean cache-shrink lever on 12 GB (§260): +768 MiB mapped 1:1 to ~466 fewer cache slots, but the smaller cache evicted experts to CPU, host RAM filled, the cow arena could not grow (`arena grow attempt failed ... 1 MiB free`), 9 `BGEN` session refusals followed, and output degraded silently (fill 0.45, CANARY 3/7, errs=0). Keep `512`.** |
| `vram_elastic`, `vram_segment_mib` / `--vram-elastic`, `--vram-segment-mib N` | JSON / CLI | `false` / `512` MiB | Allocates `ExpertCache` as VMM segments so `POST /v1/vram` (`VRAM <mib>`) can yield VRAM to other apps between requests. | Also enabled implicitly on CUDA VMM when `HG_UNIFIED_POOL=1` + `STRATA_COW_ARENA_ELASTIC=1`. |
| `--pcie-frac F`, `--pcie-mode auto\|dma\|kernel\|direct` | CLI | Auto (`-1`, PcieAuto on CUDA) | Fraction (`0..1`) of distinct missed experts per layer fetched over PCIe vs computed on CPU pool during decode. | **Critical Override:** Setting an explicit `--pcie-frac` (e.g. `0.5` in `cfg-p5-live.json`) **bypasses `STRATA_PCIE_FRAC_BATCH_MAX` (`0.25`)**. |
| `STRATA_ROUTE_PRIOR`, `STRATA_ROUTE_TAIL_SKIP`, `STRATA_ROUTE_TAIL_RENORM` | Env | Prior `0.8` (`0.8` in configs), tail skip `0` | Routing prior weight and tail-expert skip/renorm controls. | Keep canonical defaults (`0.8` prior, `0` tail skip) unless ablating quality/speed. |
| `--adapt-every N`, `--adapt-swaps K`, `--adapt-decay D`, `--adapt-min-gain G` | CLI | `4` / `96` / `0.7` / `1.5` (configs: `1` / `400` / `0.97` / `1.5`) | Every `N` verify windows, swaps up to `K` hotter missed experts into `ExpertCache` if decayed score beats victim by `> G`×; multiplies counts by `D`. `0` = static cache. | `--adapt-every 1 --adapt-swaps 400 --adapt-decay 0.97` is standard on 12 GB PCIe streaming. |
| `--adapt-async 0\|1` (`STRATA_ADAPT_ASYNC`) | CLI / Env | Auto (`1` in configs) | Advances adaptive expert swaps asynchronously on a helper thread between verify windows instead of blocking windows (`0` = deterministic/bit-exact blocking). | **Disables overlap knobs:** When `--adapt-async 1` is active, engine logs `STRATA_ADAPT_FETCH=2 is not used` and `adaptive overlap: off: not with --adapt-async`. |
| `STRATA_ADAPT_FETCH`, `STRATA_ADAPT_OVERLAP`, `STRATA_ADAPT_EVICT_SYNC` | Env | Fetch `0` (`2` default on some cards), EvictSync `1` | Blocking adaptive fetch mode (`0..2`), overlap mode, and whether evictions sync to residency table before next window (`0` = deferred until copies land). | Ignored/overridden when `--adapt-async 1` is set. |
| `--mmap-experts`, `--shared-expert-arena FILE`, `--resident-cpu-experts`, `--resident-experts` | CLI | Resident host arena ON | Opt out of full resident host arena (`--mmap-experts`, uses GGUF page cache — slower when not in RAM), share arena via `/dev/shm`, or keep profile-hot experts pinned in RAM. | Resident host arena is strongly preferred whenever model fits system RAM (§179: `66.8` vs `55.3 tok/s`). |
| `--ram-keep-gib W` (`STRATA_RAM_KEEP_GIB`), `STRATA_RESIDENT_HEADROOM_GIB` | CLI / Env | `0` (arena if fits) / `8` Win, `4` elsewhere | Minimum RAM left free after expert arena (`0` = always use arena if it fits). `STRATA_RESIDENT_HEADROOM_GIB` overrides headroom calculation. | Works together with `--conversation-cache-min-free-mib` on tight RAM hosts (`<= 32 GB`). |
| `--ssd-experts`, `--resident-budget-gib N` | CLI | Off / `0` | Zero-arena GPU+SSD streaming mode (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING`) or capped host RAM expert budget. | Intended only for machines without enough RAM to hold the expert pack. |

---

### 1.4 Prefill & Prompt Processing

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `--prefill CHUNK\|auto\|auto:N` | CLI | `0` (configs: `auto:16384`) | Enables batched prompt prefill (requires `--native`); `auto` picks max chunk up to `8192` (`auto:N` raises cap, e.g. `16384` or `32768`) that `ExpertCache` can lend scratch for. | Under `HG_UNIFIED_POOL=1`, `cow_reclaim()` / `cow_lend()` calls `relend()` to dynamically shrink/grow the prefill chunk as `ExpertCache` shrinks or recovers. |
| `STRATA_PREFILL_AUTO_MAX` | Env (int) | `8192` (overridden by `auto:N`) | Raises the `--prefill auto` ceiling without editing args. | Superseded if `--prefill auto:N` specifies `:N` explicitly. |
| `STRATA_PREFILL_CPU_SHARE` | Env | `auto` | Fraction of prompt expert work offloaded to CPU pool (`auto` or float). | Paired with `STRATA_PREFILL_FUSED` / `STRATA_PF_FUSED=1` and `STRATA_PREFILL_EQUAL=1` in canonical configs. |
| `STRATA_PF_FUSED`, `STRATA_PREFILL_FUSED`, `STRATA_PREFILL_EQUAL` | Env (`0\|1`) | `1` in canonical configs | Uses fused int8 gate/up prompt expert kernel (`PF_FUSED`) and balanced/equal prompt buffer planning (`PREFILL_EQUAL`). | Standard canonical prefill stack on RTX 3080 Ti CUDA. |
| `--no-prefill-borrow`, `STRATA_PREFILL_BORROW`, `STRATA_AUTO_NOBORROW` | CLI / Env | Borrow ON | Controls whether prompt buffers borrow `ExpertCache` slots during prefill and return them afterward (`--no-prefill-borrow` keeps permanent buffers, shrinking steady-state `ExpertCache`). | Leave borrow ON on 12 GB cards so decode gets full `ExpertCache`. |
| `--prefill-head-alias` | CLI | Off | Temporarily frees native LM head VRAM during large prompt reads, then reloads before decode. | Emergency VRAM-saving trade-off; adds reload overhead per cold prompt. |
| `--short-read N` | CLI (int) | `64` (`24` on Win Strix Halo) | Prompt tail segments `<= N` tokens run through decode verify windows instead of batched prompt path (`0` = always batched). | Also acts as minimum threshold in `BYIELD` checks. |
| `--prefill-pipe R` (`STRATA_PREFILL_PIPE`) | CLI / Env | `-1` (off) | Layer-split prompt chunk sizing ratio `R` (`1` = equalize stage chunks, `>1` = calibrated `b/a` token ratio). | Multi-GPU layer splits only. |

---

### 1.5 Speculative Decoding & Drafting (Single-Stream)

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `drafting` | JSON (string) | `"auto"` | High-level drafter policy applied by `drafting.apply()`: `auto`, `mtp`, `dflash2`, `off`. | **Rule:** **One drafter per run.** `auto` picks `dflash2` on Flash-Next solo (`cuda/hip/metal/sycl`), **but downgrades to `mtp` whenever `parallel > 1`** unless you explicitly set `"drafting": "dflash2"` (or `"off"`). Setting `"drafting": "off"` strips ALL `--mtp`/`--draft` flags. |
| `mtp` | JSON (bool) | Unset (`true` if `--mtp` present) | Legacy `"mtp": false` disables MTP draft layer (`draft_layer.strip`). | Explicit `"drafting": "mtp"` or `"dflash2"` overrides an older `"mtp": false`. |
| `draft_costs` | JSON (bool) | Auto (`DRAFT_COSTS_DEFAULT`) | Enables `--draft-costs` learned per-machine window cost tables for repeatable draft decisions. | `server.py` keys filename on model + full engine args hash. |
| `--spec N` | CLI (int) | `0` (`4` in configs; `6`–`8` for DFlash2) | Verify window size (target token + `N-1` drafted tokens). | **12 GB Multi-Stream (§247/§249/§250):** Drafters help solo (`C=1`, especially `dflash2`: `87–116 tok/s`), but **hurt at `C >= 4`** (`-8%` to `-48%`). Canonical v0.0.2 `--batch 8` sets `drafting: "off"`. |
| `--spec-min-p P` | CLI (float) | `0.0` (`0.45` in configs) | Minimum cumulative draft probability to extend MTP verify window. | Replaced by `--draft-conf` when `--draft dflash2` is active. |
| `--coupled-draft` / `--no-coupled-draft` (`STRATA_SPEC_COUPLED`) | CLI / Env | On if `--coupled-draft` | Exact coupled draft sampling under `temperature > 0` using target Philox RNG chain instead of greedy argmax drafts. | Mandatory for lossless sampling distributions with `--spec > 0`. |
| `--mtp DIR`, `--mtp-window N`, `--mtp-max-t M`, `--mtp-hnorm pooled\|stream`, `--mtp-q4 all\|proj\|head`, `--mtp-draft-vocab FILE` | CLI | `mtp_window=32768`, `mtp_max_t=0`, `pooled` | Configures model's built-in MTP draft layer (~835–1,082 MiB VRAM), attention window (`0`=full), cap below `--spec`, stream normalization, 4-bit draft projections/head, and restricted draft vocabulary. | **Conflict:** `--draft dflash2` with default `--draft-fallback none` **does not load the MTP layer**; `--mtp DIR` is only read for `draft_vocab.bin` if `--mtp-draft-vocab` isn't passed. |
| `--draft mtp\|dflash2\|auto`, `--draft-model PACK`, `--draft-fallback none\|mtp`, `--draft-conf P`, `--draft-cap N`, `--draft-rule df2\|mtp\|learn` | CLI | `mtp` / fallback `none` / cap auto | Selects DFlash2 block drafter (`~340 MB` selq4 pack, `~716 MiB` VRAM alone), whether to load MTP as fallback, confidence cutoff `P`, max window cap, and per-request routing under `--draft auto`. | Never load both (`--draft-fallback mtp` / `--draft auto`) on a 12 GB GPU — costs +502 MiB VRAM over `mtp` alone (`DRAFTER_DELTA_MIB`). `vram_fit.py` / `drafting.py` chooses `--draft-conf 0.35..0.8` by slot count unless pinned in `user_args`. |
| `--suffix-draft N`, `--lookup-max-t N`, `--lookup-sizes A,B`, `--lookup-chain K`, `--lookup-chain-min M` | CLI | `suffix=3`, `lookup_max_t=-1` (`12` CUDA 1-GPU no-batch/df2), `chain=0` | Text prompt-lookup n-gram drafting from context history (still works even when neural drafters are off!), optional larger lookup graph sizes, or lookup chained after MTP drafts. | With `drafting: "off"` + `--spec 4`, suffix prompt-lookup still accelerates repetitive code edits cleanly without sacrificing `ExpertCache` VRAM! |

---

### 1.6 CPU Threading & Affinity

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `threads` / `--pool-workers N`, `--no-host-worker` | JSON / CLI | `0` (all physical cores minus 1 host core) | CPU MoE expert worker thread count; `--no-host-worker` excludes the host loop thread from participating in CPU expert drain (A/B test). | `server.py` checks `--pool-workers` / `--threads` in `args`/`user_args` before falling back to `cfg["threads"]`. |
| `--pool-tasks N` | CLI | `0` (`3 × threads`) | Batched CPU expert work items per GU/Down phase (`0..4096`). | Leave at `0` unless tuning thread load balance. |
| `--pool-affinity all\|auto\|p-cores\|measure` | CLI | `all` | Hybrid CPU core policy (`auto` = P-cores then SMT then E-cores; `measure` benchmarks `all` vs `p-cores` at boot). | Useful on Intel hybrid CPUs; irrelevant on uniform AMD/server CPUs. |
| `--pool-cores LIST` / `STRATA_POOL_CORES` | CLI / Env | Unset | Pin CPU expert workers to exact logical CPUs (e.g. `0,2,4,6` or `2-14:2`); `server.py` also reads `"pool_cores"` key. | Worker count follows list length unless `--pool-workers` overrides. |
| `--host-core first\|last\|sibling` / `STRATA_HOST_CORE`, `--aux-cpus off\|auto\|LIST` / `STRATA_AUX_CPUS` | CLI / Env | `first` / `off` | Pins host GPU-orchestration thread (use `sibling` or `last` on Windows to avoid GPU IRQ core 0) and non-worker helper threads (`auto` uses spare SMT/cores). | Pure thread scheduling; never alters numerics. |

---

### 1.7 Prompt Checkpoints (Single-Stream Reuse)

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `--prompt-cache N` | CLI (int) | `6` | Live in-RAM checkpoints (`~118 MB` each of GDN recurrence, QSA indexer tails, PLE history) kept between requests (`0` = re-read every prompt from token 0). | Disabling (`0`) also prevents `BYIELD` prompt preemption in batch mode. |
| `--prompt-cache-every N`, `--prompt-cache-tail`, `--prompt-cache-spread`, `--prompt-cache-root N` | CLI | `16384` / off / off / `2048` | Periodic checkpoint stride, single-GPU tail checkpoint (`--prompt-cache-tail`, on in canonical configs), logarithmic distance-spread checkpoints, and system-prompt root checkpoint (`>= N` tokens from token 0). | `--prompt-cache-tail` requires `--prompt-cache > 0` and `--prompt-cache-every > 0`; `server.py` strips `--prompt-cache-spread` if binary lacks it. |
| `--turn-token ID`, `--tail-role-token ID` | CLI | `248045` (`<|im_start|>`) / `-1` (off) | Turn delimiter token ID for automatic checkpoint placement, and optional role token so trailing effort turns stay excluded from the main checkpoint. | Model-family dependent (`248045` = Qwen3.8). |

---

### 1.8 HTTP Server, Guardrails & Session Persistence

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `host`, `port`, `allowed_hosts`, `open_browser` | JSON | `127.0.0.1` / `8181` / `[]` / `false` | FastAPI/HTTP bind address, port, DNS-rebinding `Host` allowlist (`["*"]` on LAN or `STRATA_ALLOWED_HOSTS`), auto-open browser UI. | Listening on `0.0.0.0` or LAN requires either `allowed_hosts` / `cors_origins` or an API key, else non-local `Host` headers are rejected. |
| `reasoning_loop_recovery`, `reasoning_close_retry`, `repeat_stop_tokens` | JSON | `false` / `false` / `64` (`"recover"`, `true`, `64` in configs) | Loop guards in `server.py`: breaks degenerate `<think>` loops (`"recover"` nudges close, `"stop"` ends), retries once if EOS fires mid-reasoning, and stops after `N` identical repeated tokens (`0` = off). | Note on client requests (§249): when `max_tokens <= 300`, set `"chat_template_kwargs": {"enable_thinking": false}` per request — with thinking on, `reasoning_content` consumes the entire budget and leaves `content` empty. |
| `slot_save_path`, `--session-min-free-mib N`, `--session-save-reclaim` | JSON / CLI | Unset / `4096` / off | Directory for manual `/slots/<id>?action=save\|restore` session files, minimum disk free floor for `SAVE`, and reclaiming unpinned host caches if `SAVE` needs RAM. | Keep enabled (`--session-save-reclaim`) when using explicit slot snapshots alongside CoW/ParkDisk. |
| `--memory-limit-mib N` (`STRATA_MEMORY_LIMIT_MIB`) | CLI / Env | `-1` (none) | Explicit host RAM cap (MiB) for containers/cgroups whose limit isn't visible. | CLI flag wins over env var; both `ParkDisk` and `ensure_slot_session` host-RAM guard obey it. |
| `STRATA_ENGINE_QUIT_WAIT_S`, `STRATA_STREAM_WRITE_TIMEOUT_S`, `STRATA_START_RETRIES`, `STRATA_KEEP_LEFTOVERS` | Env (wrapper) | — / `60` s / `3` / off | Grace wait for engine `QUIT` (needs headroom if `HG_PARK_DISK_ON_SHUTDOWN=1` flushes GBs on exit), SSE write timeout, startup retries, keep leftover processes. | Ensure `STRATA_ENGINE_QUIT_WAIT_S >= HG_PARK_DISK_SHUTDOWN_TIMEOUT_S` if relying on large shutdown disk flushes. |

---

### 1.9 Multi-GPU Layer Splits & Peer Tiers

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `--layer-split SPEC`, `--split-device D1..`, `split_skip_if_fits`, `--trim-stage-weights` / `--no-trim-stage-weights` | CLI / JSON | Single GPU / trim ON | Splits layers across GPUs (`K`, `K1,K2`, or `auto`), selects devices, optionally skips split if CUDA0 fits (`split_skip_if_fits`), trims unused layers' dense weights. | **Mutual Exclusion:** Incompatible with `--peer-device` and `--expert-cache-device1..3`. Disables `STRATA_SLOT_KV_GROW` (requires single stage). |
| `--pipeline-windows 0\|1\|2` (`STRATA_PIPELINE_AUTO`) | CLI / Env | `-1` (`2` on gfx12 >=3 stages, else `0`) | Overlaps multi-GPU layer stages (`1` = short prompt reads, `2` = speculative decode overlap across GPUs). | Blocks `dflash2` in `drafting.apply()` under `auto`. |
| `--peer-device D`, `--peer-reserve-mib`, `--peer-slots`, `--peer-adapt-swaps`, `--peer-prefill-rows` | CLI | `-1` (off) / `600` / auto | Uses a second GPU as a P2P adaptive expert-cache & prefill peer tier instead of splitting layers. | Mutually exclusive with `--layer-split` and `--expert-cache-device1..3`. |
| `--expert-cache-device1..3 N\|auto`, `--remote-expert-opt`, `--expert-cache-remote-placement stripe\|layer` | CLI | `0` / off / `stripe` | Dedicates secondary GPUs purely as remote `ExpertCache` shards (`CUDA1..3`) while keeping `CUDA0` for dense/KV/drafting. | Alternative to `--layer-split` and `--peer-device`. |

---

## Part 2 — Concurrency-Related Parameters

### 2.1 Batch Slots & Auto Batch-N Admission Control

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `parallel` / `--batch N` / `--slots N` | JSON / CLI | `0` (`8` in HydraGen fleet configs) | Maximum simultaneous batch decode slots (`2..8`; max `PARALLEL_MAX = 8` in `server.py`). | **Cascading effects:** `--batch >= 2` enables `AutoBatchController` (`STRATA_AUTO_BATCH`), Linux-CUDA parallel stack (`arch_defaults.cpp`), batched PCIe cap (`0.25`), and causes `drafting: "auto"` to reject DFlash2 unless explicitly `"dflash2"`. |
| `STRATA_AUTO_BATCH` / `HG_AUTO_BATCH` | Env (`0\|1`) | `1` when `--batch > 1` | Enables the admission-level dynamic concurrency controller (`AutoBatchController`) publishing live `KCAP <k_active> <max_k> <live_slots> <full_slots>` to `server.py`. | Excess requests past `k_active` queue cleanly on `slot_cv` (**0 HTTP 503s**). Initial `K_active` is capped by `min(vram_cap, host_cap)` from `CowExpertPool`; clamps on `BGEN` memory refusals and recovers via `ab_recover()` after `cow_reclaim()`. |
| `STRATA_ADMIT_SHORT_FIRST` | Env (int) | `0` (`8192` in shipped `v0.0.2` configs) | Prioritizes incoming prompts `<= N` unread tokens in admission queue ahead of giant cold prefills so interactive turns don't stall behind `100K` batch jobs. | **Launch shell law:** `server.py` reads `STRATA_ADMIT_SHORT_FIRST` from its own `os.environ` at module import time — export it in the shell launching `server.py` in addition to `cfg["env"]`. Works with `STRATA_ADMIT_MAX_WAIT_S` (`30 s`) so long prompts never starve. |
| `STRATA_ADMIT_MAX_WAIT_S` | Env (float) | `30.0` s | Maximum time a long prompt can be bypassed by `STRATA_ADMIT_SHORT_FIRST` before being promoted to short-priority. | Prevents starvation under continuous short-turn bursts. |
| `STRATA_YIELD_AFTER_S`, `STRATA_YIELD_UNREAD` | Env | `0` s / `1` | Preemption timer (`BYIELD`) yielding long monolithic prefills to waiting shorter turns; `STRATA_YIELD_UNREAD=0` disables yielding partially read slots. | Requires `--prompt-cache > 0`. On single GPU, interleaved with `HG_BATCH_PREFILL_SLICE` (Track 4). |
| `STRATA_PARALLEL_STICKY_S`, `STRATA_SLOT_READ`, `STRATA_PARALLEL_SOLO` | Env | `20` s / `1` / `1` | Sticky preference for reusing a slot holding the same prefix (`20 s`), reading prompts inside slots, and solo fast-path routing when `1` stream is active. | Note: `server.py` also enforces an internal `SLOT_MEM_BACKOFF_S = 30.0` backoff on any slot refused for memory limits. |
| `STRATA_COALESCE_PREFILL`, `STRATA_COALESCE_WAIT_MS` | Env (count / ms) | `0` (off) / — | Batches incoming waiting prompts into slots (`BCO <slot> <ids>`) so parallel prefills run layer-major together instead of strictly one-by-one. | Useful for concurrent multi-agent arrival bursts; interacts with `STRATA_ADMIT_SHORT_FIRST` ordering. |

---

### 2.2 Unified VMM Pool (`CowExpertPool`) & Batched PCIe Budgeting

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `HG_UNIFIED_POOL` / `STRATA_UNIFIED_POOL` | Env (`0\|1`) | `1` (`cfg` sets `"1"`, VMM-elastic on by default when `STRATA_COW_ARENA_ELASTIC=1`) | Shares VRAM dynamically between `ExpertCache`, `CowArena`, and deferred slot session buffers via 2 MiB CUDA VMM chunks. Lends cold expert chunks down to floor (`cow_lend`) and refills on reclaim (`cow_reclaim`). | **Requires `STRATA_COW_ARENA_ELASTIC=1`** and CUDA VMM support (disabled automatically if `--kv-grow` is on). **Side effect:** sets CoW arena bank to `-1` (freed chunks go straight back to driver/pool unless `STRATA_COW_ARENA_BANK_MIB` explicitly overrides). Setting `=0` disables VMM lending/reclaim. |
| `HG_EXPERT_KNEE_PCT` / `STRATA_EXPERT_KNEE_PCT` | Env (float) | `86.0` | Target percentage of `ExpertCache` residency preserved as the lending floor when `CowExpertPool` shrinks under multi-stream demand (~`3,134` of `3,689` slots on `ms01`). | Overridden completely if `HG_EXPERT_FLOOR_SLOTS > 0`. |
| `HG_EXPERT_FLOOR_SLOTS` / `STRATA_EXPERT_FLOOR_SLOTS` | Env (int) | `0` (use `KNEE_PCT` / `85%` fallback) | Hard minimum `ExpertCache` slot count below which `CowExpertPool` will never lend chunks. | **§248 finding:** Lowering to `2400`/`1850` raises boot `K_active` to `6/8`, **but** triggers `mem_refused` clamps back to `2–3`, cuts expert hit `86% -> 76%`, and hurts `N=8` (`53.8–55.9` vs `59.4 tok/s`). Keep unset (`~86%`). |
| `STRATA_COW_CACHE_FUND` / `HG_COW_CACHE_FUND` | Env (`0\|1`) | `0` | Legacy Stage C.5 flag: collateralizes the deferred slot sessions' arena-window bytes (672 MiB at `--batch 8`) so they are not subtracted from the expert cache at boot — `cow-deferred 2210 -> 1538`, ledger `+404 slots`. | **§261 measured: keep `0` with the pool on.** Under `HG_UNIFIED_POOL=1` the unlock is real at the ledger stage but the pool re-derives the final cache size from free VRAM minus flex headroom — boot `3,812` vs `3,814` control, battery in the noise. **§261 patch:** setting `=1` no longer silently disables the unified pool (the old `!g_cow_cache_fund` guard at `generate.cpp:5135`); pre-patch it sized the cache to the ledger number (`2,896`) and lost all lending. |
| `STRATA_PCIE_FRAC_BATCH_MAX` | Env (float) | `0.25` (`0` = no cap) | Caps `pcie-frac` at `0.25` for batched decode (`--batch > 1`) because multiple concurrent rows funnel missed experts through a single PCIe link (**+9.8% to +16.2%** in §233). | **Overridden by explicit `--pcie-frac`** on CLI! Shipped `v0.0.2` configs omit `--pcie-frac` so the batched `0.25` cap engages automatically. |

---

### 2.3 CoW Active KV Arena, Elastic Windows & Prefix Sharing

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `STRATA_COW_ARENA` / `HG_COW_ARENA` | Env (`0\|1`) | `0` (`1` in HydraGen configs) | Allocates global page-pooled K/V arenas instead of independent fixed per-slot KV buffers, enabling page sharing across concurrent streams. | **Requires `--kv int8` AND `--kv-resident > 0`.** Ignored otherwise. |
| `STRATA_COW_ARENA_SLOTS` / `HG_COW_ARENA_SLOTS` | Env (int) | Auto `max(4*(kvr/4), (1+2*conc)*win)` (`34816` in configs) | Virtual arena ceiling in 4-cell pages/layer (`34816` slots = `139,264` cells virtual ceiling). Under elastic mode, only `FLOOR` is backed physically at boot. | Automatically raised by engine if `(1 + 2 * conc) * win` exceeds it (`win = max(slot_cells, kv_resident)/4`). The shipped configs state the demand figure explicitly (`34816` at `8192`) so the raise never fires (§255/§257). |
| `STRATA_COW_SLOT_CELLS` / `HG_COW_SLOT_CELLS` | Env (int) | `--kv-resident` (`8192` in configs) | Per-slot resident KV window width (cells/layer) drawn from the CoW arena (`win = max(slot_cells, kv_resident)/4`). | Should match `--kv-resident` (`8192` for `8192`, `20480` for `20480`). Controls per-slot VRAM window size and CoW fork page span. |
| `STRATA_COW_ARENA_CONC` | Env (int) | `--batch` | Overrides expected concurrent active streams when sizing CoW arena demand (`demand = (1 + 2 * min(conc, batch)) * win`). | Useful if `--batch 8` is configured for survivorship while capping initial arena demand. |
| `STRATA_COW_ARENA_ELASTIC` / `HG_COW_ARENA_ELASTIC` | Env (`0\|1`) | `0` (`1` in HydraGen configs) | Backs CoW arena with dynamic VMM chunks that map on slot attach and unmap cleanly on detach (`qsa_cow_arena_give_back` / `trim`) instead of reserving full `--batch 8` up front. | Needed for `HG_UNIFIED_POOL=1`. |
| `STRATA_COW_ARENA_FLOOR` | Env (int) | `0` (`3072` for `6144`, `4096` for `8K`, `10240` for `20K`) | Physical CoW arena slots pre-mapped at boot (`3072` slots = `12,288` cells = main + 1 slot window). Rest stays free for `ExpertCache`. | **Must scale with `--kv-resident` / `SLOT_CELLS`:** keep at ~`2 × win` (`3072` at `6144`, `4096` at `8192`, `10240` at `20480`). Unset or too low risks under-sizing; too high steals boot `ExpertCache`. |
| `STRATA_COW_ARENA_BANK_MIB`, `STRATA_COW_ARENA_MIN_FREE_MIB` | Env (int) | Bank: `-1` if unified pool else `unbounded` (`0`); Min free: `512` MiB | Caps parked VMM chunk bank in arena (`0` = `-1`, hand all freed chunks back to driver) and stops arena grows if free VRAM drops below reserve. | Under `HG_UNIFIED_POOL=1`, bank defaults to `-1` (mandatory so `cow_reclaim()` sees freed VRAM). |
| `STRATA_COW_FORK` / `HG_COW_FORK`, `STRATA_COW_FORK_HEADROOM` | Env | `0` (`1` in configs) | Admission CoW fork (`qsa_cow_fork`): incoming requests matching a resident prefix splice onto donor VRAM KV pages via refcounting (`0` cross-stream bleed). | Requires `STRATA_COW_ARENA=1`. Note: currently covers `~20%` (`~850–910/4,209` pages) at `16.8K` shared prefix, resolving remaining pages via `JOIN_HH` and RAM KV streaming. |
| `STRATA_COW_JOIN_HH` / `HG_COW_JOIN_HH` | Env (int) | `0` (`8` in configs) | Enables CoW join-at-fetch across up to `N` hash-history entries (`joins-at-fetch`) when shared-prefix tokens align on fetch even if not mapped by boot fork. | Complements `STRATA_COW_FORK=1`; resolves the remaining prefix pages on fan-out and multi-turn agent waves. |
| `STRATA_COW_SHARED` / `HG_COW_SHARED` | Env (slot count) | `0` (off) | **Slot count** (e.g. `2048` = +0.10 GiB, `4096` = +0.20 GiB; **NOT boolean `1`!**) reserved as an arena-tail shared KV region (`sconv`). | **Needs `STRATA_COW_ARENA=1` + `--kv int8` + `--kv-resident > 0`.** Trade-off: costs `138–190` boot `ExpertCache` slots and showed neutral-to-negative `-5%`..`-7%` fleet speed in §248/§249 (`BGEN` refusals 3–6× higher). Recommended **`0`** on 12 GB. |
| `STRATA_COW_DEBUG`, `STRATA_COW_ARENA_TRIM_DEBUG` | Env (`0\|1`) | `0` (`COW_DEBUG=1` in live cfg) | Emits detailed CoW fork coverage, joins-at-fetch, and arena VMM chunk trim/grow diagnostics to stderr. | Useful for telemetry; minimal runtime overhead. |

---

### 2.4 Demand-Paged Host KV, Elastic Slot Detach & Idle-Silence Snap-Back

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `HG_HOST_KV_DEMAND` / `STRATA_HOST_KV_DEMAND` | Env (`0\|1`) | **`1` (ON in Track 1)** | Reserves virtual pinned host KV space (`1.55 GiB`) and commits only `INIT` cells at attach, growing lazily in `STEP` chunks as requests lengthen. Cuts `--batch 8` per-slot RAM from `1.55 GiB -> 0.19 GiB`! | Set `=0` to revert to eager `1.55 GiB/slot` allocation. Requires OS virtual commit support (`VirtualAlloc`/`mmap` + CUDA host register). |
| `HG_HOST_KV_INIT` / `STRATA_HOST_KV_INIT`, `HG_HOST_KV_STEP` / `STRATA_HOST_KV_STEP` | Env (cells) | `16384` / `16384` | Initial committed host KV cells (`16384` ≈ `0.19 GiB`/slot on 12 QSA layers) and lazy demand-growth step size (`16K -> 32K -> 49K...`), zero CUDA graph re-capture. | Rounded up to page alignment (`qsa_kv_step_round`). Ignored if `HG_HOST_KV_DEMAND=0`. |
| `STRATA_SLOT_DETACH_MS` | Env (ms) | `0` (off; **`15000` in configs**) | Idle age (ms) after which a finished cached slot detaches, parks its conversation, releases its session + host KV + VRAM arena, and triggers `cow_reclaim()`. | **Required (`> 0`) for `STRATA_SLOT_KV_GROW=1` and `HG_IDLE_DETACH_TICK` (Track 3).** |
| `STRATA_SLOT_KV_GROW` | Env (`0\|1`) | `0` (**`1` in configs**) | Boot-defers slots `1..N-1` (attaching session/host KV/drafter lazily at `ensure_slot_session` instead of boot), keeping boot `ExpertCache` ~`3,689` slots! | **Strict Gate (`generate.cpp:17770`):** Silently turns **OFF** unless `STRATA_SLOT_DETACH_MS > 0`, `stages.empty()` (single-GPU), `!piped_mtp`, and shared/no drafter mismatch. Check log for `N unattached at boot`. |
| `HG_IDLE_DETACH_TICK` | Env (`0\|1`) | `1` (ON in Track 3) | Coalesced `in_cv.wait_for` deadline tick in `--serve` idle loop so expired slots detach + `cow_reclaim()` snaps `ExpertCache` back to `full_slots` automatically after `STRATA_SLOT_DETACH_MS` of stdin silence (zero polling when no slots cached). | Needs `STRATA_SLOT_DETACH_MS > 0` and `--batch >= 2`; `=0` reverts to sweep-only-on-next-request (`§249` pre-Track 3 behavior). |
| `STRATA_SLOT_RAM_RESERVE_GIB` | Env (float) | — | Minimum host RAM headroom checked when admitting new slot allocations on host-memory-constrained systems. | Complements `--conversation-cache-min-free-mib`. |

---

### 2.5 Multi-Stream Speculative Drafting & Dynamic Draft Gate

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `--batch-mtp` (`STRATA_BATCH_MTP`) | CLI / Env | Off (`0`) | Gives each active batch slot its own MTP drafter state + row in decode windows (instead of single-token decode whenever `--batch > 1`). | **Strict interactions:** Requires `--batch >= 2`, `--mtp`, `--spec >= 2`. **Disabled** when `--batch-groups > 1` or `--draft dflash2 --draft-fallback none`. Under `STRATA_SLOT_KV_GROW=1`, slot drafters defer lazily (`1` at boot, `~50 MiB` + `1` slot cost each). **12 GB verdict (§247/§249):** hurts `C >= 4` (`-17%` agentic `C=8`). |
| `STRATA_BATCH_DF2` | Env (`0\|1`) | `1` whenever `--draft dflash2` + `--batch >= 2` | Gives each active batch slot a cloned DFlash2 drafter ring (sharing pack weights; boot-deferred with `STRATA_SLOT_KV_GROW=1`). | Set `=0` to keep DFlash2 **solo-only** (`opt-e-f16-df2solo`, §254): hits `74.9` `N=1` (`+14%`), `80.3 / 85.4` `C=1` decode, and `44.5` `C=2` fleet at `76.7%` accept, **but** DFlash2 weights cost `462` expert slots (`3,809 -> 3,347`) and `C=4` collapses (`43.1 -> 27.8 tok/s`). Leaving `=1` also collapses `C >= 2` (`0.41–0.52×`, §250). Requires `"drafting": "dflash2"` in JSON (otherwise `server.py` strips `--draft dflash2` when `parallel > 1`!). |
| `HG_BATCH_DRAFT_GATE` / `STRATA_BATCH_DRAFT_GATE` | Env (`0\|1`) | **`1` (ON in Track 2)** | Dynamic hit-rate-gated drafting (`SlotDraftGate`) + priority spare-row packing (`plan_batch_draft_rows`) + cohort cap (`win_cap / 2` for MTP). | Pauses drafting on low-acceptance streams (`ema < min_hit`), probes with exponential backoff (`8 -> 64`), prioritizes highest-EMA streams for spare verify rows. Set `=0` for legacy fixed always-draft batch rows. |
| `HG_BATCH_DRAFT_MIN_HIT` / `STRATA_BATCH_MIN_HIT` | Env (float) | `0.25` | Acceptance EMA threshold below which a slot's drafting pauses (`resume_hit = min(1.0, min_hit + 0.10)`). | `<= 0` disables pausing while keeping EMA-ordered spare-row packing active. |
| `--batch-groups G`, `STRATA_PIPED_MTP` | CLI / Env | `1` / `0` | Multi-GPU pipeline slot grouping (`auto` = stages); `STRATA_PIPED_MTP` enables pipelined MTP mode across stages. | `--batch-groups > 1` disables `--batch-mtp` and `STRATA_BATCH_DF2`; `STRATA_PIPED_MTP=1` disables `STRATA_SLOT_KV_GROW`. |

---

### 2.6 3-Tier Conversation Park Cache (`VRAM <-> RAM <-> ParkDisk v2`)

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `--conversation-cache-mib N` | CLI (int) | `-1` (auto up to `8192`; configs: `8192`) | Host RAM budget for parked conversations (`0` = off). | `server.py` auto-adds `--conversation-cache-min-tokens 1024` whenever this is `> 0` and min-tokens isn't set! |
| `--conversation-cache-slots N` | CLI (int) | `4` (`8` in configs) | Max parked conversation entries in RAM tier before LRU spill to `ParkDisk`. | Match `>= --batch` (`8`) so a full concurrent wave fits cleanly when detached. |
| `--conversation-cache-min-free-mib N` | CLI (int) | `2560` (`2048` in configs) | Hard host RAM floor (respecting `MemAvailable`, cgroups, `--memory-limit-mib`) below which parking, session save, and deferred slot attach refuse/skip. | Directly governs `AutoBatchController` `host_cap` in `CowExpertPool`! Raising it lowers `host_cap`; setting `2048` maximizes concurrency on 64 GB hosts. |
| `--conversation-cache-min-tokens N` | CLI (int) | `0` (`server.py` injects **`1024`** if unset & cache ON) | Ignores short utility requests (`< N` tokens) when parking so small turns don't evict long agent sessions. | Pass explicit `--conversation-cache-min-tokens 0` if testing parking of short prompts (`<1024` tok). |
| `--conversation-cache-park-gain N`, `--conversation-cache-rewind-keep N`, `--conversation-cache-swap-block-mib N` | CLI (int) | `0` / `0` / `0` (`0..256` MiB) | Only re-park if conversation grew `>= N` tokens; skip re-park on stripped-reasoning rewinds `<= N` tokens; host KV swap exchange block size. | Reduces host-copy overhead on long 100K+ sessions. |
| `HG_PARK_COW` / `STRATA_PARK_COW` | Env (`0\|1`) | `0` (**`1` in configs**) | Zero-copy RAM CoW deduplication for parked conversations (`ParkAnchorGuard` refcounted segment views). | Essential for storing multiple concurrent agent histories sharing prefixes within `8 GiB` RAM cache. |
| `HG_PARK_DELTA`, `HG_PARK_HIST`, `HG_PARK_PREWARM`, `_MIB`, `_BOOST`, `STRATA_PARK_ASYNC`, `STRATA_PARK_SEGPOOL_MIB` | Env | Hist `1`, Delta `1`, Prewarm `1` (`256 MiB`), Async `0` | Delta restores from donor RAM, saving routing histograms with parks to pre-warm `ExpertCache` on restore, async park copies (`STRATA_PARK_ASYNC=1` uses VRAM stage + background host copy), segment pool sizing. | Also available on CUDA (`STRATA_CKPT_ASYNC=1`, `STRATA_CKPT_GATHER=1`, `STRATA_CKPT_VRAM_SLOTS=N`, `STRATA_PARK_VRAM_MIB=N`): move checkpoint/park copies into VRAM stages (while `1.5 GB` stays free) for card-to-card restores on slow PCIe links. |
| `HG_PARK_DISK` / `STRATA_PARK_DISK`, `HG_PARK_DISK_V2`, `_MIB`, `_MIN_FREE_MIB` | Env | Off / `0` / `16384` MiB / `4096` MiB | Self-maintaining content-addressed `16 MiB` salted chunk SSD tier (`ParkDisk v2/v3`). Replaces `--conversation-spill-dir` unless explicitly named. | Set distinct scratch dirs when A/B benchmarking so production `park-disk/` isn't mutated! Boot trim keeps store under `PARK_DISK_MIB` (`65536` on 64 GB hosts). |
| `HG_PARK_DISK_ON_SHUTDOWN`, `HG_PARK_DISK_SHUTDOWN_TIMEOUT_S` | Env (`0\|1` / float) | **`1` (Track 5 ON) / `15.0` s** | On clean `QUIT`/EOF shutdown, flushes un-evicted live + idle-cached conversations through `park_source` into `ParkDisk v2` with dedup check (`contains_exact`). | Set `=0` only for ephemeral test runs. |
| `HG_RESUME_DEEPEST`, `HG_FANOUT_PREFIX_CKPT`, `HG_FANOUT_PREFIX_MIN` | Env (`0\|1` / tokens) | `0` (opt-in) / auto ON if `--prompt-cache >= 2` / `2048` | `HG_RESUME_DEEPEST=1` lets `ParkDisk` beat shallow RAM/slot hits (`min_disk_gain`); `HG_FANOUT_PREFIX_CKPT` auto-splits & checkpoints shared headers `>= MIN` across sibling fan-out streams. | Set `HG_RESUME_DEEPEST=1` explicitly in production multi-turn configs so disk-parked deep prefixes aren't shadowed by shallower caches! |

---

### 2.7 Batch Prefill Slicing, Parallel Execution Stack & Decode SLA Governor

| Parameter | Layer / Type | Default | What It Does | Interactions / Notes |
|---|---|---|---|---|
| `HG_BATCH_PREFILL_SLICE` / `STRATA_BATCH_PREFILL_SLICE`, `HG_BATCH_PREFILL_SLICE_IDLE` | Env (tokens / `0\|1`) | **`0` / `0` (Track 4)** | Caps single-GPU batch prompt-read chunk slice (aligned to 256) to interleave decode steps and lower `BYIELD` threshold while another slot decodes (`_IDLE=1` forces even when idle). | **§248 verdict: keep `0`!** Slicing (`2048`/`4096`) forces extra expert re-streams per boundary (`-21%` to `-57%` prefill & slower mixed decode). **Re-confirmed §258** on the shipping stack (`4096`, C=4 agentic): divergent `-2%`, agentic `+5%` (wave-variance band), `gives way` lines `0` — not a scaling lever. Banner prints on the FIRST prompt read, not at boot. |
| `STRATA_BATCH_CONCURRENT_READ` | Env (`0\|1`) | **unset (off)** | Reads the prompt on its own thread while the batch windows keep running, so decoding slots do not stop for an admission (`run_conc`, one GPU, `--batch` with `--no-prefill-borrow`, no layer split, no images). | **§259 verdict: keep off on 12 GB.** The mechanism works (`70` conc-reads, `1,443` windows ran during reads) but the `--no-prefill-borrow` precondition reserves prompt-buffer VRAM: expert cache `-24%`, decode hit `87.8->82.3%`, prefill `2,243->401 tok/s`, agentic fleet `-21/-28/-27%` (C=1/2/4). Proof line: `read N tokens on a thread of its own in X ms; the slots ran Y windows meanwhile`. |
| `STRATA_BATCH_YIELD_CHUNKS` | Env (int) | `8` (`0` in `cfg-p5-live.json`) | Multi-GPU pipeline batch prompt read chunk yield cadence (`0` = monolithic run). | Keep `0` in canonical single-GPU configs. |
| Linux-CUDA Parallel Stack (`STRATA_CKPT_POOL`, `_READY`, `STRATA_SLOT_CKPT_MOVE`, `STRATA_SLOT_COPY_DIRECT`, `_BATCHSYNC`, `STRATA_BATCH_GDN_GROUPS`, `STRATA_BATCH_ATTN_ROWS`, `STRATA_BATCH_SELF_COMMIT`, `STRATA_QSA_SLOTS`) | Env (`arch_defaults.cpp`) | **Auto ON on Linux CUDA `--batch >= 2`** (and Win `gfx1151`) | Batches checkpoint pooling, direct D2D slot copies, batched sync, GDN groups, QSA multi-row attention, self-commit, and QSA slot execution (**+4% to +8%** at `N >= 4`, §248). | Explicit `=0` disables individual pieces for A/B debugging; keep ON by default. |
| `STRATA_BATCH_QSA_STREAM_OPT` | Env (`0\|1`) | `0` (off) | Optional streamed QSA batch kernel optimization (not in default parallel stack). | **§248 verdict:** neutral-to-negative (`-4%` to `-7%` at `N=4/8`). Keep `0`. |
| `min_stream_tps` / `--min-stream-tps F` / `HG_MIN_STREAM_TPS` | JSON / CLI / Env | `0.0` (throughput mode) | Per-stream decode speed floor (`tok/s`) for the opt-in `DecodeGovernor` SLA controller. | Setting **`> 0` implicitly enables `HG_DECODE_AUTO=1`** unless `HG_DECODE_AUTO=0`. |
| `HG_DECODE_AUTO` (`STRATA_DECODE_AUTO`), `HG_HIT_FLOOR_PCT`, `HG_COHORT_QUANTUM_MS`, `HG_DECODE_INIT_N`, `_EVAL_WINDOWS`, `_GRACE_WINDOWS`, `HG_DECODE_AFFINITY`, `_MAX_WAIT` | Env | `off` / `86.0%` / `2000 ms` / `4` / `4` / `3` / `off` / `2` | Adaptive decode-width governor (`DecodeGovernor`): rotates cohorts across `--batch` slots, clamps active width on routed expert hit `< 86%` or `< min_stream_tps`, skips `grace` cold windows after rotation, and packs shared-prefix siblings (`AFFINITY`) with wait aging. | Explicit `HG_DECODE_AUTO=0` disables even if `--min-stream-tps > 0`. |

---

## Part 3 — Critical Parameter Interactions, Overrides & Conflicts Matrix

| When You Configure... | What Happens Automatically | Why / How to Override Correctly |
|---|---|---|
| `--kv-resident 20480` on a 12 GB GPU (`--batch 8`) | `vram_fit.py` **silently shrinks it back to `8192`** at startup | Pin `["--kv-resident", "20480"]` in **`user_args`** (`kv_fixed = "--kv-resident" in user_args`), and raise `STRATA_COW_SLOT_CELLS=20480` + `STRATA_COW_ARENA_FLOOR=10240`. *(Note: reduces `vram_cap` `3 -> 2` on 12 GB.)* |
| `--kv-resident` set in `args` only | `vram_fit.fit_start()` may step it down on a tighter card while `STRATA_COW_SLOT_CELLS` / `ARENA_FLOOR` stay fixed (window/arena mismatch) | The shipped `v0.0.2` configs pin `["--kv-resident", "8192"]` in `user_args` (§255/§257); keep `SLOT_CELLS` equal and `ARENA_FLOOR` at ~`2 × win` whenever the window changes. |
| `parallel: 8` (`--batch 8`) with `drafting: "auto"` | `drafting.apply()` **strips DFlash2** and falls back to MTP (`or off` if `"mtp": false`) | Explicitly set `"drafting": "dflash2"` in JSON (with `"--draft-fallback", "none"`) to run batched DFlash2 (`STRATA_BATCH_DF2=1`). |
| `"mtp": false` AND `"drafting": "mtp"` or `"dflash2"` | Explicit `"drafting"` (non-`auto`, non-`off`) overrides older `"mtp": false` | Set `"drafting": "off"` to run zero drafters while preserving suffix prompt-lookup (`--spec`). |
| `--draft dflash2` + `--draft-fallback mtp` (or `--draft auto`) | Loads **both** DFlash2 AND MTP weights (+502 MiB VRAM over MTP alone) | On 12 GB GPUs, always use `--draft-fallback none` when testing DFlash2 so MTP's ~835–1,082 MiB stays free for `ExpertCache`. |
| `--draft dflash2` + `--spec-min-p` | `--draft-conf` replaces `--spec-min-p`; `drafting.py` computes `--draft-conf` (`0.35..0.8`) and `--spec` (`6`/`8`) from slots | Put custom `--spec` and `--draft-conf` in `user_args` so `drafting.apply()` preserves them. |
| `--pcie-frac 0.5` with `--batch 8` | Bypasses `STRATA_PCIE_FRAC_BATCH_MAX=0.25` completely | Remove `--pcie-frac` from `args` (let PcieAuto + `0.25` batch cap govern), or set `--pcie-frac 0.25`. |
| `--adapt-async 1` | Disables `STRATA_ADAPT_FETCH=2` and `STRATA_ADAPT_OVERLAP` | Expected (`arena: copy-in only` runs between verify windows). Use `--adapt-async 0` only when deterministic bit-exactness is needed. |
| `HG_UNIFIED_POOL=1` (with `STRATA_COW_ARENA_ELASTIC=1`) | Forces `STRATA_COW_ARENA_BANK_MIB` to `-1` (freed VMM chunks return directly to CUDA); makes `STRATA_COW_CACHE_FUND=1` unnecessary; disables if `--kv-grow` is on | Set `STRATA_COW_ARENA_BANK_MIB` explicitly (`!= 0`) only if testing arena chunk hoarding. Set `HG_UNIFIED_POOL=0` to return `ExpertCache` to static `cudaMalloc` (turns off `cow_lend`/`cow_reclaim`). |
| `STRATA_COW_ARENA=1` with `--kv fp16` or `--kv-resident 0` | **Silently ignored** (requires streamed INT8 KV!) | Must pair `STRATA_COW_ARENA=1` with `--kv int8` AND `--kv-resident > 0`. |
| `STRATA_COW_SHARED=1` (mistaken for boolean!) | Reserves only **1 page/layer** (broken/trivial); requires **slot count** like `2048` or `4096` and `STRATA_COW_ARENA=1` | Keep `STRATA_COW_SHARED=0` on 12 GB GPUs (§248/§249 showed CoW fork + `JOIN_HH` already handles fan-out and `2048/4096` costs 138–190 expert slots and hurts multi-stream speed). |
| `STRATA_SLOT_KV_GROW=1` without `STRATA_SLOT_DETACH_MS > 0` (or with layer split / `STRATA_PIPED_MTP`) | **Silently disabled** at boot; all `--batch` slots pre-allocate full buffers (`~960` expert slots left instead of `~3,689`!) | Always verify boot log prints `7 unattached at boot` and keep `STRATA_SLOT_DETACH_MS=15000` (single GPU, no `STRATA_PIPED_MTP`). |
| `HG_IDLE_DETACH_TICK=1` (Track 3) with `STRATA_SLOT_DETACH_MS=0` or solo mode | Does nothing (unarmed) | Requires `STRATA_SLOT_DETACH_MS > 0` and `--batch >= 2` to auto-detach & reclaim `ExpertCache` during quiet idle periods. |
| `--batch-groups > 1` (`--batch-groups auto`) | **Disables `--batch-mtp` and `STRATA_BATCH_DF2`** | Keep single GPU or `--batch-groups 1` if testing batched speculation. |
| `HG_EXPERT_FLOOR_SLOTS > 0` | Overrides `HG_EXPERT_KNEE_PCT` completely | Leave unset (`86%` knee / `~3,134` slots) on 12 GB cards (§248 showed deeper floors `2400`/`1850` reduce `N=8` throughput). |
| `--conversation-cache-mib 8192` without `--conversation-cache-min-tokens` | `server.py` automatically injects `--conversation-cache-min-tokens 1024` | Pass explicit `--conversation-cache-min-tokens 0` in `args`/`user_args` to override. |
| `STRATA_PARK_DISK=/path` | Disables upstream `--conversation-spill-dir` (unless explicitly passed) | Intended; prevents duplicate/competing SSD spill stores. |
| `--peer-device` with `--layer-split` or `--expert-cache-device1..3` | Mutually exclusive multi-GPU strategies | Pick one multi-GPU topology (`--layer-split`, `--peer-device`, or `--expert-cache-device1..3`). |
| Linux CUDA `--batch >= 2` | `arch_defaults.cpp` auto-enables 9 parallel batch env vars + `STRATA_GDN_TC=1` / `CONVL2=2` | Explicitly export `=0` on any individual variable to A/B disable it. |

---

## Part 4 — Recommended 12 GB Profiles (`Qwen3.8-Flash-Next IQ3_XXS`, 60+ GiB RAM)

| Profile | Target Workload | Key Settings | Verified Behavior (`§250–§254`) |
|---|---|---|---|
| **Canonical Multi-Stream `v0.0.2` (`opt-d-f16-nocoal` — Default Shipped)** | Mixed, divergent & shared-prefix multi-agent fleets (`C = 1..8`) | `parallel: 8` (`--batch 8`), `drafting: "off"`, omit `--pcie-frac` (batched `0.25` cap), `--kv int8`, `--kv-resident 8192` pinned in `user_args`, `STRATA_IDX_POOL_F16=1`, `STRATA_ADMIT_SHORT_FIRST=8192` (config `env` arms it now, §255), `HG_RESUME_DEEPEST=1`, `STRATA_COW_ARENA=1`, `STRATA_COW_SLOT_CELLS=8192`, `STRATA_COW_ARENA_FLOOR=4096`, `STRATA_COW_ARENA_SLOTS=34816` (explicit demand, no engine raise), `STRATA_COW_ARENA_ELASTIC=1`, `STRATA_COW_SHARED=0`, `HG_UNIFIED_POOL=1`, `STRATA_AUTO_BATCH=1`, `STRATA_SLOT_KV_GROW=1`, `STRATA_SLOT_DETACH_MS=15000`, `HG_IDLE_DETACH_TICK=1`, `HG_HOST_KV_DEMAND=1`, `HG_PARK_COW=1`, `STRATA_PARK_DISK=park-disk`, `HG_PARK_DISK_MIB=65536`, `HG_PARK_DISK_V2=1`, `HG_BATCH_PREFILL_SLICE=0` (no `STRATA_COALESCE_*`) | **`3,809` boot expert slots** (`315.73 MiB/slot`, `vram_cap=4`, `0.19 GiB` host KV/slot), **0 HTTP `503`s**, **0** cross-stream bleed, **`94.1–99.3 tok/s` pure batch decode**, divergent `65.7 / 85.2 / 80.4 / 68.7` (`N=1/2/4/8`), agentic `C=4` **`43.1 tok/s`** (`88.6 s` wall, T2-4 TTFT `2,785 ms`, `-82%` vs control) (§252–§253). §255 wrapper fixes (cfg-env lift, park stack, explicit arena) proven live at `6144` in §256 arm F — window-independent, retained. |
| **Max-Slots / Light-Concurrency window (`--kv-resident 6144` — Opt-in)** | `C <= 2` fleets on 12 GB that want the largest expert cache | Same as shipped, but `--kv-resident 6144` pinned, `STRATA_COW_SLOT_CELLS=6144`, `STRATA_COW_ARENA_FLOOR=3072`, `STRATA_COW_ARENA_SLOTS=27648` | §256 arm F: **`3,867` boot slots** (`295.00 MiB/slot`, `vram_cap=5`), agentic `C=1` `46.4` / `C=2` **`49.1`** (`+16%` vs `8192`), divergent `N=8` `70.8` (`+3.1%`), pure decode `94.2`. **Trade-off (§256):** `C=4` fleet `-15.8%` (`36.3`, `dec 15.0`, `fill 0.60`) with `27` KV-tail `OVERFLOW` — the window sizes the ACTIVE KV streaming tail; the park tiers do not serve it. |
| **Solo / Light-Concurrency (`C <= 2`) DFlash2 (`opt-e-f16-df2solo` — Opt-in)** | Users mostly running `1`–`2` concurrent streams who prioritize solo decode speed | Same as shipped `v0.0.2` default, plus `"drafting": "dflash2"`, `STRATA_BATCH_DF2=0`, and pinned `user_args`: `["--draft", "dflash2", "--draft-model", "<pack>/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack", "--draft-fallback", "none", "--mtp-draft-vocab", "<repo>/terminal/data/draft_vocab.bin", "--spec", "6", "--draft-conf", "0.8", "--kv-resident", "8192"]` | Field-best solo decode (`N=1` **`74.9`**, `+14.0%`; `C=1` decode **`80.3`** / per-stream **`85.4`**, `76.7%` accept) and field-best `C=2` fleet (`44.5`). **Trade-off (§254):** costs `462` expert slots (`3,347` vs `3,809`) so `C=4` agentic drops to `27.8 tok/s` (`118.4 s`, `3× 503`s). |
| **Long-Context Solo Coding (`--kv-resident 20480`)** | Single-agent 16K–32K coding loops (`C = 1..2`) | Pin `--kv-resident 20480` in `user_args` + `STRATA_COW_SLOT_CELLS=20480`, `STRATA_COW_ARENA_FLOOR=10240`, `--batch 2` (or `8`) | Halves solo 16K–22K KV RAM reads (`2.19 -> 0.84 GiB`) with zero `OVERFLOW` up to `20K` cells (§250); drops `vram_cap` by `1` under `--batch 8`. |
