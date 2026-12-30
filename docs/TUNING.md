# HydraGen `v0.4.5` Tuning & Configuration Reference

## 1. Automatic Concurrency Batching (Only `--max-context` Required)

HydraGen is designed so you do **not** have to hand-tune fixed batch sizes for your GPU:

- Set **`--max-context`** (e.g., `131072`) to match your target conversation length.
- Leave **`--batch auto`** enabled (the default). At startup and at every admission boundary, the engine automatically sizes safe concurrency up to 16 active slots from the GPU's live VRAM and expert-tier footprint, guards bulk-prefill headroom (512 MiB), coalesces arriving prefills (`HG_COALESCE_PREFILL=4`), switches to 2-lane graphed ping-pong decode at `C >= 4`, spills cold active KV to deduplicated host RAM (`BasinKV`), checkpoints & restores hybrid VRAM+host prefixes past 24K (`>99%` warm reuse to 128K), parks idle sessions (`StateIOService`), and engages the `server.py` lock-step `engine_full` FIFO queue latch before returning HTTP `429`/`503` backpressure when truly saturated.

Configuration precedence for all knobs:

```text
CLI flag  >  HG_<NAME> environment variable  >  shipped default
```

Boolean `HG_*` knobs treat any non-`'0'` value as ON and `'0'` as OFF, so an explicit `=0` always disables a default-ON feature.

---

## 2. Shipped `v0.4.5` Default Posture

| Knob | Default (`v0.4.5`) | Effect |
|---|---|---|
| `--batch` | `auto` | Automatic concurrency batching up to 16 slots driven by `--max-context` and live VRAM headroom (with `server.py` `engine_full` FIFO queue latch, auto-scaled `--prefix-cache-entries >= max(16, batch_slots)`, and HTTP `429`/`503` backpressure on overload). Pass a numeric `--batch N` to pin a fixed slot count. |
| `--prefill-chunk` | `7168` | Default bulk-prefill chunk width (~2k tok/s on 12 GB); engages `BulkPrefillPass` automatically without needing an explicit flag. |
| `HG_PINGPONG` | `1` (`HG_PINGPONG_MIN_T=4`) | 2-lane CUDA-graphed ping-pong decode for windows with width ≥ 4 (never splits `C=1..3`). |
| `HG_COALESCE_PREFILL` | `4` | Coalesces up to 4 concurrent prompt prefills into a shared wave. Set `0` or `1` to disable. |
| `HG_STATE_IO` | `1` | Enables `StateIOService` host parking tier (2,048 MiB default). Disk spilling activates only when `--park <dir>` (or `HG_PARK_DISK`) is also configured. |
| `HG_BASINKV` | `1` | Enables active-stream KV spill to host RAM (`HG_BASINKV_HOST_MIB=2048`) with **adaptive byte-budget thresholds** (`16,384 / 24,576` on 12 GB `Flash-Next`, `40,960 / 61,440` on 24 GB, auto-scaled for denser/looped KV; explicit `HG_BASINKV_HOT_TOKENS` / `HG_BASINKV_SPILL_AFTER` always win). |
| `HG_PARK_WRITE_THROUGH` | `0` | `--park` disk persistence defaults to lazy write-back (flushes on RAM eviction and clean shutdown for `0 B` transient SSD TBW). Set `=1` for immediate write-through. |
| `HG_COMMIT_GRAPH` | `1` | Enables `M8` `S2` GDN commit CUDA graphs during speculative decoding (`0` restores eager commit). |
| `HG_M9B_BASIN_DEDUP` | `1` | Content-addressed refcounted `BasinKvHostArena` dedup across concurrent shared-prefix streams (18–36× D2H reduction, ~4× active-spill host RAM savings). Set `=0` to disable. |
| `HG_M9B_BASIN_CKPT` | `1` | Hybrid VRAM+host prefix checkpointing past 24K (prices only hot VRAM pages against `--prefix-cache-tokens`, unlocking >99% warm reuse to 128K). Set `=0` to disable. |
| `HG_M9B_BASIN_HYBRID_RESTORE` | `1` | Direct `BasinKV` ↔ `StateIOService` host/disk spill and hybrid hot-VRAM + host-arena restore across evictions and `--park` cold boots. Set `=0` to disable. |
| `HG_V021_PF_STAGE_BASIN` | `1` | Single-layer `BasinKV` H2D staging into idle `ST_QSA` transient VRAM slack during `bulk_prefill` (`+30.6%` 64K / `+50.2%` 126K cold prefill, `-39.6%` 64K warm TTFT, `+0 MiB` VRAM, bit-exact). Set `=0` to restore un-staged PCIe reads. |
| `HG_HOST_EXPERT_MODE` | `arena` | Full host-RAM expert arena. `hybrid` caps pinned RAM via `HG_HOST_EXPERT_PIN_MIB` and streams cold experts via mmap; `mmap` streams experts from the mapped model file with zero pinned RAM and no `HG_HOST_EXPERT_PIN_MIB`. The `v0.3.3` configurator auto-selects `mmap` below 24576 MiB of host RAM and keeps `hybrid` at or above 24576 MiB for both the 35B and 100B tiers (Host-RAM Expert Tier Auto-Selection Law below). |
| `HG_SPECPILOT` | `0` | Opt-in SpecPilot speculative controller (OFF by default). |
| `--pool-affinity` / `HG_POOL_AFFINITY` | `auto` | P-core placement on hybrid CPUs (e.g., Intel 12th-14th gen); identical to `all` on uniform CPUs (e.g., AMD Ryzen). On hybrid CPUs with more E-cores than P-cores under default `auto` affinity without explicit `--pool-threads` or `HG_POOL_AFFINITY`, `HG_POOL_HYBRID_ECORES` automatically recruits E-cores via `PoolAffinity::All`. |
| `HG_POOL_HYBRID_ECORES` | `1` (`auto`) | When `1`/`auto`, automatically recruits E-cores (`PoolAffinity::All`, `out_nw = 0`) on hybrid CPUs where `e_cores > p_cores` under default `Auto` affinity without explicit `--pool-threads` or `HG_POOL_AFFINITY`. Set `HG_POOL_HYBRID_ECORES=0` (or `off`/`false`/`no`) to stay P-core only. |
| `--threads` / `HG_POOL_THREADS` | `auto` (`0`) | Resolves to `max(1, p_cores - 1)` on hybrid CPUs under `auto`/`p-cores`, or `11` on uniform CPUs. |
| `HG_RANK_MAJOR_TIER` | `1` | Enables rank-major water-filled interleaved `ExpertCache` ownership (`M19-R`). Set `0` to restore legacy contiguous layer-major layout. |
| `HG_USAGE_OVERRIDE_PROFILE` | `1` | Allows matured `expert-usage.bin` to override `--expert-profile` at startup (`M19-R`). Set `0` to keep the static profile. |
| `HG_USAGE_OVERRIDE_MIN_WINDOWS` | `64` | Minimum recorded usage windows required before `HG_USAGE_OVERRIDE_PROFILE` overrides `--expert-profile` (clamped `>= 1`). |
| `HG_PCIE_WDDM_AUTO` | `0` | On Windows WDDM (`dprop.tccDriver == 0`), `--pcie-frac auto` defaults to inert (`0 B` staging). Set `1` to opt in to WDDM PCIe auto-share. |
| `--state-io-host-mib` / `HG_STATE_IO_HOST_MIB` | `2048` (`auto` in `balanced`/`high-speed`) | Controls `StateIOService` host RAM tier budget. Passing `auto` seeds from host RAM minus expert arena and dynamically recalibrates from OS `MemAvailable`/`ullAvailPhys` (up to `16,384 MiB` on `< 90 GB` hosts and `24,576 MiB` on `>= 90 GB` hosts, shrinking immediately on pressure down to `1,024 MiB` with coherent disk eviction); explicit numeric MiB remains strictly fixed. |
| `HG_STATE_IO_MIN_FREE_RAM_MIB` | `8192` | Minimum free host RAM reserve floor (MiB, clamped `[1024, 65536]`) honored by `--state-io-host-mib auto` runtime elasticity (`M19-S`). |
| `HG_CONCURRENT_PREFILL_CHUNK_TOKENS` | `auto` (`-1`) | Caps `BulkPrefillPass` chunk rows to `4,096` on `< 15,500 MiB` GPUs when `active_non_hold >= 2` while leaving solo runs and `>= 15,500 MiB` GPUs untouched (`0`/`off` disables; explicit integer clamped `[256, 65536]`). |
| `HG_PF_TIER_KEEP_MIB` | `auto` | Keeps `4086` MiB on ≤ 8 GiB expert tiers (12 GB cards); on > 8 GiB tiers (24 GB+ cards) borrows only the exact pass footprint so warm expert slots stay resident. |

### Minimal / Fixed-Slot Diagnostic Mode

To run with fixed concurrency and all automatic concurrency features disabled (useful for A/B diagnostics):

```bash
HG_PINGPONG=0 HG_COALESCE_PREFILL=0 HG_STATE_IO=0 HG_BASINKV=0 \
  .venv/bin/python engine/serve/server.py --engine hydragen --config <cfg.json>
```
(with `"--batch", "4"` in `args`).

---

## 3. Recommended Hardware Profiles

### Profile A — 12 GB NVIDIA GPU + 64 GB+ Host RAM (Reference: RTX 3080 Ti)

Use the shipped `v0.2.2` defaults directly:
- `--max-context 131072 --batch auto --vram-reserve-mib 1536`
  (`--prefill-chunk 7168`, auto `--prefix-cache-entries=16`, `HG_M9B_BASIN_DEDUP/CKPT/HYBRID_RESTORE=1`, and `HG_V021_PF_STAGE_BASIN=1` are all default-ON in `v0.2.1+`; `1536` is the certified 12 GB reserve.)
- `HG_HOST_EXPERT_MODE=arena` (default)
- Optional disk parking for deep fleets: `--park ./park-disk --park-budget 68719476736` (64 GiB)

### Profile B — 24 GB NVIDIA GPU + Hybrid Desktop CPU (Reference: RTX 3090 + i7-14700K)

All major optimizations engage automatically in `v0.2.0`:
- Demand-aware `HG_PF_TIER_KEEP_MIB` automatically retains warm expert slots during chunked prefills instead of unmapping the entire tier tail.
- `--pool-affinity auto` + `--threads` auto-sizing automatically pins CPU fallback workers to pure physical P-cores (`7` workers on an 8P+12E CPU). Check stderr at startup for:
  `hydragen pool: workers=7 affinity=auto hybrid=1 (p=8 e=12)`
- Add DFlash2 speculative decoding for interactive single-stream and low-concurrency speed:
  `--draft dflash2 --draft-model <path-to-dflash2-pack> --spec 4`
- Measured `v0.1.0` recommended posture for this box (live RTX 3090, Qwen3.8-Flash-Next-IQ3_S):
  `--tier-mib 16384 --vram-reserve-mib 1536 --draft dflash2 --spec 6 --draft-conf 0.50`
  (auto tier-keep + hybrid pool threading certified on this geometry: 265x KV refill, 7 pool workers, C=1 ~55.8 tok/s with DFlash2 — see `docs/reports/report-m6-windows.md`)

### Profile C — Constrained Host RAM (32 GB–48 GB) or Multi-Service Host

Switch the host expert tier from full `arena` to `hybrid` (pinned-hot complement + mmap-cold file reads):

```json
"env": {
  "HG_HOST_EXPERT_MODE": "hybrid",
  "HG_HOST_EXPERT_PIN_MIB": "24576"
}
```

- Cuts anonymous host RAM usage per serve process dramatically (~15–16 GiB non-reclaimable savings vs full arena on IQ3_XXS) while keeping bit-exact outputs (`0.000e+00` max diff).
- Tune `HG_HOST_EXPERT_PIN_MIB` to leave comfortable headroom for OS page cache, `StateIOService`, and `BasinKV`.

### Host-RAM Expert Tier Auto-Selection Law (`v0.3.3`)

The configurator (`install.sh` / `install.ps1`) picks the host expert tier from the detected host RAM. The law is the same for the 35B tier (`Qwen4-35B-A3B`) and the 100B-class tier (`Qwen3.8-Flash-Next`):

- **Host RAM below 24576 MiB:** the configurator auto-selects `HG_HOST_EXPERT_MODE=mmap`. The `mmap` tier reads the experts from the mapped model file with zero pinned RAM, and no `HG_HOST_EXPERT_PIN_MIB` is set — there is no pinned complement to cap.
- **Host RAM at or above 24576 MiB:** the configurator keeps `HG_HOST_EXPERT_MODE=hybrid` (pinned-hot complement + mmap-cold tail) for both the 35B and 100B tiers.

An explicit `HG_HOST_EXPERT_MODE` in `hydragen.json`'s `"env"` block overrides the configurator's pick (precedence: CLI flag > `HG_*` env > shipped default, as above).

---

## 4. Key `hydragen_serve` CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--gguf <path>` | — | Direct GGUF model path (`M10-A2` / `v0.3.1`): loads single-shard or multi-shard GGUFs (including published 2-shard `unsloth/Qwen4-35B-A3B-GGUF`, auto-discovering all split shards, the PLE shard, and embedded `qwen4` tokenizer) with zero offline `--pack` conversion. |
| `--pack <dir>` | — | Built model pack directory (dense weights + tokenizer; alternative to `--gguf`). |
| `--native <gguf>` | — | Native routed-expert GGUF shard (`00001-of-00002`, used with `--pack`). |
| `--ple-gguf <gguf>` (`--ple`) | — | PLE / n-gram GGUF shard (`00002-of-00002`, streamed from disk). |
| `--expert-profile <bin>` | — | Initial expert routing heat profile (`engine/data/expert-profile.bin`). |
| `--max-context <N>` | `131072` | Maximum per-stream context length (tokens, floor 512). |
| `--batch <auto\|N>` | `auto` | Dynamic admission (`auto`, up to 16 slots) or fixed slot count `1..16`. |
| `--vram-reserve-mib <MiB>` | `512` | VRAM headroom reserved outside the expert/KV pools (aliases: `--reserve`, `--reserve-vram-mib`). |
| `--tier-mib <MiB>` | auto | Override VRAM expert cache size in MiB. |
| `--pool-affinity <mode>` | `auto` | CPU expert pool placement: `auto`, `p-cores` (`pcores`), or `all`. |
| `--threads <N>` | auto | Explicit CPU expert pool worker count (`>= 1`). |
| `--drafter <mode>` (`--draft`) | off | Speculative drafter mode: `dflash2`, `ngram` (`0 MiB` VRAM, model-agnostic), `hybrid` (tiered `ngram` + `dflash2`), `auto` (model-variance-aware: `hybrid` when compatible `--draft-model` is supplied, else zero-VRAM `ngram`), or `none`. |
| `--draft-model <path>` | — | DFlash2 draft model pack (alias: `--dflash2-gguf`). |
| `--draft-vocab <path>` | auto (`>=16 GB`) | Optional `S1` pruned draft vocabulary table (alias: `--mtp-draft-vocab`; auto-discovered on `>= 16 GB` GPUs, opt-in on `12 GB`, `"none"`/`"0"` disables). |
| `--loop-schedule <spec>` (`--layer-schedule`) | identity | `M12-A` looped-core execution schedule (e.g., `0..5:1,6..17:3,18..23:1`; env fallback `HG_LOOP_SCHEDULE` / `HG_LAYER_SCHEDULE`). |
| `--lora <name>=<gguf>` | — | `M12-B` repeatable GPU LoRA adapter registration (routed per HTTP request via `"lora": "<name>"`). |
| `--visit-lora <spec>` | — | `M12-B` per-visit LoRA overrides for looped cores (e.g., `16..19:lora1,20..23:lora2`; env fallback `HG_VISIT_LORA`). |
| `--spec <K>` | `6` | Speculative verify window cap (`1..8`; commonly `4`). |
| `--draft-conf <P>` | `0.0` | Cumulative confidence cutoff for draft truncation. |
| `--park <dir>` | -- | Cross-boot disk parking directory (active when `HG_STATE_IO=1`). In `v0.4.2`, `StateIOService::index_park_dir()` uses metadata-first scanning (`0`-`fopen` page scan + 1-page manifest spot-check) for fast startup on populated `--park` trees (Linux ext4 and Windows NTFS). |
| `--park-budget <bytes>` | `0` | Disk parking budget in bytes (`0` = unbounded). |
| `--park-min-tokens <N>` | `1024` | Minimum prefix boundary depth eligible for disk spill. |
| `--prefix-cache-depth <N>` | `3` | Cached page boundaries retained per conversation (`--no-prefix-cache` disables). |
| `--pcie-frac <f>` | — | Opt-in PCIe expert share fraction during decode. |
| `--no-residency` | off | Disable async adaptive VRAM expert residency swaps. |

---

## 5. Key `HG_*` Environment Variables

### Engine (`hydragen_serve`)
- **Concurrency & Scheduling:** `HG_PINGPONG`, `HG_PINGPONG_MIN_T`, `HG_COALESCE_PREFILL`, `HG_COALESCE_DEFER`, `HG_COALESCE_DEFER_MS`, `HG_COALESCE_DEFER_TOKS`, `HG_ADMIT_MIN_TIER_MIB`, `HG_BULK_MIN_FREE_MIB`, `HG_SCHED_PREFILL_SHARE`.
- **Memory & Caching:** `HG_BASINKV`, `HG_BASINKV_HOST_MIB`, `HG_BASINKV_HOT_TOKENS`, `HG_BASINKV_SPILL_AFTER`, `HG_M9B_BASIN_DEDUP`, `HG_M9B_BASIN_CKPT`, `HG_M9B_BASIN_HYBRID_RESTORE`, `HG_STATE_IO`, `HG_PARK_DISK`, `HG_HOST_EXPERT_MODE`, `HG_HOST_EXPERT_PIN_MIB`, `HG_HOST_EXPERT_HEADROOM_MIB`, `HG_PF_TIER_KEEP_MIB`, `HG_TIER_MIB`, `HG_TIER_RESERVE_MIB`, `HG_HYBRID_SHRINK_GUARD_MIB` (default `2048`, `hybrid` only: MiB of elastic VRAM tail reserved so a shrink or a `bulk_prefill` borrow cannot strand its hot experts outside the pinned complement; `0` = today's behaviour), `HG_PARK_PAGECACHE_ISOLATION` (default `0`, Linux only: `1` releases a `--park` artifact's page-cache pages after the write is flushed and synced, so spills cannot crowd the arena into swap; the read path is deliberately untouched).
- **CPU Pool, Speculation & Adapters:** `HG_POOL_AFFINITY`, `HG_POOL_THREADS`, `HG_POOL_HYBRID_ECORES` (default `1`/`auto`: recruits E-cores via `PoolAffinity::All` on hybrid CPUs with `e_cores > p_cores` under default `Auto` affinity without explicit `--pool-threads` or `HG_POOL_AFFINITY`; set `0`/`off`/`false`/`no` to stay P-core only), `HG_SPECPILOT`, `HG_SPECPILOT_MAX_T`, `HG_SPEC_GRAPH`, `HG_COMMIT_GRAPH`, `HG_DRAFT_VOCAB`, `HG_MTP_MAX_STEPS` (`auto` default: `2` when MTP experts are host-resident, `3` when VRAM-resident; explicit integer clamped `[1, 7]`), `HG_HYBRID_NGRAM_MIN_MATCH` (default `3`, minimum n-gram match for async neural consensus), `HG_HYBRID_NGRAM_SKIP_MIN` (default `8`, minimum verbatim match length to skip neural draft launch; `0` = always require consensus), `HG_DEC_GRAPH`, `HG_PARK_WRITE_THROUGH`, `HG_LOOP_SCHEDULE`, `HG_LAYER_SCHEDULE`, `HG_VISIT_LORA`.
- **Residency & Diagnostics:** `HG_RESIDENCY`, `HG_RES_ASYNC`, `HG_RES_ADAPT_LAW`, `HG_RANK_MAJOR_TIER` (default `1`: rank-major water-filled interleaved `ExpertCache`), `HG_USAGE_OVERRIDE_PROFILE` (default `1`: matured `expert-usage.bin` live profile override), `HG_USAGE_OVERRIDE_MIN_WINDOWS` (default `64`, clamped `>= 1`: minimum windows for override), `HG_PCIE_WDDM_AUTO` (default `0`: opt-in PCIe auto-share on Windows WDDM), `HG_DECODE_TELE`, `HG_SERVE_TRACE`.

### HTTP Server (`engine/serve/server.py`)
- **Admission & Coalescing:** `HG_COALESCE_PREFILL`, `HG_COALESCE_WAIT_MS`, `HG_COALESCE_BURST_MS`, `HG_COALESCE_TOKENS`, `HG_ADMIT_SHORT_FIRST`, `HG_ADMIT_MAX_WAIT_S`.
- **Operations & Security:** `HG_API_KEY`, `HG_ALLOWED_HOSTS`, `HG_ENGINE_NICE`, `HG_HTTP_BACKLOG`, `HG_MAX_BODY_MIB`, `HG_STREAM_WRITE_TIMEOUT_S`, `HG_ENGINE_READY_S`, `HG_ENGINE_STALL_S`, `HG_REPLICA_SHARED_ARENA`.

---

## 6. Host Environment Doctor (`engine/tools/configure.py --check-env`)

v0.3.4 C9 adds a purely advisory host check: `python engine/tools/configure.py --check-env`
(alias `--doctor`) runs five probes over the host the engine would boot on and prints one JSON
report on stdout; human-readable warning lines go to stderr, so installer captures such as
`--park-budget` keep seeing pure stdout. The doctor **never blocks**: exit status is always 0, a
probe whose tool or `/proc` path is missing reports a skip, and posture comes from the config's
env map overlaid on the process environment. Honoured flags: `--config`, `--park-dir` (legacy
`--park` config entries are used when no explicit park dir is given), `--gpu`, `--vram-mib`,
`--platform`, `--ram-mib`.

| Probe id | Fires when | Remediation it suggests |
| --- | --- | --- |
| `btrfs_park_cow` | the park dir sits on a btrfs mount, so every park write is copy-on-write | move the park dir off CoW, or `chattr +C` it before first park |
| `linux_memlock_low` | soft `RLIMIT_MEMLOCK` is below 2 GiB while the arena/StateIO pinned posture is live (engine keeps StateIO pinned at the 2,048 MiB host tier) | `LimitMEMLOCK=infinity` in the service unit, `ulimit -l unlimited`, or `--ulimit memlock=-1` in containers; or opt out of pinning with `HG_PF_PINRING=0` |
| `linux_swap_pressure` | swap devices are active **and** `vm.swappiness` ≥ 60 while the host pins | `sysctl vm.swappiness=10` or disable swap while serving; `HG_PARK_PAGECACHE_ISOLATION=1` keeps park spills out of the page cache |
| `gpu_persistence_mode_off` | `nvidia-smi` reports persistence mode Disabled/Off for the served GPU index | `nvidia-smi -pm 1` or run `nvidia-persistenced` |
| `windows_commit_headroom` | the Windows commit limit is below RAM + `HG_HOST_EXPERT_PIN_MIB` | grow the paging file to at least RAM + the host pin, lower `HG_HOST_EXPERT_PIN_MIB` / `HG_HOST_EXPERT_HEADROOM_MIB`, or switch `HG_HOST_EXPERT_MODE` to `mmap` |

Every warning entry carries `id`, `severity`, `summary`, and a non-empty `remediation`; the report
also lists `clear` and `skipped` probe ids. All five conditions are graded offline by
`engine/serve/test_v034_configure_env_doctor.py`, which injects the probe list and every host
read, so the tests need no GPU, no root, and no `nvidia-smi`.

---

## 7. `v0.4.0` Structural Profiles & Two-Track Tuneup (`M19-2`)

`tuneup.sh` (Linux) and `tuneup.ps1` (Windows) enforce a strict two-track separation between
unprivileged engine tuning and privileged OS remediation:

- **Track 1 — Unprivileged Engine Structural Profile (`[1/2/3/S]`):** Updates `hydragen.json`
  via `engine/tools/configure.py --config <path> --profile <level>` with no root/UAC elevation.
  Three canonical profiles are supported (with short aliases `precision` and `speed`):
  - `high-precision`: conservative precision posture (e.g. `k8v8`/`int8` KV, exact defaults).
  - `balanced`: recommended default balancing throughput, concurrency, and precision.
  - `high-speed`: aggressive throughput posture using quantized KV (`k8v4`/`q4` where supported)
    and auto-tuned scheduling/speculation.
- **Track 2 — Privileged Host OS Tuning (`[A/M/S]`):** Runs `configure.py --check-env` (12 probes)
  and emits a minimal, idempotent remediation plan for only the warnings detected on the current
  host: **`[A]`** apply via `sudo`/UAC, **`[M]`** print manual admin commands with zero elevation,
  or **`[S]`** skip.

Key flags (Linux / PowerShell):

| Linux Flag | PowerShell Flag | Purpose |
|---|---|---|
| `--profile high-precision\|balanced\|high-speed` | `-Profile high-precision\|balanced\|high-speed` | Apply a Track 1 structural profile to `hydragen.json`. |
| `--engine-only` | `-EngineOnly` | Run Track 1 only; skip Track 2 OS check, prompt, and elevation. |
| `--os-only` | `-OsOnly` | Run Track 2 OS tuning only; leave `hydragen.json` untouched. |
| `--os-tuneup auto\|print\|skip` | `-OsTuneup auto\|print\|skip` | Non-interactive Track 2 policy for installers and automation. |
| `--print-os-commands` | `-PrintOsCommands` | Print detected manual admin commands and exit without elevating. |

**Capability gating:** `configure.py` probes host capabilities before writing profile overrides:
- **`lock_mem_ok`:** features requiring pinned/locked host memory are enabled only when the host
  memlock limit allows them; otherwise `hydragen.json` stays safely capability-gated.
- **`cpu_threads >= 24`:** `HG_POOL_AUTO_TASKS` is gated to hosts with at least 24 CPU threads so
  smaller 12/16-core desktops keep exact `3 * threads` behavior without extra scheduling overhead.

---

## 8. Quantized Paged KV Cache (`M14`)

HydraGen `v0.4.0` supports split-plane quantized paged KV cache with bit-exact FP16 reference
parity and multi-session capacity expansion:

- `--kv int8` (K8V8): default balanced quantized paged KV cache.
- `--kv k8v4`: opt-in asymmetric 8-bit keys / 4-bit values for higher concurrent session capacity.
- `--kv q4`: opt-in full-Hadamard 4-bit keys and values for maximum KV density.
- `--gdn-state bf16`: keeps recurrent GDN state in `bf16` while paged attention KV is quantized.

**Lossless routing guarantee:** KV quantization applies strictly to cached attention K/V pages and
introduces **`0` routing approximation** — MoE expert routing decisions remain unquantized.

---

## 9. Zero-Recapture Runtime Auto-Tuners (`M17`, `M19-1`, `v0.4.2` `M19-H`, `v0.4.3` `M19-P`, `v0.4.4` `M19-R` & `v0.4.5` `M19-S`)

All runtime auto-tuners adapt in closed loop without CUDA graph recapture or session teardown:

| Knob | `auto` Behavior |
|---|---|
| `--pcie-frac auto` | Closed-loop, concurrency-gated PCIe expert share during decode (`M17-2` / `v0.4.3` `M19-P` / `v0.4.4` `M19-R`): adds solo speculative-verify (`rows <= 8`) gating, barrier-synced `bw_cpu` calibration, gentle cold-start ramp (`min(0.12, 0.5 * pcie_frac_max_)`, cap `min(0.16, pcie_frac_max_)`), and empirical `ms/row` probe-off IMC contention guard (probes every 4th eligible window while `pcie_off_samples_ < 2`, every 12th thereafter) with fast multiplicative `0.35x` backoff. On Windows WDDM (`dprop.tccDriver == 0`), defaults to `wddm_inert` (`0 B` staging) unless `HG_PCIE_WDDM_AUTO=1` is set. |
| `--specpilot auto` | Dynamic 4-ring `SpecPilot` speculative depth controller (`M16` / `M19-1` / `v0.4.2` `M19-H` / `v0.4.3` `M19-P` / `v0.4.4` `M19-R`): resets solo window across context jumps (`>= 2048` tokens), applies residency/miss-rate-scaled slope and floor, disables solo `sp_cool = 4` lockout, raises the unprobed `C=2` crossover guard from `0.35` to `0.85` on high-VRAM runs, tightens solo bypass to `near_full_vram` (`decode_hit_ewma >= 0.93 && (!sp_pool_ms_seen || sp_pool_ms_per_row_ewma < 1.5)` plus discrete-GPU band `decode_hit_ewma >= 0.82 && sp_pool_ms_seen && sp_pool_ms_per_row_ewma < 2.2`), and widens `max_dw` verify pricing to `(0.08 + 1.60 * (1.0 - decode_hit_ewma)) * max(1.0, w1)`. |
| `--draft-conf auto` | Adaptive cumulative draft confidence cutoff based on live acceptance (`M19-1` / `v0.4.2` `M19-H`): maps `DraftConfAutotuner::scheduler_cum_conf()` into the bounded cumulative floor `[0.12, 0.25]`. |
| `HG_MTP_MAX_STEPS` | `auto` default (`v0.4.2` `M19-H`): caps MTP draft steps to `2` when MTP experts are host-resident and `3` when VRAM-resident. Explicit integer values are clamped to `[1, 7]`. |
| `--residency-epoch auto` | Self-tuning async expert residency adaptation epoch (`M19-1` / `v0.4.3` `M19-P` / `v0.4.4` `M19-R`): honors `Burst 12` / `Normal 32` / `Quiet 64` cadences under default `adapt_law == 1` (gating forced `cadence = 1` on `adapt_law > 0 && !auto_cadence`), boots at `Burst 12` (`eff_max_swaps_ = max(768, 2 * max_swaps_per_epoch)`), applies `1.12x` steady-state hysteresis and `steady_cap = max(16, budget / (2 * max(1, active_concurrency_)))` on non-transition rounds, feeds `slow_ewma_` from `Origin::Window` only under `adapt_law == 1`, scores post-shrink hole-seating candidates with `0.70*u + 0.30*sl`, drains borrowed residency before the first decode step (`pre_decode`), and iterates `layer_slots(L)` under interleaved ownership. |
| `--residency-swaps auto` | Self-tuning per-epoch expert swap budget (`M19-1` / `v0.4.3` `M19-P`): paired with `auto_cadence` steady-state `steady_cap` throttling (bypassed on explicit `break_epoch()` transition refills). |
| `--prefix-cache-tokens auto` | Elastic expert-tier-aware prefix-cache token budget (`M19-1` / `v0.4.2` `M19-H`): resolves `[98,304, 131,072]` (64-token aligned) on 24 GB GPUs at `C <= 2`, honors `basin_spill_after` up to `65,536` on 12 GB `k8v4` (`>= 37,440..65,536`), holds `65,536` / `32,768` at `C == 3`, and shrinks cleanly inside `[16,384, hi_p]` under pressure, eliminating the `16,384` clamp. |
| `HG_QASPLIT_SMIN=auto` | Adaptive minimum slice width for `QaSplit` prefill/decode interleaving (`M13` / `M19-1`). |
| `--state-io-host-mib auto` | Closed-loop OS `MemAvailable`/`ullAvailPhys` `StateIO` host-RAM elasticity (`v0.4.5` `M19-S`): probes at most every `500 ms` on spill/manifest boundaries (zero decode-window polling, zero CUDA graph impact), expands up to `16/24 GiB` with `256 MiB` hysteresis, and shrinks immediately in `64 MiB` steps under RAM pressure with coherent whole-manifest disk eviction. |
| `HG_COALESCE_DEFER=auto` | Adaptive prefill coalescing deferral window (`M19-1`). |
| `HG_POOL_AUTO_TASKS=auto` | Active-pool-thread gated (`v0.4.2` `M19-H`): returns `0` below `16` active pool threads (`workers + host_works`) and `32` at `>= 16` active pool threads. Explicit numeric values remain respected. |

---

## 10. Workload-Adaptive Drafter Training & Hot-Reload (`M18`)

To specialize a DFlash2 drafter on real serving traffic without downtime or VRAM growth:

- **Capture taps (`HGTD` v1 `INT8` async flight recorder):**
  - `--record-draft-taps <path>`: write asynchronous compressed draft tap records.
  - `--tap-capture-budget <N>`: cap total recorded bytes/samples for bounded disk use.
  - `--tap-capture-shard <size>`: rotate/shard capture files automatically.
  - `--tap-capture-stride <K>`: subsample every `K`-th eligible step to minimize overhead.
- **Train locally:** run `hydragen_train_drafter` (local CUDA micro-trainer) against captured
  `HGTD` v1 taps to produce an updated `DF2P` drafter artifact.
- **Zero-recapture hot-reload:** pass `--watch-draft-model` to poll for updated `DF2P` artifacts, or
  send `RELOAD_DRAFTER` over the serve control channel. Reloads reuse `kring_[0]` in place with
  `0 B` `cudaMalloc` and zero CUDA graph recapture.

---

## 11. Native Strata Dual-Coda Loop Adapter (`v0.4.1`, `M19-L`)

HydraGen `v0.4.1` natively loads `strata_dual_coda_loop_v1` safetensors checkpoints (such as
`Qwen4-35B-A3B-Loop.safetensors`) with zero offline conversion and zero global mutable device
scratch:

| Flag / Env | Default | Purpose |
|---|---|---|
| `--loop-adapter <safetensors>` | off | Path to a `strata_dual_coda_loop_v1` safetensors checkpoint (BF16 on device, FP32 register accumulation). |
| `--loop-passes <2\|3>` | `2` | Number of recurrent core passes when the adapter is active (`T=2` or `T=3`). |
| `--loop-coda <universal\|compact>` | `universal` | Coda modulation mode controlling sticky `</think>` scaling (`cd_omega` clamped to `[0, 1]`). |
| `--loop-think-end-id <id>` | `248069` | Non-negative token ID that triggers sticky `</think>` coda modulation. |
| `--loop-direct-t1 <0\|1\|on\|off\|auto>` / `HG_LOOP_DIRECT_T1` | `auto` | Fast-skip recurrent mixer/LoRA launches for homogeneous `T=1` bypass windows (`auto` follows checkpoint metadata `bypass_effort_off`). |

**Per-request routing (`engine/serve/server.py`):**

- `loop_passes`: accepted on `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`. Explicit
  `loop_passes` wins over `effort=off` auto-routing; invalid types or unsupported pass counts return
  HTTP `400`.
- `reasoning_effort: "none"` (as well as `reasoning_effort: "off"`, `reasoning.effort: "none"`,
  `thinking.type: "disabled"`, or `enable_thinking: false`) automatically routes to `T=1` bypass
  when `--loop-direct-t1` resolves to ON.
- `/health` reports `loop_adapter`, `loop_passes`, `loop_coda`, and `loop_direct_t1` only when a
  loop adapter is active.
- Prefix-cache entries are automatically isolated across `T=1` vs `T=N`, coda modes, and adapter
  digests; Ping-Pong dual-stream execution, `DFlash2`, and built-in `MTP` remain compatible.

**Config management (`configure.py`):**

```bash
# Attach and validate a loop adapter in hydragen.json
.venv/bin/python engine/tools/configure.py --config hydragen.json \
  --loop-adapter /path/to/Qwen4-35B-A3B-Loop.safetensors \
  --loop-passes 2 --loop-coda universal --verify

# Remove the loop adapter configuration
.venv/bin/python engine/tools/configure.py --config hydragen.json --loop-adapter none --verify
```
