# M6 (§357/§436) Phase-A report - v0.1.0 release cut, HG_* unification, five dashboard updates

Branch: `feat/m6-v010-release-357` (worktree `m6`, base `af06395f`). Phase A only: zero the Linux RTX 3080 Ti 12 GB test host contact.
Phase B (on-device gates, merge into `hydragen-v2`, tag `v0.1.0`) is HELD until the owner confirms the
Linux RTX 3080 Ti 12 GB test host hardware repair. Nothing here was merged.

## Deliverables

1. **Version cut.** `engine/CMakeLists.txt`: `set(HYDRAGEN_VERSION "0.1.0")` +
   `add_compile_definitions(HYDRAGEN_VERSION="0.1.0")`; `STRATA_VERSION` stays `0.1.60` for legacy
   targets. `hydragen_v2_serve.cpp` prints the posture banner (stderr) and extends the serve INFO line
   (stdout, the protocol server.py parses) with `engine=0.1.0` + posture keys:
   `INFO engine=%s context=%lld kv=pages batch_slots=%d expert_slots=%lld expert_cache_mib=%lld free_mib=%zu batch_auto=%d pingpong=%d state_io=%d basinkv=%d host_experts=%s coalesce_prefill=%lld draft_mode=%s spec_pilot=%d`
   plus the stderr mirror `hydragen v2 serve: HydraGen engine=%s posture batch_auto=... spec_pilot=%d`.
2. **HG_* unification.** New `engine/include/hydragen/hg_env.hpp` (header-only, mutex-guarded) and
   `engine/serve/hg_env.py` (byte-identical rule): `HG_<NAME>` > `HYDRAGEN_V2_<NAME>` > `STRATA_<NAME>`,
   one deprecation line per legacy name to stderr (`hydragen: <OLD> is deprecated, set <NEW> instead`),
   test reset hooks (`hg_env_reset_warnings()` / `reset_deprecation_warnings()`). Every migrated call
   site kept its shipped resolution rule verbatim; only the lookup moved.
3. **Default flips** (each overridable with `=0`): `HG_PINGPONG=1` (min_t 4), `HG_COALESCE_PREFILL=4`
   (serve + server.py), `HG_STATE_IO=1` (host tier 2,048 MiB; disk spill only with `--park`/`HG_PARK_DISK`),
   `HG_BASINKV=1` (host 2,048 MiB, hot 16,384, spill_after 24,576), `--batch` default auto
   (`kWindowMaxT`=16 slots + calibrated admission floor + 512 MiB bulk headroom guard; a numeric
   `--batch N` clears auto). Kept: `HG_HOST_EXPERT_MODE=arena`, `HG_SPECPILOT=0`. The explicit-OFF combo
   (`HG_PINGPONG=0 HG_COALESCE_PREFILL=0 HG_STATE_IO=0 HG_BASINKV=0 --batch 4`) restores the pre-M6
   posture on the code path; on-device parity is a Phase-B gate.
4. **Five dashboard updates.** `/metrics` gained a `hydragen` block (version, posture, the five census
   blocks, HTTP 429/503 counts); `prometheus.py` emits the `hydragen:` families; a new `V2CensusLog`
   parses the engine's own census lines (`v2 serve basinkv:`, `pingpong:`, `coalesce:`, `admit:`,
   `host_experts:`, `state_io:`); `ConvCacheLog`/`ParkDiskLog` read the v2 lines beside the legacy ones;
   `/health` carries `engine=`; the Monitor tab renders five cards (`hg-grid` in index.html) and the
   batch_auto badge shows active streams + cap + headroom (a fixed `--batch N` keeps N tiles);
   monitor.html/monitor.js rebranded to HydraGen with an Engine card (version, posture, census, slot
   view); `drafting.engine_info` yields to the native INFO `draft_mode` (Dflash2Drafter/SpecPilot).
5. **Tests.** C++ `[m6 hg_env]` in `hydragen_v2_core_test.cpp` (precedence, fallback, one-time
   deprecation + reset hook, `=0` overrides of the default-ON knobs, `HYDRAGEN_VERSION` figure);
   `engine/serve/test_hg_env.py` (6 tests); `M6Telemetry` in `test_monitor.py` (census parse, v2 cache
   lines, markup); hydragen render tests in `test_prometheus.py`.

## Env migration table

C++: 107 distinct `HYDRAGEN_V2_*` names removed (293 occurrences) -> 114 distinct `HG_*` names
(now in the hydragen dirs; the extra 7 are new knobs like `HG_STATE_IO`/`HG_PINGPONG`/`HG_SPECPILOT`
that replaced mixed spellings or gate the flipped defaults). serve/*.py: 38 distinct `STRATA_*`
lookups migrated.

| old | new | layer |
|---|---|---|
| HYDRAGEN_V2_ADMIT_MIN_TIER_MIB | HG_ADMIT_MIN_TIER_MIB | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_BASINKV | HG_BASINKV | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_BASINKV_HOST_MIB | HG_BASINKV_HOST_MIB | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_BASINKV_HOT_TOKENS | HG_BASINKV_HOT_TOKENS | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_BASINKV_SPILL_AFTER | HG_BASINKV_SPILL_AFTER | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_BULK_MIN_FREE_MIB | HG_BULK_MIN_FREE_MIB | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_BULK_TAIL | HG_BULK_TAIL | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_CKPT_STREAM | HG_CKPT_STREAM | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_COALESCE_DEFER | HG_COALESCE_DEFER | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_COALESCE_DEFER_MS | HG_COALESCE_DEFER_MS | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_COALESCE_DEFER_TOKS | HG_COALESCE_DEFER_TOKS | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_DECODE_TELE | HG_DECODE_TELE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_DEC_FAST | HG_DEC_FAST | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_DEC_GRAPH | HG_DEC_GRAPH | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_GPU_TOPK | HG_GPU_TOPK | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_HIT_TIMING | HG_HIT_TIMING | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_HOST_EXPERT_HEADROOM_MIB | HG_HOST_EXPERT_HEADROOM_MIB | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_HOST_EXPERT_MODE | HG_HOST_EXPERT_MODE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_HOST_EXPERT_PIN_MIB | HG_HOST_EXPERT_PIN_MIB | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_HOST_KV_MIB | HG_HOST_KV_MIB | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_IDX_LAZY_GATHER | HG_IDX_LAZY_GATHER | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_LEVERS | HG_LEVERS | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_LOGIT_TOPK | HG_LOGIT_TOPK | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PCIE_CAP | HG_PCIE_CAP | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PCIE_FRAC | HG_PCIE_FRAC | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PCIE_STAGED | HG_PCIE_STAGED | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_ALLOC | HG_PF_ALLOC | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_ATTN_OLD | HG_PF_ATTN_OLD | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_BATCH | HG_PF_BATCH | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_BATCH_PLE | HG_PF_BATCH_PLE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_BATCH_SCATTER | HG_PF_BATCH_SCATTER | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_BORROW | HG_PF_BORROW | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_DEBUG | HG_PF_DEBUG | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_F16FFN | HG_PF_F16FFN | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_FREECOPY | HG_PF_FREECOPY | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_FRING | HG_PF_FRING | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_FUSED | HG_PF_FUSED | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_FUSED_MIN_ROWS | HG_PF_FUSED_MIN_ROWS | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_FUSED_WAVE | HG_PF_FUSED_WAVE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_I8 | HG_PF_I8 | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_NANSCAN | HG_PF_NANSCAN | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_PINRING | HG_PF_PINRING | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_PLAN_DEPTH | HG_PF_PLAN_DEPTH | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_PROBE | HG_PF_PROBE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_RING | HG_PF_RING | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_RING_DEPTH | HG_PF_RING_DEPTH | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_ROWS | HG_PF_ROWS | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_SKIP_FFN | HG_PF_SKIP_FFN | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_SKIP_H2D | HG_PF_SKIP_H2D | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_SKIP_WAVE | HG_PF_SKIP_WAVE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_STAGE | HG_PF_STAGE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_TIER_KEEP_MIB | HG_PF_TIER_KEEP_MIB | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_TIER_RELEASE | HG_PF_TIER_RELEASE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_WAVE | HG_PF_WAVE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_WAVE_ENTRIES | HG_PF_WAVE_ENTRIES | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_WMMA | HG_PF_WMMA | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PF_WMMA_MIN | HG_PF_WMMA_MIN | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PINGPONG | HG_PINGPONG | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PINGPONG_MIN_T | HG_PINGPONG_MIN_T | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PREFIX_CHUNK_SAVE | HG_PREFIX_CHUNK_SAVE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PREFIX_DEPTH | HG_PREFIX_DEPTH | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PREFIX_ENTRIES | HG_PREFIX_ENTRIES | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PREFIX_FIX | HG_PREFIX_FIX | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PREFIX_NO_REOWN | HG_PREFIX_NO_REOWN | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PREFIX_NO_WINDOW_SAVE | HG_PREFIX_NO_WINDOW_SAVE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PREFIX_STATE_FREE_BLOCKS | HG_PREFIX_STATE_FREE_BLOCKS | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PREFIX_TOKENS | HG_PREFIX_TOKENS | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PREFIX_TOUCH | HG_PREFIX_TOUCH | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PREFIX_TOUCH_OWNER | HG_PREFIX_TOUCH_OWNER | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_PREFIX_TRACE | HG_PREFIX_TRACE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RESIDENCY | HG_RESIDENCY | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RESIDENCY_EPOCH | HG_RESIDENCY_EPOCH | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RESIDENCY_SWAPS | HG_RESIDENCY_SWAPS | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_ADAPT_DECAY | HG_RES_ADAPT_DECAY | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_ADAPT_FLOOR | HG_RES_ADAPT_FLOOR | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_ADAPT_GAIN | HG_RES_ADAPT_GAIN | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_ADAPT_LAW | HG_RES_ADAPT_LAW | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_ASYNC | HG_RES_ASYNC | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_COMBINED_RANK | HG_RES_COMBINED_RANK | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_DIRECT | HG_RES_DIRECT | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_EWMA | HG_RES_EWMA | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_GLOBAL | HG_RES_GLOBAL | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_LRU | HG_RES_LRU | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_MARGIN_SHIFT | HG_RES_MARGIN_SHIFT | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_PRIOR | HG_RES_PRIOR | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_REFILL_FULL | HG_RES_REFILL_FULL | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_STAGE_SLOTS | HG_RES_STAGE_SLOTS | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_VERIFY | HG_RES_VERIFY | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_RES_VERIFY_STRIDE | HG_RES_VERIFY_STRIDE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_SCHED_PREFILL_SHARE | HG_SCHED_PREFILL_SHARE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_SERVE_TRACE | HG_SERVE_TRACE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_SKIP_PROMPT_LOGITS | HG_SKIP_PROMPT_LOGITS | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_SLA_MAX_MS | HG_SLA_MAX_MS | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_SM86_PERF | HG_SM86_PERF | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_SPECPILOT | HG_SPECPILOT | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_SPECPILOT_MAX_T | HG_SPECPILOT_MAX_T | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_SPEC_GRAPH | HG_SPEC_GRAPH | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_STATE_DUMP | HG_STATE_DUMP | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_STATE_DUMP_DIR | HG_STATE_DUMP_DIR | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_STATE_IO | HG_STATE_IO | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_TELE | HG_TELE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_TEMP0 | HG_TEMP0 | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_TIER_MIB | HG_TIER_MIB | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_TIER_RESERVE_MIB | HG_TIER_RESERVE_MIB | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_TRACE | HG_TRACE | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_VRAM_ELASTIC | HG_VRAM_ELASTIC | C++ (engine/{include,src}/hydragen) |
| HYDRAGEN_V2_VRAM_GUARD | HG_VRAM_GUARD | C++ (engine/{include,src}/hydragen) |
| STRATA_COALESCE_PREFILL | HG_COALESCE_PREFILL | C++ (HydraGen-owned: no non-hydragen reader) |
| STRATA_IO_PF_THREADS | HG_IO_PF_THREADS | C++ (HydraGen-owned: no non-hydragen reader) |
| STRATA_IO_PREFETCH | HG_IO_PREFETCH | C++ (HydraGen-owned: no non-hydragen reader) |
| STRATA_ROUTE_PRIOR | HG_ROUTE_PRIOR | C++ (HydraGen-owned: no non-hydragen reader) |
| STRATA_ADMIT_MAX_WAIT_S | HG_ADMIT_MAX_WAIT_S | serve/*.py |
| STRATA_ADMIT_SHORT_FIRST | HG_ADMIT_SHORT_FIRST | serve/*.py |
| STRATA_ALLOWED_HOSTS | HG_ALLOWED_HOSTS | serve/*.py |
| STRATA_API_KEY | HG_API_KEY | serve/*.py |
| STRATA_BATCH_MTP | HG_BATCH_MTP | serve/*.py |
| STRATA_BATCH_TRACE | HG_BATCH_TRACE | serve/*.py |
| STRATA_BLOCKING_CONSOLE | HG_BLOCKING_CONSOLE | serve/*.py |
| STRATA_COALESCE_BURST_MS | HG_COALESCE_BURST_MS | serve/*.py |
| STRATA_COALESCE_MIN_REQS | HG_COALESCE_MIN_REQS | serve/*.py |
| STRATA_COALESCE_PREFILL | HG_COALESCE_PREFILL | serve/*.py |
| STRATA_COALESCE_TOKENS | HG_COALESCE_TOKENS | serve/*.py |
| STRATA_COALESCE_WAIT_MS | HG_COALESCE_WAIT_MS | serve/*.py |
| STRATA_DEBUG | HG_DEBUG | serve/*.py |
| STRATA_DRAFT_COSTS_DIR | HG_DRAFT_COSTS_DIR | serve/*.py |
| STRATA_ENGINE_NICE | HG_ENGINE_NICE | serve/*.py |
| STRATA_ENGINE_READY_S | HG_ENGINE_READY_S | serve/*.py |
| STRATA_ENGINE_STALL_S | HG_ENGINE_STALL_S | serve/*.py |
| STRATA_HTTP_BACKLOG | HG_HTTP_BACKLOG | serve/*.py |
| STRATA_KEEP_EMPTY_TURNS | HG_KEEP_EMPTY_TURNS | serve/*.py |
| STRATA_KEEP_LEFTOVERS | HG_KEEP_LEFTOVERS | serve/*.py |
| STRATA_LIFELINE | HG_LIFELINE | serve/*.py |
| STRATA_MAX_BODY_MIB | HG_MAX_BODY_MIB | serve/*.py |
| STRATA_NO_PRESET | HG_NO_PRESET | serve/*.py |
| STRATA_OWNER_ATTEST_KEY | HG_OWNER_ATTEST_KEY | serve/*.py |
| STRATA_PARALLEL_SOLO | HG_PARALLEL_SOLO | serve/*.py |
| STRATA_PAR_COUNTERS | HG_PAR_COUNTERS | serve/*.py |
| STRATA_REPLICA_SHARED_ARENA | HG_REPLICA_SHARED_ARENA | serve/*.py |
| STRATA_REPLICA_START | HG_REPLICA_START | serve/*.py |
| STRATA_REQUEST_LINES | HG_REQUEST_LINES | serve/*.py |
| STRATA_RUNTIME_PROFILE | HG_RUNTIME_PROFILE | serve/*.py |
| STRATA_START_RETRIES | HG_START_RETRIES | serve/*.py |
| STRATA_STREAM_WRITE_TIMEOUT_S | HG_STREAM_WRITE_TIMEOUT_S | serve/*.py |
| STRATA_SYCL_BIN | HG_SYCL_BIN | serve/*.py |
| STRATA_TELEMETRY_KEY | HG_TELEMETRY_KEY | serve/*.py |
| STRATA_UNDECLARED_TOOL_CALLS | HG_UNDECLARED_TOOL_CALLS | serve/*.py |
| STRATA_VISION_ENCODE_S | HG_VISION_ENCODE_S | serve/*.py |
| STRATA_VISION_READY_S | HG_VISION_READY_S | serve/*.py |
| STRATA_VIT_PROF | HG_VIT_PROF | serve/*.py |

Deliberately NOT migrated (shared with the legacy engine, per the spec's forbidden clause):
`STRATA_PLE_BATCH` (bulk_prefill.cpp:2222, composition.cpp:2861), `STRATA_QIL` (composition.cpp:2826),
`STRATA_SM86_PERF` (hydragen_v2_serve.cpp:4052) - raw reads kept; `setenv("STRATA_IDX_POOL_F16")`
(composition.cpp:230) and the SM86 exact-switch debug vars kept verbatim; `server.py` keeps writing
`env["STRATA_BATCH_TELEMETRY"] = "1"` (:1214) and `env["STRATA_OFFLINE"] = "1"` (:4720) because their
readers live in non-hydragen strata code.

Collision probe (every `HG_X` read in the hydragen dirs vs `STRATA_X` read outside them):
- COLLISION HG_COALESCE_PREFILL -> STRATA_COALESCE_PREFILL: src/program/generate.cpp 
- COLLISION HG_IO_PF_THREADS -> STRATA_IO_PF_THREADS: src/program/generate.cpp 
- COLLISION HG_IO_PREFETCH -> STRATA_IO_PREFETCH: src/core/expert_source.cpp src/program/generate.cpp include/strata/core/expert_source.hpp include/strata/program/batch_read.hpp 
- COLLISION HG_PARK_DISK -> STRATA_PARK_DISK: src/core/conversation_park_disk.cpp src/program/generate.cpp include/strata/core/conversation_park_disk.hpp 
- COLLISION HG_PF_BATCH -> STRATA_PF_BATCH: src/prefill/moe_fused_iq.cu src/prefill/prefill.cpp include/strata/prefill/moe_fused.hpp include/strata/prefill/moe_fused_iq.hpp 
- COLLISION HG_PF_FUSED -> STRATA_PF_FUSED: src/core/arch_defaults.cpp src/core/arch_defaults_test.cpp src/core/nv_defaults.cpp src/core/nv_defaults_test.cpp src/prefill/moe_f16_common.cuh src/prefill/moe_fused.cu src/prefill/moe_fused_iq.cu src/prefill/moe_fused_iq_q36.cu src/prefill/prefill.cpp src/program/generate.cpp src/qwen35/q36_engine.cu include/strata/core/arch_defaults.hpp include/strata/core/expert_nibble.hpp include/strata/core/gfx12_platform_defaults.hpp include/strata/core/nv_defaults.hpp include/strata/core/sm120_series.hpp include/strata/prefill/fp16_rows_rule.hpp include/strata/prefill/fused_tile_rule.hpp include/strata/prefill/fused_tq_default.hpp include/strata/prefill/moe_fused.hpp include/strata/prefill/moe_fused_iq.hpp include/strata/prefill/moe_fused_q36.hpp include/strata/prefill/own_only_switches.hpp include/strata/prefill/pf_fused_override.hpp include/strata/prefill/staged_group_rule.hpp 
- COLLISION HG_PF_WMMA -> STRATA_PF_WMMA: src/kernels/cuda/iq_kernels.cu src/kernels/pf_wmma_parity.cpp src/prefill/prefill.cpp include/strata/kernels/iq_kernels.hpp 
- COLLISION HG_ROUTE_PRIOR -> STRATA_ROUTE_PRIOR: src/core/arch_defaults_test.cpp src/core/verify.cpp src/kernels/cuda/route_prior.cu include/strata/core/defaults_026.hpp include/strata/core/sm120_series.hpp include/strata/kernels/route_prior.hpp 
- COLLISION HG_SM86_PERF -> STRATA_SM86_PERF: src/core/nv_defaults.cpp src/core/nv_defaults_test.cpp include/strata/core/nv_defaults.hpp 
- COLLISION HG_TRACE -> STRATA_TRACE: src/prefill/prefill.cpp src/program/generate.cpp include/strata/core/auto_cache.hpp 
Semantics: `STRATA_X` still drives BOTH the legacy binary and (via the fallback chain) HydraGen v2;
`HG_X` drives HydraGen v2 only. That is the documented migration direction, not a defect.

## Verification log

### M6-A1 static & hygiene
- Touched files since `af06395f` (`git diff --name-only af06395f`): all inside the authorized set
  (engine/CMakeLists.txt, engine/include/hydragen/*, engine/src/hydragen/*, engine/serve/*.py,
  engine/serve/web/{app.js,index.html,monitor.html,monitor.js}). Zero forbidden paths
  (no engine/src/core, src/kernels, src/prefill, sycl, legacy strata, vendor/).
- `grep -rn 'getenv("HYDRAGEN_V2_\|getenv("STRATA_' src/hydragen/ include/hydragen/ | grep -v hg_env.hpp`
  -> only the four shared-kernel reads listed above; zero `HYDRAGEN_V2_` raw reads.
- `grep -rn 'getenv("HG_' src/hydragen/ include/hydragen/ | grep -v hg_env.hpp` -> CLEAN (every HG_
  lookup goes through `hg_env`).
- `grep -rn 'environ.get("STRATA_\|environ\["STRATA_\|getenv("STRATA_\|...' serve/*.py` (non-test,
  outside hg_env.py) -> CLEAN after the replicas.py fix.

### M6-A2 python -m unittest (Windows, scratch venv, Python 3.14.9)
- Baseline at clean `af06395f` (worktree + venv): `Ran 1527 tests ... FAILED (failures=5, skipped=24)`
  (log `m6-baseline-af06395f.log`). The 5 pre-existing failures:
  test_keepawake.test_service_holds_for_the_whole_request_including_early_close;
  test_web_load_unload.WebLoadUnloadMarkup.test_header_button_and_monitor_badge;
  test_yield_accounting x3 (admission_yield / cancel_after_two_yields / solo_yield).
- Branch suite (log `m6-branch-suite2.log`): `Ran 1538 tests ... FAILED (failures=4, errors=1, skipped=24)`
  - 11 new tests, all passing. Deterministic failures, identical to the baseline set:
    test_web_load_unload + test_yield_accounting x3.
  - Flaky, seen on BOTH sides of the A/B: test_keepawake failed at baseline and in the first branch run
    (`m6-branch-suite.log`), passed in suite2; green standalone on the branch.
  - The one ERROR in suite2, test_vision_cpu_fallback.test_the_card_is_unknown_when_the_reader_saw_no_such_card,
    is a Windows temp-dir cleanup race, not a code failure: `PermissionError: [WinError 32] ...
    engine.log` inside `TemporaryDirectory.cleanup` (the fake engine still held the log). It passed in
    the first branch run and 4/4 standalone on the branch.
  - The first branch run showed a 6th failure, `test_server.GpuChoice.test_kfd_archs_and_engine_nice`
    (5 != 0) - a real regression from the env migration, fixed in the `engine_nice` commit (Deviations 2);
    gone in suite2.
  - Verdict: zero regressions attributable to M6 after the two audit fixes; the two flaky names are
    disclosed rather than hidden.
- Earlier targeted runs: test_hg_env 6/6, test_monitor (incl. M6Telemetry 3) + test_prometheus 27/27,
  test_replicas 30/30 (2 skips), test_parallel 38/38, test_server 383/383 (3 skips),
  test_vision_cpu_fallback + test_keepawake 22/22.
- Skips identical baseline vs branch (24): 5 'no pack tokenizer here', 3 'signals', 3 'reads /proc and
  /sys', 2 'the portable watcher is the POSIX path', 2 '.cmd wrapper keeps the pipe open...', 2 'set
  WEBTEST_MODULES ...', 2 'Linux memfd', 1 each: 'symlinks need privileges on Windows',
  'PR_SET_PDEATHSIG is Linux', 'POSIX only', 'needs SIGSTOP to freeze the fake engine',
  'child reaping is checked through /proc', 2 test_replicas dead-replica skips (name-pattern lines).
  All POSIX/Windows-environment skips; none introduced by M6.
- New tests all pass: test_hg_env 6/6, M6Telemetry 3/3, test_prometheus hydragen tests,
  test_replicas 30/30, test_parallel 38/38 (with the harness pin below).

### M6-A3 local C++ (Windows)
- Toolchain probe: cmake 4.4.3, ninja, MinGW g++ (DevOps toolchains), MSVC BuildTools 14.44.35207
  (`C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools`), nvcc CUDA 13.5 present.
- `hg_env.hpp` + the exact `[m6 hg_env]` body compiled and run with MSVC cl /std:c++17
  (`scratch/m6_a3_harness.cpp`, `/DHYDRAGEN_VERSION="0.1.0"`): output verbatim -
  `hydragen: HYDRAGEN_V2_M6_SAMPLE is deprecated, set HG_M6_SAMPLE instead` /
  `hydragen: STRATA_M6_SAMPLE is deprecated, set HG_M6_SAMPLE instead` /
  `[m6 hg_env] (MSVC harness)` / `M6-A3 HARNESS: all checks pass` (exit 0).
  The setenv/unsetenv shim is harness-side only (MSVC `_putenv_s`).
- Full `hydragen_v2_core_test.cpp` compile with cl: `fatal error C1083: Cannot open include file:
  'cuda_runtime_api.h'` (state_io_service.hpp:23). The unit is POSIX+CUDA (backtrace/SIGFPE handler in
  main, setenv at :1049+, links the CUDA kernels) - it is compiled and run in Phase B on the Linux rig.
  Per the spec, no CUDA build was attempted locally.

## Deviations
1. `test_parallel`/`test_replicas` pin `COALESCE_PREFILL=0` around FAKE_BATCH: the 0->4 default flip
   activates the BCO path and FAKE_BATCH predates the BCO/BCOK protocol (one BGEN per request), which
   desynced `test_requests_spread_over_both...` (found by A/B against a clean af06395f worktree - it
   passed at baseline, fails on the branch). The harness now pins the pre-M6 arm with a comment; the
   coalescing path is graded by the engine's C++ units (§347-§353) and the census tests.
2. `engine_nice` regression + fix: the migration checked only `HG_ENGINE_NICE` in the injected mapping
   before falling back to os.environ, so the test seam's `STRATA_ENGINE_NICE=0` was ignored
   (`test_kfd_archs_and_engine_nice`, 5 != 0). Fixed to `hg_env.env(name, None, env)`.
3. `hg_env.py env()` gained an optional injected-mapping parameter (replicas.py and engine_nice test
   seams inject one); semantics unchanged for os.environ reads.
4. `serve/replicas.py` was not in the first migration pass; found by the M6-A1 grep and migrated
   (`STRATA_REPLICA_SHARED_ARENA` -> `HG_REPLICA_SHARED_ARENA` with fallback).
5. Commit titles cite §357 (the M6 issue) or §436 (the ledger entry) inconsistently across the five
   commits; both name this stage. Not rewritten (history kept).
6. `serve/web/locales/en.json` untouched: it carries no user-visible "Strata" brand strings to rebrand
   (verified by grep); the rebrand landed in monitor.html/monitor.js/index.html/app.js.
7. The C++ `[m6 hg_env]` unit was not executed locally (POSIX+CUDA unit; see M6-A3) - its exact body
   ran green under the MSVC harness instead.
8. The 2/5 commit title's "293" = occurrences of `HYDRAGEN_V2_*` on removed diff lines (verified: 293
   occurrences, 107 distinct names).
