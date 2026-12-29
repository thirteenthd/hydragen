# HydraGen v0.4.0 Release Certification Report

- **Release target:** `v0.4.0`
- **Base commit:** `80a9b0dd` (`80a9b0dd119946d7c511bf9ae5607394a810de4d`, `main` at `Ledger 597`)
- **Certified Phase 1 SHA:** `3cee2aa8` (`3cee2aa8f7a0c113036c8368f2f7b7c7febd15c6`, 20 files, 0 audit defects)
- **Certified Phase 2a SHA (with Ping-Pong PLE + residency hotfix):** `c7482d5b` (`c7482d5b6bbf4476927ac1fc43c835cf79a68cd0`, hotfix commit `d8711b3c`, 5 files `+55 / -18`, 0 audit defects)
- **Models in scope:** `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`
- **Status:** Stages 1-4 CERTIFIED (Phase 2a 100% GREEN); cleared for Stage 5 (`main` merge, `Ledger 598`, annotated tag `v0.4.0`, fat multi-arch packaging) and Stage 6 (GitHub Release publish & live updater dogfood)

---

## 1. Certified Feature Milestones Included in v0.4.0

All feature milestones below were completed and notarized on `main` prior to cutting the `v0.4.0` release branch:

| Milestone | Ledger | Summary |
|---|---|---|
| **M13** | `Ledger 589` | `QaSplit` latency-budgeted prefill/decode interleaving (`HG_PREFILL_INTERLEAVE`, `HG_INTERLEAVE_CHUNK_TOKENS=auto`), decode stream priority, async `BasinKV` host spill (`HG_BASIN_ASYNC_COPY`), residency-aware auto slice width, and headroom slow-path spill reap. |
| **M14** | `Ledger 590` | Split-plane quantized paged KV cache: `K8V8` (`--kv int8`) shipped default, `--kv k8v4` and full-Hadamard `--kv q4` opt-in, `--gdn-state bf16`, lossless routing guarantee (`0` routing approximation), and split-append vs FP16-reference self-test parity. |
| **M15** | `Ledger 591` | High-VRAM (`>= 85%` residency) auto-tiered `M7-A` fast combine + pure `D3` SM-wait whole-step conditional CUDA graph (`dev_hit_plan` `T=1..16`), plus 2-stage batched multi-target dense LoRA and host-transposed `float4` MoE LoRA (`HG_LORA_FUSED`). |
| **M16** | `Ledger 592` | Intra-window `DFlash2`/`MTP` -> `ngram` tail chaining, `0 B`-VRAM cross-slot verified reply corpus ring (`HG_NGRAM_CORPUS`), and dynamic 4-ring `SpecPilot`. |
| **M17-1** | `Ledger 593` | Instant-boot background sliced `ExpertCache` warmup, atomic persisted `HGUS` v1 `expert-usage.bin` self-profiling, and concurrency expert reranking. |
| **M17-2** | `Ledger 594` | Closed-loop concurrency-gated `--pcie-frac auto`, 3-way Monitor info popover, 12-probe `configure.py --check-env` host doctor, and idempotent `tuneup.{sh,ps1}` helpers. |
| **M18** | `Ledger 595` | Async `HGTD` v1 `INT8` tap flight recorder (`--record-draft-taps`), `0 B` `cudaMalloc` `kring_[0]` zero-recapture `DF2P` hot-reload (`RELOAD_DRAFTER` / `--watch-draft-model`), and local CUDA micro-trainer (`hydragen_train_drafter`). |
| **M19-1** | `Ledger 596` | Six zero-recapture closed-loop runtime auto-tuners (`--specpilot auto`, `--draft-conf auto`, `--residency-epoch/swaps auto`, `--prefix-cache-tokens auto`, `HG_QASPLIT_SMIN=auto`, `HG_COALESCE_DEFER=auto`, `HG_POOL_AUTO_TASKS=auto`). |
| **M19-2** | `Ledger 597` | Capability-gated 3-level structural tuning profiles (`high-precision` / `balanced` / `high-speed`), capability-gated `configure.py`, and strict two-track `tuneup.{sh,ps1}` separating unprivileged Track 1 `[1/2/3/S]` engine profiles from privileged Track 2 `[A/M/S]` OS tuning. |
| **Release P2a Hotfix** | `d8711b3c` | Fixed Ping-Pong Lane B (`hook_b`) borrowed-PLE bypass across all 10 runtime sites in `composition.cpp` and 2 in `bulk_prefill.cpp` via `ple_open()` / `ple_table()`, redirected Layer-1 quantized PLE scratch `pw.key_native_q8_1` to hook-private `xq_` to prevent concurrent `sA || sB` races, and closed `capture_serial` plus cross-mode `C=1..3 -> C>=4` residency refresh gaps in `run_window_pingpong()`. |

---

## 2. Six-Stage Release Workflow Status

Per `docs/RELEASE_WORKFLOW.md`, the `v0.4.0` release follows a 6-stage gate sequence:

| Stage | Scope | Status | Certified Receipts |
|---|---|---|---|
| **Stage 1** | Version source (`HYDRAGEN_VERSION == "0.4.0"`), release prep, docs & report | **PASS** | `3cee2aa8` (20 files, 0 audit defects; `tools/package_release.py` untouched). |
| **Stage 2** | Install/update pin tests & repository hygiene audit | **PASS** | `21/21` offline Python suites PASS (`fail=0`), `0` CJK / non-ASCII / forbidden tokens, `bash -n`, pure LF, PowerShell 5.1 AST OK. |
| **Stage 3** | Dual-platform `T=16` Release builds (`hydragen_serve`, `hydragen_v2_core_test`, `hydragen_train_drafter`, `strata-vision`) | **PASS** | Windows `W1-Rel` (`--unit` `0` failures) and Linux `Release` (`0` GCC warnings in touched TUs, `2x --unit` `0` failures, `--mtp-pool-latch` `RC=0`). |
| **Stage 4** | Gate 1 (incl. `--full-slow-kernel`), Gate 2 (`8/8`), and live `Qwen3.8-Flash-Next` & `40L` `Qwen4-35B-A3B` certification | **PASS** | Full `--full-slow-kernel` Gate 1 `282/282` (`slow_kernel=16`, `RC=0`) at `3cee2aa8`; Fast Gate 1 `282/282` (`RC=0`) + Gate 2 `8/8` + `ctest -L cpu` + live `Qwen3.8-Flash-Next` & `40L->48V` `Qwen4-35B-A3B` looped/visit-LoRA/Ping-Pong parity all PASS at `c7482d5b`. |
| **Stage 5** | `main` merge, `Ledger 598`, annotated `v0.4.0` tag, fat multi-arch packaging & pre-publish `file://` gate | **CLEARED** | Executing immediately after report re-pin with untouched `tools/package_release.py` (`80;86;89;90;120-real;120-virtual`, `-DSTRATA_WINDOW_MAX_T=16`, CPU-default `strata-vision`). |
| **Stage 6** | `gh release create v0.4.0 --latest` & live updater dogfood | **CLEARED** | Executed strictly after Stage 5 pre-publish verification exits `0`. |

---

## 3. Certified Stage 3 & Stage 4 Receipts (`c7482d5b`)

### 3.1 Dual-Platform Stage 3 Builds & Unit/Core Gates
- **Windows `W1-Rel` (`T=16`, `c7482d5b`):**
  - `hydragen_serve.exe`: `50,121,216 B` (`md5 bede4a9f183acdf81a74f478ad54e8cc`)
  - `hydragen_v2_core_test.exe`: `51,645,440 B` (`md5 a118f61d564aac282d2530cad5b6e5e4`)
  - `hydragen_train_drafter.exe`: `19,725,312 B` (`md5 fb719d5c04f576bce6d1f8d3d739f809`)
  - `strata-vision.exe` (`3cee2aa8`, untouched by hotfix): `37,712,384 B` (`md5 984b134dd56d81af51eafd77514fdd09`)
  - `hydragen_v2_core_test.exe --unit`: **`PASS (0 failures)`**, `m5a borrow posture` PLE accessor regression verified.
- **Linux `Release` (`T=16`, `c7482d5b`, `0` GCC warnings in touched engine TUs):**
  - `hydragen_serve`: `59,410,016 B` (`md5 ba8be4c2244d7902658beaa619bf3a33`)
  - `hydragen_v2_core_test`: `62,083,664 B` (`md5 1ebbb26dcf43e2eadce8c6791582c3cf`)
  - `hydragen_train_drafter`: `25,254,632 B` (`md5 a8f33d88eb31aa9c7a30f789d1933f9d`, `--help` `RC=0`)
  - `strata-vision` (`3cee2aa8`, untouched by hotfix): `54,517,112 B` (`md5 3cccfbeb08f3d014077c412c7116d7a4`)
  - `2x HG_RES_ASYNC=0 --unit`: **`PASS (0 failures)`**; `--mtp-pool-latch`: **`PASS`**; `ctest -L cpu -j 8`: **`PASS`**.
  - **Gate 1 (full Release `--full-slow-kernel` at `3cee2aa8`):** **`PASS` (`GATE1 RC=0`, `registered=282`, `gpu=120`, `cpu=162`, `slow_kernel=16`, failing set strictly `{cuda_spill_guard, ple_parity}`)**.
  - **Gate 1 (fast at `c7482d5b`, `0` kernel/prefill files changed):** **`PASS` (`GATE1 RC=0`, `passA=28`, `passB=238`, `190s`, failing set strictly `{cuda_spill_guard, ple_parity}`)**.
  - **Gate 2 (`8/8` at `c7482d5b`, `md5 ba8be4c2244d7902658beaa619bf3a33`):** **`G2-VERDICT: PASS (8/8)`** (`x_pin`/`l_pin` `8c14097c925655ef`, `x_up`/`l_up` `5994c3dc0af604fc`).
- **Offline Python regression suites (`c7482d5b`):** **`21/21` PASS (`fail=0`)**.

### 3.2 Stage 4a Live `Qwen3.8-Flash-Next` Certification (`c7482d5b`)
- **Live Wrapper Smoke (`server.py` + `configure.py --verify`):** **`PASS`** (`/health` `loaded: true`, `engine: "0.4.0"`, `/v1/models` `count=4`, `configure.py --verify` `RC=0`, `/metrics` 3-way expert attribution present, `leaks=0`).
- **Ping-Pong Lane A / Lane B PLE Parity (`--kv k8v4`):**
  - `C=2` (`HG_PINGPONG_MIN_T=2`, `PP=1` vs `PP=0`): **`PASS`**, `slot_eq=[True, True]`, `pp_wins=31`, `gb_eager=0`, `leaks=0`, hash `fd78cae04038cc52`.
  - `C=4` (`2+2`, static residency): **`PASS`**, `all4_eq=True`, all 4 slots match `fd78cae04038cc52`, `pp_wins=31`, `gb_eager=0`, `leaks=0`.

### 3.3 Stage 4b Live `40L` `Qwen4-35B-A3B` Looped-Core & Per-Visit Looping LoRA Certification (`c7482d5b`)
- **Direct-GGUF + `DFlash2` Hybrid (`--kv k8v4`, `--specpilot auto`, `--draft-conf auto`, `--expert-usage`):** **`PASS`** (`ttft_ms=583`, `dec_tps=57.92 tok/s`, `df_taken/offered=6/14`, `usage_bytes=41008`, `leaks=0`).
- **`40L->48V` Looped `zeroB` Invariance (`0..15:1,16..23:2,24..39:1`):** **`PASS`** (`100%` greedy token bit-exactness, `base == zeroB == df787887838cd936`, `visit_overrides=16`, `leaks=0`).
- **`40L->48V` Non-Zero-B Per-Visit Looping LoRA (`16..23:pass1,24..31:pass2`, 250 rank-16 dense pairs/adapter) `HG_LORA_FUSED=1` vs `0`:** **`PASS`** (`100%` bit-exact `5fb89d62f6e96952`, `distinct_from_base=True`, `48.27` vs `47.94 tok/s`, `visit_overrides=16`, `repatch_fail=0`, `leaks=0`).
- **Ping-Pong Lane A / Lane B Parity (`--kv k8v4`):**
  - `C=2` (`HG_PINGPONG_MIN_T=2`, `PP=1` vs `PP=0`): **`PASS`**, `slot_eq=[True, True]`, `b9d73764077df3fb`, `pp_wins=31`, `gb_eager=0`, `leaks=0`.
  - `C=4` `40L->48V` Looped Heterogeneous Multi-LoRA (`[base, pass1, base, pass1]`, static tier): **`PASS`**, `s0==s2` (`35af246c37fe51c9`), `s1==s3` (`eb72084c828766a8`), `distinct=True`, `pp_wins=47`, `gb_eager=0`, `repatch_fail=0`, `leaks=0`.
  - `C=4` `40L->48V` Looped + Per-Visit Looping LoRA (`16..23:pass1,24..31:pass2`, `[base, pass1, base, pass1]`, static tier): **`PASS`**, `s0==s2` (`0e78e73a9c8b918e`), `s1==s3` (`fb64065a4585c6f4`), `distinct=True`, `pp_wins=31`, `gb_eager=0`, `repatch_fail=0`, `leaks=0`.
- **Prefix-Cache Schedule / Visit-LoRA Isolation (`--prefix-cache-tokens 32768`):** **`PASS`** (`adopted=[base1:0, base2:192, pass1_1:0, pass1_2:192]`, `leaks=0`).
