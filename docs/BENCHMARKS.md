# HydraGen `v0.3.1` Benchmarks & Verification

## Measured `v0.3.1` Published 2-Shard `Qwen4-35B-A3B` Direct `--gguf` Highlights (`the Linux RTX 3080 Ti 12 GB test host` RTX 3080 Ti 12 GB @ `260.00 W`)

Certified directly on published `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ3_XXS` (`00001-of-00002.gguf` + `00002-of-00002.gguf`, `26.76 GiB`, **direct `--gguf` with NO `--ple-gguf`, NO `--pack`, and NO external tokenizer directory**, frozen `T=16` binary MD5 `a62ca9edb7483d57e332d91df4f60ef4`, full receipts in [report-v031-qwen4-35b-a3b.md](reports/report-v031-qwen4-35b-a3b.md)):

| Capability / Stage | Workload & Posture | Certified Result |
|---|---|---|
| **Zero-Drift Reference (`Qwen3.8-Flash-Next`)** | Stage 1 (`2x --unit`, Gate 1 `280` tests, Gate 2 `8/8`) | `2x --unit` PASS (`0` failures), Gate 1 `G1_RC=0` `{cuda_spill_guard, ple_parity}`, Gate 2 **8/8** exact banks (`8c14097c`/`5994c3dc`), `0` leaks |
| **`5/5` Greedy Parity vs `llama.cpp` (`cc69a1f7`)** | `HG_RES_ASYNC=0`, `temp=0`, `--drafter none`, 5 prompts (factual, arithmetic, C++17, JSON, multi-turn CJK/contractions) | **`261/261`** prompt tokens exact (`qwen4` `ignore_merges=True` + 220-line `{% generation %}` template) & **`160/160` (32/32 × 5 = 100%)** generated tokens exact, `0` leaks |
| **`C=1` Prefill & Undrafted Decode** | `--drafter none`, `HG_RES_ASYNC=1` (`7,605 MiB` VRAM expert cache) | **`2,366.6 tok/s`** `9.2K` cold prefill; **`71.7–74.5 tok/s`** undrafted decode (`93.2%` expert cache hit) |
| **`C=1` `--drafter auto --spec 6` (`0 MiB` `ngram`)** | Auto-selects zero-VRAM `ngram` (`n_mtp_layers=1`), `0.01 ms/r`, `mean_acc=4.62` | Code/JSON: **`143.61 tok/s`** cold (**`+100.4%`** / `2.00×`), **`180.04 tok/s`** warm (**`+141.7%`** / `2.42×`); Prose: **`72.66–72.71 tok/s`** (`+0.3%`, `0` regression); `128/128` & `256/256` byte-exact (`HG_COMMIT_GRAPH=0==1`) |
| **`C=4` `2-Lane Ping-Pong` & `35.2K` Adaptive `BasinKV`** | `--batch 4` (`hot_tok=19648`, `spill_after=29440`) + `35,171`-tok needle (`#12,121` in cold BasinKV) | `C=4` aggregate **`107.09 tok/s`** (`26.77 tok/s`/stream, `pp_windows=143`, `repatch_failures=0`, `0` errors); `35.2K` needle **`'COBALT-FALCON-9472'` (`100%` recall, `12.02 s`, `242` pages spilled)**, **`0` leaks across all 4 pools** |

---

## Measured `v0.3.0` Modular Adapter Highlights (`M10 → M12`, `the Linux RTX 3080 Ti 12 GB test host` RTX 3080 Ti 12 GB @ `260.00 W`)

Certified across `M10-A`, `M10-B`, `M11` (`M11-A`/`M11-B`/`M11-C`), and `M12` (`M12-A`/`M12-B`) on `the Linux RTX 3080 Ti 12 GB test host` (`T=16`, `HYDRAGEN_V2_RES_VERIFY` / `HG_RES_VERIFY` unset, full milestone reports in [report-m10a-arch-runtime.md](reports/report-m10a-arch-runtime.md), [report-m10b-multimodel.md](reports/report-m10b-multimodel.md), [report-m11-spec-adapter.md](reports/report-m11-spec-adapter.md), [report-m12-loop-lora.md](reports/report-m12-loop-lora.md), and [report-v030-release.md](reports/report-v030-release.md)):

| Capability / Stage | Workload & Model | Certified Result |
|---|---|---|
| **Zero-Tax Reference (`Qwen4ExpAdapter`)** | `Qwen3.8-Flash-Next` IQ3_XXS (`--drafter none`) | Gate 2 **8/8** exact banks (`8c14097c`/`5994c3dc`), `C=1` **`50.3 tok/s`** (`+1.02%` vs post-M11), `C=4` Ping-Pong **`66.31 fleet_tps`**, `0` leaks, `0` stream-0 `update_pages` stalls |
| **Direct `--gguf` Cross-Family (`Qwen35MoeAdapter`)** | `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (direct GGUF, zero `--pack`) | **`100.2–104.2 tok/s`** undrafted `C=1`, `C=4` Ping-Pong `4/4` HTTP 200, `0` leaks |
| **`M11-A` `Dflash2Adapter` (`S1` + `S2`)** | `Qwen3.8-Flash-Next` IQ3_XXS (`--drafter dflash2 --spec 6`) | **`74.12 tok/s`** (`+48.9%` vs `49.79` undrafted, `mean_acc=4.39`, `0.10 ms/r`), `§538` `S2` commit graph **3/3 byte-exact** (`0` wait nodes), `12 GB` `S1` opt-in policy verified |
| **`M11-B` Zero-VRAM `NgramSuffixAdapter`** | `--drafter ngram --spec 6` (`0 MiB` VRAM, `0.00 ms/r`) | `Qwen3.8-Flash-Next`: **`79.97–110.0 tok/s`** (`+58.6%..+107.5%`); `Qwen3.6-35B-A3B`: **`197.8–251.90 tok/s`** (`+102.6%..+141.8%`); **3/3 byte-exact** greedy parity |
| **`M11-C` Tiered `HybridDrafterAdapter`** | `--drafter hybrid\|auto --spec 6` (two-threshold consensus `skip_min=8`, `min_match=3`) | `Qwen3.8-Flash-Next`: `json_refactor` **`105.6 tok/s`** (`+99.2%` vs `none`, **`+15.0%` vs `dflash2`**), `cpp_lru_cache` **`88.5 tok/s`** (`+68.9%` vs `none`, `+80.2%` vs `ngram`), `novel_prose` **`46.4 tok/s`** (`+0.4%` vs `dflash2`, `-97.0%` false-positive hijacks); `C=4` `4/4` HTTP 200; `--drafter auto` falls back cleanly to `0 MiB` `ngram` on `Qwen3.6` |
| **`M12-A` `LoopedCoreSchedule`** | `Qwen3.6-35B-A3B` `--loop-schedule 0..15:1,16..19:2,20..39:1` (`40→44` visits) | `4,401` visit-weighted single-pin slots, 2-boot `HG_RES_ASYNC=0` byte-exact, `C=4` Ping-Pong `4/4`, `0` leaks |
| **`M12-B` Multi-LoRA & `--visit-lora`** | `Qwen3.6-35B-A3B` rank-16 GGUF LoRAs (`130` & `250` dense pairs) | **100% bit-exact** `no_lora == base == omit` even with `ffn_*_shexp` loaded, `C=4` mixed `[base, lora1, lora2, lora1]` Ping-Pong + prefix-cache isolation (`1,344` HIT vs `0` cross-LoRA), `93.8 tok/s` (`+0.57 ms/tok` Ampere launch floor on `130`-pair Attn+GDN, `0` graph breaks) |

---

## Measured `v0.2.1` Targeted Fixes & `>24K` Prefill Deltas (`F1`–`F5`)

Measured on `the Linux RTX 3080 Ti 12 GB test host` (NVIDIA GeForce RTX 3080 Ti 12 GB @ `260.00 W` enforced power limit, Qwen3.8-Flash-Next IQ3_XXS, `T=16`, `HYDRAGEN_V2_RES_VERIFY` / `HG_RES_VERIFY` unset, full details in [report-v021-fixes.md](reports/report-v021-fixes.md)):

| Fix / Metric | `v0.2.0` (or `F5=0`) | `v0.2.1` (`F5=1` default ON) | Delta / Reference |
|---|---|---|---|
| **`F5` `64K` cold pure prefill** (`C=1`, 2-rep avg) | `1,631.8 tok/s` | **`2,131.8 tok/s`** | **`+30.6%`** (`+20.8%` vs fresh Strata `7c98495a` `1,765 tok/s`) |
| **`F5` `64K` warm `~2.8K`-delta TTFT** (`C=1`, 2-rep avg) | `3.371 s` | **`2.036 s`** | **`-39.6%`** |
| **`F5` `126K` cold pure prefill** (`C=1`) | `1,341.6 tok/s` (`82.15 s`) | **`2,014.8 tok/s`** (`54.70 s`) | **`+50.2%`** (`+8.4%` vs fresh Strata `7c98495a` `1,859 tok/s`) |
| **`F5` parity, VRAM, needles & leaks** | `11,907 MiB` peak | **`0`-bit diff (`64K`/`126K`), `+0 MiB` VRAM, `12/12` `18K–128K` needles, `0` leaks** | `128K` needle walls `109/100/100 s → 69/40/39 s` |
| **`F1` `BGEN` warm reuse (`growth-16k-C4`)** | `0.0%` (`~5.5k` phantom prefill) | **`73.14%` `cache_hit_rate`**, physical **`1,396.4 tok/s`** prefill | `BGEN` field 8 emits `r.adopted_cells` |
| **`F2` `/v1/models` `context_length` (`fixed-128k-C1`)** | `ctx=None`, `42.9%` HTTP `400`s | **`ctx=131072`**, **`0%` errors**, `context_guard_stops=1`, `needle=1/1` | Top-level `context_length` + `meta.n_ctx` fallback |
| **`F3` pure active / fleet decode split** | Wall-contaminated `decode_tok_s` | `BDONE` appends `active_decode_ms` & `fleet_decode_ms`; `decode_tok_s = 18.40` on `growth-16k-C4` | Backwards-compatible 5/6/7-field `BDONE` |
| **`F4a` auto `--prefix-cache-entries`** | `12` conversations | **`16` conversations** under `--batch auto` | Explicit CLI / `HG_PREFIX_ENTRIES` wins verbatim |

*(Note: experimental `F4b` `HG_V021_C4_COALESCE` won `growth-4k-C4` `tpot_p50 -16.8%` but regressed `growth-16k-C4` `ttft_p50 +22.5%..+29.0%` and was archived to `origin/exp/v021-f4b-c4-coalesce` rather than shipped on `main`.)*

---

## Measured `v0.2.0` Full `4K–128K` Agentic Benchmark Board

### Provenance & Hardware Fingerprint

- **Engine:** HydraGen `v0.2.0` (`engine=0.2.0`, `feat/v020-release-cut @ dd5560d7c16ccf2f905a101ee4ce3ecdd1e73798`, `main @ 9db1b16f` + version/docs bump).
- **Gated Linux `T=16` Binary (`the Linux RTX 3080 Ti 12 GB test host`):** `hydragen_serve` md5 `35381b887c1f6bc529dfbca0f0d84610`, sha256 `308441bfa0546a7e671333f13e030c679413ee41450249d2ba96a2a002478c0b` (asserted pre-launch and post-run; Gate 1 exact `{cuda_spill_guard, ple_parity}` `RC=0`, default-ON Gate 2 `8/8` exact vs `8c14097c`/`5994c3dc`).
- **Rig (`the Linux RTX 3080 Ti 12 GB test host`, identical hardware to the `v0.1.0` baseline):**
  - **GPU:** NVIDIA GeForce RTX 3080 Ti (`12,288 MiB` VRAM, driver `595.112.07`, vBIOS `94.02.71.80.74`).
  - **Power Clamp:** **260.00 W enforced power limit** (`gpu-management.service` active; verified read-only before/after; peak observed under `128k` load `223.5 W` @ `100%` util).
  - **Host:** AMD Ryzen 9 5900X (12-core / 24-thread), `60 GiB` RAM, Ubuntu 26.04 LTS (kernel `7.0.0-48-generic`), boot-id pin `ea653ca2-4f60-4d21-9244-87ba70c4d001` unchanged across all 6 stages.
  - **Model:** Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS (2-shard GGUF + PLE + `engine/data/expert-profile.bin` md5 `ff1bc654…`).
- **Certified Shipped Flags & Clean Environment:**
  - `--max-context 131072 --batch auto --vram-reserve-mib 1536 --prefill-chunk 7168 --prefix-cache-tokens 65536` (`context=131072`, `batch_slots=16`, `boot_tier=6394 MiB`, `draft_mode=none`, `spec_pilot=0`, `pingpong=1`, `state_io=1`, `basinkv=1`, `coalesce_prefill=4`, `HG_M9B_BASIN_DEDUP/CKPT/HYBRID_RESTORE=1` default-ON).
  - **Zero `HG_*` / `STRATA_*` / `HYDRAGEN_V2_*` env overrides** (explicitly asserted `HYDRAGEN_V2_RES_VERIFY` and `HG_RES_VERIFY` unset across `/proc/*/environ` of `flock -> server.py -> hydragen_serve` at every stage boundary).
- **Matrix & SLO Template:** `bench/agentic/` (with PR #5/#6/#7 fixes), closed-loop `C = 1/2/4/8/16`, `fixed` + `growth`, seed `1234`, warmup `20` req / steady `>= 200` req or `>= 300 s`, repeats `4k = 3`, `8k/16k/32k/64k/128k = 1`, plus warm-cold `C=2`, per-cell canaries, and `C=16` batch invariance. SLO: `P95 TTFT < 2.0 s` (`<= 32k`; `< 8.0 s` at `128k`), `P95 TPOT < 50 ms`, `err < 0.1%`.
- **Coverage & Totals:** **All 6 stages (`4k`, `8k`, `16k`, `32k`, `64k`, `128k`) completed `rc=0`** (`80` matrix cell runs + `12` warm-cold, `5,078` matrix requests, `0` `refusals_503`, `0` `refusals_429`, `0` empty outputs, `0` `OVERLOADED`/`cuBLAS`/livelock/abort lines across `607,740` server log lines).

---

### `v0.2.0` vs `v0.1.0` Headline Deltas (Same Rig, Same Suite, Same Flags)

| Metric | `v0.1.0` Baseline (`8030f9c4`) | `v0.2.0` (`35381b88`) | Delta |
|---|---|---|---|
| **`refusals_503`** | **`4,392`** (`4k` 2,722 / `8k` 910 / `16k` 758 / `32k` 2) | **`0`** | Refusal storm eliminated (`vram_elastic` grow-back latch + `M7-C` FIFO latch) |
| **`refusals_429`** | `0` | `0` | — |
| **SLO Passes** | `2` cells (`growth-8k-C1` 1.90 s, `growth-16k-C1` 1.92 s; `4k` `0/30`) | **`8` cell runs: `growth-C1` at EVERY size `4k → 128k`** | `growth-C1` sub-2 s everywhere (`4k` `2.66–2.81 s → 1.90–1.91 s`) |
| **Matrix Coverage** | `4k/8k/16k` + partial `32k` fixed C1/C2 (`64k`/`128k` blocked by SIO livelock & KV abort) | **All 6 sizes × 2 modes × 5 C complete (`rc=0`)** | `32k` C≥4, all `64k`, and all `128k` newly measured |
| **`128k` Canary** | **`0.20`** (prefill abort at 78,848 tok) | **`1.00` at every C (`5/5` through `80/80`)** | `128k` KV exhaustion & post-error cleanup resolved |
| **`fixed-C1` TTFT p95** | `4k` 2.12–2.45 s · `8k` 3.58 s · `16k` 10.08 s · `32k` 23.74 s | `4k` 2.02–2.09 s · `8k` 2.76 s · `16k` 7.76 s · `32k` **15.71 s (`-34%`)** · `64k` 52.77 s · `128k` 113.95 s | **`-20%` to `-34%`** where comparable |
| **High-C Error Rate** | `4k` C8/C16: `85.6%` / `96.1%` (refusal-driven) | **`0%`** everywhere except `fixed-128k` boundary `400`s | Honest served load replaces refusal noise |
| **`4k` C8/C16 `tok/s`** | `33.8` / `45.6` *(refusal-inflated artifact on 4–14% served reqs)* | `13.0` / `7.5` fixed, `12.4` / `12.4` growth (`0%` err) | Not apples-to-apples; `v0.2.0` is honest `0%`-err throughput (see Known Limits) |
| **Batch Invariance (`C=16`)** | `4k`: `2/64` divergent (`3.1%`, sim `0.969`) | **`0/64` (`sim 1.000`) at `4k–64k`**; `128k` `23/64` (deadline abandons) | Clean through `64k`; `128k` boundary flagged below |
| **Server-Log Pathology** | `OVERLOADED` refusals + `26,385` SIO livelock cycles (`2.1 h`) | **`0` hits across `607,740` lines** | Clean |

---

### `v0.2.0` Capability Curves (`4K–128K`, Wall-to-Wall + Pure Engine-Side)

> **Column definitions:** **wall tok/s** = client-visible output tokens ÷ cell wall span; **prefill** / **decode** = engine `/metrics` `server-totals` deltas; **live p50** = engine-sampled live tok/s median; **q p95** / **kv p95** = server queue depth / KV% p95. Across every table below, **`refusals_503 = 0`**, **`refusals_429 = 0`**, **`empty = 0`**, and **canary = `1.00`** at every `C`; **`err = 0%`** on every cell except `fixed-128k` (13 clean HTTP `400` context-window rejects per cell, see Limits).

#### 4k (medians over 3 repeats)

| mode·C | wall tok/s | req/s | TTFT p50/p95/p99 (s) | TPOT p95 (ms) | prefill* | decode* | live p50 | q p95 | kv p95 | cache%* | needle | SLO |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| growth·C1 | 27.9 | 0.17 | 1.85 / 1.91 / 2.98 | 28.6 | 1449 | 42.6 | 42.1 | 0 | 20.1 | 81 | 10/10 | **PASS** |
| growth·C2 | 25.7 | 0.23 | 1.92 / 3.74 / 4.28 | 107.0 | 6549 | 20.1 | 48.0 | 0 | 21.7 | 7 | 14/14 | FAIL |
| growth·C4 | 27.5 | 0.27 | 1.99 / 5.77 / 8.68 | 221.7 | 6248 | 8.8 | 57.8 | 1 | 20.0 | 0 | 17/18 | FAIL |
| growth·C8 | 12.4 | 0.13 | 50.11 / 66.71 / 69.08 | 277.7 | 2427 | 11.5 | 26.7 | 6 | 20.2 | 0 | 13/13 | FAIL |
| growth·C16 | 12.4 | 0.15 | 83.82 / 116.13 / 119.02 | 278.0 | 2517 | 12.8 | 30.1 | 14 | 13.1 | 0 | 14/19 | FAIL |
| fixed·C1 | 22.4 | 0.24 | 1.84 / 2.07 / 2.80 | 27.6 | 1669 | 44.3 | 42.2 | 0 | 18.7 | 77 | 10/15 | FAIL |
| fixed·C2 | 15.9 | 0.30 | 1.93 / 4.55 / 4.83 | 182.9 | 6057 | 16.3 | 44.8 | 1 | 19.1 | 7 | 10/19 | FAIL |
| fixed·C4 | 23.8 | 0.24 | 2.02 / 4.97 / 7.77 | 237.2 | 6585 | 7.9 | 53.5 | 1 | 21.4 | 0 | 9/18 | FAIL |
| fixed·C8 | 13.0 | 0.12 | 51.87 / 67.65 / 72.79 | 221.6 | 2576 | 9.6 | 47.6 | 6 | 18.7 | 0 | 10/16 | FAIL |
| fixed·C16 | 7.5 | 0.16 | 79.96 / 104.56 / 109.19 | 354.6 | 2534 | 6.7 | 40.9 | 14 | 14.5 | 0 | 13/20 | FAIL |

#### 8k (`r = 1`)

| mode·C | wall tok/s | req/s | TTFT p50/p95/p99 (s) | TPOT p95 (ms) | prefill* | decode* | live p50 | q p95 | kv p95 | cache%* | needle | SLO |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| growth·C1 | 18.1 | 0.26 | 1.83 / 1.91 / 2.92 | 27.8 | 1567 | 42.3 | 41.1 | 0 | 18.5 | 77 | 13/15 | **PASS** |
| growth·C2 | 20.7 | 0.29 | 1.90 / 3.75 / 3.85 | 156.1 | 5396 | 16.7 | 47.2 | 1 | 18.2 | 7 | 15/19 | FAIL |
| growth·C4 | 34.4 | 0.19 | 1.96 / 3.88 / 5.41 | 155.2 | 6311 | 11.0 | 63.1 | 1 | 18.4 | 0 | 16/16 | FAIL |
| growth·C8 | 11.5 | 0.18 | 35.93 / 49.32 / 51.81 | 191.0 | 2855 | 11.3 | 12.5 | 6 | 20.2 | 0 | 13/18 | FAIL |
| growth·C16 | 18.7 | 0.15 | 65.14 / 111.28 / 131.76 | 287.3 | 2585 | 9.1 | 44.5 | 14 | 13.9 | 0 | 19/21 | FAIL |
| fixed·C1 | 14.0 | 0.28 | 1.86 / 2.76 / 2.80 | 26.8 | 1699 | 43.4 | 39.6 | 0 | 22.3 | 78 | 16/18 | FAIL |
| fixed·C2 | 8.1 | 0.37 | 2.20 / 5.28 / 6.03 | 212.8 | 5795 | 10.9 | 23.2 | 1 | 24.0 | 17 | 16/23 | FAIL |
| fixed·C4 | 9.3 | 0.33 | 2.79 / 10.82 / 13.95 | 545.4 | 6280 | 4.0 | 20.9 | 2 | 21.1 | 0 | 19/23 | FAIL |
| fixed·C8 | 2.9 | 0.13 | 46.69 / 60.26 / 61.15 | 1014.1 | 2416 | 1.7 | – | 6 | 19.9 | 0 | 12/15 | FAIL |
| fixed·C16 | 2.5 | 0.11 | 103.28 / 122.08 / 125.02 | 523.9 | 2159 | 3.2 | 19.6 | 15 | 17.4 | 0 | 20/21 | FAIL |

#### 16k (`r = 1`)

| mode·C | wall tok/s | req/s | TTFT p50/p95/p99 (s) | TPOT p95 (ms) | prefill* | decode* | live p50 | q p95 | kv p95 | cache%* | needle | SLO |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| growth·C1 | 23.8 | 0.20 | 1.83 / 1.90 / 1.93 | 28.4 | 1576 | 42.3 | 41.7 | 0 | 18.8 | 75 | 13/14 | **PASS** |
| growth·C2 | 25.7 | 0.23 | 1.90 / 3.06 / 4.29 | 72.9 | 6234 | 18.3 | 47.7 | 0 | 22.0 | 2 | 15/15 | FAIL |
| growth·C4 | 24.7 | 0.29 | 1.97 / 5.85 / 16.39 | 235.7 | 5526 | 7.9 | 54.4 | 2 | 20.2 | 0 | 18/19 | FAIL |
| growth·C8 | 21.4 | 0.16 | 28.52 / 55.07 / 59.86 | 99.0 | 3111 | 15.9 | 41.3 | 6 | 14.1 | 0 | 16/20 | FAIL |
| growth·C16 | 19.0 | 0.14 | 65.90 / 113.91 / 123.36 | 228.4 | 2437 | 6.8 | 44.6 | 12 | 13.8 | 0 | 20/21 | FAIL |
| fixed·C1 | 6.9 | 0.24 | 2.59 / 7.76 / 8.27 | 26.5 | 1610 | 41.9 | 40.6 | 0 | 28.4 | 80 | 10/15 | FAIL |
| fixed·C2 | 11.8 | 0.22 | 2.72 / 9.48 / 10.21 | 372.4 | 6478 | 9.4 | 43.2 | 1 | 29.9 | 16 | 11/14 | FAIL |
| fixed·C4 | 6.2 | 0.12 | 11.21 / 29.12 / 31.59 | 746.6 | 4460 | 3.3 | 3.2 | 3 | 28.1 | 0 | 12/13 | FAIL |
| fixed·C8 | 1.7 | 0.07 | 79.82 / 98.13 / 114.70 | 765.4 | 2201 | 2.2 | – | 7 | 23.9 | 0 | 13/14 | FAIL |
| fixed·C16 | 3.2 | 0.07 | 149.77 / 170.85 / 282.83 | 658.4 | 2147 | 2.6 | – | 14 | 21.6 | 0 | 18/20 | FAIL |

#### 32k (`r = 1` — `C≥4` & `growth` newly unlocked in `v0.2.0`)

| mode·C | wall tok/s | req/s | TTFT p50/p95/p99 (s) | TPOT p95 (ms) | prefill* | decode* | live p50 | q p95 | kv p95 | cache%* | needle | SLO |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| growth·C1 | 20.5 | 0.24 | 1.83 / 1.89 / 1.95 | 27.7 | 1582 | 42.8 | 41.3 | 0 | 17.9 | 75 | 13/16 | **PASS** |
| growth·C2 | 22.9 | 0.27 | 1.91 / 3.83 / 4.80 | 180.6 | 5644 | 17.7 | 48.0 | 1 | 20.4 | 10 | 14/18 | FAIL |
| growth·C4 | 28.3 | 0.28 | 1.96 / 3.95 / 6.83 | 155.9 | 5236 | 8.9 | 55.0 | 2 | 17.6 | 0 | 23/24 | FAIL |
| growth·C8 | 17.9 | 0.15 | 26.92 / 52.56 / 56.09 | 539.5 | 2972 | 7.3 | 41.6 | 6 | 17.6 | 0 | 18/19 | FAIL |
| growth·C16 | 14.4 | 0.15 | 80.71 / 99.59 / 102.11 | 165.1 | 2558 | 13.0 | – | 14 | 13.3 | 0 | 18/20 | FAIL |
| fixed·C1 | 6.4 | 0.15 | 3.26 / 15.71 / 16.36 | 27.2 | 1449 | 41.3 | 40.3 | 0 | 40.9 | 83 | 10/11 | FAIL |
| fixed·C2 | 8.8 | 0.14 | 3.37 / 19.45 / 21.19 | 176.1 | 6632 | 7.2 | 40.4 | 1 | 40.9 | 4 | 10/11 | FAIL |
| fixed·C4 | 3.0 | 0.12 | 15.10 / 41.58 / 59.20 | 1471.0 | 4659 | 1.7 | 2.5 | 3 | 36.1 | 0 | 14/14 | FAIL |
| fixed·C8 | 1.2 | 0.03 | 160.16 / 178.09 / 187.09 | 1643.7 | 1900 | 2.2 | 27.3 | 7 | 36.1 | 0 | 7/10 | FAIL |
| fixed·C16 | 3.3 | 0.03 | 328.53 / 354.13 / 354.43 | 1345.4 | 1908 | 4.2 | – | 14 | 31.7 | 0 | 16/17 | FAIL |

#### 64k (`r = 1` — newly unlocked in `v0.2.0`)

| mode·C | wall tok/s | req/s | TTFT p50/p95/p99 (s) | TPOT p95 (ms) | prefill* | decode* | live p50 | q p95 | kv p95 | cache%* | needle | SLO |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| growth·C1 | 20.3 | 0.24 | 1.82 / 1.89 / 1.95 | 27.6 | 1573 | 42.2 | 41.3 | 0 | 20.2 | 77 | 13/14 | **PASS** |
| growth·C2 | 30.3 | 0.20 | 1.89 / 2.91 / 3.62 | 130.7 | 5964 | 19.9 | 50.0 | 0 | 18.8 | 3 | 15/15 | FAIL |
| growth·C4 | 25.9 | 0.21 | 1.96 / 4.88 / 11.37 | 228.9 | 5764 | 9.0 | 56.7 | 1 | 20.9 | 0 | 15/15 | FAIL |
| growth·C8 | 13.4 | 0.14 | 48.96 / 63.84 / 64.90 | 173.9 | 2712 | 11.5 | 17.5 | 6 | 17.9 | 0 | 11/15 | FAIL |
| growth·C16 | 18.6 | 0.15 | 65.73 / 128.83 / 133.03 | 337.4 | 2559 | 8.9 | 30.3 | 14 | 15.3 | 0 | 19/21 | FAIL |
| fixed·C1 | 4.5 | 0.07 | 3.64 / 52.77 / 52.95 | 27.9 | 1183 | 41.8 | 40.7 | 0 | 61.4 | 80 | 6/7 | FAIL |
| fixed·C2 | 2.0 | 0.09 | 4.17 / 61.34 / 62.90 | 2403.0 | 5918 | 3.0 | 45.8 | 1 | 61.4 | 21 | 8/8 | FAIL |
| fixed·C4 | 0.5 | 0.01 | 182.10 / 261.35 / 261.35 | 3548.1 | 1405 | 0.5 | – | 3 | 65.6 | 0 | 5/6 | FAIL |
| fixed·C8 | 0.3 | 0.01 | 364.46 / 407.93 / 418.20 | 4003.1 | 1372 | 0.5 | 32.0 | 7 | 58.9 | 0 | 8/9 | FAIL |
| fixed·C16 | 0.3 | 0.01 | 821.08 / 853.06 / 919.22 | 3664.2 | 1357 | 0.6 | 0.4 | 15 | 54.5 | 0 | 15/16 | FAIL |

#### 128k (`r = 1` — newly unlocked in `v0.2.0`; `fixed-128k` has 13 boundary `400`s/cell)

| mode·C | wall tok/s | req/s | TTFT p50/p95/p99 (s) | TPOT p95 (ms) | prefill* | decode* | live p50 | q p95 | kv p95 | cache%* | needle | SLO |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| growth·C1 | 27.1 | 0.17 | 1.83 / 1.88 / 1.88 | 27.8 | 1569 | 42.7 | 41.7 | 0 | 20.2 | 77 | 11/11 | **PASS** |
| growth·C2 | 19.2 | 0.31 | 1.90 / 4.15 / 4.91 | 133.4 | 5134 | 17.0 | 45.7 | 1 | 17.6 | 11 | 17/20 | FAIL |
| growth·C4 | 26.0 | 0.29 | 1.97 / 4.71 / 6.98 | 252.1 | 6012 | 8.0 | 59.7 | 1 | 20.2 | 0 | 15/16 | FAIL |
| growth·C8 | 20.7 | 0.15 | 37.82 / 69.64 / 70.38 | 128.1 | 3136 | 15.6 | 50.4 | 6 | 17.3 | 0 | 17/18 | FAIL |
| growth·C16 | 13.0 | 0.16 | 63.59 / 108.80 / 112.64 | 257.8 | 2495 | 7.1 | 27.1 | 14 | 15.6 | 0 | 18/21 | FAIL |
| fixed·C1 | 0.2 | 0.02 | 111.30 / 113.95 / 113.95 | 25.3 | 1164 | 40.1 | 20.0 | 0 | 100 | 0 | 13/14 | FAIL |
| fixed·C2 | 0.2 | 0.01 | 214.71 / 216.11 / 216.11 | 25.4 | 1204 | 40.6 | – | 1 | 100 | 0 | 15/15 | FAIL |
| fixed·C4 | 0.1 | 0.01 | 445.08 / 446.41 / 446.41 | 27.1 | 1172 | 40.5 | 35.2 | 3 | 100 | 0 | 15/17 | FAIL |
| fixed·C8 | 0.1 | 0.01 | 896.29 / 898.25 / 898.25 | 24.9 | 1173 | 40.9 | 41.0 | 7 | 100 | 0 | 19/21 | FAIL |
| fixed·C16 | 0.1 | 0.01 | 1788.07 / 1801.44 / 1913.90 | 27.9 | 1173 | 40.7 | 39.5 | 15 | 100 | 0 | 25/29 | FAIL |

*\*Accounting caveats (tracked in `v0.2.1` `F1` and `F3`): `BGEN` (`C≥2`) admission `DONE` hardcodes field 8 (`reused`) to `0`, which both under-reports `cache%` at `C≥2` and inflates `server-totals` `prefill` (`5.1–6.6k tok/s` at `C2/C4`); `server-totals` `decode` sums per-slot wall including mid-decode `bulk_prefill` pauses from peer slots.*

---

### Quality, Warm-Cold & Known `v0.2.0` Limits (All Tracked for `v0.2.1` `F1–F5`)

- **Canaries:** `1.00` at every `C` and every size (`4k` through `128k` `C=16`, `80/80`).
- **In-cell needle recall:** `1,088/1,312` (`82.9%` overall; `73.5%` at `4k` → `91.3%` at `64k`, `90.7%` at `128k`; low fixed-mode C1/C2 cells reflect the turn-0 tool-call instruction conflict documented in `v0.1.0`).
- **Degeneracy:** `empty = 0` across all `5,078` requests (`truncated = 411`, `premature_eos = 2,239`, matching baseline workload characteristics).
- **Warm-cold (`C=2`, all stages):** `err = 0%`, `TTFT p50 = 1.89–1.91 s` warm and cold across all nominal sizes (growth sessions cap at `~25–31k` realized tokens).
- **Batch invariance (`C=16`):** **`0/64` divergent (`sim 1.000`) at `4k`, `8k`, `16k`, `32k`, and `64k`**.
- **Disclosed `v0.2.0` anomalies & limits (tracked in `v0.2.1` `F1–F5` and `v0.4.0` `M13`):**
  1. **`fixed-128k` context-window boundary (`v0.2.1` `F2`):** `13` clean HTTP `400` `"request exceeds the context window"` rejects per cell (`131,039` prompt tokens vs `131,072` window) because `/v1/models` nests `meta.n_ctx` while `bench/agentic` checks top-level `context_length`, leaving `context_guard` disabled (`ctx=None`).
  2. **`128k C=16` invariance deadline (`23/64` divergent, `sim 0.641`):** `13/16` workers hit the battery deadline under `~30 min` full-window queueing (`fixed-128k-C16` TTFT p95 `1,801 s`); every divergence is `first_diff=0, sim=0.0` (abandoned vs completed lane), not numerical drift (`128k C=16` canaries remain `80/80 = 1.00`).
  3. **`fixed-64k C=4..16` queueing collapse & high-C batch decode (`v0.2.1` `F3`/`F4`, `v0.4.0` `M13`):** `fixed-64k` `C4/C8/C16` collapses to `0.3–0.5 tok/s` (`TPOT p95 3.5–4.0 s`, `err 0%`); `growth` `C≥8` runs `7–16 tok/s` pure decode (`TTFT p95 49–133 s`, `err 0%`).
  4. **`>24K` `BasinKV` prefill step-down (`v0.2.1` `F5`):** solo `fixed-C1` pure prefill steps down past the 24K spill threshold (`1,699 → 1,449 → 1,183 → 1,164 tok/s` at `8k → 32k → 64k → 128k`) and warm `3K` TTFT doubles (`1.83 s → 3.64 s` at `64k`).
  5. **`BGEN` `cached_tokens` & `server-totals` `prefill`/`decode` accounting (`v0.2.1` `F1`/`F3`):** noted under the capability tables above.

### Reproduction & Artifacts (`the Linux RTX 3080 Ti 12 GB test host`)

- Suite: `bench/agentic/` (`bench/agentic/README.md`, `PORTING.md`).
- Run root (`145 MB`, intact): `<workspace>/v020-agentic-bench/` (`20261221-104645_v020-rc-4k`, `20261221-143701_v020-rc-8k`, `20261221-173038_v020-rc-16k`, `20261221-190634_v020-rc-32k`, `20261221-205728_v020-rc-64k`, `20261221-235709_v020-rc-128k`, `server-v020r.log`, `drive-v020r.out`).

---

## Historical `v0.1.0` Agentic Baseline (Locked Reference)

<details>
<summary>Expand locked <code>v0.1.0</code> baseline tables (<code>bd3bc573</code>, binary md5 <code>8030f9c4257dfbee466d66f5732e594c</code>)</summary>

- **Coverage:** `4k` (`r=3`), `8k` (`r=1`), `16k` (`r=1`), partial `32k` fixed C1/C2 only (`32k` growth + C≥4, `64k`, `128k` blocked by SIO-restore livelock and `128k` KV-pool exhaustion at `78.8k` tokens — both fixed in `v0.2.0`).
- **SLO verdict:** `growth-8k-C1` (`18.9 tok/s`, TTFT p95 `1.90 s`, TPOT p95 `28.6 ms`, `0%` err) and `growth-16k-C1` (`21.9 tok/s`, TTFT p95 `1.92 s`, TPOT p95 `28.2 ms`, `0%` err) only (`4k` `0/30` SLO-evaluated).
- **`refusals_503` total:** **`4,392`** (`4k` 2,722, `8k` 910, `16k` 758, `32k` 2; `refusals_429 = 0`).
- **4k medians (`r=3`):** C1 `27.2 tok/s` (TTFT p95 `2.78 s`, TPOT `29.6 ms`, err `2.128%`); C2 `22.6` (`3.64 s`, `130.8 ms`, `0%`); C4 `27.1` (`4.81 s`, `179.7 ms`, `11.1%`); C8 `33.8` (`9.85 s`, `366.0 ms`, `85.6%`); C16 `45.6` (`5.86 s`, `111.8 ms`, `96.1%`).
- **Canaries:** `8k=1.00, 16k=1.00, 32k=1.00, 64k=1.00, 128k=0.20`; `4k` C=16 invariance `2/64` divergent (`sim 0.969`).
- **Artifacts (`the Linux RTX 3080 Ti 12 GB test host`):** `<bench-output-dir>/v010-agentic-bench/20261218-054834_v010-baseline-4k-honest/` and `<bench-output-dir>/v010-agentic-bench/20261218-084106_v010-baseline-8k-128k-honest/`.

</details>

---

## Verification Suites Available Today

### 1. C++ Engine Unit Suite

Runs non-model unit tests covering `VramPool`, `PagedKV`, `BasinKV` (including `M9-B` B1–B4 dedup/hybrid-ckpt/hybrid-restore/`--park`), `StateIOService`, `hg_env` precedence and default predicates, demand-aware tier-keep sizing, and hybrid CPU pool affinity/thread resolution:

```bash
./build/hydragen_v2_core_test --unit
```

*(Requires an idle NVIDIA GPU or ≥ 2 GiB free VRAM for the CUDA context checks.)*

### 2. Python Serve & Telemetry Suite

From `engine/`:

```bash
# Targeted telemetry, hg_env, and Prometheus checks
python -m unittest serve.test_hg_env serve.test_monitor serve.test_prometheus

# Full serve suite
python -m unittest discover -s serve -t . -p "test_*.py"
```

---

## Milestone Verification Reports & Archives

- **Per-milestone `v0.1.0`, `v0.2.0` & `v0.2.1` verification packets:** [docs/reports/](reports/) (including [report-v021-fixes.md](reports/report-v021-fixes.md), [report-m9s-stability.md](reports/report-m9s-stability.md), [report-m7c-queue-rename.md](reports/report-m7c-queue-rename.md), [report-m9b-basinkv.md](reports/report-m9b-basinkv.md), [report-m6-release.md](reports/report-m6-release.md), and [report-m6-windows.md](reports/report-m6-windows.md)).
- **Full notarized experiment ledger:** [docs/CHANGES.md](CHANGES.md).
- **Historical `v0.0.2` (Strata-fork era) benchmark tables:** [docs/archive/BENCHMARKS-v0.0.2.md](archive/BENCHMARKS-v0.0.2.md) and [docs/archive/FINAL_REPORT-2026-11-12.md](archive/FINAL_REPORT-2026-11-12.md).
