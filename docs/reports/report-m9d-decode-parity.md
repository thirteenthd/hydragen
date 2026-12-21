# Stage M9-D Report — Strata Decode Parity Levers (`D1`–`D4`)

- **Lane:** `feat/m9d-decode-parity-v020-376` (cut from `main @ 9db1b16f5e8ccc3e068e4bc6955188de84981df5`)
- **Archived full implementation (including `D3` SM-wait whole-step graph & `D2b` `21d0dd48`):** `origin/exp/m9d-ws-sm-wait` & `C:\DevOps\HydraGen-archive\570-prune\m9d-lane-570.bundle`
- **Merged deliverable on `main`:** **NONE** (Architect Option 1 ruling `msg_959fc75bb667` — `D1`, `D2a`, `D2b`, and `D3` all closed as honest negatives/washes; `main` untouched at `9db1b16f`, zero dead `HG_M9D_*` levers, zero `G2` re-bank).
- **Rig (`ms01`):** RTX 3080 Ti 12 GB (`sm_86`, 260.00 W clamp read-only, boot-id `ea653ca2-4f60-4d21-9244-87ba70c4d001`, CUDA 13.1, `STRATA_WINDOW_MAX_T=16`), Qwen3.8-Flash-Next IQ3_XXS.

---

## 1. Scope & Owner Refinement

Stage `M9-D` evaluated the four Strata decode-parity levers (`D1` PCIe+CPU miss splitting, `D2` residency convergence + `bulk_close` refill fix, `D3` solo `C=1` 1-thread SM `wait_flag_ge` whole-step graph replacing `M9-C`'s `WAIT_VALUE_32`, and `D4` speculative drafting `S1`/`S2`). Per owner refinement (`msg_487a07b80935`), `D4` (`--spec 6` / `DFlash2`) and heavy `C=4`/`128K` boards were parked until raw undrafted decode (`C=1 --spec 0`) proved a real `tok/s` lift.

---

## 2. Phase 1 Zero-Edit Diagnostic & Harness Confounder Discovery

Phase 1 ran 8 arms on frozen binary `35381b887c1f6bc529dfbca0f0d84610` (`BASECFG` posture, `--spec 0`). During Phase 2 inspection of `q-d3.eng.log`, we exposed a major pre-existing harness confounder in `BASECFG`: `"HYDRAGEN_V2_RES_VERIFY": "2"` combined with `adapt_law=1 (cadence 1)` was executing **2,314–2,350 synchronous `cudaMemcpy(..., DeviceToHost)` read-backs** across 1,239 windows (`~2.0 ms/tok` pure debug stall).

### Table A: Phase 1 Diagnostic (`BASECFG`, `HYDRAGEN_V2_RES_VERIFY=2`, `STRATA_ROUTE_PRIOR=0.8`, frozen `35381b88`)

| Arm (`--spec 0`, `C=1`) | `wall_tps` (3-rep med) | `dec_tps` (3-rep med) | `T=1` `host / gpu / pool` (ms) | `pub_wait` (ms) | Expert Hit % | Slots / `free_mib` | Swaps / PCIe entries |
|---|---:|---:|---|---:|---:|---|---|
| `p1-b0` (control) | `49.11` | `52.53` | `18.93 / 18.30 / 4.19` | `9.87` | `85.09%` | `3,792` / `1490` | `13,824` / `0` |
| `p1-pcie-25` (`HG_PCIE_FRAC=0.25`) | `50.72` (`+3.3%`) | `53.22` (`+1.3%`) | `18.54 / 17.89 / 3.86` | `10.23` | `86.47%` | `3,792` / `1418` | `13,997` / `10,597` (`48/48` addr) |
| `p1-pcie-40` (`HG_PCIE_FRAC=0.40`) | `50.49` (`+2.8%`) | `52.91` (`+0.7%`) | `18.50 / 17.93 / 3.69` | `10.11` | `88.74%` | `3,792` / `1418` | `12,484` / `18,095` (`48/48` addr) |
| `p1-pcie-55` (`HG_PCIE_FRAC=0.55`) | `49.77` (`+1.3%`) | `52.09` (`-0.8%`) | `18.75 / 18.18 / 3.05` | `11.44` | `91.04%` | `3,792` / `1418` | `12,116` / `33,793` (`48/48` addr) |
| `p1-rebal` (`--tier-rebalance 1`) | `51.07` (`+4.0%`) | `53.63` (`+2.1%`) | `18.30 / 17.75 / 3.67` | `10.25` | `86.61%` | `3,998` / `1412` | `11,753` / `0` |
| `p1-ep4` (`adapt_law=0 --residency-epoch 4`) | `42.09` (`-14.3%`) | `44.13` (`-16.0%`) | `21.15 / 17.96 / 4.40` | `13.45` | `82.63%` | `3,792` / `1490` | `71,623` (`120.1 GiB` thrash) |
| `p1-b0-65k` (`113K` cold -> 256 raw dec) | — | `45.42` | `22.19 / 21.11 / 4.83` | `12.14` | `82.99%` | `3,792` / `582` | `5,107` (`20.0/tok`) |
| `p1-rebal-65k` (`113K` cold -> 256 raw dec) | — | `44.76` | `22.27 / 21.38 / 5.14` | `12.32` | `81.84%` | `3,998` / `504` | `5,383` (`21.0/tok`) |

Source discoveries:
1. `ArenaExpertSource::open` (`expert_source.cpp:4006, :4049`) already registers the host expert arena (`48/48 layers device-addressable`).
2. `residency_service.hpp:123` already defaults `adapt_law = 1` (`cadence = 1`); disabling it (`adapt_law=0 --residency-epoch 4`) causes a `-14.3%` regression and `120.1 GiB` swap thrash.

---

## 3. Clean Un-Stalled `RES_VERIFY=0` A/B Tables (Frozen `c523b361`)

`D3` (`HG_M9D_WS_SM_WAIT`) replaced `M9-C`'s top-level `BatchMemOpNode(WAIT_VALUE_32)` with a 1-thread SM wait-and-reset kernel **inside `THEN (cond == 1)` only** (zero wait/barrier on all-hit `ELSE` layers, zero `BatchMemOpNode`/`CgDriver`), restored concurrent `sh_stream_` `shared_expert_multi`, eliminated the `ws_worker_` mutex/CV via main-thread inline polling with a GPU `done` flag, and removed unconditional `96 KiB` `res_dev_` H2D copies.

- **Parity (`HG_RES_ASYNC=0`, `C=1 --spec 0`):** **`q-par-b0 == q-par-d3 == a158c6e7d66337d5` (100% token-exact)**, `replays=95`, `repatch_failures=0`, `fallbacks=0`, `leaks=0`.

### Table B: `HG_ROUTE_PRIOR=0.8`, `HG_RES_VERIFY=0`, `HG_DECODE_TELE=0` (`c523b361`)

| Arm (`--spec 0`, `C=1`) | `wall_med` | `dec_med` | Census (`ms/win`) | Expert Hit % | Pool (`ms` / `ms/call`) | Verdict |
|---|---:|---:|---:|---:|---|---|
| `c-b0-notel` (`B0`) | `53.53` | `56.57` | `16.83` | `85.18%` | `5,456` (`0.083`) | Baseline (removing `RES_VERIFY=2` recovered `~2.0 ms/tok`) |
| `c-d3-notel` (`HG_M9D_WS_SM_WAIT=1`) | `53.78` (`+0.5%`) | `56.55` (`-0.04%`) | `16.78` | `85.85%` | `4,372` (`0.113`) | **Wash** (erased `M9-C`'s `-5.87%` loss; `< +5%` bar) |
| `c-pcie25-notel` (`HG_PCIE_FRAC=0.25`) | `53.70` (`+0.3%`) | `56.48` (`-0.16%`) | `16.68` | `86.84%` | `5,271` (`0.080`) | **Wash** |
| `c-rebal-notel` (`--tier-rebalance 1`) | `53.02` (`-1.0%`) | `55.92` (`-1.15%`) | `16.72` | `86.27%` | `5,280` (`0.080`) | **Wash/Negative** |
| `c-d3-rebal-notel` (`D3 + rebal`) | `51.86` (`-3.1%`) | `54.65` (`-3.39%`) | `17.14` | `86.49%` | `4,662` (`0.121`) | **Negative** |

### Table C: True Shipped `v0.2.0` Defaults (`ZERO` `BASECFG` overrides, `--batch auto`, `HG_ROUTE_PRIOR=0`, `c523b361`)

| Arm (`--spec 0`, `C=1`) | `wall_med` | `dec_med` | Census (`ms/win`) | Expert Hit % | Pool (`ms` / `ms/call`) | Swaps (`GiB`) | Verdict |
|---|---:|---:|---:|---:|---|---|---|
| `s-shipped` (`B0`, `RP=0`) | `44.69` | `47.87` | `20.66` | `68.03%` | `11,297` (`0.172`) | `32,954` (`54.9`) | Baseline |
| `s-shipped-pcie40` (`D1`, `0.40`) | `45.10` (`+0.9%`) | `47.96` (`+0.2%`) | `20.12` | `73.86%` | `10,265` (`0.156`) | `32,959` (`54.9`) | **Wash** |
| `s-shipped-pcie55` (`D1`, `0.55`) | `44.09` (`-1.3%`) | `46.44` (`-3.0%`) | `21.12` | `77.75%` | `8,660` (`0.132`) | `33,710` (`56.2`) | **Negative** |
| `s-shipped-rebal` (`--tier-rebalance 1`) | `43.55` (`-2.6%`) | `46.41` (`-3.0%`) | `21.00` | `67.52%` | `11,676` (`0.177`) | `32,038` (`54.0`) | **Negative** |
| `s-shipped-d3` (`HG_M9D_WS_SM_WAIT=1`) | `43.95` (`-1.7%`) | `47.00` (`-1.8%`) | `20.27` | `68.56%` | `10,027` (`0.180`) | `32,956` (`54.9`) | **Wash/Negative** |
| `s-shipped-rp08` (`HG_ROUTE_PRIOR=0.8`) | `53.66` (`+20.1%`) | `56.56` (`+18.2%`) | `17.04` | `85.96%` | `5,704` (`0.087`) | `13,160` (`21.9`) | Opt-in routing bias (stays default OFF per Strata quality policy) |

### Table D: `--residency-swaps` Cap Sweep on True Shipped `RP=0` (`c523b361`, `ZERO` env overrides)

| Arm | `--residency-swaps` | `wall_med` | `dec_med` | `Δ dec_med` | Census (`ms/win`) | Expert Hit % | Swaps (`GiB`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `sw-384` (shipped) | `384` | `45.36` | `48.34` | `+0.00%` | `20.53` | `67.59%` | `33,153` (`55.2`) | Baseline (`26.78` avg/win) |
| `sw-64` | `64` | `46.22` | `48.81` | **`+0.97%`** | `20.05` | `67.96%` | `31,884` (`53.1`) | Under `+3.0%` keep bar |
| `sw-32` | `32` | `44.42` | `47.52` | `-1.70%` | `20.78` | `66.75%` | `29,197` (`48.5`) | Negative (starves adaptation) |
| `sw-16` | `16` | `44.63` | `47.05` | `-2.67%` | `21.01` | `65.36%` | `19,611` (`32.5`) | Negative |
| `sw-0` | `0` | `36.54` | `38.41` | `-20.54%` | `25.93` | `44.76%` | `0` (`0.0`) | Severe regression |

---

## 4. `D2b` (`HG_M9D_BULK_REFILL_PROFILE`) — Synthetic `113K` Win vs Realistic `8K` `G2` Regression (Closed Workload-Dependent Wash)

On cold `113K` synthetic repetitive filler (`st_.mass_window == 0`, `ewma_permille == 0`), `bulk_close()` (`bulk_prefill.cpp:977`) refilled `2,307` borrowed slots from `count_b_` instead of `model_->expert_ranking()`, so `D2b` lifted `113K` post-prefill decode hit rate `+3.26%`:

| Arm (`113K` cold synthetic -> 256 raw dec, `--spec 0`, `RP=0.8`) | `dec_tps` | `T=1` `host / gpu / pool` (ms) | Expert Hit % | Swaps |
|---|---:|---|---:|---:|
| `p1-b0-65k` (shipped OFF) | `45.42` | `22.19 / 21.11 / 4.83` | `82.99%` | `5,107` |
| `q-d2-65k` (`D2b` ON) | `46.31` (`+2.0%`) | `21.73 / 20.67 / 4.29` (`-0.46 ms`) | `86.25%` (`+3.26%`) | `4,933` |
| `q-d2d3-65k` (`D2b + D3 + rebal`) | `47.00` (`+3.5%`) | `21.19 / 20.48 / 3.30` (`-1.00 ms`) | `87.20%` (`+4.21%`) | `4,702` |

However, when `D2b` (`feat/m9d-d2b-bulk-refill @ 21d0dd48`, `HG_M9D_BULK_REFILL_PROFILE` default ON) ran `ms01` `T=16` `G2` (`15714a5e`, `G1` PASS, Windows `W1-Rel` PASS), `G2` hard-stopped on banked hash equality across all 4 arms (all 8 legs `r1==r2` deterministic, `bx==bl`, `0` leaks/errors: `pin` `8c14097c -> 8f9ecb9f`, `up` `5994c3dc -> efd69d71`), AND exposed that **`count_b_` actually beats generic global `expert_ranking()` on realistic `8K` single-topic prompts**:

| `G2` `8K` Arm (4 prompts × 32 decode tok) | Shipped `v0.2.0` (`count_b_`) | `D2b` ON (`21d0dd48`, `fallback_ranking`) | Delta |
|---|---|---|---|
| **`bx_up` (`8K`, `RP=0`)** | Hit **`70.49%`**, `32.71 ms/win`, `17,265` swaps | Hit `69.69%`, `33.09 ms/win`, `18,205` swaps | **`-0.80%` hit, `+0.38 ms/win`, `+940` swaps** |
| **`bx_pin` (`8K`, `RP=1`)** | Hit **`89.42%`**, `25.26 ms/win`, `13,875` swaps | Hit `89.19%`, `24.94 ms/win`, `13,518` swaps | `-0.23%` hit, `-0.32 ms/win` |

**Cause:** On realistic `8K` single-topic prompts, `count_b_` retains the prompt's own topic experts for immediate decode continuation, whereas replacing it with generic global `expert_ranking()` loses topic locality and alters `G2` placement hashes.

---

## 5. Final Disposition (Architect Option 1 Ruling `msg_959fc75bb667`)

- **Closed Honest Negatives / Workload-Dependent Washes (zero dead `HG_M9D_*` code on `main`, zero `G2` re-bank):**
  - `D1` (`HG_PCIE_FRAC` Mode 2), `D2a` (`--tier-rebalance 1`, `adapt_law=0 --residency-epoch 4`, `--residency-swaps` cap reduction), `D2b` (`HG_M9D_BULK_REFILL_PROFILE`, `21d0dd48`), and `D3` (`HG_M9D_WS_SM_WAIT`, `c91a020c`). All preserved at `origin/exp/m9d-ws-sm-wait` and `m9d-lane-570.bundle`.
- **Parked:** `D4` (`DFlash2` `S1`/`S2`) per owner refinement (`msg_487a07b80935`); `HG_ROUTE_PRIOR` remains opt-in (default `0`, matching Strata `0.2.7` quality policy).
- **Harness Law Banked:** Legacy `BASECFG` debug override `HYDRAGEN_V2_RES_VERIFY=2` executes `~2,350` synchronous D2H read-backs (`~2.0 ms/tok` stall); all performance and `bench/agentic/` runs must explicitly assert `HYDRAGEN_V2_RES_VERIFY` and `HG_RES_VERIFY` are unset (`=0`).
- **Next:** `main` remains clean at `9db1b16f`; `bot:Tester` `bench/agentic/` `4K–128K` suite resumed on the already strictly zero-fail-gated `feat/v020-release-cut @ dd5560d7` (`engine=0.2.0`, md5 `35381b887c1f6bc529dfbca0f0d84610`).
