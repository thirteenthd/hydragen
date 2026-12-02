# v0.0.6 — VRAM Reclamation First, Then Unified Wide-Batch Serving

Status: owner ruling 2026-12-01 (Item #1 `e31`) after §298 C0 killed two-batch ping-pong (`A ∥ B`). This doc supersedes `v0.0.5`'s ping-pong premise while retaining its spin-free/indirect-slot lessons, the banked `epoch-292` (`73064891`) M1 epoch cache, and the `opt298` fixed-token measurement law.

## 1. What §290–§298 Proved (Constraints Carried Forward)

1. **Never split concurrent decode streams into `A ∥ B` microbatches on CPU-pool-bound MoE (§298 C0).** Splitting 4 rows into 2+2 broke cross-stream union-of-misses deduplication, inflating CPU pool work by **+44%** (`35.0 ms` in single 4-row batch vs `50.3 ms` across 2+2) and losing `-19.5% / -20.8%` tok/s (`39.4/38.7` vs legacy4 `48.9 tok/s`, step ratio `1.77×/1.74×`). Keeping all active streams in **one wide batch** is strictly superior.
2. **Preserve intra-layer P6 GPU-resident ∥ CPU-miss overlap (§291, §298).** Single 4-row `fork4` lost `+6–8%` vs `legacy4` (`86.6–88.7 ms` vs `81.8 ms`) because launching `post(l)` only after `pool()` returned serialized GPU resident experts behind CPU misses. Legacy P6's resident-first plan (`flagA`) already overlaps them (`0.06 ms/layer` host stall).
3. **Spin-free segmented capture itself is cheap and bit-exact (§298 C0).** `120/120` greedy parity, `max|dlogit| = 0.000e+00`, `0` spin-wait nodes across 2,405 kernels, and `0.36–0.43 ms` orchestration across 48 layers (`0.008 ms/layer`).
4. **The real physical ceilings on 12 GB RTX 3080 Ti:**
   - **VRAM capacity / miss fraction (§290):** `1,810` slots (`37/layer`) gives `69.0%` coverage (`31%` miss → saturating 11 CPU cores + PCIe); `3,836` slots (`80/layer`) gives `84.3%` coverage (`16%` miss — halving miss work). Today's canonical config locks `2.33 GiB` in static `--batch 4` slot sessions and `~1.01 GiB` in batch-unused MTP draft weights (`drafts accepted 0 of 0` on every C4 request), while `epoch-292` (`73064891`) already contains the `dynconc-arena` stage-C elastic CoW cache-funded arena (`STRATA_COW_ARENA=1`, `STRATA_COW_ARENA_ELASTIC=1`, `STRATA_COW_CACHE_FUND=1`, `STRATA_COW_SHARED=1`, `STRATA_COW_FUND_MIN_PCT`).
   - **Dual-engine prefill borrow & short-read sweeps (§286–§293):** `Prefill` borrows `1,627/1,810` slots (`2.66 GiB`); `short_read=64` forces 90-token turns to pay ~880–1,114 ms PCIe sweeps; 956–2,493 token turns freeze decode for 1.8–2.3 s.
   - **Synchronous host/KV housework:** `130–275 ms/req` conversation park + `40–100 ms/req` slot take/give-back on the main loop.
   - **Measurement law (§297 addendum):** Every serve-stack bench pair MUST run BOTH **LEG A** (natural agentic waves) AND **LEG B** (fixed-512 `ignore_eos`, verified `fill == 1.000` via `FL-FILL-ONE PASS` in `~/g9/opt298/`).
5. **What §303 (`V0-v3`) proved (`build-303`, clean evidence):**
   - Dropping `--mtp` / `--coupled-draft` while keeping full `--kv-resident 20480` (`v0a-v3`, `2,344` slots) is a clean win across all concurrencies (`+13.0%` C4 decode, `+13.8%` C4 fleet, `-24.7%` CPU pool, GPU wait `26.88 → 24.92 ms/win`, zero KV overflow).
   - Shrinking `--kv-resident 20480 → 8192` + Elastic CoW (`v0b-v3`, `2,936 → 2,767` live slots) scaled CPU pool down linearly (`26.74 → 16.38 ms/win`, `-38.7%`), but triggered `KV streaming: OVERFLOW (too few resident cells)` on nearly every C2/C4 request (`+0.91 ms/row/step` `CUDA0 GPU-reach wait` penalty, `+3.67 ms` at C4 `24.92 → 28.59`), cancelling the pool win (`62.4 vs 62.4` C4 decode).
   - On clean `v0a-v3`, **`22%` of total C4 wall (`27.3 s / 124.5 s`)** sits in stop-the-world serial prefill (`21.4 s`) + park/admission gaps, and `~645` more expert slots remain reclaimable without shrinking `--kv-resident 20480` (`STRATA_IDX_POOL_F16=1` + eliminating the duplicate `main` session).

## 2. Staged Build & Validation Sequence (Pre-V0 → V0 → V1 → V2 → V3)

### Pre-V0 — `server.py` Request-Level `ignore_eos` Fix (prerequisite before any live `opt298` serve arm)
- **Change:** Surgical edit in `~/hydragen-experimental/strata/serve/server.py` (around `server.py:6600`, `self.stop_ids`): parse optional boolean `"ignore_eos"` from the request body; when `true`, skip `self.stop_ids` termination, `repeat_stop_tokens`, and `reasoning_loop_recovery` early stops (paired with the `-fix` config's `--eos-ids 1000000` engine sentinel). Default (`ignore_eos` absent or `false`) remains byte-identical.
- **Gate:** Live `opt298` LEG B smoke run hits **`fill == 1.000`** (`FL-FILL-ONE PASS`, zero `FIXED-LEG-NOT-FIXED WARN`, `rc=0`) across C1/C2/C4.

### V0 (§299) — Config-Only VRAM Reclamation Calibration on `epoch-292` (`73064891`) (Zero Engine Code)
- **Comparator arms (same `epoch-292` `73064891` binary under `opt298`, BOTH LEG A natural + LEG B fixed-512 `fill=1.000`, same-day):**
  - **`V0-ctrl`:** canonical `1,810`-slot config (`--mtp`, static `--batch 4` sessions).
  - **`V0a` (reclaim dead batch MTP):** drop `--mtp` / `--coupled-draft` / `--spec` (`+~1.01 GiB` → `~2,400+` slots). Prices C1 solo trade-off vs C2/C4 gain.
  - **`V0b` (reclaim dead batch MTP + Elastic CoW Cache-Funded Arena):** `V0a` + `STRATA_COW_ARENA=1`, `STRATA_COW_ARENA_ELASTIC=1`, `STRATA_COW_CACHE_FUND=1`, `STRATA_COW_SHARED=1` (reference `~/hydragen-experimental/grid-b4_f50_e_sh.json`) + `STRATA_EPOCH_CACHE=1` → target **`≥ 3,000–3,600` slots**.
  - **`V0c` (Elastic CoW Cache-Funded Arena keeping MTP for C1):** isolates Elastic CoW VRAM gain while preserving C1 solo speculation.
- **Pre-registered Gates:**
  1. `V0b` expert cache slots **`≥ 3,000`** (from `1,810`) and decode coverage **`≥ 80%`** (from `~69%`).
  2. On **LEG B (fixed-512, `fill=1.000`)**: C4 pure decode rises **`≥ +25%`** (CPU pool ms/window drops **`≥ 30%`**) and C4 fleet tok/s beats same-day `V0-ctrl` by **`≥ +15%`**.
  3. Safety: `failed=0`, `0` epoch assertions, `0` L4 refusals, `0` cross-leaks, zero `#2065` low-VRAM starvation warnings.
- **Kill / Pivot Criterion:** if `≥ 3,000` slots / `≥ 80%` coverage fails to lift LEG B C4 pure decode by **`≥ +15%`**, stop and diagnose before V1–V3 (would falsify the §290 miss-fraction bottleneck model).

### V1 — Unified Single-Batch Chunked Prefill on No-Drafter Full-KV Base (Owner Ruling `e61`: `V1a → V1b → V1c`)
- **Base posture:** Built on clean `v0a` (no `--mtp`/`--coupled-draft`, `--spec 4` kept, `--kv-resident 20480`, uniform `--vram-reserve-mib 640`, `STRATA_EPOCH_CACHE=1`, zero Elastic CoW `8K` KV shrink) off `v0-md3fix-303` (`6de06021`, `STRATA_WINDOW_MAX_T=16`), keeping ONE wide batch (never splitting `A ∥ B`) and P6 intra-layer GPU∥CPU overlap.
- **V1a (Zero-Overflow Slot-Direct Base):** Pair shipped `STRATA_IDX_POOL_F16=1` (§199, `~+300` slots) with opt-in `STRATA_SLOT_DIRECT=1` (alias `bslot_ss[0][0]` to `ss` when `--batch > 0` single-stage, eliminating the 5th `0.48–0.58 GiB` session allocation and `copy_to_slot`/`copy_from_slot` by running `BGEN` restore, `Prefill::set_session`, prompt windows, token 1, and park directly on `*bslot_ss[0][admit_slot]`) → `~2,900–2,980` live slots at FULL `--kv-resident 20480` with zero KV overflow.
- **V1b (Indirect `StepBatch` + Unified Wide-Batch Mixed `[Decode + Chunked Prefill]` in `Verifier`):** Replace per-permutation `exec_bm_` baked slot pointers with device-indirect slot descriptors keyed only by bucketed `T <= 16` (`STRATA_UNIFIED_BATCH=1`), keeping ONE wide batch and P6 intra-layer GPU∥CPU overlap; route arriving prompts with `N_fresh <= STRATA_CHUNK_PREFILL_MAX` (default `256` tokens, covering Turn 1's `90–94` tokens and short/mid-decode arrivals) directly into active wide-batch decode steps with zero `Prefill::run` sweep, zero `lend`/`refill`, and zero decode freeze.
- **V1c (Warm Multi-Segment Co-Read `BCO` with `pos0 > 0` for Large Bursts `N_fresh > 256`):** Generalize `generate.cpp:co_run` (`19556–19595`) and `server.py:_coalesce` (`2200–2240`) to preserve warm slot prefixes (`sg.pos0 = resume`, no `session_zero` when `resume > 0`) on `Prefill::run_multi` (whose `lm_run` already computes per-segment `ss_of(seg)` and `p0 = sgm.pos0 + sub.c0`), collapsing 4 arriving Turn 2–4 sweeps (`24.8 s`) into ONE layer-major sweep (`~8 s`).
- **Gate:** `V1a` verifies parity + `>= 2,850` zero-overflow slots + `CUDA0 wait <= v0a`; `V1b`+`V1c` target `C4` lane idle `< 15%`, C4 ITL p95 `< 60 ms`, TTFT no worse than `v0a`, C4 fleet `>= +15%` over `v0a`.

### V2 — Async `StateIOService` (Off-Lane Conversation Park / Restore / Checkpoints)
- **Design:** Dedicated background I/O/DMA worker owns `130–275 ms/req` conversation park + `40–100 ms/req` slot copy-out/restore over CoW/double-buffered host snapshots.
- **Gate:** Request-path `other` wall drops `≥ 50%`, TTFT T2/3/4 improves, `failed=0`, zero cross-leaks.

### V3 — Clean Unified Serve Host (`--concurrent-engine`) + Dynamic C1/Batch MTP + C1–C8 Scaling Validation
- **Design:** Thin ~1–2K-line `UnifiedScheduler` driving the single wide-batch indirect engine + `StateIOService` + banked M1 `ResidencyService` (plus optional dynamic MTP residency: resident at C1, released to expert cache when `active_streams ≥ 2`).
- **Gate:** Full C1/C2/C4/C8 bench (LEG A + LEG B `fill=1.000`), `failed=0`, zero cross-leaks, physics-grounded C4/C8 fleet & ITL/TTFT gains over `V0-ctrl`.

## 3. Standing Laws

- Opt-in knobs/flags; legacy default path untouched.
- No ms01 binaries in public commits; engine commits live on ms01 feature branches referenced by hash.
- Mandatory LEG A + LEG B (`fill=1.000`, `FL-FILL-ONE PASS`) on every serve-stack arm; same-day same-binary comparators; `~/g9/bench.lock` honored; 3090 off-limits.
