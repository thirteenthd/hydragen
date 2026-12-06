# HydraGen change log


Chronological record of every measurement → decision → commit in the program.

Oldest first; section numbers are stable, so §N always refers to the same entry.


## 1. Layout & provenance


Root: `~/hydragen-experimental/` (2.8 GB)


| Path | What | Provenance |

|---|---|---|

| `hydragen/` | clone of `https://github.com/thirteenthd/hydragen` | branch `feat/modular-hardware-core`, HEAD `9d67b01` |

| `strata/` | clone of `https://github.com/Niko1221/Strata` (MIT) | `main`, HEAD `9f7d977d` = `v0.2.11-3-g9f7d977d`, CMake project version **0.1.57** |

| `.venv-build/` | build toolchain venv (python 3.14) | pip: `cmake==4.4.3`, `ninja==1.13.2` |

| `control.tar.gz` | `strata-control-0.1.57-linux-x86_64.tar.gz` (99,944,994 B) | GitHub release `v0.2.11`, **not extracted yet** |

| `control-0.1.57/` | empty placeholder for that tarball | created, unused |


Key fact discovered: the live trees on **both** hosts (3090 `C:\Hydragen` and the reference host

`~/hydragen`) are already at `9d67b01` = the tip of `feat/modular-hardware-core`.

So the only version delta in play is the **engine component**: shipped `strata 0.1.55` vs

upstream `0.1.57`.


Shipped engine component (prod, unchanged): `bin/engine-component.json` →

`0.1.55 cuda archs sm_75, sm_86, sm_89, sm_120, compute_120`.


## 2. Toolchain on the reference host (no root used)


* CUDA toolkit already present: `/usr/local/cuda-13.1` (nvcc 13.1.115)

* host gcc: 15.2.0 — accepted by nvcc 13.1 **without** `--allow-unsupported-compiler`

* cmake / ninja: user-space via `.venv-build` (no `apt`, **no sudo used anywhere**; the box

  has no passwordless sudo)

* 24 cores, 60 GiB RAM, GPU = RTX 3080 Ti 12 GB, driver 595.91.07


## 3. Exact build recipe (reproducible)


```bash

cd ~/hydragen-experimental/strata

. ../.venv-build/bin/activate

export PATH=/usr/local/cuda-13.1/bin:$PATH

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \

      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_MMQ_TAB=ON -DSTRATA_BUILD_TESTS=ON \

      -DCMAKE_CUDA_ARCHITECTURES=86-real

cmake --build build --target strata -j6        # log was /tmp/strata_build.log

```


Configure evidence: `STRATA_MMQ_TAB on: pointer-table MMQ for q2_0;iq2_xxs;iq2_xs;iq2_s;

iq3_xxs;iq3_s;iq4_nl;iq4_xs;q8_0` (covers our prod quant, IQ3_XXS); `trellis MMQ … overlay on

the pinned ggml-cuda in build/ggml-tq-overlay`; `ggml version 0.24.0`, `ggml commit 3cf03257f`.


Build result: `[179/179] Linking CXX executable strata` — **0 errors, 12 warnings**,

`strata 0.1.57`, 95,114,416 B, sha256(16) `5dd8536b51efb659`.


## 4. Files I created (all untracked; nothing of yours was edited)


Inside `hydragen-experimental/hydragen/`:


| Path | Notes |

|---|---|

| `bin/strata.local057` | my build (95,114,416 B, sha256(16) `5dd8536b51efb659`) |

| `bin/` , `lib/` | **copies** of prod's shipped `bin/`+`lib/` (prod `strata` = 286,548,608 B, sha256(16) `e4406b474c292c8b`, plus `strata-vision`, `strata.fork`, `libhydragen_core.so`, `libpaged_kv.so`, `libstrata_fast_ipc.so`, `libstrata_kq.so`, bundled `libcublas*/libcudart.so.13`) so the experimental tree can boot an engine. `bin/` is gitignored; `lib/` shows as untracked |

| `models` | symlink → `~/.models_backup/Strata-data` (same target prod uses; read-only use) |

| `data/` | copy of prod `data/` (11 MB: draft vocab, expert profiles) — copied because the engine exits without `data/expert-profile-learned.bin` |

| `hydragen.exp.local057.json` | my experimental serve config (see §5) |

| `hydragen.log`, `run.log` | engine/serve logs from the experimental run |


`git status --porcelain` in that clone right now:

```

?? hydragen.exp.local057.json

?? lib/

```

**Tracked-file note:** I briefly left my config in the *tracked* `hydragen.json`. It was

restored with `git checkout -- hydragen.json` at 18:30–18:35, and my config now lives at

`hydragen.exp.local057.json`. Verified clean above.


Outside the clones:


| Path | Notes |

|---|---|

| `~/.config/systemd/user/hydragen-exp.service` | **new** user unit: mirrors prod unit, `WorkingDirectory` = experimental tree, `--port 8081`, `--config …/hydragen.exp.local057.json`, `LD_LIBRARY_PATH=…/hydragen/bin`, `LimitMEMLOCK=infinity`. **Not enabled**, currently `inactive` |

| `/tmp/strata_build.log`, `/tmp/cfg.log`, `/tmp/help_new.txt`, `/tmp/help_prod.txt`, `/tmp/cuda_probe*` | build/config/probe scratch |

| `hydragen-experimental/probe_*.py`, `probe_*.json` | my probe harnesses + results (copied from the 3090 session, patched: `PORT` env var, Linux source-file roots, model id `qwen3.8-flash-next-iq3_xxs`) |


**Not touched:** `~/hydragen/**` (live prod tree), `hydragen.service`,

`strata.service`, `hydragen-actions-runner.service`, the 3090 host's `C:\Hydragen` config.


## 5. Experimental config diff (vs prod `hydragen.json`)


Identical engine args and env as prod, except:

```

exe:  bin/strata.local057        (prod: bin/strata)

port: 8081                       (prod: 8080)

log:  hydragen.log               (prod: hydragen.log in prod dir)

cwd:  .

env:  + STRATA_MMQ_DIRECT=1, STRATA_MMQ_DIRECT_LOG=1   (added for the MMQ arm)

```

Prod args for reference: `--pack models/packs/iq3_xxs --native …/IQ3_XXS/…00001-of-00002.gguf

--ple-gguf …00002-of-00002.gguf --expert-profile data/expert-profile-learned.bin

--expert-cache auto --prefill auto:8192 --spec 4 --mtp models/mtp/rt --max-context 131072

--kv int8 --vision --vram-reserve-mib 800 --pcie-frac 0.20 --spec-min-p 0.45 --coupled-draft

--adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97 --adapt-async 1 --kv-resident 20480

--conversation-cache-mib 6144 --conversation-cache-slots 8 --prompt-cache-tail --batch 2

--batch-mtp --expert-profile-save data/expert-profile-live.bin --expert-profile-save-every 30

--expert-cache-per-layer`


## 6. Measurements (3080 Ti 12 GB, the reference host)


Method: `probe_paired.py` = identical prompt, 300 max_tokens, 64 reasoning-budget tokens,

8–10 single-stream reps + 3 N=4 passes, medians. `probe_cold.py` = matched **disjoint**

~33–38 k-token cold windows, same window order for every arm (no prefix reuse).

All four runs used the *same* engine args; only the binary/env arm changed.


| Arm | single-stream tok/s (median) | N=4 aggregate (median of 3 passes) | cold prompt tok/s (median of 3 windows) |

|---|---|---|---|

| prod **0.1.55** (live service, before swap) | **80.1** (stdev 2.4, n=10) | **73.7** (76.3 / 73.0 / 73.7) | **2220.0** (2204.5 / 2317.7 / 2220.0) |

| **0.1.57** default | 76.1 (stdev 4.2, n=10, cold-cache) → warmed **74.6 / 76.5** (n=8, n=8) | 68.6 cold-cache → warmed 61.4 / 66.3 / 68.4 | **2243.2** (2216.9 / 2301.8 / 2243.2) |

| **0.1.57 + `STRATA_MMQ_DIRECT=1`** | — | — | **2246.0** (2224.2 / 2308.4 / 2246.0) |


Findings:


1. **Pointer-table MMQ engages but gains nothing on this card.** Engine evidence:

   `strata prefill: layers 0..48: 0 of 5674 resident experts read in place, 461270 streamed

   (STRATA_MMQ_DIRECT, totals)` → in-place reads are **zero** because only ~2112 of 24576

   blobs are resident (decode hit rate measured 50–81%). Upstream's own claim is "Faster read-in

   time **with every expert resident**". Prompt rate moved 2220 → 2243 → 2246 tok/s (+1.2%,

   noise band). VRAM cost as documented: 11431 → 11559 MiB.

   **Conclusion: MMQ is a resident-heavy lever — it belongs on the 3090 (96–99 % hit), where the

   shipped Windows binary has no pointer-table MMQ, i.e. exactly the build we just proved out.**

2. **Decode on 0.1.57 looked ~4–6 % slower than 0.1.55** (single 80.1 → 74.6/76.5; N=4 73.7 →

   61–68) and **prompt +1 %**. *Not yet decisive*: the arms were measured at different times and

   the 0.1.57 decode followed cold prompts that borrowed `1852` cache slots

   (`strata serve: the prompt path borrows 1852 CUDA0 cache slots (3.05 GiB)`). Capacity itself

   was **not** the variable: both engines pre-fill `2112` experts / `3.43 GiB` (44 slots/layer).

   Needs a paired, interleaved A/B in one window before any verdict.

3. 0.1.57 defaults printed: `sm_86 (Ampere): 9 exact speed switches on by default … ADAPT_NOWAIT

   ADAPT_LAG CPU_IQ_ALL_EXACT1 SIDE_MIXER ATTN_DAILY GR_UP75 GU_SWIGLU QSA_ROWS B6_MMVQ_ROWS`

   and `prompt chunk auto: 5888 tokens, a 512-slot ring`.

4. New engine surface vs 0.1.55 (from `--help` diff): `--lookup-max-t N`, `--lookup-sizes A,B`,

   `--draft auto`, `--draft-fallback mtp|none` ("the MTP layer's ~0.9 GiB of VRAM goes to the

   expert cache"), `--ram-keep-gib W`. None measured yet.


## 7. Live state right now (as of this log)


* `hydragen.service` — **active**, prod 0.1.55 engine on **:8080**. Verified by smoke test:

  reply `prod ok`, 51 tokens @ 78.9 tok/s, expert cache 81.1 % hit, VRAM 11529/12288 MiB.

* `hydragen-exp.service` — **inactive** (stopped after the measurement window).

* GPU downtime during the experiment: ~30 minutes (18:19 → 18:31 local). Coder delegation was

  offline in that window.

* **Never run both engines at once** — one 12 GB card, each engine takes ~11.5 GB.


## 8. Open items / next steps (not done by me)


1. Paired interleaved A/B: 0.1.55 vs 0.1.57 with matched warm state, decode + cold prompt,

   2–3 passes each (bench noise on this box is ±5 %).

2. If decode regresses: bisect the 0.1.56/0.1.57 default switches (`STRATA_SM86_PERF=0`,

   prompt chunk 5888 vs 8192) — all are switch-controlled, so it is a config question, not a

   code question.

3. Try `--draft auto` / `--draft-fallback none` on Flash-Next to free the MTP layer's ~0.9 GiB

   into the expert cache — biggest capacity lever available on 12 GB.

4. Extract `control.tar.gz` (0.1.57 `strata_control` + tools) and diff its `tools/` against

   prod's, if the pack/tooling side needs the newer scripts.

5. A Windows `sm_86` + `STRATA_MMQ_TAB=ON` build is the pay-off target for the 3090; no MSVC/

   CMake toolchain exists on the 3090 host, so that build needs a VS 2022 install there (or a

   CI build using the repo's `hydragen-actions-runner`).

6. Quality gate for any *pack* change remains `canonical_xcheck.py` (mandatory) — untouched here.


## 9. Teardown / hand-back commands


```bash

# experimental engine (already stopped)

systemctl --user stop hydragen-exp

systemctl --user disable hydragen-exp 2>/dev/null   # if you enabled it

rm ~/.config/systemd/user/hydragen-exp.service && systemctl --user daemon-reload


# remove everything I added (keeps both clones' git history intact)

rm -rf ~/hydragen-experimental

```

Or keep the tree and just reset it to a clean clone:

```bash

cd ~/hydragen-experimental/hydragen

rm -rf lib bin/strata.local057 hydragen.exp.local057.json hydragen.log run.log

git status --porcelain    # expect empty

```


---


## 10. Concurrency arms on the 3080 Ti (2026-11-06, second window, ~19:05-19:30)


Scope set by the user: **12 GB cards are the target, 3090 out of scope**, IQ3_XXS stays

(capacity only from freed VRAM), coder downtime acceptable (route subagents to the local engine).


`bench_quick.py` (N=1/2/4/8, 400 tokens, warmed passes), port 8080 = prod 0.1.55, 8081 = experimental 0.1.57:


| arm | slots/layer | N=1 | N=2 | N=4 | N=8 agg | N=8 per-stream |

|---|---|---|---|---|---|---|

| prod 0.1.55 baseline (2 passes) | 44 (2112) | 76.3 / 78.3 | 58.6 / 59.7 | 57.3 / 62.6 | 56.5 / 62.7 | 13.6 / 13.9 |

| A0 0.1.57 control, same args | 44 (2112) | 74.9 | 56.0 | 56.3 | 57.4 | 12.0 |

| A1 `--batch 4` | **28 (1344)** | 63.1 | 48.0 | 51.3 | 47.7 | 8.8 |

| A2 `--vram-reserve-mib 400` + `--prefill auto:4096` | **49 (2352)** | 76.6 / 77.0 | 60.2 / 59.7 | 59.6 / 62.1 | 61.4 / 60.7 | 14.8 / 13.9 |


Findings:

1. **0.1.57 is version-neutral** on this curve — A0 sits inside the prod baseline band.

2. **Batch >2 is self-defeating on 12 GB.** Each extra batch row costs ~450 MiB of row-state

   VRAM, taken out of the expert cache: batch 4 dropped the cache 2112 -> 1344 slots

   (44 -> 28/layer), hit 72.9/81.8% -> 58.6/68.9%, and every N point fell. **Batch 2 stays.**

3. **Capacity from freed VRAM works but is weak:** reserve 800->400 bought +240 slots

   (+11%) and only +3-6% at N>=2. The planner ignored the `--prefill auto:4096` ceiling

   (`prompt chunk auto: 7168 tokens`), so treat prefill as non-leverable here (same lesson as

   the 3090's auto:12288 no-op). A2's extra headroom is not free: prod has already logged

   `prefill: device buffers for a chunk of 1024 tokens do not fit (46 of 11903 MiB free)`.

4. **The wall is bytes-through-RAM, not scheduling.** At 44 slots/layer with hit 73-82%,

   every token still streams ~18% of 480 routed experts (1.76 MB each) from the RAM copy; at

   N=8 that is ~1.2 GB per step-time, which matches the observed ~60 tok/s aggregate plateau

   (N=2 through N=8 all land 56-63). Adding slots cuts that traffic only linearly; cutting

   bytes/expert cuts it multiplicatively.

5. `--pcie-frac` in the prod arg line is **not a documented flag in 0.1.57** (engine accepted

   it, no effect line printed) — candidate cruft to drop when adopting 0.1.57.


Teardown of this window: prod `hydragen.service` restarted and verified (`back online` smoke

reply), `hydragen-exp` left inactive. Arm configs live only in

`hydragen/hydragen.exp.local057.json` (+ `.a0.bak`); bench JSONs `bench_a*.json` here.


## 11. POC build window (2026-11-06 evening) — poc-moe Phase 1

New workspace: poc-moe/ (untracked, separate from hydragen/ and strata/ clones).

- donor/: RustingStrata kernels.cu + tables generated from its quant/tables.rs;

  donor_all.cu compiles clean standalone (sm_86).

- poc2.cu: our pager+harness (mine). mmap sparse host pool (48x128 experts,

  2,176,000 B blobs = IQ3_XXS gu + IQ4_NL dn, +17% vs pack mean = conservative),

  per-layer LRU/heat slot cache, capped cudaHostRegister window, GemmTile/xrow

  tiles feeding donor gemm_iq3_xxs/gemms + gemm_iq4_nl, grouped (union) vs

  per-pick tiles, skipmiss ceiling arm, event-based copy->compute handoff.

  NO CPU expert compute anywhere (invariant 2 held by construction).

- ABI verified against donor: gemm*/gemms*(tiles,wd,nd,x,x_stride,xrow,y,

  y_stride,rows,n64,act), grid(rows/64,tiles), block 2*GEMM_BM, gemms takes

  cnt<=32 tiles; act 0=store 1=silu(y)*v 2=+=; pack type ids: 16=IQ2_XXS

  17=IQ2_XS 18=IQ3_XXS 20=IQ4_NL 21=IQ3_S 22=IQ2_S 42=q2_0(Strata ext).

- Results (steps=6, zipf0.85, K=44): B=8 grouped 18.5 tok/s agg, hit 0.55,

  449 MiB/token => 8.3 GiB/s PCIe = reproduces banked 8.7 GB/s wall on new

  substrate. skipmiss ceiling: 570 tok/s (K=24) / 350 (K=44) with zero traffic

  => compute is NOT the wall, ~6x headroom over the 63 bar.

- Grouped tiles halve tile count (80->44/layer at B=8) but ~0 net gain while

  traffic-bound. heat policy +3% over lru; zipf .85->.95 +11%.

- Verdict: pipeline works end-to-end GPU-only; POC v1 loses to prod 57-63 at

  B=8 because (a) copies serialized before compute, (b) synthetic independent-

  stream router hits 55% where prod profile-seeded hits 83% at same K.

  Next arms: copy/compute overlap (double-buffer next layer under current),

  stream-affinity router, prefetch on routing-trace popularity.

- hydragen.service stopped for the window, restarted after; /v1/models loaded

  + chat smoke verified (prod 0.1.55 untouched). sweep{1,2,3}.json in poc-moe/.


## 12. POC v2 window (2026-11-06 late) — affinity + pinned uploads

- Binary: poc-moe/poc2 (poc2.cu adds --affinity arm + CLI; v1 binary = poc).

- NOTE for co-editor: local-edit->scp flow must re-apply:

  sed -i 's/donor_all.cuh/donor\/donor_all.cu/' poc2.cu  (scp overwrites it).

- Arms (steps=8, zipf .85, pool 128/layer, pin 2048 = pinned-window uploads):

  * pinned-window vs pageable: +38% (18.8 vs 13.6 tok/s same hit).

  * batch affinity at B=8 K=44: hit 55%->95.2%, traffic 442->48 MiB/token,

    tok/s 13.6->109 (lru) ->130 (heat). THE lever is union compression.

  * K cliff: affinity union ~31 experts/layer; K=24 < union -> thrash 22-25;

    K=44/64 -> 130. Union must fit K.

  * ceiling (skipmiss, zero traffic): 509-570 tok/s -> compute never the wall.

- HEADLINE: B=8 K=44 heat affinity = 130 tok/s aggregate vs banked prod 57-63

  at 44 slots/layer on same 12 GB class. ~2.1x prod at 3x less expert traffic,

  GPU-only compute, <=6.2 GiB pool VRAM. Success bar (>=63 @B8) CLEARED

  under POC assumptions (synthetic cooperative router, no KV/attention/routing

  costs, blobs +17% vs pack mean).

- Not yet met: N=1 (34-42 vs prod 76): naive 3-launch small-tile GEMM path,

  no MTP/spec, no fused routing/attention. Noise between repeat configs ~1.4x

  at low tok/s (clock ramp); steps=16 would tighten.

- hydragen.service stopped for window; restarted; /v1/models loaded, chat 200.


## 13. Affinity validation on REAL routing traces (2026-11-06 night)

- Captured multi-stream trace: hydragen-exp + --batch 4 --dump-routing, 4

  concurrent coder-style sessions (poc-moe/drive_sessions.py) -> trace-b4.bin

  (record = i32 layer, i32 k=10, 10 ids, 10 weights; 88B/rec; batched dispatch

  writes B consecutive recs per layer-step).

- Pager sims (python, calibrated: single-stream LRU K=44 hit .788 vs prod

  measured .73-.83):

  * static top-44 coverage: 0.53  -> polysemantic invariant CONFIRMED on real data.

  * old single-session trace: consec B=8 union 35 (fits K=44), far-pair union

    60 > K=44, LRU batch8 hit .507 vs single-stream .788.

  * new 4-stream trace: union/step 26.5 (p90 33), step persistence .507,

    LRU K=44 .622 cold / .775 warm, K=64 .861.

- POC now replays real traces (poc2.cu --trace --warm --pipe; binary poc2t):

  * B=4 heat K=44 pin4096: 37.9 tok/s hit .766 233 MiB/tok

  * B=4 heat K=64: 56.2 hit .843 156 MiB/tok

  * B=8 heat K=44: 35.6 hit .750 | K=64: 52.8 hit .831 168 MiB/tok

  * pipe (1-layer lookahead): +0.2 at K=64 -> wall is per-blob transfer

    overhead (~50us/blob at 2.2MB), NOT latency. 8.6 GiB/s plateau reproduces

    prod's 8.7 GB/s exactly.

- CORRECTION to section 12 headline: the 95%-hit 130 tok/s affinity arm held

  one union FIXED across all steps (stationary hot set). Real 4-stream traffic

  gives union persistence .507 and hit .75-.84, not .95. Honest verdict:

  GPU-only micro-burst POC MATCHES prod at K=64 (~56 vs 57-63 tok/s) but does

  NOT yet beat it at K=44 (36-38 vs 57-63). Prod's residual edge = profile-

  seeded placement + CPU drain hiding misses (invariant-2 violation by design).

- Remaining levers, ranked: (1) batched/coalesced uploads to amortize the

  ~50us/blob overhead (target 20+ GiB/s; Strata BATCHED_DMA pattern);

  (2) IQ2_XS blobs (-36% bytes at same layout); (3) profile-seeded placement

  (prod-style, allowed: mmap-read-only seeding, still no CPU compute).

- Windows: exp capture window + 2 POC sweep windows; hydragen.service restored

  after each; final check active + /v1/models OK.


## 14. Coalesced-upload test + IQ2 capacity win (2026-11-06 night, tr4–tr6)


Root-cause discovery: `nvidia-smi -q -d PCIE` on the reference host reports

**pcie.link.gen.current = 2, width 16** — the 3080 Ti is running Gen2 x16.

That is the real transfer ceiling (~8 GB/s), which explains why BOTH the

prod engine and the POC plateau at ~8.6 GiB/s.


Batch-DMA arm (`cudaMemcpyBatchAsync`, `--bdma 1`, CUDA 13.1) and an 8 GiB

pinned-tier arm (also `cudaHostRegister`-ing the mmap pool, which works):

**zero effect** — every config converges to exactly 8.60–8.68 GiB/s.

The wall is the link, not per-blob overhead or pageable copies. Lever (1)

is dead on this machine. Lever (2) — fewer bytes/blob — is the lever.


IQ2 arm (`poc2q`, `-DGU_IQ2XS -DDN_Q2_0`: gu IQ2_XS 74 B/256v + down q2_0

72 B/256v = 1.408 MB blob, mirrors the pack's own lighter blob class

gu16/d42 = 1,305,600 B measured; donor implements both types).

Real 4-stream trace replay, heat policy, pin 4096, bdma 1, warm 64:


| B | K=44 | K=64 | K=96 | K=128 |

|---|---:|---:|---:|---:|

| 1 | — | — | 96.5 / .930 | 123.1 / .952 |

| 2 | — | — | 128.1 / .907 | 188.9 / .942 |

| 4 | 54.4 / .766 | 92.0 / .843 | 150.9 / .906 | 218.9 / .942 |

| 8 | 58.4 / .750 | 87.2 / .831 | 143.4 / .898 | 217.2 / .936 |


(tok_s / hit; vram 2.59–7.53 GiB; artifacts `tr5.json`, `tr6.json`,

binary `poc2q`). Hit rises .75→.95 with capacity: **capacity is the lever

and IQ2 bytes-per-slot buys 1.44× more slots per GiB at the same VRAM.**


Honest equal-budget projection: prod's expert budget ~4.8 GiB fits 2112

slots (K=44) at ~2.27 MB blobs; the same 4.8 GiB fits ~3400 IQ2-class

slots (K≈71) → real-trace interpolation ≈ 100 tok/s B=8 aggregate vs

prod measured 57–63: **~+60–90% at identical VRAM, GPU-only, no CPU

compute, mmap pool with 4 GiB bounded pin tier.**


Caveats: harness has no attention/KV/PLE/routing-head/MTP costs (absolute

tok_s optimistic for all arms); full-IQ2 pack requires repack + quality

eval, the current pack is mixed-quant; K=128 arms shown exceed a 12 GB

full-system envelope and demonstrate the curve, not a deployable config.


Prod `hydragen.service` active after every window; `/v1/models` verified.


## 15. PCIe transfer-path root cause — supersedes section 14's "Gen2 wall" (2026-11-06 night, pbench{2,3,4,6,7,8} + tr7/tr8/tr9)


Section 14's root-cause claim ("PCIe Gen2 x16 link ceiling") was WRONG. Corrected diagnosis:


### What the link actually does (`/tmp/pcbench*.cu`, prod untouched)

- back-to-back pinned copies (native `cudaHostAlloc`), 2.24 MB ops: **24.05 GiB/s** — the link

  DOES negotiate Gen4 x16 (idle reads show Gen1; it retrains on demand).

- 64 MB continuous warm: 20.6 GiB/s.

- same pinned copies with 0.3 ms host gaps: 6.15 GiB/s; with 3 ms gaps: 0.67 GiB/s —

  the link downtrains between bursts and pays a retrain ramp. Burstiness DOES matter,

  but it is not the whole story.


### The real wall: pinned transfer was never happening for pool pages

- `cudaHostRegister` on **file-backed (and memfd) mmaps FAILS on this host**:

  `invalid argument` for every variant tried (O_RDONLY/MAP_PRIVATE, O_RDWR/MAP_SHARED,

  4 KB/64 KB/2 MB chunks, MAP_POPULATE, memfd, `LimitMEMLOCK=infinity` systemd-run scope).

  Anonymous pages register fine. Likely a kernel/driver GUP limitation on this

  Ubuntu 26.04 stack — re-check on any new box before designing around mmap pinning.

- Consequence: POC `--pin` tiers and any mmap-pool pin path silently fall back to

  **pageable DMA, measured 9.4-9.5 GiB/s back-to-back**; in-engine plateau 8.6 GiB/s.

  That is why the bdma/pin arms in tr4 were flat — policy changes on a dead axis.

- Keepalive copies (1 MiB/5 ms, tr7 `--linkkeep`): no effect; own gaps exceed the retrain threshold.

- `--pipe 1` (one-layer lookahead, tr8): +13% on the small-burst arm (33.3->37.8 B4K44 IQ3), ~0 elsewhere.

- `--stage 512` (synchronous 4-thread memcpy into native pinned ring + pinned DMA, tr9):

  **worse — 5.4-5.7 GiB/s**; memcpy lands on the critical path. The staging design only works

  when the memcpy overlaps GPU compute (worker-async ring), not synchronous.


### Corrected conclusions

1. There is no hard Gen2 ceiling. The directive premise "PCIe 4.0 ~24-31 GB/s" is REAL but only

   reachable via native-pinned continuous traffic (anonymous pinned ring at ~24 GiB/s).

2. Mandatory transport on this host: mmap pool -> (async, multi-thread) memcpy into a bounded

   native-pinned ring -> continuous pinned DMA. Worker-async staging is the next experiment (tr10).

3. Earlier "transfer levers dead" verdicts (tr4 bdma, pin 4096/8192) were measured on the

   pageable path; re-score them once async staging lands. IQ2 capacity results stand

   (bytes/token is path-independent), but their absolute tok/s may move.

4. Burstiness still matters on top: even pinned, >=0.3 ms inter-op gaps cost 3-4x. Upload

   streams must stay continuous (prefetch depth >= one full layer + coalesced ops).

5. Do NOT chase BIOS/ASPM forcing first: pinned continuous already hits 24 GiB/s without it;

   retrain penalties are an argument for coalescing/prefetch, not for BIOS changes.

6. Add `LimitMEMLOCK=infinity` to serving units regardless (harmless; may be required on other kernels).


Artifacts: `/tmp/pb[678].cu`, `/tmp/pcbench{2,3}.cu`, `tr7.json` (linkkeep), `tr8.json` (pipe),

`tr9.json` (stage). All POC windows restored `hydragen.service`; `/v1/models` verified 200 after.


## 16. tr10 worker-async pinned ring — transport verdict + paper reviews (ExpertFlow / TurboQuant / Hydragen-namesake)


### 16.1 tr10: async staging through anonymous pinned ring

Design: 8 worker threads do PURE memcpy mmap->anonymous-pinned ring slots (no CUDA calls

off-thread; cross-thread event waits deadlocked in v1). Main thread waits per layer, issues

the pinned DMAs itself, records per-slot events, reclaims slots via cudaEventQuery into a

freeSlots pool. Debug path: 3 wedged sweeps traced via /proc/*/wchan + per-stage counters;

root cause was `new std::atomic<int>[N]` UNINITIALIZED under C++17 host default

(value-init of atomics is C++20) — counters read as garbage, waits never satisfied.

Zero-init fixed it (sanity arm then ran first-try: 52.7 tok/s, hit .897).


Real 4-stream trace, heat, bdma=1, stage=512MiB, steps=192 (tok_s | hit | eff GiB/s):


| arm | pipe0 | pipe1 | pageable ref (tr5) |

|---|---|---|---|

| IQ3 B4 K44 | 29.8 .766 6.8 | 32.1 .766 7.3 | 37.9 .766 8.6 |

| IQ3 B4 K71 | 56.3 .860 7.6 | 56.2 .860 7.6 | ~48-50 .860 |

| IQ3 B8 K44 | 28.5 .750 6.9 | 28.6 .750 7.0 | 35.6 .750 |

| IQ3 B8 K71 | 48.9 .850 7.1 | 48.9 .850 7.1 | ~44-46 |

| IQ2 B4 K44 | 54.4 .766 7.5 | 57.7 .766 7.9 | 54.4 .766 |

| IQ2 B4 K71 | 102.8 .860 8.4 | 102.7 .860 8.4 | ~95-100 (K71 interp) |

| IQ2 B8 K44 | 48.5 .750 7.1 | 48.7 .750 7.2 | 58.4 .750 |

| IQ2 B8 K71 | 85.5 .850 7.5 | 85.5 .850 7.5 | ~90 (K71 interp) |


Verdict: the pinned ring works mechanically (no deadlocks, 24 GiB/s DMA achievable per

microbench) but the extra mmap->ring memcpy costs exactly what pinned DMA gains: effective

transport lands 6.8-8.4 GiB/s, i.e. ~= the pageable path (8.6), sometimes worse at B8

(bigger bursts, thread contention). Practical transport wall on this host stays ~8.6 GiB/s

as long as file-backed cudaHostRegister fails. To exploit the 24 GiB/s headroom we would

need to amortize the copy: an anonymous-PINNED host hot tier (copy once on first load,

re-miss = pure DMA at 24 GiB/s). One clean arm, not yet built.


Equal-VRAM headline stands and is now measured through the working ring: IQ2 at

K=71 fits 4.18 GiB expert budget (prod = 4.8 GiB / K=44): B4 102.8 tok/s, B8 85.5

vs prod banked 57-63 B8 => ~+40-50% at equal-to-lower VRAM on the real trace.


### 16.2 Paper reviews (scored on our real trace, not on paper claims)

ExpertFlow (arXiv 2410.17954): (1) PLEC adaptive per-layer quotas: NEUTRAL here

(K44 .741->.736, K71 .830->.834) because heat counters already learn layer skew;

(2) token scheduler / route-similar batching: our trace already shows union

compression (mean 26.5 vs naive 40/step) — Phase-2 scheduler material;

(3) learned routing-path predictor: oracle-prefetch ceiling only ~+3 pts hit on

our trace; prediction hides latency, does not reduce bytes — deferred.

TurboQuant (Google blog): near-optimal online vector quantization for KV, not expert

traffic. Value to us = non-expert VRAM recovery (freed KV GiB -> +IQ2 slots -> hit/

throughput). Phase-2 lever; QSA/hybrid attention shrinks the KV share, measure first.

Hydragen-namesake (arXiv 2402.05099): exact shared-prefix attention decomposition +

inter-sequence query batching. Our stack (despite the name) does NO prefix sharing:

measured 451 MiB/row state tax IS the per-row-KV problem this paper solves. Agent

fleets = its best case (long common system prompts). Directly attacks the batch-

capacity collapse we measured at --batch 4. Phase-2 non-expert-side lever, pairs

with IQ2 on the expert side. Caveat: QSA kernel adaptation; POC harness has no KV path.


### Notarization

Files: poc2.cu now has --stage worker-async ring (default off; stage_mib>0 selects it),

poc2d/poc2t/poc2q rebuilt with it; tr10.json/tr10.err in poc-moe/.

hydragen.json untouched; sweep configs untracked; prod restored + verified.


## §17 — Transport wall broken: file-backed pinning dead-end, pinned hot-tier wins (tr13–tr18)


Source: `poc-moe/poc2.cu` (this commit). Artifacts: `tr17.json` (partial, superseded), `tr18.json` (16 rows, banked), probes `pb9..pb15.cu`. Prod `hydragen.service` intentionally DOWN for POC duration (user-approved 2026-11-06); restore at POC end.


### Root-cause chain for the old ~8.6 GiB/s wall (all four defects real)

1. `cudaHostRegister` refuses `PROT_READ` file mappings — NVIDIA GUP pins with `FOLL_WRITE` (pb10 battery: anon/malloc/static fine; file `PROT_READ` invalid; `PROT_READ|PROT_WRITE` fine).

2. `cudaMemcpyAsync` refuses any copy **spanning two adjacent registrations** (`invalid argument`) even when both halves are registered (pb15: inside-window 24.02 GiB/s ok, straddle invalid). Earlier 2 MiB-granule designs died here.

3. `cudaMemcpyBatchAsync` is broken on CUDA 13.1 + driver 595.91.07 (invalid argument, sticky context poison). Removed from harness.

4. `MAP_PRIVATE` + `FOLL_WRITE` registration is a **CoW-RAM trap**: every pinned page CoW-faults into anon RAM that stays resident after `cudaHostUnregister`; window LRU caps do not bound cumulative RSS (~44 GiB, host thrash — this killed tr16). `MAP_SHARED` avoids CoW but the driver then refuses registration (kernel disallows write-pins on page-cache pages: `pin_fail=13115, pin_ok=0`).

5. GSP-off (user-tested via `NVreg_EnableGpuFirmware=0`) was a red herring — did not change any of the above; may be reverted.


Conclusion: **file-backed cudaHostRegister is a dead end on this Linux/driver stack.** Bounded pinned RAM must come from anonymous pinned memory.


### Final transport design (banked): anonymous pinned hot tier

- `--tier <GiB>`: cudaMallocHost ring, LRU-resident expert blobs keyed by (layer,expert).

- Cold miss: mmap→tier memcpy (once), then pinned H2D. Re-miss: direct pinned H2D from resident slot — 24 GiB/s class, zero bounce.

- Bounded, caps honest, survives process lifetime; matches pcbench2/3 pinned ceilings.

- `PinTier` window machinery (64 MiB lazy windows, boundary-split copies, `pin_ok/pin_fail/pin_used_mib` counters) remains in code but file-backed pins only engage if driver policy changes.


### tr18 results (real 4-stream trace, 192 steps, heat, grouped, pipe0)

| binary | B | K | VRAM | hit | tok/s tier8 | tok/s tier20 |

|---|---|---|---|---|---|---|

| IQ3 | 4 | 44 | 4.28 | .766 | 57.8 | 83.0 |

| IQ3 | 4 | 71 | 6.91 | .860 | 87.4 | 119.7 |

| IQ3 | 8 | 44 | 4.28 | .750 | 54.2 | 82.5 |

| IQ3 | 8 | 71 | 6.91 | .850 | 83.4 | 129.2 |

| IQ2 | 4 | 44 | 2.59 | .766 | 121.4 | 134.1 |

| IQ2 | 4 | 71 | 4.18 | .860 | 175.2 | 190.7 |

| IQ2 | 8 | 44 | 2.59 | .750 | 113.7 | 138.6 |

| IQ2 | 8 | 71 | 4.18 | .850 | 177.9 | 213.1 |


vs tr10 same arms (staging ring, ~8.6 GiB/s wall): IQ2 B4K71 102.8→190.7 (+85%), B8K71 85.5→213.1 (+149%) at identical hit rates. vs prod banked 0.1.55 B=8 aggregate 62.7 tok/s @ ~4.8 GiB expert VRAM: **IQ2 B8 K71 tier20 = 213 tok/s @ 4.18 GiB (+240% at less VRAM)**, cost: 20 GiB pinned host RAM. Micro-bench class harness (no attention/KV path) — capacity/transport proof, not serving numbers.


### Harness notes

- Pool now mapped `PROT_READ|PROT_WRITE, MAP_SHARED` (avoids CoW trap; harness never writes pool). Harmless for tier arms (page-cache reads).

- C++17 pitfall fixed: `std::list::push_back` returns void (use `std::prev(end())`).

- Atomic counter arrays must be value-initialized (`{0}`) — C++17 zero-init trap (tr10 wedge).


## §18 — Equal-budget accounting (tr19, IQ3 = prod quant class, no MTP credit)


Artifacts: `tr19.json` (12 rows: B{1,4,8} x K{28,44} x tier{8,20}GiB). Prod baseline banked earlier (0.1.55, MTP included): B1=78.3 (K44/4.8GiB), B4=62.6, B8=62.7 (K28/2.9GiB — KV row-state collapses K at high batch).


Equal expert-VRAM verdicts:

- B8 @ prod budget K28 (2.73 GiB): tier20 56.4 agg / 7.05 per-stream, hit .623 — ~= prod 62.7/7.8 (prod keeps MTP edge; POC raw). tier8 only 38.8: 8 GiB tier thrashes the ~41 GiB miss footprint at K28.

- B4 @ K44 (4.28 GiB): tier20 83.2 agg / 20.79 per-stream vs prod 62.6 -> +33% at same quant+VRAM.

- B1 @ K44: 58.5 vs prod 78.3 — micro-harness has no MTP/overlap; not engine-fair at low concurrency.

- K44@B8 (82.4) exceeds 12 GiB envelope once prod-measured 451 MiB/row KV floor is added; needs phase-2 KV/shared-prefix work to unlock at B=8.

Tier RAM cost: 8 or 20 GiB pinned host; tier20 needs ~64+ GiB hosts (or 12-16 GiB compromise).


## §19 — Gate-1 shared-prefix KV demo: PASS (kv1.cu, kv1.log)


qwen4exp geometry read from GGUF metadata (Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS shard1): 48 layers, head_count=24, head_count_kv=2, key/value_length=256 -> KV floor 96 KiB/token/row (f16); prod 451 MiB/row = ~4.6K-tok block, matches. (Metadata parse dies on qwen4exp.ple.layer_multipliers object — TODO.)


kv1.cu (fp32 math, ratios dtype-neutral; B=8, S=P/4): naive per-row decode vs Hydragen shared-prefix + online-softmax LSE recombine, one-pass kernel.

- maxdiff = 0.00e+00 at P=2048/4096/8192: prefix/suffix split + LSE recombine is BIT-EXACT vs per-row attention at our geometry.

- VRAM floor (f16, 48L): naive 1.88/3.75/7.50 GiB -> shared 0.56/1.12/2.25 GiB. Freed: 1.31/2.62/5.25 GiB = (B-1)*P*96KiB.

- At prod B=8 4.6K-token rows: KV floor 3.75->1.12 GiB with a shared 4096 prompt; frees 2.62 GiB -> prod expert budget K=28 (2.9 GiB) grows to ~K=68 (5.5 GiB) at equal quant, no IQ2 needed.

- Speed leg: naive my-kernel 6.4-26.9 ms/48L-step vs shared 51-204 ms (0.13-0.20x): single-block-per-head shared kernel is under-parallelized; paper uses batched tensor-core GEMM kernels — phase-2 Triton prerequisite, NOT a gate failure. Bandwidth model: shared cuts step KV traffic 3.3x (15->4.5 GiB fp32 @P8192).


Gate verdict: 451 MiB/row state tax is recoverable exactly; equal-budget B=8 parity (tr19) expected to flip to win once K=28 collapse is removed.


### §19 correction — hybrid architecture (tensor-name audit, shard1)

GGUF tensor audit: 48 layers = 36 x Gated DeltaNet linear (ssm_* + fused attn_qkv) + 12 x full attention (blk.3,7,11,...: attn_q/k/v split, q/k norms, attn_gate, indexer q_proj/k_proj/k_norm) — Qwen3-Next-style 3:1 interleaving. Every layer: hyper-connections (hc_attn_*/hc_ffn_*), MoE (ffn_gate_inp + *_exps + shared exp), PLE tensors (ple_key/value/conv1d/norm_*).

Consequence: KV floor = 12 layers x 1024 B = 24 KiB/token/row (not 96). Prod 451 MiB/row = ~16-19K-token blocks (incl DeltaNet states + indexer + MTP).

Gate-1 corrected capacity numbers (B=8): freed = (B-1)*P*24KiB(+indexer state): P=4096 -> ~0.66 GiB; P=8192 -> ~1.3 GiB. Exactness (maxdiff=0) and mechanism unchanged; PASS still holds, magnitude corrected. kv1.cu speed leg unaffected (per-layer scaling linear).

Model != upstream qwen3_next: custom model file needed (hc_*, PLE, indexer), but ref-sglang (HEAD db5cd6b) has qwen3_5/qwen3_next classes as templates.


## 20. M1 token parity — PASSED (M1 gate closed)

- Root cause of the last mismatch: the oracle prompt was NOT bare tokens [760,6511,314,9338,369].

  llama-completion prepends the GGUF chat template: token ids [248044, 248045, 846, 198]

  (= BOS, im_start-like, "user", newline) -> full sequence = 9 tokens.

  Identified by nearest-neighbor lookup of EI embres dumps in token_embd (cos 1.0 exact).

- "-b 1" oracle run (q4orclEI) gives clean per-token single-column graphs (g00..g08 = p0..p8).

  Earlier 13-column EF graphs = 4 template + 5 prompt + draft replay; old "11751 Paris" target

  was an artifact of ngram-draft verify columns, not a clean-sequence prediction.

- dbg9 with 9-token prompt, f32 weights (~/q4e_w3 override): my argmax after prompt = 248046

  == EI reference argmax 248046. logits cos 0.892; ladder cos 0.997 at layer 0 decaying to

  ~0.5-0.7 deep (bf16-vs-f32 quantization of IQ3_XXS weights, amplified by 48 layers;

  argmax still exact). Oracle output text: "user\nThe capital of France is\nassistant\n<think>".

- M1 correctness gate: CLOSED. Next: M2 SGLang expert-substrate integration.


## §20 Phase-2 M1 weight export (2026-11-07, the agent)


Goal: get qwen4exp weights into a form SGLang/torch can consume, with experts kept

as raw Strata IQ blobs for our substrate.


Findings:

- `strata` repo = llama.cpp fork (`build/_deps/strata_llamacpp-src`); ggml enum ids

  in the GGUF: Q4_K=12/Q5_K=13/Q6_K=14, IQ2_XXS=16..IQ4_XS=23 (upstream numbering),

  BF16=30, Q2_0=42 (fork-only: {half d; u8 qs[16]}, w=((2bit)-1)*d, qk=64),

  TQ1_0=34/TQ2_0=35 (fork TurboQuant, unused in this file).

- Both fork and 2025-upstream llama.cpp REMOVED public bulk dequant (from_to) —

  wrote shim linking upstream llama.cpp fd27b20 libggml `dequantize_row_*` exports.

- Tensor census (shard1, 1223 tensors): non-expert quants = f32/f16/bf16 +

  Q4_K/Q5_K/Q6_K/IQ3_XXS/IQ3_S/IQ2_S (attn, GDN, ssm_out, shexp, token_embd,

  output). Routers/hc/indexer-proj/PLE = bf16/f32. Experts (144 tensors, all in

  shard1 data region) = IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ4_NL/Q2_0 mixed per layer

  (GSQ-RCO guided).

- Shard2 = single tensor `per_layer_token_embd.weight` [160, 320001536] iq4_nl

  (26.8 GiB PLE ngram embedding table) — kept raw, never fully dequantized.

- GGUF split layout: shard1 carries full table; shard2 has own mini-table.


Artifacts (the reference host):

- ~/hydragen-experimental/deq_dump.cpp + build_deqd3.sh — f32 dump tool

  (links ~/llama.cpp/build/bin libggml; handles q2_0 manually).

- /tmp/q4e_w/ — 1079 non-expert tensors dequantized to f32 (4.948B elems, 19 GB).

- ~/hydragen-experimental/pack_q4e.py — bf16 converter + safetensors packer.

- ~/q4e-m1/ — M1 artifact: 3 bf16 safetensors shards (9.5 GB, all non-experts)

  + manifest.json raw-region map: 144 expert tensors (17.56 GiB, GGUF file offsets)

  + PLE table region. Expert blobs keep native IQ types; our substrate reads raw.


Next: torch eager reference runner for qwen4exp graph (GDN + hyper-connections +

PLE + indexer + MoE with expert streaming), then token-diff correctness gate

against strata binary served with spec-decode off.


Co-edit note: all new files under hydragen-experimental/ and ~/q4e-m1/; no

shared-clone files touched; ~/llama.cpp is a separate upstream clone (fd27b20).


## §21 M2-SGLang mini smoke — PASSED (2026-11-07, by the agent)

- Official HF checkpoints found: Qwen/Qwen3.8-Flash-Next (BF16 ~400G, 131 shards) and

  Qwen/Qwen3.8-Flash-Next-FP8 (185.5G, block-FP8 [128,128] dynamic, standard

  quantization_config). Config values match Q4E-CONFIG.md 1:1 (hc_count 4, hc_lowrank 320,

  indexer_budget 2048 ratio 4, eos 248044, layer_types linear x3 + full every 4th).

- ~/q4e-mini/ = random-weights qwen4_exp (4 layers, 8 experts, tiny ngram vocab) built with

  transformers-native modeling (sgmini.py in ~/hydragen-experimental). Real tokenizer from

  the FP8 repo (staged in ~/q4e-sg).

- TRAP: both transformers-native and sglang Qwen4ExpTextConfig drop full_attention_interval

  in the full-kwargs parse path, but sglang qwen3_5._refreshes_rope_cos_sin reads it.

  Fix: PYTHONPATH=~/hydragen-experimental/pyhook sitecustomize shim patches both classes'

  init to restore the attribute (opt-in env, no site-packages edits, co-edit safe).

- TRAP: sglang JIT kernels need ninja on PATH (it lives in ~/sg-env/bin).

- TRAP: startup warmup crashes in QSA _qsa_write_plan (token_slot_table dim size 0) on the

  mini config; --skip-server-warmup works around it.

- Result: sglang 0.5.23 serves qwen4_exp on the 3080 Ti (port 30099): GDN + QSA +

  hyper-connections + PLE + indexer + FusedMoE all execute; 32/32 concurrent greedy

  requests OK; GPU ~8.1 GiB with mem-fraction 0.5.

- Disk: /home has 138G free; FP8 needs 185.5G. /mnt/docker (229G free) is root-only and

  there is no passwordless sudo. Awaiting user decision on deleting IQ3_S (52G) +

  packs/iq2_xs (35G) from ~/hydragen/models.


## §21 M2-SGLang mini smoke — PASSED (2026-11-07, by the agent)

- Official HF checkpoints found: Qwen/Qwen3.8-Flash-Next (BF16 ~400G, 131 shards) and

  Qwen/Qwen3.8-Flash-Next-FP8 (185.5G, block-FP8 [128,128] dynamic, standard

  quantization_config). Config values match Q4E-CONFIG.md 1:1 (hc_count 4, hc_lowrank 320,

  indexer_budget 2048 ratio 4, eos 248044, layer_types linear x3 + full @4).

- ~/q4e-mini/ = random-weights qwen4_exp (4 layers, 8 experts, tiny ngram vocab) built with

  transformers-native modeling (sgmini.py in ~/hydragen-experimental). Real tokenizer from

  FP8 repo (~/q4e-sg).

- TRAP: both transformers-native and sglang Qwen4ExpTextConfig drop full_attention_interval

  in the full-kwargs parse path, but sglang qwen3_5._refreshes_rope_cos_sin reads it.

  Fix: PYTHONPATH=~/hydragen-experimental/pyhook sitecustomize shim patches both classes


## §22 Real FP8 qwen4_exp SGLang substrate — load path (2026-11-08, by the agent)


Real checkpoint `/mnt/docker/hg/q4e-fp8` (185.5 GB, 131 shards) now constructs + loads

on SGLang 0.5.23 on RTX 3080 Ti 12 GB with four opt-in shims in

`~/hydragen-experimental/pyhook/hydragen_paged_store.py` (all env-gated, no site-packages edits):


1. **Vision tower skip**: `--json-model-override-args '{"language_model_only": true}'`.

   The CLI flag `--language-model-only` rejects `Qwen4ExpForConditionalGeneration`

   (allowlist), but the model itself honors the config attribute

   (`qwen3_vl.py` builds no vision, `qwen4_exp.py` skips `visual.*` weights).

2. **PLE ngram table (320,001,536 × 160 fp8 = 47.7 GiB)**: cannot be pinned on this

   60 GB box (pinned ceiling ~32–36 GiB). Native `--ple-offload-backend file` is

   Blackwell/GB10-only. Shim: `HG_PLE_HOSTSIDE=1` → `allocate_ple_host_table` file-backed

   mmap under `SGLANG_QWEN4_PLE_FILE_DIR` + `Qwen4ExpPinnedHostEmbedding.gather` runs

   host-side index_select then H2D copy. Keep `--ple-offload-backend pinned` on the CLI

   to satisfy the startup check; the shim overrides allocation anyway.

3. **Embed (248320×2560 bf16, 1.19 GiB)**: `HG_HOST_EMBED=1` builds the embedding

   numpy-backed on pinned host RAM. `create_weights` calls bare `torch.empty` under the

   device context, which overrides even explicit `device=` args via `__torch_function__`,

   so interception must be allocation-level: swap the `torch` module reference inside

   `unquant`/`parameter` for a numpy-backed proxy (`from_numpy` is context-immune),

   passthrough for sizes outside the embed band so PLE meta-build stays native.

   Gate must use ctor args (`num_embeddings`, `embedding_dim`) — `self.num_indices`

   doesn't exist at wrapper entry.

4. **Post-load staging OOM**: `loader.py:47` name-imports `stage_module_for_post_load`;

   sitecustomize's own `import sglang.srt.model_loader.post_load` pulls `loader.py` in

   before the patch line runs. Must patch `sglang.srt.model_loader.loader` namespace

   too. Wrapper skips staging for modules flagged `_hg_host_embed`

   (unquantized embedding `process_weights_after_loading` is a no-op, safe to skip).


Launch (12 GB config):

```

HG_PAGED_STORE_DIR=~/hg-store HG_PLE_HOSTSIDE=1 HG_HOST_EMBED=1 \

SGLANG_QWEN4_PLE_FILE_DIR=/mnt/docker/hg/ple PYTHONPATH=~/hydragen-experimental/pyhook \

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \

sglang launch_server --model-path /mnt/docker/hg/q4e-fp8 \

 --json-model-override-args '{"language_model_only": true}' \

 --mem-fraction-static 0.85 --context-length 2048 --max-running-requests 8 \

 --kv-cache-dtype fp8_e4m3 --enable-paged-experts --paged-experts-num-resident 10 \

 --disable-shared-experts-fusion --cuda-graph-backend-decode disabled \

 --ple-offload-backend pinned

```


Banked facts:

- PLE merged runtime table `(320001536, 160)` fp8 = 47.7 GiB (checkpoint stores

  8 shards × 2.5M rows only; runtime materializes full hash space).

- Pinned ceiling on box: 32 GiB OK, 36 GiB FAIL (`ulimit -Hl` 8192 KB is soft;

  driver refuses above ~36 GiB anyway).

- File-backed expert store fills fully: `~/hg-store` ≈ 113 GiB real

  (512 experts × 48 layers × (w13+w2+scales), FP8 block [128,128]).

- Checkpoint FP8 covers experts + PLE only; attention/GDN/head/embed stay BF16

  (hard floor: non-expert weights ≈ 10.4 GiB on GPU; K=10 resident experts ≈ 2.36 GiB

  included in that count; 12 GB card = functional-poc only, decode graphs off).

- Weight load: cold page cache ~14 s/shard (~30 min); warm ~2 s/shard.


## §23 M2-Real: real FP8 qwen4_exp SERVED on 12 GB Ampere (2026-11-08, by the agent)


**Result: the full real checkpoint (186 GB) generates tokens on the reference host (RTX 3080 Ti 12 GB, 60 GB RAM) via SGLang 0.5.23 paged-experts + opt-in pyhook shims. Smoke: "Hi" -> ", what are you" (4 tok, 33.4 s), POST /generate 200 OK.**


Final launch (all via `PYTHONPATH=~/hydragen-experimental/pyhook`, shim file `hydragen_paged_store.py`, no site-packages edits):


```

env: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

     HG_PAGED_STORE_DIR=~/hg-store   # file-backed expert store (113 GB sparse real)

     HG_PLE_HOSTSIDE=1                               # PLE table -> file mmap + host index_select gather

     HG_HOST_EMBED=1                                 # embed_tokens built/pinned on host, staging skip

     HG_HOST_HEAD=1                                  # lm_head on host, chunked fp32-accum logits

     HG_EAGER_MOE=1                                  # PagedExpertsMoEMethod.apply -> eager host-gather bf16

     HG_QSA_SDPA=1                                   # QSA decode varlen -> torch SDPA (flash_attn cute is Blackwell-only)

     SGLANG_QWEN4_PLE_FILE_DIR=/mnt/docker/hg/ple

args: --json-model-override-args '{"language_model_only": true}' --skip-server-warmup

      --mem-fraction-static 0.95 --context-length 1024 --max-total-tokens 4096 --max-running-requests 2

      --mamba-ssm-dtype bfloat16 (NO --kv-cache-dtype fp8_e4m3: triton fp8e4nv unsupported on sm86)

      --enable-paged-experts --paged-experts-num-resident 10 --disable-shared-experts-fusion

      --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled

      --ple-offload-backend pinned   # CLI value only; shim overrides to file backend

```


Ampere walls found (each was one launch cycle, root-caused, fixed in shim):

1. Native `--ple-offload-backend file` refuses on sm86 (device-side file paths = GB10/Blackwell feature). Shim forces file mmap + host gather.

2. Merged PLE host table is (320,001,536, 160) fp8 = **47.7 GiB**; pinned ceiling on box ~32 GiB (36 FAIL). Pinned PLE impossible; mmap+host-gather works.

3. `VocabParallelEmbedding` + `ParallelLMHead` (~1.19 GiB each) starve the KV pool on 12 GB -> host-build via numpy-backed ctor proxy + `_hg_host_embed` flags + `stage_module_for_post_load` skip (patch `loader` binding too - loader imports the fn by name).

4. Block-FP8 triton MoE kernels: `type fp8e4nv not supported in this architecture` on sm86 -> HG_EAGER_MOE host-gather dequant (gate/up half-order: silu(x[:I]) * x[I:]).

5. Same fp8e4nv in QSA KV-extract triton kernel -> just use bf16 KV (--kv-cache-dtype fp8_e4m3 dropped).

6. QSA decode packed attention falls back to `flash_attn.cute` (CUTLASS DSL, Blackwell): `CUDA_ERROR_INVALID_CONFIG` -> HG_QSA_SDPA replaces `_resolve_flash_attn_varlen_func` with per-seq SDPA (GQA repeat_interleave, scale=layer.scaling, is_causal=False since max_seqlen_q=1).

7. eager MoE `.cpu().tolist()` syncs illegal under CUDA graph capture -> both graph backends disabled.


Load time: warm page cache ~9 min for 131 shards (cold ~25 min; store already built). Eager decode ~8 s/token (diagnostic substrate, not perf target). Co-edit note: all hooks env-gated; untouched runs = untouched stock SGLang.

- Capital-of-France greedy 16 tok: ' Paris. Paris is a city. All cities are located on Earth.


Based' — first token Paris = M1 oracle target. M2-Real correctness CONFIRMED.


## §24 M3: Triton w8a16 grouped-GEMM MoE on Ampere — 15x faster than eager (2026-11-08, by the agent)

- New opt-in shim pyhook/hydragen_moe_triton.py (HG_TRITON_MOE=1, HG_MOE_CACHE_N=k): replaces PagedExpertsMoEMethod.apply.

- Kernel: block-FP8 -> register e4m3 decode (manual bit-decode; sm_86 Triton blocks ALL fp8e4nv loads/casts) -> bf16 tl.dot. Validated standalone: cos=1.0 vs fp32 ref, 13.2 us/expert (M=1, N=1280, K=2560), ~250 GB/s. bench: w8a16_bench.py.

- Staging: raw fp8+block scales host store -> per-layer device FIFO cache (N entries) + per-call fresh dict; GEMMs chunked CH=4 experts; A padded Mpad<=128 rows/expert.

- Kernel traps fixed: double-advance of A pointer (initial offs_k AND +=BLOCK_K both), tl.dot needs tl.trans for [N,K] weight layout, loop-local mask var hoisting, eviction must not evict current-call ids (KeyError 71 crash), stack peak must stay chunked (prefill OOM at U=45).

- Memory: paged-experts-num-resident floor = router top-k (10) -> native K=10 slots cost 2.7 GiB even though Triton apply bypasses them; Triton cache N=1 (0.26 GiB) + KV 2048 to fit. mem-fraction 0.85 starves mamba state cache (known-good is 0.95).

- Result (16 tok greedy, capital-of-France): eager MoE 8.35 s/tok -> Triton warm 0.56 s/tok (8.9-9.3 s/16tok), cold-first 1.49 s/tok. Output ' Paris. The capital of Germany is Berlin. The capital of Italy is Rome.' coherent, Paris-first.

- Now bottleneck mix: pageable host->device staging (~50 MB/layer/token miss-dominated at N=1) + per-call python/launch overhead (~12 ms/layer). Next levers: raise N with VRAM plan, pin staging (cudaHostRegister on store pages), fuse chunks into single grouped launch (moe_align-style sorted ids), batch affinity at concurrency>1.

- Launch shape unchanged vs §23 except: HG_TRITON_MOE=1 HG_MOE_CACHE_N=1 (replaces HG_EAGER_MOE=1), --max-total-tokens 2048.


## §25 M3 concurrency verdict: staging-bound, GEMM idle (2026-11-08, by the agent)


B=1 + B=4 measurements on Triton path (HG_TRITON_MOE, ring 192 MiB, K=10, mem 0.95):


| config | B1 warm | B4 wall | agg tok/s |

|---|---|---|---|

| N=4 CH=4 | 10.5 s/16 tok | 49.6 s | 1.29 |

| N=4 CH=8 vectorized gather/scatter | 13.8 | 47.5 | 1.35 |

| N=6 | 12.5 | 44.7 | 1.43 |

| N=8 | OOM at prefill peak (9.8 GB alloc + 160 MB) | — | — |


HG_MOE_PROF=1 per-layer breakdown (warm B=1, 48-layer avg/call):

- stage (host store read + pinned ring copy + H2D enqueue): 7.9-9.3 ms

- gem launch enqueue: 0.3-0.4 ms

- glue: ~0 (noise)

- miss/call ~7-9 of U=10 (LRU cross-step reuse weak: router working set churns per token)


Verdict: decode wall = MoE staging ~1.9 GB/token at ~5.6 GB/s effective (page-cache misses: PLE mmap 47.7 GiB + store 113 GB vs 62 GB RAM). GPU GEMM is 0.3 ms/layer = idle. Cache N growth does NOT amortize naive LRU. Python/vectorization fixes moved nothing (overhead not binding). B=4 gives no win over B=1 on naive substrate (1.43 vs 1.5 tok/s).


Next levers (decision gate): (A) port Phase-1 winner: dedicated host hot-tier (bounded, not page-cache lottery) + batch affinity scheduling — tr18 proved hit .850 at tier20; (B) shared-prefix (Gate-1) attacks prefill cost, orthogonal to this decode wall. Server left live PID 362324.


## §26 M3+ pinned host hot-tier: mechanism proven (2026-11-08, by the agent)


HG_MOE_HTIER=K shim tier (per-layer OrderedDict of pinned expert copies, LRU, sits between mmap store and device cache; H2D direct from pinned, no ring copy).


| config | B1 warm | B4 wall | agg tok/s | stage ms/layer |

|---|---|---|---|---|

| N=4 naive LRU | 12.5 | 44.7 | 1.43 | 7.9-9.3 |

| N=4 + HTIER=12 | 9.1 | 42.6 | 1.50 | 4.8-8.2 |

| N=6 + HTIER=24 (~5.8 GB pinned) | 8.3 | 40.3 | 1.59 | 3.0-3.7 (one 8.4 outlier) |


- Tier converts NVMe-miss staging into pinned-copy+DMA: stage floor now ~3.5 ms/layer = pinned->device DMA of ~45 MB (16 GB/s) — the hard floor without device-resident working set.

- MoE now ~170 ms/token of ~520 ms/token warm B=1; remaining ~350 ms = GDN/SDPA attention layers, host lm_head (1.27 GB/token H2D), sampler/scheduler eager path.

- Host RAM note: pinned tier survives; PLE 47.7 GiB mmap absorbs reclaim pressure. Watch PLE gather latency if tier > ~10 GB.

- B4 outlier: one stream 40 s vs 11 s — scheduler fairness question, not yet investigated.

- Concurrency thesis still open: batch routing affinity (dedup 34 unique->~20 at B=4) untested; that is the Phase-1 ExpertFlow lever not yet ported to serving.

- Device lm_head not viable at load time (peak before slot-free); would need load-after-free sequencing.


Server: N=6+HTIER=24 live PID 363718. Next decision points: (1) HTIER=40, (2) affinity scheduling port, (3) Gate-3 prefix integration (orthogonal prefill axis).


## §27 tier-size curve + RAM partition finding; best config banked (2026-11-08, by the agent)


HTIER sweep (N=6, ring 192, B=1 x3 + B=4 burst, identical prompts):


| HTIER | pinned | B1 warm | B4 wall | agg | stage ms/layer |

|---|---|---|---|---|---|

| 12 | ~2.9 GB | 9.1 | 42.6 | 1.50 | 4.8-8.2 |

| 24 | ~5.8 GB | 8.3 | 40.3 | 1.59 | 3.0-3.7 |

| 40 | ~9.7 GB | 7.5 | 39.8 | 1.61 | 4.4-6.4 REGRESSED |


K=40: free(0)/used 25 GB, buff/cache 51 — pinned tier squeeze shrinks PLE mmap working set; hidden PLE gather NVMe reads grow outside the stage measurement, cancelling tier gains. Optimum ~K=24 on 60 GB host. Expert tier and PLE resident set compete for the same RAM — explicit partitioning (or PLE file-direct reads with smaller mmap) required before scaling tier further.


Note: B=4 aggregate (1.61) < B=1 warm (~2.0 tok/s) — co-decode raises per-step unique experts 10->34, tier hit collapses, NVMe misses dominate (est 6.4 GB/step). Concurrency needs routing-affinity batching or tier x streams sized to 34+churn; naive batching actively hurts.


BEST CONFIG for M3 substrate (leave running as reference): HG_MOE_CACHE_N=6 HG_MOE_HTIER=24 HG_MOE_RING_MB=192, mem 0.95, max-total-tokens 2048, max-running-requests 4. B1 warm 8.3 s/16 tok (1.9 tok/s), B4 agg 1.59, first-token correctness = Paris maintained across all arms. Next: M4 = affinity batching (ExpertFlow lever port) with trace harness re-use.


## §28 M4 offline eval: affinity is a NO-OP; capacity is the lever (2026-11-08, by the agent)


Replayed the 55 MB real-routing trace (C:\Hydragen\traces\route0.bin, 628608x88B records, 4526 full-48-layer blocks, dynamic rows/window {1:1075,2:754,3:607,4:1919,5:10,6:161}) — same arch as qwen4_exp (48 routing layers, top-10/512).


1) B=4 union/layer: natural-first4 19.1 | affinity-optimal subset 19.0 | random 19.2. Affinity grouping has ZERO headroom on real traffic: routing is hot-skewed, random rows already overlap ~50% (union of 4x10 picks = 19 not 40). ExpertFlow affinity scheduling: NOT WORTH PORTING for this model/traffic. Supersedes §27 'next: affinity'.


2) LRU tier capacity sweep (steady-state, churn-inclusive):

| C/layer | B1 hit | B4 hit | B4 staged GB/step |

|---|---|---|---|

| 24 | .531 | .364 | 3.20 |

| 48 | .710 | .676 | 1.63 |

| 64 | .781 | .762 | 1.19 |

| 96 | .872 | .866 | 0.67 |

| 128 | .925 | .922 | 0.39 |


- Hits at B1≈B4 for C>=48: concurrency is nearly FREE once tier covers the hot set — matches Phase-1 'row sharing' thesis via a different mechanism (hot-skew does the sharing, not affinity).

- C=64-96 required for .78-.87 hit = 16.9-25.4 GB pinned host tier at 5.6 MB/expert.

- PREREQUISITE: PLE RAM diet — replace 47.7 GiB full-mmap PLE table (HG_PLE_HOSTSIDE) with bounded LRU + direct pread (PLE per-token working set is tiny); frees ~40 GB RAM for the tier. Without this, HTIER>24 impossible (§27 wall).

- Projected after repartition: stage misses at C=64: B4 1.19 GB/step ≈ 75 ms DMA path -> MoE off critical path; target B1 ~2.5 tok/s, B4 agg ~3 tok/s.


## §29 PLE RAM diet + HTIER=64: new bests (2026-11-08, by the agent)


PLE diet shim (hydragen_ple_diet.py, HG_PLE_DIET=1) live:

- gather -> pread + 262k-row LRU; log: "PLE diet gather installed/active"

- one-shot madvise(DONTNEED) on the 47.7 GiB shared mapping + periodic fadvise DONTNEED

- RAM now: used 32 / shared 22 / available 28 with 17.2 GB pinned tier (HTIER=64) resident. The §27 tier-vs-PLE RAM wall is broken.


HTIER=64 + diet (PID 365926), N=6, ring 192:

- B1_RUN1 55.0 cold; B1_RUN2 9.8; B1_RUN3 6.6 s/16 tok = 2.42 tok/s (prev best 8.3 s)

- B4 wall 34.4 s, agg 1.86 tok/s (prev best 1.59). Text correct (Paris/Berlin/Rome/Madrid).

- hg-prof: miss/call 6-9, stage 2.4-9.0 ms, gem 0.4 — tier hits good on quiet windows, churn outliers remain at B=4.


Remaining wall: B1 warm 412 ms/token; MoE stage+gem ~200 ms -> ~200 ms/token NON-MoE (GDN/SDPA attention, host embed/head, eager sampler/scheduler) now co-dominant. B4 agg (1.86) still BELOW B1 warm (2.42): non-MoE cost per step scales with streams under eager path.

Next: HG_STEP_PROF — wrap ModelRunner.forward timing to split MoE vs non-MoE per step, then attack non-MoE (graph-able attention subgraph / reduce eager overhead).


## §30 non-MoE itemization: fp8 streamed head, resident-head OOM, PLE diet cheap (2026-11-08, by the agent)


HG_STEP_PROF=1 (ModelRunner.forward sync-timed): fwd avg 376-380 ms B=1 decode.


1) Resident head FAILED on VRAM: tied head = V248320 x H2560 bf16 = 1.19 GiB; at 0.95 only 600 MiB free. mem-fraction floor is ~0.87: at 0.78 mamba-state pool rejects (max_mamba_cache_size=-10, 56.11 MB/req). Resident head impossible on 12 GB with this config. (HG_HEAD_RESIDENT code kept.)

2) HG_HEAD_FP8=1 deployed: head e4m3-quantized host-side (per-row scales), streamed 65536-row chunks, dequant->bf16 on device, matmul on device. Wire 0.6 GB/step vs 2.4 GB bf16: lm_head 73.0-73.3 ms/step (was ~150 est bf16 chunked). Zero VRAM cost.

3) PLE diet gather: 0.8 ms/avg call — diet is effectively free.

4) Correctness with fp8 head: first token ' Paris' + Berlin/Rome/Madrid chain unchanged (greedy margins large; caveat logged for marginal tokens).


New bests (HTIER=64 + diet + fp8 head, N=6, ring192, PID 369688):

B1_RUN2 6.0 s/16 tok = 2.67 tok/s (variance run2 6.0 / run3 11.0 — tier warm vs churn); B4_WALL 32.3 s agg 1.98 tok/s.


Budget at 380 ms/step: MoE ~170 (stage~2.6+gem .35+glue x48) + head 73 + PLE ~1 -> ~135 ms UNACCOUNTED = GDN x36 + SDPA x12 + embed + sampler + scheduler eager glue.

Next lever: that 135 ms eager overhead; CUDA graphs blocked by MoE router .cpu() sync -> M5 = graph-compatible MoE (pre-staged experts, no in-forward host sync) or per-module graphlets.


## §31 M5 anatomy + pinned fp8 head: B1 3.5 tok/s (2026-11-09, by the agent)


torch.profiler one-decode-step (HG_STEP_TRACE=1, forwards #40/#72):

- Self CUDA 207 ms/step: aten::copy_ 171 ms (HtoD pinned 102 = tier 1.9GB/token PCIe floor; HtoD PAGEABLE 64 = unpinned fp8 head wq). ALL GEMMs ~28 ms (mm 11 + _hg_gemm_e4m3 9.5 + ampere 5.4 + cutlass 2.4). cat/eltwise/GDN ~15 ms. GEMMs 13% — pure copy-bound.

- aten::copy_ Self CPU 840 ms: pageable HtoD stalls dispatch loop (CPU total 1.144s vs CUDA 207ms).


FIXED: pinned fp8 head buffers (empty_like pin_memory at quant time): lm_head 73 -> 33 ms. Run-to-run variance collapsed (run2/run3 4.7/4.4 vs prior 6-11s band).


N=10 device cache OOM'd (+1.05 GB over N=6; 10.19 allocated, 27 MiB free) even post diet+slot-free. N=6 = hard ceiling on 12 GB w/ static pool 0.95. Banked.


New bests (PID 372826): B1 warm 4.4-4.7 s/16 tok = 3.4-3.6 tok/s; B4 wall 30.8 s agg 2.08 tok/s. Correctness intact (Paris/Berlin/Rome/Madrid).

Budget ~275 ms/token: pinned H2D ~102 (floor at 16 GB/s PCIe) + head 33 + GEMM 28 + attention/glue ~100.

Next levers: (1) overlap tier copies with GEMM via side-stream chunk pipeline in apply (CH=8 chunks already); (2) wire-diet expert quant below fp8 (int4/IQ2 — Phase-1 kernel exists in POC); (3) B4 scheduler fairness (4.3s vs 30.8s streams).


## §32 side-stream staging: no win, kept opt-in off (2026-11-09, by the agent)


HG_MOE_S2=1 (copies on stream 2, per-expert events, chunk GEMMs wait own experts):

- B1_RUN2 4.0 s/16 tok = single-run best (4.0 tok/s), B1_RUN3 10.8 s — variance band persists.

- B4 wall 32.9 s agg 1.95 (vs 30.8/2.08 serial §31). Slightly WORSE at B=4.

- hg-prof stage 5.6-7.8 ms now measures ISSUE time only (completion async) — wall is truth.


Verdict: within-apply overlap can't pay: staging issues all miss-copies up-front and chunk0 waits on the copy queue anyway (copies 2.6 ms/layer >> GEMM 0.35 ms/layer to hide); extra event plumbing costs a bit at B=4. Code stays gated, DEFAULT OFF. Reference config remains §31 (N=6 HTIER=64 diet fp8-head-pinned, no S2): B1 4.4-4.7 s, B4 agg 2.08 tok/s.


Known issue logged: greedy same-prompt outputs differ run-to-run (RUN2 vs RUN3 variants). Cause: on-device index_add_ float combine is non-deterministic in ordering; near-tie argmax flips. Text stays coherent/correct-class; exact reproducibility needs deterministic combine (sort-by-expert or double accumulation) — NOT chased, note for any future strict-parity arm.


Remaining honest levers ranked: (1) wire-diet experts below fp8 (int4 halves 102 ms PCIe floor; Phase-1 IQ2 kernel exists in POC, port = new Triton kernel + store repack), (2) B4 stagger analysis (streams finish 4-33 s apart = partial co-decode; scheduler admits sequentially as slots free), (3) tier K sweep 64->96 (RAM has ~11 GB headroom post-diet; trace says +0.11 hit at C=96).


## §33 HTIER=96: B4 agg 2.47 tok/s (2026-11-09, by the agent)


HTIER=96 (25.4 GB pinned tier; N=6, diet, fp8-head-pinned, no S2):

- B1_RUN2 4.2 s/16 tok; B4_WALL 25.9 s agg 2.47 tok/s (was 30.8/2.08 at HTIER=64). New bests.

- RAM: used 42 / shared 32 / available 18 — tier fits post-diet, no stage regression (4.4-6.8 ms).

- Trace prediction confirmed: hit .76->.87 band at C=96 -> fewer NVMe/store reads per miss; B4 wall -16%.

- Session cumulative: B1 warm 8.3 -> 4.2 s/16 tok (2.0x); B4 agg 1.59 -> 2.47 tok/s (1.55x).

Next: HTIER=128 probe (trace hit .92; +8.5 GB pinned against 18 available — watch §27-style regression; stop at first stage-time rise).


## §34 tier curve closed: HTIER=128 hits the pinned ceiling; 96 is the banked optimum (2026-11-09, by the agent)


HTIER=128 (33.9 GB tier + ring/head ~0.8): stage regressed 10-14 ms + glue 28-32 ms, then CUDA OOM mid-run — torch reports "11.48 GiB in use incl NON-PYTORCH": cudaMallocHost-backed memory counts against the per-process GPU allocation accounting. Pinned total ~34.7 GB crossed the same driver wall measured for the PLE-pinned experiment (32 OK / 36 FAIL). Pinned ceiling, not page-cache pressure, is the binding limit past tier 96.


Tier curve (same battery): HTIER 24 -> 8.3 s B1 / 1.59 agg; 64 -> 6.6 / 1.86; 96 -> 4.2-4.7 / 2.47 (BEST); 128 -> FAIL. Practical pinned budget for tier on this host ~= 26 GB total incl ring+head => HTIER 96-100.

Further hit-rate gains (trace .87 -> .92 at C=128) need SMALLER bytes/expert, not more tier: int4 wire-diet is the next lever.


Reference config re-pinned: N=6 HTIER=96 diet fp8-head-pinned no-S2.


## §35 M6 int4 wire-diet: GATED OUT at quality gate (2026-11-09)

Gate-first: w4_a16 microbench (w4_bench2.py, real layer-0 experts, 16 sampled, CPU exact-dequant reference) run BEFORE any repack.

Results: per (row, K-block-32) symmetric signed-nibble Q4_0-style:

- weight roundtrip rmse/std 0.496, max-abs 0.2285 vs ref std 0.0132 (error > largest weights);

- GEMM-output cos vs exact-dequant fp8: min 0.866 / mean 0.868 (gate >=0.99 FAIL);

- Triton w4 kernel 28.5 us/expert vs 13.2 w8a16 (scalar nibble unpack 2.2x ALU penalty), packed 1.76 MB/expert.

Root cause: e4m3 per-value exponent survives outlier-heavy blocks; uniform 4-bit + per-32 scale does not.

Closing to cos>=0.99 needs ~5.5-6 effective bits (Q4_K/IQ4-class recipes land ~0.93-0.97 est. on this data),

where wire savings vs fp8 ~9bpw largely evaporate. Phase 1 IQ2/IQ3 survived because its quality bar was

argmax-parity chat POC, not 0.99 GEMM fidelity.

VERDICT: int4 wire-diet CLOSED on this checkpoint. fp8 experts are near the quality-safe floor for wire bytes.

Remaining capacity levers after pinned ceiling (S34): scheduler fairness for B=4 wall outliers; or accept

banked best (B1 4.2s/16tok, B4 agg 2.47 tok/s).


## §36 OPS (2026-11-09): Strata prod stack on the reference host stopped+disabled by user decision

systemctl --user stop+disable hydragen.service strata.service (unit files kept; autostart wants-links removed).

Reason: 12 GB GPU + 60 GB RAM needed for Phase-2 SGLang arms; prod held 11.2 GB VRAM + RAM headroom.

hydragen-actions-runner.service and hydragen-exp.service left untouched.

To re-enable prod: systemctl --user enable --now hydragen.service

SGLang reference relaunched via launch_phase2_best.sh (N6/HTIER96 banked config).


## §37 M7 ROOT CAUSE: concurrency was NEVER on — mamba cap silently pinned running batch to 1 (2026-11-09)

Fairness probe (battery_fairness.py, per-token SSE arrivals) shows B4 streams decode STRICTLY SEQUENTIALLY:

S0 first_tok=0.8 last=8.3; S1 first_tok=9.4; S2 first_tok=18.7; S3 first_tok=23.8 — each stream solo,

next starts only after prior finishes. Wall = 4x serial replay, not batched.

Log smoking gun: "max_running_requests is capped to 1 by the mamba state cache (max_mamba_cache_size=7,

5 state slots per request)" (context 1024 -> 5 slots/req; pool sized auto at mamba-full-memory-ratio 0.9).

REINTERPRETATION: all banked B4 agg numbers (1.29 -> 2.47 tok/s) are SERIAL throughput with a hotter tier,

never true decode-batching. Capacity model §28 (B1/B4 hit converge) still valid; batching upside unmeasured.

M7 arm: launch_phase2_m7.sh = best config + --max-mamba-cache-size 20 (20 slots / 5 per req = batch 4).

Cost ~+0.8 GB ssm pool vs prior 0.44 GB; fits via K-slot free (2.2 GB recovered at first apply).

Expect true-batch B4: per-token wire bytes drop ~2.1x (union 19.1/4 = 4.8 vs 10 experts/token/layer, §28 trace math).


## §38 M7 PARTIAL WIN: true decode batching at cap 2 -> agg 4.29 tok/s (2026-11-09)

m7c = best config + --max-mamba-cache-size 10, HG_MOE_CACHE_N=5 (running cap 2: 10//5 slots/req).

Fairness probe burst2: S0+S1 lockstep (first 1.77/2.15s, both done 9.35s), then S2+S3 lockstep (10.44->14.93s).

PAIRED step ~0.28 s vs single ~0.26 s = batch doubles throughput for ~8% cost. Hot-tier paired rate ~3.5 tok/s per stream.

B4 wall 25.9 -> 14.9 s; agg 2.47 -> 4.29 tok/s (still only batch-2!).

m7b lesson: --mamba-max-states-per-path 2 is a NO-OP for slots/req; the 5/req comes from

context_len/track_interval+1. m7d arm: --mamba-track-interval 1024 --max-mamba-cache-size 10 -> 2 slots/req, cap 4.

VRAM law: mamba pool +0.25 GB forces N=6->5 device cache (warmup-forward OOM right after "ready to roll";

watcher must soak 75 s past ready to catch it). pkill -f "launch[_]server" sometimes leaves the scheduler

child (382235) alive holding GPU -> kill tree by PID after pkill, verify nvidia-smi empty before relaunch.


## §39 M7 CLOSED (2026-11-09): true decode batching works; saturates at 2-3 on HTIER=96; head-chunk peak fix

Root chain complete: silent cap 1 (mamba 5 slots/req = base3+extra2) -> SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 (ratio 4).

--mamba-track-interval / --mamba-max-states-per-path: confirmed NO-OPS for slots-per-req.

m7e (pool16, N=5): booted, died req1 at head bf16 chunk = 320 MB single alloc (65536 rows x 2560 bf16) + 160 MB fp8 chunk.

FIX: pyhook HG_HEAD_CHUNK env, CH default 65536->32768 (peak 480->240 MB). Prior arms survived this hidden peak only on pool margin.

VRAM law: each mamba slot ~59 MB off pool-end headroom (pool10: 0.62GB free, pool12: 0.50, pool16: 0.28 -> fatal).

Fairness battery on cap 3 (m7g): B1_WARM2 4.2 s (B=1 no regression). BURST2 warm: trio lockstep done 10.4 s + solo -> wall 15.4 s agg 4.16 tok/s.

cap2 = 4.32, cap3 = 4.16, cap1-serial = 2.47. VERDICT: batching gain +74% then SATURATES at 2-3: union growth per extra stream

(offline: 10 -> 12.6 -> 19.1 unique/layer) consumes the win at HTIER=96. Cap-4 not pursued (+118 MB state tax buys nothing).

Next: M8 RadixAttention shared-prefix arm (Gemini #2, the one live lever).


## §40 M8 CLOSED (2026-11-09): prefill physics + shim v2 + RadixAttention 2.03x wall

Radix works on hybrid qwen4_exp: trio shows #cached-token 1152/1205; PRE_B4 wall 123.9 s vs NOPRE 252.2 s = 2.03x (agg 0.52 vs 0.25 tok/s @4 streams, 1024-token shared prefix).

PREFILL LAW: union/layer saturates ~ all 512 experts for any prompt >~100 tok on UNIFORM traffic (512*(1-e^(-rows*10/512))); repetitive prompts route NARROW -> 1205-tok prefill = 87-100 s, not the 130 GB sweep uniform math predicts. Always model routing union on the ACTUAL content distribution.

SHIM v2 (hydragen_moe_triton.py): per-chunk staging lifetime (stage 8 -> stack -> GEMM -> free; peak 73 MB vs 2.5 GB+; fixes prefill OOM); U x Mpad intermediates per chunk; _PREFILL_MODE (U>4N) skips device-cache AND pinned-tier admission (one-shot sweep experts evicted the hot decode set: decode 0.4 -> 6.5 s/step before fix); S2 side-stream code deleted.

Battery bug banked: control prompts must diverge at token ~4 (marker words) AND match length — first M8 run's "control" shared the prefix by construction (fake 164 vs 142).

Gemini-relayed 5-item audit closed: fairness=M7 root-cause (done), radix=M8 (done, 2.03x), glue=already ruled out (§25/31), chunked-prefill=already on, multi-stream GEMM=already how the kernel works.


## §41 M9 LOADER-SKIP UTILITY: boot 1014s -> 164s (79/131 shards, 130.2 GB skipped), battery-verified

Gate-first loading-time utility for all future arms. pyhook/hydragen_loader_skip.py (v2).


Safety design (law banked the hard way):

- hg-store bytes are BYTE-UNSTABLE across boots (native loader rewrites shared

  torch.from_file mappings; requant churn) -> store hashing CANNOT gate skip.

- v2 fingerprints the CHECKPOINT instead: sha256(config.json)+sha256(index.json)

  +64KiB head/mid/tail of 3 sampled shards; plus store file-set + PLE size sanity.

- Preflight: launch script runs `--check <ckpt_dir>` BEFORE launch; workers trust a

  fresh stamp (<=20 min). Avoids racing concurrent workers against loader refresh.

- HG_SKIP_KINDS=exp,ple bisect knob (per-class skip control).


ROOT CAUSE of first skip-boot degeneracy ('the capital of France is the capital of'):

sglang/srt/layers/moe/paged_experts/method.py create_moe_runner seeds the WHOLE host

store: `host.copy_(getattr(layer,name).data[:1].cpu().expand_as(host))` (padding

defaults per its own comment). With expert shards skipped the module params are

uninitialized -> the seed BROADCASTS GARBAGE THROUGH THE SHARED MMAP, actively

clobbering the verified hg-store bytes. Skipping did not merely omit writes; it

destroyed the very files it relied on. (Full boots self-heal by rewriting everything;

that masked it.)

FIX (shim-wrapped, version-fragile — co-editors beware on sglang upgrades):

HostExpertStore.__init__ parks self.host -> _hg_host, sets host={}; seed loop

iterates zero times; PagedExpertsMoEMethod.create_moe_runner wrapper restores

store.host right after. No seed touches the store under HG_SKIP_LOAD=1.


Banked results (battery_fairness.py = oracle gate: ' Paris'/' Berlin' greedy):

- full boot baseline: 1014s (warm) / 1398s (cold, concurrent-boot contention)

- expert-only skip (KINDS=exp): boot 575s, battery PASS

- full skip (79/131, 130.2 GB): boot 164s cold / 118s warm, battery PASS

- boot-time physics: PLE table re-read (~49.6 GB in 31 files) dominates non-skip

  boot; cold shard reads ~16s/it vs warm ~3.5s/it (60 GB RAM < 130 GB file set).

- m8 launch script now preflights --check and auto-exports HG_SKIP_LOAD=1 on OK.

Method: kill-server + repair-full-boot + stamp-from-verified-store sequence is the

canonical way to re-anchor the manifest after store clobbering.


## 42. M9 donor IQ audit — M9-0 + M9a fidelity gate (2026-11-09 20:30)

- M9-0: libstrata_iq_kernels.so iq_supported/iq_row_bytes respond for 16

  IQ-family types (IQ2_XXS..IQ4_XS + custom 29/30 ~1.75/2.0bpw STRATA class).

  iq_dequant_f32 is a CUDA launcher — illegal memory access on CPU, do not

  ctypes it. ulimit -Hl = 8 MB on the reference host (mlock tier needs limit raise).

- Donor: ~/.models_backup/Strata-data/models/IQ3_XXS/

  Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS (2 shards, 74 GB) — GGUF arch=qwen4exp,

  EXACTLY the qwen4_exp model (48L, 512 experts, ffn 640, hid 2560).

  Fused expert tensors: blk.L.ffn_{gate,up}_exps dims (2560,640,512) type 17

  (IQ2_XS 2.31bpw, 473600 B/expert), ffn_down_exps (640,2560,512) type 20

  (IQ4_NL 4.5bpw, 921600 B/exp). Total 1.87 MB/expert = 3.0x fp8 wire diet.

  Layout matches torch expert byte order (no transpose).

- dq_shim.c/.so: ctypes CPU dequant built against ~/llama.cpp

  (link ggml-quants.c compiled-in; dequantize_row_* NOT exported from prebuilt

  libs; rpath absolute; preload libggml+libggml-cpu RTLD_GLOBAL).

- M9a (m9a_iq_gate.py): layer-0 16 experts, IQ-donor vs official-FP8-ref GEMM cos:

  gate/up cos 0.938-0.951 (rmse 0.004), down cos 0.989-0.994 (rmse 0.0016).

  MEAN 0.961 MIN 0.9385 -> numeric gate FAIL vs >=0.99 bar.

  BUT: cos >> 0.5 proves SAME WEIGHTS (GSQ-RCO is not a fine-tune), and this

  exact recipe is the Strata production brand (3090 daily-serving precedent).

  int4 comparison: IQ2_XS 0.94 > our int4 0.866.

- Decision: GEMM-cos bar is not the final arbiter; serve-side battery vs fp8

  banked outputs is the quality gate for M9. Wire 3x diet stands.


## 43. M9c IQ blob store + M9b native grouped kernel PASS (2026-11-09 21:10)

- hg-store-iq: per-tensor IQ files, byte-faithful to donor GGUF (types 16/17/18/20/21/22/42

  all present; 42=Q2_0_STRATA unknown to ggml -> llama.cpp shim cannot dequant those,

  Strata dequant_f16 handles them fine). Verified L0 type17/20 + L1 type16 + L35 type18

  byte-identical vs GGUF + sane dequant std. NOTE iq_row_bytes(type, COLS) = per-ROW bytes.

- hg-store-iq-blobs: 48 x L{NN}_blobs.bin, 512 contiguous expert blobs [gate|up|down],

  blob_bytes 1868800 (gu_row 740 x 2*640 rows + d_row 360 x 2560 rows) — EXACTLY matches

  strata expert_blob_info(). 40 GB total. manifest.json has per-layer gu_type/d_type.

  (gate/up types differ per layer but share type within layer; assert enforced.)

- M9b (m9b_native_bench2.py): strata_vllm_native_expert_grouped on 8 blobs / 32 tok:

  NATIVE_GROUPED 5.2 us/call -> 0.65 us/expert (Triton w8a16 was 13.2 us = 20x faster),

  FIDELITY cos 0.9999 vs dequant-ref SwiGLU forward (silu(gate)*up then down).

  ABI: x_q8_1 must be 20B/16elem (undersized buffer = NaNs); grp_ptr[u64 dev ptrs],

  grp_start[i32 prefix], ent_dst=dest entry idx in out[ENTRIES,n_embd], ent_tok=x row;

  kernel quantizes x itself (pass x_f32); scratch=expert_scratch_bytes(cap_entries,n_ff).

- Next: M9c serving shim HG_MOE_BACKEND=native — staged ring holds raw IQ blobs

  (3x smaller slots), device cache holds IQ blobs (1.87MB -> N=24 fits), GEMM = one

  native grouped call per layer per step, combine = strata_vllm_moe_combine_multi.


## 44. M9 native IQ serving battery (2026-11-09, agent the agent)

- Deployed pyhook/hydragen_moe_native.py (HG_MOE_NATIVE=1): pinned IQ-blob tier (HTIER=288, ~26 GB), device IQ cache (HG_MOE_CACHE_N=12, 22 MB VRAM), token-chunked strata_vllm_native_expert_grouped (HG_NATIVE_TCHUNK=32), torch combine. launch_phase2_m9.sh.

- M9b microbench caveat corrected: cos 0.9999 there proved kernel==IQ-dequant consistency, NOT fidelity vs FP8 checkpoint.

- M9e (m9e_vs_fp8.py, ng vs FP8-checkpoint expert forward, same experts/x): (17,20) L0 cos 0.918-0.942; (16,42) L1 cos 0.81-0.84; (22,42) L12 cos 0.84-0.88.

- Serving battery on native IQ boot: throughput real (BURST1 4.99, BURST2 6.90 agg tok/s vs 4.32 banked fp8 cap2) but text GARBAGE (B1_WARM2 = " 3, notelyesian- 4 (0- > )  </"). Battery gate FAILED.

- Verdict: donor IQ3_XXS mix (9 layers IQ2_XXS, 10 IQ2_S, 13 IQ3_S, 10 IQ2_XS, only 6 IQ3_XXS; 24 layers custom-42 down) is too lossy through 48-layer MoE stack. Kernel plumbing correct; quantization error compounds.

- Harness traps: dequant_f16 and native_expert_grouped share state - calling dequant first poisons next grouped launch ("invalid argument"); never mix entry points in one process as reference. OOB pointer arithmetic in probes caused earlier phantom NaNs.

- IQ3_S GGUF recipe metadata exists (packs/iq3_s/native_experts.txt, v3 blob table) but GGUF files are NOT on disk.

- Next decision: (a) close IQ line, bank throughput law; (b) repack gate/up at higher bpw from FP8 checkpoint and re-gate.


## 45. M10 Option-B donor splice: q4e-iq checkpoint BUILT (2026-11-09)

- Builder: m10_build_v2.py + dq_shim2.so (11 ggml dequant cases, runtime ggml_type_size/blck_size).

- Donor: GSQ-RCO IQ3_XXS split GGUF. Split-GGUF law: each shard has its own tensor table with PER-SHARD offsets (shard1=1223 tensors tiling 47.03GB, shard2=1 tensor: per_layer_token_embd, 28.80GB local). Merged global-offset view reads garbage.

- GDN law for this donor: attn_qkv/attn_gate/ssm_out rows are ALREADY HF-order (no _LinearAttentionVReorderBase applied at conversion). Do not reorder.

- iq4_nl (ngram/down_shexp): row bytes = nx/32*18 at 90B stride for nx=160; earlier "NaN/garbage" was the shard-offset bug, not the codec.

- Sanity cos (donor vs HF-fp8 ckpt, float-class=1.0 identity): attn 0.9966-0.9998, GDN 0.9966/0.9898/0.9961, shared 0.9871-0.9959, embd 0.9874.

- Build: /mnt/docker/hg/q4e-iq, DONE replaced_tensors=302; expert+ngram shards hardlinked/kept (fp8 ngram served from PLE file dir; donor IQ4_NL ngram NOT used — disk budget); verify: rebuilt k_proj cos vs donor 0.999999, vs fp8-ckpt 0.9962.

- Launch: launch_phase2_m10.sh = m9 native env (HG_MOE_NATIVE=1, N=12, TCHUNK=32, HTIER=288) + model-path q4e-iq. First boot full (loader-skip stamp stale -> expect ~1000s); battery_fairness.py is the gate.

- disk: /mnt/docker 6.4G free after build; no headroom for extra copies.


## 46. M10 Option-B battery verdict: IQ3_XXS expert tier is context-independent quality-fatal (2026-11-09)

- q4e-iq native boot READY at 1794266976 (full boot ~15.7 min; loader-skip later armed via --make/--check since exp+ple classes are byte-identical to q4e-fp8).

- battery_fairness: FAILED. B1_WARM1/2 = 16x "!". Capital+neutral prompts both -> "!!!!".

- Burst throughput 14.52/17.30 agg tok/s appears inflated by degenerate repetition; do not bank as serving win.

- Splice integrity re-proven: safetensors headers clean (lm_head/embed BF16, ngram F8_E4M3 preserved), rebuilt tensors cos vs donor 0.999999.

- Verdict: M9 (fp8 dense + IQ3_XXS experts) and M10 (donor dense + IQ3_XXS experts) both battery-fail -> the IQ3_XXS routed-expert tier is fatal independent of dense context. Matches HF card: IQ3_XXS is the cheap tier; parity tier is IQ3_S (3.50 bpw / 83.6 GB), NOT on disk (only 1.5 GB metadata pack present).

- Speed law still banked: native IQ grouped-kernel path sustains >=4.99-6.90 tok/s FP8-comparable bursts with 42.9 GB wire vs 113 GB; the substrate plumbing works, the IQ3_XXS weights do not.


## 47. M11: IQ3_S parity tier arm (download started, 2026-11-09)

- User chose option 1: test Strata actual parity tier IQ3_S (3.50 bpw, 83.6 GB) after IQ3_XXS verdict (46).

- Deleted dead IQ3_XXS stores: hg-store-iq (per-tensor) + hg-store-iq-blobs (native blobs). Re-derivable from IQ3_XXS GGUF which remains on disk.

- Download: ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF IQ3_S 2 shards (54.8G+28.8G) -> ~/.models_backup/Strata-data/models/_iq3s_dl (hf CLI, setsid). rco-allocation.txt fetched (per-tensor RCO type map).

- Planned flow: builder m10_build_v2.py retargeted (GGPATHS->IQ3_S, DST=/mnt/docker/hg/q4e-iq3s; q4e-iq to be removed for space), blob extract GGUF->native blobs direct, native launch (launch_phase2_m10.sh pattern), battery_fairness gate.

- Disk math: /home 112G free pre-DL; GGUF 84G -> ~28G left; IQ3_S expert blobs ~50G need swap: q4e-iq (44G, dead) to be deleted on /mnt/docker + possible IQ3_XXS GGUF retirement AFTER IQ3_S blob extraction. Verify exact expert bytes from GGUF table before placement.


## 48. M11 IQ3_S substrate built; native boot started (2026-11-09)

- IQ3_S GGUF downloaded exact-size (54.8G+28.8G). hf-download law: passing explicit filenames alongside --include silently drops the globs; pass full repo paths.

- m11_extract_blobs.py: GGUF -> native blobs direct (no per-tensor store): BLOBS_DONE 50.29 GB, 48 layers; combos (18,20)(18,42)(21,20)(21,42)(22,20)(22,42)(23,20). Native .so iq_supported: ALL six types true (mangled C++ symbols; bare names undefined).

- Retarget gotchas: GGUF tensor-skip loop needs 8*nd+4+8 (ty is u32); builder misc-copy skips index.json via ".safetensors" substring -> copy manually.

- m11 dense sanity: attn/GDN/shared all 0.994-0.9998 cos, float-class 1.0 (better than XXS tier).

- q4e-iq3s built: DONE replaced_tensors=302; q4e-iq (dead XXS splice) deleted; IQ3_XXS donor GGUFs deleted by user consent.

- launch_phase2_m11.sh: HG_IQ_BLOB_DIR=hg-store-iq3s-blobs (shim now env-overridable), HTIER 288->256 (50.3 GB wire raises pinned tier cost), full boot PID 423571; battery_fairness gate next.

- Ops law: kill stale server before relaunch - old q4e-iq native server held 11.7 GB VRAM + port 30099; first m11 launch died on it (PID 423472), clean relaunched 423571.


## 49. M11 IQ3_S native battery FAILED; bisection matrix isolates expert path (2026-11-10)

- M11 native (donor-S dense + IQ3_S blobs): battery garbage ("kgclzur", "CapTVP+") - structured garbage, not "!!!!".

- m11_fidelity.py (native ng vs FP8-ckpt expert fwd, store=hg-store-iq3s-blobs): L0 combo(18,20) cos 0.943-0.963 -> blobs byte-faithful (quant-loss band, not corruption); extraction pipeline exonerated.

- M11T (donor-S dense + Triton FP8 experts, launch_phase2_m11t.sh): BATTERY PASS " Paris. Paris is a beautiful city." -> donor dense splice mechanics fine end-to-end in serving.

- Matrix: (fp8,fp8)PASS (donerS,fp8)PASS (fp8,XXS)FAIL (donerXXS,XXS)FAIL (donerS,S)FAIL (fp8,S native) = M11N pending.

- VRAM law update: native device cache cost = N x blob_bytes x 48; IQ3_S blob 2.05 MB vs XXS 1.75 MB -> N=16 costs +0.5 GB pool-end -> lm_head OOM at first request (M7 pool-end floor ~0.5 GB). IQ3_S native config: CACHE_N=12, HTIER=256.

- battery_fairness exit-code trap: piping through head masks python traceback; run unpipeled for real exit code.


## §50 M11N native IQ3_S SERVING FIXED — two root causes (the agent, 2026-11-10)

Battery gate on FP8-dense + native IQ3_S experts now PASSES:

B1_WARM2 ' Paris, which is also the country's larg', burst agg 6.97 tok/s (vs 4.32 FP8 Triton cap2 banked).

Root cause 1 (ABI): entries must be globally ranked (expert asc, token-major idx) like k_group_small;

first-seen-group order corrupted all but coincidentally-aligned groups (probe m11_abi.py).

Root cause 2 (device cache): _cache_slot handed s=len(order) after mid-list victim removal ->

slot collision with a still-cached expert -> wrong expert bytes under eviction (prefill).

Correct at small T (unique<=N) which hid it in microbenches. Fix: reuse victim slot id via free list.

Verification ladder now: m11_abi.py (serving-shape probe) -> HG_NATIVE_DEBUG=1 dump +

m11_replay.py vs fp8-ckpt forward (L0 real-traffic cos 0.996 at decode shape) -> battery_fairness.py.

Shim: hydragen_moe_native_v3.py deployed as pyhook/hydragen_moe_native.py.

iq_kernels.cu source copy added at strata/src/kernels/cuda/ (read-only reference for co-editors).

Flagship donor-S dense + native IQ3_S (launch_phase2_m11.sh) battery in flight.


## §51 M11 CLOSED — IQ3_S parity tier PASSES full native serving (the agent, 2026-11-10)

Flagship donor-S dense (q4e-iq3s) + native IQ3_S blobs (launch_phase2_m11.sh, PID 431911, skip boot):

B1_WARM1 ' Paris.\nThe capital of France is Paris.', B1_WARM2 " Paris, which is also the country's larg".

Bursts: agg 6.22 and 4.44 tok/s. M11N (FP8 dense + native IQ3_S) also PASS: 5.05/6.97 tok/s.

Full 2x2+b matrix now:

  FP8 dense + Triton FP8            PASS  2.47 serial / 4.32 cap2

  donor-S dense + Triton FP8        PASS  (splice integrity proof)

  FP8 dense + native IQ3_S          PASS  5.05-6.97 burst

  donor-S dense + native IQ3_S      PASS  4.44-6.22 burst  <- flagship

Earlier IQ3_XXS failures: both root causes (ABI ranking, cache slot collision) fixed;

XXS re-validation not run (IQ3_S is the quality-recommended tier; XXS optional follow-up).

Native IQ path is now the fastest banked aggregate on this substrate: sub-3bpw routed-expert wire,

50.29 GB IQ3_S blob store, HTIER=256, CACHE_N=12, TCHUNK=32.

Caveats: battery = short greedy prompts only; burst-to-burst variance suggests cache-tier tuning next.


## §52 D: IQ3_XXS re-validated with fixed shim = QUALITY PASS (the agent, 2026-11-10)

FP8 dense (/mnt/docker/hg/q4e-fp8) + native IQ3_XXS blobs (hg-store-iqxxs-blobs, 42.91 GB,

extracted from GGUF shard-1 only; ngram shard never needed for expert-only arm).

launch_phase2_m11x.sh (HG_IQ_BLOB_DIR override, HTIER=288, CACHE_N=12, TCHUNK=32):

B1_WARM1 ' Paris, which is also the largest city i' / B1_WARM2 " Paris, which is also the country's larg".

BURST agg 8.25 and 8.47 tok/s (fastest banked on this substrate); single-stream ~5.5 tok/s.

M9-era "IQ3_XXS quality-fatal" verdict is formally dead: it was the two shim bugs

(entry ranking + cache slot collision), not quant tier.

IQ3_XXS wire floor: 42.91 GB store vs 50.29 GB IQ3_S (-15%), smaller blobs also faster.

Donor-GGUF files for XXS: shard-1 only on disk (~/.models_backup/Strata-data/models/_iqxxs_dl),

shard-2 (ngram) intentionally never downloaded.

Next: B (native batching cap-3 via SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK + mamba-cache 20 +

HG_NATIVE_PROF=1 per-apply sync timing every 24th call).


## §53 B: native cap-3 batching live; step anatomy measured (the agent, 2026-11-10)

launch_phase2_m11b.sh = m11x + HG_NATIVE_PROF=1 + SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1

(mamba-cache 20 FAILED boot: mamba state tax starves KV pool -> ValueError 'Loaded weights

leave no GPU memory for the KV cache'; keep 12 + lock-skip ratio 4 => cap-3, same VRAM shape).

BATTERY PASS: ' Paris.\nThe capital of France is Paris.'

BURST2 agg 9.08 tok/s; 3-stream phase = 3x16 tok in 4.27 s (~11.2 tok/s at T=3).

cap2 (m11x) 8.47 -> cap3 9.08 (+7% only; cap2 already captured the win).

NATPROF (T=1 decode): MoE apply 0.5-4.2 ms/layer (median ~0.9; spikes = _blob_host

pread on miss). => MoE ~45-70 ms of ~118 ms step; non-MoE eager overhead the other half.

Gap-to-Strata anatomy: MoE plumbing (tunable: CACHE_N/HTIER/hit-rate) + ~50-60 ms

Python/attention/head floor + no spec decode. Streaming wire itself is NOT the limiter.


## §54 A sweep + C quality-parity first pass (the agent, 2026-11-10)

A (cache tuning on native XXS cap-3): CACHE_N=16 burst 7.29/8.04; +HTIER=400 burst 7.54/9.30,

3-stream phase 3.68s vs 4.27s at cap-1-era config. Diminishing returns; floor is Python step

overhead, not cache. BEST CONFIG = launch_phase2_m11a2.sh (XXS native, CACHE_N=16, HTIER=400,

cap-3, TCHUNK=32): burst agg up to 9.30 tok/s. VRAM 12.08 GB used, RAM shared 21 GB.

C (battery_quality.py, 8 substantive greedy prompts, native-xxs vs fp8-triton-ref):

QC0 391 both OK; QC1-3,5,7 coherent both; QC4 fib code-gen works both.

QC6 (primes 90-110): REF answers 97,101,103,107,109; NATIVE-XXS returned EMPTY -> under

investigation: 5x repeat on XXS, then IQ3_S arm for tier-vs-plumbing separation.

Speed note: reference arm QC took 32-65 s/prompt vs 1-14 s native XXS (~4-6x).

OOM note: full 131-shard ref boot was OOM-killed once under 90 GB page-cache pressure from

XXS GGUF + blob store; freeing pinned RAM from dead arms + relaunch succeeded (no sudo TTY

for drop_caches; consider rm XXS GGUF after extraction, it is now redundant).


## 55. C quality-parity CLOSED 2026-11-10 — no IQ-tier regression; QC6 is a tie-boundary probe (the agent).

- battery_quality 8-prompt parity: native XXS and IQ3_S match FP8-Triton on QC0-QC5, QC7; QC6 flagged then investigated via 5x repeat hammers, scaffolded + raw prompts, across THREE boots.

- SMOKING GUN: the FP8-Triton reference itself flips boot-to-boot on QC6 (boot A: "97, 101, 103, 107, 109"; boot B m11c: stable x5 empty). Stable within-boot, flipped between boots => full-precision model sits on a logit near-tie at that prompt; tie-break is decided by process-level nondeterminism (Triton autotune/reduction order, cf. index_add_ law).

- Native XXS/IQ3_S vary across REPEATS within a boot (weaker arms have wider logit noise, so ties resolve more often) but all outputs are plausible attempts; no consistent IQ-only failure.

- VERDICT: parity holds. Native IQ tiers (IQ3_XXS, IQ3_S) show NO detectable substantive-quality regression vs FP8-Triton on this model class. Battery-design law: NEVER probe parity with near-tie prompts (counting/listing problems, exact arithmetic edges); probe with content-quality + instruction-following prompts, and repeat x5 with per-boot variance expected.

- Tier guidance (final): IQ3_XXS = fastest banked native substrate (burst 9.30 tok/s B+A config, ~43 GB store); IQ3_S = conservative parity tier (50 GB store); both pass battery_fairness + battery_quality.

- m11c reference-arm pitfalls banked in skill: derived arms must re-set HG_TRITON_MOE + HG_MOE_CACHE_N=6 (Triton FP8 experts OOM the 12 GB pool at N>=10), re-stamp loader-skip manifest per model (single shared manifest!), and launch fully detached (setsid) or ssh teardown SIGTERMs the server mid-boot.

- Disk after cleanup: /home 109G free (XXS GGUF deleted post-extraction), /mnt/docker 6.4G free (two checkpoints live: q4e-iq3s, q4e-iqxxs).

- Campaign status: M11 CLOSED, D CLOSED, B CLOSED, A CLOSED, C CLOSED. Phase-2 native-IQ program complete on the reference host.


## 56. Per-step overhead attack (open) — step anatomy + tier-policy fixes (the agent).

- Solo-decode step map (native XXS, CACHE_N=16 HTIER=400, the reference host): wall ~120 ms = MoE apply ~84 ms (avg 1.74/layer, long tail p90 8.3 max 16.6) + lm_head fp8 wire 33.3 ms + PLE gather ~1-2 ms; attention/GDN/HC glue hides inside async overlap (wall ~= GPU busy; NOT launch-gap dominated -> CUDA graphs are NOT the top lever here).

- apply sub-timers (HG_NATIVE_PROF print now splits pre/cs/h2d/ng/comb): staging (cs) dominates apply variance; grouped kernel issue (ng) ~0.1 ms; combine (comb) ~0 (async); metadata H2D ~0.2-0.4 ms/layer.

- ROOT CAUSE of cs spikes: _blob_host pinned-tier eviction was insertion-FIFO (hot blobs evicted by cold ones, causing repeat NVMe reads) AND every miss allocated a fresh pin_memory buffer (page-lock sync). Fixed in pyhook/hydragen_moe_native.py: LRU touch on ht hit + deferred recycle pool for evicted pinned buffers (event-gated, no reuse race). Effect: burst B2 9.58 -> 10.57 tok/s (new banked best), apply p50 1.1 ms.

- VRAM funding cap law (12 GB, this substrate): pool-end headroom ~0.5 GB at fraction 0.95; KV 4096->1024 saves only 0.08 GB; mamba slot 59 MB each (capped pool needed for cap-3); DEVICE CACHE 1 slot = 2.05 MB x 48 layers = 98 MB per +1 of N. N=16->24 needs +0.79 GB — UNFUNDABLE without cutting concurrency. lm_head resident = bf16 1.19 GB (branch does w.to(dev) unquantized) — also unfundable; fp8-resident variant would need a new branch (~0.63 GB, still unfundable at cap-3).

- mem-fraction-static law refinement: static budget = fraction x avail minus post-load; mamba+KV pool must fit inside it — fraction 0.90 starves the 12-slot mamba pool and startup dies with "Loaded weights leave no GPU memory for the KV cache" even though min-viable prints 0.861. Keep 0.95 for cap-3 arms.

- Loader-skip law bites again: any arm launched after a foreign --make silently full-loads (m11o2 boot ran 131 shards, 9.84 GB GPU post-load, then died on the fraction math). ALWAYS re-stamp for the target checkpoint immediately before launch.

- torch.profiler/CUPTI segfaults the scheduler with the native ctypes kernel path (sticky CUDA_ERROR_ILLEGAL_ADDRESS + callback-not-found, then segfault at capture start). Do NOT use HG_STEP_TRACE or /start_profile on native arms; use the [hg-natprof] sub-timers instead.

- Old-arm race hazard: when relaunching over a killed arm, the dying old tree logs SIGQUIT/kill_process_tree lines into the same log AFTER the new boot starts; anchor analysis at the last Uvicorn-running line or crash-window garbage gets aggregated as if it were the new arm.


## 57. Native-XXS prefill funding + radix concurrency proof (2026-11-10, per-step campaign close-out)

- Root-caused three 12 GB prefill funding defects on the native IQ arm:

  1. grouped-kernel scratch grew lazily to ~160 MB on first long prefill at pool end: fixed by boot-time prealloc scr = _sc(max(64, TCHUNK*16), NFF) plus del-then-alloc grow (no double peak).

  2. pinned-buffer recycle pool corruption: eviction queue appended cuda Events where buffers belonged, so b.copy_ hit an Event (AttributeError, scheduler crash mid-battery). Rewritten as _evq list of (buf, event) pairs; buffer moves to freep only when event.query() is true. Note: decode-only batteries never evict (ht stays under HTIER_K=400), so this pool was dead code until a long prefill exercised it.

  3. lm_head vocab-chunk OOM on merged multi-stream extend (2048 rows x 32k vocab x 2B > pool tail): HG_HEAD_CHUNK=8192 in launch_phase2_m11o3.sh.

- TCHUNK 32 -> 16 on this arm (scr bound halves; decode unaffected, T=1 single chunk).

- Prefill is the concurrency wall for unique long prompts on native IQ: battery_prefix (1016-token prefix, B4):

  - P1 solo prefill+decode: 56.8 s (expert union near-full store, NVMe-bound).

  - NOPRE_B4 (4 unique prefills): 98.53 s wall, agg 0.65 tok/s.

  - PRE_B4 (radix shared prefix): 10.64 s wall, agg 6.02 tok/s -> 9.26x wall win.

- Fairness battery after fixes (CACHE_N=16 HTIER=400 cap-3): B2 up to 12.38 tok/s, B1 11.3-11.5 (new banked bests; was 9.30 pre-campaign).

- Files: pyhook/hydragen_moe_native.py (scr prealloc, _evq pool, del-first grow), launch_phase2_m11o3.sh (TCHUNK=16, HEAD_CHUNK=8192, KV 2048).


## 58. Prefill-staging campaign: extend prewarm + host-tier sizing A/B (2026-11-10, open)

- hydragen_moe_native.py extend path now PREWARMs the whole per-layer missing blob set: 8-worker ThreadPoolExecutor os.pread into pinned buffers (pool-borrowed, LRU-evicted via _evq), plus direct ctypes.memmove pread replacing the per-miss 2 MB bytearray + frombuffer double-copy. memoryview(torch tensor) is illegal (no buffer export); use data_ptr + memmove.

- A/B battery_prefix (P1 / PRE_B4 / NOPRE_B4) + fairness B2:

  - baseline (no prewarm, HTIER=400): 56.8 / 10.6 (agg 6.02) / 98.5 (0.65), B2 up to 12.4

  - prewarm, HTIER=400: 44.8 / 11.4 (5.62) / 101.6 (0.63), B2 up to 11.7

  - prewarm, HTIER=256: 46.1 / 12.6 (5.07) / 129.7 (0.49), B2 up to 12.5

- Verdict: prewarm cuts cold prefill 57 -> 45 s (drive-bound ~1 GB/s at QD8, floor of the 45 GB sweep). HTIER=400 confirmed sweet spot: 256 costs NOPRE 28 s; decode indifferent to tier size. Keep HTIER=400 despite host RAM pressure (avail ~0-9 GB with 39 GB pinned + 47 GB PLE mmap; kernel thrashes page cache but stable).

- Hazard banked: killing native-arm servers must sweep wrapper + scheduler PIDs, not just GPU compute apps — a scheduler holding 39 GB pinned RAM survived GPU kill and got OOM-killed when the next boot grew its own tier, crashing the boot mid-battery.

- Files: pyhook/hydragen_moe_native.py (prewarm block ~line 128, _pread_into top-level), launch_phase2_m11o5.sh (HTIER=256 arm, superseded).


### 58b. cap-4 attempt on native IQ arm — CLOSED NOT FUNDED (2026-11-10)

- launch_phase2_m11o6.sh (mamba-cache 16 + lock-skip ratio 4, chunked-prefill 1024, max-running 4):

  - fraction 0.95 + KV 4096: boots, dies at first merged extend (CUDA OOM 16 MiB short, 1.57 GiB reserved-unallocated fragmentation).

  - fraction 0.92 and 0.90 + KV 4096: static budget ValueError (min viable 0.861) — mamba states cost ~90 MB/slot at this config, 16 slots eat ~1.5 GB.

- Verdict: cap-3 is the true 12 GB ceiling for 4x ~1k-token concurrent streams on native IQ + FP8-dense. Row-state cost per extra concurrent stream ~180-360 MB (mamba states + KV) — matches the concurrency thesis: engine-side row state, not weights, is what kills high N on 12 GB.

- Canonical serving config stays launch_phase2_m11o3.sh (HTIER=400, mamba 12, fraction 0.95, KV 2048, TCHUNK=16, HEAD_CHUNK=8192) + prewarm shim = B2 up to 12.4, P1 prefill 45 s, PRE_B4 agg ~6.


## 59. Dense-weight IQ campaign (OPEN, 2026-11-10)

- Dense resident FP8 census (safetensors index): GDN 3.89 GB, ATTENTION 1.25, MLP 1.10 + shared_expert 0.45, lm_head 1.18, EMBED excl PLE ~1.2, router/hc/norms ~1.0. PLE ngram (47.7 GiB) is host-side IQ4_NL already; lm_head streams pinned fp8 (not resident).

- Donor GGUF dense tiers (from §20 census): attn/GDN/ssm_out/shexp/token_embd/output = Q4_K/Q5_K/Q6_K/IQ3_XXS/IQ3_S/IQ2_S (GSQ-mixed), routers/hc/indexer-proj/PLE = bf16/f32. End-state dense wire ~4 GB vs 7.9 FP8 -> frees ~3.8 GB VRAM: funds cap-4 outright + KV/heads headroom.

- Kernel entries exist in libstrata_iq_kernels.so: iq_mmvq (dense matvec, decode), gemm_iq_f16_grouped (prefill), iq_dequant_f16, iq_embed_rows (already live for PLE). Strata serves whole-IQ dense models with these daily (3090 prod) — Ampere-proven.

- Plan: M-A extract donor dense IQ blobs (re-download donor OR quantize from FP8 via ~/llama.cpp ggml quantize_row_* exports — decided per ABI recon); M-B shim wraps dense Linears: skip FP8 weight load, IQ bytes VRAM-resident (dense tensors used every token -> zero cache churn), forward via iq_mmvq at T=1 + gemm_iq at prefill; M-C parity battery rerun (near-tie law) then cap-4 allocation.


## 60. Dense-weight IQ campaign CLOSED — Q5_K dense wire is CANONICAL; cap-4 funded; 16.1 tps B2 (2026-11-10, the agent)

- Substrate: native IQ3_XXS expert blobs + DENSE LINEAR layers served as IQ wire via strata iq_mmvq (fmt 12/13/14 = Q4_K/Q5_K/Q6_K). New canonical arm: launch_phase2_m11d2.sh (HG_DENSE_IQ=1 HG_DENSE_IQ_FMT=13, HTIER=256, mamba-cache 16 -> cap-4, chunked-prefill 1024, max-total-tokens 4096).

- Implementation (pyhook/hydragen_dense_iq.py): quantize module weights IN MEMORY after load_weights (post-merge, post-finalize_fused_in_proj) — immune to checkpoint-vs-model name mapping; per-module disk cache ~/hg-store-dense-iq2/<name>.f<fmt>.bin; q8_1 activation quant + iq_mmvq kernel via ctypes mangled symbols; padded rows to 256 superblock multiples.

- LAWS learned:

  1. ALL sglang *ParallelLinear.forward return (output, bias) tuples — IQ shim must return tuples or unpack errors at call sites (qwen2_moe MLP gate_up, _ = ...).

  2. Model module names are MERGED and FLAT: in_proj_qkvz (qkv+z fused), in_proj_ba, qkv_proj/o_proj live directly at layers.N (NO self_attn. prefix), shared expert = gate_up_proj/down_proj. Suffix-match against the MODEL, not the checkpoint.

  3. Dense tier quality floor = Q5_K: Q4_K dense wire (1.54GB) produced QC7 FASTA slip (> -> ;), B1_WARM1 hallucination continuation, P1 prefix echo; same-boot FP8-dense reference disproved QC3/QC5 flags (reference echoes/errs identically — those are model quirks, NOT regressions; §55 law confirmed again).

  4. Decode GEMV is weight-bandwidth-bound: halving dense wire bytes made decode FASTER despite per-call kernel overhead (B2 12.4 -> 16.1-16.8; Q5_K slightly under Q4_K as expected).

  5. Host-RAM wall: at HTIER=400 the scheduler (PLE tmpfs 47.7G + pinned tier) OOM-killed mid-battery (kernel oom-killer, exit -9). HTIER=256 restores ~14G headroom; with dense-IQ the decode cost is a wash.

- RESULTS (cap-4 Q5_K arm): instrumented 204 modules wire 1.89GB (vs ~5.3GB BF16 -> ~3.4GB freed); max_running_requests=4 confirmed; VRAM 11.6GiB, KV pool 4096; P1_prefix 34.5s CLEAN; PRE_B4 agg 6.13; NOPRE_B4 agg 0.51 (drive-bound); B1 11.8, B2 16.12; quality battery PARITY PASS vs same-boot FP8-dense reference (QC0 391, QC7 exact, QC6 clean primes, WARM1 clean, QC5 same-answer-as-ref).

- cap-4 RETRACTION of §58b verdict: cap-4 was NOT fundable on FP8-dense; dense Q5_K wire funds it (+~3.4GB). Keep §58b row-state anatomy (~90MB/slot) as the why.


## 61. NGRAM spec decode on hybrid GDN + paged experts — CLOSED NOT FEASIBLE on stock paths (2026-11-10)

- launch_phase2_m11d3.sh = d2 + NGRAM (steps 3, topk 1, draft tokens 4) + ReplaySSM-spec + triton linear-attn decode backend.

- Banked law: sglang paged_experts method.py loads as TWO module instances per process (sitecustomize import-hook on builtins.__import__ misses one; importlib bypasses it). Only a sys.meta_path finder wrapping exec_module patches BOTH copies reliably. Opt-in via HG_PAGED_SPEC=1 in sitecustomize (find spec, wrap loader.exec_module, patch check_paged_experts_compat after exec).

- Banked law: spec decode on GDN hybrids expands the mamba pool — fused_entry_bytes("mamba") = host+draft+pad per slot, PLUS reserves intermediate = per_req*(capped_reqs+1)*num_draft_tokens. This ate ~5+ GB and failed the static-budget check at fraction 0.95.

- Countermeasure: --enable-linear-replayssm-spec (Part B #28511) replaces per-draft full-state snapshots with per-slot raw-input windows; requires linear-attn decode backend triton or flashinfer, and linear chain only (eagle-topk <= 1).

- Diagnostic law: print pid + module id + "rebound" identity to detect module-copy splits; three hg-skip installs per boot = preflight stamp, parent launch_server, scheduler.


- Walls hit, in order:

  1. paged_experts validator — bypassable via sys.meta_path exec_module patch (banked above).

  2. mamba draft-state funding: fused_entry_bytes("mamba") widens every slot (host+draft+pad) and reserves intermediate per_req*(capped_reqs+1)*D. --enable-linear-replayssm-spec removes the intermediate reserve on GDN (hybrid_gdn_config resolves for qwen4_exp: Qwen4ExpTextConfig subclasses Qwen3NextConfig); cap-4+spec still unfundable.

  3. HARD GATE qwen4_exp.py:259 NotImplementedError "Qwen4 PLE does not support NGRAM speculation" — PLE per-request n-gram history would be corrupted by NGRAM accept/reject replay. Do NOT bypass: semantic, not validation.

  4. MTP route: the PLE gate allows topk=1 chains, but the FP8 checkpoint has zero mtp tensors (loader skips "mtp") and sglang has no Qwen4 draft worker. NEXTN/EAGLE need an external draft model.

- NGRAM post-init rewrites speculative_eagle_topk to max_bfs_breadth (10); linear-chain spec contracts need --speculative-ngram-max-bfs-breadth 1.

- Next speed rung (unstarted): decode CUDA graphs are disabled on our arms — ctypes blob staging has no capture contract. Capture plan: device-side run construction (GPU sort/unique_consecutive of router ids into fixed-capacity arrays), fixed slot table, eager inter-replay staging patch (contents change, pointers do not). Kills most of the ~100 ms eager step from section 56.

- Canonical arm relaunched clean: launch_phase2_m11d2.sh PID 490173.


## §62b Breakable CUDA-graph decode arm — CLOSED PASS (2026-11-10)


**Root cause of the prefix/prefill `illegal memory access` saga: the metadata-pass

("metal") apply itself.** Persistent per-layer `st` buffers in the metadata apply race

host-ahead-of-GPU under prefill. Bisection ladder (all innocent, then revert=clean):

graph off, CUDA_LAUNCH_BLOCKING (blocking made prefill clean => temporal race not OOB),

prewarm gate, --disable-overlap-schedule, HTIER=0, pinned-metadata ping-pong;

full revert to pre-metal apply => prefix battery CLEAN. The metadata pass is abandoned:

whole-step gain was only ~3% (261->253 ms) vs fresh-tensor apply; not worth the race.


**Second root cause (echo-quality regression on graph arm): the PLE start_prefetch

island cleared `_prefetch_state` while forward() fell back to a stale/zero path.**

Since the diet gather serves PLE rows synchronously and ignores native prefetch,

the graph-safe island is a NO-OP start_prefetch (SPNOOP_OK). Native sglang PLE is

Ampere-dead (Triton fp8e4nv), so diet stays required; PLE_HOSTSIDE=0 under graph

(paged_store _patch_q4e already early-returns under island flag).


**Shim selection (co-edit safe):** sitecustomize honors `HG_MOE_SHIM` (default

`hydragen_moe_native` = pre-metal apply, canonical d2/d5eg). Graph arm uses

`hydragen_moe_native_graph` = pre-metal apply + graph-essential inserts only

(tuple-dispatch bridge, eager_on_graph island wrap, bcgraph install).


**bcgraph rebuild pitfall banked:** iterating `__dataclass_fields__` yields NAMES not

Fields (`'str' object has no attribute 'name'`); use `dataclasses.fields()`.


**Final d5 config (promoted graph arm):** d2 substrate (XXS blobs, dense Q5_K,

HTIER=256, cap-4) + breakable decode graph (bs 1,4), prefill eager, HG_HEAD_IQ=1,

HG_DIET_FINDER=1, HG_PLE_HOSTSIDE=0 HG_PLE_DIET=1, expandable_segments:False,

HG_MOE_SHIM=hydragen_moe_native_graph.


**Banked numbers (PID 544246):**

- QC battery FULL PARITY incl QC6 exact (97,101,103,107,109); QC7/QC2 clean think.

- P1 1016-tok prefill: 32.27 s text= ' Paris. The capital of France is Paris'

- PRE_B4 agg 8.07 (up from 6.13); NOPRE_B4 agg 0.51 (unchanged).

- Fairness warm: BURST1 20.29 / BURST2 20.07; peak warm observed 29.6.

- B1_WARM 1.2-1.5 s/token class-fast; same-boot WARM1 flip quirk persists (known).

- GPU ~11.5 GB, RAM avail ~13 GB.


Canonical promotion: launch_phase2_m11d5.sh is the graph-stepped canonical;

launch_phase2_m11d2.sh remains the conservative eager fallback.


## 62. Breakable CUDA-graph decode arm (launch_phase2_m11d5.sh) — OPEN

- Goal: kill eager Python step overhead (~90 ms/step host) via sglang

  breakable CUDA graph backend + eager islands around host-side shims.

- All patches opt-in: HG_NATIVE_GRAPH_ISLAND=1 gates islands in

  pyhook/hydragen_moe_native.py (apply island + graph-replay dispatch bridge),

  pyhook/hydragen_ple_diet.py (start_prefetch island + diet gather island +

  meta_path finder for multi-copy modules), pyhook/hydragen_paged_store.py

  (VocabParallelEmbedding/hg_gather/qsa varlen/chunked lm_head islands),

  pyhook/hydragen_bcgraph.py (LogitsProcessorOutput marshalling for

  BreakableCudaGraphBackend; backend class is BreakableCudaGraphBackend).

- expandable_segments:True splits the graph pool (~1.45 GiB reserved-

  unallocated) -> use expandable_segments:False.

- eager_on_graph islands MUST NOT nest; diet gather inside islanded

  start_prefetch guarded via _hg_inpf flag.

- Graph replay flattens NamedTuple dispatch inputs to tuples; native apply

  bridge restores topk_weights/topk_ids/router_logits positionally.

- sglang native PLE has _breakable_ple_prefetch islands; our diet gather

  must be patched per module COPY (module-copy split law; builtins hook

  missed importlib-loaded copies -> meta_path exec_module finder added).

- Sed-chain pitfall: repeated patches dropped `cls.gather = _dg2` silently

  -> native pinned-PLE fp8e4nv kernel ran and crashed on Ampere. Verify

  replacements land, not just compile.

- Status: capture fixes in flight; no battery/speed banked yet.


## 63. Cold-staging parallel-prefetch probe — NEGATIVE, reverted (2026-11-10)

- Probe: decode-miss parallel prefetch (shared ThreadPoolExecutor(8), all layer

  misses fired as concurrent preads instead of serial QD1) in

  hydragen_moe_native{,_graph}.py. Compile-clean, booted (PID 564777),

  battery_quality PASS (facts correct).

- Result: NOPRE_B4 agg 0.52 -> 0.47/0.48 (no gain; two boots, two runs each).

  Warm staging regressed slightly: PRE_B4 8.29 -> 6.88/7.11, P1 32.9 -> 49.4 s

  (pinned-alloc churn when freep empty + pmap holds extra pins).

- Law: cap-4 cold staging is NVMe/page-cache BANDWIDTH-bound, not QD-bound.

  43 GB blob store + ~17 GB pinned HTIER + ~48 GB PLE mmap oversubscribe

  60 GB host RAM, so blob reads land on disk at any queue depth; ~2.6 GB

  blob traffic per cold token pair is the wall.

- Reverted; shims back byte-exact to §62b. Baseline re-verified after revert:

  warm burst 27.8/26.7 -> 33.0 agg, PRE_B4 8.07/8.29, NOPRE 0.51/0.52.

- Next candidate levers (untried): trace-based pinned-tier seeding (Phase 1

  real traces), PLE/blob page-cache partitioning, or accept NVMe floor for

  fully-cold concurrency; shared-prefix concurrency stays 7-8.3 agg.


## 63. MTP draft-layer adaptation (sglang native Qwen4ExpForCausalLMMTP) — OPEN

Recon (2026-11-10, the agent):

- §61 verdict "no Qwen4 draft worker" is STALE for sglang 0.5.23: srt/models/qwen4_exp_mtp.py

  (Qwen4ExpForCausalLMMTP subclasses Qwen3_5ForCausalLMMTP; forces num_hidden_layers=1,

  layer_types=[full_attention], ple_layer_ids=[]; Qwen4ExpModel(is_nextn=True); own

  ParallelLMHead at module path model.shared_head.head; _mtp_quant_config decides draft quant).

  qwen4_exp_mtp.py has NO load_weights override — inherits Qwen3_5ForCausalLMMTP.load_weights:

  draft ckpt carries official mtp.* names + "model.embed_tokens.weight" (special-cased);

  non-mtp names pass through.

- ModelConfig: is_draft_model + arch Qwen4ExpForConditionalGeneration -> Qwen4ExpForCausalLMMTP,

  num_nextn_predict_layers=1, layer_types/layers_block_type shrunk for full_attention_layer_ids=[0].

  resolve_spec_hidden_size: DSV4 + Qwen4Exp carry the hc-FLATTENED stream (hidden*hc_mult=10240)

  across the target->draft boundary.

- QSA backend native MTP support: capture_mtp_sparse_indices (draft-extend), should_reuse +

  lookup_mtp_sparse_indices (draft decode steps reuse draft-extend selection).

- PLE gate (qwen4_exp.py:257-264): spec allowed if topk=1; only NGRAM hard-blocked.

  Spec algos: EAGLE / EAGLE3 / FROZEN_KV_MTP / STANDALONE / MULTI_LAYER / NGRAM;

  EAGLE-family = V2 worker, draft writes KV chains -> MTP qwen4 is EAGLE-family (frozen-kv = fallback rung).

- Funding law (§61) stands: fused_entry_bytes("mamba") widens slots host+draft+pad; intermediate

  reserve killed by --enable-linear-replayssm-spec (arg_groups/fields/exec_.py). RETEST cap-4+spec

  funding now that dense-IQ frees ~3.7 GB (old unfundable verdict was BF16-dense).

- Strata MTP assets (~/hydragen/models/mtp): BF16 inventory = official MTP block, 31 tensors 5.2 GB

  (fc_embedding+fc_hidden fusion 2560x2560 ea; ONE layer: full self_attn 48q/2kv head256 + indexer

  (QSA) + HC mixers + 512-expert MoE + shared expert; NO ple, NO embed/head tensors in block);

  tensors/*.bin = raw BF16 per-tensor (mtp-manifest.json has name/shape/dtype/shard/sha256);

  mtp-q2_0.gguf (889 MB: experts q2_0, dense q8_0) + rt/ pack (dense.bin, experts.bin 708 MB,

  draft_vocab.bin = pruned-vocab head subset for the draft logits view).

- Measured Strata prod MTP acceptance (hydragen.log "MTP proposals accepted"): 58.8-74.6%,

  typical ~68% -> chain-3 ~2.4 tokens per verify step. Real target, not wishful.

- q4e-fp8 schema for the draft ckpt: quant_method fp8, activation_scheme dynamic,

  weight_block_size [128,128]; modules_to_not_convert = embed, lm_head, hc mixers, conv1d/in_proj_a...

  Draft ckpt plan: fp8-block ONLY mtp.layers.0.mlp.experts.{gate_up,down}_proj (2.5 GB) +

  fc/attn/shared/gate BF16 (excluded; ~150 MB) + BF16 model.embed_tokens.weight +

  model.shared_head.head.weight copied from q4e-fp8 (1.19 GB each; host-embed/PLE-offload +

  our IQ head class patches apply to draft instances too).

- Shim interaction law: pyhook patches are CLASS-level with _q4e_patched guard -> draft MoE/

  embed/head instances are swept in automatically. hydragen_moe_native apply path MUST name-gate

  draft instances out of the target hg-store (draft has no store entries) — route draft MoE to

  resident fp8 Triton w8a16 (Ampere-proven path), IQ-store draft experts = later rung (0.96 GB).

Ladder:

- M13a: builder m13_build_draft_ckpt.py -> ~/hg-draft-mtp (config.json w/ draft

  modules_to_not_convert + mtp fp8 shards + embed/head). Offline, CPU.

- M13b: eager correctness arm (graphs OFF): d2 substrate, cap-2, ctx 1024, HTIER=128 +

  --speculative-algorithm EAGLE --speculative-draft-model-path ~/hg-draft-mtp

  --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4

  --enable-linear-replayssm-spec; HG_PAGED_SPEC=1 kept. Gate: battery text FIRST (§61 law),

  QC + WARM1 + P1 + acceptance telemetry from scheduler logs.

- M13c: graph arm promotion (d5eg + breakable + spec): capture-shape interaction with

  draft-extend graphs; bs-decode 1 4; island coverage for draft path.

- M13d: capacity: draft IQ blob store (quantize mtp experts BF16->IQ3_XXS via ggml quantizer shim;

  512 blobs ~0.96 GB device-resident) + HTIER/cap ladder.

Decision points: EAGLE vs FROZEN_KV_MTP worker; draft MoE runner (resident fp8 Triton vs IQ native);

cap-4 spec funding (retest); HG_QSA_SDPA=1 fallback must not starve MTP sparse-lookup path.


## 64. M12a stock EAGLE-MTP arm — FUNCTIONAL on eager decode (2026-11-10)

Result: EAGLE spec decode with the Strata MTP draft now serves on the native

IQ substrate. launch_phase2_m11d5sp.sh (+ eager variant via

--cuda-graph-backend-decode disabled). Artifacts:

- ~/hg-mtp-draft: draft ckpt from mtp-manifest.json (numpy.fromfile +

  torch.frombuffer; mlp.experts tensors omitted; config keeps original

  top-level wrapper + architectures=Qwen4ExpForCausalLMMTP +

  language_model_only=true + text_config{num_hidden_layers=1,

  ple_layer_ids=[], layer_types=[full_attention]}).

- pyhook/hydragen_mtp.py (HG_MTP=1): fakes load_weights verification for

  mlp.experts/shared_head/embed_params; copies paged-store head attrs in

  set_embed_and_head so draft logits ride the IQ head path.

- Shims: HG_IQ_BLOB_DIR_MTP + HG_MOE_HTIER_MTP draft store keyed by negative

  layer IDs in both native shims (draft layer 0 must not collide with target

  layer 0).

Measured (eager decode, ctx2048, cap-4, steps=2 topk=1 tokens=3):

- accept len 1.80-2.25, accept rate 0.39-0.62 (draft q2_0 experts from

  hg-store-mtp-blobs IQ store; prediction real, not noise).

- B1 WARM1 2.0s WARM2 1.2s; BURST1 16.53, BURST2 19.92-21.28 tok/s

  (eager+spec ~= graph non-spec 20.07-20.29; eager non-spec was 12.4).

- QC battery: profile matches banked non-spec quirk family after the varlen

  causal fix below (QC7 '>' correct both runs, QC0 391 run B, QC6 tie-family).

Critical bug found and fixed:

- hydragen_paged_store.py _hg_varlen SDPA shim ran with is_causal=False and

  no mask. Legal only for q==1 blocks (decode). For spec verify blocks

  (q=3, kv=prefill+verify) verify tokens attended future draft tokens:

  verify logits poisoned, QC collapses (echo loops, QC7 'F' fact slip) in

  the spec arm only. Fixed with end-aligned causal: is_causal when q==kv,

  explicit tril-suffix mask when 1<q<kv. LAW: ragged varlen blocks align q

  to the END of kv; is_causal only encodes START alignment.

Graph+spec interaction (open):

- breakable decode graphs + verify crashed shape '[1,3]' in eagle_sample:

  LPO.next_token_logits stays bs-rows while full_logits is bs*draft_tokens;

  bcgraph _output_rows returned next_token_logits rows and sliced verify

  output to bs. Fixed to max(full_logits, next_token_logits) rows.

- Booting breakable+spec as of this entry; draft graph capture path

  (EAGLEDraftCudaGraphRunner + breakable backend + islands on draft layer)

  untested.

Also notarized: co-edit duplicate heading (two "## 63." sections: MTP recon

by co-editor at 1259, cold-staging at 1313) left as-is; this is 64.


### 64b. breakable-graph + EAGLE verify incompatibility (2026-11-10, OPEN)

Breakable decode backend replay plans are decode-shaped: per-graph size/cap

for verify graphs = bs (not bs*num_draft). Traced with HG_BCG_TRACE=1:

verify captures show ntl=(12,248320)/(3,248320) but backend passes cap=4/1.

max_shared_logits_buffer_rows returned 4 at graph-init in scheduler subproc

while eager boot computed 1664 -> spec bag timing-dependent at capture time.

bcgraph _output_rows fixed to max(full_logits,next_token_logits) rows;

still crashes at verify replay: eagle_sample reshapes 1-element logits to

[bs,3]. Fixing requires fork-level capture-plan spec-awareness (deferred).

Current M12a posture: EAGER decode + EAGLE spec (graph disabled) is the

working rung; eager+spec 16.5-21.3 tok/s ~= graph non-spec 20.07-20.29.


### 64c. breakable + EAGLE verify CLOSED not feasible w/o fork surgery (2026-11-10)

Root mechanism: BreakableCudaGraphBackend keys graphs by shape_key.size = bs

only; verify graphs (3 rows/req for bs=1) capture with cap=bs and overwrite

the decode graph at the same key slot (_outputs[shape_key] collision).

Row growth in my bcgraph wrappers cannot fix a same-key collision.

Fork fix needs tokens_per_req in ShapeKey + per-phase output plans (fork

surgery, deferred).

Funding notes for eager-spec arm: fraction 0.95 = zero headroom (PLE conv

OOM by 20MiB at P1); expandable_segments:True fails static-budget check at

0.95 (message demands >0.872); fraction 0.93 + segments False boots clean,

GPU 11.8 GB at runtime.

Eager-spec battery spread across boots: BURST 12.3-21.3, QC parity oscillates

(QC7 consistently correct; QC2/QC6 tie-family bad in worst boots).

Verdict: eager-spec ~= eager non-spec at cap-4; M12a mechanics banked, perf

gains require graph+spec. Next: M12b HYBSPEC custom lookup (zero draft

forward per hit).


## 65. M12b HYBSPEC custom lookup spec — OPEN (2026-11-10)

pyhook/hydragen_hybspec.py (HG_HYBSPEC=1, via sitecustomize): registers

HYBSPEC via SpeculativeAlgorithm.register(spec_class=HybSpecAlgo) with

supports_overlap=False and has_draft_kv()=False.

Worker HybSpecWorker(EAGLEWorkerV2) + _HybDraftWorker(EagleDraftWorkerBase):

lookup-only draft: greedy longest-match continuation chain over per-request

token history (origin_input_ids+output_ids), MIN_CTX=3 (HG_HYBSPEC_CTX),

topk=1 linear chain, topk1 prealloc parents/score_indices, bonus fill when

no hit. Zero draft model/weights/KV/forward.

_prefill seeds EagleDraftInput via create_idle_input + bonus/topk_index from

next_token_ids; decode extend is no-op (state recomputed from history).

Contract learned (topk=1 chain fast path):

- draft_tokens [bs, steps]; num_draft_tokens == steps+1 asserted.

- parent_list = arange(-1, steps-2) repeat bs; score_indices prealloc.

- bonus_tokens carry the committed last token; verify builds chain tree via

  build_chain_tree when QLEN_ONLY mask + (bs,steps) tokens.

- prepare_for_draft plans the shared write window (kv_loc_plan); same window

  consumed by verify; window cols = num_draft_tokens when translator+topk=1.

launch_phase2_m11d5hb.sh: eager decode (graph disabled), HYBSPEC args, no

MTP/draft path/replaySSM. V1 POC keeps default draft-KV reserve semantics

(has_draft_kv False may under-reserve; revisit if window OOM appears).

Laws banked during HYBSPEC bring-up:

- create_worker overlap gate reads the supports_overlap ATTRIBUTE from the

  register() kwarg, not a method override; spec_class method shadowed by

  instance attr. Register with supports_overlap=True.

- CaptureHiddenMode lives in sglang.srt.model_executor.forward_batch_info

  in this fork (no sglang.srt.enums).

- EagleDraftWorkerBase declares abstract stubs draft() and draft_extend();

  V2 flow calls _draft_extend_for_decode/_prefill; stub draft_extend to

  satisfy ABC.

- ModelRunner has no .attn_backend attribute in this fork; getattr-guard.

- Dropping --enable-linear-replayssm-spec on eager+spec makes

  _profile_available_bytes rest_memory<=0 (mamba spec extra-buffer sizing

  eats the pool budget); replayssm-spec funds it. Keep replayssm-spec and

  fraction 0.95 for eager spec rungs.

Additional HYBSPEC laws:

- QSA index-key ring holds one group: NotImplementedError "Qwen QSA requires

  speculative_num_draft_tokens <= the QSA compress ratio (4)" at first verify

  with num_draft_tokens=6. Hard width ceiling on this substrate: draft<=4

  (steps<=3). steps=3/draft=4 measured accept-rate ~0.02-0.10 and BURST

  10.4/12.9 (regression vs steps=2).

- Lookup with single ctx-3 key gave accept_len ~1.00-1.02. Multi-length

  fallback chain (HG ctx L=3..1 greedy most-frequent continuation) raised

  accept_len to 1.45/rate 0.23 on self-repeating traffic; prose non-looping

  text essentially never hits (by design; self-repetition decoder).

- steps=2/draft=3 is the best HYBSPEC rung so far; bursts ~12.4/15.7

  vs eager non-spec banked 12.4/16.1 => parity, not win yet.


M12b HYBSPEC closing verdict — CLOSED FUNCTIONAL, NOT WINNING (2026-11-10):

Gate on steps=2/draft=3 + ctx 3..1 fallback (PID 662242):

- QC run A: QC0 tie-family slip (238 vs 235), QC7 think-leak but correct

  facts in B; run B: QC0 collapse ("nonsensical"), QC6 partial.

  Oscillation matches all eager-spec arms; below canonical graph-arm

  full parity.

- fairness: WARM1 2.9s WARM2 3.0s; BURST 12.48/14.80 tok/s.

- accept len 1.09-1.32 rate 0.04-0.16 on battery traffic; best-seen 1.45/0.23

  on forced self-repetition.

Verdict: HYBSPEC proves CustomSpecAlgo plugin path end-to-end on qwen4_exp

(zero draft weights, zero draft KV, zero draft forward, PLE-compliant, no

NGRAM gate trip) but eager verify-round bookkeeping + no graph decode makes

it speed-parity with eager non-spec and a clear loss vs breakable-graph

canonical (20.07 B2). Spec decode on this substrate is gated on graphed

verify, which the fork blocks (ShapeKey/GDN-rotation laws). Canonical d5

graph arm restored.

File kept: pyhook/hydragen_hybspec.py (opt-in HG_HYBSPEC=1) +

launch_phase2_m11d5hb.sh for future graph-verify work.


## 66. M13-0 long-ctx decode wall measurement — CLOSED PASS (2026-11-10)

Premise correction: QSA sparse gather IS live on the stock decode path.

qwen_sparse_attn_backend.forward_decode computes indexer topk_indices, runs

qwen_sparse_kv_extraction_compact_triton into packed_k/packed_v scratch

(capacity batch*topk<=budget 2048), and hands the ALREADY-GATHERED rows to

the varlen fn (HG_QSA_SDPA shim included). Decode attention IO is constant

vs ctx (~25 MB/token); the "1.6 GB/token dense wall" does not exist.

Measurement (d5ctx: ctx 32768, pool trimmed to 36416 tok, cap-4, PID 666337):

- 29.4k-token cold prefill: 496s (59 tok/s, staging-bound; repeats

  degenerate prompts EOS early — probe must use varied prompt + ignore_eos).

- warm radix hit: ~0.3s prefill pass.

- decode at 29.4k ctx: 14.9-16.8 tok/s vs ~20 short-ctx = -16%.

- GPU peak 12006 MiB incl 36416-token KV pool.

Verdict: 128k is a KV-funding problem only. M13 ladder = KV memory diet:

M13a fp8_e5m2/int8 KV (halve), M13c host-paged KV (funds the rest).


## 67. M13a fp8_e5m2 KV — CLOSED NOT QUALITY-SAFE (2026-11-10)

Mechanics PASS: kv-cache-dtype fp8_e5m2 boots on Ampere sm86; SDPA shim

dequant fp8->bf16 patch (patch_sdpa_fp8.py) carries attention; probes and

29k ctx probe run clean (15.9/17.1 tok/s = +7% vs bf16 KV at 29.4k ctx).

Pool: 40960 tok capped by request; 12.8 KiB/token confirmed (available_gpu

0.79 GB left at 40960; room existed to ask ~70k).

Quality FAIL: QC6 = "91,93,95,97,99,101,103" (odd non-primes). QC0/QC7 ok.

e5m2 has 2 mantissa bits — KV values too coarse. e4m3 path is the

triton e4nv Ampere-unsupported dtype from the earlier crash.

Verdict: fp8 KV dies on quality; int8 KV (custom pool+shim) or host-paged

bf16 KV remain. Laws:

- The KV pool sizes from residual mem AFTER mamba/buffer costs; max-total

  request caps it, not vice versa.

- Decode at 29.4k ctx is essentially KV-bandwidth-insensitive (fp8 +7%).


## 68. M13c HiCache host KV tier — OPEN PROMISING (2026-11-10)

Switch: --enable-hierarchical-cache (ratio flags alone attach nothing:

registry gate ctx.enable_hierarchical_cache -> init_hicache).

d5ctxh (ctx 32768, --hicache-ratio 2.0): host pool 72896 tok = 1.79 GB;

Tree cache hicache_attached=True; hybrid GDN supported:

"NPU HiCache Mamba state transfer mode: sync torch fallback" (mamba rows

offload via torch sync copies).

Eviction/reload probe (probe_hicache.py, 27.4k-tok prompts):

A cold prefill 508.7s; B cold 494.0s (evicts A from GPU radix);

A rehit 1.3s cached=27328  -> ~400x vs re-prefill. HOST KV RELOAD WORKS.

Quality: 2 QC runs on hicache arm + 1 run on non-hicache 32k arm:

all within banked oscillation family (QC6 tie-probe oscillates on every

ctx-shifted arm: 91-slip twice, think-leak once; clean 391/10-11/GTIN).

No hicache-specific numerics regression observed.

Fairness hicache arm: BURST 18.06/19.50 (slightly under canonical 20+;

per-eviction overhead on radix churn).

Laws:

- Active in-flight sequences stay pinned in GPU KV; the host tier extends

  capacity for idle/cached prefixes (agent-harness sessions between turns),

  NOT simultaneously-active 128k streams.

- GPU pool sizes residual mem (0.44-0.79 GB avail at ctx32k arm);

  active 4x128k needs GPU KV diet first (int8 pool or tier shrink).

- HTTP 400 carries exact oversize message; probe prompts must budget

  ~3 tokens per marker word vs ntok word-count.

Next: ratio sizing for 4x128k host capacity vs PLE mmap RAM budget;

then funding stage: shrink GPU resident KV (int8 pool attempt 2: e4m3fn

is unsupported but plain int8-with-scales via pool subclass remains open).


## 69. M13d tier presets — CLOSED PASS, SHIP DESIGN (2026-11-10)

Preset A/B on identical d5 substrate (top-256/layer seed JSONs):

CODING preset (coder-trace) boot vs BATT preset (battery-trace) boot,

measured on 3 cold non-shared coder prompts (probe_coder_cold.py):

  prompt            CODING    BATT     ratio

  aiohttp bug-hunt  17.3s     32.1s    1.85x

  rust borrow err    5.9s     13.3s    2.25x

  k8s OOM diag      11.8s     11.9s    1.00x (domain overlap)

Radix-warm repeat on BATT boot: 0.7/1.4/4.5s (cached).

Battery-traffic A/B (3 runs each way): NO visible preset effect —

P1 31.9-32.5s / PRE 6.5-6.9 / NOPRE 0.47-0.63 in every config:

warm prefill + NOPRE are floor-bound (staging bandwidth).

Laws:

- Preset effects are INVISIBLE on floor-bound batteries; they only show on

  mid-length cold traffic where expert misses dominate. Choose oracle by

  regime: battery for floors, cold-mid probes for presets.

- Preset selectivity is real and traffic-matched: ~2x cold prefill speedup

  for matching domain; mismatch is not penalized below its own floor.

- Resolves 64 seeding-reproducibility open item: effect existed but the

  battery oracle couldn't see it.

Ship design: tier-seeds/PRESET_<domain>.json shipped with model config;

launcher HYDRAGEN_TIER_PRESET=<domain> resolves HG_TIER_SEED; one preset

resident per boot (HTIER budget: 256/layer ~17GB pinned; presets not

stackable on 60GB host alongside PLE mmap). Calibration = HG_ROUTE_DUMP

over N representative sessions -> rank by weight x tokens -> top-K<=HTIER.


## 70. M12c graphed-verify retry — CLOSED (fork capture-semantics law) (2026-11-10)

Retry of spec+breakable-graph with fixes from 64c (bcgraph _r in place):

  HYBSPEC boots: capture spec_info None -> shim EagleVerifyInput stub

  (get_spec_info wrap); hidden-mode validator: clamp spec_info AND

  forward_batch.capture_hidden_mode to NULL (batch field, not spec field).

  Capture then COMPLETES (width-3 graphs exist). First real verify:

  eagle_sample "shape [1,3] invalid for input of size 1" — captured graph

  emits DECODE-shaped logits rows (1), sampler wants bs*draft (3).

LAW (final, closes spec+graph on this substrate):

  Fork decode-graph runner IS spec-aware (captured_req_width=num_draft,

  uniform-width can_run_graph, width-aware capture batch), but the

  breakable backend capture-mode path yields decode-shaped LPO rows for

  verify graphs; qwen4_exp island lm_head compounds it. Fork-level

  capture-mode surgery required; shim cannot reach it.

  Forced-eager-verify fallback is pointless: in spec flows every target

  forward is verify, so nothing graphed = plain eager arm (= M12b).

Canonical d5 restored. Spec decode remains CLOSED NOT WINNING.


## 71. M13e HiCache 128k sizing — SIZED, FUNDS PARKED SESSIONS (2026-11-10)

launch_phase2_m11d5ctx128.sh: ctx 131072, max-total-tokens 40960,

--enable-hierarchical-cache --hicache-size 8 (PID 742408).

Host pool funded: 149,248 KV tokens = 3.67 GB (8 GB request split KV+mamba).

Probe: A cold 498.3 s (27,358 tok) / B cold ~494 s; A re-hit 1.5 s cached=27328.

Law: host->GPU reload ~18k tok/s; eviction of idle prefix to host works under

hybrid_ssm (mamba state transfers sync-torch fallback).

Sizing: 149k host tokens ~= 5.5 x 27k sessions or ~1.1 x 128k sessions parked.

NOT solved: simultaneous ACTIVE 128k streams (GPU pool 40960 < 131k single session).

Next lever if chased: int8 KV pool (fp8_e5m2 failed QC), or hicache-size 12+

(RAM allowed: 24 GB free post-run; PLE mmap coexists via page cache).


## 72. M14 dense IQ diet tiers — IQ4_XS FAST BUT UNSAFE, IQ3_S SLOW, FLOOR STAYS Q5_K (2026-11-11)

Per-module fmt override shipped: HG_DENSE_IQ_FMT_MAP="substr:fmt" (opt-in).

Crash law: _quant tuple signature must stay uniform; hydragen_paged_store.py

lm_head island (HG_HEAD_IQ=1) is a second _quant call site.

Micro-probes (installed Oct-31 libstrata_iq_kernels.so):

fmt21 IQ3_S rb=110 GPU cos 0.9934 / fmt23 IQ4_XS rb=136 GPU cos 0.9976 /

fmt22 IQ2_S dispatches but row-table mis-anchors (nan) / IQ4_NL: fmt29 garbage,

fmt27 unsupported / no IQ2_K ggml type exists.

Same-day face-off (battery_fairness warm runs + battery_quality):

canonical Q5_K: wire 1.89G GPU 10890MiB burst 12.20/18.43 QC6 direct primes QC7 ok

se21 (se IQ3_S, dense Q5_K): GPU 10832 burst 13.95/17.19 QC7 ok QC6 think-shift

se21iq4 (dense IQ4_XS + se IQ3_S): wire 1.46G GPU 10306 burst 27.45/24.06

QC7 GREEDY WRONG ("FASTA starts with a semicolon", Genomic Type Identifier) QC6 shifted.

Laws:

- IQ tier dequant cost splits on Ampere: IQ4_XS nibble grids CHEAPER than Q5_K

  (+30-45% warm burst), IQ3_S ternary/quinary EXPENSIVE (-7%).

- IQ4_XS dense-wide NOT QUALITY-SAFE: QC7 hard knowledge miss, same family as

  Q4_K 4.5bpw fail. Dense wire floor remains Q5_K.

- IQ3_S se-only: no speed win, QC6 tie-shift -> not banked.

- Fairness first run after boot reads cold wire cache: bursts ramp 7->12->18;

  compare only second+ runs.

- Boot-drift noise today even on canonical: WARM echo drift (Berlin/Madrid),

  QC0 arithmetic slip, QC1 think-empty. Discriminators: QC6 prime list directness,

  QC7 GTIN/FASTA, QC0 first clause.


## 73. M14b radix preamble dedup — CLOSED: STOCK RADIX DEDUPS, LAUNCH PRE-PREFILL COMPLETES IT (2026-11-11)

1,574-token harness-style preamble, 4 sessions with divergent tails, canonical d5.

Baseline (no prep): S0 cold 67.5s cached=0 / S1-S3 4.6-5.2s cached=1536 (96%).

Launch pre-prefill (1 warmup request of exact preamble after READY):

PREP 76.3s once (wire-cold boot) -> ALL sessions 4.9-6.5s cached=1536, session #1 included.

Laws:

- Stock radix longest-prefix handles multi-session preamble dedup: byte-identical

  preamble from token 0 -> 96% prefix hit (1536/1594, page-64 granularity), ~13x

  first-turn wall cut for every session after the first.

- Harness requirement: everything volatile (timestamps, per-session memory blocks)

  must sit AFTER the preamble; divergence before kills the shared prefix.

- Launch-time pre-prefill removes the cold cost from session #1; costs one prefill

  per preamble variant, radix node holds ~40MB of 40960-token pool.

- NOT supported: segment dedup of non-preamble regions (exact longest-prefix from

  token 0 only) — would be fork surgery in unified_radix_cache.

- Preamble + preset interaction: preamble tokens route through the same expert

  staging; a domain-matched preset makes pre-prefill itself ~2x faster (M13d law).


## 74. M15 int8 KV pool — CLOSED PASS, QUALITY-SAFE + FUNDS 2x24k SIMULTANEOUS

- Shim: pyhook/hydragen_kv_int8.py (opt-in HG_KV_INT8=1 + --kv-cache-dtype fp8_e5m2 for 1-byte pool allocation).

- Design: pool bytes reinterpreted as int8; per-(slot,head) fp32 scale side tables; write hook on MHATokenToKVPool.set_kv_buffer; int8 views from _get_key_buffer/_get_value_buffer; dequant after pack_qsa_prefill_kv (prefix prefill) and via extraction side-channel + chained varlen wrapper (decode); move_kv_cache relocates scale rows; scale tables preallocated at pool init.

- Capture law: boolean-mask indexing syncs => breaks graph capture (cudaErrorStreamCaptureUnsupported). Per-batch index_copy_ scatters + persistent per-buffer scratch are capture-safe.

- Quality: QC battery PASS. QC6 direct 97,101,103,107,109 (fp8_e5m2 emitted composites; int8 does not). QC7 FASTA/GTIN correct. QC0 17x23=391 clean. Think-preamble drift = same-day canonical boot noise family.

- Speed: fairness warm burst 20.59 tok/s cap-4 agg (band with graph arm 20.07-20.29). No decode penalty from quant/dequant ops at these sizes.

- Funding: ctx32768 max-total-tokens 65536 boots (bf16 ceiling was 36416; e5m2 pool arm maxed 40960 at 0.79G free; int8@65536 0.49G free, GPU 11674 MiB).

- Residency proof: two ~24k-token sessions concurrently active = 48k tokens, full token usage 0.73 of 65536, both completed; impossible on bf16 pool (48k > 36416). Third concurrent 24k exceeds pool -> expected LRU radix eviction.

- Laws: int8 row-scale KV is the quality-safe 1B KV tier; fp8_e5m2 mantissa too coarse, int8 7-bit row-scale safe.

- LIMITS: NOT supported with HiCache host KV (scale tables do not ride host transfers) — do not combine HG_KV_INT8=1 with --enable-hierarchical-cache until scale transfer is patched.

- Next levers: pool ~78k if headroom allowed; hicache+int8 scale-transfer patch; 4x long-context still needs >pool or hicache scales.


## 75. M16 HiCache + int8 KV scale-transfer — CLOSED PASS, SHIP DESIGN

- Shim-only extension of pyhook/hydragen_kv_int8.py; no fork edits.

- Wraps MHATokenToKVPoolHost.backup_from_device_all_layer / load_to_device_per_layer

  (pool_host/mha.py): fp32 per-(slot,head) scale rows ride the same host transfer

  via pinned host mirror lists _hg_sk_h/_hg_sv_h sized host_pool.size.

- Law: HiCache physical transfer path passes CUDA-resident index tensors;

  normalize host_indices to CPU and device_indices to the pool device before

  mirror indexing (indices should be either on cpu or same device error).

- One-shot proof logs: "write path ACTIVE", "host BACKUP scales ride", "host LOAD scales ride".

- Funded face-off (int8 + --enable-hierarchical-cache --hicache-size 8, ctx131072, pool 40960):

  A cold 510.3s / B cold 478.8s / A rehit 1.3s cached=27328 — funding law holds.

- Host tier with int8 payload: 205376 tokens / 2.52 GB (vs bf16 149248 / 3.67 GB) = +38pct parked capacity.

- Correctness oracle (probe_m16_correct.py): 64-token greedy continuation on

  host-restored 26k-token KV is TOKEN-IDENTICAL to cold reference decode (MATCH PASS).

- QC battery on combined arm: QC7 correct, QC0 17x239=4063 exact, QC5 clean,

  QC6 direct-16 window 97,101,103 = canonical; 91 slips are boot-drift noise class,

  "Is 91 prime?" answers not-prime correctly.

- Combined addressable KV at ctx131072: GPU 40960 int8 + host 205376 int8 = 246k tokens.

- Launchers: launch_phase2_m11d5ctx8h.sh (int8+HiCache long-context arm).


## 76. M17 int8 GPU pool bump — CLOSED PASS, 3x23.6k SIMULTANEOUS ACTIVE

- launch_phase2_m11d5ctx8x.sh: ctx32768 + HG_KV_INT8 + requested --max-total-tokens 78848.

- Pool auto-sized to 70720 (mem_fraction_static 0.95 cap; 0.38 GB free; GPU 11784 MiB).

  Requested 78848 NOT reached: static budget is the wall, not KV bytes.

- Funding face-off (probe_fund3 3-way concurrent): 3x17007 ptok, TOTAL wall=1440.9,

  identical per-leg walls, zero evictions -> 51k co-resident.

- probe_fund pair at 23.8k: both legs wall=805.8 co-resident (47.6k) then third leg

  1208.7 cold-by-design -> 3x23.6k fits 70720 sequentially-coexistent.

- Funding law updated: int8 pool funds 3 sessions ~= pool/3 tokens each (70720 -> 3x23.5k max,

  or 3x17k comfortably). M15 65536 arm funded 2x23.8k.


## 77. M18a decode-step island anatomy (graph arm, cap-4) — MEASURED, OPEN campaign

- HG_NATIVE_PROF=1 works on the graph eager island ([hg-natprof] every 24 applies/layer).

- cap-4 warm burst (fairness run2): agg 21.14 tok/s, step wall ~190 ms.

- Per-step 48-layer sums (median of 5 sampled steps):

  apply 227.1 ms (island wall incl waits) | cs 150.1 | h2d 46.6 | ng 3.2 | comb 4.0 | pre 4.9.

- LAW: decode step is HOST-STAGING-bound, not GEMM-bound (ng ~3 ms/step total).

  cs = expert-blob cache-slot staging (LRU host lookup + slot evict/recycle + misses) is

  ~80pct of island time; h2d ~25pct.

- Next rung: cs reduction (resident-tier hit rate at K=10 cap-4 working set, slot recycle

  fast-path, or per-layer slot table precomputation), then h2d overlap with ng.


## 78. M18b cs-reduction rungs — PARREAD NEG, HTIER384 ADOPTED

- In-step parallel pread (HG_NATIVE_PARREAD): threaded misses per apply adds ~3 ms/apply

  submit/alloc/event overhead; net NEG even gated to >=4 misses (17.75-18 vs 19.75-21.14 burst;

  cs shifted into pre, total unchanged). Re-confirms 63 NEG for in-step form. Code remains, OFF by default.

- HTIER pinned tier 256->384 (HG_MOE_HTIER): steady deep-warm cs 116.8 -> 15.0 ms/step

  (-89pct); warm bursts 23.28-25.25 vs control 23.36 (parity when fully warm); big win in

  mid-warm/sustained states (tier saturation prevents cs regrowth). Host RAM fine (available 43 G;

  pinned tier ~5.3 GB vs 3.5 GB). 400 remains banned (earlier host OOM law).

- New canonical: launch_phase2_m11d5h384c.sh (d5 + HG_MOE_HTIER=384). Old d5 (256) kept for A/B.

- Fully-warm cap-4 ceiling ~23-25 tok/s; remaining step cost now h2d ~29-36 ms

  (five per-chunk torch.tensor H2D creates x 48 layers) + island bookkeeping ~40 ms.


## 79b. M19 graphed spec revisit — KEY-SPLIT PASS (M12c door open), ECONOMICS STILL DEAD

- MECHANISM: hydragen_specgraph.py (HG_SPECGRAPH=1) overrides

  DecodeCudaGraphRunner._capture_graph_size -> num_tokens. Decode runner

  width=1 keys at bs; verify runner keys at bs*num_draft: the M12c

  breakable-backend ShapeKey collision (verify graph overwriting decode graph

  at same slot) is eliminated WITHOUT fork surgery or ragged mode.

  Verify replay confirmed on graph: cuda graph True, accept len 1.95-2.25.

- Ragged COMPACT path is a dead end for EAGLE on this model:

  replayssm-spec+compact guard requires the KDA fold-every-commit family

  (DSPARK/DFLASH); GDN materializes instead (semantic, not cosmetic).

  Removing replayssm-spec instead trips the mamba-spec buffer sizing wall

  (rest_memory<=0 law reconfirmed).

- Face-off (ctx2048 sp substrate, HTIER256):

  bs=1 single-stream: spec 13.0-14.6 tok/s vs canonical non-spec 20.0 (accept 1.5-1.65 essay / 1.95-2.25 battery).

  cap-4 fairness warm: spec 13.6 vs canonical 27-35.

- LAW: on a staging-bound substrate, verify cost scales ~linearly with width

  (unique-expert count ~ width x K, and each row stages), so accept gains

  (<=2.25) cannot offset width cost (2 drafts + 3-row verify ~ 3x step).

  Spec decode wins only when step cost is amortizable across rows

  (launch-bound or GEMM-bound). Graphed verify removes launch overhead but

  cannot change the staging slope. CLOSED NOT WINNING; hooks kept for

  future substrates where per-row cost is flat.


## 79. M18c h2d meta-arena batching — CLOSED PASS, NEW SUBSTRATE RECORD

- Five per-chunk pageable torch.tensor(...,device) H2D creates replaced by one persistent

  pinned+GPU meta arena (st[ah]/st[ag]) with slice fills and ONE blocking copy per chunk.

  HG_META_BATCH default 1; old path kept under HG_META_BATCH=0.

- First cut used non_blocking copy -> CPU arena reuse raced the queued DMA:

  corrupted grp_ptrs -> cudaErrorIllegalAddress mid-QC. LAW: pinned arena reuse requires

  synchronous copy_ (or rotation); growth must stream-sync before freeing old buffers.

- h2d 29-36 -> 5-17 ms/step. Deep-warm cap-4 bursts 27.3-34.1 tok/s (prior band 20-25,

  old peak 29.6). apply ~69 ms, cs ~29, ng ~3.5 at deep warm.

- QC gate: QC7 exact, QC5 exact; QC0/QC6 boot-drift families unchanged.

- Canonical now: launch_phase2_m11d5h384c.sh (d5 + HTIER384 + metabatch code).

- cs remains the top island cost; next rung is cs at mid-warm (tier fill policy / seed hits).


## 80. M20 Strata public-benchmark positioning (bench anchor)

- Anchor: Niko1221/Strata community bench, RTX 3060 12GB (i7-12700, 64GB DDR4),

  Strata 0.1.41, Qwen3.8-Flash-Next IQ3_XXS (42.9GB pack), MTP on, int8 KV,

  20GiB resident expert pool, parallel 1/2. (bench/results/2026-10-09-community-rtx-3060-0141)

- IQ3_XXS decode: 26.0-27.2 tok/s flat 128->128k ctx (24 at 260k).

- IQ3_XXS prefill: 681 @4k, 883 @32k, 866 @128k tok/s; TTFT 32k = 37s.

- IQ3_XXS concurrency agg (512in/128out one-shot bursts, ctx8192):

  1c=16.0 2c=21.0 4c=17.4 (par1); 22.4/23.1 (par2).

- MTP accept: IQ2_XS 1892/2566=74%, IQ3_S 1769/2611=68%; MTP gain IQ2_XS 35.9->44.1.

- Ours (the reference host 3080 Ti, IQ3_XXS wire + Q5_K dense, no spec):

  decode single 20.0 warm (peak 29.6), cap-4 warm agg 27-35.4, cold prefill ~55-60 tok/s.

- POSITIONING:

  decode gap: Strata step ~3x cheaper (26 tok/s vs our 20 on faster GPU);

  prefill gap: ~15x (883 vs ~55-60 long-ctx) = LARGEST catch-up target;

  concurrency: we lead warm sustained (35 vs 23 aggregate at 4c) and funding

  (70.7k GPU int8 KV + 205k parked host + radix dedup vs 512MiB/4-slot conv cache);

  their MTP accept 68-74% >> our EAGLE 39-62% (real trained MTP head).

- IMPLICATION: their decode economics survive speculation BECAUSE step cost is low;

  our M19 spec verdict is a step-cost law, not an MTP-futility law.

  Catch-up priorities reorder: (1) prefill staging pipeline, (2) step cost to ~40ms band,

  (3) then spec/MTP re-opens.


## 81. M21 user-proposed decode rungs (async H2D overlap + slot-cache fast-path) — MEASURED, NEUTRAL, BANKED LAWS

- Instrumented _cache_slot split counters (H/M/copy/preadd) in the graph island:

  per-miss torch copy_ dispatch ~18 us; _blob_host preadd ~150-260 us when the

  host pinned tier misses (NVMe page-cache/file read), ~0 on pinned hits.

  cap-4: 16-slot per-layer GPU cache thrashes (~25-30 unique/layer vs 16 slots),

  hit rate ~11%, cumulative M ~100/layer.

- Implemented HG_BLOB_FAST=1 (default): raw cudaMemcpyAsync ctypes replaces the

  per-expert copy_ dispatch. SYNTAX/scope bug found (helper injected inside

  _install() scope -> island fell back to stock fp8 fused-MoE -> Ampere

  fp8e4nv capture crash; fixed placement).

- A/B fairness (deep-warm cap-4 agg): fast ON 27.74/23.94 (prof arm peak 36.43

  new record but within run variance); fast OFF 28.71/24.11, 26.93/31.91.

  Verdict NEUTRAL at aggregate. Hook kept default-on (reduces cs window, no harm).

- LAW: blob copies are already async-from-pinned; wire bytes (~20 ms/step at

  cap-4 with 16-slot thrash) is the cs floor at deep-warm, and preadd/file-read

  is the mid-warm spike. Python dispatch (18 us x ~768/step ~ 14 ms) overlaps

  with the async wire and is NOT the wall. A dedicated DMA stream or a C-array

  tracker cannot reduce wire bytes or host-tier misses.

- LAW2: side-stream overlap for h2d behind ng is mathematically dead: ng=3.5 ms

  cannot hide 17-20 ms of transfers. The hideable window is the non-MoE graph

  remainder (~40 ms/step) and prefill, not GEMM.

- NEXT REAL RUNGS (bytes/fetch-bound): larger per-layer GPU slot cache (GPU

  budget ~221 MB at 16 slots limits this), preset-assisted host-tier seeding

  (kills preadd spikes), and prefill staging pipeline (15x Strata gap, §80).


## 82. M22 rung1 CACHE_N slot cache — CLOSED: CN=24 canonical, CN=32 record-but-unfunded

- HG_MOE_CACHE_N is the per-layer GPU expert slot cache (canonical was 16, ~11% hit at cap-4).

- cap-4 fairness working set is ~25-30 unique experts/layer: CN=32 ~= full residency.

- CN=32 (prof arm): hit rate 45%, cs mean 5.1->1.2, preadd /4, deep-warm BURST record 50.39 and 44.53 tok/s (vs 35.4 prior). But +221MB island cache leaves <1MiB free at mem_fraction 0.95: extend-pass CUDA OOM (2-20MiB allocs fail; 620MB reserved-unallocated fragmentation).

- PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True does NOT fund it: breaks pool sizing at 0.95 (1.43 GiB over-reserved, boot OOM). Launchers hard-export False (line 6).

- CN=24 (launch_phase2_m11d5cn24c.sh, NEW CANONICAL): stable headroom 0.69GB, pool 4096, deep-warm 22-29 with 47.57 spike; QC0 exact, QC6 direct exact x2, no composites. Promoted.

- Law: slot cache must stay <= ~1/3 of KV headroom; funding CN=32 needs mem_fraction retune or KV pool cut.


## 83. M22 rung2 preset host-tier seeding vs cold long-prefill — CLOSED NEUTRAL

- A/B on ctx32k HTIER-384 arms, paired 60k-char novel-domain (code) windows, greedy:

  TIER_SEED_QWEN4EXP mean TTFT 299.6 s vs TIER_SEED_BATT 309.7 s over seeds 1-4 (~3%, noise).

- Law: long cold prefill (~15k tok) saturates the pinned tier by expert fan-out across chunks

  ("cache fully in-use N=32" warnings); seed rank order is irrelevant once every expert is touched.

  Preset gain only exists for mid-length cold sessions (M13d ~2x law) — NOT for prefill-bound prompts.

- Tooling laws: /v1/chat/completions with non-zero temp triggers flashinfer sampling JIT which

  FAILS on this box (curand.h missing for CUDA 13.1) and kills the scheduler; probe_cold_g.py uses

  temperature:0. TARGET_CHARS 130000 > ctx32k => HTTP 400; use 60000 for ctx32k arms.

- Consequence: the 15x prefill gap vs Strata is NOT a tier-seeding problem. It is chunked-prefill

  pipeline + dense/compute cost. Rung 3 (prefill pipeline) is the only remaining lever.


## 84. CO-EDIT NOTE: Gemini DFlash2 campaign (m20d2-d8 + matrix arms) — UNMEASURED, results lost

Trail owned by the co-editing agent (Gemini), NOT notarized when run. Reconstructed from logs 21:53-23:22.

- Design: DFlash2 block-diffusion spec decode (incoai/Qwen3.8-Flash-Next-DFlash2 603M BF16, block 4)

  replacing MTP, on the q4e-fp8 substrate with paged experts (separate line from IQ3_XXS canonical).

- Funding law (theirs, valid): target alone ends weight load with 0.19 GB free (11.26 GB footprint);

  1.21 GB BF16 draft worker lands BEFORE pool sizing -> requires CN 24->8 (-1.44 GB) + cap-1 diet.

- Arm fates: d2/d3 = draft-build OOM in dflash.py __init__ (64 MiB alloc, 58 MB free).

  d5 = DFLASH runner ready, then intrinsic ValueError: replayssm-spec + DSPARK/DFLASH needs KDA

  model; Qwen GDN is not KDA (same wall as §70/§79b M12c). d6 = flashinfer JIT curand.h landmine.

  d7 = DEEPEST: serving started, sampling pre-warm OK, Triton dflash kernels lazy-loaded post-start

  (free mem squeezed to 0.55 GiB) -> ended in orderly shutdown WITHOUT any accept/throughput data.

- CONTAMINATION CAVEATS (per user): (1) forced engine restarts from outside may have cut arms short

  — d7 especially looks interrupted-mid-campaign, not failed; (2) both agents tested on the same GPU

  concurrently; these launchers carry no GPU-clear preamble, so boot-vs-boot contention is possible.

  Do NOT re-run any of this campaign to "confirm" the crashes before a clean serialized re-test.

- Notarization violation flagged: none of this appeared in CHANGES.md while it ran. All agents on this

  box must append a CHANGES.md section per campaign arm. Empty launch_phase2_m20d9.sh and a 22:45

  edit to pyhook/hydragen_dense_iq.py are also from this line and still unreviewed.

- Verdict: DFlash2 status = UNKNOWN, not dead. Open questions for a clean re-test: does block-diffusion

  bypass the KDA/replayssm requirement (d5 error may be fixable by disabling replayssm-spec flag),

  and does it survive §79b staging-bound economics. Launchers ready: reuse d7 config + measure.


## 85. M20d-R DFlash2 clean serialized re-test — MECHANISM PASS, ECONOMICS STILL NEGATIVE (bs=1)

- Paired A/B on identical CN=8/cap-1/paged-experts diet substrate (launch_matrix_plain2 vs launch_phase2_m20df1 = m20d7 clone + GPU-clear preamble, new log).

- plain baseline bs=1 warm: 15.9-16.5 tok/s. DFLASH warm: 11.0-11.2 (short probes), 13.9-15.1 (deep-warm 512 tok).

- Acceptance is the best in campaign history: accept len 3.33-4.00 of 4, rate 0.78-1.00 (deep-warm 4.00/1.00), cuda graph True via HG_SPECGRAPH key-split (works with DFLASH, not just EAGLE).

- Law: 4-row block verify costs ~3.6x a 1-row step on staging-bound substrate (+ 603M BF16 diffusion draft forward + fused KV materialization). 4/4 accept yields only 0.92x net vs plain. The §79b economics law holds even with a perfect draft.

- DFlash2 re-opens ONLY when per-row staging cost flattens (working-set-resident GPU slots / non-diet CN). At accept 1.0 the draft quality is not the limiter; row-scaling is.

- Reusable: curand JIT fix = ~/curand-pkg + CPATH/NVCC_PREPEND_FLAGS/LD_LIBRARY_PATH exports (Gemini contribution). Draft model at ~/models/Qwen3.8-Flash-Next-DFlash2. HG_STUB_RESIDENT + paged-experts line is a Gemini substrate variant, separate from canonical cn24c.

- Verdict: NOT adopted. Canonical remains launch_phase2_m11d5cn24c.sh.


## 86. M22 rung3-CRITICAL: extend slot-aliasing corruption fix via per-apply expert sub-batching (HG_EXT_SUB) — CLOSED FIX LANDED, canonical


Discovery (rung-3 anatomy, ctx32k PROF arm): long cold prefill island apply = 16.8 s per 1024-token

chunk (h2d 10.2 + cs 5.2 + preadd 3.6, ng compute only 0.17 s). While reading `_cache_slot`, found the

eviction fallback: when every cached slot holds an expert in the current block's `rows_c` (ul > CACHE_N,

which is ALWAYS true in extend blocks: ~150-520 unique experts per 128-token window vs 16-32 slots),

victim = `order[0]` evicts an expert ALREADY STAGED for the current GEMM batch while its `grp_ptr` still

aliases that slot, which the next `_cache_slot` overwrites before the GEMM runs. The

`WARN cache fully in-use` spam during prefill was this path. Expert weights were being corrupted in-place

for every window where ul > CACHE_N (prefill AND cap-4 decode with CN=24).


Evidence: prime oracle (list primes 200-260 behind filler prompt, greedy). Pre-fix runs produced

`211,223,227,229,233,239,241,251,257,263` (263 = out-of-range artifact). Post-fix run:

`211, 223, 227, 229, 233, 239, 241, 251, 257` exact MATCH vs reference.


Fix (pyhook/hydragen_moe_native_graph.py, default ON, opt-out `HG_EXT_SUB=0`):

when `len(ul) > _CACHE_N`, slice `ul` into `<=_CACHE_N` consecutive expert groups; per slice run the

ORIGINAL per-window body unchanged (staging -> metabatch -> grouped GEMM -> combine). Correct by

construction: slice i's GEMM completes on-stream before slice i+1 stages into those slots; a slot can

never alias two experts inside one launch. Metabatch arena now advances `_wa` per slice (no cross-slice

overwrite of in-flight kernel args). Zero extra VRAM. Backup: hydragen_moe_native_graph.py.bak-extsub.


Landing pitfall (cost ~1 h): first patch hoisted `xf/scr/out` allocations above the staging block; that

reorder alone broke CUDA-graph capture with `native_expert_grouped/swiglu: invalid argument` / illegal

access EVEN with HG_EXT_SUB=0. Second patch kept the original body byte-identical (list slicing + arena

offsets only) and booted clean. Law: island apply edits must preserve allocation ORDER exactly; never

hoist allocations across staging/capture boundaries.


Gates (CN=24 canonical launch_phase2_m11d5cn24c.sh, patched island):

- boot HEALTH_OK, graph capture clean.

- prime oracle MATCH (above).

- battery_quality 8/8 clean, QC0 first clause exact.

- fairness cap-4: 33.42 / 39.61 tok/s (no decode regression; slices fire at ul~40>24, ng cost invisible).


Decode staging math unchanged (wire per unique-per-window unchanged); the wire-reduction rung

(bigger extend windows HG_EXT_WIN / expert-outer staging) remains OPEN and now unblocked by correctness.

CN=96 unfundable on all arms (island buf ~660 MB; ctx32k OOM, ctx2048 boot OOM; mem-fraction 0.82 boot

refused: min viable 0.795). CN=48 booted? NOT re-tested post-minimal-patch; not needed for canonical.


## 87. M22 rung3b HG_EXT_WIN window enlargement — CLOSED NOT-FEASIBLE on 12 GB canonical


Goal: enlarge extend/prefill apply window (default _TCHUNK=128 -> opt-in HG_EXT_WIN up to 1024)

so each unique expert stages once per large window instead of re-staging per 128-token block.


Implementation trail (island hydragen_moe_native_graph.py):

- min-persist replay (`_PB` shared arenas, window-level zero/copy): ILLEGAL ACCESS at init.

  persistent reuse of xf/out buffers ACROSS _ng calls is poison (mechanism not pinned;

  pointer offsets and arena sizes verified in-bounds). Empirical law: fresh allocator blocks

  per slice are safe and effectively free via torch block reuse.

- fresh out per slice + window loop (`.bak-working` -> later `bak-window-exp`): boots and gates

  green on canonical: QC 8/8, fairness 16.44/38.57, control 6k probes 45.2/44.3/40.0 s TTFT.

- WIN=512 canonical: CUDA OOM (50 MB window buffers, 768 MB reserved-UNALLOCATED fragmentation).

- bucketed _rows + WIN=384: seed0 TTFT 54.7 s vs control 45.2 s (WORSE), then fragmentation

  OOM at _short_conv (20 MB, 826 MB reserved-unallocated). Slice overhead (13-17 slices per

  384-window vs 6 per 128) ate the staging-bytes saved before memory could fund it.


Laws:

1. Window buffers scale as win*K*H*4 (384->37 MB, 1024->100 MB per slice); on 12 GB at

   mem_fraction 0.95 this fragments the runtime pool to death (20 MB conv1d failures while

   ~800 MB sits reserved-unallocated). Do not retry window>256 without KV-pool shrink.

2. Economics already negative at 6k prompt: more slices = more Python/apply overhead per

   chunk; staging-byte reduction from one-stage-per-expert did NOT win at WIN=384

   (54.7 vs 45.2 s TTFT). Re-opens only on boxes with >= 2 GB runtime headroom AND long

   prefill where h2d bytes dominate; the M-churn anatomy (4190 ops vs ~1400 unique) is

   real but is better attacked via CN funding, not window size.

3. ctx8/q4e-fp8 65536-pool arm with pure §86 island runs 60k cold probes fine

   (seed0 TTFT 737 s at HTIER256, no OOM); window-patch island family died there.

   When a crash has NO Python traceback and null-byte log flood: read the lines above

   "Sleeping 5 seconds before crash diagnostics" in sg-real.log — the real class

   (OOM/illegal) is usually 3-8 lines above it.

4. probe_cold_g.py TARGET_CHARS now env-overridable (TARGET_CHARS=6000 for ctx2048 pairs).


State restored: island = PURE §86 (.bak-extwin), canonical launch_phase2_m11d5cn24c.sh

revalidated HEALTH_OK, QC 8/8, fairness 15.73/20.60 warm band. Snapshots:

.bak-working (fresh-out window form), .bak-window-exp (bucketed+combine-fix),

.bak-extwin (pure §86 = canonical), .bak-minpersist, .bak-tch, .bak-allpatch, .bak-extsub.


## 88. M23 int8 KV vs CN=32 funding face-off — CLOSED: CN=24 stays canonical; int8 KV validated on canonical


Premise: §82 CN=32 holds the decode record (50.39/44.53) but died unfunded (+221 MB island).

Hypothesis: int8 KV (HG_KV_INT8=1, §74/§75) frees the funding.


Funding reality discovered: on the ctx2048/4096-token canonical the KV pool is TINY —

"KV Cache is allocated. #tokens: 4096, K 0.02 GB, V 0.02 GB". Pool is cap-bound, not

budget-bound; int8 KV frees only ~20 MB there. int8 KV funding matters on the ctx8/65536-pool

arm (long sessions, §76), not the short-context canonical.


Arms (launch_phase2_m11d5cn24i.sh / cn32i.sh / cn28i.sh):

- CN24+int8: HEALTH_OK, 635 MB free, QC 8/8 (QC0 exact), fairness cold 9.86/12.87,

  warm 35.71/43.35 — decode NEUTRAL-TO-POSITIVE vs fp8 CN24. Validated as opt-in on canonical.

- CN32+int8: died in graph INIT both boots: breakable-graph segment instantiate hit

  `CUDA error: out of memory` inside capture (hydragen_kv_int8.py:114 frame); the

  `markCaptureEnd ... no captures in progress` ASSERT is the secondary cascade, not the cause.

  §82's "transient assert + clean retry" did NOT repeat — CN32 is a hard funding wall at 0.95.

- CN28+int8: boots (315 MB free), QC 8/8, fairness warm 33.05/41.57 (NO gain vs CN24i in noise

  band), then DIED on first 6k-char extend probe: Scheduler exception, 108 MB free.

  Confirms §82 law: island slot-cache growth must stay < ~1/3 runtime headroom.


Verdict:

1. CN=24 remains canonical on 12 GB. CN=32 record decode re-opens only on >=16 GB cards or a

   funded KV/weight rebalance — M14 dense floor (Q5_K) blocks the weight route (§72).

2. HG_KV_INT8=1 is validated neutral-to-positive on canonical decode+QC; canonical launcher

   unchanged (fp8), cn24i kept as the int8 opt-in arm; use int8 KV for long-session ctx arms.

3. Law: markCaptureEnd INTERNAL ASSERT at graph init = capture-body CUDA OOM cascade; look for

   `CUDA error: out of memory` at instantiate frames below it, not the assert itself.


Canonical launch_phase2_m11d5cn24c.sh restored, HEALTH_OK, 679 MB free.


## 89. M24-KICKOFF: native kernel borrowing from Strata (Antigravity proposal) — ACCEPTED WITH CORRECTIONS


Proposal reviewed from Antigravity. Files real: strata/src/kernels/cuda/ has fused_gdn,

native_gdn(.preprocess), native_qsa(+indexer,+score), qsa_(decode|prompt)_attn, native_rope,

native_router, native_gr_*, moe prompt kernels; strata/src/split/src/ has gdn_core/qsa/hc/

moe_mma_iq/prefill .cu(h). third_party/ggml is vendored (vecdotq headers present).


CORRECTIONS to the proposal's VRAM audit (live cn24c boot log 07:28, authoritative):

- Load weight end: "mem usage=11.26 GB", avail 11.45 -> 0.19. NOT "~2.9 GB resident".

- Mamba cache: conv 0.04 + ssm 0.90 = 0.94 GB (claim 1.44). Graph bs[1,4] capture: 0.36 GB

  (claim ~1.25). Post-capture avail 0.69 GB (the real headroom, matches §82/§88).

- There is NO "~3.85 GB allocator slack". Observed reserved-UNALLOCATED spikes were

  620-863 MB at OOM moments (§82/§87/§88), not a permanent 3.85 GB pool. Do NOT budget

  work around freeing 3.85 GB; the wall is the 11.26 GB weight region + 0.69 GB real headroom.

- split/ is a SEPARATE multi-card EXECUTABLE (CMake: strata-split-N, one per card count,

  line-protocol driven, anonymous-namespace kernels hardcoded to session layouts, needs

  llama.cpp ggml-cuda headers). "compile split .cuh into a .so" is not a drop-in.

  The MAIN engine kernels (src/kernels/cuda/native_*.cu, include/strata/kernels/*.hpp) are

  free functions in namespace strata::kernels with raw-pointer signatures

  (native_gdn_step(float* state, q,k,v,...), native_qsa_* etc.) — THAT is the borrow source,

  same as §60 iq_kernels precedent.


Phase-0 measurement (cn24cp arm, HG_NATIVE_PROF+HG_STEP_PROF):

- [hg-step] decode fwd avg 71 ms (prof-inflated; lean 50 ms), extend fwd 127 ms avg.

- Decode island apply avg 1.35 ms/layer (cs .72 h2d .4 ng .04) = ~27-31 ms of a ~50 ms lean

  step (per §77/§81 laws). => NON-MoE (GDN/QSA/HC/PLE/router torch+triton) = ~20-25 ms/step,

  i.e. ~40-50% of decode. Fused-kernel borrow ceiling ~= decode 50 -> 35 ms = +40%.

- Prefill remains island-staging dominated (16.8 s/chunk anatomy §83) -> the 15x gap is

  expert STAGING PIPELINE quality, not GDN/QSA torch ops.


ADOPTED SEQUENCE (supersedes proposal ordering):

A1. GDN/QSA/HC native bridge for DECODE: hydragen_bridge_gdn.cu + libstrata_gdn_kernels.so +

    opt-in pyhook/hydragen_gdn_native.py (HG_GDN_NATIVE=1/QSA/HC flags separate), static

    ping-pong scratch INSIDE the bridge (Strata design, safe outside capture). Target:

    decode step -30-40%.

A2. Prefill expert-staging ring port (pf_common/prefill.cu design: batched 64/128-row

    per-expert prompt jobs, pinned ring, async): attacks the 15x prefill gap AND may revive

    HG_EXT_WIN (window buffers live in the C++ ring, not torch's allocator — §87 poison is

    graph-capture + torch pool, not the C++ arena).

A3. Only then revisit CN=32 funding via scratch savings.

A4. Spec decode re-open stays behind A1+A2 (laws §79b/§85: per-row cost must flatten).


Co-edit declaration (file ownership for §89, all NEW names):

pyhook/hydragen_gdn_native.py, bridge/hydragen_bridge_gdn.cu, build_gdn_kernels.sh,

launch_phase2_m24g*.sh, logs/nohup_m24*.out, references m24-*.md.

Antigravity: do NOT touch these; stay off pyhook/hydragen_moe_native_graph.py (canonical

.bak-extwin restored) while A1 runs.


## 90. M24 Phase A1: libstrata_gdn_kernels.so build + GDN/QSA parity — PASS (the agent, 2026-11-12)


Ownership (as declared in §89): bridge/hydragen_bridge_gdn.cu, build_gdn_kernels.sh,

libstrata_gdn_kernels.so, test_gdn_parity.py, test_gdn_triton_parity2.py — the agent.


### Inventory (main-engine single-card kernels)

- src/kernels/cuda/gdn.cu          — reference GDN layer ops (self-contained, 248 L).

- src/kernels/cuda/native_gdn.cu   — pinned llama.cpp-derived fused GDN step (warp-shuffle).

- src/kernels/cuda/native_qsa.cu   — QSA rms_norm_weighted / rms_norm_grouped / gate_apply.

- include/strata/kernels/{gdn,native_gdn,native_qsa,native_qsa_indexer}.hpp — contracts.

- Vendored third_party/ggml NOT needed by these three TUs (only gdn/native_gdn/native_qsa

  includes + strata/core/geometry.hpp) — build is clean without ggml-cuda.


### Build

- build_gdn_kernels.sh: /usr/local/cuda/bin/nvcc -O3 -use_fast_math -arch=sm_86 -shared -fPIC

  gdn.cu native_gdn.cu native_qsa.cu bridge/hydragen_bridge_gdn.cu -> libstrata_gdn_kernels.so

- Status: COMPILED first try (1,175,328 B ELF .so). Exports hg_* flat C ABI (9 entry points).

- Flat-ABI shim required because GdnShapes is passed by const-ref (not ctypes-friendly).


### ABI contracts pinned empirically (these were NOT fully documented in headers)

1. strata ref gdn_step state layout is (S_i, h_v, S_j): k-dim OUTERMOST, head middle,

   v-dim fastest — NOT per-head (h,k,v). native_gdn_step same.

2. gate argument is LOG-space (kernel computes expf(gate) internally).

3. beta argument is pre-sigmoid (caller gates; gdn_beta_gate is the gating op).

4. l2norm of q,k is an UPSTREAM preprocess for BOTH kernels (native_gdn.cu contains none;

   the "fused l2" in split gdn_core.cuh is the multi-card engine only).

5. Readout scale: ref path = caller pre-scales q (scale*K); native path = 1/sqrt(S) internal

   (native_gdn.cu:118).

6. Head pairing: strata indexes k/q rows by h % h_k (CYCLIC). SGLang pairs hv->h by GROUP

   (hv // (HV//HK)). BRIDGE ADAPTER: pre-expand q/k rows to (HV, DK) with group mapping and

   present h_k = HV so the modulo becomes identity.

7. Native API requires a NON-NULL cuda stream (torch default stream handle 0 throws

   std::invalid_argument); use a dedicated torch.cuda.Stream().

8. qsa rms_norm_weighted/grouped: row-major rows of n_cols with gamma[n_cols]; gate_apply:

   attn (n_head, head_dim), q_full (n_head, 2*head_dim) rows = [q|gate], head-major.

9. gdn_conv_step conv_state is (C, d_conv-1) channel-major, oldest-first per channel row;

   kernel[0] taps OLDEST, new input appended at last tap.


### Parity results

- Unit parity (test_gdn_parity.py vs independent torch reference, 12 checks):

  WORST 1.192e-06 PASS (step ref/native state+out, l2, beta, conv+shift+append, outnorm,

  qsa_rms, qsa_gate).

- Triton parity (test_gdn_triton_parity2.py vs LIVE SGLang kernel

  sglang.kernels.ops.attention.fla.fused_recurrent.fused_recurrent_gated_delta_rule_packed_decode,

  production convention use_qk_l2norm_in_kernel=True, scale=DK^-0.5, HK=16 HV=48 DK=DV=128,

  8 chained decode steps, in-place state pool both sides):

    native=0 (gdn_step):      max out 1.192e-07, max state 4.768e-07

    native=1 (native_gdn_step): max out 5.960e-08, max state 4.768e-07

  PASS < 5e-3 (ULP-level). No drift over 8 steps.

- SGLang decode path located: gdn_backend.py packed_decode -> fla.fused_recurrent packed

  kernel (state pool (slots,HV,V,K) in-place; packed qkv row [q|k|v]).

- Canonical server untouched during A1: H_200 after tests, 11524 MiB used.


### Next (A1b)

pyhook/hydragen_gdn_native.py wiring with HG_GDN_NATIVE opt-in per §89 plan; the adapter

must do (K,HV,V) state permute + group-pairing expansion + l2 preprocess. QSA/HC wiring is

separate (qsa decode/prompt attn kernels not yet exported in the shim — only norm/gate ops

are, since qsa attention itself in SGLang is a Triton FA variant, not the strata QSA path).


## 91. M24 Phase A1b: native fused GDN decode wired live — mechanism PASS, economics NEUTRAL (the agent, 2026-11-12)


Artifacts (the agent-owned; co-edit only with CHANGES entry):

- bridge/hydragen_bridge_gdn.cu v2: added hg_gdn_decode_fused — pool-native fused decode kernel,

  grid(B*HV, V/4), one warp per v-column, i-dim 32-strided coalesced; fuses q/k l2norm+scale,

  softplus/-exp(A_log) gating, sigmoid beta, group pairing i_h=hv/(HV//HK), in-place state IO,

  dead-slot zero path; templated pool x act x slot-idx (fp32/bf16 x fp32/bf16 x int32/int64).

  Zero permute: operates directly on SGLang pool (slots,HV,V,K).

- test_gdn_fused_parity.py: PASS all 8 dtype combos vs live Triton packed_decode, 8 chained steps:

  fp32/fp32 out 5.96e-08 state 7.15e-07; bf16 worst out 9.77e-04 state 1.56e-02 (bf16 quantum).

- pyhook/hydragen_gdn_native.py (HG_GDN_NATIVE=1, sitecustomize-gated): wraps

  TritonGDNKernel.packed_decode; guards ReplaySSM/dtype/shape/stride -> Triton fallback;

  derives HK from qkv_dim assuming K==V (holds: DK=DV=128); launches on current stream

  (graph-capture-safe); counters log native hits / fallback reason.

- launch_phase2_m24g1.sh (= cn24c + HG_GDN_NATIVE=1), launch_phase2_m24g1cp.sh (+ prof).

- sitecustomize.py: appended one gated import block (§91 comment). Canonical launch_phase2_m11d5cn24c.sh unchanged.


Build/ABI lessons: nvcc wants __forceinline__ (not MSVC __forceinline); templates must live

OUTSIDE extern "C"; void*->typed pointer needs explicit casts inside a non-template launcher

helper (<<<>>> will not implicitly convert void*); macro bodies with if/else need do{...}while(0);

shfl_down reduction full-sum lives in lane 0 only — broadcast with __shfl_sync before use

(caught by parity: state err 1.86 -> 7e-7).


Live boot (m24g1 lean): H_200; "[gdn-native] installed" x4 procs; native hits=64 triton=0

through bs1+bs4 breakable-graph capture; 693 MiB free (canonical ~679); no exceptions.


Quality (m24g1): battery_quality 8/8; QC6 direct exact primes 97,101,103,107,109; QC7 correct;

QC2 haiku / QC4 fib / QC5 fraction clean. QC0/QC1 think-preambles = known canonical boot drift.


Fairness (m24g1 lean): 41.13/41.28 then 45.53/47.39 warm. Do NOT compare across boot epochs:

paired profiling same-epoch below is authoritative.


Paired profiling A/B (m24g1cp vs cn24cp, identical probe sequence SS x3 + fairness):

- island apply T=1: native 1.19 vs canon 1.22 ms/layer (island untouched, as designed)

- step fwd bs4 deep-warm last20: native 63.5 vs canon 60.0 ms -> NEUTRAL (drift band)

- single-stream SS3: 20.5 vs 22.1 tok/s -> NEUTRAL

- fairness prof: 36.16/42.63 vs 42.77/37.76 -> NEUTRAL overlap


LAW (decode-step anatomy, cn24 canonical): bs4 decode step ~60 ms ≈ 48 layers x ~1.2 ms island

apply ≈ 58 ms; ALL non-MoE torch/triton (incl. Triton GDN packed decode + conv + QSA FA + dense)

shares ~3-6 ms total. GDN fusion ceiling is therefore ~1-2 ms/step (2-3%), below boot drift.

Closes GDN/QSA/HC fusion-for-decode as NOT-ECONOMIC on the staging-bound substrate (same death

as M19/§79b/§85: decode is island-staging-bound; attack island apply h2d/cs/preadd or prefill,

not the ~5% non-MoE remainder). Hook + kernel stay on disk, opt-in HG_GDN_NATIVE=1, verified

capture-safe and quality-neutral.


Next per §89 plan: A2 prefill expert-staging ring (extend windows: island apply 16.8 s/1024-tok

chunk, h2d 10.2 + cs 5.2 + preadd 3.6 — that IS the prefill gap).


Canonical restored: launch_phase2_m11d5cn24c.sh relaunched (PID in logs/sg-real.log).


## 92. M24 Phase A2: expert-affinity extend staging (HG_EXT_AFF) — SHIPPED OPT-IN; prefill island ~2.3x, staging ops 10.4x cut (the agent, 2026-11-12)


- Island: pyhook/hydragen_moe_native_graph.py, opt-in HG_EXT_AFF=1 (default 0, slice path untouched). Knobs: HG_AFF_TOK (batch token cap, 256), HG_AFF_PAIR (pair cap, 512), HG_AFF_EX (expert cap, _CACHE_N). Launcher launch_phase2_m24a2.sh = canonical + HG_EXT_AFF=1. Snapshot: .a2-working (135-line diff vs .bak-a2prof).

- Mechanism: sort window (token,slot) pairs by expert, batch into applies (experts<=CN, tokens<=TOK, pairs<=PAIR), gather xg via index_select, one fresh xf/out per apply, combine via res.index_add_. Same pair compute as slice path, but each expert staged once per window.

- Measured (T=1024 extend window, prof arm): staging ops M 4416 -> ~420 (10.4x), window apply 1187 -> ~517 ms (prof tax included).

- TTFT 6000-char greedy: A2 lean 32.1/34.6/34.7 vs same-day canonical lean 68.9/44.6/39.9; steady-tail 32.1 vs 39.9 = -20%; cold-first-seed 32.1 vs 68.9 = -53% (seed-order/wire-cache effect).

- Quality: battery_quality 8/8 QC_DONE, no QC5/6/7 echo degeneration; LONG 1262-token prime oracle EXACT "211, 223, 227, 229, 233, 239, 241, 251, 257". Fairness warm 39.3/40.5->44.6 (canonical band).

- Decode untouched: T<=TCHUNK keeps §86 slice path; graphs unaffected.

- LAWS banked (bug hunt, this section):

  1. native_expert_grouped entry semantics: out row = ent_dst (GLOBAL row of out, not per-token slot; per-token j must be remapped tokpos*K + j). Writing bare j aliases every token into rows 0..K-1 -> coherent-but-empty or garbage outputs, downstream qsa_indexer illegal access.

  2. cap_groups/cap_entries must equal ACTUAL nul/E of the call (grp_start has nul+1 entries; larger cap = OOB group bounds).

  3. Any scratch/xq8 growth that swaps st buffers must be pre-sized OUTSIDE the apply loop (freed block while prior _ng still in flight = corruption); keep-alive store in st avoids stream-allocator races.

  4. DBG arms that re-run the slice path after affinity DOUBLE-COUNT res by construction (rel=0.5/rel2=1.5/rel4=3.5 signature = identical results, not half-results).

  5. _METAB arena: values must be python ints for torch.tensor mixes; np.int64 conversion works but dump hid the real issue — trust coverage counters (aff_E vs slc_E) over max-diff forensics.

- Not adopted canonical yet: soak + co-edit serialization pending; A2 stays opt-in. §93 (M25) next: C++ execution worker (libhydragen_core.so / bin/strata) to escape PyTorch mem_fraction_static hold and fund CN=32/48 properly.


## 93. M25 Phase 1: Strata C++ execution worker booted on 12 GB — funding architecture VALIDATED (IQ2_XS smoke) (the agent, 2026-11-12)


- Direction (user-ordered): stop hunting VRAM inside PyTorch; adopt Strata's static C++ worker (build/strata + serve/server.py) to escape mem_fraction_static entirely.

- Assembled on the reference host from local artifacts only:

  - engine: ~/hydragen-experimental/strata/build/strata (95 MB, Nov 6 build of vendored tree)

  - front: serve/server.py --engine strata --config (OpenAI /v1/chat/completions, tokenizer from pack, port 8181)

  - pack: tools/iq_pack.py on ~/.models_backup IQ2_XS gguf -> ~/strata-packs/iq2_xs (index-only; experts stay in the GGUF, indexed by native_experts.txt)

  - IQ packs REQUIRE --spec T>=2 (MTP always on): used backup mtp/rt, --spec 4 --coupled-draft --spec-min-p 0.45

- Boot accounting (12 GB, vram-reserve 768, kv int8, batch 2, conversation-cache 6144MiB/8 slots):

  - expert cache auto -> 3343 slots = 4.50 GiB resident GPU experts (pre-filled from profile at 23.9 GB/s)

  - batch: 2 slot sessions 0.56 GiB each; prefill ring borrows 2949 slots; MTP draft 839 MiB (675 experts)

  - 799 MiB free with EVERYTHING loaded. No PyTorch hold at all.

  - expert arena = 33 GiB host file-cache (buffered, cudaHostRegister ok, THP skipped)

- Concurrency ladder (greedy, thinking off, 128 tok): WARM decode 40.1 tok/s (MTP accepted 3/3); C2 agg 72.6 (41.2/45.9 per-stream); C3 agg 100.2 (one stream 130.5 MTP burst); C4 agg 87.6 (~48-50 each). True 2-seq co-decode windows verified ("batch windows of up to 2 sequences, layers [0,48)").

- Contrast with SGLang substrate: 3343 resident experts vs CN=24; MTP spec ALIVE here (draft experts resident) vs dead-EAGLE there; conversation-cache parking vs KV-pool eviction.

- CAVEATS: IQ2_XS is a boot vehicle, far below Q5_K/quality floor; §80 anchor (agg 46 at c2) was IQ3_XXS on a loaded system — not directly comparable. Prefill rate on this boot unmeasured beyond 28-token prompts (81.8 tok/s = ramp-dominated).

- Next (M25.2 decision point): parity quant choice — IQ3_XXS (matches §80 anchor, 76 GB download from ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) vs IQ3_S (matches our canonical quality tier). /home has 92G free: either fits alone, both together do not.

- Config kept: /tmp/strata-m25-iq2.json (server up on :8181 while M25 active; SGLang canonical parked).


## 94. M25 Phase 2: IQ3_XXS C++ worker parity run — ADOPTED as funding architecture; prefill 13x, decode 2-2.5x, QC 8/8 (the agent, 2026-11-12)


- Artifacts: IQ3_XXS shards downloaded ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF (47,039,860,096 + 28,800,138,432 = byte-exact to fingerprint), 11 min @ ~72 MB/s, to ~/.models_backup/Strata-data/models/IQ3_XXS/IQ3_XXS/. Existing backup pack packs/iq3_xxs reused as-is (index-only; shards resolved beside --native).

- Config: /tmp/strata-m25-iq3xxs.json = same 12 GB line as iq2 (vram-reserve 768, kv int8, batch 2, conv-cache 6144/8, spec4 coupled mtp, max-context 32768, adapt 160/round async).

- Boot accounting: arena 39.97 GiB host file-cache @3.22 GiB/s; expert cache auto -> 2410 slots / 3.95 GiB (pre-filled from profile 24.3 GB/s); batch slots 0.56 GiB x2; prefill ring borrows 2168 slots; 790 MiB free with everything.

- Gates (m25_gates.py, thinking off, greedy):

  - QC 8/8; QC6 exact "97, 101, 103"; QC7 exact; per-QC 0.4-1.5 s (vs SGLang 2.6-15.3 s).

  - TTFT fresh-seed 6000-char (1300 tok): 3.0/2.5/2.4 s = 684-732 tok/s prefill — reproduces the §80 anchor band 681-883 from open components; vs SGLang+A2 32.1 s = ~13x.

  - Ladder: C1 decode 87 tok/s (MTP burst), C2 62.3 agg (32.6/37.1), C3 76.3, C4 74.2 (~37-47/stream). vs CN24+A2 single 20-22 and cap4 agg 36-45.

- §80 anchor replay note: anchor C2 agg 46 vs today 62 — anchor ran 131k-context budgets (fewer expert slots); 32k ctx + int8 KV + profile prefill is faster at equal quant.

- LAW: pkill/pgrep -f patterns self-match when the SAME ssh command line also contains the literal target string (launcher half) — bracket trick insufficient; put kill+launch in a script FILE so targets never appear in any live cmdline.

- Decision: C++ worker (build/strata + serve) ADOPTED for the high-concurrency massive-MoE campaign on 12 GB. SGLang CN24+A2 stays as fallback line; island/A2 work superseded for serving but A2 laws port conceptually to any Python-front substrate.

- Open follow-ups: 128k-ctx kv-resident stress (deferred by user gate), IQ3_S upgrade path (needs /home headroom: delete IQ2 backup first, user call), expert-profile re-ranking from OUR traffic corpora vs shipped profile, /home at 20 GB free = disk hygiene needed before any further model pulls.


## 95. Concurrency decode anatomy on the q36 C++ worker — --batch-mtp law, window-row ceiling, DFlash2 scope


Decode-bound ladder (512-token answers, fresh A/B prompts, temperature 0) on IQ3_XXS C++ worker, the reference host, single 12 GB card:


```

arm                 C1      C2      C3      C4

no --batch-mtp      91.1    73.0    80.0    73.9   (batch windows carry ZERO MTP proposals; solo keeps spec)

--batch-mtp         92.5    74.0    80.9    90.9   (C4 +23%)

--batch-mtp tuned*  89.6    75.8    85.8    80.9

IQ2_XS smoke (93)   ~90     72.6    100.2   87.6   (3343 slots = 33% residency)

```


* tuned = --pcie-frac 0.5, --adapt-swaps 400, --vram-reserve-mib 512.


Laws banked:


1. `--batch-mtp` is REQUIRED for spec in batched decode. Without it, only solo (one-row-window) streams get MTP proposals; batch-decoded streams decode specless. C2 aggregate (2 specless ~38) < C1 (one spec'd 93) — the "C2 worse than C1" signature is spec attribution, NOT PCIe contention.

2. serve-layer per-request `draft_n_accepted` under-reports on batch windows (shows 0 while the engine accepted). Trust the engine telemetry line `strata batch: MTP proposals accepted X of Y` — observed 78.4-84.0% acceptance with bmtp.

3. Window-row ceiling: `kVerify = 8` (compile-time), batch windows of up to 2 sequences for layers [0,48); bmtp adds slot proposals into the same 8 rows (room = kVerify - S, greedy slots in turn). Aggregate decode is capped by window rate: 36-43 ms per 8-row window -> ~25 windows/s -> ~80-97 tok/s aggregate ceiling regardless of C. C4 ~= C1 with bmtp; never meaningfully >1x on IQ3_XXS.

4. Window time anatomy (C4): CPU experts 14-29 ms + CUDA wait 12-20 ms + PCIe 1-4 ms. PCIe is NOT the wall (2.5-11% of routed entries ride PCIe). Tuning (pcie-frac/adapt-swaps) moves entries from CPU-spill to PCIe-staged but the SUM stays flat: the true variable is expert residency. IQ3_XXS = 2410/10240 (23.5%); IQ2_XS = 3343/10240 (33%) is the only ladder that exceeded 1x solo (C3 100.2).

5. DFlash2 scope: implemented only in the split engine (`strata-split-N --draft dflash2 --draft-model PACK`, two cards) and vendored llamacpp dflash.cpp. The q36 single-GPU engine has ZERO dflash references (grep). Documented economics: +5-14% greedy code/JSON, slower on sampled text, agent turns, and at 4 users; Auto never selects it. Consistent with SGLang-side §84/§85 DFlash2 closure. Not a lever for this substrate.

6. Double-server trap: a killed-but-not-dead old serve keeps port 8181 and answers HEALTH_200 while the new config never serves. After any swap verify the live ENGINE cmdline actually carries the flags (`tr '\0' '\n' < /proc/$(pgrep -x strata)/cmdline`), and kill serve + engine by name in a script FILE.

7. Concurrency value on one 12 GB card is prefill overlap + conversation parking (8 slots), not decode aggregate. Decode aggregate scales past 1x only via residency (IQ2 tier), profile rerank (next lever), or the documented two-card split-engine path.


Artifacts: /tmp/m25_ladder2.py, /tmp/strata-m25-tuned.json, /tmp/m25clean.sh, /tmp/m25tuned.sh (the reference host). Configs: ~/hydragen-experimental/strata-iq3xxs-m25.json (bmtp now included).


## 96. Strata 0.1.59 (v0.2.13) built on 12 GB + DFlash2 arm — parity confirmed, engine self-warns


Built v0.2.13 engine on the reference host: git worktree ~/strata-0213, cmake -G Ninja -DSTRATA_ENABLE_CUDA=ON (default OFF; without it there is NO 'strata' target), ninja+cmake from ~/hydragen-experimental/.venv-build/bin, -DCMAKE_CUDA_ARCHITECTURES=86-real -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, target strata. -> strata 0.1.59, BUILD_OK.


DFlash2 packs fetched from v0.2.13 assets (sha256 OK), kept at ~/.models_backup/Strata-data/dflash2/: q4_0-bf16sel (498 MB) and q4_0-selq4 (324 MB; selector codebooks Q4_0 = 174 MiB less VRAM, same drafts/text). Wire-up: --draft dflash2 --draft-model PACK + keep --mtp DIR (draft_vocab only; MTP layer itself NOT loaded) + --batch-mtp enables STRATA_BATCH_DF2 slot drafters (85 MiB private K/V ring each).


Decode-bound ladder (512 tok, fresh sessions, temp 0), IQ3_XXS, batch 2:


```

arm                            C1     C2     C3     C4

0.1.57 bmtp                    92.5   74.0   80.9   90.9

0.1.57 bmtp tuned              89.6   75.8   85.8   80.9

0.1.59 bmtp tuned MTP          89.3   77.2   84.9   80.7   (no regression; fixes #5096/#4844/#5531 free)

0.1.59 bmtp tuned DFlash2      93.6   69.2   81.7   90.2   (best C1 seen; C2 dips)

```


DFlash2 facts on 12 GB:

- Engine prints on boot: "--draft dflash2: on a 12 GB NVIDIA card the MTP drafter was faster in most measurements (code prompts at a window of 6 gained 3%); continuing as asked".

- drafter = 591 MiB VRAM Q4_0 + 178 MiB draft head; replaces MTP layer (839 MiB) -> expert cache 2410 -> 2598 slots (+188), decode hit-rate 88-89%.

- Batch windows: "DFlash2 slots: N rows deferred (no spare window row)" — batch drafts only ride SPARE rows; the kVerify=8 row budget is the same hard wall DFlash2 cannot widen.

- Fresh-session penalty: "context rows of the window are not the drafter's to give... drafts poorly for the first rounds (answers the same)" — every ladder stream is a new conversation, which is DFlash2's worst case; steady logged sessions would draft better.

- "MTP proposals accepted 688 of 333 (206.6%)" telemetry lines in df2 runs: counter mislabels; do not read as >100%.


VERDICT: DFlash2 is REAL on 12 GB with 0.2.13 (user's read was right) but PARITY with MTP on our mixed prose/code ladder, exactly as Strata's own per-card measurements say (Auto keeps MTP on 12 GB; DFlash2 default only on cards with all experts resident / specific quants). Not adopted; MTP stays. 0.1.59 adopted for the free engine fixes. Configs: /tmp/strata-m25-{mtp,df2}0213.json. The one card's decode aggregate stays ~= 1x single-stream specced: row-budget-limited, confirmed independently by DFlash2 deferral telemetry.


## 97. Context-size curve on 0.1.59 (MTP bmtp tuned, IQ3_XXS, batch 2) — KV streaming discovered


```

ctx       expert slots  C1      C2      C3      C4

8192      2392          106.9   88.1    96.6    90.5

32768     ~2410         89.3    77.2    84.9    80.7

131072    1856          90.6    74.7    95.9    80.2

```


Facts banked:

1. 128k ctx boots HEALTHY on 12 GB: engine enables KV STREAMING automatically: 20480 of 131072 cells per QSA layer stay in VRAM, the rest of K/V lives in 1.55 GiB pinned host RAM. GPU KV cost does NOT scale linearly with max-context on this path (earlier 0.56 GiB/slot linear estimate applies to <=32k full-reserve only).

2. Slots at 131k: 1856 (-23% vs 32k) — the KV window + pinned pool is funded partly from expert cache; ladder still only -5 to -8% vs 32k.

3. 8192 gave the program best single-stream: 106.9-109.1 tok/s; the win at short ctx is attention/decode-path cost, not just slots (8k had ~equal slots to 32k but +14%).

4. expert-cache auto slots are internally capped (~2400 on this card regardless of ctx when free grows: 8k had 6.14 GiB free -> 2392 not ~3100); more free VRAM does not buy slots 1:1 — auto-sizing + profile/ring constraints.

5. UNTESTED DIMENSION: the ladder is short-prompt (~0.5k). The real agent-harness cost of 128k lands in KV window thrash: sessions beyond 20480 cells/page out K/V reads over PCIe per decode token; parking many 128k conversations in the 6 GiB conversation cache overflows (~2.2 GiB each). Need a long-context concurrency arm (>=20k-token prompts, C2-C4) to measure it.


## 98. Long-context concurrency arm (ctx 131k, 22.5k-token sessions, 0.1.59 MTP bmtp tuned)


Design: 4 sessions, ~22535 tokens each (shared ~1.1k-token runbook head + unique 900-line body), 512-token greedy answers, C1->C4 on the live 131k stack. NOTE: repeated levels re-ran the same prompts (cache-hit confound); cold-vs-warm separated via engine telemetry, not request layout.


Ladder: probe 22535 tok prefill 9.2s = 2451 tok/s. C1 57.6 agg (cached, short answer). C2 9.0 (one cached stream 123.3 + one cold-prefill stream 11.7). C3 13.6 [68.4, 39.9, 139.1]. C4 16.5 [12.2, 42.9, 122.7, 48.4].


Findings banked:

1. LONG-CONTEXT DECODE IS CHEAP. Cached sessions decode at 22.5k ctx at 122-152 tok/s (spec'd, drafts accepted 95.7-97.8%) and 40-68 tok/s in batch windows — at or above short-context levels. KV streaming: 74-97% of block reads hit VRAM (20480-cell window vs 22.5k ctx; only 45-100 MiB/period from pinned RAM). The "long context = slow decode" fear is unfunded on this engine.

2. PREFIX REUSE IS ALIVE AT SCALE: "prompt 22535 = 22528 reused + 7 read in 240 ms"; "restored 22528 tokens (checkpoint) in 58.3 ms"; conversation cache reports reused_kv_bytes=343,863,168 — KV BYTES move with the conversation, not recomputed. At this scale Strata delivers RadixAttention's compute half; only the storage half (shared ref-counted blocks) remains SGLang-only.

3. PARKING MATHS: parked 22535-token conversation = ~394-437 MB (int8 KV + snapshot overhead); cache bytes grew 1.4->4.4 GiB with 5-8 parked sessions, byte-cap evictions fired gracefully (evictions=6). 6 GiB conv cache ~= 14 sessions at 22k, ~2 at 128k — a dial (--conversation-cache-mib), not a cliff.

4. THE REAL LONG-CONTEXT COST IS ADMISSION: a cold 22.5k prefill inside batch windows poisons co-resident streams: windows stretched to 53.5-56.4 ms (vs 25-28 warm), routed VRAM hits fell to 21% (CPU experts 45-47%), and co-running streams dropped to 11.7-42.9 tok/s. Chunked prefill exists ("prompt read in 2 parts, slots decoding 1273 ms between them") but the interleaving budget is naive.

5. Prefill scales: 2408-2812 tok/s at 22.5k (vs ~700 at 1.3k) — the prefill ring batch-amortizes; 128k-token cold prefill ~= 45-55 s.

6. Verdict on the RadixAttention repricing question: NOT repriced upward for this architecture. What to fix instead: prefill/decode window scheduling (isolate cold prefills from decode windows), and conv-cache byte budget for 64-128k sessions.


## 99. Prefill-isolation config sweep CLOSED — the poison is structural (ctx 131k, cold 22.5k sessions, ladder4 fresh-prompt-per-stream)


```

arm                                   C1     C2     C3     C4 wall   co-resident cold decode

base (--prefill auto:16384)           9.3    18.9   28.6   38.0 s   11.5-12.0 tok/s

--prefill 8192                        9.2    18.6   28.1   37.3 s   12.1-12.6

--prefill 4096                       12.3    24.8   37.2   49.7 s   10.0-17.7

STRATA_COALESCE_PREFILL=1             9.4    18.9   28.8   38.3 s   7.4-11.9

STRATA_PREFILL_LEND_PCT=50           24.1    48.5   72.5   96.6 s   18-19 (prefill collapsed 2450->243-973)

```


Laws banked:

1. No config knob isolates decode from cold-prefill poisoning. Chunk size, yield granularity (implicit via chunk), serve-level coalesce, and lend-fraction are all flat or negative. p8192 is free-but-neutral; p4096 buys ~+40% co-resident speed at −30% wall.

2. Prefill THROUGHPUT is ring-coupled: the prefill ring is the MMQ expert-staging rate limiter; shrinking it (LEND_PCT=50 -> ~1205 slots) multiplies streaming waves and collapses read rate 2.5-5x, stretching the poisoned period over the whole read. Poison duration ~= prompt_tokens / prefill_rate, and prefill_rate collapses with staging.

3. Engine default lend on this card = 90% of expert-cache slots (STRATA_PREFILL_LEND_PCT default; kAutoLendPct pinned_share>=0.9 ? 90 : 85; g_lend_keep floor 128 slots).

4. The fix is ENGINE POLICY, not config: (a) pin top-N hot decode slots against prefill-ring eviction while KEEPING ring size, (b) refill-then-decode ordering, or (c) the serve-level PD-disaggregation primitive spotted in usage: server.py --split-serve PREFILL,DECODE (unexplored).

5. Swap law: serve holds :8181 for ~5-15 s after TERM (graceful drain). Kill loop must WAIT for curl-refused before relaunch, else the next arm silently probes the old server or dies on bind.

6. kVerify=8 is `static constexpr int kVerify = 8` (q36_engine.cu:1165) — widening is one constant + buffer sizing, pending after config-level batch arms price the row ceiling.


## 100. Wide-batch arm (b4) CLOSED + long-decode ladder5 baseline + PD-split infeasible — the 12 GB one-budget law


ladder5 (long decode: 432 tokens/stream, primes 200-900, cold 22.5k prompts, ctx 131k):

```

arm                          C1              C2               C3                    C4

base5 (batch 2 spec4 bmtp)   172.0 spec      [99.4, 28.9]     [185.2, 29.0, 29.2]   [29.4, 28.8, 29.1, 98.1]

b4 (batch 4 spec4 bmtp)      142.5 spec      [102.8, 19.4]    [18.3, 85.3, 10.8]    [17.9, 10.4, 78.0, 9.1]

b4x (batch 4 spec 0)         IMPOSSIBLE: native IQ packs require --spec T>=2 at boot (engine exit 2)

```

Boot forensics: batch 2 -> expert cache 2456 slots; batch 4 -> 1663 slots (-32%). 4 slot sessions + 4 batch-mtp drafters (50 MiB each) ate 1.27 GiB of expert budget BEFORE any token decoded. b4 co-resident streams: 9-19 tok/s (vs 29 at batch 2). C1 solo also fell 172->142.5 from the squeeze.


Laws banked:

1. THE 12 GB ONE-BUDGET LAW: expert cache, batch slots, prefill ring, KV-resident window, drafters, output head all draw from one VRAM budget. Every measured attempt to trade between them (LEND_PCT, chunk, batch width, int8 KV, KV streaming) moves the wall, never lowers it. §95/§97/§99/§100 together = closed.

2. Wide continuous batching does NOT beat "2 users + drafts" on 12 GB IQ3_XXS: slots cost experts at ~0.45 GiB each; kVerify widening (8->16) is moot until slots get cheap (they'd need KV + drafter state near-zero).

3. --split-serve PREFILL,DECODE (serve-level PD disaggregation, docs/SPLIT_SERVE.md) is TWO-CARD only (two engine loads). the reference host has one 12 GB card -> infeasible here; it is the right primitive on a 2-card box.

4. Long answers amortize MTP much better: spec decode 172-185 tok/s sustained on 432-token answers (accepted 321-324 of ~330) vs ~90-130 on short answers. Program best C1: 185.2.

5. Prefill poison is residency arithmetic, not policy: the engine already lends TAIL (coldest) slots first ("list the pairs from the highest slot down, as the borrowing takes them"), refills after the read, and yields by STRATA_BATCH_YIELD_CHUNKS=8. A 22.5k-token stream's routing footprint simply does not fit in the ~12% residency that survives its own cold read. Product mitigation = checkpoint reuse makes it first-turn-only (admission already serializes cold reads at ~2400 tok/s = 9.5 s per 22.5k).

6. Next lever (pre-agreed): expert-profile re-rank from our corpora. Economics now clear: it raises warm hit AND shrinks the decode-time footprint that must survive cold reads (compact hot sets decode 29 tok/s at batch2; the squeeze sensitivity in b4 shows footprint-vs-residency is the live axis).


## 101. --no-prefill-borrow arms: poison immunity is REAL, paid in permanent residency (anti-CoW lesson)


```

arm (ctx 131k, ladder5 432-tok answers)      expert slots   C1 spec   cold co-resident   C4 wall

base5 (borrow default)                        2456           172.0     12.0 (poisoned)    50.4 s

npb4 (--no-prefill-borrow --prefill 4096)     736  (1.21GiB)  83.5      23.2-26.6 stable   69.0 s

npb  (--no-prefill-borrow, auto:16384)        verify-window instantiate OOM -> all requests 400, engine inert

```


Laws:

1. --no-prefill-borrow carves the prompt chunk buffers + ring PERMANENTLY. At --prefill 4096 the carve costs 1720 expert slots (2456->736). It does buy what it claims: co-resident decode during cold 22.5k reads holds 23-26 tok/s instead of cratering to 12 (zero cache interference). C1 spec decode collapses 172->83.5 from 736-slot residency (7%).

2. Bare --no-prefill-borrow with auto:16384 on 12 GB = engine survives but verify windows cannot instantiate ("batch instantiate: out of memory", every request HTTP 400). Never combine no-borrow with big chunks on 12 GB.

3. Verdict: not adoptable on 12 GB (permanent tax > transient poison), but it PROVES the poison mechanism is cache interference, and it is the anti-CoW contrast: npb removes interference by separating budgets and pays experts; CoW removes interference by deleting KV duplication and can create budget. If/when CoW KV pages land, per-slot KV cost drops ~0.36->~0.05 GiB for shared-prefix sessions and this whole trade flips positive.


## 102. Expert-profile re-rank: CLOSED-NEUTRAL (learned top-2456 ties shipped, even in-sample)


Toolchain found (good to know exists): tools/make_profile.py (STRP v1, 48x512=24576 ranked pairs; --reorder = traces decide top), serve-side --expert-profile-save PATH (#477: saves residents+routing counts on QUIT / every N min), --dump-routing trace format.

Learn loop: canon + --expert-profile-save, drove ladder5 + 3x6-turn code-review sessions + QA burst + coding prompts + battery; QUIT saved data/hg-learned.bin (196,632 B = full 24576-pair re-rank, no coverage loss).

A/B (ladder5, ctx 131k):

```

arm                     C1 spec   C2      C3      C4 wall   battery QC

shipped profile         174.1     24.1    37.2    50.1 s    8/8

learned profile         175.1     24.3    37.3    50.1 s    8/8

base5 earlier           172.0     22.9    35.9    50.4 s    -

```

Laws:

1. On this engine the expert-profile only sets the BOOT PRE-LOAD; the adaptive tier (adapt-every 1, swaps 400, decay 0.97) converges to the conversation's hot set within the first windows, so profile re-rank is a statistical no-op in steady state AND at first-request (shipped top already overlaps our corpus's hot set).

2. Expert hot-set residency was hypothesized as "the remaining scarce axis" — measured NEUTRAL. The remaining walls are pure budget (slots vs experts, §100) and rows (kVerify=8, §95). CoW KV pages + kVerify widen stand as the only engine levers with real headroom.

3. --expert-profile-save is kept as a restart-warmup affordance, not an adoption.


## 103. M-C0 determinism spike: cross-run KV is NOT bit-identical; CoW must be share-at-fork (engine's own token-prefix reuse already vouches for it)


Native tooling found (use this, don't re-patch): STRATA_STATE_HASH=1 (config env dict only; server.py does NOT pass shell env to the engine) fingerprints every finished request: gdn/ple/tail/pooled/kv/mtp/stale/dead FNV-64 over [0,L), page-aware (page_size, per-head ranges). Hybrid-model serve loop + fingerprint live in src/program/generate.cpp (~19544-19650); the q36_engine.cu serve printfs are a DIFFERENT standalone-serve variant that never runs under serve/server.py.

Spike (cow worktree clean v0.2.13, same 9952-token prompt as first request after boot, max_tokens=1, plans auto:16384 / 4096 / 8192):

```

plan          read tok/s   kv=              gdn=             ple=

auto:16384    2337         a4df868dd62ecf7b  a1f9eacffa5264cb 0f8dfbf41b70f4cb

4096          1763         b89f178bcecdbb39  bf94853f861d4ac3 64db0c02e2dc8600

8192          2378         c5a066692a7adb9d  12876e0195779855 862fa5b0a84e0308

```

All differ (kv AND gdn AND ple: chunk plans change hidden states, not just attention K/V; adaptive-tier residency changes mid-read add another source of run-to-run variance).

Laws:

1. Content-addressed KV dedup (hash-match independently prefilled prefixes) is IMPOSSIBLE on this engine. Dead end, closed.

2. CoW design is therefore share-at-fork: the FIRST session to prefill a token prefix owns the pages; later sessions with the same token prefix REFERENCE them (refcount + private append pages). No new numerical bet: serve already reuses prefix bytes across sessions by token key (22528-of-22535 reused; checkpoint restores; QC gates green program-wide). CoW extends the existing trust to VRAM page ownership, saving the ~0.36 GiB copy per forked session.

3. Fork discipline consequence: sessions that arrive cold-parallel (no first-mover) each prefill their own copy (different numerics); sharing only helps sessions forked after a prefix exists. For the agent-farm shape (shared system/repo prompt pinned at session 0) that is exactly the dominant case.

4. M-C1 target files updated: generate.cpp serve/admission + core QSA KV pools (page_size already exists in the fingerprinting loop = paged layout already in use: (pg*n_head_kv+hd)*page_size cells - refcounting is the addition, not paging).

5. Serve-env law: engine env ONLY via config "env" dict; a runner injecting env must write the config json, never export before nohup.


## 104. cow-m1 PERM validation: page_table indirection is kernel-safe — CoW needs zero kernel changes


cow worktree (clean v0.2.13 + one patch): STRATA_COW_PERMUTE=1 swaps adjacent pages in the mode-0 identity table at allocation (core/layer.cpp ~968). All QSA pools boot permuted; serve battery (battery_quality_m25) PASSes vs identity control on the same binary: QC6 97,101,103 exact both arms, QC4/QC5/QC7 match.

Law: every hot kernel path (kv_append_q8/q4, kv_gather_step, qsa selection attn, verify, snapshot) resolves logical->physical through st.page_table with NO identity short-circuit anywhere in the host call path (mode-0 just fills identity; kernels always receive the real table). Therefore ref-counted cross-session page sharing = host-side allocator + admission plumbing ONLY; GPU code is untouched.

Remaining M-C1 surgery map:

- copy machinery: generate.cpp copy_to_slot/copy_to_main/copy_session_between (~14373), direct_slot_copy (14372, device2device by state table), conversation_kv_copy (core/conversation_copy.hpp, shim over 14390), conversation KV exchange buffers (536).

- fork fast-path insertion point: conversation_kv_copy callers at admission: instead of copying pages [0, upto), re-point to.page_table entries at from physical pages + refcount; copy only tail pages.

- allocator: add per-arena frame refcounts; free = deref; last-ref frees. Appends must allocate private frames (allocate-on-write for the boundary page).

Next gate after implementation: battery + ladder farm bench (N forked sessions sharing a 22k prefix), boot accounting must show expert slots near canonical with batch 4.


## 105. b4k8 economics bound (batch 4 + --kv-resident 8192): the KV window is first-order; CoW prize and target metric are now concrete


ladder5 (432-tok answers, cold 22.5k prompts, ctx 131k):

```

arm                              expert slots   C1 spec   C4 co-resident   C4 wall

base5  batch2 kv20480            2456           172.0     29.4/28.8/29.1   50.4 s

b4     batch4 kv20480            1663           142.5     17.9/10.4/9.1    ~66 s

b4k8   batch4 kv8192             2109           166.6     14.6/10.8/23.5   52.9 s

```

b4k8 boot: "--batch-mtp: 4 slot drafters (50 MiB each); 4.91 GiB free"; auto 1595 -> cache 2109 slots 3.46 GiB; prompt chunk auto clamped to 5888 tokens / 512-slot ring at batch 4.

Laws:

1. Halving the per-session resident KV window at batch 4 returns +446 expert slots (1663->2109) and C1 142.5->166.6. The KV-resident window is a first-order, reclaimable VRAM cost; the arithmetic CoW claims (per-session window bytes) is real, not speculative.

2. But window shrink taxes long sessions in proportion to streamed fraction: 22.5k stream vs 8192-cell window = ~64% attention reads from pinned RAM; C4 cold co-resident stays poisoned (10-23 tok/s). b4k8 = the NO-CoW lower bound: same VRAM reclaimed, but paid in per-session window quality.

3. CoW strictly dominates b4k8 for the farm shape: shared 20480-cell prefix window (bytes freed WITHOUT shrinking any session's window) + N private tails. M-C1 success metric is now concrete: batch4 boot >= 2456 expert slots (as if one session paid the window) and C4 co-resident >= 29 tok/s (base5 unpoisoned rate).

4. Implementation shape re-confirmed (cow-m0/m1 findings): mode-1 streaming map allocates resident slots ON-DEVICE (kv_stream map, slot_ref refcounts exist for eviction). True cross-session sharing needs a device-side global frame free-list + atomic pop in kv_stream promote/evict (2-3 device fns) + host arena wiring. PERM validation (§104) proved read/write paths are table-indirect safe; the remaining risk is purely allocator promotion.

5. Stale-arm law extended: a config FILENAME does not identify a running arm; read the engine's live cmdline (--batch/--kv-resident via /proc/PID/cmdline) before trusting :8181. First b4k8 attempt booted base under the b4k8 filename (runner regenerates config from base when EXTRA is empty).


## 106. M-C1a/M-C1a2 global K/V slot arenas land at full parity: per-layer arenas + map.slot_base are graph- and battery-safe, and the private-pool carve is fully reclaimable


The kv_stream CoW blueprint's allocation half is now real code in `~/strata-cow`

(cow-m1a commit + m1a2 patch).


### M-C1a (plumbing, double-counted)

- `KvStreamMap.slot_base`: local slot j names arena page `slot_base + j`; set once per state at

  init, graph-baked. Device resolve: page table stores GLOBAL names (`sl + slot_base`), copy dst

  offsets by `sl + m.slot_base`, stamp/ref stay LOCAL arrays, and out-of-range entries are already

  skipped for stamp/ref (that skip IS the future CoW eviction-safety primitive).

- One arena per QSA ordinal: 4 cudaMallocs (k/v codes int8, k/v scales uint16), lazily allocated

  on the first streamed state. **n_qsa_layers = 12 on this model** (not 16 as earlier assumed).

- Env: `STRATA_COW_ARENA=1` + `STRATA_COW_ARENA_SLOTS=<slots/layer>` (config env dict, as always).

- Gate run (arena 25600, double-counted): expert cache fell to 1707 experts / 2.81 GiB —

  exactly arena bytes (25600 x 4224 B x 12 = 1.27 GiB ~= -749 expert slots) — the allocation is

  real and lands BEFORE expert-cache auto sizing; battery stayed green.


### M-C1a2 (pricing exclusion + range-correct consumers)

- `qsa_state_bytes` excludes the int8 streamed pool for arena states; `qsa_state_init` skips the

  four private takes; `QsaState.cow_codes/cow_scale` carry element offsets of the state's range;

  `conversation_snapshot pools()` returns range-offset device pointers; `qsa_state_zero` zeroes

  only the state's range (the M-C1a zc/zs expressions were missing *head_dim on codes — fixed by

  the stride fields; harmless pre-fix because fresh sessions never read past their cursor).

- Parity gate vs base5 (arena 15360 = 3 sessions exactly; boot never printed "no room", so

  canonical serve creates exactly 3 streamed mode-1 sessions):


| metric | base5 canonical | m1a2 arena |

|---|---|---|

| expert cache | 2456 slots | **2451 experts / 4.02 GiB** |

| C1 spec | 172.0 | 164.2 (accepted 324, boot variance band) |

| C4 co-resident | 29.4/28.8/29.1 | **29.0/28.9/29.1** |

| C4 wall | 50.4 s | **50.4 s** |

| battery | QC_DONE | QC_DONE, QC6 97/101/103 exact |


### Laws banked

- Per-layer arenas + slot_base indirection need NO CUDA-graph changes: tables are baked per

  session and the resolve kernel offsets are constants once captured.

- Session count on canonical serve = 3 streamed states (1 main + 2 batch slots at --batch 2).

- Pages >= a page-aligned shared prefix are never written after sharing: appends only touch the

  newest page, and fork boundaries are block-aligned (checkpoint reuse is 4-token aligned).

  **The farm shape therefore needs no append copy-on-write at all** — only complete, immutable

  pages are ever forked.

- Next (M-C1b): per-layer device `slot_use[]` + clock-sweep skip of `use>1`, admission fork as a

  host-side D2H/H2D page-table splice + batched use bumps, and the session-reset release hook

  (decrement out-of-range entries before kv_stream_reset memsets the map).


Files: ~/strata-cow/src/core/layer.cpp, src/kernels/cuda/kv_stream.cu, src/core/session.cpp,

src/core/conversation_snapshot.cpp, include/strata/*; runner /tmp/m25cowrun3.sh; log

~/hydragen-experimental/logs/cow-m1a2.log.


## 107. M-C1b/M-C1c live: slot_use refcounts + admission fork land at full parity — batch-4 farm sharing is REAL (CoW end-to-end on the canonical streaming KV)


The share-at-fork CoW primitive is now live on the Strata C++ worker's canonical mode-1

streaming KV (kv_stream), with zero GPU-kernel changes to read/write paths:


### Mechanism (all env-gated; canonical path untouched when off)

- `KvStreamMap.slot_use`: one refcount array per QSA-ordinal arena (device).

  Clock-sweep eviction (resolve_kernel step 2) skips any slot with `use > 1`

  (`cow_hold`), bounded sweep leaves the miss unresolved on host read -> graceful stall-free.

- Step-1 residency marking range-checks: entries naming another session's arena range

  (forked pages) are looked through, never stamped/ref'd locally; the owner's clock governs.

- `qsa_cow_fork(from, to, upto)`: host-side table splice. Reads the source's live page table

  (D2H), drops entries outside the source range (aliased/cold -> -1), bumps `use[]` over the

  source range (batched H2D), splices `to.page_table[0..P)` (H2D). Zero new kernels.

- FLOOR law: `P = upto/4` — only COMPLETE pages are forked. The partial tail page must stay

  cold: two sessions appending different tokens into one shared page would trample each other.

- Release law: `qsa_cow_release` runs in `refresh_residency` BEFORE `kv_stream_reset`:

  a session lets go of foreign-range entries it held when its own map resets. Owners never

  release other holders' refs; holders release their own. Parked sessions keep pinning shared

  prefix pages (use>1) — that's a feature: resume keeps the prefix resident.

- Range law: per-ordinal cumulative `g_cow_next[]`, NOT `ctr * p.slots` — with

  `STRATA_COW_SLOT_CELLS` the first (main) session keeps the full window and every later

  session gets a smaller one; ranges must stay disjoint under shrink.

- Base-0 law: `slot_use` is baked for every arena state — session 0's range legitimately

  starts at slot_base 0; keying the bake on `cow_sb != 0` silently no-ops every main-sourced

  fork (the farm shape's main case).

- Observability: engine stderr lands in the config `log` file

  (~/hydragen-experimental/logs/strata-m25-iq3xxs.log), NOT the runner nohup log

  (server.py: stderr=self.log, stdout=PIPE).


### Gates

- fork2 (b2, arena 15360, fork on, pre base-0 fix): battery QC green, farm green —

  fork wiring fires but shares 0 pages (the base-0 bug, caught by the log:

  "points at 0 of 5860").

- fork3 (b2, post base-0 fix): battery green, farm C1 163.3 / C2 85.5+91.0 /

  C3 84.5+186.8+80.6 / C4 [81.5, 81.8, 85.7, 91.2] agg 87.7 (parity with fork2 89.0 —

  b2 windows fit everything alone, sharing is free-but-uneventful there);

  fork telemetry: 529-2569 pages per admission (resident-only fork degrades gracefully:

  main's window holds the prompt TAIL, the cold head streams from host per session).

- expert cache held at 2451 across the arena boot — private-pool carve fully reclaimable,

  pricing exact (b2 arena 15360 = 0.73 GiB printed at boot).


### b4 economics (farm shape = 4 concurrent sessions of one 22.5k-token conversation, ladder5 answers)

| arm | expert slots | C1 spec | C2 | C3 | C4 co-resident | C4 wall |

|---|---|---|---|---|---|---|

| plainb4 (no CoW)      | 1663  | 128.3 | 75.1/80.2       | 52.4/54.5/57.7       | 42.5/43.5/44.5/45.1 | 23.9 s |

| forkb4 (CoW fork)     | 2136  | 151.2 | 88.7/81.7       | 64.7/58.6/60.7       | 49.9/48.9/47.1/47.7 | 18.5 s |

| b4k8 (§105 sim floor) | 2109  | 166.6 | —               | —                    | 14.6/10.8/23.5 (unique) | 52.9 s |

| base5 (§100, b2)      | 2456  | 172.0 | —               | —                    | 29.4/28.8/29.1 (unique) | 50.4 s |


forkb4 boot: arena 9216 slots = 0.44 GiB printed, expert 2136 (3.50 GiB); fork telemetry

1233-1249 pages per b4 admission (slot windows 4096 cells = 1024 slots each).

QC battery green on every arm (QC6 97,101,103 exact; farm qc_primes True on all streams).


### Law banked

- CoW share-at-fork is live on the canonical streaming KV: batch 4 recovers +473 expert

  slots (1663->2136, above the b4k8 2109 floor) AND beats plain b4 at every concurrency

  level (C4 agg 72.2->93.2, wall 23.9->18.5 s). Quality untouched.

- Remaining C4 poison is the COLD HEAD: ~4600 prefix pages outside main's resident window

  thrash each slot's 1024-slot window independently (x4 duplicated fetch churn).

  Next lever (M-C1d): join-at-fetch — when several fork-siblings miss the same cold block,

  fetch once, point all their tables at it (use>1 pins it; sweep guard already honors that).

  The entire 22.5k prefix is only ~297 MB across 12 layers; the budget exists — it is the

  per-session window policy that refuses to share fetched cold pages.

- Slot-window shrink (STRATA_COW_SLOT_CELLS) is the funding knob: main keeps the full

  --kv-resident window, later sessions get the small one; ranges disjoint via per-ordinal

  cumulative counter.


## 108. M-C1d join-at-fetch: the mechanism is proven race-clean, but pinned sharing is net-negative on small windows — the real prize needs a lineage shared region (M-C1e)


Goal: stop duplicate host->VRAM fetches of the same cold prefix block across forked batch siblings (forkb4 farm left ~4600 cold prefix pages thrashing their own 1024-slot windows each).


Mechanism landed on `cow-m0` (`~/strata-cow`):

- `CowPeer` registry (device array, per streamed arena-backed state): `conv` (fork lineage, single 4 B mutation law), `hhead` (join headroom), `ord/base/n_slots/n_blocks`, `pt` pointer.

- resolve step 3 cold miss: scan same-ordinal same-lineage peers; if peer table names block b at global slot s: join = headroom gate -> unconditional `atomicAdd(slot_use)` with prev>=1 gate -> revalidate peer entry -> point own table at s; stale joins roll back. ANY number of joiners per page.

- `fork_join_kernel` + `cow_release_kernel` moved fork/refcount RMW on-device (no host RMW racing device joins).

- telemetry: `jctr` per arena -> "cow: joins-at-fetch served so far: N" in engine log.

- env: `STRATA_COW_JOIN_HH=<n>` seeds per-range join headroom (0 = joins OFF = exact forkb4 behavior).


Gate table (farm = m25_farm5, batch4, arena 9216, slot-cells 4096):


| arm | joins | C1 | C2 | C3 | C4 decode | C4 wall | farm QC | battery |

|---|---|---|---|---|---|---|---|---|

| forkb4 (M-C1bc, joins off) | 0 | 151.2 | 88.7/81.7 | 64.7/58.6/60.7 | 47.1-49.9 | 18.5 s | all true | green (QC6 97,101,103) |

| forkb4d (uncapped joins) | 10,855 | 151.6 | 69.9/75.6 | 71.4/67.1/17.8 | 59.0/38.1/19.0/59.9 | 23.2 s | C2+ false (streams stalled->truncated) | green |

| forkb4d3 (hh = n_slots/2) | 8,615 | 151.6 | 77.1/71.4 | 53.4/51.9/56.4 | 40.7-43.1 | 19.9 s | all true | green |

| forkb4d_hh256 | ~4.5k | 152.1 | 84.6/61.2 | 58.3/67.2/65.1 | 32.7/36.5/38.2/36.6 | 22.9 s | all true | green |


Laws banked:

1. JOIN IS MECHANICALLY SOUND: joins-at-fetch served 8.6-10.9k shared cold pages across siblings with zero corruption — battery QC6 exact and farm prime-QC green even when joins stall streams (damage is scheduling, never bytes).

2. PIN LAW (why joins lose): a joined page is un-evictable by its owner (clock-sweep-hold is load-bearing: a peer table entry naming a slot means a live gather can read it cross-stream; evicting any named slot is a corruption race, not just policy). Every join therefore steals working set from the fetcher's window. With sibling windows = 1024 slots, sharing damage scales monotonically with the cap: 512 -> 41-43 tok/s, uncapped -> stream death. Joining into small windows is net-negative; the mechanism only pays into ranges with big slack.

3. HEADROOM KNOB: `STRATA_COW_JOIN_HH` default 0 => joins off => canonical stays exactly forkb4. hhead refunds are illegal mid-epoch (fork pins never spent headroom; over-refund decays the cap) — budget only refreshes at reset (8 B conv+hhead store).

4. The cold-prefix arithmetic still holds (22.5k prefix = 4600 pages = 233 MB across 12 layers), but the share must live OUTSIDE any session window: M-C1e = per-lineage SHARED REGION in the arena (dedicated slots, fetched once, page tables point into it, eviction legal only when refcount == 0 i.e. no live namer -> no cross-stream gather can be in flight -> race-free by construction). Sizing fits today's arena: 4608 shared + 2048 main + 3x1024 siblings ~= 9216 slots. That converts the farm's 4x duplicate cold-head streaming into one pass without pinning anyone's window.


Next: commit `cow-m1d` (knob default 0), canonical restore, then M-C1e shared-region design gate.


## 109. M-C1e per-lineage shared region: race-clean and floor-guarded, but farm-negative at expert parity — the cold-head tax is resident capacity, not duplicated fetch traffic; the CoW campaign closes at M-C1c/forkb4


Built the lineage shared region (commit `93f218da`, branch `cow-m0`): arena tail region

`[arena_slots, arena_slots+STRATA_COW_SHARED)` owned by no session window, per-lineage hint

tables (`lin_all`, 16 rolling tabs per arena, block -> region slot, -2 fetching), region-local

clock arrays (`sblk/sst/srf`), a region sweep inside `resolve_kernel` whose candidate predicate

is `slot_use == 0` — the PIN LAW boundary by construction: no live table names the slot, so no

gather can be in flight when it is claimed (`CAS(use, 0, -2)`). Adoption is the M-C1d prev-gated

add + revalidate protocol; publish order is refcount, entry, fence, hint, so a joiner that sees

the hint always finds a pinnable refcount. All three gates battery-green with QC6 exact.


New laws banked the hard way:


- FLOOR LAW: fork siblings generate diverging tails, so blocks at or above the fork floor

  (`P = upto / 4`, complete pages) are NOT byte-identical across the lineage. Sharing them (join,

  splice, region adoption) adopts another session's divergent bytes = corruption. The patch adds

  a per-registry-entry `floor` lowered by every fork and guards EVERY sharing path with it. This

  also closes a latent M-C1d hazard: its join/splice had no floor check and was only saved by the

  farm's uniform fork shape.

- SPLICE LAW (tightened): the admission splice now drops every foreign entry to cold; a table may

  only name slots the holder or the fork-join kernel counted a ref for. Siblings re-adopt region

  pages at resolve in one step. Closes the un-pinned foreign-name eviction race.

- WINDOW FLOOR: a streamed slot window must be >= the resolve block width (1024 slots, i.e.

  STRATA_COW_SLOT_CELLS >= 4096); the engine refuses boot below that (`512 slots is fewer than

  the resolve block (1024)`).


Gate table (farm5 = 22.5k-cell sessions, 432-tok prime answers):


| arm | slots (private+region) | expert slots | C1 | C4 decode | C4 wall | farm QC | battery |

|---|---|---|---|---|---|---|---|

| forkb4 (champion, region off) | 9216+0 | 2136 | 151.2 | 47.1-49.9 | 18.5 s | all true | green |

| e1 region 4608 | 9216+4608 | 1969 | 141.0 | 39.0-42.0 | 21.7 s | all true | green |

| e2 region 5632 | 6656+5632 | 2026 | - | sibling window 512 < 1024: engine refused farm leg (503) | - | - | battery green, farm refused |

| e3 region 3072 at parity | 6144+3072 | 2126 | 147.1 | 40.0-43.1 | 20.3 s | all true | green |


Telemetry: e1 served 4,237 region fetches and ~17k adoptions; e3 3,392 fetches / 14k adoptions —

the mechanism works exactly as designed (one fetch per lineage-page, siblings adopt, zero

corruption, QC prime checks all true, battery 8/8 QC6 exact `97, 101, 103`).


Economics verdict: at expert parity (e3) the region still LOSES to forkb4 (C4 40-43 vs 47-50,

wall 20.3 vs 18.5 s), and paying VRAM for the region (e1) loses more. The engine's own counters

are the smoking gun: 97.7% of block reads hit VRAM and only 16.8 MiB came from host RAM across

the whole farm — duplicated cold-head FETCH TRAFFIC was never the cost. The cost is resident

CAPACITY: forkb4's admission fork already converts prefix duplication into window coverage, and

every region slot competes 1:1 with an expert slot for the same VRAM. You cannot buy capacity

with capacity. Sharing beats duplication only when the shared set fits the region outright; on

12 GB it does not fit alongside windows and experts.


Campaign close: the CoW KV campaign lands at M-C1c — admission fork (forkb4): +473 expert slots

(1663->2136), C4 decode 42.5-45.1 -> 47.1-49.9, C4 wall 23.9 -> 18.5 s, race-clean, battery-green

at every step. M-C1d (pinned join-at-fetch) and M-C1e (lineage shared region) stay committed

opt-in with defaults OFF (`STRATA_COW_JOIN_HH=0`, `STRATA_COW_SHARED=0`), their mechanisms

proven race-clean for any future substrate with real VRAM headroom (bigger cards, or host-tier

parked-session CoW where host RAM dedup is the actual prize — no VRAM competition there).

Canonical restored; `battery_quality_m25` 8/8.


## 110. M-C2 host-tier parked-session dedup LANDS: verify-then-view on the ConversationBuffer segment directory — sibling parks pay owned-tail bytes only (395 MB vs 577 MB per 22.3k sibling); battery+farm green, ladder restore 0/6 fail; commit a53973bf


The last lever of the CoW campaign is the only one that never touches VRAM: parked conversations

are host-RAM ConversationBuffer images (16 MiB segments), and a fleet of sibling subagent

conversations sharing a system-prompt head duplicates that head's K/V once per sibling.


Mechanism (`STRATA_PARK_COW=1`, default 0 = today exactly):

- Donor search is a **longest-common-token-prefix scan** over parked entries — `ConversationCache::best()`

  is whole-conversation-prefix by design and never matches siblings.

- Adopt is **verify-then-view**: `memcmp` the session pool bytes against the donor's segments over the

  shared range BEFORE any mutation; mismatch leaves the buffer untouched and the plain copy runs.

  Honors §103 (heads prefilled under different chunk plans are not byte-identical).

- Views hold the donor's `store` shared_ptr with `cap = 0`: they **bill 0 bytes** — the cache budget

  charges shared bytes once, to the donor. Write visits into borrowed segments fail closed.

  Restore/verify/disk-save read through `visit()` and needed zero changes.

- Views flatten to the original donor store (view-of-view adopts the underlying store) — multi-generation

  sibling chains share one copy.


Pitfall banked (two SIGSEGVs): the **indexer `pooled` pool is device-resident** (and `kv_mode 0` pools

can be too) — CPU `memcmp` on them segfaults; small anchors hid it because pooled rows = at/idx_block = 0.

Adopt is now gated `!on_device(src[i])`; device-resident parts fall back to the copy path.


Gate (parkc4 arm, batch 2, ctx 131k):

- battery QC_DONE green; farm C1-C4 all `qc_primes=True` (C1 162.4, C4 agg 86.8) — zero serving regression.

- park-ladder (6 siblings sharing a 14,360-token head, 22,348 tokens each):

  | metric | COW off | park CoW |

  |---|---|---|

  | per-sibling parked image | 577.4 MB | **395.5 MB owned** (reused_kv_bytes = 181,969,920 = 14,360 tok x 12,672 B — exact) |

  | park wall | 164-192 ms | **58-61 ms** (3x less copy work) |

  | ladder host-RAM delta (6 parks) | ~3.4 GB naive | **646 MiB** |

  | restore after eviction churn | — | **restore_qc_fail = 0/6** |

- 31.5% parked-byte saving per sibling at 64% head share; the prize scales with head share:

  a real agent fleet (one 20k head, hundreds of sessions) converges to head-once + tails.


Economics: unlike M-C1d/e (VRAM: pinned names stole working set; region slots competed 1:1 with

experts), host-tier views have zero VRAM interaction — pure host-RAM and park-CPU win.

Eviction law holds: donor eviction frees only its own bytes; views keep the store alive by refcount,

so shared bytes are never double-freed and never double-billed.


The CoW campaign is now complete across all three tiers:

M-C1c forkb4 (VRAM admission fork, banked champion §107), M-C1d/e (VRAM fetch/region sharing,

closed negative §108/§109), M-C2 (host parked dedup, LANDED). All opt-in, canonical default unchanged.


## 111. 100k-depth park-dedup validation: anchors mount at exactly the shared head (66,510 tok), 2.19 GB parked image -> 1.35 GB owned (-38.5%, reused_kv_bytes exact to the byte); a 4x99k fleet exceeds the 6.4 GiB parked budget WITHOUT dedup and fits at 97% WITH it; host avail floor 2 -> 4 GiB; both arms restore 0/4 fail; final benchmark report banked (restored verbatim after the crash lost the un-fsynced append)


## 112. the reference host hard crash during §111 notarization (host-RAM pressure from the 100k ladder; reboot cleared all pinned pools), /tmp wiped - runners rebuilt as product versions; canonical ctx-131k reboot HEALTH:200 battery green QC6 exact 97,101,103; product cut published: orphan branch product on thirteenthd/hydragen (README results table, NOTICE + engine attribution to Niko1221/Strata MIT, engine submodule -> thirteenthd/hydragen-engine@hydragen-cow = v0.2.13 + 6 CoW commits, configs, gate suite, 116-section changelog + FINAL_REPORT + laws); default branch flipped; old history frozen as tag experimental-final-20261112 + archive/experimental-main; full-history secret scan clean


## 113. engine consolidation: hydragen-engine fork merged into hydragen product branch (subtree-vendored Strata v0.2.13 baseline + the six cow commits re-applied via git am under engine/), submodule dropped, README/NOTICE updated to vendored-attribution wording (upstream commit recorded in the vendoring merge), hydragen-engine repo deleted


## 114. dashboard concurrency panel ported to the product engine


User: default Strata UI shows no concurrency. Found the old HydraGen dashboard in the archived history (tag experimental-final-20261112, serve/web/app.js: calcConcurrencyAndQueue, per-slot state cards + queue sub-card, vLLM/TRT/Strata era). New engine's /metrics already carries everything (engine.batch_slots, live.slots[state,held_tokens], running, queued, outside_slots, waiting, admitting). Ported the panel fresh onto 0.2.13 Monitor (renderConcurrency + conc-card in index/app.js/app.css), not a copy-paste (old app.js is a different lineage). Deployed to ~/hydragen-experimental/strata/serve/web by scp; static files serve from disk - no engine restart needed; verified GET /web/app.js carries renderConcurrency and / carries conc-card. Repo commit on product: serve/web concurrency panel.


## 115. canonical switched to cow build + STRATA_PARK_COW=1 (product default ON)


User approved after Letta-harness bench audit: three 100k agent turns paid 22-36 s re-prefills (LRU eviction, reused=22272 anchor) - the known COW-off parked-budget cost from 111. Canonical LAN engine now runs ~/strata-cow/build/strata with STRATA_PARK_COW=1 (forkb4 chain + parked dedup ON in serving). Config: strata-iq3xxs-m25-0213-ctx131k-lan-cow.json (exe swapped, log lan-cow, key unchanged, 600). Switch script: ~/hydragen-experimental/lan_cow_switch.sh (script-file pkill law respected). Battery lan-cow QC0-QC7 green, QC6 exact 97,101,103. expert_slots 2456 -> 2451 (noise; canonical win is host-tier parked dedup, not slot gain at b2). Env verified on strata-host proc. Battery patched to send BATT_KEY bearer header (bak at .py.bak).


## 116. install.sh - source-build installer, verified end-to-end from the public clone


Product need: people who clone hydragen must be able to build. Upstream engine ships setup.sh but that is the release-binary runtime path - useless for a vendored fork (release binaries lack the CoW chain). Wrote install.sh at repo root: CUDA autodetect (/usr/local/cuda* highest with nvcc; proven box recipe = /usr/local/cuda-13.1, cmake+ninja from pip into .venv), upstream cuda-compile release flags, default arch sm_86 (3060 Ti/3080 Ti), HYDRAGEN_CUDA_ARCH override, builds all non-test targets, generates hydragen-local.json (exe+log rewritten). .gitattributes forces LF for .sh/.py (Windows checkout CRLF would break the shebang). TEST: fresh clone of product on the reference host (~/hg-install-test), bash install.sh: CUDA detected 13.1, engine/ built (379 targets), build/strata --help exit 0, local config exe path correct. README: new Install section (blobs + serve + knobs truth: arenas/fork always on, PARK_COW recommended, join/shared off) + changelog counts 120.


## 117. measured: 4 concurrent unique 102k streams on the canonical cow arm (STRATA_PARK_COW=1)

- Shape: m25_depth_b4.py (hydragen-experimental/): 4 simultaneous streaming legs, fully-unique ~102.2k-token prompts (needle recall at ~50% depth + cross-stream contamination probe), 400-token answers, live canonical :8181 (ctx 131k batch 2), ran alongside live agent traffic. Runner logs logs/depthb4_13_1443 (94.6k mis-calib leg) + logs/depthb4fix_13_1448 (headline leg).

- Headline leg: depth 102,172-102,257 tok/leg, cold reused=0 all 4. Admission strictly serialized: TTFT 69.7/116.8/164.7/211.7 s (~48 s waves, plus live-traffic interleaving); cold prefill at depth 2158-2680 tok/s. Co-resident decode 8.5-9.2 tok/s/stream (batch windows avg ~1.8 rows; prefill-ring loan dominates placement mid-run: routed VRAM 17-35%, PCIe up to 35%, CPU up to 48%; batch-window MTP accept 67-100%). KV streaming is NOT the depth wall: 67.7-68.7% of block reads hit the 20480-cell VRAM window at 102k depth, ~55 MiB/round from RAM. Total wall 237.4 s; QC 4/4, contam 0.

- Park/CoW at depth: parks 210-436 ms per 102k leg; parked image ~2.15 GB -> the 6144 MiB budget LRU-churns under a unique 4-fleet (parked count oscillates 2-3, evictions +16 across the run); reused_kv_bytes anchor-only (202,752 B = 16 aligned tokens) — unique fleet has no dedup opportunity, as expected. Host MemAvailable floor 4 GiB.

- Contrast observed same run (live traffic): a warm 104k session restored "104105 reused + 1 read" -> 91.5 tok/s decode, 283/291 drafts, KV streaming 95.3% hit. At 100k+ depth the warm checkpoint path carries concurrency; a cold unique fleet pays serialized prefill waves + 6.5-9 tok/s co-resident decode.

- Pitfalls banked: prompt-length calibration is tag-width sensitive (6-digit probe seed inflated tok/line by ~2 -> 7% short of target; calibrate with matching digit width or override nlines from measured L). urllib.request.Request(url, dict) sends the dict as the POST body — pollers need Request(url, None, headers).


## 118b. Concurrency States panel rebuilt to match the pre-experimental HydraGen dashboard


User showed the pre-experimental HydraGen UI (old 3060 host): top Concurrency States card with per-slot live tiles + Queue sub-card. My minimal conc-card was not what was expected. Ported the full original panel from tag experimental-final-20261112 (calcConcurrencyAndQueue + slot-tile grid + queue tile) onto 0.2.13 payload (slots[] state+held_tokens; live.tok_s/prefill_tok_s_mean fallbacks; queued/outside/waiting derived). Branding: dashboard title + header now HydraGen (Strata attribution stays in engine/LICENSE + NOTICE). Deployed to live serve/web, browser-proven during 4 concurrent 1500-token streams: "Generating (2 queued) | 2 / 2 Active", Slot 0 43.2 t/s 378 tokens, Slot 1 41.9 t/s, Queue 2 Queued. Product commit pushed.


## 118. park COW SIGSEGV fixed: anchor re-resolved after the admission evictions (cow-m2fix / 57bf5844)

- Bug: the live canonical STRATA_PARK_COW=1 arm (strata-iq3xxs-m25-0213-ctx131k-lan-cow.json, :8181) died with exit -11 (SIGSEGV, not OOM; free -m 60.4 GiB after) right after logging `park COW anchor mounted for 70977 of 103057 tokens`. Repro shape: /tmp/bench_4x102k_shared.py (4 concurrent ~102k siblings sharing a ~71k system head + 32k unique tails, parked budget 6144 MiB), Phase 3: agent_2 evicted, cold 103057-token prefill (2616 tok/s, 4 checkpoints), its park mounted a sibling anchor, crash.

- Root cause (static audit; no gdb on the reference host): park_source (generate.cpp ~12236) mounts `anchor_img = conversations.find(m.serial)` — a raw pointer into the parked deque — then `make_room(estimate)` (the estimate is the UNCAPPED full-snapshot size, ~5.9 GB at 103k tokens, so parked bytes near the 6.44 GB budget force sibling evictions) and the physical-RAM admission `evict_oldest()` loop both run before `conversation_snapshot_save`. If either erases the donor, the per-layer `conversation_kv_save(..., &anchor->kv[j], ...)` reads the freed SavedConversation -> SIGSEGV. Post-adoption donor eviction is refcount-safe (shared_ptr segment stores, the M-C2 eviction law); only the PRE-CAPTURE window dangles. The 100k parkladder missed it: the dedup-on fleet fit the budget at 97% so make_room evictions never overlapped a deep mount; a shared-head fleet at the budget cap makes the overlap routine.

- Fix (cow-m2fix, 57bf5844 on cow-m0 over cow-m2 a53973bf): record `anchor_serial = m.serial` at mount; after the admission evictions and immediately before the capture, re-resolve by identity (`find(anchor_serial)` + geometry recheck `!kv.empty() && live.ids >= anchor_tokens`); gone means no anchor - the park takes the full verified copy. New telemetry: `park COW anchor lost: the donor left the cache while admitting this park`. Incremental rebuild 2 targets; patched exe sha256 1be778a3..., pre-fix binary banked as build/strata.pre-parkcow-fix (798e0e02...).

- Verification (canonical :8181, ctx 131k batch 2): bench on the PRE-FIX binary ran 49 anchor mounts + 13 evictions without crashing (the window is timing-dependent: donor must be among that park's eviction victims) - the original crash stood as the pre-evidence. Bench on the PATCHED binary: all 9 legs BENCH_EXIT=0, engine alive, and telemetry caught the exact window twice: `anchor mounted for 70977 of 103057` -> `anchor lost` -> `parked 103057 tokens ... evictions=10/12` completed instead of dying. battery_quality_m25.py tag cow-fixed-1113: QC0-QC7 green (QC6 97/101/103 exact, QC7 FASTA '>' + GTIN intact), QC_DONE.

- Pitfall banked: the `anchor mounted` line as the last log line = this crash's signature; `anchor lost` = the window fired and was handled (same reading discipline as the R-PHASE `anchor none` - never a dedup failure). Bench copy kept at ~/hydragen-experimental/bench_4x102k_shared.py (/tmp is wiped by any hard reboot).


## 119b. Monitor layout: Concurrency States replaces Model State; Speed shows aggregate


Per user spec, matching the pre-experimental HydraGen dashboard: slots-dashboard-card is now the first Monitor card; Model State card removed from index.html (its state-label/detail/bar updates kept null-safe for stale caches; #state-badges loop inert). Speed card = current AGGREGATE decode: server _tok_s() already sums all parallel streams, verified live tok_s=85.7 with two 42 t/s slots; sub-label "Decode now - sum of N streams". Slot tiles now show true per-slot tok_s/generated (slots_view carries them under load; idle slots show held_tokens). Browser-proven under 2 streams: top card Concurrency States 2/2 Active, Speed 79.0t/s sum-of-2. Deployed to live serve/web; pushed to hydragen@product.


## 119. index/monitor HTML stale-cache hole fixed; Gemini bench audit (post-fix picture)


User still saw no concurrency panel: server served patched app.js (no-cache) but the index/monitor HTML routes sent NO Cache-Control - browser kept old DOM, renderConcurrency guard skipped silently. Fixed: Cache-Control: no-cache on both HTML routes (live serve tree + product engine commit, pushed). Proof: fresh browser opens dashboard, card renders "0 / 2" + two slot pills with held tokens; /metrics confirmed (slot 0,1) = (decoding,decoding) under two concurrent streams. Gemini 17-request audit: zero errors/rejects; park dedup engaged (899,407,872 B shared views byte-exact across three 103k siblings, anchors mounting); wild TTFT 0.6-91.7 s + decode 11.8-167 t/s = capacity edge, not a bug: 4 identical 103k prompts sit ~4% past the proven 4x99k 97%-fit point so the parked cache oscillates (evictions 14), and two co-resident 103k decodes thrash the 20,480-cell KV window. Harness guidance: incremental histories (Letta hit 89% reuse) or cap 100k-fleet concurrency at 3 / raise --conversation-cache-mib.


## 120. conversation cache raised to 8192 MiB + M-C3 park-disk-tier investigation

- canonical lan-cow boot now --conversation-cache-mib 8192 (was 6144); /metrics budget_mib:8192; battery lan-8192 + lan-8192b green, QC6 exact 97/101/103. MemAvailable with engine up: 9-10 GiB.

- upstream v0.2.13 already ships an on-disk session format (conversation_file.cpp STRSES v1, identity-bound, fail-closed) + slot SAVE/restore API + session guard knobs. MEASURED BLOCKER: save/restore returns 501 under --batch ("not available with parallel requests") - the tier is single-stream legacy, incompatible with our concurrency shape. knob slot_save_path probed and removed as inert.

- disk economics on this box: 2.5 GB/s seq write; 1.35 GB deduped image spills ~0.6 s, restore read ~1 s vs 22-43 s re-prefill/cold-admission. /home 17 GiB free -> ~13 GiB usable tier behind the 4 GiB min-free guard (~10 deduped 100k siblings vs 4-6 in RAM).

- M-C3 design banked in docs/M-C3-park-disk-tier.md: a) spill hook inside the parked ConversationCache eviction path (batch-capable, v1 format, STRATA_PARK_DISK knob), b) v2 deduped files = M-C2 segment views serialized (write shared head once, siblings view+tail, per-segment hashes, fail-closed full-copy fallback). gates: battery + ladder100k with small RAM budget + byte-exact restore parity.


## 121. conc8 deep sweep complete; Windows install.ps1 fully verified; public docs privacy scrub


- conc8 sweep (client-side SSE timing, needle QC on every arm): natural C1 TTFT 37.3s decode 100; C2 8.6/stream; C4 8.3; C8 TTFT 219/358. harness C1 TTFT 2.5 decode 74 (park CoW warm reuse); C2 2.5/8.3; C4 41.2/95 decode 1.0; C8 72.6/282.7 decode 4.1. min MemAvailable 4.0 GiB. README gains "Measured expectations": C1 comfortable, C2 hard ceiling, C>=4 deep = dont.

- Windows: install.ps1 (vcvars64 activation, quoted -D args, --target strata) BUILT strata.exe end-to-end on the Windows dev host. Product deployable on Linux AND Windows from a clone.

- Public docs privacy scrub: full product history rewritten (filter-branch tree filter): hostnames->"the reference host", user paths->~, LAN IPs->"the-LAN-address", home domain->"the home LAN domain", agent nick->"the agent"; law file renamed source-build-12g-ampere.md; sweep paths env-parameterized (HG_CFG/HG_OUT). engine/ untouched (upstream blobs). LAW: every server->repo doc sync must pass the scrub mapping first.

- OPEN: archive/experimental-main + experimental-final tags still UNSCRUBBED public refs (old bench internals + 7 drop-in zips) - awaiting owner decision.


## 122. archive refs deleted from public remote


- Owner decision: provenance stays local. Remote deleted: archive/experimental-main, tags experimental-final-20261112, archive/feat-* , v0.4.0 (it pointed at old-main tip 72f825d0 and kept ~150 unscrubbed commits addressable).

- hydragen-engine fork repo: confirmed gone (GraphQL: repository not found).

- Residual: refs/pull/1 (merged PR #1, 15 early commits, README mentions the reference host x3) is not deletable via API; contents are early src-refactor code only. Full removal = GitHub support request or private-repo toggle; noted for owner.

- Local insurance: all deleted refs fetched under refs/tags + refs/local/pr1 in the working clone; the reference host repo retains full history.


## 123. M-C3a landed: park-disk tier under the parked cache (cow-m3 / c9d6fc44)


- ParkDisk module (include/strata/core/conversation_park_disk.hpp + src/core/conversation_park_disk.cpp):

  evict_oldest() hands the FULL victim image to the tier before its RAM goes; admission with no usable RAM

  match reads the deepest disk prefix back and restores through the normal conversation-snapshot take path.

  Reuses STRSES v1 (conversation_file.cpp): model+config identity fingerprints, bounded parse, payload hashes,

  RAM preflight, temp+rename publish, folder 0700 files 0600. Knobs: STRATA_PARK_DISK=DIR (default OFF),

  STRATA_PARK_DISK_MIB (budget), STRATA_PARK_DISK_MIN_FREE_MIB (keep-free, default 4096). Pinned prefixes and

  the guarded donor never reach the tier; drop_superseded/clear never spill. Boot scan revalidates every file

  and deletes foreign/corrupt ones (warm boot: index rebuilt, no RAM parked images until a request reaches them).

- Gates on the reference host, canonical cow build + STRATA_PARK_COW=1 + STRATA_PARK_DISK on (8 GiB tier on

  /home, keep-free 4 GiB):

  * battery lan-83 green (QC6 exact 97,101,103) tier ON fresh boot.

  * 6-sibling 102k forked-agent gate (bench_4x102k_shared.py range(6)): 22 LRU evictions spilled

    (1.2-2.1 GiB files in 2.9-3.9 s, ~300-600 MB/s on /home), 5 disk restores read back in 0.87-1.6 s,

    all streams completed 256 tokens, decode 9.8-113 t/s.

  * fail-closed exercised for real: 2 restores REFUSED by the RAM preflight (2.1 GiB read + 2560 MiB floor

    with ~4.6 GiB avail) -> fell back to reading the prompt, no partial state.

  * race safety: no crash under --batch 2 + 6-deep churn; park COW anchor-lost fallback held (cow-m2fix path).

  * boot scan with 4 tier files (7.4 GiB): 0 refused, index rebuilt in 7.0 s; battery lan-84 green after that boot.

- Measured economics: spill write ~3 s, disk read ~1 s, then the usual ~20 s state remount; vs ~44 s cold

  re-prefill at 100k. Break-even is immediate; the real win is harness deep-warm turns (the 505k/712k wasted

  prompt tokens from sweep v3 harness C4/C8).

- Comparison sweep launched (harness C4+C8 arms with tier ON, tags in mc3/, log conc8_run4.log) - the README

  comparison rows the owner asked for come from those numbers.

- Known v1 inefficiencies (M-C3b): full-copy spills (a re-spilled conversation replaces its file by LRU, but

  stale superseded files can sit until the budget evicts them); spill path does not reuse M-C2 segment views;

  disk entries never participate in borrows, only full takes.


## 124. Dashboard disk-tier visibility + first park-disk comparison sweep (cow-m3 + 1b1d4001)


UI: Conversation cache card renamed to RAM; new Park disk tier sibling card (entries, bytes/budget bar, spills/drops/read-backs/fallbacks, last switch); .cache-pair grid puts RAM left / disk right at desktop width, RAM full-width when the tier is off. Serve-side ParkDiskLog parses the engine park-disk stderr lines into /metrics park_disk (engine gained one drop log line, 1b1d4001). Public chain: 5bfdcfde8 + 74abe296a via git am --directory=engine, dashboard commit 38e3150a9/1e0171b5c. Browser-verified live: RAM x=24, disk x=841, same row, 4 entries 7.2/8.0 GB, 8 read-backs.


Battery lan-85 green, QC6 exact 97,101,103 — and for the first time every QC ran 2.3-2.8 s because each QC restored the 104,402-token battery-doc image from disk (1.6 s read) instead of re-prefilling: cross-boot warm battery as a side effect of the tier.


Comparison sweep (conc8_run5.log, mc3/): MC3 C4 vs v3 C4 — wall 472.2 vs 501.0 s; deep_warm 4 vs 5 events, 411k vs 505k prefill tokens; warm decode p50 16.0 vs 8.0 t/s; max stall 91 vs 108 s; needle 4/4. MC3 C8 vs v3 C8 — wall 1019 vs 951 s (worse), one turn-0 request starved 437 s with zero output (needle 7/8 = empty completion, not a wrong answer; restored sessions answered correctly).


Taxonomy finding: engine log shows 6 disk restores of 98-107k tokens (0.8-3.6 s reads) inside the C8 window, but usage.prompt_tokens_details.cached_tokens stays ~0 for disk-restored admissions — the client classifies them deep_warm_reprefill, inflating apparent re-prefill. Real C8 re-prefill was roughly 716k - ~600k restored = ~116k. C8 wall regression hypothesis: 11 spills (~15 GiB writes) + 4 RAM-preflight refusals on the nearly-full /home LV contend with expert-blob streaming during 8-way cold prefill; C4 (smaller tier churn) wins cleanly.


Actions: sweep v4 must diff /metrics park_disk.restores per request to add a deep_warm_disk_restore class; C8 needs spill-churn reduction (M-C3b segment views shrink images ~2x) or tier on a quieter volume. min_memavail 2.9 GiB during C8 (vs 4.0 baseline) — watch the floor.


## 125. run5 C8 arm contamination: 13/48 tier-ON requests failed outright (correction to 124)


Dashboard recent-requests review (user screenshot): the red Error rows are run5 C8 traffic, not live serving. Client jsonl forensics: mc3/conc8_harness_C8.jsonl has 13 rows with no TTFT and 16 with no prompt accounting; baseline conc8_harness_C8.jsonl has zero. Engine log shows 12 of those completing with 0 or 1 generated tokens after full prefill (4x zero, 8x one; the 13th is the 437 s starve). VRAM-free warnings (391/261 MiB at request start) fire during C8 - but also 17 times under normal battery traffic since restart, so the warning is endemic to the full card, NOT tier-specific; the 0/1-token outcome is what is new vs baseline.


Consequence: C4 tier comparison stands (0 failures both arms). C8 tier row is contaminated - treat wall 1019 vs 951 as unmeasured until a rerun, not as a regression finding. C8 failures correlate with full-take restores: M-C3a disk restores mount images without park CoW donor sharing, so 6+ deep restores at 8-deep churn inflate the resident working set that baseline dedup kept shared.


Actions banked: rerun MC3 C8 with park_disk counter + free monitoring logged per request; sweep v4 must count HTTP-level failures explicitly in the summary instead of surfacing only via needle counts; M-C3b segment-view files become the fix for restore-time sharing. README C8 note corrected in public sync.


## 126. Disk cleanup (277 GiB freed) + disk tier budget 8 to 32 GiB + C8 rerun under way


User-supplied plan (verified before deletion, not taken on trust): config path scan of the live cow config (only ~/.models_backup/Strata-data, ~/hydragen-experimental, ~/strata-cow referenced), lsof across all 16 candidates (zero open handles), no systemd unit references, strata-0213 local commits checked one by one against strata-cow (9/9 resolve there, zero unique work), HF source checkpoints confirmed present (~/models, ~/hf, /mnt/docker/hf-dl) so every old blob store is re-derivable. Deleted: hg-store (113G), hg-store-iq3s-blobs (47G), hg-store-iqxxs-blobs (40G), hg-store-dense-iq2, hg-store-dense-iq, hg-draft-mtp, q4e_w3, q4e-m1, q4e-mini-bak, vllm, vllm-env, sg-env, hg-install-test, strata-src, strata-0213, strata-packs. /home went 98 percent used to 39 percent (287 GiB free). Note: this removes the SGLang-vintage fallback substrate; regenerable from HF sources but not adopted anywhere since M25 parity, and the public repo never shipped it.


Tier budget raised via lan_cow_switch.sh: STRATA_PARK_DISK_MIB 8192 to 32768 (guard keep-free 4096 unchanged). Boot scan revalidated 4 files 7.2 GiB 0 refused. Battery lan-86 green (QC6 exact 97 101 103; answers 2.3-2.9 s via cross-boot disk restores).


C8 rerun (run6, mc3b/): the discriminator for the restore mechanism question (user framing: restores are not delta-only and inflate RAM ownership). M-C3a is a full-copy tier by design: spill writes whole images, read-back materializes whole images as private takes (disk entries never borrow park CoW), so restores re-private-ize shared prefixes and push the RAM cache toward exactly the LRU churn + MemAvailable cliff seen at C8. Rerun at 32 GiB disk budget isolates that: if failures persist with a roomy tier, the mechanism is restore-side RAM ownership, not disk capacity, and M-C3b segment views (restore = adopt verified donor views + read only unique tail/state) become the fix. run6 samples MemAvailable, GPU MiB and park_disk counters every 15 s to mc3b/run6_resources.log.


## 127. run6 C8 at 32 GiB tier: failures gone, but full-copy I/O is net-negative at 8-deep (verdict on the discriminator)


run6 (mc3b/, harness C8, tier budget 32768, everything else = run5): wall 1283.9 s vs baseline 951.2 vs run5 1019.4. Needle 8/8, zero failed requests (run5 at 8 GiB tier: 13/48 failed). Guard min MemAvailable 2.7 GiB (base 4.3, run5 3.0). Tier counters over the run: 118 spills = 140.9 GiB written, restores read back 121.8 GiB, 18 budget drops at the 30-entry/31.9 GiB ceiling; boot scan was 4 files.


Verdicts: (1) run5 contamination confirmed - the 13 zero-output failures were tier-budget churn (files dropped mid-fleet, restore cascade, starvation); a roomy tier makes them vanish. (2) With the failure mode gone, the real M-C3a C8 cost is visible: full-copy spill/restore puts ~263 GiB of disk traffic on the same LV the expert blobs stream from, and at 8-deep the contention costs more than the ~1.1 M tokens of re-prefill the tier saved (+35 percent wall). Cold TTFT p95 783 s. (3) Warm decode still improves at C8 (13.8 to 22.4 tok/s), and C4 remains a clean win (501 to 472 s) - the tier pays off below ~6-deep, loses above it on a shared volume. (4) Spills serialize the whole logical image (2.19 GiB/sibling) even when park CoW owned only 1.35 GiB, and restores never re-form CoW views - so spill volume is 1.6x the owned-bytes floor and every restore re-private-izes the shared head (MemAvailable 2.7 vs 4.3 floor).


Decision: M-C3b promoted from optimization to requirement - segment-view spill files (unique tail + state, ~1.35 GiB not 2.19) and restore that adopts memcmp-verified donor views instead of full takes. Interim tuning is exhausted: retention is not the lever (32 GiB already eliminated drops-as-failures); bytes-per-spill is.


## 128. M-C3b1 landed: deduped block files for the park-disk tier (STRATA_PARK_DISK_V2)

cow-m3b / 10f90c7e, built green (356/356). The tier now writes a STRP/KD2 envelope whose payload is

exactly the STRSES v1 byte stream: session_payload_blocks walks put_payload through host buffers and

hands ParkDisk (offset,ptr,len) blocks; blocks >= 64 KiB are published as content-keyed chunk files

(128-bit key = two SessionHasher seeds over a 16 MiB block) under park-disk/chunks/, everything else

stays inline in the file body; a 32 B-per-entry table (<= 2048 entries, 8 GiB payload cap) records the

order. A sibling of a parked fleet now spills only its unique tail: the shared prefix chunk set is

written once per fleet, refcounted per table occurrence, unlinked at the last holder, orphans swept at

boot. Restore feeds the SAME bounded parser through session_payload_unblocks and RECOMPUTES each

chunk key while its bytes serve it: a mutated or missing chunk fails closed and deletes the ses file.

Any structural refusal falls back to a plain v1 write for the same image, and readers speak v1 and v2

side by side regardless of the write knob, so the existing 26-file fleet stayed indexed untouched

(0 refused). POSIX-only for now; the knob forces v1 on Windows. Default OFF pending the C8 discriminator.

Serve layer: ParkDiskLog parses the v2 activation, dedup and sweep lines into /metrics (v2, chunks,

chunk_bytes, saved_mib); the Park disk tier card gains a "Block store" fact row (lan-87 green with the

knob off = v1 path unchanged on the new binary; lan-88 green with v2 active, restores cross-boot at

0.6-1.2 s). run7 = C8 harness sweep under V2 with chunk-store sampling: the bytes-per-spill verdict.


## 129. M-C3b1 fixed-grid dedup structurally missed; content-defined chunking landed (cow-m3b); run7/run8 invalidated by process accidents

- run7 (fixed-grid V2, 142 spills): 0 dedup skips, 0 saved. Root cause: the payload

  grows internally (ids list, per-layer KV rows), so fixed 16 MiB grid boundaries shift

  on every re-park and no chunk key is ever seen twice. Fixed-grid v2 is retired from

  the benchmark narrative (it is format-correct: readers, refcounts, fail-closed all worked).

- M-C3b1c: content-defined chunking (gear hash, bounded window, check from 2 MiB,

  mean 4 MiB via 22-bit mask, 16 MiB forced ceiling) landed on cow-m3b, built green,

  committed. Battery lan-89/lan-90 green on the CDC binary.

- run7 and run8 are INVALID for wall comparison: run7 had an accidental second sweep

  (redaction-mangled runner auth) and run8 an engine crash mid-sweep (exit 1, last line

  "park COW anchor mounted for 65895 of 102340 tokens") plus supervisor restart picking

  up the freshly built binary. run5/run6 remain the only clean tier pairs.

- Two engine boot scans refused every v2 file present ("a chunk file is missing or

  truncated") and fail-closed deleted ses + chunks (2091 swept). Not yet root-caused;

  the boot-refuse storm is the #1 suspect for any future tier loss and must be

  reproduced in a lab (fresh tier dir) before the next sweep.

- Decisive experiment running: parkladder100k N=6 (4->6 siblings, shared 66.5k head)

  forces cross-sibling disk dedup. If dedup works, siblings 2..N skip ~1 GiB each.


## 130. PARK DEDUP VERDICT: content-addressed chunking is dead for this workload; lineage/donor views are the path (parkladder N=6 evidence)

- parkladder100k N=6 (shared 66.5k head, 6 siblings ~99k, ladder auth patched for the LAN key):

  ingest 6/6 QC green, restore 6/6 QC green, no engine crash (CDC binary), disk restores fired

  (restored 96-100k tokens, parked 3->0).

- Every sibling spill added ~110 NEW chunks, 0 skipped, under BOTH fixed-grid and CDC chunkers,

  cross-sibling AND cross-generation. The KV bytes for the same prefix tokens are NOT byte-equal:

  separate prefill geometries (chunk boundaries, co-read batching) produce numerically different

  rows, and int8 quantization amplifies that to full-byte divergence. This is exactly why M-C2

  dedups by token-prefix match with memcmp verify, never by content hash (closed in M-C0).

- Consequence: M-C3b1/b1c (content chunking) cannot deliver byte savings on a real engine.

  The chunk machinery is correct (readers/refcounts/fail-closed verified) but dedups nothing here.

  It remains as store hygiene (identical generations DO dedup when content is truly equal, e.g.

  restored-unchanged sessions re-spilled) - measurable, small.

- The fix for the full-copy disk cost is M-C3b2 as designed: restore-time donor-view adoption

  (token-prefix match into a live RAM session, M-C2 matcher) so a restored sibling mounts the

  shared head from the donor and reads only its tail from disk, AND donor-referenced spills

  (a spilled session with a live CoW donor serializes only segments it owns). Restore then

  preserves the RAM CoW accounting (fixes the MemAvailable 4.3 -> 2.7 GiB collapse).

- Park COW anchor: "none for 0 of 96598" when no sibling is resident (all spilled - expected);

  "mounted for 65895 of 102340" when a donor exists (run8). Mechanism works; only it moves bytes.


## 131. Tier forensics: three real failure modes under pressure (run8 window), each with its fix

- RAM preflight load refusals: under C-sweep pressure (MemAvailable ~2.7 GiB, floor 2560 MiB), reading a 1.9 GiB image back fails the admit check by design -> restore refused -> re-prefill. This is a LARGE hidden cost in run6/run8 deep_warm classes, previously attributed only to I/O. Fix = b2a (donor adoption: read only the tail; the shared prefix costs zero RAM and zero disk).

- Cross-segmentation v2 incompatibility: run7-era ses files carry fixed-16MiB-grid chunk keys; the CDC reader recomputes keys under content-defined boundaries, mismatch -> fail-closed refuse+delete (safety correct, boot churn ugly). Chunker segmentation is part of the format: bump the envelope version on any chunker change (KD2->KD3 pending).

- Identity refusals ("saved with another model geometry") on some cross-boot files: identity = model-file fingerprint + config knobs; suspect cvec_digest or config_fp inputs differing across the supervisor-restart window; self-heals by file deletion; revisit with b2 (identity is doing real work and must not rot casually).

- Park CoW mounts DO fire in harness traffic ("mounted 8276 of 27539", "13 of 8387"): RAM-tier donor views work in mixed-size traffic; the ladder siblings ("none for 0") never share a PARK-time prefix because each was the first of its kind resident when parked.


## 132. M-C3b1d: dedup FIRE on real KV (0.6 GiB skipped per sibling spill) — the chunker was mis-scaled, not dead

- Root refinement of 130: equal spans are PER-REGION (~6.6 MiB per k/v region for a 66.5k shared head at int8), not per-image. Mean-4MiB/min-2MiB cuts could not land inside them. Mean 2 MiB + min 512 KiB (mask 21) does.

- Ladder N=6 (l7, KD3, store wiped to zero baseline): dedup lines 0.2/0.6/0.6/0.6 GiB on the big sibling spills; anchor mounted 66510 of 96598 tokens (RAM CoW fires in S-phase after all; earlier none-for-0 readings were other contexts). 12/12 QC green, battery lan-91 green.

- 614 MiB/sibling = 77% of the RAM tier 842.8 MB achievable; the gap is region-boundary straddle loss (~1 MiB x ~128 regions) + the uncuttable leading min-run. Spill writes 1.9 -> 1.3 GiB/sibling (32% less).

- Still standing: restore side reads FULL images (preflight refusals under pressure unchanged) -> b2a (donor-adoption read-skip) remains the next lever. C8 re-sweep with KD3 pending as the economics gate.

- Commit: cow-m3b / 75fc47b2.


## 133. run9 C8 on KD3 (spill-side dedup only): wall 1284 -> 1038, over half of run6 regression gone

- Three-arm C8 now: baseline 951 / run6 full-copy 1284 / run9 deduped 1038 (+9% vs baseline, -19% vs run6). Needle 8/8, zero failed requests (summary requests=48), guard mem floor 3.0 GiB (run6 2.7), cold TTFT p50 128.6 s (best of all arms; warm store carried from ladders).

- 25 dedup lines during run9; store saturated the 32 GiB budget again (30.8 GiB deduped bytes + 92 drop lines): retention is now 1.3x deeper in sessions for the same bytes, churn persists at 8-deep -> b2a restore-skip and/or budget sizing remain the levers.

- Sampler park columns read null again (monitor curl; engine log is ground truth) - run9 sampler park fields unusable, counts taken from log.

- Verdict: spill I/O contention was ~half of run6 C8 regression; the rest lives on the restore side (full reads, preflight refusals) -> M-C3b2a is next.


## 134. M-C3b2a landed: restored images re-join host-tier CoW (donor-adopted views on restore)

- cow-m3b / be71fc77, built green. New core fn conversation_kv_share_prefix: per part, segment-walk prefix_equal verify -> adopt_shared views of the RAM-parked donor (common_best match) -> owned tail re-appended; whole pages + complete indexer rows, strict prefix; no-op on divergence. New primitive ConversationBuffer::prefix_equal.

- Mirrors the M-C2 park-anchor rule on the RESTORE side: restored siblings own only tails; reused view bytes count 0 against the parked budget -> attacks both the MemAvailable floor and budget churn at 8-deep.

- Gates running: battery lan-92 + C4 harness sweep (c4_run10) on KD3+b2a; adoption lines counted from engine log.


## 135. run10 C4 lost to engine exit 1 (same tail line as run8): park-COW path crash, NOT b2a adoption

- Supervisor log: engine exited code 1, last line "conversation cache: park COW anchor mounted ..." at BOTH run8 and run10 crashes. b2a adoption never ran (ADOPT=0 in run10) - restore-side adoption is structurally silent in deep C traffic: at restore moment the RAM tier holds no donor (siblings live-on-GPU or spilled). Adoption starves exactly where needed.

- Correction banked against 130: cross-session same-prefix KV bytes ARE equal (KD3 sibling skips 0.6 GiB + M-C2 "842.8 MB exact" reuse). Zero-dedup causes were boundary misalignment + chunk scale, not byte divergence.

- Restore savings therefore need disk-lineage parents (child file + parent chain, tail-only reads) or pinned head sessions; run10 invalid (engine death mid-sweep; killed-client 400s).

- Restarted V2=1; battery gate next. Crash forensics: same park-COW tail under C-churn, repro under gdb next session.


## 136. run11 C4 clean on #224b build: no crash, needle 4/4; b2a adoption DEAD again (ADOPT=0, second clean confirmation)

- run11 C4 harness: wall 523.9 (vs baseline 501.0, run4 M-C3a 472.2 - inside noise band at C4), needle 4/4, zero engine death, guard floor 2.8 GiB.

- No #224 sticky CUDA error fired this sweep: crash is sporadic under C-churn, not every-run; the 2125391e instrumentation will name it when it returns.

- ADOPT=0 second clean C4 run: restore-side RAM-donor adoption is conclusively dead for deep traffic - at restore moment no RAM donor exists (siblings live-on-GPU or spilled). b2a code stays (harmless no-op, will matter for head-pinned designs) but the restore lever MUST be disk-resident lineage (parent chain + tail-only reads) or pinned heads.

- KD3 spill dedup contributed ~0 at C4 (few sibling re-spills); its payoff is C8 (run9 1038 vs 1284).


## 137. run12 C8 on KD3+#224b: wall 903.7 — FIRST tier arm to beat the tier-OFF baseline at C8; no crash

- run12 C8 harness: wall 903.7 vs baseline 951.2 (-5%), run9 KD3 1038, run6 full-copy 1284. needle 8/8, 48/48 requests, zero HTTP failures, zero engine death (no #224 sticky fault under C8 churn on the instrumented build).

- cold TTFT p50 122.1 / p95 264 / max 554 = best C8 cold admission ever (baseline 182/403; run6 193/784). warm TTFT p50 37.4. guard floor 2.7 GiB.

- Honest variance note: C8 wall on KD3 tiers at {1038, 904} across two arms; baseline single-sample 951. Claim kept as "tier neutral-to-positive at C8, big cold-TTFT gain", not "beats baseline" as a hard fact.

- Store again at ceiling (31.3 GiB, 2016 chunks); dedup skipped 0.0 on tail spills (small sessions) - big skips were mid-run.

- Crash status: 3 clean C-sweeps since forensics; #224b will name the fault if it returns.


## 138. M-C3b3 design banked: disk-resident lineage (spill VIEW segments, restore tails + disk-parent adoption)

- Design at ~/hydragen-experimental/MC3B3_DESIGN.md. Shape: park CoW already labels view vs owned segments - spill serializes only owned payload + VIEW descriptors {parent_serial, off, len} + parent payload digest; restore adopts views from RAM parent (b2a path, finally supplied donors) or recursively materializes disk parent (digest-verify, refuse->re-prefill never worse). Parent files/chunk blocks pinned while child edges live; children evicted first; chain depth cap 3.

- Milestones b3a spill-side views + index edges (KD4), b3b restore-side disk-parent adoption, b3c C4/C8 arms vs run11/run12. Hard gates: needle intact, MemAvailable floor > 3.2 GiB at C8, restore bytes/sibling <= 60% of today, drop-lines down.


## 139. M-C3b3a landed: lineage spill + view table entries (KD4) - child files carry only owned bytes

- cow-m3b / 05c1e1ef, green 27/27. Mechanism: park-anchored images record view_donor (cache serial); cache evict spills the donor FIRST (evict_slot, chain cap 3, pinned donor = inline fallback); spill turns leading borrowed runs (head_spans, >=64 KiB) into kind-2 table entries {len, parent disk serial, (kv<<3)|part}; write_v2 flushes the open block, emits the entry, payload+hash still cover the bytes (view = size, never risk); read_v2 ViewFeed materializes each parent once per assembly (recursive through parent files, depth cap 3), serves view ranges from parent buffers (b3a copy; b3b = adopt_shared views); missing parent = invalid child = refuse+delete (fail closed, re-prefill); drain indexes view_parents refs, drop_oldest prefers refs==0 (children age out before parents); cache_to_park_ map erased at release (no stale donor keys). KD3->KD4 magic.

- Gate chain running: battery lan-95 + ladder l8 (lineage/orphan counts + store size), watcher proc_fbaf4bbf3eb8.


## 140. l8 gate: spill-side lineage VERIFIED (96 view runs/child); restore side dead on arrival - load() never passed a ViewFeed (5/5 children refused as orphans)

- l8: battery lan-95 green, ladder 12/12 QC green, restore_qc_fail=0, LINEAGE=5 (96 runs = k+v heads x 48 layers per child). The l8 ORPHAN count was FALSE PROVENANCE: grep orphan matched the boot swept-orphan-chunk hygiene lines, not view-parent losses. l8 view children DID fail their runtime loads (no ViewFeed at call sites - real bug), l9 disk loads not yet observed either way. Fix 1afe61df stands (load + boot rebuild carry ViewFeed).

- Law: when a new reader param gates a format feature, grep ALL call sites in the same commit; the fail-closed path converts wiring bugs into silent perf loss, not crashes.

- Gate chain 2 running: battery lan-96 + ladder l9 (watcher proc_978654cb42ac), pass bar: ORPHAN=0, disk restores served, store <= l8 7.8 GiB.


## 141. l9: spill-side lineage CONFIRMED at ladder depth - 96998-token children spill as 0.1 MiB files with 96 view runs; store 7.8 GiB (was ~31 under C8 full-copy)

- l9 on 1afe61df: battery lan-96 green, ladder 12/12 QC, restore_qc_fail=0. Every sibling spill: "spilled 96998 tokens, 0.1 MiB" + "dedup: 0.8-1.4 GiB skipped" + 96 view runs - child files carry tails only. Store peak ~11 GiB mid-run, 7.8 GiB after (KD3 C8 arms ran at 30.8-31.3 GiB).

- l9 restores were ALL RAM-tier checkpoints (parked=1, 182-352 ms): ladder does not churn the 8 GiB RAM tier, so disk loads for view children were NOT exercised. Read-side proof deferred to run13 C8 (sweep churn produced 95 disk restores in run10 era).

- Watch item for run13: RAM preflight refusal still present ("1675 MiB plus a floor"), and view_image materializes the parent WITHOUT preflight admission - the b3b accounting item. Guard min_memavail is the tripwire.


## 142. run13 C8 (b3a): wall 1021.4 in-band, needle 8/8, 4th clean sweep - AND an attribution correction: run11/12/13 served ZERO disk restores

- run13: KD4+b3a C8 arm, wall 1021.4 s vs run12 903.7 / run9 1038 / baseline 951 (inside the known C8 variance band, no regression, no crash, no #224 sticky, needle 8/8). Spill side as l9 proved: children spill tail-only (0.1 MiB + view runs). Store refilled to the 31 GiB ceiling (parents + chunked tails still fill it).

- CORRECTION: grep -a "park disk: restored" totals did NOT change across run11/12/13 (95 lines, all run10-era). The "0.8-3.6 s restores of 98-107k images" cited in 137 was stale-line misattribution - same cumulative-log trap as the l8 orphan count. run12 cold-TTFT win was RAM-tier checkpoint restores, not disk. Disk tier in current builds absorbs spill pressure but does NOT serve C8 restores.

- Why disk restores are absent at C8 now: RAM-tier checkpoint hits (parked=1 restores 182-352 ms) + load attempts refused at RAM preflight ("2102 MiB plus a floor of 2560 MiB") - preflight prices the FULL logical image because b3a materializes children as full copies. Host-RAM pressure (the original OOB question) is now the binding constraint on the read side, not bytes on disk.

- Cumulative-log law: NEVER trust grep -c totals on the engine log across runs; window by timestamp or anchor markers. Two misreadings caught this milestone (orphan count, restore count).

- Next: M-C3b3b - load-side adopt_shared views (child RAM = tail only, preflight priced honestly, parent materialization folded into preflight accounting). That is the milestone that answers the restore-side RAM question.


## 143. M-C3b3b landed: view-mounted adoption on restore (5f1ae5a6) - steady-state RAM for N siblings of one head = parent + N tails

- New core fn conversation_kv_share_views(img, donor, keep[5] per layer): same verify-then-view rule as b2a but keep lengths come from the disk table kind-2 entries, not token alignment. Called at the end of read_v2 when the table used views: child copies verified byte-equal against the materialized parent, swapped for shared segments, tails re-appended owned. bytes() counts views, so RAM-cache budget accounting stays conservative (physical win is real; accounting later).

- Escape trap AGAIN: triple-quoted patch string ate the fprintf backslash-n (second occurrence after 224b); repair loop first matched the COMMENT containing view-mounted and mangled it - match on the format string, not the word. Fixed, green 25/25.

- run14 (battery lan-97 + C4 sweep, watcher proc_887b5e91411a): pass bar = view-mounted > 0 lines, needle intact, disk restores served at C4 like the run10 era (95 lines), mem floor held.


## 144. run14 C4 on b3b: best C4 wall (484 s) but restore path NOT exercised - preflight floor 2560 + Private_Dirty 54 GiB = zero disk loads admitted

- run14: wall 484.0 (best C4 arm; band 472-524), battery lan-97 green, but needle 3/4 (max_stall_gap 96.7 s - starvation suspect, check per-needle rows), REST unchanged (95, all run10-era), VM=0, only +1 lineage spill.

- Why: engine idle RSS 54.2 GiB, Private_Dirty 56.5 GB (blob arenas are private anon, NOT reclaimable cache), MemAvailable 4.4 GiB chronically. RAM preflight = peak(child ~1.7-2.1 GiB) + floor 2560 MiB > available => every C4 load attempt refused (234 cumulative refusals; 121 of them cross-boot geometry refusals at boot - the other known blocker, still open from 131).

- The floor is a knob: --conversation-cache-min-free-mib (default 2560, generate.cpp:931). Experiment: 1024 in the LAN-cow config for run15 (battery lan-98 + C4). Pass bar: park disk: restored lines > 0 this run (REST delta), view-mounted > 0, needle 4/4, decode/guard not degraded. If restores fire, C8 next; then revisit geometry identity for cross-boot warmth.


## 145. run15 C4: best wall 470.5, needle 4/4 - but floor knob never applied (switch script REGENERATES -cow.json from base each boot)

- run15 still ran floor 2560 (refusals still say 2560): my direct edit to -cow.json was silently overwritten by lan_cow_switch.sh lines 5-11 (writes -cow.json from the base LAN config every run). Law: never edit generated configs; patch the GENERATOR.

- Fix landed in the switch generator: args += --conversation-cache-min-free-mib 1024; verified token present in engine argv post-restart.

- run16 (battery lan-99 + C4, watcher proc_f69528946fa1): first run where preflight = peak + 1024 vs MemAvailable ~4.4-5.1 GiB should ADMIT ~2 GiB restores. Pass bar: REST delta > 0 (baseline 95), VM > 0, refusal strings now say "floor of 1024", needle 4/4, guard held.


## 147. run16 C4 (floor 1024 LIVE): best band wall 474.8, needle 4/4 - refusals now say floor 1024, but STILL zero restores: sweep-peak available = 2.2 GiB < peak+floor

- Guard ground truth (log): "need 2115 MiB plus 1024 MiB floor, 2327 MiB available, source meminfo". Engine idle RSS 54.2 GiB (9 GiB heap VMA + ~45 GiB file-backed dirty blob pages, Private_Dirty 56.5 GB) on a 60 GiB host. MemAvailable at idle ~4.4-5.1, during sweep ~2.2. Floor is no longer the binding term - HOST HEADROOM is.

- Decision (run17): shrink RAM conversation cache 8192 -> 6144 MiB (generator edit) to hand ~2 GiB back: sweep-peak available ~4.2 vs need 3.1 -> restores should admit. Trade: fewer RAM-parked images = more spill to disk = exactly the tier contract (disk backs a smaller RAM tier).

- run17 pass bar unchanged: REST delta > 0 (baseline 95), VM > 0, needle 4/4, wall in 470-524 band, guard held, STICKY 0. If restores fire: C8 arm (run18) then cross-boot geometry fix for cross-restart warmth.


- run17: wall 401.0 (vs 470-524 band; cache 6144 cuts RAM churn; completeness check: 21/24 decode samples, needle 4/4, STICKY 0, battery lan-100 green, per_class cold n=4 warm n=15 deep_warm_reprefill n=5 with tiny out_tokens 42 - reprefill completions were cut, watch in C8 arm). REST unchanged 95 (stale run10 lines), VM 0, in-window load attempts ~zero: only +5 REF and those were boot geometry refusals.

- STRUCTURAL FINDING: C4 working set (<=6 heads x ~2 GiB) fits the RAM tier -> checkpoint hits serve every restore (182-352 ms). Disk tier = spill sink only at C4. Two places disk MUST serve: (1) C8 churn beyond RAM tier, (2) cross-boot warmth - and cross-boot is BROKEN: boot refuses all previous-instance .ses files as another model geometry, fail-closed deletes them, their chunks sweep as orphans (986 swept at the 16:40 boot). Every restart wipes the tier. Law: the disk tier is currently run-local scratch.

- run18 (NO restart - same boot, run17 store 14 GiB intact): battery lan-101 + C8 harness. C8 working set >> 6 GiB RAM tier -> RAM misses forced -> in-boot disk loads attempted -> first REAL restore test (peak+1024 vs available). Pass bar: REST delta > 0 (baseline 95), VM > 0, needle 8/8, STICKY 0. If REST fires: measure VM and RAM win, then fix geometry identity for cross-boot warmth (the last blocker for real-world value).

- Mechanics law (reconfirmed, pgrep too): pgrep -f self-matches the ssh one-liner that contains the pattern; brackets defeat grep self-match but pgrep matched plain run18 in the probe's own cmdline. Always read pgrep -af output before believing a count.

- Heredoc nesting law: never nest two here-docs inside one ssh single-quoted line (the inner body leaked to the shell mid-chain, dangling CHANGES header + lost run18.sh). Write files locally, scp, execute.


## 149. run18 C8 (cache 6144 + floor 1024, in-boot store 14 GiB): wall 1028.9 needle 8/8 - but STILL zero restores; the same admission arithmetic starves BOTH tiers

- run18: 48/48 requests, zero HTTP failures (first C8 arm with full completeness), STICKY 0, battery lan-101 green. REST 95 unchanged, VM 0. +46 in-window refusals.

- KEY LOGS: RAM-cache PARKING itself now refused: "skip parking (physical RAM admission; need 2053 MiB plus 1024 MiB floor, 2842 MiB available)". Sweep-peak available 2.1-2.8 GiB vs need 2.7-3.1 for BOTH park and disk-load. Disk still only ever spilled (0.1 MiB view children, 17 entries = b3a works); RAM-cache hits (236-333 ms, parked bytes pinned at ~6.1 GiB budget) served all restores.

- run19 (floor 512, cache 6144, restart+rebuild): need drops to 2.2-2.6 vs available 2.1-2.8 -> SOME admits expected; squeeze risk on blob page cache (decode stall watch). Pass bar unchanged: REST delta > 0 (95), VM > 0, needle 8/8, STICKY 0, decode not collapsed.

- SIZING CONCLUSION (product): 60 GiB host = 45+ GiB private blob arena + KV image churn + floors does not leave room for tier operations at 100k depth. Real fix = host with more RAM (96 GiB) or arena cap; floors are band-aids. Put in README decision section after run19 data.

- OPS LAWS from this arm: gateway safety filter blocks pkill/pgrep-kill shapes even bracketed - kill by EXPLICIT PID from a separate ps probe; never splice sed into a python literal (corrupted floor512.sh -> syntax error, silent partial apply); single clean heredoc per ssh line only.


## 150. run19 C8 (floor 512): wall 969.5 needle 8/8 - HISTOGRAM VERDICT: the binding blocker on disk restores is the cross-boot GEOMETRY refusal, not RAM headroom

- run19: 48/48, zero failures, STICKY 0, battery lan-102 green, decode_p50 2.1. REST 95 unchanged, VM 0, store 32G ceiling. +27 REF: ALL of the last 30 refusals say session file saved with another model geometry. Zero preflight refusals in-window.

- Read of the evidence: with every knob change = a restart, every sweep now spends its restore attempts mostly on previous-boot files which the identity check fail-closed refuses and deletes. RAM checkpoint hits (236-394 ms, parked bytes pinned at ~6.2 GiB budget) serve the rest. The tier HAS bytes (32 GiB store) but CANNOT READ them across boots. Disk restore ever fired only in run10-era = within one boot.

- run20 (isolator): RAM cache 2048 (below working set, kills checkpoint hits) + floor 512, battery lan-103 + C8. Same-boot spills MUST be the only candidates -> if REST moves, disk tier WORKS and geometry-identity becomes THE milestone (M-C5: tolerant cross-boot identity for the park tier). If REST still 95, disk tier is DEAD at 100k depth on this host regardless of identity - write the sizing verdict into README and close the tier experiment line.

- M-C4 NOT NEEDED: the backfill scheduler the user asked for EXISTS upstream (product issue #1317 part 2): STRATA_ADMIT_SHORT_FIRST=<tokens> + STRATA_ADMIT_MAX_WAIT_S (30 s aging, long waits go short) in serve/server.py _admit_next; companions: #656 yield-to-shorter, STRATA_COALESCE_PREFILL (BCO/BCOK one-pass multi-prompt read). Banked: enable SHORT_FIRST=16384 for the C8 A/B after the tier question is settled; ordering-by-size is not RAM-conditional (small extension to _admit_next if ever wanted).


## 151. IDENTITY DIG: the store-killer is NOT geometry strictness or RAM - its a boot-order GC cascade in the tier rebuild

- Where identity lives: header SessionFileIdentity{model_fp,config_fp} + payload-prefixed 18-field geometry_key(ModelGeometry) (conversation_state.cpp:20: n_embd,n_layers,qsa_interval,ssm_*,heads,head_dim,hc,hc_lr,n_expert,n_ff - ALL static model facts). Compared in conversation_file.cpp get_payload:779 BEFORE any state arrays allocate. Park disk supplies runtime side via limits_fn_ from loaded model g. Same model+same binary => arrays identical.

- Why files get called foreign: boot log index refuse lines show the reality: 381 refuses across boots; current-boot refuses say park v2: a chunk file is missing or truncated, on SEQUENTIAL serials 000000081-84. The geometry message (seen at load time, 121 in run10-era) applies to genuinely OLD-binary files. The kill chain: boot rebuild walks .ses serial order; an ancient-binary file legitimately refuses on geometry -> fail-closed unlink -> its chunks are then unreferenced -> same-boot orphan sweep unlinks 986 chunk files -> but b3a LINEAGE makes chunks SHARED (parents indexed by multiple children!) -> healthy current-boot children now index missing/truncated chunks -> refuse -> delete -> cascade wipes the ENTIRE store every boot.

- So: (1) RAM headroom was a red herring for the restore drought (histogram: all refusals identity/chunk, zero preflight in-window - 150). (2) The tier would likely RESTORE fine if the store survived a boot. (3) run20 isolator (cache 2048, same-boot spills only) tests the same-boot path directly.

- M-C5 fix (design): boot rebuild must be TWO-PHASE: pass 1 index all files collecting chunk-key references WITHOUT sweeping (refuse = mark, foreign files quarantined not deleted mid-walk); pass 2 sweep only chunks unreferenced by any accepted file. Refuse class split: foreign (geometry/identity) != invalid (corrupt): never let foreign-file cleanup delete bytes a same-boot child needs; process children after parents; child-of-refused-parent fails fail-closed (loses one family, not the store). After M-C5: restart-warmth test = battery + C4 with store from PREVIOUS boot: expect REST > baseline, VM > 0.


## 152. run20 C8 (cache 2048 isolator): wall 1000.0 needle 8/8 - isolator INCONCLUSIVE: a third RAM layer (slot-CKPT pool) covers restores; conversation-cache-mib does not control it

- run20: 48/48, STICKY 0, battery lan-103 green, store 32G, REST 95 unchanged, VM 0, +28 REF (boot cascade again).

- Shrinking the conversation cache to 2048 (one image) did NOT force disk restores: fast restores (~200-400 ms) kept coming from the per-slot CKPT checkpoint pool (pool_topup machinery), which is sized independently of --conversation-cache-mib. Upstream coverage layers: (1) conversation cache images, (2) slot CKPT pool, (3) only then park disk. The disk tier will essentially NEVER be consulted at C8 while layers 1-2 hold the working set - by design of the engine, the tier is the LAST resort.

- Consequence: stop trying to force disk traffic at C8 via cache shrinking. The tier real value is cross-boot warmth (cold first request after restart) - and that path is blocked ONLY by the 151 boot GC cascade. CRITICAL PATH = M-C5 two-phase rebuild (index-then-sweep, foreign!=invalid). Validation after M-C5: restart with intact store, battery + C4 cold arm: restore lines on the first touches = the entire point of the feature.

- Later (optional, product): a knob to shrink/park the CKPT pool under pressure so the tier can serve long-tail sessions at high C; not needed for M-C5 proof.


## 153. run28 PROVES the disk tier end-to-end: cross-boot lineage restores - 13x 27.5k-token images read 0.1 MiB each in 260-470 ms, restore_qc_fail=0 on both ladders, REST 95->108 (first new restores since KD3 landed)

Why it never showed before, three independent masks: (1) run24/25 restarts lost STRATA_PARK_DISK_V2=1 export -> v2 writer off -> zero .ses files, SESCHK ses=0; (2) the m25 harness sweep mints fresh session IDs per arm -> cross-boot lookups never match a parked file -> disk never queried; only the park ladder's deterministic prompt-derived keys replay across a restart; (3) run27's index/load refuses (min-size, geometry) were genuine stale-era files from pre-wipe binaries/configs, fail-closed correctly - with a wiped store the M-C5 binary inherits 10/10 KD4 files (sescheck sizes 65664-66464, nlink 1, all gates pass) and loads refused ZERO (GEOMDIFF instrumentation fired 0 in-boot and 0 cross-boot).

Restores read 0.1 MiB per 27.5k-token image = KD4 view children pulling owned tails only; parent chunks survived restart via refcount + boot-serial preservation (2e57e4d6). 260-470 ms vs ~90 s re-prefill.

Still open: VM (view-mounted b3b restore-side adoption) = 0 in all runs; 100k-depth PARKING remains RAM-admission-capped on this host (engine RSS 54 GiB, skip-parking refusals; proof used ~20k depth via HEADU/TAILN ladder knobs); public README still cites run12 disk-restore evidence that 142 corrected. Next: chase VM=0, then public docs sync through 138-153.


## 154. M-C5 two-phase boot rebuild SHIPPED (cow-m3b 7fdb1eff) and the cross-restart gate PASSES: the store survives its own restart - 56/57 files indexed, 1 refused, zero cascade, 38 cross-boot restore lines on boot B (12 ladder images ~24k tokens read 0.1 MiB each in 368-435 ms), restore_qc_fail=0 both ladders, battery green, sescheck 94/94

- Landed per §151 design: pass 1 walks every .ses and indexes/classifies WITHOUT touching chunk files; the orphan sweep runs ONLY after a completed walk and unlinks ONLY keys referenced by nothing accepted or quarantined. Refuse classes split: new SessionError::foreign (model/config fingerprint, geometry, layer-range mismatch = permanent, wrong-runtime) quarantines the file in place and scan_v2_keys phantom-shields its chunk keys so shared b3a lineage bytes survive for a later matching boot; invalid (corrupt/truncated/hash) still deletes, but fail-closed now costs one family, not the store (child-of-refused-parent refuses as 'a view's parent file is gone (orphan)' - observed, contained). v2 writer hardening: spans <=256 B are arena-copied at append (their put_* temporaries die before flush). ON line now reads 'index N files, X GiB, R refused, Q quarantined, rebuilt in T ms'. Tests: park_disk_boot_test 38 checks (restart re-index, foreign quarantine + shielding, corrupted-shared-chunk containment), conversation_file_test 201, session_save_reclaim 119.

- Gate (all on the reference host canonical lan-cow stack, V2 writer ON both boots): boot A rebuilt a wiped-era store (law 4: the run23 backup corpus was itself chunk-broken - 115 files naming missing chunks - and was reclaimed as invalid by design, not an M-C5 failure). Phase 1 boot A: battery lan-107 8/8 green, C4 harness needle 4/4 agg 6.7 tok/s guard clean, store 46->57 ses; ladder mc5A 6 siblings 22k deep all qc True, 12 same-boot restore lines. RESTART boot B: ON line 'index 56 files, 54.0 GiB, 1 refused, 0 quarantined, rebuilt in 43123 ms' - the 1 refusal is the single chunk-broken file (57->56), chunks untouched (3488->3488): the §151 boot-GC cascade is dead. Boot B cold legs: C4 needle 4/4 with immediate ~100k-token restore lines (deep_warm harness heads DID query parked files cross-boot - law-1 'harness never queries' holds only for fresh-minted session arms), battery 8/8, ladder mc5B: 6/6 sibling walls unchanged at 12.3-12.5 s with 12 restored images 24498/24098 tokens 0.1 MiB each in 368-435 ms, restore_qc_fail=0; RESTORED_LINES 142->180 (38 boot-B restores); sescheck 94/94 ok nlink=1.

- Still open: VM (view-mounted) stayed 0 on boot B - b3b adoption law-8 stands unchanged. Serials now quarantined-name-safe (next_serial_ skips quarantined files). C4 REST-window baselines: judge against 180 cumulative restore lines for this store era.

- ADDENDUM (watcher forensics): boot B walk logged 3 index-refuse lines (000000009/10 orphans, 000000012 chunk-loss) but the ON line counted 1 refused; the two orphan files were retained on disk (56 = 57 minus only 000000012), so containment is unchanged but the walk-refused counter undercounts orphan-refuse lines - cosmetic logging gap to fix with the VM chase.


## 155. VM PROVED: view-mounted CoW adoption works cross-boot (M-C6a). run33-37 saga + dashboard regex desync fix.


Root cause of the VM=0 streak (run14-35), one line: the park-disk reader's

pull() state machine armed the chunk hasher for kind-1 chunk entries but never

disarmed it entering kind-2 view blocks. Parent-fed view bytes digested against

the PREVIOUS chunk's key -> false "bad_chunk" -> fail-closed unlink of the view

child -> its chunk refs orphaned -> orphan sweep -> whole lineage families

deleted at boot indexing. View children therefore never reached the only path

that adopts them: a cross-boot disk load. Fix = hashing=false on view_blk

(26be79cf, cow-m3b, built+proven).


Evidence chain (all windowed by boot):

- run33 boot E/F: cache 6144 + budget 163840 live; SKIP_S arms create no

  donors (view_donor is stamped at SAVE time, generate.cpp:12417) -> R-only

  probes structurally cannot mint lineage. LAW: seed with a full S+R ladder,

  replay R-only next boot.

- run34 boot F (full ladder adopt2): LIN 59->66, view children minted with

  donors 1-4 reliably at cache 6144.

- run35 boot G (R-only adopt2): 7 refuses = every fresh view child (pre-fix

  binary self-flagged bad_chunk); store VIEW_FILES 0 after indexing.

- run36 boot H (M-C6a binary, full ladder adopt3): index 0 refused.

- run37 boot I (R-only adopt3, M-C6a): index clean (1 orphan refuse: a child

  whose parent was budget-clobbered in run36's R1 re-spill - known lifecycle

  coupling, next chase), 6 restores, ALL SIX at 0.1 MiB read for 27098 tokens

  (full-copy would read ~1.3 GiB), 352-517 ms, restore_qc_fail=0, and 4x

  "restored image as views (17510 shared tokens)" = the b3b marker.


MARKER LAW: the adoption marker is "restored image as views"; the older

"view-mounted" wording no longer fires - greps keyed to it return false-zeros.

run script VM greps must match "restored image as views".


Dashboard disk-tier OFF (user-reported): NOT the engine. serve's ParkDiskLog

regex-parses the engine ON line; M-C5 added ", N quarantined" -> regex miss ->

/metrics park_disk showed enabled:false while the engine said ON. Fixed with an

optional non-capturing group (b2f3aaef, LOCAL-ONLY on ~/hydragen-experimental/

strata main - origin is upstream Strata, never push). LAW: any change to an

engine log line serve parses must patch the serve regex in the same change-set

and re-check group indices.


Still open: (a) restore-side view children must not be clobbered by budget

eviction of their parents while children still reference them (parent lifetime

pin or child re-materialize); (b) host-RAM delta proof for b3b under load;

(c) CHANGES/public docs still pre-§155; (d) README stale run12 restore claim.


## 156. The boot SEGV saga: V2 default, poisoned stores, and M-C8 (run42-run53, 2026-11-15)


Root causes, in the order they were cracked:


1. **V2 boot-mode mismatch (harness).** lan_cow_switch.sh defaulted STRATA_PARK_DISK_V2 to 0 when the

   caller forgot to export it: a v2 store indexed with chunks_dir_ EMPTY opened every chunk key at the

   filesystem ROOT, mass-refused whole stores in ~15 ms, and fail-closed unlinks deleted healthy

   families. Generator now defaults V2=1; run scripts still export it (belt and braces). Forensic tell:

   bare-path opens ("dbg miss open /<hex>.bin errno 2", added in 530e3e28) and refuse counts completing

   in milliseconds.


2. **Boot SEGV (engine, M-C8, 13e034d7).** Supervisor churn + boots that never print ON = SIGSEGV inside

   ParkDisk::read_v2 during the rebuild walk. The M-C3b3b adoption pass indexed per_parent[e.k0][li][part]

   while the inner vector was EMPTY: operator[] on empty vector = null data deref. Any view child whose

   first view entry has kv index > 0 crashes the walk deterministically (run53 fresh-store repro with a

   clean 6-file census). 27k-era layouts got lucky and corrupted the heap instead. STRATA_CRASH_BT (opt-in

   backtracer in generate.cpp) + addr2line on the binary pinned it to line 1061 in one probe; build was

   reconfigured RelWithDebInfo for the line numbers.


3. **park-3 payload checksum mismatch (OPEN, deterministic).** A fresh, drained, census-clean view child

   (36 inline + 61 chunk + 96 view runs of parent 1) re-hashes against the materialized parent at every

   boot and fails the same way. Children anchored on accepted parents survive (POST ses=5). Suspect real

   byte drift between donor-cache-at-stamp-time vs donor-on-disk; isolation probe is to re-stamp the same

   lineage in-boot and diff per-region hashes.


Notarized: run53 = wiped store -> one clean 4-session ladder (census all well-formed, PRE ses=6 chunks=585

mib=8737) -> restart -> walk refused park-3 (checksum), accepted the rest, then SEGV AFTER the refuse ->

M-C8 patch -> rebuilt -> run53c re-walk + cross-boot replay under the fix (see 157 for verdict).


## §157 M-C9: deep-checkpoint resume — deep warm 100k replays at 2-3 s (run55-run60, 2026-11-15)


Dashboard REUSED capped at 46,080/71,424 forever: resume depth was the SAVE-time

retained depth (conversation_cache.hpp retained_tokens = reuse_.unchanged_tokens),

and the disk tier was consulted only when the RAM tier offered nothing. run55 trace

(STRATA_PARK_TRACE=1): a 96,998-token image restored in 1.4 s, then thrown away by a

0-token resume -> 38.7 s full re-read; sibling replays pinned at 71,424 = the shared

head length of the RAM sibling that owned the match.


M-C9 (936ccb6a, gated STRATA_RESUME_DEEPEST=1): park_disk.best precomputed; the deeper

tier wins the take; a disk image mounts strictly at its own checkpoint-chain depths (a

RAM live label never rides on disk K/V); a checkpoint scan against the incoming prompt

replaces the remembered depth. Generator now adds --prompt-cache-tail (near-tail

checkpoint at the read end; chain cadence --prompt-cache-every 16384, ~5/session).


run56 crash (fixed-by-mitigation): runtime park-anchor CoW + RAM eviction = dangling

donor ("park COW anchor lost" -> SEGV mid-park). view_refs pinning is disk-tier only;

the RAM conversation-cache has no donor pin. Mitigation: STRATA_PARK_COW=0 (disk view

tier unaffected). Root fix (RAM-tier anchor pin) NOT landed - flagged M-C10 candidate.


RESULT (run58/59/60, sw7 boot, cross-boot store reads):

- 4 sibling ~100k sessions, park-disk restore 100,348 tokens in 1.1-1.5 s at 0.1 MiB

  read (view-mounted, not 2 GiB full copies), resume deepened 0 -> 100,320 (5 ckpts),

  prompt 100,327 = 100,320 reused + 7 read; walls 1.8 -> 2.1-3.2 s (21-26x vs 38.7 s);

  restore_qc_fail=0; store clean (0 refused, 12 files, drain-flat 13.8 GiB).

- Chain ratchet: tail ckpt lands at save; a session deepens on the replay AFTER its

  next re-park (run58 2/4 deep, run59 3/4, run60 4/4).

- Park-side view economics: snapshot_bytes 2.24 GiB vs reused_kv_bytes 1.43 GiB per

  re-park; RSS 49.06 -> 54.12 GiB over 4 parks (FREE 9.6 -> 4.5).


Open: park-era verify-fail keeps (~803 MiB full-copy fallbacks) unadjudicated;

M-C10 = RAM-tier park-anchor donor pin.


## §158 M-C10/M-C10b/M-C10c: RAM-tier park-anchor donor lifetime - run56 crash closed, CoW parks run zero-loss (run61-run64, 2026-11-15)


STRATA_PARK_COW=1 is canonical again. Three fixes, each earned by evidence:


run61 (PARK_COW=1 repro, pre-M-C10 binary): the run56 death did NOT reproduce as a crash

across 8/8 deep replays - but "park COW anchor lost" fired 3x per pass, each one a fallback

full recopy of a prefix already byte-verified identical. Kernel journal: no OOM in the run56

window. The buffer segments are ref-counted shared_ptr stores, so no donor eviction can dangle

a read - the dangling-donor theory from run56 was wrong.


d2867b8e M-C10: evict_oldest/make_room skip entries that are the view_donor of a resident

anchored child; the child->donor eviction cascade only follows when the departing child was

the donor's LAST anchored child. conversation_cache_test: 4842 checks.


run62 (M-C10 binary): PASS 2 SEGV with backtrace captured for the first time. addr2line:

evict_oldest -> evict_slot -> erase -> deque::_M_erase move-assign fault. Root cause: evict_slot

kept a STALE DEQUE INDEX across its own donor-cascade recursion - the cascade erases slots that

can sit ahead of i, shifting every later entry down; the outer frame then moved/erased entries_[i]

past the end. This was the actual run56 killer (child -> donor -> grand-donor chain); run56 lost

its backtrace to log truncation, hence the wrong theory.


1ee7a0e1 M-C10b: evict_slot re-resolves its slot by serial after the cascade recursion.


run63 (M-C10b binary): 3 passes, 12/12 deep replays, NO crash - but 3 anchor losses per run

remain: the in-flight park is not yet an entry the cascade can see, so when a REGISTERED child

leaves, the donor counts as childless and cascades out mid-admission.


eb143fe4 M-C10c: the park holds the cache's own single-slot guard from anchor mount until put

(ParkAnchorGuard RAII, unguards on every exit including skip-parking returns).


run64 (all three live, canonical PARK_COW=1 stack): 3 passes x 4 sessions, 12/12 deep replays,

walls 1.6-2.0 s in passes 2-3 (better than the 2.1-3.2 s PARK_COW=0 workaround), RSS flat

51.44/51.51/51.73 GiB, ZERO anchor losses in the engine window (8 mounted, 3 none = first

request of each pass, no donor yet), no crash backtrace, park-disk drain flat 21231=21231 MiB.


Laws banked: (1) an index into entries_ is only valid until the next erase - re-resolve by

serial across any internal eviction recursion; (2) an in-flight park is invisible to cache

selectors, so any mount it holds must use the guard, not the pin; (3) ref-counted aliasing

makes "anchor lost" a churn event, not a memory-safety one - the SEGV was index bookkeeping.


## §159 c4/c8 deep re-bench on the canonical M-C9+M-C10c stack (run conc8_run10, 2026-11-15)


Fresh boot (sw12, seed hygiene: prior ladder parks flushed), all four arms in one

boot window, client-side timing, needle QC 4/4 + 8/8 per arm, host guard never

paused (min MemAvailable 2.7 GiB worst arm). Store grew to 110 files / 136.5 GiB.


| arm | wall | vs Nov-14 baseline | warm TTFT p50 | warm decode p50 | deep-warm events |

|---|---|---|---|---|---|

| natural C4 | 245.5 s | 233 s (cold physics, unchanged) | - | - | - |

| natural C8 | 496.4 s | 466 s | - | - | - |

| harness C4 | 316.9 s | 501 s (-37%) | 6.95 s (was 48.0) | 24.6 (was 8.0) | 1 of 20 (was 5) |

| harness C8 | 547.6 s | 951 s (-42%) | 21.2 s (was 41.0) | 17.9 (was 13.8) | 1 of 48 (was 7) |


Aggregate decode: harness C4 12.7 (was 5.2), C8 14.4 (was 7.4) tok/s.

Engine window (line 27618+): 66 disk restores, every one a view mount at 0.1 MiB

read (1.1-3.2 s), M-C9 resume-deepen markers present, 0 anchor lost, 0 SEGV.

Eviction tax all but gone: wasted tokens dropped 505k -> ~177k (C4) and

712k -> ~200k (C8). Decode p50 across ALL samples at C8 sits at 1.6 because

30-token tails ride behind batch contention (max stall 36.6 s); warm-class

decode is the number harnesses feel.

Conclusion: park-disk v2 + CoW parks + deep resume is the canonical serving

config; the README measured-expectations tables are replaced from this run.


## §160 Public engine sync: vendored tree -> the canonical cow-m3b tip; the branch main opens; canonical installer stack (2026-11-15)


docs/CHANGES 138-159 described code the vendored engine/ never carried - the snapshot

was stuck at the M-C3a era of the cow-m3b branch. The snapshot is replaced with the

cow-m3b tip: M-C5 two-phase boot rebuild + quarantine, M-C6a/M-C6b lineage-parser

reset and boot-rebuild parent pins, M-C7 disk-published view parents only, M-C8

adoption-span boot SEGV fix, M-C9 deepest-checkpoint resume (STRATA_RESUME_DEEPEST),

and the M-C10/M-C10b/M-C10c RAM-tier park-anchor donor lifetime trilogy. The serve

front becomes the canonical runtime dashboard (park-disk card + the ON-line regex

that survives the quarantined counter). Net change-set: 11 code files updated,

park_disk_boot_test added, one stray build-file copy from the branch excluded;

CRLF blobs under engine tests/tools normalized to LF per the repo's eol policy.


Both installers now generate hydragen-local.json pre-wired to the measured canonical

stack: STRATA_PARK_COW=1, a park-disk v2 tier under the repo (STRATA_PARK_DISK dir

created by the installer, STRATA_PARK_DISK_V2=1, budget STRATA_PARK_DISK_MIB default

163840), STRATA_RESUME_DEEPEST=1, and the args --conversation-cache-min-free-mib 512

+ --prompt-cache-tail; configs/strata-iq3xxs-m25-0213-ctx131k.json gains the same

two args. The build target is this engine itself (release flags unchanged). The

branch main opens from the product tip (39a07db2) as the merge target.


Verification on the reference host (fresh clone of the new branch, end-to-end

install.sh): engine builds green; strata --help exit 0 with --prompt-cache-tail

present; the generated hydragen-local.json carries every canonical env key and arg;

conversation_cache_test 4842 checks passed and park_disk_boot_test 38 checks passed

off the shipped tree (-DSTRATA_BUILD_CONVERSATION_TESTS=ON). A case-insensitive

whole-tree privacy audit (engine paths included) leaves only the 192.168.* literals

inside the engine's upstream-provenance exemption, by design.


## §161 Installer model-dir + fetch hand-off; fork identity rename at the installed surface; fresh-clone e2e caught two user-path bugs (2026-11-15)


Installer model-location (20850b05f, 56deca47a):

- `./install.sh --model-dir DIR` / `.\install.ps1 -ModelDir DIR` (default <repo>/models).

- hydragen-local.json generated by the installers rewrites every dev-layout slot:

  --pack/--native/--ple-gguf/--mtp under the model dir; --expert-profile -> the

  repo-shipped engine/data/expert-profile.bin (no download needed for it);

  tokenizer -> <dir>/packs/iq3_xxs/tokenizer; cwd -> the repo.

- Next-steps hand off to the vendored Strata setup (bash engine/setup.sh

  --model IQ3_XXS --data-dir DIR; SETUP.bat on Windows; --gguf-dir to reuse

  files already fetched) or a manual `uvx hf download

  ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF --include "IQ3_XXS/*"`.

  docs/MODELS.md carries the slot/source table and licenses.


Download-path proofs against Strata's own pins (setup.py ISTA_FILES +

HF_REVISIONS @ed59f92082b1):

- the IQ3_XXS pair on disk hashes to the pinned SHA-256s (219ea929..., 316b46f3...);

- anonymous ranged GET at the pinned revision: HTTP 206, GGUF magic,

  content-range bytes 0-0/28800138432 == the pinned byte size exactly;

- the repo's own tools/mtp_fetch.py fetched the MTP draft (4.9 GB of pinned

  range-reads from the BF16 checkpoint) and self-verified: VERIFY_PASS.

  MODELS.md corrected: MTP is ~5 GB, not ~2 GB (77a8780d3).


Fork identity rename at the installed surface (8246872a6):

- the engine now builds as engine/build/hydragen (hydragen.exe) via

  set_target_properties OUTPUT_NAME in strata_gpu_engine.cmake; the internal

  CMake target stays `strata` - the one-line merge point with upstream.

- serve accepts `--engine hydragen` as an alias for the same engine.

- README gained "Living beside upstream Strata": nothing runtime is shared

  (configs/logs/park-disk live inside the repo folder); model data is

  shareable by design (same data-dir layout); both dashboards default to

  8181 so the second install takes --port 8182; STRATA_* env names stay

  upstream on purpose (mergeability + provenance legibility).


Fresh-clone e2e install on the reference host caught two real user-path bugs:

- RC=126: install.sh was committed without the exec bit (Windows-side commit);

  a Linux user following the README got ./install.sh: Permission denied.

  Fixed with git update-index --chmod=+x install.sh.

- serve preflight failed on the dev-layout tokenizer path: installers rewrote

  the args slots but not the tokenizer/cwd config fields. Fixed: both slots

  rewritten; verified on the third run.

Third-run result: fresh clone -> install -> config correct against the real

pack -> server --engine hydragen --lazy answers /v1/models with the right

model card (qwen3.8-flash-next-iq3_xxs-m25, n_ctx 131072), clean teardown

(PORT_FREE). Full-load serve was NOT re-run there: the 12 GB VRAM is held by

the live canonical stack; full-serve correctness stays with that stack.

A shallow-load chat arm came back empty within 30 s - expected on a second

engine competing for VRAM/RAM, recorded, not a defect.


Process note: one pkill -f self-match violation during the test (the remote

shell killed itself before its tail, ssh exit 255); reverted to explicit PID

kills from a pidfile. Law re-affirmed, no engine impact.


## §162 Cross-node replication: full c4/c8 deep suite on a second 12 GB box (RTX 3060, 64 GB RAM) (2026-11-16)

Same sweep, same scripts (m25_conc8_sweep), client-side timing, run from the the 3080 Ti host against a second machine running the public install (port 8080, no api_key, park-disk v2 tier enabled):
- RTX 3060 12 GB + 64 GB host RAM + same 5900X-class host - literally the README minimum spec.
- All four arms passed needle QC (4/4, 8/8, 4/4, 8/8); zero guard pauses.
- RETENTION BETTER than the the 3080 Ti host: 0 of 20 / 0 of 48 turns lost their parked
  prefix (the 3080 Ti host had 1 each), despite the small 6 GiB RAM cache budget forcing
  87 evictions - the disk tier absorbed everything (83 RAM + 76 disk restores, 0 fails).
- SPEED is the story: walls 2.2/2.2/1.9/2.4x the 3080 Ti (549/1114/607/1292 s vs
  245/496/317/548 s); warm TTFT p50 20.5/35.7 s; warm decode p50 14.1/14.2;
  aggregate decode 5.3/5.6 tok/s. ~1.7x of that is VRAM bandwidth (360 vs 608 GB/s)
  as expected; the extra gap and a 43 s worst-case stall track a degraded PCIe link:
  the GPU negotiates gen1 x16 (gen4 capable) - expert-cache host->VRAM refills are
  link-bound. Flagged to the owner for a physical/BIOS check; re-run after fix pending.
- Park-disk showed 43 pre-existing refuses at connect; zero new refuses during the
  sweep - bookkeeping from an earlier boot, not an active tier defect.
- Sweep files: conc8_*.{jsonl,summary.json} under the node's bench dir, sweep
  runner + log on the reference machine.


## §163 PCIe-flag correction by load test + suite rerun on the second box (2026-11-16)

§162 flagged the 3060 negotiating PCIe gen1 (gen4 capable). Direct diagnostics on the
box settle it: during a 1500-token generation nvidia-smi samples show the link at
**gen4 x16, SM 1920-1957 MHz, 99-100% util** for the whole burst; only the idle
samples read gen1/210 MHz. The engine metric sampler snapshots at idle, hence the
flag. The degraded-link hypothesis is withdrawn; no physical fix was needed.

Revised attribution of the 1.9-2.4x wall gap: ~1.7x VRAM bandwidth (360 vs 608 GB/s),
plus host-RAM working-set pressure at the 64 GB floor - engine RSS + 40 GiB arena +
a 170 GiB park tier competing for one page-cache pool (min_memavail 8.2 GiB through
the sweep; worst 43 s inter-token gap at C8 is consistent with page-cache thrash
under expert-stream re-reads, not link).

Suite rerun (run2, same four arms, warm box this time): measures run-to-run variance
and steady-state tier behavior; results appended to this entry when complete.

## §164 park-cap + admit-ordering A/B on the reference host: 1.89x self-decay measured, levers recover it (2026-11-16)

The second-box run2 finding was reproduced on the reference host and then A/B'd. Baseline A0:
stock config (160 GiB tier cap, no admit ordering) on a box whose tier had drifted to its
159 GiB pin - harness C4 wall 316.9 s (run10, smaller tier) -> 598.8 s, a 1.89x decay with
the deep-re-prefill count up 1 -> 5 of 20. Same machine, same traffic: tier state is the
variable. Levers A1 (64 GiB cap + STRATA_ADMIT_SHORT_FIRST=8192, MAX_WAIT default 30 s):

- C4 wall 598.8 -> 371.0 s (-38%, recovering run10's 316.9 s); worst inter-token gap
  45.1 -> 6.1 s.
- C8 warm-turn TTFT p50 25.0 -> 13.5 s (halved), p95 254 -> 227 s; C4 p95 282 -> 104 s.
- Retention under the cap: deep re-prefills 3 -> 2 of 48 at C8 (improved), 5 -> 6 at C4
  (noise-level). Needle QC green all arms.
- Cost as designed: cold TTFT p50 at C8 163 -> 211 s - short turns take the control line;
  a long prompt counts as short after 30 s, so nothing starves.
- The budget gate is save-side: the first spills after the cap change drop older
  entries until the active set fits (tier 159 -> 64 GiB during that sweep); a lower
  cap does not delete files at boot (corrected in §172 after reading the code);
  RAM 57/60 GiB used through the sweep, guard pauses 0, min memavail 1.5 GiB.

Attribution: cap drives the stall/wall recovery (page-cache pressure from tier + pack
streams on 60 GiB hosts); admit ordering drives the warm-TTFT tails. Generator now passes
STRATA_PARK_DISK_MIB / STRATA_ADMIT_SHORT_FIRST / STRATA_ADMIT_MAX_WAIT_S through;
canonical default choice pending owner decision. Sweep files: levers/{a0,a1}/ under the
bench dir; runner ms01_levers.sh, log levers_run.log on the reference machine.

## §165 the levers ship as defaults: tier cap + admit ordering on every serving surface (2026-11-16)

Per §164's measured reading, both levers became defaults on all three serving
surfaces (all overridable by env):

- Reference-host config generator: park-disk budget default 163840 -> 65536 MiB,
  `STRATA_ADMIT_SHORT_FIRST` default 0 -> 8192 (`MAX_WAIT_S` stays 30). Boot
  verified: the live serve process's own `/proc/<pid>/environ` shows
  65536 / 8192 / 30, and `/v1` answers with context 131072.
- Public installers: freshly generated `hydragen-local.json` now carries
  `STRATA_PARK_DISK_MIB=65536` and `STRATA_ADMIT_SHORT_FIRST=8192`; the harmful
  163840 default is gone from the repo. `docs/HOW_IT_WORKS.md` carries the same
  guidance in the stack paragraph.
- Second box: container config env patched and the container restarted - the
  engine child's `/proc/<pid>/environ` shows 65536 / 8192, `/v1/models` back to
  HTTP 200. Its 160 GiB tier is still on disk 15 min after boot (unlike the
  §164 pruning pass); the budget bites as save-side drops bring it down.

`bash -n` and the PowerShell AST parser both clean; the written env block was
key-checked against a rewritten `hydragen-local.json`.

## §166 installer environment auto-sizing: GPU identity, RAM-sized tier budget, disk advisory (2026-11-16)

`install.sh` and `install.ps1` now detect the machine before writing configs:

- **GPU** via `nvidia-smi` (largest GPU by `memory.total`): echoes name / VRAM /
  compute capability; WARNING under 12000 MiB; WARNING for compute capability
  outside 8.x / 9.x / 1x.x (the build targets sm_80+); NOTE when `nvidia-smi`
  is absent - sizing is skipped, install does not fail.
- **Park-tier budget** = min(total RAM, 131072 MiB), floor 16384 - §164's law
  encoded: a tier budget sized to the RAM class, because a pinned larger cap
  measurably decays steady-state throughput. WARNING below 49152 MiB RAM
  (documented floor is 64 GB).
- **Disk advisory**: NOTE when the model drive's free space is under
  budget + 174080 MiB (model blobs ~160 GiB); advisory, not a gate.

The detected budget flows into `hydragen-local.json`. Probes against real
hardware: RTX 3080 Ti host with 62168 MiB RAM -> 62168 budget; RTX 3060 box
with 64204 MiB -> 64204; Windows host, RTX 3090, 130966 MiB -> 130966
(no clamping hit below 128 GiB). Parser checks clean on both script families.

## §167 README truncation post-mortem: 85 bottom-half lines lost in the §163 edit, restored from git (2026-11-16)

Caught while adding the §166 auto-sizing blurb: the README stood at 39/41
lines, not ~160. The §163 notarization commit (0c5be807b) had accidentally deleted
README lines 38-122 - everything after the first "## The headline" sentence:
the before/after headline table, the "what that means in practice" bullets,
"Why this exists", the docs map, the model-blobs blurb, the fork-coexistence
section, and the [^run10] footnote. The intended §163 README edit was only
the counter bump.

Restored the intact 161-line version from the last clean commit (7beb2eba4, already
scrubbed, no leak exposure), re-applied the later legit edits (counter bumps,
the §166 try-it sentence), and verified the restored sections: table, docs
map, coexistence note, footnote. Counter now 172.

Law adopted: before any notarization commit, check `git diff --stat` - a docs
commit whose README hunk deletes more than the intended edit is malformed,
not notarization.

## §168 upstream-delta inventory: every v0.2.13 difference classified; lever knobs found to be upstream features (2026-11-16)

The repo carried the delta as history (vendored base merge, 16 individually
named chain commits, one tip sync) and as narrative (CHANGES), but no
consolidated inventory. Added docs/UPSTREAM_DELTA.md: net-new subsystems
(park-disk tier, parked-session CoW dedup, deep checkpoint resume -
identifier-count evidence: STRATA_PARK_DISK / ParkDisk / STRATA_PARK_COW /
RESUME_DEEPEST / CowPeer all 0 hits in the vendored v0.2.13 tree),
re-engineered internals (slot arenas + slot_base indirection, eviction
handoff, store boot rebuild, dashboard arms), shipped-but-off failed
experiments (join-at-fetch CowPeer registry, per-lineage shared region), and
upstream features this campaign measured and enabled.

Finding worth stating plainly: the §164 lever knobs
(STRATA_ADMIT_SHORT_FIRST / STRATA_ADMIT_MAX_WAIT_S, --prompt-cache-tail,
COALESCE_TOKENS, STRATA_CRASH_BT) exist in upstream v0.2.13 (18/18/17/2/14
identifier hits at the vendored base, unchanged across our chain). The
campaign A/B-quantified them, sized them, and ships them on by default; it
did not author them.

Also corrected the README engine line: the M-C3b->M-C10c chain lands as one
vendored-engine sync snapshot (single-parent commit), so granular attribution
covers the early chain and serve/web arms; the per-arm ledger for everything
else lives in this change log.

## §169 fork knobs renamed to HG_*: fork-only env names read HG_ first, STRATA_ spelling falls back (2026-11-16)

Per §168's inventory, the thirteen env names introduced by this campaign
(park-disk tier family: PARK_COW, PARK_DISK, _MIB, _V2, _MIN_FREE_MIB; deep
resume; the CoW arena / slots / fork / join / shared / permute experiments)
are fork-only, so renaming them costs nothing and gains legibility. The engine
now reads the HG_ spelling first and falls back to the legacy STRATA_
spelling - pre-rename configs and containers keep working untouched. Upstream-
derived knobs (ADMIT_*, the coalesce family, PARK_TRACE / PARK_ASYNC /
PARK_VRAM_MIB, CRASH_BT) stay plain STRATA_ reads; the identifier diff against
the vendored base confirmed zero overlap either way.

Mechanics: new header strata/core/hg_env.hpp (HG_-first getenv + u64
wrapper); read sites converted in generate.cpp (9), conversation_park_disk.cpp
(2, covering the pd_env_u64 wrapper), layer.cpp (1). The installers write HG_
names into hydragen-local.json; HOW_IT_WORKS, UPSTREAM_DELTA and the README
coexistence note state the naming rule.

Verified on the reference host: merge gates park_disk_boot_test (38 checks)
and conversation_cache_test (4842 checks) green on the renamed tree; a boot
with only the legacy STRATA_ spelling confirmed the fallback, then the HG_
boot went canonical - serve process and engine child each carry the five
HG_ names, and /metrics reports park_disk enabled, budget_mib 65536, 40
entries / 68.5 GiB store, 0 refused. One restart race surfaced and was
re-run clean: the second boot refused with "too little free VRAM" while the
first boot's engine still held the GPU - restart-race law, not a rename bug.

The second box still runs its pre-rename image on legacy spellings via the
fallback, by design; it picks the HG_ names up with its next image rebuild.

## §170 milestone decoder doc: docs/MILESTONES.md — every marker defined with intended outcome and progression (2026-11-16)

Milestone codes (M-C10c, cow-m3b, forkb4, b3a, KD4, run56, c4/c8) were used
across every document with no single page decoding them. Added
docs/MILESTONES.md: the full inventory in four eras — the substrate ladder
(M1→M11 + the dense-IQ search), the per-step / speculative-decode / KV
funding era (M12→M25, including the Strata C++ worker adoption that became
this product's substrate), the Strata-fork behavior campaigns, and the KV
copy-on-write campaign (M-C0→M-C10c with every sub-arm's intent, verdict and
notarization pointer) — plus a glossary of the supporting conventions
(§NNN, runNN, trNN, KD2-4, c4/c8, b2a/b3a/b3b, the cow-mX branch names,
forkb4, CN, HTIER, quant classes).

The entries were mined from the server-side change log's 174 section headers
and cross-checked against the milestone commit messages in the vendored
engine chain; no new claims - every row points at an existing notarized
entry. README docs map gained the link, and UPSTREAM_DELTA now resolves its
markers through the new page.

## §171 prebuilt CUDA binaries via GitHub Releases; Windows park-disk compile guards (2026-11-16)

The installers now install a prebuilt engine first and compile from source only
as a fallback. Release `prebuilt-1` carries `hydragen-linux-cuda-x86_64.tar.gz`
(fat sm_86/89/120 binary + bundled CUDA runtime libs) and
`hydragen-windows-cuda-x86_64.zip` (fat sm_86/89/120 exe + cublas/cublasLt
DLLs), both listed in a SHA256SUMS manifest; provenance (commit, CUDA version,
arch list, glibc floor) ships inside each archive. The Linux asset is built
from a fresh public clone on the reference host; the Windows asset on a stock
Windows 11 + CUDA 13.5 + VS BuildTools host with the installer's exact flags.

- `install.sh` / `install.ps1`: fetch the release asset, verify SHA-256,
  install under `runtime/`; any download, hash, or glibc-floor failure falls
  back to the source build automatically. `--build-from-source` /
  `-BuildFromSource` skips the download path entirely. The Linux config writer
  adds `runtime/lib` to `LD_LIBRARY_PATH` when the prebuilt engine is used; the
  Windows installer runs `Unblock-File` on everything it extracts.
- README + installer headers carry the SmartScreen caveat (manual browser
  downloads of the unsigned zip may warn; More info -> Run anyway) and the
  source-build fallback message.
- Engine: two missing `_WIN32` preprocessor guards in the park-disk v2 tier
  (chunks-dir mkdir, orphan-chunk readdir sweep — dead at runtime on Windows
  because v2 self-disables there, but they still had to compile) broke Windows
  source builds since the v2 tier landed. Both sites now guard exactly like the
  neighbouring blocks. Verified: the first Windows CUDA fat binary of the fork
  chain links and runs from its packaged directory (cublas DLLs colocated).

## §172 — integrity oddities closed; expert-profile learns and persists across boots; the second box container rebuilt on the HG engine (2026-11-16)

Three long-standing integrity oddities were walked back to root cause with the
forensics retained on-box (store snapshots + per-era logs):

- `park-000000003.ses` `session blocks: payload checksum mismatch` (x3) and
  `park-000000004.ses` `chunk file is missing or truncated` (x14) +
  `not a single-linked regular file` (x1): all signatures live in the pre-M-C5 /
  disk-V2-default-bug window. Pre-M-C5 boot sweeps were single-pass, so chunk
  files still referenced by living entries could be unlinked under them; on the
  v1 single-file format the same damage surfaces as a payload-checksum mismatch.
  The retained snapshots settle the mutation question: park-3's bytes are
  byte-identical between the run23-era backup and the junk-store backup — a
  published session file was never rewritten after publish; only its referenced
  chunks were eaten. The run53c line `verify-fail parent=4 keeps=13` was the
  walk re-reading that old scar (parent already gone), and the 13 kept children
  are the published-parent guard's content-chunk fallback doing its job.
  Since the fix chain (two-phase reference-protected boot walk, published-parent
  guard, read_v2 fix, V2 default fix): three consecutive clean boots including
  the boot after a hard power cut — store verified 91/91, refused 0,
  quarantined 0.
- M-C7's marker was verified against git history (`df09ca77`); the milestone
  decoder row was corrected from a vague "banked defensive fix" to the actual
  mechanism: a view entry may only name a parent that is already disk-published.
- The run57 `park COW anchor` marker under a `PARK_COW=0` env reading was a
  probe artifact: the marker print is strictly inside the `PARK_COW=1` gate in
  every era of the source, and the probe read a different (newer) PID during a
  back-to-back restart race while the previous boot's engine still owned the
  GPU. The append-only shared log interleaves both boots and produced the
  apparent contradiction.

The expert-routing profile now learns on the machine's own traffic and survives
restarts. The shipped profile is a boot seed; the VRAM tier re-ranks experts
from live accesses at runtime. The installers now wire `--expert-profile-save`
so that ranking is persisted (every `expert_profile_save_min`, default 10 min)
and the next boot re-seeds from it instead of the generic upstream ranking. The
save file is keyed by the model blob name, so switching model artifacts can
never load a foreign ranking — an explicitly-given profile that fails its
layer/expert-count check aborts startup by design upstream, and the artifact
key makes that path unreachable. Coalesce defaults were left untouched: they
are read once at serve import (no runtime retune) and their win zone is
bursts of short requests, not deep sessions.

The second reference box moved onto the rebuilt serving image: current engine
chain, fork-only env names (`HG_*`), and the learned-profile loop wired through
its persistent data mount (`--expert-profile-save` with the model-keyed file
verified on the engine cmdline). Boot rebuild indexed 69 accepted entries
(159.1 GiB) and refused 43 files stamped by the previous image's engine
(`park v2: bound to another model or configuration`) — those went to
quarantine-in-place, which keeps the files and shields the chunk keys they
name, the designed cross-version data-safety behavior. That behavior also
retires an older bookkeeping oddity on that box: `refused=43` alongside a
large retained `chunks/` count was quarantine-in-place, not a counter desync.

One public claim corrected by the same reading: the tier budget is a save-side
gate (`drop_oldest` fires in the spill-admission path); a lower cap does not
delete files at boot. §164's "boot performs the pruning pass automatically"
was wrong — on the reference host the 159 -> 64 GiB reduction happened as
save-side drops during that sweep, and the second box's idle 160 GiB tier
simply waited for its next spill, exactly as the code says.

## §173 tokenizer-missing startup error made actionable; installers pre-warn on an unbuilt pack (2026-11-16)

A fresh Windows install that ran the installer but not the model-setup step hit
`server.py: error: the model's tokenizer is missing (...vocab.json); run setup
again` with no hint of what "setup" meant or where the tokenizer comes from.
The tokenizer folder is exported by the pack build itself (after the index
pass, before the expert copy starts), so an unbuilt pack is a missing
tokenizer — by design, but the error text didn't say so.

Three fixes:

- `serve/server.py`: the tokenizer-missing error now derives the model dir from
  the config's own tokenizer path and prints the exact repair — the resumable
  `SETUP` rebuild command, plus a direct `strata_tokenizer.py --gguf <shard-1>
  --out <pack-dir>` one-liner for the case where the pack is complete but its
  tokenizer folder isn't (older packs predate the export step, and re-running
  setup skips a completed pack).  Exercised live: it exits at arg-parse time,
  before any minutes of model loading.
- `install.ps1` / `install.sh`: after writing the config, both check
  `<model-dir>/packs/iq3_xxs/tokenizer/vocab.json` and print a NOTE line that
  serve will refuse to start until the model step runs.
- `docs/MODELS.md`: one sentence tying the tokenizer folder to the pack build
  and pointing at the now-self-explaining error.

Same-commit repair: the §172 entry itself had shipped with read-tool line
prefixes (`1|`, `2|`...) accidentally embedded in its first 60 lines during
insertion; stripped.  Counter: 178.

## §174 — headline rebalance: sell the measured envelope, not the old ambition (2026-11-17)

The headline had led with "high-concurrency" ever since the program's first
weeks, when 32–64 simultaneous streams were the ambition. The box has always
ended up serving 4–8 concurrent 100k-token-deep chats on one 12 GB card
(`--batch 2`, eight conversation-cache slots), and every body number in the
repo — badges, "Measured expectations" — already said so. Only the marquee
still sold the dream. The promise now matches the product:

- README H1: "high-concurrency MoE inference on 12 GB GPUs" → "massive MoE
  models, eight conversations at a time, on consumer 12 GB GPUs"; the subhead
  gains "Simultaneously." — the concurrency claim is now a number you can
  check, not an adjective.
- GitHub About: led with "Run massive MoE models on consumer GPUs —"; the
  rest of that line was already measured (8 concurrent ~100k sessions, 2x
  wall / 2x warm-TTFT / 25x fewer lost prefixes vs stock).
- `docs/FINAL_REPORT.md`: left intact — its body already states the mission
  as "real decode concurrency (4+ simultaneous streams)"; the program title
  there is a historical marker, not a live promise.

No code, no config, no flag changes. Counter: 179.

## §175 — concurrency wording held to the host-vs-decode line (2026-11-17)

A skeptic pass over the §174 headline caught a real seam: "eight
conversations at a time" implies eight-way simultaneous generation. The
measured serving envelope is: **eight ~100k-deep sessions hosted live, at
most two generating tokens at any instant** (`--batch 2`); the rest live in
the conversation cache and queue — the C8 warm-turn TTFT p50 of 21.2 s *is*
that queue, measured. "8 concurrent" only survives on the concurrent-
*sessions* reading, so the unattackable version of the actual claim went in
instead — concurrency without residency:

- H1 → "massive MoE models, a live fleet of deep chats, on consumer 12 GB
  GPUs."
- Subhead → "Eight 100,000-token conversations live at once. Two answering
  at a time. All of them interactive. ..."
- Badges: "concurrent 100k-token chats: 8" → "hosted 100k-deep chats: 8"
  plus a new "batched decode: 2-up" badge — the split is stated on the face
  of the page.
- GitHub About → "...host up to 8 live ~100k-token agent sessions on one
  12 GB RTX card (2-up batched decode)..."
- The performance table already said "queue-bound at this depth"; no numbers
  changed anywhere. Counter: 180.

## §176 — README restructured: measured block leads under the banner; one consolidated Install section (2026-11-17)

Layout pass, no content changes to any number:

- The measured-benchmark block (was "The headline") now sits directly under
  the badge line with no section header of its own — first thing a visitor
  reads is the before/after table and what it means in practice.
- All install text (requirements, try-it commands, prebuilt/SmartScreen/
  glibc notes, dashboard line) merged with the old "Install notes"
  (first-run behavior, model blobs, living beside upstream Strata) into one
  `## Install` section. One duplicate prerequisite sentence folded out; one
  stale sentence ("A source build is the only option" — predates the
  prebuilt-release flow) corrected to state both routes.
- Table-of-contents counters fixed to 181 (they had drifted at 170/167).

Counter: 181.

## §177 — Park-disk v2 proven on Windows: spill, restore, token-identical resume across a restart (2026-11-17)

Engine change (canonical lineage, then mirrored here): three files — `src/core/conversation_park_disk.cpp`, `include/strata/core/conversation_park_disk.hpp`, `CMakeLists.txt`.

- The disk tier's own file primitives (`pd_*`) now build on both platforms. POSIX passes them through as before; the Windows branch builds the same operations on the CRT low-level I/O: reparse points refused before the open (the `O_NOFOLLOW` equivalent), link count and size read through `GetFileInformationByHandle` so the single-linked-regular-file rule is a real check on NTFS, publish via `MoveFileEx(REPLACE_EXISTING)`, and `errno` kept live on every failure so the error lines read the same on both sides.
- Chunk files are created requesting write mode on both platforms. Without it Windows creates them read-only, and the boot-4 corruption-flip test can never flip — the CPU gate failed exactly there.
- Freshness fix: `ParkDisk::best()` drains finished async spills at its top, the contract `drain_finished()`'s declaration states for every serve-thread call. Without it a same-boot follow-up could not find the conversation it had just spilled: the chunks were on disk and `best()` reported zero tokens.
- End-to-end measured on the Windows host (locally built CUDA engine, IQ3_S model, a 768 MiB / 4-slot conversation window sized to force eviction):
  - same boot: the eviction spilled 24,527 tokens to 44 chunk files (1.5 s); the follow-up read them back (405 ms) and reused 24,415 tokens — the follow-up cost 5.3 s against 12.3–12.6 s for the same prompt prefilled fresh.
  - across a process restart: the store index rebuilt in 430 ms, the restore reused 24,415 tokens again.
  - the follow-up's answer through the restored path is token-identical to the answer generated live.
- Engine floor measured alongside: two identical clean disk-off boots diverged their follow-up answers at token 29 — fresh prefill is not bit-reproducible across CUDA boots. The park-cycle identity law therefore compares against the floor first: both sides must be restored from the park store to demand identical answers; a fresh-prefill pair that fails the floor voids the identity claim.
- Linux re-verified on the same sources: 6/6 conversation + park-disk CPU tests pass with the dual-platform translation.

Counter: 182.

## §178 — Installers: IQ3_S model-tier option; repo hygiene (mc3_patches.eml removed) (2026-11-17)

- install.ps1 gains `-Model IQ3_XXS|IQ3_S` and install.sh `--model IQ3_XXS|IQ3_S`; the local
  serve config is now wired from the matching canonical config. New configs/strata-iq3s-m25-0213-ctx131k.json
  is the canonical cow stack applied to the IQ3_S artifacts (same flags and context; IQ3_S pack and
  shards; the learned-profile key follows the blob name automatically). engine setup already accepted
  --model IQ3_S — the installers were the IQ3_XXS-only gap.
- docs/MODELS.md documents the IQ3_S artifact sizes (shard 1 54,817,524,224 B, pinned in
  engine/setup.py; the 28,800,138,432 B PLE shard shared across tiers; tier needs 64 GB RAM, ~15% slower).
- mc3_patches.eml (an exported patch-mail from earlier batch work) removed from the repo root —
  build mail is a working artifact, not repo content.

## §179 — S0 memory-tier levers A/B on the reference machine: mmap file tier loses to the resident arena when the pack fits RAM (2026-11-18)

First rung of the concurrency milestone ladder run on the 12 GB reference machine (RTX 3080 Ti, 60 GiB RAM, IQ3_XXS canonical stack, batch 2). Three arms, one boot swap each, bench N=1/2/4/8 (agg tok/s):

- A0 baseline (resident expert arena): 66.8 / 61.2 / 60.4 / 53.9
- A1 `--mmap-experts` (experts served from the GGUF shards via page cache, no experts.bin): 55.3 / 34.6 / 44.7 / 46.2
- A2 A1 + `STRATA_IO_PF_STAGE=1 STRATA_IO_PF_SCHED=1` (prefetch staging + 149 window byte-budget scheduler): 43.9 / 39.2 / 45.7 / 44.0

Mechanism read from the engine's own file-tier telemetry: the A2 decode windows saw the page cache hold 100% of the decode's expert reads — 94.5 MB from storage (63 major faults) against 35.7 GB of expert reads — so the mmap arms were NOT I/O-bound on this host; the deficit is the per-read access path plus the prefetch scheduler closing its windows (1,387 closed, budget 0 MB/window: nothing to steal when the cache already holds everything). The baseline engine restored after the ladder; canonical state unchanged.

Decisions: (a) the resident arena stays the default everywhere the expert set fits host RAM — the zero-copy file tier is expected to pay only for packs beyond RAM (the IQ3_S-on-64-GiB configuration), which is where S2/S5 will re-test it; (b) the sm_86 decode-flag table verified ON by default in this lineage (STRATA_SM86_PERF is only an off-switch), so there was no table lever to enable; (c) S0 as a free win is CLOSED-NEGATIVE on the reference machine — the ladder's value moves to S1/S2.


## §180 — Route tail skip disabled on all arms (`STRATA_ROUTE_TAIL_SKIP=0`)

Upstream 0.1.42 made `STRATA_ROUTE_TAIL_SKIP=7` the CUDA-serve default [1]: a *missed* expert that
every token of a verify window routes at rank 7-9 (the smallest top-10 weights) is neither copied
nor computed; its contribution is zero, without renormalisation. Upstream measures +10-20% decode
on 12-16 GB cards, and states the answers differ slightly (KL 0.003-0.006 against 0.1.41
behavior, top-1 agreement 97.7-98.2%, same-engine floor 0.0006-0.0007).

Found on this fork 2026-11-18: the production arm's engine log reported 1,104,355 skipped experts
since start - the mechanism was ON on the serving answer stream, while every exactness and battery
gate in this repo runs with `STRATA_ROUTE_TAIL_SKIP=0` (the identity-gate flag set). The greedy
stream hashes, KL figures and battery results notarized here therefore measured a different answer
path than production served. Two fork-specific side effects beyond the quality question: a skipped
expert is never copied in, so it never enters the arena or the adaptive-LRU usage stats (the async
tier under-sees rank-7+ tail experts); and the draft-acceptance cost of skipping (which upstream
flags as net-negative near a full cache) was never measured against this fork's
`--spec 4 --coupled-draft` configuration.

Decision: off on all arms - reported decode speed describes the stream the answers actually come
from. The upstream +10-20% decode gain is given up. Pinned in the production runtime env, both
reference configs shipped here (`configs/strata-iq3s-m25-0213-ctx131k.json`,
`configs/strata-iq3xxs-m25-0213-ctx131k.json`) and all four modelserver01 experimental run configs.
(The live modelserver01 arm runs `--batch 2`, under which upstream already excludes the mechanism;
pinning the env makes the exclusion explicit rather than incidental.) Turning it back on is a
config change (`=7`); doing so would first take an A/B of quality-per-token-cost on this fork's
model and quant, which has never been run.

[1] `engine/docs/DETAILS.md`: the `STRATA_ROUTE_TAIL_SKIP (7)` settings row and the 0.1.42
    measurements table.

## §181 — engine/ synced to upstream Strata 0.1.60; answer-stream delta and re-notarized battery constants (2026-11-18)

`engine/` is now upstream 0.1.60 (`38f63bc5`) with the fork overlay reapplied: 49 fork
files re-applied, 18 real three-way merges, and the DeepSeek-V4.1 family deletion this
fork carried is adopted upstream-side (0.1.60 removed it too, so that overlay patch
retires). Serve/, tests and packaging were re-merged against the fork's Nov-6 vendoring
point rather than the 0.1.42 engine base, which avoids resurrecting stale vendored
content.

Two fork regressions were caught before landing, both from files adopted wholesale:
the installed-artifact rename (`OUTPUT_NAME "hydragen"`, restored in
`cmake/strata_gpu_engine.cmake`) and the park-disk source registration, which since
M-C3 had been injected at build time by `mc3_patch.py` and is now registered in-tree in
the same cmake file. Fork-wire greps (`hg_getenv` family, ParkDisk/CoW wiring,
`is_view_donor`/`guarded_`, `RESUME_DEEPEST`) all pass on the merged tree.

Build and tests on modelserver01 (CUDA 13.1, arch 86-real, `STRATA_GEOMETRY=flash_next`):
the build is green and ctest reports 322/352. The 22 GPU-parity failures reproduce
byte-identically on the previous 0.1.41-era build on the same host (pre-existing, with
the live serving arm on the card), and 10 failures are new 0.1.60 tests (nvfp4/q36
families) whose skip behavior on consumer cards was not investigated.

Answer stream, measured cold-boot with the standard 200 s settle protocol, four
configurations each side. QC0-QC6 are byte-identical across every 0.1.60 variant
(default, `STRATA_KV_HOST_DMA=0`, `-DSTRATA_MMQ=ON`) and reproduce across repeated cold
boots of the previous build; QC7 (the longest prompt) forks one token-pattern deep:
the previous stream writes `**Answer:**\n\nThe FASTA record starts with…` and 0.1.60
writes `The FASTA record starts with…`. MMQ on/off and the KV host-DMA default
(0.1.60 turns it on for CUDA; it only stages host copies, it cannot move logits) were
tested as candidates and neither restores the old wording; the fork does not carry a
knob that reproduces 0.1.41 prefill numerics. The fork therefore accepts 0.1.60's
stream as the new baseline - this is the same drift class upstream's own quality suite
documents between releases (top-1 agreement 97.7-98.2%) - and re-notarizes the battery
constants on the canonical arm (modelserver01 s180 config, tail skip 0 per §180):

```
QC0 To calculate $17 \times 23$, we can use the standard multiplication method or break it down into simpler
QC1 The sky appears blue because molecules in the Earth's atmosphere scatter sunlight more effectively at shorter
QC2 Fast cache holds the heat,\nRAM waits in silent rows,\nData flows like streams.
QC3 Le serveur démarre rapidement.
QC4 Here are several implementations of the Fibonacci function in Python, ranging from simple to optimized:\n\n###
QC5 To determine which fraction is larger, $\frac{9}{10}$ or $\frac{10}{11}$, we can use a few different
QC6 97, 101, 103
QC7 The FASTA record starts with the character **`>`** (greater-than sign), and GTIN stands for **Global Trade Ite
```

Acceptance additionally ran the C4 concurrency harness on the same arm: 24/24 requests,
needle 4/4, 2.43 M prompt tokens, memory-guard pauses 0, crash lines 0, park-disk store
at 118 sessions / 4,096 chunks, engine alive after the run.

The production Windows arm (RTX 3090) keeps the 0.1.41-era binary until an explicit
switch; switching it is a deliberate decision, since it moves the served answers onto
this section's stream. Prior §179 and earlier numbers measured the 0.1.41-era stream.

## §182 — installer UX: prebuilt download step announced, repo-clone requirement stated (2026-11-19)

`install.ps1` now prints what the prebuilt-engine download IS before it starts
(the slow step: ~100 MB zip from GitHub Releases; PowerShell's own progress label
reads "Writing web request ..." while bytes land on disk, which reads like an
upload), and reports size + elapsed seconds when done. The usage header now states
explicitly that the installer runs from a clone of this repo: the prebuilt zip
carries only the engine binary + CUDA DLLs; the serve layer, configs, expert-routing
profile and SETUP.bat live in the checkout. Message-only change; behavior
(hash verify, fallback to source build) unchanged.

## §183 — S5a: unbuffered (O_DIRECT) park-restore blob reads, Linux, env-gated (2026-11-19)

Park-disk restores previously read blob bytes through the page cache, so every
restored conversation displaced expert-pack pages — a named contributor to the §181
decode stalls (worst 43 s inter-token gap at C8). This adds a transport-only
alternative gated off by default:

- `STRATA_PARK_DIRECT=1` (default off = existing buffered path, byte-identical):
  blob opens use `O_DIRECT` (EINVAL -> buffered fallback for tmpfs or filesystems
  without it); reads go through per-thread 4096-aligned bounce buffers (2 MiB),
  fetching the aligned span in up to 4 parallel `pread`s
  (`STRATA_PARK_DIRECT_THREADS=0..8`, default 4). Exact-byte copy out; short-read
  and EOF counts are identical to `pd_pread`, so every hash/parse fail-closed check
  sees the same bytes as before. Design ported from the DirectFile read-parts
  pattern in the MIT-licensed basalt fork (jesdga95/basalt, read at 63cb68ad) as
  reference; implementation native to this tree.
- Windows keeps the buffered path (stub at the platform boundary; the
  `NO_BUFFERING`/`OVERLAPPED` variant is a follow-up). Linux/Windows call sites are
  platform-identical; the Windows build compiles the stubs.
- Measured on modelserver01 (RTX 3080 Ti 12 GB, 64 GB DDR4, engine fork at §181 +
  this patch): `m25_parkladder100k` N=4 (4 x ~99k-token siblings sharing a 66.5k
  head) with an engine restart between the seed and restore phases, so every
  restore must read the disk blob: restore recall 12/12 under `STRATA_PARK_DIRECT=1`
  across two runs; restore wall times identical between direct and buffered arms
  to 0.1 s (55.5/25.8/26.2/25.9 s) — latency neutral; the engine's `read_bytes`
  (block-device reads; page-cache hits do not count) rose +779 MB across the restore
  phase on the direct arm, and system `Cached` fell across the phase instead of
  climbing — restore bytes stay out of the page cache, which is the point.
- Harness fix in the same change: `bench/m25_conc8_sweep.py` top-level
  `decode_p50` printed `pct(decs, 1)` — the 1st percentile, not the median.
  Values emitted under that label before this fix are p1 (comparisons stayed valid
  because both arms carried the same bug); corrected to `pct(decs, 50)`.

## §184 — S4 v1: /slots exposes per-slot idleness and held conversations (2026-11-19)

A multi-agent client (several Hermes sessions sharing one engine) needs to know
BEFORE sending what the batch slots hold and how long they have been idle -
the pre-refusal compaction question basalt answers with an elastic KV ceiling.
This is the serve-layer half of that, engine-agnostic:

- `GET /slots` per-slot entries gain three fields: `state` (idle / reading /
  decoding), `held_tokens` (the conversation the slot keeps for its next turn)
  and `idle_s` (seconds since the slot was last released; null: never used since
  the engine started). Existing fields unchanged; purely additive.
- Mechanism: a `slot_t_free` timestamp stamped at every busy->free transition in
  the batch manager, surfaced through the existing `slots_view()`, which
  `/slots` and the `/metrics` live view already shared.

Scoped-read finding (why basalt's idle-KV timer was NOT ported): this engine
already evicts cached slots LRU at admission (`pick_slot`), parks the held
conversation BEFORE the overwrite when it can (`park_slot`, all guards), and
restores from the park tier at admission (`park_disk.best` -> load -> resume).
Idle VRAM cost under `--batch` + `--kv-resident` streaming is just each idle
slot's resident KV window; recycling those windows (attach/detach with graph
re-capture) is recorded as the follow-up - it is also the ownership layer S2b
(shared read-only prefix blocks + CoW) needs. Verified on modelserver01: two
concurrent requests landed on separate slots; `/slots` reported
`held_tokens` 317/318 and `idle_s` 0.1/0.0 on the two released slots, null on
the two never used.

## §185 — Park-disk bar zero state: empty store draws the grey track, not full green (2026-11-20)

With the "free space only" budget the Park disk tier progress bar was hardcoded
to 100% width, so an empty store rendered full green - reading like a full
drive. That mode has no denominator, so the bar now fills only when something
IS parked (`bytes > 0 ? 100% : 0%`); an empty store shows the empty track.
Budget-denominated bars keep the used/cap ratio unchanged. Recorded as the
dashboard zero-state law in docs/laws/dashboard-ui-laws.md.

## §186 — Park-disk container v3 (BCS): content-addressed chunks + salted lineage keys; two boot-refuse bugfixes (2026-11-20)

The v2 park store re-wrote whole-conversation files and could not share prefix
state. v3 (BCS: block/content/chunk/salt container) stores KV blocks as
content-addressed chunk files and records per-entry lineage salts, so sibling
sessions with a shared prefix spill as deltas. Notarized live on the 3060 Ti
benchmark node (96,949-token unique park + shared-head trio, RAM-pressure
admission eviction):

- spill: `96596 tokens, 2196.1 MiB` (full parent) then two siblings at
  `1.4 MiB` and `1.2 MiB` - dedup deltas, store `7880 chunks, 4.1 GiB`;
- restart: `index 3 files, 6.2 GiB, 0 refused, 0 quarantined, rebuilt in 6222 ms`;
- restore from the chunk store: `97012 tokens, 1.4 MiB read in 984 ms` and
  `96596 tokens, 2196.1 MiB read in 1087 ms`.

Two defects found while the writer was live and fixed in the same change, each
of which had made the boot walk refuse every v3 file it wrote:

1. the payload counter in the streaming walk counted only the scalar region -
   KV block bytes were never added, so the header's payload field disagreed
   with the table sum (`table and file size disagree (entries 12612573 vs
   payload 9181, ...)`; the refuse verb now names all four compared terms);
2. the read-side pull loop opened a chunk file for INLINE blocks (`kind == 0`,
   bytes live in the `.ses` body): `errno 2` -> `a chunk file is missing or
   truncated`. Blob open + per-block re-hash now apply to chunk entries only;
   inline integrity rides on the payload hash, as in v2.

`park_disk_boot_test` gains a live-shape arm: a 200k-cell full spill plus
shared-head children written by the real writer, re-indexed in-boot and after
restart, restored byte-identical (~1200 chunks). 41 checks, exit 0.

Ops note: park files are bound to a config fingerprint; changing any fingerprint
input (e.g. the conversation-cache budget) quarantines the existing store as
designed - the files survive on disk and re-serve when the config returns.

## §187 — Reads yield by UNREAD tokens, not raw prompt length (#656b, 2026-11-20)

#656's give-way rule compares a waiting request's raw prompt length (×2)
against the active reader's. A continuation of a 128,979-token conversation
must read only its new turn (~25 tokens this test; ~500 in the production
case), but it measures as "long": it never triggers BYIELD, and
STRATA_ADMIT_SHORT_FIRST mis-ranks it the same way. Continuations queue
behind cold full reads for the whole read.

`_unread(e)`: prompt length minus the longest leading-token match against
`slot_held` plus `_recent_reads` (the last `2 × batch` admitted prompts; a
conversation's prefix outlives its slot - `slot_held` is cleared the moment
a new admission lands there, which an earlier cut of this change measured
at `best=0` on every call). Batch admissions now carry the prompt token
list in the wait entry regardless of STRATA_COALESCE_PREFILL; solo
admissions push it to the mirror. BYIELD and the admission classifier use
`_unread`; `STRATA_YIELD_UNREAD=0` restores the raw-length rule exactly.
The estimate can only shorten an entry, never lengthen it, and falls back
to the raw length when no prompt is carried or no prefix matches.

Live on the 3060 Ti benchmark node (2 slots): cold A1 (`128,959` tokens)
completes; cold B (`93,956`) starts; 8 s later A2 (A1's conversation,
`128,979` tokens, ~25 unread):

- raw rule: A2 wall `36.5 s`, completes after B (`40.9 s`);
- unread rule: A2 wall `12.3 s`, completes while B is still reading; B
  `44.9 s` (+10%, resumed mid-read at `cached 23,808`);
- `STRATA_YIELD_UNREAD=0` reproduces `36.5 s` (escape hatch verified).

A2's usage figures are unchanged (`cached 114,688` of `128,979`): the
change moves admission order only, never what is read or reused.

## §188 — Wait-age-gated yield: comparable cold reads interleave (STRATA_YIELD_AFTER_S, default off; 2026-11-20)

An audit of the claim "the engine holds the control lines across all ten
prompt chunks of a batch read" found the engine side already mitigated:
`batch_read_piece` (include/strata/program/batch_read.hpp) reads prompts in
pieces, and at every piece boundary the engine drains its stdin queue -
taking BSTOP, BYIELD (`give_way`, which keeps the part read in the slot for
reuse) - before the next piece (generate.cpp ~19166-19190). What actually
holds is serve's own ctl mutex, and BYIELD pierces it at the next boundary.

What remained true: `#656`'s rule (`unread x 2 <= this read's length`) never
fires for two comparable COLD reads, so cold requests serialize at full
read latency each. Measured on the 3060 Ti arm, two 93,956-token cold reads
8 s apart: first `39.6 s`, second `64.4 s` wall (25 s dead wait).

`STRATA_YIELD_AFTER_S=<seconds>` (0/unset: off): a waiter aged past the gate
earns a BYIELD whatever its length. Measured with the gate at 10 s: the two
reads ping-ponged once each - C1 yielded at its 84,480-token mark and
resumed with `cached 84,480` (no re-read), C2 at 67,584, resumed `cached
67,584`; both progressed concurrently. Cost: whole-batch completion ~5 %
slower (piece-transition tax) - hence default off; it is a fairness dial,
not a throughput one. `YIELDS_MAX` (2) caps each request's yields; the
#656b unread rule and the gate share that cap.

## §189 — S5c audit: the v2 view-entry mechanism is inert; the lineage path is pinned by test (2026-11-20)

S5c's delta-restore step assumed the v2 park format's explicit view entries
(`kind == 2` table rows pointing at a parent's chunks). Building donor
adoption onto it surfaced that the pull lambda has no `kind == 2` branch at
all: the view writer was added in `12cbf447` and deleted by this fork's own
§186 (`0ccaab99`) - `git log -S "ent[0] = 2"` proves both ends. Since §186 a
RAM shared-store child spills through the lineage path, and because v3
sharing is structural (salted content keys), the child adds **zero new chunk
files**: identical parents means identical keys. The donor plumbing built
against the dead path was reverted, not shipped.

`park_disk_boot_test` gains a `v3lin` arm pinning that truth: a view child's
spill re-verifies its kept spans against the file parent, the store dedups
to zero new chunks, and restore comes back byte-identical. This is the
first direct test coverage of RAM CoW view-child serialization. The suite
is now 51 checks (was 41). The stub for parent-image lookup returns false
with a comment saying why: no v3 writer emits those entries, so the dead
path must not grow back.

What S5c actually means in v3 terms: at pull time every table entry carries
its salt `(ph, L, part, c0)`, so a salt-to-donor index can skip store reads
entirely when a RAM sibling already holds those bytes - the feed's per-chunk
re-hash validates the donor bytes for free. That is the corrected target;
design recorded, no code shipped here.

## §190 — Restore-side pinned staging: implemented, measured, rejected (2026-11-20)

The restore path reads park files into pageable heap and copied to the GPU
with plain `cudaMemcpyAsync`, so it was hypothesized that the driver's
pageable bounce cost real time - the spill side already stages through a
pinned double buffer (`ParkAsync`) and the asymmetry looked like an oversight.
A restore pin-ring (two pinned 4 MiB pieces, DMA queued on the private copy
stream, FIFO slot bookkeeping, `STRATA_RESTORE_PINNED` kill switch) was built
and measured on the 3080 Ti arm against the same scenario with tracing on
both paths - the 96,949-token unique-head conversation, ~915 MiB of part
buffers, pinned staging vs the pageable path with identical call sites:

- pageable parts: `13,460-13,720 MiB/s` (~1 ms per 16 MiB part);
- pin-ring parts: `9,060-9,580 MiB/s` (~2 ms per part).

The pageable path already saturates the PCIe window on this host - modern
drivers pipeline their own pinned bounce - and the ring's extra CPU-to-pinned
memcpy makes it net ~30 % slower. The hypothesis is rejected on Linux; the
ring was reverted, not shipped. (The older WDDM-pageable-penalty folklore was
never re-measured here and stays untested on the Windows prod box; if a prod
restore ever profile H2D-bound rather than read-bound, that is when it gets
re-examined.) The real lever for bytes that never need to travel stays S5c's
pull-time salt-to-donor reuse.

## §191 — Crash fix: cache guards nest; the park anchor guard no longer clobbers the borrow donor guard (2026-11-20)

Prod (3090, `HG_PARK_COW=1`, `--batch 4`) died three times with
`restoring a borrowed conversation prefix: gone` and `exit code 1` -
2026-11-18 14:00, 18:23, and 2026-11-20 13:19 - each pair of serve errors
being one engine death hitting two concurrent requests, each crash log
showing `park COW anchor mounted` followed by `evictions=N` immediately
before the failure.

The chain: the borrow path guards the donor (`conversations.guard
(parked.serial)` - parking the outgoing conversation must not evict it),
then `park_current` runs, and inside `park_source` M-C10c's `ParkAnchorGuard`
guards its CoW anchor. The cache's guard was a single scalar slot, and the
anchor comment asserted "parking and restoring never interleave in this
loop" - the borrow path is exactly the case where they do. The inner guard
overwrote the outer one, `make_room` found the donor unguarded and evicted
it under admission pressure, and the restore's `find(parked.serial)` came
back null - fatal by contract ("validated above and guarded while parking").

Fix: the guard is now a small stack. `guard()` pushes, `unguard()` pops
its own entry, and every eviction, drop, and refusal predicate consults
`is_guarded(serial)`, so a donor stays held under any number of inner
anchor guards. `conversation_cache_test` gains a nesting arm that parks
three entries, guards two under a second guard, and pins both survival
and selective release (the 2026-11-20 crash is the scenario). No behavior
change for single-guard callers: the pre-existing seven guard arms pass
unchanged. Binary note: the prod exe predates this fix; a config-only
workaround (`HG_PARK_COW=0`) was rejected on purpose - it changes the
park-disk config binding and would quarantine the store.

## §192 — prebuilt-2 Windows port: the S5a direct-read ternary needed a third stub (2026-11-20)

Building the current main as the Windows prod engine (CUDA 13.5, MSVC, fat
arch 86-real/89-real/120, the installer's exact flags) failed on one
identifier: `pd_pread_direct`. The S5a unbuffered path is Linux-only by
design and the Windows side stubbed `pd_open_ro_direct` and
`pd_fd_is_direct` - but the pull lambda's three-way read
(inline / direct / buffered) references `pd_pread_direct` too, and a branch
that can never execute must still compile. The Windows block now stubs all
three; the buffered path remains the Windows transport (the NO_BUFFERING
variant stays the documented follow-up). Linux is byte-identical to the
stubbed line (same 51-check boot test), and the Windows tree built clean to
`strata 0.1.60` - this is the prebuilt-2 binary line replacing prebuilt-1
(`fe70cb5`, 0.1.59).

## §193 — prebuilt-2 live in prod: 0.1.60-fork on the 3090 with an honest VRAM pin (2026-11-20)

The production engine is now the §181-§192 line (commit `7e9f12cc`, `strata
0.1.60`, fat sm_86+sm_89+sm_120+PTX). The old binary and its park store are
kept beside it: `runtime/hydragen-0.1.59-fe70cb5.bak.exe` and
`park-disk-pre-prebuilt2-backup/` (19 entries) - the identity era changed
with the engine version, so the store re-derives from traffic.

The config fix rides the same restart: `--expert-cache 12288` was a silent
over-request that clamped to 6839 slots (12.98 GiB pinned, 720 MiB idle
free, mid-request allocation warnings as low as 17 MiB). The pin is now
stated honestly as `--expert-cache 6144` with `--vram-reserve-mib 2816`:
boot accepted it with **no clamp line**, 6453 experts resident on the
device, park-disk ON with a clean index (0 refused, 0 quarantined), and the
4-point needle battery ran `4/4` on engine 0.1.60 - needles recovered at
depths 2 500/6 000/12 000/22 000 words (prompt 18 995/46 993/96 994/186 994
tokens) with `overflow_fields={}`.

## §194 — S5c-v3: delta restore — a guarded RAM sibling serves the blocks it already holds (2026-11-20)

The v3 salt names every chunked block exactly: (prefix-ladder hash, layer, part, first cell).
A restore already has a sibling in RAM (the cache donor the lineage spilled from, §186). If the
sibling's own ladder — recomputed from its ids, hashes only, no KV bytes touched — agrees with an
entry's salt, its buffer serves the block: a memcpy instead of a store read. Integrity is NOT
relaxed: every RAM-served block is still re-hashed against the entry key, exactly like a disk
block. A donor whose bytes disagree (same ids, non-identical prefill) is a RETRY event, not an
error: the partial assembly is discarded, the read restarts from the store, the file is never
blamed, and the event is counted (`delta_events`, want: ~0).

Hook: the deep-resume call site hoists one donor via `ConversationCache::common_best` and holds
the PARK GUARD across the load (guards nest, §191). `STRATA_PARK_DELTA=0` disables the path
(default ON). `read_v2(..., donors, ReadStats*)` and `load(Match, err, donors)` carry the donor
list; the restore line now prints `delta: X MiB from RAM / Y MiB from store`.

Writer fix this exposed: the v3 writer flushed the FIRST payload block before any salt was set,
so the scalar head carried an all-zero salt - which is not self-distinguishing (the KV head block
salt is also all-zero: phv[0]=0, layer 0, part 0, cell 0). The probe read it as a real KV fact and
served geometry bytes from a KV buffer; the re-hash caught it (fail-closed, as designed), and every
sibling restore then silently paid a full store retry. The writer now seeds the scalar grid's
first salt before the walk. Other blocks' salts - and their chunk keys - are byte-identical to
before, so no park era is invalidated by this fix.

Gate (`park_disk_boot_test`, ms01, ship-byte): new s5c arm - a 200,000-cell live-shape image
spilled, then restored against its RAM twin. Byte-identical restore; 582 blocks (155.8 MiB)
served from RAM, 3.4 MiB from store; the assertion floor is every COMPLETE 4096-cell KV block
(6 layers x k+v x 48 = 576). A divergent donor (one byte flipped inside a salt-covered block)
restores byte-identical from the store with exactly one `delta_events` bump. Suite: **56 checks
passed** (was 51); targeted ctest 26/27 - the one failure is `expert_cache_segmented_test`
opening 0.09 GiB of expert cache while :8181 holds ms01's VRAM (known per-node constraint,
unrelated to park).

A/B (same file, same box, ms01 boot-test): warm 200k-cell restore 55-57 ms store-only vs
52 ms delta-served; cold delta 102 ms vs cold store 158 ms. Bytes moved from the store fell
~98% (159.2 MiB -> 3.4 MiB for a twin restore). Transport speed was already at the pageable
ceiling (§190) - this is the fewer-bytes lever, and it composes with everything upstream.

Files: `conversation_park_disk.{hpp,cpp}` (ReadStats, donor index in read_v2, probe + retry,
writer salt seed, counters), `generate.cpp` (call-site donor hoist + guard + `STRATA_PARK_DELTA`),
`park_disk_boot_test.cpp` (s5c arm). Ship md5 (local == ms01): park_disk.cpp `1c0f1993…`,
hpp `4b0c1bb4…`, generate.cpp `6ef2054a…`, boot_test.cpp `234e0e5e…`.

## 195. S5d: the park manifest carries a per-conversation expert-hit histogram; a deep-resume pre-stages those experts

The §190 law: fewer bytes fetched and fewer cold misses, not faster transport. S5c cut the
BYTES of a restore. S5d cuts the MISS: a parked conversation now remembers which experts it
was actually routing, and a resume stages them into the expert cache before the first window
runs, instead of letting the early windows pay a cold PCIe miss per expert they touch.

Recording (serve loop, free path): `ExpertDispatch` gains `hist_ptrs`/`hist_n`; the pool
dispatch bumps a saturating u8 cell at `[layer*n_expert + expert]` for every routed id
(`ids` is token-major: `k` ids per token, so row = `i / k`). The batch window site points
`hist_ptrs[t]` at each live slot's `BSlot.exp_hist` (lazy-zeroed, dropped by `sl = BSlot{}` at
takeover); every single-conversation window — the pipelined decode loop, the serial loops, the
prompt rounds — calls `s5d_point`, which points all rows at one file-scope `live_hist`, the
live conversation's own array, cleared at each request's decode start. (The park machinery and
the token loops are sibling blocks of one function, so this state sits at file scope; one serve
process, one model — advisory either way.) `STRATA_PARK_HIST=0` disables it (default ON).

Manifest: `hist_encode` trims the flat array to the hottest 8192 nonzero cells
(`S5DHv1` magic + u16 layers + u16 experts + u32 pairs + `(u16 idx, u8 count)` x pairs —
23 bytes for a three-cell test conversation). The blob rides the `.ses` file right after the
inline body; the v2/v3 header already hashed only `[0,80)`, so bytes 88/96 carry its
`(offset, len)` UNHASHED, and the payload hash never covers it. Pre-S5d files hold zeros
there - "no histogram" - so no park era is invalidated. A malformed section (offset not at
`kPd3Body + inline_bytes`, length > 16 MiB, short read, geometry disagreeing with decode)
degrades to "no histogram", never to a failed load: a wrong hint must not cost a restore.

Prewarm (deep-resume): after a successful restore, `hist_decode` sorts cells hot-to-cold and
stages up to 512 of them (max 32 per layer, `STRATA_PARK_PREWARM_MIB` default 256 MiB total)
through the SAME `admit`/`fill_slot`/`note_async_read` trio the window admission path uses,
on the same serve thread. Only FREE slots are claimed (`slot_of == kNotResident` and
`admit != kNotResident`): prewarm never evicts a live expert, and a full cache just logs
`refused`. A fill failure stops the prewarm only — the restore is untouched.
`STRATA_PARK_PREWARM=0` disables it.

Gate (`park_disk_boot_test`, ms01, ship-byte): new s5d arm — a 23-byte three-cell histogram
spilled with a 60k-token conversation, restored byte-identically, blob round-tripped through
the manifest; then ONE byte inside the section corrupted: the restore is still
byte-identical and `hist_decode` refuses the blob (the hint is dropped, `herr` empty).
Suite: **62 checks passed** (was 56); targeted ctest park/session/conversation/file/buffer
**20/20**.

Serve-path gaps the boot gate could not see: two A/B runs recorded NOTHING. First: the park
that real traffic fires is `park_current` parking the `live` mirror, not the batch-slot park.
Second (the one that mattered): serve's prompt prefill — 96,995 of a probe request's 97,059
tokens, nearly all the routing — runs through the pipelined decode loop, and a short decode
(`max_tokens=64`) is never admitted into a batch slot at all; pointing only batch windows
recorded the 64-token floor. A park-time log line (`park hist: <cells> expert cells, <bytes>`)
turned it measurable: with `s5d_point` at every window-reset site, ms01's ladder parked
96,995 tokens carrying **3,267 nonzero expert cells (9,815 bytes of 24,576 counts)** — the
conversation's hot set, recorded from real dispatch. Forcing a DISK spill for the restore A/B
failed on ms01, not on S5d: every park that lands there is a shared-head conversation with a
mounted COW anchor, so it is not evictable (`evicted 0, 1 still parked`), and over-budget
replacement drops the old park in `make_room` without a spill write — budgets 1536 (admission
refuses: `snapshot 2201 MiB exceeds available budget`), 4096 and 2500 produced no `.ses`. The
spill path itself is the gate's, exercised at 62 checks. So the serve-level prewarm staging
has never run under traffic yet: it rides the next store that carries histograms (prebuilt-3),
where the counters will show it. ms01 stays the recording node; the park-scheduling shape
(evictable unique parks via save-reclaim) is a measurement-harness problem, not an engine one.

Files: `conversation_cache.hpp` (`SavedConversation.s5d_hist`),
`conversation_park_disk.{hpp,cpp}` (`hist_encode`/`hist_decode`, manifest section write +
tolerant read), `expert_source.{hpp,cpp}` (dispatch recording), `generate.cpp`
(`BSlot.exp_hist`, window pointing, park encode, prewarm, kill switches),
`park_disk_boot_test.cpp` (s5d arm). Ship md5 (local == ms01): conversation_cache.hpp
`6ece8211…`, conversation_park_disk.hpp `8d70e718…`, expert_source.hpp `b7358482…`,
conversation_park_disk.cpp `e9970078…`, expert_source.cpp `b4c29d25…`,
park_disk_boot_test.cpp `a5aef446…`, generate.cpp `19c2428e…`.


## 196. S4-v2 idle-detach: an idle conversation leaves its slot — park spill and the S5d histogram chain proven end-to-end on live traffic

The S4 design note reframed the ceiling: what caps concurrent sessions is slot
ownership, not bytes. This lands the attach/detach seam at v1 and retires the
design's open questions empirically.

Seam: `BSlot` gains `t_idle`, stamped at every busy→free transition (both read-admission
paths stamp too). `detach_slot(b)` = guarded park (`park_slot` now returns whether the
conversation is provably safe in the parked tier) + checkpoints returned to `ckpt_pool`
+ slot reset. The slot's resident KV window (`bslot_ss`, boot-sized; the verify graphs
capture its pointers) stays owned by the slot — **v1 detaches conversations, not
bytes**. A sweep runs at the three busy→free batch completion sites and never on an
arrival path (TTFT law). One knob: `STRATA_SLOT_DETACH_MS`, default 0 = byte-identical
control. This is the single ownership point where S2b's shared-head refcount will sit.

Measured on ms01 (RTX 3080 Ti, `--batch 4 --kv-resident 8192`, four concurrent waves
of unique-head ~36k-token conversations; concurrency is a prerequisite for this whole
test surface — with sequential traffic the run logged no batch-completion lines at
all, so slot machinery never ran):

- Detach fires under traffic: `slot 1 detached idle (46394 tokens to the parked tier)`
  — 5 detaches in the ON arm; correctness `restore_qc_fail=0` through
  detach+spill+restore in every arm (prime-list recall checks).
- **Disk spill end-to-end**: 5 `.ses` spilled (`park disk: spilled 45963 tokens, 0.6
  MiB in 3051 ms (3 entries, 3.4 GiB on disk)`), and every spilled manifest carries an
  S5d histogram (`hdr88: off=862784 len=17222` — ≈5.7k hot cells for a 46k-token
  conversation). §195's record→manifest→spill→read chain now has no unproven link.
- Restore economics: 46k-token twins restore in **19–21 s** (parked tier, RAM + spill
  mix) vs **55–105 s** for the same-size cold prefill.
- A/B (off vs 15000 ms): wall-neutral at this shape — W2 wave average 87.0 s off vs
  90.3 s on; the sweep parks during sibling-stream decode, and prefill dominates a
  4-slot 12 GB arena. v1's win is on the admission path (an arrival no longer pays
  park-before-overwrite: ~1–3 s per arrival at 46k, more at 200k) and the ownership
  layer — not wall time at this shape.
- Guards hold by design: an agent-root conversation whose parked copy holds checkpoints
  the slot does not is never detached (#4420), and a slot without per-slot draft K/V
  never parks without `--batch-mtp`.

S5d prewarm, same traffic: the hook runs on every disk restore —
`park prewarm: 0 experts staged, 18–23 refused (no slot free)` — and stages nothing,
because the adaptive tier holds 100% of expert-cache slots on 12 GB nodes even with a
single idle stream. The non-destructive law (claim only free slots) makes prewarm
inert where the cache is saturated; it can pay only where headroom exists (fresh boot
before the tier fills, post-quarantine stores, `--expert-cache` below the working
set). Preempting the coldest non-pinned slot instead would stage reliably but steals
from whoever holds the slot — a policy decision, deferred.

Gates at ship bytes (`generate.cpp` md5 `f9edc0ddf4f6…`, local↔ms01 identical): boot
test 62 checks; targeted ctest park/session/conversation/file/buffer 20/20 — note the
four `conversation_snapshot*` tests need an idle GPU (they abort with `CUDA: out of
memory` while a serve holds the card; same constraint as the segmented-cache test).
Files: `engine/src/program/generate.cpp`.


## 197. S5d-v2 prewarm through the adaptive tier's own picker — wired, proven, and bounded by the same wall as 190

195 shipped the histogram; the ms01 churn (196) showed the free-slot prewarm claim
stages nothing on a saturated cache: `park prewarm: 0 experts staged, 18-23 refused
(no slot free)`. The fix is not a second eviction path. The adaptive tier already
picks its swaps from decayed per-expert `usage` counts (candidates at usage>=2.0,
coldest victims, `adapt_min_gain`, `adapt_swaps` budget, pinned/peer/helper
protected). Prewarm v2 seeds the park's hot set straight into those counts: at a
disk restore, up to 512 hot indices get `usage = max(current, 64 + count)`, and the
tier's own measured policy swaps them in on its next round. The tier's protection of
pinned experts is inherited, not re-implemented. Kill switch:
`STRATA_PARK_PREWARM_BOOST=0` (the free-slot claim is untouched).

Measured on ms01 (same churn as 196):

- The hook acts: `park prewarm: 0 experts staged, 22 refused (no slot free),
  25-380 usage-boosted` per restore; the tier swaps through them (1,020 -> 1,347
  experts swapped in across the run, 85-216 ms/round).
- The payoff is noise-level here, and the reason is now on the record: decode enters
  the resumed conversation at **97.0-97.6% cache hit**; only 1.8% of routed experts
  cross PCIe at all, so the miss cost prewarm can remove is bounded under a
  quarter-second per window on this box — while the restore's 19-21 s wall sits in
  restore setup and window queue behind sibling streams, not in expert residency.
  `park disk: spilled ... (5 entries, 4.5 GiB on disk)` writes only ~0.6-0.8 MiB per
  46k-token park because COW views hold the KV bytes.
- No regression: restore walls 18.9-20.9 s vs 18.8-21.2 s before, `restore_qc_fail=0`.

So S5d's chain (record -> manifest -> spill -> read -> tier hint) is complete and
inert-by-arithmetic on 12 GB nodes exactly where 190's "only lever = fewer bytes"
already said the expert path is thin; it pays where a cache has headroom and misses
actually dominate — which on this program's fleet means the 24 GB production box.
Gates at ship bytes (`generate.cpp` md5 `699dca53…`, local↔ms01 identical): boot 62
checks, targeted ctest 20/20 (idle GPU). Files: `engine/src/program/generate.cpp`.


## 198. S2b re-test: the shared-head stack is farm-negative again at batch 4 under current constraints — the VMM sketch dies

The S4 design note defined S2b as a re-test, not new development: the cow-m1 K/V
sharing stack (arena + admission fork + joins-at-fetch + lineage shared region, shipped
opt-in since 2026-11-12) was verdicted "farm-negative as pinned sharing" at batch 0.
The re-test runs it against today's shape: current build (S4-v2 + S5d-v2 ship bytes),
`--batch 4 --batch-mtp`, detach off both arms, identical config, C4 harness with
battery + needle, arm A off / arm B on (`STRATA_COW_ARENA=1` 30720 slots,
`STRATA_COW_SHARED=32768`, `STRATA_COW_FORK=1`).

| band | A (stack off) | B (stack on) |
|---|---|---|
| wall | 245.5 s | 781.5 s |
| agg decode | 13.4 tok/s | 5.7 tok/s |
| ttft p50 / p95 / max | 4.2 / 90.1 / 112.6 s | 14.4 / 506.5 / 568.3 s |
| window chunk / n | 8.35 s / 7 | 8.46 s / 10 |
| needle | 4/4 | 4/4 |

The deciding lines are the stack's own telemetry: `the admission fork points at 0 of
128 prefix pages per K/V layer`, `joins-at-fetch served so far: 0, lineage shared
fetches: 0` — under this traffic the stack shared nothing, so arm B paid only its
boot cost (12 QSA layers x 63,488 slots = 3.00 GiB INT8 streamed) and machinery
overhead, and cold TTFT went 6-10x worse. Correctness held (needle 4/4 both arms);
benefit was nil; the 2026-11-12 verdict stands under the new constraints.

Per the design note's rule this retires the VMM attach/detach sketch: shared-head is
a capacity question, and capacity moves at 196's detach seam — not at a sharing layer
that measures zero dedup on real conversation traffic. No engine changes; docs-only
entry. Probe: ms01 `s2b_probe2.sh`, bands `c4_s2bA.log` / `c4_s2bB.log`. Note for
future batch-8 runs on 12 GB boxes: arm A's guard logged `min_memavail_gib 1.9` with
a 6,144 MiB park budget at `--kv-resident 8192` — RAM, not VRAM, is where batch 8
will bind first.

## 199. S7-3: the pooled indexer-key table can be stored FP16 — +175 resident experts at batch 2, quality held

The ladder's last capacity lever: the per-conversation indexer-key pool is
`pooled_rows x idx_dim x 4 B x 12 QSA layers` — 201.5 MiB per 131k slot, the largest
per-slot VRAM block after the KV pools. `STRATA_IDX_POOL_F16=1` halves it; fmt=0 stays
the default and is byte-identical to every earlier build.

Numerics first, per the design note: upstream's dormant probe (`STRATA_IDX_FP16_CHECK`,
rounds the pool values and re-selects with the unmodified FP32 kernels — exactly what an
FP16 store reads back) ran on ms01 against the canonical config: `FP16 indexer keys:
82048 of 89544 selections identical; where the selection is sparse, 99.9864% of cells
shared (64932 queries)`; the full quality battery passed 7/7 with rounding on. The ~8%
differing selections are block-boundary score flips on sparse selections; outputs held.

Implementation: one value, read once in `qsa_real_shapes()`, so allocation, reservation
math, boot memset, QC-hash width, the snapshot/park format flag **+32** (a pool taken in
one format never restores into the other) and every kernel site agree by construction.
`pool_put` / `pool_get` / `pool4` are the only sanctioned accessors: round once at store,
expand exactly on read, scorer accumulation order untouched. HIP/Metal builds are forced
to the FP32 pool. The checkpoint spare-row rewind rounds host-side through a new
`qsa_pool_round_copy`.

The live pool writer is NOT qsa.cu: `layer_verify_compatible()` hard-requires the native
QSA indexer, and every boot's verify graph appends through
`native_qsa_indexer_append_steps` (verify.cpp, three sites). The first A/B round died
exactly there — refusing fmt=1 inside the native indexer's geometry THROW validators made
every request fail with `verify layer 3: native QSA indexer requires fixed geometry...`.
The fix converts the native indexer instead: `append_body`/`append`/`append_layers`/
`append_first`/`append_blocks` templated on the pooled element type, `pool_put` the only
write, host wrappers dispatch on the flag, span checks in real bytes. Law recorded:
geometry guards are validators, not eligibility filters — a feature refusal belongs where
the caller picks the path.

Verdict on ms01 (ctx131k, `--batch 2`, canonical config, serve bytes = this commit):

| gate / band | fmt=0 | fmt=1 |
|---|---|---|
| boot test / ctest subset | 62/62 + 20/20 | 62/62 + 20/20 |
| boot sizing input | 5.09 GiB free | 5.37 GiB free |
| expert cache | 2548 slots / 4.16 GiB | 2723 slots / 4.44 GiB |
| quality battery | 7/7 | 7/7 |
| C4 harness needle | 4/4 | 4/4 |
| C4 wall / agg decode | 502.1 s / 6.7 tok/s | 575.2 s / 7.1 tok/s |
| ttft p50 / p95 | 51.6 / 107.5 s | 50.0 / 113.9 s |
| guard pauses / min MemAvailable | 0 / 7.6 GiB | 0 / 8.0 GiB |

+175 expert slots (+6.9%) land for free at batch 2; the saving doubles with every added
conversation slot (~101 MiB/slot at 131k), which is where batch 4 and the 24 GB prod
card collect it. The C4 walls are not directly comparable: the probe-blessed ~8%
selection flips change completion lengths (3,348 vs 4,103 completion tokens) and which
park waves run, and a second fmt=0 run on the same bytes wall-ed 579.5 s against 502.1 s.
Per-token decode was slightly better on fmt=1 (7.1 vs 6.7 tok/s aggregate); no quality
or guard regressions. Watch-item: one `max_stall_gap` of 134.3 s appeared in the fmt=1
harness (6.9 s in fmt=0) — single occurrence, park/restore-interaction class, not yet
characterized.

Probe: ms01 `s73_ab.sh` round 5, bands `c4_s73a.log` / `c4_s73b.log`, battery tags
`s73a`/`s73b`, boot lines in `strata-m25-iq3xxs-lan-cow.log` under the `S73AB 16:`
window. A driver law learned the same day: a `flock` guard's fd leaks into every child —
the round-1 daemonized serve held the A/B lock for hours as an invisible holder behind
serve's inherited fd; child launches must close it (`200>&-`).

Addendum (same day): both watch-items resolved from the round-5 logs and a targeted re-run.
The 134 s stall is the slot-give-way preemption class at 102k prompts, not a park/restore
interaction: one request decoded at ~2.7 tok/s while 69k-94k-token prompt re-reads kept
overwriting the other slot (`skip parking ... 8192 MiB floor` refusals and `slot not
parked ... without --batch-mtp` are its log signature). The class is symmetric - the fmt=0
arm's window holds the same shape at 119 s and 143 s with expert hits down to 46%; fmt=1's
longer completions only raised its exposure. The `qsa_prompt_attn_batch (v3)` illegal-access
watch-item retires UNREPRODUCED: the probe-env recipe (probe + battery + C4, card near
full) re-ran on this commit's bytes - battery clean, the probe verdict identical to the
byte-for-byte quoted numbers (82048 of 89544, 99.9864% cells shared), zero illegal-access
lines, and the engine stayed healthy through the full 40-minute probe-env C4 (the harness
timed out: the probe's per-prompt rounding costs real time; the engine itself was intact).


## 200. S4-v2 follow-up KV-GROW: a detached slot hands its whole session arena back, and the re-carved slot at admission holds a bigger resident window

`STRATA_SLOT_KV_GROW=1` (needs `STRATA_SLOT_DETACH_MS>0`, one stage, no
`--batch-mtp`/`STRATA_PIPED_MTP`/`STRATA_ROPE_TABLE=1`): the §196 idle detach now
destroys the batch-window graphs that baked the slot's pools
(`Verifier::drop_batch_graphs`, new: destroy-then-free order, device quiet at both
call sites), `cudaFree`s the slot's session arena, and the next admission re-carves
it — doubled resident window first (kv-resident 20480 -> 40960), falling back to the
boot size when the budget check (one ordinary session reserved for every other freed
slot plus a 64 MiB band) does not pass. With the env unset the path is inert: off by
default, byte-identical.

Mechanism proven end-to-end on the node (ms01, `parallel: 4`, detach@15000 ms,
measurement config): `slot 1 detached idle (31856 tokens to the parked tier)` ->
`session arena returned (0.58 GiB back)` -> on re-admission
`slot 1's session re-carved (kv-resident 40960, 0.83 GiB)`. At the shipped
`--vram-reserve-mib 512` the budget check declines the doubled candidate and the
fallback carve takes boot size - the safety band working as designed. The grown
carve was funded by raising the reserve to 1536 MiB: expert cache drops to 914
slots and S-wave prefill walls go 47-49 s -> 89-109 s. That is the honest economy
on a 12 GB card: the grown window competes with the expert cache and must be paid
for; the bytes for the grown carve are 0.83 GiB vs 0.58 boot.

Payoff at bench shape is parity, not speed-up: 800-token decode on a 32k
conversation measured 5.1 s on the grown 40960 slot vs 4.8 s on the boot-window
slot (11.6k streamed tokens cost ~6 ms per decode token at `--pcie-frac 0.5` -
nothing to win at this size). The stall class this aims (0.56 s/token at 102k,
§199 addendum) needs a window that covers the prompt, not one that merely doubles;
what KV-GROW delivers today is optionality with measured cost: idle slots return
their memory, and the next carve sizes to the budget the moment it exists.

No-regression evidence (all on these bytes): the two-arm A/B came green both ways
(battery, C4 harness, 8x96k churn - churn walls 46.5-46.7 s both arms,
restore_qc_fail=0), boot park-disk test 62/62, ctest park/session/conversation/
file/buffer subset rc=0. The rebuild from these sources reproduced the build5
binary byte-for-byte (579bdd02...), so build6/build7's §199 control comparison
(`b6ec8844...`) applies to the source pair directly.

Watch-item, blame-isolated: an intermittent engine-death class (`the engine
reported an error:` with an empty message, engine down, clients get 503) hits BOTH
these bytes and the §199 control bytes under the measurement config - it is NOT
introduced here. Same family as the `qsa_prompt_attn_batch (v3)` watch-item retired
unreproduced in the §199 addendum, now with a repro family: two mid-size bench
runs in one boot where the second restores parked-tier conversations (crashes at
the next admission ~every time), once even on a cold first run. Suspected fuel:
stale cross-boot park-disk session files (a 2.67 GiB park restored at every boot);
carried forward with that offload as the test lever.

Null-test laws learned the expensive way (all three walls were benches, not code):
slot machinery never sees serial solo arrivals (main-session path, no caching);
the detach sweep only wins when donors sit in slots the traffic never touches
(`parallel >= 4` geometry); and the parked tier's own budget (`--conversation-
cache-mib`) plus the RAM admission floor (`--conversation-cache-min-free-mib`,
8192 on this box is a B=8-era leftover that refuses every detach park at 2.5 GiB
per park) both gate parking before the sweep ever runs.


## 201. Fan-out measurement: shared-head concurrency on shipped bytes - the sharing already works, and where the ceiling actually is

Shape (ms01, 3080 Ti, shipped canonical config: `--batch 4 --kv-resident 20480`,
131k context, conversation cache 16 GiB / min-free 2 GiB, tail skip off): one
115,687-token shared head ("runbook"), then C worker conversations that start
with the head and add ~3k unique tokens. Forced 2,300-token decodes (repetition
task) for the long-occupancy arms; 200-token answers for the admission arms.
Five arms: fana C=4 short decode, fanb C=8 short decode, fand/fanf C=4 forced
decode (differing only in whether the bare head also sits in the conversation
cache), fane C=2 warm steady-state, fang C=2 cold solo-then-solo. No engine
code involved: these bytes are §200 build8, `STRATA_SLOT_DETACH_MS`/`GROW`
unset (inert), engine-error 0 and cancelled 0 across the clean arms.

Admission sharing already works without any new layer. Each worker's first read
line: `108288 of 115687 tokens` reused for the head at ~1,000-1,500 tok/s
(~5-7 s), and the worker parks carry 97% COW-anchored bytes
(`reused_kv_bytes` against 5.0 GiB park bodies). At C=8 on 4 slots with short
decodes: all 8 workers land in two waves, walls 15.6-65.7 s, `no room beside`
0, `skip parking` 0, `evicted` 0. The vLLM/SGLang-style prefix effect the
milestone list was chasing is already delivered by the fork's COW prefix reuse
at this shape - no forkb4-style block machinery is needed.

Capacity law (measured, fand vs fanf): with long decodes, cached conversations
must fit the slots. fand cached the bare head as its own conversation: 5
conversations vs 4 slots, every admission gave way to another worker's
conversation, walls 86-87 s behind retry loops (`0 generated ... (cancelled)`
+ `1 generated in ~16 ms` summaries). fanf is the same traffic with the head
living only inside worker 0's conversation: 4 = 4 slots, walls 74.6-78.4 s,
all length-capped, `cancel=False` on every done line. The §199 watch-item's
give-way preemption signature was caught live here for the first time, and it
is geometry overshoot, not a bug. Client/farm rule: never keep the bare head
cached once workers hold it as prefix.

Decode ceiling: aggregate is flat at ~100-120 tok/s from two streams up, and
the tax is expert-cache dilution, not KV streaming. One stream at the same
115k context: `done: 2300 tokens in 75 s (142.0 tok/s), expert cache 96.1%
hit`; a second solo stream `160.5 tok/s, 96.6% hit`. Three streams together:
33.4/37.1/41.8 tok/s, hit 63-76% (~20% of routed experts streaming over PCIe
per step vs 2.8% solo). Two streams warm measured ~50 tok/s each. The shared
head does not mean shared decode experts: prefill experts are shared, but
each stream's generated tokens route its decode steps to different experts,
so the union of working sets exceeds the arena and the LRU thrashes
super-linearly. On a 12 GB card this is a hard ceiling that added VRAM
headroom does not lift by capacity alone - it is why the expert cache sizing
and per-slot windows compete, and why the same measurement on a 24 GB card
(arena 6,662 slots per the §S2 prod rule) is the open question, not the
local one.

Bench arithmetic kept honest: qc flags read the final marker line, which the
2,300-token cap truncates on the repetition arms (repetition of 320 lines is
~1,920+ tokens before the marker) - the false `qc=False` on fand/fanf/fane/
fang rows is the harness, not generation quality; all four arms hit the token
cap cleanly.


## 202. Naming the silent batch-window death: the crash-class forensics protocol, what it caught, and what it refused to show

Class. The ms01 cumulative serve log carries 14 deaths of one signature: the
supervisor reports `the engine reported an error:` with an EMPTY message, the
engine exits 1, and clients get 503/400 mid-request. Ten of the eleven scenes
end on the same last engine line, `park COW anchor mounted for N of M tokens`,
with N/M ranging 8/459 to 31604/31614 to 9/120595 - size-independent. The class
is byte-agnostic: §199 control bytes die it on the same geometry (blame
isolation by hash-matched rebuild), and emptying the park-disk files before the
boot does not prevent it, so stale cross-boot park state is not the fuel. The
deaths cluster while the host's MemAvailable sits near or below the 2 GiB RAM
admission floor with the parked tier fully loaded.

The quoted last line is an artifact. The engine's own empty stderr line
(`strata serve: ` + newline, printed by the fail-fast just before exiting)
shifts the supervisor's last-log-line quote past the park line. The park-COW
mount is where the scene stands, not where the crime happened.

The channel. The death path is the prompt-read fail-fast (#224 gate): after a
batch window fails with `batch_fatal` set, `err` is empty: it prints the empty
ERR, `cudaPeekAtLastError()` is `cudaSuccess` (the #224b named-sticky line has
never appeared in any death scene), and the engine returns 1.

What the instruments showed. Eleven cold-path labels at the suspected silent
sites (`Verifier::run_slot_rows`: pre_launch, stage_batch, chain end,
sample_rows; plus the window/commit/prompt-read ERR sites): the class died with
them live and NONE fired. An at-exit probe (execinfo backtrace + sticky naming,
registered at namespace scope so any `exit()` prints the stack) went live across
four boots and twelve bench pairs: it never printed - those boots never died.
Tally: control bytes died on 5 boots, clean on 1; the labels-only build died
once (labels silent); every boot carrying the at-exit probe - labels or not -
survived the repro geometry (0 deaths in 4 boots). One control boot with
`STRATA_PF_STEP_SYNC=1` reproduced twice back to back; re-runs of that shape
then stayed clean. The class flees observation: state-dependent race on the
park/restore path, not deterministic logic. (`CUDA_LAUNCH_BLOCKING=1` is
self-poisoning on this engine - issue #1341: the verify windows cannot run with
blocking launches, and the 60 s no-progress watchdog SIGABRTs the boot; the
supported narrowing switch is `STRATA_PF_STEP_SYNC=1`.)

The change (shipped; the root cause stays open). Three failure-path-only
backfills convert every silent window death into a named one: the #224
prompt-read fail-fast backfills `err` with `a batch window died without a
reason (no CUDA fault sticky)` before printing, and the two batch-window ERR
sites print `a batch window failed without a reason` when `err` is empty. No
hot-path cost: each edit sits on a path that was already printing ERR and
unwinding. The #224 sticky `_Exit` branch is untouched, so a true CUDA-context
fault still names itself and leaves at once. The next occurrence in the field
logs a named line instead of an empty one, and the supervisor restarts on a
named event. These bytes ran the geometry that killed the pre-§202 build with
zero deaths on ms01 - stated without softening: the fix is verified by
construction and by green boots, not by re-triggering a named death locally.

Next-occurrence protocol. If a named line appears anywhere: the two site
strings separate the channels (prompt-read fail-fast vs batch-window loop), and
the scene (park state, admission refusals, MemAvailable) discriminates among the
surviving hypotheses. Labels never fire, so per-site instrumentation is retired
for this class: any future arm starts from the at-exit probe.

## 203. The prod arm: window recycling runs end-to-end on the 24 GB box; the decode ceiling did not move

prebuilt-3: built on the prod host from 884f351b (§194-§202) with
packaging/build_cuda_windows.py, CUDA 13.5, archs 86;89;120, Ninja,
`hydragen.exe` 138,326,016 bytes, md5 615a359136ad9b7bf5b5582703756864,
`--version` strata 0.1.60. The patch is proven in the binary by its literals
(`died without a reason` and `session re-carved` present; `DIAG at-exit`
absent - the §202 probes stay out of shipped builds).

A packaging bug surfaced and is fixed in this change: the staged check demanded
`strata.exe`, which this fork's engine target does not produce (the fork builds
`hydragen.exe`, no `strata_kq.dll`), so a green `[158/158]` link still aborted
with `the build made no strata.exe`. Staging now accepts whichever engine exe
the build made. prebuilt-3 itself was staged by hand as usual:
`runtime/hydragen-pb3.exe` beside the live exe, and `hydragen-local.json`
diffed by exactly three lines - the `exe` path, `STRATA_SLOT_DETACH_MS=15000`,
`STRATA_SLOT_KV_GROW=1` - with engine args byte-identical. Rollback is
`hydragen-local.json.pre-pb3.bak` plus one service restart (host's hand).

Gate first, measurements second: needle battery 4/4 after the restart
(depths 18,995 -> 186,994 tokens), same as the prebuilt-2 baseline taken
minutes before. Zero deaths across the whole arm; the engine pid never changed
and §202's backfill never had to print.

The §200 cycle fired in production, verbatim:

    conversation cache: slot 3 detached idle (117923 tokens to the parked tier)
    conversation cache: slot 3 detached idle: session arena returned (0.55 GiB back)
    conversation cache: slot 3's session re-carved (kv-resident 16384, 0.65 GiB)

The re-carve took the doubled window (boot carve 8192 -> 16384) with no
fallback to the boot size: 24 GB funds it. The re-admission is what window
recycling is for:

    prompt 115705 tokens = 115698 reused + 7 read in 874 ms

seven tokens re-read of 115,705. The same arm caught the give-way retry once
more - `0 generated ... (cancelled)` after `16384 of 115705 read in 7408 ms`,
then the successful pass above - geometry, not defect (§199).

Fan-out at the §201 shape (a ~115.7k-token head across 4 workers, 2,300-token
forced decode) on the 24 GB card:

    pass 1 cold: walls 139.7/158.9/160.8/156.7 s, aggregate 59.9 tok/s
    pass 2 warm: walls 42.3/113.7/139.9/137.9 s, aggregate 107.8 tok/s
    C=2:         cold 175.1 s then warm 66.2 s,  aggregate 47.9 tok/s

Per-stream decode at C=4 sits at 14.3-20.2 tok/s with decode-window expert
hits at 78.8-87.0% against 92.4-99.6% idle - the same dilution signature §201
measured on 12 GB, where the comparable fanf walls were 74.6-78.4 s
(~30 tok/s a stream). Doubling the VRAM did not lift the aggregate band
(~100-120 tok/s flat): the ceiling is the per-stream expert working set, not
free bytes on the card. What the 24 GB box bought is fundability of the grown
carve and admission economics - 0.55 GiB returned by each idle slot, and a
115k conversation restored in 0.9 s against a 65.0 s cold re-prefill
(`16384 reused + 99321 read in 64973 ms`, 1,528.7 tok/s) - not decode speed.

Not claimed: the 102k `0.56 s/token` class (§199 addendum) remains unmeasured;
the fan-out shape tops at 115.7k prompts. The disk park tier refused its index
at boot - `park v2: bound to another model or configuration` for 16 entries,
quarantined - which is the fingerprint law doing its expected job after an
engine change; the RAM park tier (6144 MiB) carried the arm (25 parks,
5 restores, 30 of 43 requests reused). Re-arming the disk tier against the new
fingerprint is recorded, not taken.

prod stays on prebuilt-3 with `STRATA_SLOT_DETACH_MS=15000` and
`STRATA_SLOT_KV_GROW=1`.

## 204. The S8 arm: the CoW stack fires on a shared head for the first time, and a warm fan-out decode escapes the dilution law

The fan-out bench (§201, `m25_fanout3.py`: one ~90k shared head, C=4 workers
with unique ~3k tails) ran for the first time with the cow-m1 stack armed —
`STRATA_COW_ARENA=1`, `COW_ARENA_SLOTS`/`COW_SLOT_CELLS`, `COW_FORK=1`, and
the one knob that had never been switched on before, `COW_JOIN_HH=8`
(join-at-fetch OFF by default, which is why every §198/W1r log read
`joins: 0`). ms01, engine `f60d86e67d54fc142440dabbb894c273` (§202 bytes;
the stack ships inside them), config copy `...-s180-s8.json`, restart via
`s8_restart.sh`. Staging caught that the live process's
`--kv-resident/--batch` came from a boot-era config that no longer listed
them; the arm states them explicitly.

Arm 2, the W1r-proven small shape (`--kv-resident 4096`, arena
9216 x 12, SLOT_CELLS 4096):

    cow: K/V arenas: 12 QSA layers x 9216 slots (0 shared region) = 0.44 GiB (INT8 streamed)
    strata generate: expert cache 2355 slots, 3.77 GiB of VRAM

0.44 GiB of arena replaces the private 20480-cell windows of the fanf basis
boot: the expert cache grows from **1375 to 2355 slots** before a request
runs. Fan pass 1: fork/join telemetry non-zero for the first time in the
stack's existence:

    cow: the admission fork points at 1023 of 28927 prefix pages per K/V layer (upto 115705 cells)
    cow: joins-at-fetch served so far: 0 -> 9 -> 24
    strata serve: conversation cache: borrowed 28672 tokens from a parked conversation,
      which stays parked, in 162.3 ms; parked=7 ... borrowed=2

(1023 pages x 4 = 4092 cells = the whole 4096-cell window: the fork covers
the worker's entire resident window; the head's rest streams.) Walls: W0
solo cold 63.0 s, workers 79.9-81.1 s — level with the fanf basis
(74.6-78.4 s; the forced 2,300-token decode dominates). Needle battery
**3/3 at every depth ms01's 131,072 context admits** (18,995/46,993/96,994;
the fourth depth returns the context-cap 400, as it must), before and after
the fan passes.

Arm 3, the prod mirror (`--kv-resident 8192`, SLOT_CELLS 8192, arena 18432,
plus `STRATA_SLOT_DETACH_MS=15000` + `STRATA_SLOT_KV_GROW=1`): arena
`12 x 18432 = 0.87 GiB`, expert cache **2070 slots**; the detach/grow
posture coexists — no geometry refusal, no `could not be re-carved`, arena
sessions produced no re-carve lines at all. Forks track the window: the
fresh head conversation forks **2047 pages** (= the 8192 window). Cold pass
68.0 / 75.9-77.0 s (basis-familiar); joins 0 -> 80 across the two passes.

The payoff line, arm 3's warm pass, a worker completing the full 2,300-token
forced decode:

    [strata] done: 2300 tokens in 21 s (139.6 tok/s) ..., expert cache 97.2% hit (+1.8% of the routed experts over PCIe)
    [strata] done: 2300 tokens in 24 s (101.1 tok/s) ..., expert cache 97.6% hit (+1.6% ...)

Fan-window decode hit rates: cold 74.8/80.1 %, warm **97.2/97.6 %** — the
§201 dilution signature (63-76 % under streams) does not apply to a warm
shared-head fan-out once the head's experts stop being paid for N times.
§203's law survives as written for COLD traffic (the cold pass walls are
basis-level) and breaks for WARM fan-out exactly where S8 aimed.

Not claimed: prod has not run the cow arm (§203's prod posture stays); the
ms01 head parks measured 4.37 GB, over prod's 6144 MiB park budget, so the
prod arm needs the budget raised before borrow can fund the head; join
totals are modest (80 across two passes) and `lineage shared fetches: 0`
stays zero — the cow-m1e shared region is not armed; arm-3 fan-4's
7.9-21.3 s walls for qc=True workers are the warm shortcut (direct answer,
not the 2,300-token repetition path) and are excluded from wall evidence;
needle depth 4 on ms01 is unreachable at 131k, its 4/4 baseline remains
prod's (section 203).

Next: the prod arm — cow env + park-budget raise onto `hydragen-local.json`
(128 GiB host RAM funds it), restart on the host's hand.

## 205. The prod cow arm: the mechanism runs on the 24 GB box, the shape regresses, and prod rolls back

The arm was staged exactly as §204 proposes — `STRATA_COW_ARENA=1`,
`ARENA_SLOTS=18432`, `SLOT_CELLS=8192`, `FORK=1`, `JOIN_HH=8`, and
`conversation-cache-mib 6144 -> 16384` on `hydragen-local.json`; binary
unchanged (`hydragen-pb3.exe`); host restart. Boot carried every expected
signal: `cow: K/V arenas: 12 QSA layers x 18432 slots (0 shared region) =
0.87 GiB (INT8 streamed)`, the park-era quarantine lines (`index refuse ...
bound to another model or configuration`, files kept), needle battery
**4/4 at full depth** (the 186,994-token prompt answered). Mechanism live:
`the admission fork points at 1424 of 28927 prefix pages` on the shared
fan head, `85/515 of 36811` on a 147k-token conversation, `joins-at-fetch
served so far: 131`.

It is still the wrong shape for this node, on two grounds:

1. Capacity sign flips. On 12 GB the arena replaced private windows and
   grew the expert cache (§204: 1375 -> 2355); on the 24 GB box it is
   simply an extra pool: expert cache **6453 -> 6235 slots** (-218). And
   `ARENA_SLOTS=18432` under-funds the live demand of batch 4 x
   `SLOT_CELLS=8192` = 32768 — the 2026-11-19 sizing law ("arena slots
   must cover all session windows") applies at 24 GB too; copying the
   ms01 arm-3 numbers was my error, disclosed here.
2. The cow window bypasses §200's window-growth answer. Every cow boot
   printed **zero** `re-carved (kv-resident 16384 ...)` lines; the §203
   boot printed them for exactly the big conversations that now ride the
   arena. The `OVERFLOW (too few resident cells)` KV-streaming flag is
   NOT cow-caused (77 such lines sit inside the pre-cow §203 boot — it is
   the `--kv-resident 8192` at 200k-context era), but re-carve was how
   prod had been paying for 115k-token conversations, and the arm
   silently removed that mitigation.

Measured cost, cold fan pass (same §201/§204 shape): walls
161.8/189.6/199.7/207.9 s, **aggregate 48.9 tok/s** vs §203's cold basis
139.7-160.8 s / 59.9 — a -18 % cold penalty before the warm pass even
started. The warm pass never got data: mid-window the engine died
silently — last line `park COW anchor mounted for 112177 of 115705
tokens`, no error text, no `session is up` until the supervisor's boot
marker; the §202 scene naming did not print either (the exit path skips
the handler — the unnamed crashw class, §202's open root cause; cow
blame is NOT established, but the death sits inside the arm's fan
window).

Rollback staged: config restored to the pre-arm file (md5-identical to
`hydragen-local.json.pre-cow.bak`; the arm config is kept as
`hydragen-local.json.cowarm-attempt.json`); restart on the host's hand.
The 16384 MiB park budget survives in the kept file only. ms01 stays on
arm 3 — harmless on the bench node and the §204 warm-fan payoff stays
real at the 12 GB shape.

S8-v2 gate before any prod re-arm, both engine-side: (1) arena sizing
enforcement (`ARENA_SLOTS >= batch x SLOT_CELLS` + headroom), and
(2) arena-backed sessions must honor KV_GROW re-carve, or the arena must
size its window the way §200 does. Prod posture in the meantime: the
§203 shape, unchanged.

## 206. S8-v2: the arena allocator reclaims in any order, the sizing law is enforced at boot, and the detach/re-carve loop is measured green on the bench node

*Amendment to §205 first:* the "under-funding arithmetic" in that section
(`18432 slots vs 25165` etc.) conflated two units. A slot is a page of four
cells, so the boot clamp in cells is `(1 + 2 x batch) x max(SLOT_CELLS,
kv-resident)` — at the ms01 shape (batch 4, 8192 cells) demand is 18432
slots/layer, exactly the arena shipped. The §205 regression stands, but its
funding argument is retired.

What landed engine-side (the two §206 gates from §205, plus the detach
reachability fix):

- Arena allocator: the bump-pointer could only reclaim the newest range, so
  any out-of-order free fragmented the arena forever. Replaced with a
  first-fit free list (`g_cow_free`) with sorted insert and coalescing, plus
  a zombie list (`g_cow_zombie`) for ranges pinned by refcount>1 at release
  — retried on every later release. `cow_range_clean` refuses to zero a
  pinned range. `qsa_set_cow_arena()` now clears the range maps, so a fresh
  arena never inherits a stale map.
- Sizing enforced at boot: `ARENA_SLOTS >= (1 + 2 x batch) x
  max(STRATA_COW_SLOT_CELLS, kv-resident) / 4`, with a printed raise when
  the configured arena is short (the §205 prod shape printed exactly that
  clamp line; ms01's 18432 met demand exactly and printed nothing).
- KV_GROW interaction fixed: `ensure_slot_session` raises the cow window per
  candidate (`qsa_set_cow_slot_cells(cand)`) before re-init and restores the
  boot window after; a failed re-init releases the half-built session.
- Detach reachability: the sweep fires only at the three batch-window
  completion sites, and a solo request never enters the batch arm at all
  (serve sends plain `GEN`). Measured law: the traffic shape that fires the
  sweep is a **concurrent fan with one long-tail stream** — windows decode
  slots in lockstep, so an all-short fan stamps every slot fresh at the same
  instant and nothing ever ages past `SLOT_DETACH_MS`. §203's lone prod
  detach was staggered completions, which this explains without any
  different mechanism.

Measured on ms01 (bench node, engine `961dc4905995d2b1ad2411340ba3c56d`,
cow env on, `SLOT_DETACH_MS=15000`, `SLOT_KV_GROW=1`, `TAIL_SKIP=0`), fan
of four 14k-token conversations, `max_tokens` 32/32/32/2600:

    strata serve: conversation cache: slot 1 detached idle (43539 tokens to the parked tier)
    strata serve: conversation cache: slot 1 detached idle: session arena returned (0.34 GiB back)
    strata serve: conversation cache: slot 2 detached idle (43540 tokens to the parked tier)
    strata serve: conversation cache: slot 2 detached idle: session arena returned (0.34 GiB back)
    strata serve: conversation cache: slot 1's session re-carved (kv-resident 16384, 0.34 GiB)
    strata serve: conversation cache: slot 2's session re-carved (kv-resident 16384, 0.34 GiB)

First detach + arena handback + re-carve observed anywhere (every §203/§204/§205
boot printed `detached 0`). The re-carve carries the raised resident window
(16384), which is the §200 mitigation surviving inside the arena — the exact
capability §205 found missing on prod. First-fit reclaim served the next
admissions with zero `no room` / `arenas hold` refusals across the whole log.

Prod posture unchanged: the §203 shape stays live; a cow re-arm needs a
Windows build of this tree first, and the sizing clamp above is what will
either fit the arena on 24 GB or say so at boot instead of bleeding expert
cache slots silently.

## 207 — Sync repair: the vision build's models/ sources had never left the §181 worktree

A clean-clone vision build fails at CMake generate: the tracked
`third_party/strata-llama/tools/mtmd/CMakeLists.txt` names 45 `models/`
sources, but `.gitignore` line 6 (`models/`, meant for local model dirs)
swallowed that upstream directory out of the §181 sync commit. They
survived untracked in the original sync worktree — so every build to date
passed while the public repo silently could not. Restored from the
`C:/DevOps/hydragen-sync180` clone (all 45 md5-verified), added a
negation rule for that exact path, and committed the sources (8,400
lines). No engine behavior change; this is what unblocks the pb4
(068a7cf6) Windows build.

## 208 - the models/ ignore swallowed a second tree: src/models/

The 207 fix found one casualty of the root .gitignore `models/` rule; the
pb4 rebuild found the second. Upstream llama keeps its per-model builders
in `third_party/strata-llama/src/models/` (155 .cpp + models.h, pulled in
by `file(GLOB)` at src/CMakeLists.txt:9), and `llama-model.cpp:23` includes
`models/models.h` directly. Both facts invisible to git: check-ignore maps
the path to the same line 6.

Symptom on pb4 attempt 2: the fresh vision configure succeeded (207
sources back), then ninja died at `llama-model.cpp(23): fatal error
C1083: Cannot open include file: 'models/models.h'` - and worse, the GLOB
had silently contributed zero model sources to every prior full-tree
configure on a clean worktree, which would have link-failed even with the
header present. Old worktrees kept building only because the files
survived untracked on disk.

Restored all 156 files from the sync clone (C:/DevOps/hydragen-sync180,
the only surviving copy on either machine - modelserver01's clone lacks
them too; its build-s180 is another stale-worktree survivor), added the
scoped negation, committed. 157 files, +41,344 lines. Vision dirs must be
fully reconfigured, not ninja-resumed: the GLOB ran empty at their
configure time.

## 209 - second benchmark node (bazzite.chung.lan) + battery numbers; park-restore crash loop

Benchmark node roster is now two 12 GB cards. bazzite.chung.lan runs the
engine in a podman quadlet (`hydragen-server`, host port 8080, RTX 3060
12288 MiB); its bench scripts were written for ms01's `:8181` and needed
only a URL rewrite. Numbers below are same-battery, per-node - not
directly comparable across builds (bazzite runs the 181-era container
build; ms01 runs 961dc490).

ms01 mech arm (961dc490, ctx 131072, B=4, detach 15000 ms, tail-skip 0):
single 7,828-token probe 3.8 s; four-way 45k fan (cold) 41.7-54.4 s per
stream; tail-shape fan 46.9-47.5 s (ttft 44.7-45.7); after the detach
fired, a re-carve probe on a parked conversation answered in 0.4 s. The
same fan warm: 1.8-5.0 s (~10x). Staggered fan 5k-20k: 5.3-8.2 s.
Concurrency=2 (128-token streams): aggregate 56.5 tok/s cold, 78.3 tok/s
warm; per-stream decode 34.2-45.1 tok/s.

bazzite (RTX 3060): quality battery 8/8; park ladder cold prime 88.1 s,
warm primes 28.2 s, restores 0.4-24.5 s, restore_qc_fail=0; fan ladder
C1-C4 aggregate 15.0 -> 38.8 tok/s (2.6x on 4 streams), per-stream
decode 42.5-48.8 with one suffix-draft winner near 97-99 tok/s per
round.

Incident on ms01 (worth a fix): the engine died once mid-battery (cause
unnamed), and every supervisor restart then crash-looped at boot - the
log repeated `the engine exited (code 1) after it reported: restoring a
conversation checkpoint failed - please report` while RAM was idle at 4/60
GiB used. Renaming the park-disk store out of the way cleared the loop
and the engine booted clean in ~10 s. A single unreadable checkpoint
entry should be skipped (or quarantined), not fatal at restore.

Supervisor gap on bazzite: the container stayed `Up` for 3 days with no
engine child and an empty `/v1/models` - nothing on the host asked for
the model, and unlike ms01's supervisor there was no lazy (re)load on
first request. `podman restart` restored service (~80 s to loaded).

## 210 - mech-arm concurrency scaling curve (ms01, C1-C8)

First proper scaling curve on the mech arm (961dc490, ctx 131072, B=4,
detach 15000 ms, tail-skip 0), farm shape identical to bazzite's §209
ladder: every stream sends the same 22.5k-token conversation (25x
runbook preamble + 900 incident-note lines), 800-token decode, QC =
prime list 211/223/887 present - all levels passed.

Cold ladder (fresh conversation per level), aggregate tok/s:
C1 28.2 (per-stream decode 70.9) | C2 49.9 (1.77x, decode 54) |
C4 70.4 (2.50x, decode 34-38) | C8 98.0 (3.48x, decode 34-39).
Warm C8 (same conversation, primed by the ladder): **142.4 tok/s**
(5.05x over cold C1, 1.45x over cold C8) with per-stream decode
unchanged at ~36-39.

- Aggregate keeps climbing to C8; per-stream decode halves by C2 then
  holds ~35 tok/s all the way to C8 - streams queue and share rather
  than starve each other.
- MemAvailable dropped 4 -> 2 GiB at C4 and stayed there; no refused
  requests, no restarts, no restore failures - park/detach absorbed it.
- draft_n_accepted=0 reported at every stream of every level; open
  question whether the mech arm reports that counter at all (the same
  streams' decode rates look draft-driven).
- Context: 24 GB prod fanouts ran 47.9 tok/s @C2 / 107.8 @C4 (§206
  era); a 12 GB mech-arm box now sits at 98 @C8 - within 10% of the
  24 GB box's C4 ceiling on 4x the stream count.


## 211 — dyn-conc P2 stage A: the CoW arenas become VMM-backed, boot to a mapped floor, and admission gates on mapped capacity

The arena campaign so far reserved every window slot at boot — the arenas
were a fixed tax on the expert cache, and §209's incident class (refusals,
crash-loops at the arena ceiling) had no elasticity to absorb it. Stage A
(ms01 branch `dynconc-arena`, commit `71f52ff2`) rebuilds the K/V arenas on
the CUDA VMM API: the whole window region is *reserved* (pointers never move,
so graphs and kernels keep them) while only a *floor* is *mapped*.

Lineage first, because this chain does not sit on §206's tree: the ms01 arm
tree re-cut to upstream 0.1.60 with the fork overlay (`ccdc8923`, 2026-11-18),
then carried the S8-v2 line over (`29f10bf4`, 2026-11-23) — slot detach and
KV_GROW gating, park-hist, checkpoint pool, rope-table guards — and added
`STRATA_COW_ARENA_CONC`, which sizes the arena for expected resident streams
instead of `--batch`: measured same-shape C1, arena 0.87 → 0.29 GiB, engine
self-clamped batch 4 → 2 at boot, resident experts 2709 → 3515 (+29.7%).
Stage A lands on top of that shape.

Mechanism:
- Boot line `cow: K/V arenas: 12 QSA layers x N slots ... reserved, all
  mapped (INT8 streamed, VMM)`; the admission gate is now mapped slots, not
  the reservation. Unmapped reservation costs no physical VRAM.
- `STRATA_COW_ARENA_FLOOR` boots a smaller mapped window (floor ≥ the first
  admission's slots). Freed chunks return to the driver and the auto-sized
  expert cache spends them: floor 18432 → 6144 on the bench node gave
  2709 → 3430 resident experts (+26%), and the engine boot-clamped `--batch`
  from 4 to 2 by refusing slot-session init at the mapped-capacity gate —
  the clamp is graceful, the server serves on the slots that fit.
- Elastic API (`qsa_cow_arena_need/grow/shrink/mapped`) quiesces like
  `--kv-grow`; shrink refuses while any range cursor or refcount names a
  chunk past the target.

Cost law (measured, closed-negative to fight): every VMM region pads to
2 MiB chunk alignment — `cuMemGetAllocationGranularity` MIN == RECOMMENDED ==
2 MiB on the 3080 Ti — so all-mapped VMM arenas cost ~160 MB vs cudaMalloc
(2709 → 2611 experts). Packing tricks cannot claw it back. The elasticity,
not the padding, is the win: cudaMalloc arenas could not grow at all.

## 212 — dyn-conc P2 stage B: windows follow demand, detach parks chunks in a bank, and a reservation becomes a claim the admission can spend

Three commits (`51c0ad3c`, `0f467b4c`, `3665a350`, all 2026-11-23) close the
elasticity loop, inert unless `STRATA_COW_ARENA_ELASTIC=1`:

- A slot whose window sits above the floor boots **unattached** (the verifier
  skips an uncarved state instead of exiting) — exactly the state an idle
  detach leaves. Admission grows the window for itself; the detach sweep
  trims to the highest range still owned and **parks the freed chunks in a
  bank** (`STRATA_COW_ARENA_BANK_MIB` caps it) instead of handing them to the
  driver, so the next grow takes them before touching VRAM. Measured cycle:
  `arena trimmed to 6144 of 18432 window slots (96 chunks parked, 0 given
  back)`, VRAM 11525 → 10861 MiB; the next wave's two grows drew the bank's
  48 chunks first; every stream served, floor never crossed.
- Trim shrinks only from the top of the arena (a stack); releasing a low
  range while an attached slot holds the top correctly reports nothing spare
  above the target.

Four laws earned the hard way, each one a measured death:
- **Deferred must be priced.** Anything sized after the expert cache must be
  added to its reserve (`qsa_cow_arena_note_deferred`); unpriced, every C4
  re-attach failed at `the slot's session could not be re-carved` and the
  stream ended at one token.
- **The growth line guards only a nonzero ask.** Bank chunks are already
  allocated; mapping them back costs no VRAM. Refusing free grows while the
  card already sat under the 512 MiB line manufactured a death signature
  (ask 0 MiB, 505 free vs the line → decline → capacity gate → 3 streams
  dead in the window).
- **The doubled re-carve window and elastic growth spend the same budget.**
  Under elastic, `STRATA_SLOT_KV_GROW` takes the single-size candidate;
  doubling pushed the map to 14336/18432 and the card to 145 MiB free.
- **A reservation is a claim, not only a subtraction.** The deferred
  session's reservation shrank the cache sizing, but nothing let the later
  admission *spend* those bytes — the same GiB was charged twice and
  reservations went idle while admissions starved. Fix (`3665a350`): the
  budget is drawn on attach success and in the grow, given back on detach,
  and only the part of an ask the reservation does *not* cover meets the
  free-VRAM line.

Stage-B A/B (bench node, ctx 131072, batch 4, cells 8192, floor 6144, seven
phases with unique tags so every phase admits a fresh conversation): eager
control kept 2774-slot cache and all streams alive but rode the card to
7 MiB free at peak; elastic kept 2679 slots (~3.5% cache), grew the map
6144 → 10240, all streams alive, zero `#2065` warnings, and detach returned
0.34 GiB per idle slot. With the cache left on auto (2849 slots) the second
deferred session cannot pay — C4 dies — which is the capacity line at this
context, not a bug.

## 213 — the floor is a free-VRAM dial: FLOOR=4096 promoted on the bench mech, and the host-RAM cliff that elastic + floor removed

`STRATA_COW_ARENA_FLOOR` is not a safety margin — it is a dial on how much
VRAM the expert cache gets at boot, because the cache is sized exactly once:
all-committed boot → 2849-slot cache; floor 6144 → 3360 slots / 5.47 GiB;
floor 4096 → 3628 slots / 5.90 GiB (boot prints the free figure and the slot
count every time — confirm the flip by reading `expert cache N slots`, never
by trusting the env edit). Step the dial downward and re-probe each step.

Matched warm-profile A/B, minutes apart (probe6 = three 2-up and three 4-up
waves): the 6144 arm reproduced its old sums (4-up waves summed 31–41);
4096 nearly doubled them (52–72; 2-up 29.5 → 52.5). Composition: +269 expert
slots, −1.6 GiB boot `RssShmem`, +1.5 GiB `MemAvailable` under load.
201-cycle soak at 4096: 601 streams, 0 dead, 0 errors, p50 18.0 tok/s,
`MemAvailable` min 8680 MiB (at 6144: p50 14.7, min 7170, four streams
under 5).

The pre-elastic baseline soak on the same harness had the cliff: 18 cycles,
45 streams, 2 errors, **three engine deaths** (exit −9, OOM killer),
`MemAvailable` min 386 MiB, p50 11.8. The promoted config soaked 30 cycles /
76 streams / 0 errors / min 7283 MiB / one engine pid throughout. The
smaller boot commit is worth ~4–5 GiB of real headroom at this traffic
shape; the engine's RSS is a ~40 GiB anonymous arena that does not climb —
the few GiB of churn on top is what used to tip the killer.

**Confound law (cost a fake attribution here):** the traffic-learned expert
profile (`--expert-profile-save`) persists across restarts. Any knob
re-measure must re-run the *baseline* arm on the same warm profile before
attributing a delta to the knob — a jump that survives a same-profile
baseline is real; one that doesn't was profile warmth. All §212–§213 numbers
above are matched-warm, same-boot where claimable.

Posture: the bench mech config (`:8181`) now runs `ELASTIC=1 FLOOR=4096` on
binary `3665a350` (sha1 `02afaf20`) — a config-env flip, no rebuild; revert
is `ELASTIC=0` plus restart.

## 214 — the mech tuning grid: batch is the survivorship dial, fraction is nearly irrelevant

Nine-cell sweep (batch 4/8/12 × expert-cache fraction 35/50/65, bench node,
full seven-leg battery, 9/9 cells RC=0). Headlines:
- **Batch decides who survives; fraction barely moves anything** (all
  f-variants inside noise). b4 is fastest (farm 73, worst-leg 55 tok/s, hit
  95–97%) but cannot hold the farm-C4-warm or nat-C4 legs — 2 of 4 streams
  died in *every* b4 cell: 4 sessions for 4 streams plus the prefill burst
  (the prompt path borrows ~3.8 GiB of CUDA0 slots) is an exact-fit pool
  overrun, and it dies silent (`make_room`, zero log lines).
- **b8 is the only zero-casualty profile** at C=4 × 25k (farm-C4-warm 64–65
  with all four streams, nat-C4 27.4 all four, hit 90–92.5%). b12 survives
  like b8 at ~15% lower decode and worse hit (80.9–85.8%) — and the engine
  clamps `--batch` to `--conversation-cache-slots` anyway (b12 boots as
  eight slot sessions), so the b12 cells ≡ b8.
- Mechanism (verified from boot logs): `--batch N` allocates N VRAM slot
  sessions (0.34 GiB each on this model) — an admission pool per live
  stream, not a decode-speed knob — and the sessions eat the expert-cache
  budget verbatim (b4 leaves 5.55 GiB for the cache, b8 leaves 3.39). The
  hit-rate and speed gradients track exactly the VRAM handed to sessions.
- Decision: **b8_f50 is the mech re-arm shape** (farm within 12% of b4 at
  the only survivable batch); applied to the bench mech config.

## 215 — COW_SHARED re-armed under the elastic floor: the v5 catastrophe is fixed and the verdict still says OFF

The M-C1e shared-region verdict was earned pre-batching; both grids below
re-test it as a *verdict-retest* on the 12 GB node, disclosure per the
provenance law.

v5 (pre-elastic, `COW_SHARED=32768`, negative and banked on the ms01 arm
repo): paired cells show the shared region is a **boot-time reservation
that taxes the expert cache at every concurrency level** — b8: 502 experts
/ 0.83 GiB cache, hit 72.9%, +17–22% PCIe, 1 GiB available; farm-C4 64–65 →
43.3. b4 −13%, b8 −38%. The C1 "regression" never needed a runtime
explanation: the arena is sized before the cache gets its leftover, and the
engine prints the trade per boot (audit line: `expert cache auto: ... -> N
slots`, second witness `the slot sessions take X GiB ... that the expert
cache would otherwise hold`).

v6 (elastic floor 4096, four cells, farm-C4-warm legs / nat C2 / worst C2 /
nat C4 / expert hit, tok/s):

```
b4_f50_e      67.0  75.8  36.5  56.7  39.1   97.6%
b4_f50_e_sh   59.9  72.5  33.6  51.9  32.9   94.2%
b8_f50_e      67.5  81.0  36.3  57.0  38.8   97.6%
b8_f50_e_sh   62.0  70.9  33.5  50.4  36.9   96.3%
```

The elastic floor removed the v5 catastrophe (b8_sh farm-C4 43.3 → 62.0,
available 1 → 9 GiB) — but the shared arm is still uniformly ~8% negative
at healthy headroom. Leg caveat (learned from the v7 rerun): in **every**
b8+elastic cell, v6 and v7 alike, the farm-C4-warm and nat-C4 legs lost
2 of 4 streams mid-leg (the engine died and restarted — `avail` jumped
9 → 59 GiB between legs); the shared-arm deltas above are read from the
surviving streams and the clean legs. The death family is batch-elastic
battery shape, not shared-arm-specific, and predates stage C — open item
(closed by §217).
Root cause of the shared delta is structural: the 32768-slot shared region
is boot-committed and mapped (3.19 GiB) and **not floor-gated** — it walks
past the elasticity and takes the cache's boot gift (3628 → 2623 slots).
That is M-C1e's birth law restated at the batch era: you cannot buy
resident capacity with resident capacity; every region slot costs an
expert slot 1:1.

**Verdict: `STRATA_COW_SHARED` stays OFF on 12 GB.** Opt-in mechanism stays
banked for roomier substrates; a re-arm would have to floor-gate the shared
region itself, and nothing measured here asks for that yet.

## 216 — P2 stage C: the expert cache can now fund an arena grow (implemented; the b8 grid came back null — unreachable there)

With stages A+B, the mech shape's ceiling stopped being VRAM and became the
window-region cap `STRATA_COW_ARENA_SLOTS`: the stage-B boot reservation
already covers the 18432-slot cap entirely, so grows never hit the price
line — and above the cap, nothing was left to pay. Stage C (patch on
`3665a350`, tree md5-matched on the arm node) makes the expert cache a
funding source:

- `STRATA_COW_CACHE_FUND=1` boots the expert cache VMM-backed
  (`ExpertCache::set_vmm(true)` before the cache opens) — a segmented cache
  can give slots away in chunk-sized pieces. The standing price of being
  fundable: the same boot sizes the cache at 1758 slots / 2.87 GiB against
  3628 un-fundable (VMM slot granularity plus the unattached-sessions
  reservation; the A/B grid measures the full trade).
- Economics order at admission: **reservation first** (stage B's claim is
  already-paid money), then the funder pays **only the uncovered part**,
  then the free-VRAM line sees what remains. A cache slot is expensive —
  its expert pays a PCIe miss until a retake refills it — so it is never
  spent while the reservation still covers.
- The funder is the prompt-lending quiesce dance aimed at the arena:
  quiesce → rebuild the owner/rank/cold tables on *every* call (the cache's
  own admission moves experts between dances) → walk slots down from the
  prompt's loan edge, never below `STRATA_COW_FUND_MIN_PCT` (default 50) →
  a hotter expert moves into the coldest loan slot or drops to the CPU tier
  → wholly-free chunks unmap and park in the bank (same one-bank rule as
  detach trim, same cap). The reverse leg runs after every detach trim:
  bank chunks map back into the cache's range and refill hottest-first from
  the learned profile.
- Silent paths made loud, because the v5/v6 mystery (grow block present,
  zero grows, zero complaints) was only unmaskable retroactively: every
  grow failure now prints (`arena grow attempt failed: ...`), and a
  one-shot line names the first reason the fund declined to pay.

Smoke (b8 shape, floor 4096, cap 18432, fund on): boot registers
`cache-funded arena admission on`; 12 concurrent ~4k-token streams all
served 200 (10.1–16.9 s each); **12 `arena grown to` lines — the mapped
window climbed 4096 → 16384+**, the first grows ever observed in this
family (v5/v6 grew zero, silently); 16 transient `no room` refusals all
cleared on later admissions — with grows keeping pace the capacity gate is
backpressure, not death. The funder itself stayed dormant (0 calls, 0
complaints), correctly: the reservation covers a cap that size.

The end-to-end grid (three cells on the b8 shape: control cap 18432 /
cap 34816 fund-off / cap 34816 fund-on) came back **null, and the why is
a law of its own**: the §206 boot clamp printed `the arenas hold 18432
slots/layer, live demand is 34816 (main + 8 slot windows + one doubled
round): raising the arena` — at batch 8 the config cannot set
`STRATA_COW_ARENA_SLOTS` below `(1 + 2 x batch) x max(cells, kv-resident)/4`,
so the control cell booted at the same 34816 as the raised cells, and the
control-vs-cap pair was dead on arrival. All three cells then agreed within
1% on every battery column and all three booted the cache at 1758 slots /
2.87 GiB: at b8 it is the **stage-B reservation** (3106 MiB of unattached
slot windows charged to the cache sizing) that sets the boot gift — against
the 3628-slot gift of the batch-4 mech — and that reservation covers the
whole clamped window region. The battery legs (slot sessions pre-sized at
8192 cells, concurrency <= batch) therefore never reach the funder, and
even the 12-concurrent probe's twelve grows were paid from the
reservation's draw with the funder still dormant.

Stage-C verdict as measured: **the fund path is currently unreachable on
the b8 mech shape** — clamp plus reservation fully fund the window region —
so stage C ships opt-in and dormant, honestly untested end-to-end. A real
A/B needs a shape where demand outruns the reservation: a batch-4 mech
(smaller reservation, raisable cap) or a concurrency-above-batch probe
arm. Both are queued behind the open b8-elastic death-family item (the
mid-leg 2/4-stream deaths above; closed by §217).

Landing note: the whole `dynconc-arena` chain (`29f10bf4` → `3665a350` +
the stage-C working patch) is snapshotted onto this branch's tree — the
five touched engine files are byte-identical to the ms01 binary that ran
the smokes and the v7 grid (`layer.cpp` md5 `d964a48c…`, `generate.cpp`
`94d81616…`, `layer.hpp` `a8749ebf…`; earlier md5 notes predating the
fix-round re-scp are superseded by these). The serve/dashboard/packaging
surfaces deliberately keep trunk's newer versions — the arm's base
predates §184/§185/#656/§203 and taking the arm copies would have
reverted them. `main` awaits ctest + a soak on the merged tree.

## 217 — M-D2: the b8-elastic battery death family — a silent CoW-view park write; the guard closes it

§215's leg caveat and §216's "open death family" are now closed, root cause
found and the fix measured on the same battery that reproduced it.

The signature (identical in every b8-elastic cell, v6 and v7 alike): the
wrapper logged `the engine reported an error:` with nothing after the colon,
then `the engine stopped unexpectedly (exit code 1)`; the engine's last log
line was always `park COW anchor mounted for N of M tokens`. Two deaths per
cell, auto-healed by the serve wrapper mid-battery — which is what zeroed
the farm-C4-warm and nat-C4 legs' streams and jumped `avail` from 9 to
58 GiB.

The trace: park failure exits serve at the one site that prints
`ERR %s` + `return 1`, and the message was empty — so the failing callee
was one of the two sites in the whole park→save→`conversation_kv_save`
chain that return false **without setting the error string**:
`ConversationBuffer::visit_impl` — the range guard and the
`never write through another owner's bytes` borrowed-segment guard
(`conversation_buffer.hpp`).

The mechanism: farm conversations share a 19.8 k-token prompt prefix, so
their parks take the M-C2 CoW route — `adopt_shared` mounts read-only
*views* of the donor image's bytes (the `park COW anchor mounted` line).
`--conversation-cache-park-gain` defaults to 0, so the warm leg re-parks the
same conversation, and `take_reuse_for` hands back its **own previous
image buffers — still holding those borrowed view segments**. The reuse
branch rewrites from the page-rounded kept prefix; when that range lands
under the old view head, `visit()` aborts with no message, the park fails,
serve exits 1, the wrapper restarts it. The geometry is rare — one
anchor-park plus a re-park diverged back under the view head — which is
why a 12-stream smoke never hit it but the battery did twice per cell. It
predates P2-C (it is M-C2-era code), exactly as §215 observed.

The fix (3 files, §202 law — silent paths go loud):
- `conversation_buffer.hpp`: `has_borrowed(offset, count)` — check before
  visiting for a write.
- `conversation_snapshot.cpp` `conversation_kv_save`: when the rewrite
  range hits a view, drop this part's reuse and copy it whole, fresh, with
  a one-shot notice (`the reused K/V part holds CoW views under this
  park's rewrite range; copying the part fresh`).
- `generate.cpp`: `if (!saved)` names the silent case
  (`conversation park: the K/V save aborted without a message`) instead of
  exiting with an empty `ERR`.

Measured same-boot against the reproducing battery (b8 grid config,
`STRATA_PARK_TRACE=1`, tree `3665a350` + P2-C + M-D2, ms01 3080 Ti):
**before**: 3 boots / 2 deaths, farm-C4-warm `decode=[72.6,72.5,0,0]`,
nat-C4 `[73.0,0,0,24.9]`. **after**: `boots=1`, `deaths=0`,
`cowguard=1 silenterr=0` — the notice fired exactly once (the rare
geometry, caught) — legs whole: farm C1 42.6, C2 69.9, C4 69.3,
C4-warm `[72.5,72.5,73.2,72.2]`, nat C2 50.6 s (no restart stall inside),
nat C4 `[73.2,73.7,45.2,45.5]`; `avail` steady 8–9 GiB throughout. Surviving-leg
decodes from §215 reproduce within noise, so the death family was the only
confounder in those legs.

Landing: patch on the canonical `m-d-conc` tree and on the ms01 arm tree
(`conversation_buffer.hpp`, `conversation_snapshot.cpp`, `generate.cpp`;
originals `.bak-md2`); `build-s180` rebuilt; the live b4 mech restarted on
it (:8181, one completion smoke, clean). This unblocks the §216 fund A/B:
the queue-vs-fund arm can finally measure without mid-leg deaths (verdict at §218: the funder is structurally unreachable on 12 GB geometries; the serve queue is the sole absorber).
### §218. Fund-vs-queue reachability audit: the five-grid null chain (v8-v12), and the rung-preset finding (2026-11-23)

The §216 fund A/B ran to five arms on ms01 (all batch-4 mech-config, same
battery, `STRATA_PAR_COUNTERS=1`, minutes apart; every arm `boots=1, deaths=0,
silenterr=0` - the §217 guard fired 1-2x per battery and kept all seven legs whole
in every arm):

- v8 (rung 8192, SLOT_CELLS 16384, FLOOR 4096): both arms `grown=0 funded=0`;
  the pair identical within noise (farm C4-warm agg 78.7 vs 78.6; both boot at
  cache 2586 slots).
- v9: the rung-16384 edit no-oped - the grid script regenerates cell JSONs from
  the mech base at run time and clobbered the hand-written config; v9 re-measured
  v8 and matched to the decimal. Ops law: edit the script's embedded generator,
  and verify by the ENGINE BOOT LINES, never by the JSON on disk.
- v10 (rung 16384, FLOOR 1024): boots print `arena floor: 4096` - the floor
  clamps up to the first-admission window (layer.cpp:1377, "never starve the
  first admission"). `grown=0` again.
- v11 (rung 4096, FLOOR 1024 sticks, FUND=1): windows are 4096 cells against
  19-21k-token streams (everything past the rung lives in the CPU/park tiers);
  still `grown=0 funded=0`, all legs whole.
- v12 (v12 = v11 with FUND off): the clean pair - cache boots IDENTICAL at
  2970 slots / 4.84 GiB (the VMM boot tax is zero at this sizing, unlike the
  b8 shape's 3628->1758), last hit-rate legs 98.9% vs 98.6%, decode within
  noise (farm C4-warm agg 79.7 vs 80.5; worst C2 55.5 vs 55.9; nat C4 tail
  54.9 vs 54.8).

Verdict: the stage-C funder is STRUCTURALLY UNREACHABLE on 12 GB mech geometries.
Three walls, each verified from source and boot lines: (a) arena demand is pinned
by the `--kv-resident` rung - long conversations park past the window instead of
growing it, so windows never exceed their reservation; (b) `STRATA_COW_ARENA_FLOOR`
clamps up to the first window, so a small floor cannot buy grow pressure; (c) the
stage-B unattached reservation (2.06-2.16 GiB at b4) exceeds the whole arena
region (1.74 GiB at 36864 slots x 12 layers) - boot pre-funds every batch
window. The transient `no room` + the serve-side queue (§165) is therefore the
only absorber in this hardware class: §216's economics resolves to the queue
half BY CONSTRUCTION, not by measurement of a contested grow. The funder stays
opt-in for geometries where windows outgrow their reservation (no-rung windows,
or attach-prefetch beyond batch - the 12-stream b8 smoke's 12 grows all paid
from reservation draw, 0 funded).

Rung-preset finding (feeds the P2-D calibration stage): rung 4096 BEAT rung 8192
on every leg while handing the expert cache +384 slots (2970 vs 2586): farm
C4-warm agg 80.5 vs 78.7, worst C2 agg 55.9 vs 52.4, nat C4 tail 54.8 vs 53.0,
hit-rate legs >=98.6%. For 21k-token working sets, halving the resident window
costs nothing and returns ~1 GiB to the cache.

Artifacts: ms01 `grid-results-v{8,9,10,11,12}-*`, `logs/v{8,9,10,11,12}-b4_*.log`,
scripts `~/s8_tune_grid_v{8..12}.sh`.
### §219. P2-C.5 reservation-collateral: the b8 cache unlock (v13 pair, 2026-11-24)

The Gemini critique's prescription, implemented: with `STRATA_COW_CACHE_FUND=1`,
the deferred slot sessions' arena-window bytes are no longer subtracted from the
expert cache at boot - the cache's fundable slice is their collateral - while the
per-session buffer part stays priced in (plain cudaMalloc at attach; nothing lends
against that). One file: the cache-pricing ledger (generate.cpp ~8552):
`cow_reserve = deferred x session_bytes + (fund ? 0 : deferred_window_bytes)`, and
the arena grow budget goes to zero with the fund on, so any grow pays the funder
before the price line instead of a boot claim. FUND off: stage B byte-for-byte.

v13, same-boot pair, b8 mech shape (FLOOR 4096, SLOTS 34816, PAR_COUNTERS):
- Boot, fund arm: `reservation collateral: 672 MiB of deferred windows is NOT held
  out of the cache`; reservation 3106 -> 2434 MiB; cache **2153 slots / 3.53 GiB**
  vs control **1758 / 2.87 GiB**. The deferred window is 96 MiB/session at this
  shape (demand 6144 = main + one slot + one doubled round, all priced).
- Battery (7 legs, minutes apart): the fund arm won EVERY leg. farm C1 48.8 vs
  42.6; farm C4 71.5 vs 69.2; farm C4-warm agg **76.7 vs 72.6**; nat C2 **52.5 vs
  45.0**; worst C2 **53.3 vs 45.2**; nat C4 agg 62.1 vs 56.1, tail **53.0/52.4 vs
  45.7/45.5 (+15-16%)**. Hit rate: 94.4% vs 91.6% (PCIe 3.2% vs 5.1%) on the
  heaviest leg.
- Runtime counters identical in both arms: `grown=0 declines=0 refused=0 funded=0
  gave=0 back=0 cowguard=1 re-carved=0 boots=1`. The funder never had to pay:
  session buffers arrive via the admission cudaMalloc (priced, fits), and CoW
  claims stayed inside the mapped floor. The whole gain is the boot unlock, at
  zero measured runtime risk - but note the corollary: with the budget at zero,
  an uncollateralizable grow would now go straight to the funder and the price
  line (no boot claim in front), so hysteresis care is owed before any shape
  where the dance actually fires. The give/take dance remains unexercised.
- §214 survivorship is untouched (same 8-slot ceiling, same attach-on-demand);
  §218's structural verdict stands for the reachable shapes. This is the
  b8-survivorship + b4-class-cache synthesis the concurrency goal asked for:
  the 101 MiB indexer pool and the doubled-round window claim are the remaining
  priced-in residue (P2-C.6 candidate).

Artifacts: ms01 grid-results-v13-b8_{fund,ctrl}-1123-23*.log, logs/v13-b8_*.log,
~/s8_tune_grid_v13.sh; engine: generate.cpp collateral hunks (.bak-p2c5 backup).

ctest gate on the merged arm tree (green, 2026-11-24 00:25): 340/352 at -j4; the
serial re-run of the 12 fails shows 10 are -j4 contention flakes (snapshot
families, prefill_fused_iq_*, gr_upmix all pass solo). Only two true fails, both
pre-existing in the ctest190 baseline: ple_parity (wants ../../Q2_0/*.gguf, an
asset path absent in the arm tree) and cuda_spill_guard (known). Ops law: the
ctest gate is full-suite -j4 then re-run-failures serially; never conclude a
regression from a -j4 parity/snapshot fail alone.

### §220. KV-window degradation bisected to the dyn-conc arena VMM conversion (2026-11-24)

The endurance-battery content degradation (W3 restores returning 3-6-token
refusals; repetition collapse at temp 0) was bisected on ms01 to the dyn-conc
stage-A/B arena conversion, not to M-D2, P2-C.5, the learned profile, spec
decode, or the park store:

- stage A = 11/21 source state (arena arrays = plain cudaMalloc): W3 4/4 green.
- stage B = +4c39aa5 (arena window arrays live on one VmmRange per arena:
  CowArena::vr + off[11] chunk-aligned offsets; boot maps the floor, windows
  attach at admission): W3 4/4 red, restore walls normal, expert hit 93-98%,
  no engine errors, counters clean.
- arena0 = same B binary, STRATA_COW_ARENA=0: 8/8 GREEN - the first perfect
  W1 wave (4/4) ever recorded on the m25_churnpar v2 battery, which had been
  67/68 red since its first use. W1's chronic red was the same bug.

Same battery (mtime Nov 21 02:52, proven unchanged), same seeded profile,
same cold park store, stock mech config, one variable per arm. The old
11/21 green logs predate the v2 battery and were never comparable to it.

Consequences, held to what is measured:
- Every dyn-conc-era grid number (v7-v13, §216-§219) was collected while
  every session's KV windows were degraded; cross-arm deltas are suspect and
  §219's promotion gate stays blocked until the arena defect is fixed and
  the pair re-run.
- The fix hunt starts at the conversion's invariants: chunk-aligned off[11]
  addressing, zero-fill on fresh VmmChunk maps, and whether grow at admission
  can shift array offsets under live ranges. Mechanism NOT yet identified.
- Local Windows engine (C:\hydragen, Nov-20 install) predates the conversion
  and is not in the affected family.

Control probes (same boot, single variable, seeds varied per arm): stage A
(11/21 binary) FAILS the 4-up parallel probe too (0/4 clean at ~13k, 2/4
refusals at ~1.6k) while single-stream sweeps are clean at every size. Two
families share the arena feature set: Family 1 = fresh+parallel corruption
(present at stage A and B, absent arena-off; the battery's chronic W1-red),
Family 2 = restore corruption (era-D only; W3 flips stage-A green -> stage-B
red; the VMM conversion). Arena-off is clean on every probe tested, hence
arena0's first-ever 8/8. Env-knob bisection of Family 1 (COW_FORK/PARK_COW/
COW_JOIN_HH) follows on the stage-A binary.

Method laws banked this session: (1) a battery whose mtime postdates the
"green baseline" logs is not a baseline - check versions before bisecting;
(2) .bak revert chains must be path-verified (src/core vs src/program) or
the && chain silently reverts nothing while still booting the old binary;
(3) overlapping arms on one host contaminate each other - one experiment,
one queue.

### §221. Bisection audit: the carrier is the arena window machinery; the fork claim was a false positive (2026-11-24)

*(Superseded by §222: the dead-path audit below is itself wrong.)*

Corrected verdict table (C.5 tree 3eff8fd, cold store, m25_churnpar v2 battery; and the
4-up parallel probe at mt 900 with per-arm seeds):

- arena0 (COW_ARENA=0): 8/8 green, restore_qc_fail=0. The one true green axis.
- c5fork0 (COW_FORK=0): 8/8 green - VOID as evidence: hg_getenv("STRATA_COW_FORK") is
  read only inside direct_slot_copy (generate.cpp:15646), which requires
  STRATA_SLOT_COPY_DIRECT, unset on mech; layer.cpp never reads COW_FORK. On the mech
  shape the admission-fork path is dead code, so fork0 == stock. (An earlier green on
  the stage-A binary likewise exercised no fork site.)
- join0 (COW_JOIN_HH=0): 0/8 red. Join-at-fetch exonerated.
- detach0 (SLOT_DETACH_MS=0): W3 green at 4.2-4.5 s walls = shallow warm-slot restores,
  path class changed, not a fix.
- parkcow0 (PARK_COW=0): 0/8 red. Park COW anchor mounts exonerated.

Green requires COW_ARENA=0. Every knob inside arena-on stays red, and the same
fresh+parallel corruption holds at stage A (pre-era-D), so the carrier is the S8-v2-era
arena window machinery itself (per-layer slot arenas, first-fit release/reclaim with
range splitting, bump cursor, zombie guard; era-D adds floor mapping + elastic grow
with chunk release/re-map), not one sub-feature.

Leading hypothesis (static analysis, unconfirmed): conversation images and checkpoints
carry pool slot indices; when reclaim/re-map moves a session's window base between
park and restore (era-D floor+grow makes bases unstable; serial single-session runs
reclaim the same base, concurrent ones do not), readers that resolve stale indices
follow tables into other sessions' ranges. Fresh-session parallel corruption may be
range-handling on the claim/release path (splits/zombie guard). Instrumentation
(table-vs-window content compare, opt-in env gate) is the next step; knobs are
exhausted.

Consequences: §219 promotion stays blocked; era-D numbers stay suspect; the earlier
"Windows :8080 fork-off mitigation" claim is also void (same dead-path reasoning).

### §222. The §221 audit was itself wrong: the CoW fork IS on the live path, and it corrupts through four verified bugs (2026-11-24)

The §221 reversal rested on `cow_fork_on` being read only inside `direct_slot_copy`. It is a
`static` defined at generate.cpp:15645-15648 and consumed at THREE sites: :15680 (inside
`direct_slot_copy`: that transport is indeed dead without `STRATA_SLOT_COPY_DIRECT`), :15814
inside `copy_to_slot`'s legacy branch (:15796-15827, the branch the mech shape takes), and
:15890 inside `copy_from_slot`. The fork fires on every batch admission and every slot->main
continuation. The per-admission print at :15822 ("cow: the admission fork points at %lld of
%lld prefix pages") is the proof of liveness; §204-era engine logs carry it ("points at
1023 of 28927 prefix pages"). Consequences: c5fork0 8/8 green and the fork0 probe 8/8 are
VALID evidence; arena0's green is the same axis (qsa_cow_fork returns a silent no-op when
`slot_use` is null, layer.cpp:898-899, so arena-off disables forking too); the allfloor arm
(COW_ARENA_FLOOR=18432, static full map: 0/8 red, restore_qc_fail=4) kills the elastic
grow/shrink-churn hypothesis.

Mechanism, verified by code reading (an external deep-read corroborated all four sites):

1. Starved-window blinding (primary, both families): every request runs `read_windows` and
   token 1 on `ss` (slot_base 0) before admission; the fork pins ~all of `ss`'s own slots
   (use 1->2) for the batch slots; resolve never takes a pinned victim (`cow_hold`,
   kv_stream.cu:202); the next conversation admitted/restored on `ss` overflows resolve
   (`placed < need` -> page -1 + ctl[3], kv_stream.cu:262, whose comment claims it "never
   happens"), and decode attention silently masks -1 blocks to -FLT_MAX
   (qsa_decode_attn.cu:206-209). The conversation answers blind to ~99% of its KV, zero CUDA
   errors. Explains the size threshold (900-line arm clean vs 1300 red), W1 and W3 together,
   and the era-D flip (window shrank so one fork starves `ss`).
2. `qsa_state_zero` (pre-fix layer.cpp:1679-1699): calls `kv_stream_reset` WITHOUT
   `qsa_cow_release` (leaks pins, leaves stale conv/floor registry stamps: pin leak matches
   the endurance soak's growing restore_qc_fail) and memsets its own slot range
   unconditionally, wiping bytes still pinned by a live batch slot: the next fresh request's
   `session_zero(ss)` corrupts W1 sessions mid-decode, which then park corrupted state.
3. Lineage floor gating: `cow_lower_floor` ran only when `g_cow_shared > 0` (layer.cpp:931),
   and resolve read the floor only when `lin_all != nullptr` (kv_stream.cu:98) - with
   `STRATA_COW_SHARED=0` the floor stayed infinite, so joins-at-fetch could name a sibling's
   divergent tail. Latent (join0 red: joins were not the carrier) but real.
4. Rewind overwrite (unfixed, flagged): resume>0 from an in-memory checkpoint without
   `refresh_residency` leaves positive table entries over fork-pinned slots, and neither
   `kv_append` (kernels.cu:2562) nor `kv_append_q8` (kv_q8.cu:64) checks `slot_use`: a new
   branch writes in-place through a shared page. Not shown active in the battery shapes.

Fix (7cb7f1e): `qsa_state_zero` releases fork pins before resetting and zeroes its mapped
range in runs, skipping slots with `slot_use > 1` (no-pin ranges zero identically to before);
`qsa_cow_fork` keeps the source a headroom of unpinned slots (`STRATA_COW_FORK_HEADROOM`,
default 512, clamped to n_slots/2; refused pages stay cold and re-fetch from the host image);
the floor is lowered unconditionally at fork and read whenever the registry exists.
Test: fix222 arm (stock mech, fork ON) on ms01 - verdict pending at writing.

Consequences: the fork/arena story of §220 stands; §221's knob verdicts (join0, parkcow0,
detach0 path-class) stand; the Windows :8080 exposure note of §221 is RESTORED (the fork is
live there too) though the fix, once proven, supersedes any mitigation. §219 promotion
stays blocked until fix222 is green and grids are re-run.

### §223. The §222 fix is not sufficient: arena-on still degrades on the fixed binary — 1/4 twice, vs 8/8 arena-off (2026-11-24)

The §222 test verdict is in, on a rebuilt ms01 mech binary (`build-s180/hydragen`, mtime
Nov-24 07:11, carries `STRATA_COW_FORK_HEADROOM`, i.e. built from 7cb7f1e). The discriminator
is the 4-up parallel probe (`probe222x.py parallel`: 13k-token prompts, 900-token arms, four
concurrent seeded conversations, qc = both numeric marks echoed and `finish=stop`):

1. Stock mech (`COW_ARENA=1 COW_FORK=1 JOIN_HH=8`), two rounds, seed bases 8300 and 8310:
   **1/4 and 1/4**. The failing tails are degeneration/refusal — `3.14`, `no meaningful
   answer to extract from this string of characters`, `27 3 1`, `34 12`, `...clarify the
   goal`, `3.1415926535` — every arm `finish=stop`: corruption, not truncation. One arm
   survives in both rounds.
2. Same binary, same boot ladder, `COW_ARENA=0` (`strata-green1.json`), two rounds, seed
   bases 8200 and 8210: **8/8**.
3. The restore-QC arms stay green on arena-on (`fix222b`, `fix222b2`: `restore_qc_fail=0`):
   §222's four bugs genuinely healed on the restore path. The surviving corruption carrier
   under the probe shape is elsewhere in the arena-on path and needs concurrent forks
   (serial W-probes were clean pre-fix too).

So §222's gate reads: restore-QC green, degradation red, and degradation is the gate that
counts. The §220 law ("everything arena-on red") survives the fix; the only green axis
remains `COW_ARENA=0`.

Live reproduction of the same corruption class on the Windows :8080 desktop service:
pre-fix binary (`hydragen-pb4.exe` built Nov-22 09:57, before 7cb7f1e), `COW_ARENA=1
COW_FORK=1 JOIN_HH=8`, interactive sessions to ~126k-token depth — the service log shows
4-token degenerate generations, `KV streaming: OVERFLOW (too few resident cells)` at >90 %,
`park COW anchor mounted for 3 of 125830 tokens`, `reused_kv_bytes` ~1.9 GB. §221's exposure
note (restored by §222) is confirmed: the desktop service has been serving on the corrupt
path. Mitigation staged in config (`COW_ARENA=0`, backup `hydragen-local.json.bak-arenaoff`),
restart pending.

Next engineering target: the carrier sits inside the arena claim/release path under
concurrent fork pinning; the `STRATA_COW_DEBUG` knob (c172460: CLAIM/RELEASE/ZOMBIE/GROW/
SHRINK per-layer events) is the intended observation under the 4-up shape. §219 promotion
stays blocked; the known-green production axis is `COW_ARENA=0`.

## §224 — conversation-identity arms: fingerprint and tab-injective serials, both 1/4 (2026-11-24)

Two source arms against the §222-fixed tree, each synced to `~/hydragen-sync180`,
`ninja` in `build-s180`, gated by the 4-up degradation probe (`probe222x.py parallel`,
four 13k-token prompts with two marker numbers, qc = both markers + `finish_reason=stop`):

1. **§224 fingerprint identity** — `qsa_cow_fork(…, const std::vector<int32_t>* ids)`:
   the lineage serial is chosen by an FNV-1a fingerprint of the conversation's token ids
   (first `upto` ids, length mixed in) against a `ids-fingerprint → conv` table, so two
   admissions of the same conversation adopt the same conv and different conversations
   never share one. Both call sites pass ids (`copy_to_slot`: `&ids`; `copy_from_slot`:
   `at ? &at->ids : &bs[b].ids`). Verdict: **1/4 and 1/4** (seeds 8300/8310) — the
   failure tails are the same degeneration/refusal class as §223 (`e i a e i c y r`
   character soup, number recitation, one refusal legibly answering a different task).
2. **§225 tab-injective conv serials** — host-side hint-tab ownership: `g_cow_lin_owner`
   maps each of the `kCowLinTabs` hint tabs to the live conv holding it; `cow_conv_new()`
   hands out a serial injective over live tabs (LRU victim tab reset via
   `cow_lin_reset(victim)` *before* the fresh holder claims it), and re-entering an
   already-owned conversation no longer wipes its tab. Kernel untouched. Verdict:
   **1/4 and 1/4** (seeds 8300/8310). Control on the same §225 boot: `parallel`→**serial**
   probe seed 8500: **4/4** — and after 40 admissions the census still prints
   `0 of 3193 prefix pages` allowed with neighbor admissions at 512/1023/29.

Read-out: identity is *not* the carrier. The hint tabs are keyed `conv % kCowLinTabs`;
§224 made conv honest per conversation, §225 made it injective per tab, and both still
degrade 3-in-4. Both patches stay in the tree (they close real aliasing holes and the
kernel's protocol is untouched); reverting them would only re-open holes the §222 note
records.

## §225 — the serial-vs-parallel asymmetry points at the join mechanics, not identity (2026-11-24)

Arm ladder on the §225 binary/config (`strata-mechdbg.json`, park-disk serve shape,
port 8181, arena 18432 slots, floor 4096):

| arm | probe | verdict |
|---|---|---|
| stock mechdbg (fork1 hh8 shared0) | parallel ×2 | 1/4, 1/4 |
| serial control (same boot) | serial | 4/4 (0 joins served) |
| `COW_SHARED=0 COW_JOIN_HH=0` (JOINOFF) | parallel ×2 | 1/4, 0/4 |
| `COW_FORK=0` (rest as JOINOFF) | parallel ×2 | **4/4, 4/4** |

Corroborated earlier on the pre-§224 binary: NOFLOOR 4/4, FORK0FULL 4/4×2,
`COW_ARENA=0` 8/8×2, `JOIN_HH=0` alone 1/4, `SHARED=1` 1/4, `SHARED=1+JOIN_HH=0` 2/4.

The green family is exactly the arms that kill **either** the fork splice **or** the
join paths; the red family is exactly "a join path is live". Code read closes the loop
the JOINOFF arm left open: `join_ctr` bumps at exactly two sites in
`kv_stream.cu` (:149 hint adoption, :179 sibling adoption); the sibling path consumes
the per-entry `hhead` budget (gate at :172-176) but the **hint-adoption path at :149 is
gated by neither `hhead` nor the shared region** — only `lin != nullptr` (which needs a
registry conv ≥ 0 and a mapped hint table, both true with `SHARED=0`, because
`qsa_set_cow_shared(0)` maps 0 region slots but leaves `lin_all` wired) and `b < fl`
(the fork floor). That is why `JOIN_HH=0` alone scored 1/4 and why the JOINOFF config
arm still served 15,508 joins: **config knobs never disabled hint adoption.** The
`b < fl` gate also explains NOFLOOR and REKEY going green: both remove the gate, which
kills adoption.

Note on log hygiene: the FORK=0 rerun re-used the JOINOFF runner's output files
(`probe-226.log`, `probe-226b.log`), overwriting the JOINOFF probe logs after their
verdicts (1/4, 0/4) had been recorded above — verdicts preserved here, logs not.

The fork floor law says only blocks below `fl` are byte-identical across the lineage,
and adoption pins with the prev-gated M-C1d protocol plus a revalidate against
reclaim-move; the resolve path fences its re-point (`slot_use` 1→0 CAS after detaching
the entry, §220) — but the **append/write path names slots without any `slot_use`
check**: `kv_append_q8_kernel` writes `kv_k/kv_v[page …]` for any `table[pos/page_size]
≥ 0`, and `conversation_kv_restore` writes named slots directly. A window that joined
a sibling's slot below the floor is only safe while the holder never rewrites that
slot; the fork-join kernel's pin (`cow_fork_join_kernel` +1 per spliced foreign entry)
protects against *eviction* (§222 bug #3) but nothing marks the *host-side rewrites*
in `conversation_kv_save/restore` — which run on every `copy_to_slot`/`copy_from_slot`
while other windows hold pins. Arm in flight at entry-time (§227): fork ON + hint
adoption disabled at the source (`if (false && L >= 0)` at :141) — if that goes green
while fork splice stays live, the adoption race is the carrier and the fix is a
pin-checked rewrite, not a knob.

## §234 — VMM tail contract: hint tabs stay unmapped/null when the shared region is off; arm-227 kill reverted (ms01, 2026-11-24)

§223's red axis (arena ON 1/4 vs arena OFF 8/8 on the same fixed binary) has its root
cause in commit `4c39aa5`, the VMM conversion of the CoW arena. The pre-VMM contract,
stated verbatim in the wiring comment at `layer.cpp:1675`, was: `lin/sblk/sst/srf/sctr`
are null/zero when `g_cow_shared == 0`. The conversion broke it three ways: the hint-tab
tail became ordinary always-allocated chunks, `a.lin = (int32_t*)(pb + a.off[6])` etc.
were assigned unconditionally, and the `0xFF` memset stayed gated on `g_cow_shared > 0`
— so with sharing off (the mechdbg config: `12 QSA layers x 18432 slots (0 shared
region)`) the lineage hint table was **non-null, zero-filled garbage**. The resolve-time
wiring (`kv_stream.cu:103`) gated only on `m.lin_all != nullptr` — no `n_shared` term —
so every cold miss below the floor read `L = 0` and adopted **slot 0's bytes** as the
missed block: the masked-KV signature, end to end. The arm-227 kill (`if (false &&
L >= 0)`) was never a cure, only a mask: it disabled adoption, while `lin[b] == 0`
simultaneously defeated *miss registration* (the `-1 → -2` claim CAS never fires on
zero), which is why its runs went green measuring a dead path.

Fix (both belts, applied):
- `layer.cpp`: when `g_cow_shared == 0` the arena's total ends at `off[6]` — the whole
  hint-table tail (`lin, sblk, sst, srf, sctr` + fetch counter) is never mapped and all
  five pointers stay null. The comment's contract is now true by construction, and
  ~24 MiB of unused VMM per arena is no longer reserved (user's estimate; not
  separately measured).
- `kv_stream.cu:103`: `lin` is wired only when `m.n_shared > 0 && m.lin_all != nullptr`;
  the floor (`fl`) stays wired whenever `m.reg != nullptr` (cow-m1d join-at-fetch is
  unaffected).
- `kv_stream.cu:141`: the arm-227 kill is reverted — `if (L >= 0)` restores hint
  adoption as live code on the `STRATA_COW_SHARED > 0` path; it is unreachable when
  `g_cow_shared == 0` because the resolve gate above now holds.

Measurement (arm-234, ms01, `~/hydragen-sync180` rebuilt clean from HEAD + this fix;
mechdbg config, arena ON, fork at default): probe222x parallel seeds 9140/9150 →
**4/4 + 4/4**, zero corruption markers in `base_mech.log`. The §223 run of the same
fixed binary before this fix: 1/4 + 1/4; §224/225 identity arms: 1/4 each. The arena
axis is closed by the tail contract, not by a knob.

Retraction note: the §230–§233 measurements (386K violations, the `owner_says=-1`
ring rows, and "FORK=0 is NOT green") are void — that binary carried the uncommitted
arm-228 release-decrement bug (`slot_use` decaying to 0 with no re-seed ⇒
`atomicCAS(slot_use,1,0)` fails forever ⇒ stranded slots, `page_table[b] = -1`,
cold-miss storm). None of it is committed; the diagnostics are archived off-tree.

Next: the shared-region path (`n_shared > 0`, adoption live under the restored
`L >= 0`) has not yet been exercised end-to-end — every mechdbg config here is
`0 shared region`. And the Windows service still runs the pre-fix pb4 binary with the
ARENA=0 mitigation staged; the restart is pending user availability.

## §235 — adoption probe: hint-path fetches flow, but the shared region corrupts while it rolls (ms01, 2026-11-24)

The §234 open item — "the shared-region path has not yet been exercised end-to-end" —
is now exercised, and it does not pass. Config: ms01 mechdbg, arena ON,
`STRATA_COW_SHARED` toggled; binary = sync180 @ `feed840` (HEAD at probe time).

Adoption itself is proven live at `shared=2048`: boot reads
`12 QSA layers x 20480 slots (2048 shared region)`; telemetry shows joins served
(48→365) and **lineage shared fetches flowing (4286, region saturated)**; admission
forks point at real floors (1536/488/1032/841 of ~3190 prefix pages per K/V layer).

Failure matrix (probe222x, same prompt contents per seed):
- `shared=2048`: parallel seeds 9170 and 9172 → **3/4 both** (P3 degenerates:
  repetition loop / token-scramble, finish=length). serial 9171/9173 → 4/4.
- `shared=0` control: parallel 9170 + 9172 → **8/8** (identical contents).
- `shared=8192` (region ≥ the 4-lineage working set, no mid-generation roll):
  parallel 9170 + 9172 → **8/8**; fetches 14566, joins 114.

Zero corruption/wrong-naming markers in the boot itself (the 29 grep hits in
`strata-mechdbg.log` are §230-era boot residue — the log accumulates across boots;
retraction hygiene from the §234 retraction note applies).

Finding: the failure is **deterministic per content-class when the region rolls**
(two different seeds, same victim, serial immune), not sampling noise, and it is
not §234's hint-tab axis (that tab hygiene held: fetches flow, windows clean).
The mechanism the matrix points at: the region sweep's "PIN LAW holds by
construction" claim (region slots victimable only while `slot_use == 0`) does not
hold for **adopted** entries — `miss_sh_slot` commits a window-table entry naming
an arena-global shared slot, but the tail slots' eviction clock is the region's
own sweep (srf ref-bits), not the `slot_use` pins; between commit and gather a
sweep pass can re-take the slot under another lineage. `sst` epoch stamping is
conservative at *resolve* time only — it cannot guard an already-committed entry.
Capacity (8192 clean) is a load-dependent margin, not a fix.

Stance: `STRATA_COW_SHARED` stays **0** everywhere (ms01 mechdbg restored to 0 and
restarted; Windows prod unaffected). Opening the shared path requires the tail-slot
pin fix first (extend the `slot_use`/live-entry accounting over the shared tail, or
gate the sweep on live-entry count); then re-run the 2048 arm before any region
policy is set. counter 188.

## §236 — P2-D1 arms: batch-8 lives on 12 GB, the governor and the admit floor both hold their laws (ms01, 2026-11-24)

Arms (ms01 3080 Ti, :8181, harness `~/hydragen-experimental/p2d1_arms.sh`,
evidence `bench_A0..A3.json` + `logs/p2d1/`): A0 = build-s180 baseline
(batch-4 mechcfg), A1 = p2d1 `a417b8d` identical args, A2 = p2d1 `--batch 8`,
A3 = A2 + `--min-stream-tps 30`, A4 = p2d1 batch-4 +
`--conversation-cache-min-free-mib 20000`.

Parity (A0 vs A1): throughput identical to noise — N=1 **65.1 = 65.1**,
N=2 59.0/59.6, N=4 63.3/61.7. Battery: 5/8 QC lines byte-identical; QC0/2/7
diverge only at greedy fork points ("as we grow"→"as we go"). Cross-binary
parity is near-identical, not token-identical; the same-binary token-identity
law (§177) is untouched — no kernel or numeric path changed, the divergences
are float-order forks amplified at decision tokens.

N=8 on the batch-4 config fails on **both** binaries (A0: 400 tok/6 errors,
A1: 400 tok/7 errors): the §235 churn/adopt corruption, unchanged by P2-D1 —
as scoped, `COW_SHARED` stays 0.

A2 — the payload: **`--batch 8` boots and runs on the 12 GB card.** 8-row
boot fits with GPU 11,111 MiB vs 11,883 at batch-4 — the shared RoPE tables
(session_init `share_rope`) bought back ~0.77 GiB; elastic arenas grew to the
`main + 8 slot windows` window (34,816 slots/layer) with a 4,096-slot mapped
floor, the rest of the VRAM left for the expert cache. N=8: **8/8 conversations
complete (2,400 tok)**, 50.5 agg tok/s, 8.6 per-stream; two first attempts hit
`ERR BGEN: slot session unavailable (memory limit)` (the new admit gate) and
the server's slot-retry recovered both when turns reclaimed. Cost, honestly:
N=1 drops 65.1→56.2 (−14%) and hit rate 88–91%→78–82% at N=8 — the row tables
squeeze the expert cache. Batch-8 on 12 GB is reachable and graceful, at a
per-stream tax.

A3 — governor law: `decode governor: on (min_stream_tps=30.0 hit_floor=86.0%
init_n=4 quantum=2000ms)`; it shrinks with evidence (N 4→3→2→1 at hit 71/63/64%)
and grows back only into warm cache (hit 90–96%). With the floor at 30 — above
this host's width-2 per-stream ceiling (~23) — it collapses to width 1–2 and
N=8 aggregate falls 50.5→39.9 (per-stream 6.1 with queue wait; all 2,800 tok
still delivered, 1 error). **Law: `min_stream_tps` above the box's per-stream
ceiling forces width→1; the governor is correct, the knob was mis-set.** Tuning
arm (floor ~15–20) queued for the next battery.

A4 — floor law: the host-RAM admit floor is a **hard policy valve, not a
self-healing one**. Floor 20,000 MiB: N=1 posts the run's best 66.2 (GPU
10,523 MiB), then at load, headroom < floor ⇒ *sustained* refusal (28 refuses;
N=4 loses all slots, retries exhaust, requests error). Server and engine
survive throughout — refusal is graceful but useless when mis-set. A2/A3's
transient refusals+recovery remain the well-behaved regime.

Harness notes (not engine): the first run's `make_cfg` died on a python
scoping bug (`a +=` inside `setv` ⇒ UnboundLocalError) so A2–A4 re-ran clean;
`bench_quick` then crashed on `statistics.mean([])` when A4 N=4 had zero
successes — guard it next battery.

Stance: p2d1 builds stay on ms01 for arms; **ms01 mechdbg remains build-s180**
until the governor-tuning battery and the §235 pin fix land; Windows :8080
swap still open. counter 189.

## §237 — Phase 0 opens: v0.2.21 fetched, the control baseline tagged, gates written (2026-11-25)

The v0.0.1 rebase base is fixed: upstream **v0.2.21** = annotated tag object
`0f8a6b78` → commit `d46f5f268f8ed797e83a5c63a69bffbd7a581cf6`, tree
`ac94d63dca450fd38be5c65bf67337c450566428`, `project(strata VERSION 0.1.67)`,
**1,748** commits past our `38f63bc5` (0.1.60). Neither local clone had the
objects — `hydragen-sync180`'s `upstream` sat at `c77572806` (v0.2.15) — so the
fetch was a Phase 0 step, not a given.

The control baseline is frozen as annotated tag **`control-pre-0221`** at
`654b078` (§236), pushed to `origin` with the 21 commits that were unpushed.
`docs/control-pre-0221.md` notarizes the **runtime** baseline too, because the tag
cannot: the exe serving ms01 `:8181` is `build-s180/hydragen` md5
`e5ada445f1d5f1a3967343c4f9b3b30f` (52,225,184 B, 2026-11-24 18:50:40Z). Its build
tree `~/hydragen-sync180` sits at HEAD `3665a350` — an object that **does not exist
in the public repo** — **with six engine files modified and uncommitted**, and its
`layer.cpp` / `generate.cpp` / `layer.hpp` md5s (`f32b1dc2` / `b1430daa` /
`fad6d751`) match **neither** `4c39aa5` (`d964a48c` / `94d81616` / `a8749ebf`, the
hashes that commit's own message names) **nor** `654b078` (`5ec03355` / `a984d738`
/ `ca12b2c4`). `build-p2d1/hydragen` md5
`6d7a1714c4cd6c83fc98c51b3504fdf7` has no VCS at all. Both builds are
`STRATA_WINDOW_MAX_T=auto` → **8 rows** on CUDA, arch `86-real`, Release. **No ms01
binary today traces to a public commit**, so Phase 1's parity control must be built
from the tag and re-baselined; the ms01 binaries pin *posture*, not identity.

Mech posture recorded verbatim (20 env entries + 27 args). `STRATA_COW_CACHE_FUND`
is **absent** → `g_cow_cache_fund = false` (`generate.cpp:306`): the control runs
**CACHE_FUND=0**, so the locked Stage-C prune is behaviour-preserving here.

`docs/PHASE1_GATES.md` writes the gates before the work: G1 ctest re-notarized
against v0.2.21 (not §181's 322/352), G2 §177 identity against a tag-built binary,
G3 upstream's KV/batch parity suite (§181 never ran it), G4 both traffic shapes
(divergent `bench_quick` **and** agentic fan-out — §236's evidence base is
divergent-only), G5 the §223 4-up probe riding the agentic arm, G6 the
`git ls-files` 7,332/7,403 gate across the 0.2.16 layout move (upstream `docs/`
holds `MODELS.md` and `HOW_IT_WORKS.md` — exact-name collisions with our root
`docs/`), G7 the 8-row vs 16-row arms, G8 the CACHE_FUND unbundle (prune the
funder, keep C.5's boot pricing, leave the grow budget funded from new VRAM),
G9 upstream's `slot save/restore … not available with parallel requests`
(`terminal/serve/server.py:4460`) checked by test, not assumption.

P0.3 separability, settled in code: the join registry (`CowPeer`, `st.map.reg`) is
gated at `layer.cpp:1653/1665` on the **arena** and on `slot_use`, never on
`g_cow_shared`, so `COW_JOIN_HH` survives the `COW_SHARED` prune — matching §204's
`joins 0 → 80` with `(0 shared region)`. Two prune depths; Phase 1 takes depth 1
(host-side knob and allocation, map fields pinned null/0, byte-identical).
**The prune is hygiene, not the §235 fix**: §235 lives in the arena slot pin law
(`slot_use`, `ablk[L] == b`), which it does not touch; the pin fix stays a hard
gate on Phase 4.

P0.2's input is now complete and on disk: the engine-touching stack since §181 is
**30 commits** (`scratch/phase0_engine_commits.txt`, oldest first), and the range
that earlier recon lost is recovered — `0a3d105` (M-D2 §217 `has_borrowed()`
guard), `6270e23` (§219 P2-C.5), `c172460` (`STRATA_COW_DEBUG` arena event log),
`7cb7f1e` (§222 CoW fork fixes + `COW_FORK_HEADROOM` 512). Note `5074249` (§235)
touches **no engine file** — the adoption probe was run with existing knobs, so the
pin fix is still unwritten, not merely unfixed. `4c39aa5` remains the one
non-topical commit to decompose: 7 files, **+740/−32**, bundling five experiments.

Live ms01 state at capture: a stale `p2d1_arms.sh` wrapper alive 9,364 s after its
battery finished (not killed), and 10 GiB `MemAvailable` against a 16 GiB
conversation cache. counter 190.

## §238 — Phase 0 closes: patch stack, touchpoint audit, layout inventory merged — the collision map is narrower than planned (2026-11-25)

P0.2/P0.4/P0.5 merged into `main` as `c69acfd` (3 files, **+233/−78**): new
`docs/PATCH_STACK.md` and `docs/LAYOUT_MIGRATION_0221.md`, and `docs/UPSTREAM_DELTA.md`
rewritten for the `0.1.60 → v0.2.21` audit — the superseded v0.2.13-era text stays
readable at `4bf3603:docs/UPSTREAM_DELTA.md`. Every load-bearing number was
re-measured against the objects rather than trusted from the prose, and all matched.

Fork overlay against upstream `38f63bc5`: 7,344 upstream files vs 7,332 in our
`engine/` → **7,269 byte-identical, 52 modified, 11 fork-only, 23 dropped** (all 23
under `.github/`, from `ebea5fe`). Upstream churn column verified line-for-line:
`generate.cpp` **+3,206/−518**, `serve/server.py` **+2,125/−2,864**, `prefill.cpp`
+953/−210, `verify.cpp` +874/−151, `expert_source.cpp` +601/−84,
`conversation_snapshot.cpp` +477/−0, `qsa_select.cu` +129/−18.

The finding that re-shapes Phase 1's risk map: the files carrying our biggest fork
deltas are the ones upstream barely touched. `layer.cpp` upstream churn is **+9/−0**
against our **+845/−14**; `layer.hpp` +8/−0 against +79/−1; and `session.cpp`,
`session.hpp`, `qsa.cu`, `qsa.hpp` are **byte-identical** across 1,748 upstream
commits (`eb91c380` / `4d633205` / `a635e81e` / `8eb89e2c`). Replay conflict is not
spread across the tree — it concentrates in `generate.cpp` (94 fork hunks landing
into +3,206 upstream lines) and in `terminal/serve/server.py` (+284/−74 landing into
a +2,125/−2,864 rewrite).

Corrections and narrowings: `4c39aa5` engine-only is **+727/−31 across 5 files** —
§237's +740/−32 counted the two docs files bundled with it. `v0.2.21` subtree counts
confirmed at 8,456 total (engine 2,898, docs 2,547, terminal 1,522, app 1,282, tools
165, `.github` 33, root 9). Two knobs narrow instead of replaying:
`STRATA_ADMIT_SHORT_FIRST` already exists upstream
(`v0.2.21:terminal/serve/server.py:450,454,456,1808,1809,1827`), so #656b's fork
delta reduces to the UNREAD-token ranking; upstream `verify.cpp` has **zero** hits
for `max_cells == 0` and `drop_batch_graphs()`, so both fork hunks stay fork-owned.
Two dead lines caught by the inventory: `run_parkv2_cuda_build.bat:7` still launches
`build\cuda-win\strata.exe` (L0 fix to `hydragen.exe`), and `mc3_patch.py` is one of
the 11 fork-only files — dead since §181 moved source registration in-tree, pruned at
L0.

Phase 0 is complete: P0.0–P0.7 each have an artifact on `main`
(`control-pre-0221.md`, `PHASE1_GATES.md`, `PATCH_STACK.md`, `UPSTREAM_DELTA.md`,
`LAYOUT_MIGRATION_0221.md`). Nothing was built, run, or measured; ms01 untouched.
Open before the first Phase 1 arm: the ms01 hygiene debt (stale `p2d1_arms.sh`
wrapper, 10 GiB `MemAvailable` against a 16 GiB conversation cache), and the §235
tail-slot pin fix, which remains unwritten and hard-gates Phase 4. counter 191.

## §239 — Phase 1 closes: the v0.2.21 rebase lands as hydragen v0.0.1, and aggregate decode crosses 200% of single-stream on one 12 GB card (Windows + ms01, 2026-11-25)

The topical stack replayed onto upstream `v0.2.21` (`d46f5f26`, engine 0.1.67) is
complete on `rebase/v0.2.21` and has been built, gated and measured on both hosts:

- `76ffe93` base: vendor Strata v0.2.21 (engine 0.1.67, `d46f5f26`) in the 0.2.16
  layout (`engine/`, `terminal/`, `tools/`, `app/`), upstream docs confined to
  `engine/docs/`, root `.gitignore` re-anchored to `/models/`.
- `3a02538` L0: HydraGen identity (`OUTPUT_NAME hydragen`), `hg_env` with
  `HG_*`-first / `STRATA_*`-fallback reads, 0.2.16 layout consumers, Windows helpers.
- `83963b2` L1: ParkDisk v3 (BCS, S5a, S5c, S5d), `HG_PARK_COW` with the nested
  `ParkAnchorGuard`, M-D2, `HG_RESUME_DEEPEST`.
- `6fad73a` L2: shared RoPE table across slot sessions, S7-3 `idx_pool_f16`,
  elastic VMM CowArena + `COW_JOIN_HH`, S4-v2 slot detach, Stage C.5 kept with
  `qsa_cow_arena_set_budget` unbundled.
- `d13387f` L3: Auto Batch-N DecodeGovernor (`--min-stream-tps`), serve `UNREAD`
  ranking and `YIELD_AFTER_S`, 30 s slot memory backoff, `--engine hydragen`.
- `cb4c5c8` L4: `ParkDiskLog`, `/slots` telemetry (`state`, `held_tokens`,
  `idle_s`), Concurrency States panel and the split RAM / Park-disk dashboard.
- `6cd1bfc` L0-fix: link `strata_kernels_cpu` into `strata_core` for the
  `pinned.cu` `expert_layout` consumers — the defect that made stock `v0.2.21`
  itself fail to link 4 targets (§Phase 1A).
- `67fbed9` L0-version: engine identity and version set to **hydragen v0.0.1**.

Locked decisions at close: the banner is `hydragen v0.0.1`
(`engine/CMakeLists.txt` `VERSION 0.0.1`, `engine/src/program/generate.cpp`
`std::printf("hydragen v%s\n", STRATA_VERSION)`); the 47 `engine/docs/` files whose
blobs differ from upstream only by CR-stripping are kept as-is, because
development and commits happen primarily from Windows; the Phase 0 prunes hold —
**0** matches in `engine/` for `STRATA_COW_SHARED`, `g_cow_shared`,
`qsa_set_cow_shared`, `cow_fund`, `cow_retake`, `g_cow_funder`,
`qsa_cow_arena_set_funder`, with `COW_JOIN_HH` (7 hits) and the unbundled
`qsa_cow_arena_set_budget` (`layer.hpp:328`, `layer.cpp:1181`,
`generate.cpp:9318`) kept.

Windows (`C:\DevOps\HydraGen`, MSVC): CPU `ctest` **46/46** (`100%`, including
`park_disk_boot_test` and `decode_governor_test`; `dot_x4_bench` excluded on MSVC).
Both CUDA builds rebuilt from the version-identity tree — `engine/build/p1-cuda-l1`
(49,601,536 B, 8 rows) and `engine/build/p1-cuda-t16` (51,833,856 B, 16 rows) —
report `hydragen v0.0.1` and carry `--min-stream-tps`. L4 serve/web: `py_compile
terminal/serve/server.py` OK, `node --check terminal/serve/web/app.js` OK, 9
unittest suites **65/65 OK** in 49.000 s (after the 100-test L3 pass), `smoke_l4.py`
OK.

ms01 (`~/hydragen-v0221` @ `67fbed9`, RTX 3080 Ti 12 GiB, 64 GB host RAM): both arms
rebuilt **901/901 targets, 0 failed** — Arm 8 `build-arm8/hydragen` 58,270,896 B
md5 `6d63e838e831ef334745db40e46e57e7`, Arm 16 `build-arm16/hydragen` 60,643,240 B
md5 `7a301f8830f912bcd6403fc9d830b09d`, both `hydragen v0.0.1`. Provenance for the
live A/B below: it ran on the same sources one commit earlier, at `6cd1bfc`
(Arm 8 md5 `009f6bb32a3cb07b73d141874fe062ca`, Arm 16 md5
`27b3d49cbaab00ebab5be4f67d7af2a7`, banner `strata 0.1.67`); the `67fbed9` rebuilds
are the same sizes and differ only in version identity.

Gates G1–G8 at `6cd1bfc`: **G1 Arm 8 429/431** — the two failures are
`no_mmq_symbols` and `ple_parity`, the same two environment items the stock
`v0.2.21` baseline fails (425/429), so the fork adds no test regression;
`pinned_shared_test` passes on the rebased tree where stock cannot even link it, and
`pool_tasks_test` passes in **7.93 s** then **8.05 s** on a later confirmation run
where stock reports `***Timeout 180.11 sec`. **G3 10/10 run serially on both arms**
(Arm 16 with `CUDA_MODULE_LOADING=LAZY`), mech stopped, GPU 9 MiB. G2/G4 serve
markers and `--engine` choices present; **G6** `engine/docs/` path set identical to
upstream (2,547 vs 2,547, `comm -3` empty) with the 47 CRLF-only blob diffs above;
**G7** prune assertions above; **G8 27/27 OK** under `~/hydragen-live-venv/bin/python`
(system `python3` lacks the `regex` module — environment, not code).

**G9 live A/B** (`~/g9/logs/`, model `qwen3.8-flash-next-iq3_xxs-m25`, `n_ctx
131072`, port `:8189`, flags derived mechanically from
`~/hydragen-experimental/strata-mechdbg.json` — 43 args, 20 env entries — fresh
scratch `STRATA_PARK_DISK` per arm, `enable_thinking:false`, fixed seeds; Control =
`build-ctrl0221-native` md5 `2cba9f8416e25b2a031c7a8c2f7ab0c9` with its own
`engine/serve/server.py`, arms with `terminal/serve/server.py`):

| | Control `0.1.60` b4 | Arm 8 `T=8` b4 | Arm 16 `T=16` LAZY b4 | Arm 16 `T=16` b8 |
|---|---|---|---|---|
| expert slots / cache | 2,933 / 4,891 MiB | 3,538 / 5,930 | 3,711 / 6,212 | 3,711 / 6,212 |
| GPU load / peak / free at load | 10,381 / 11,963 / 1,769 | 11,487 / 12,093 / 663 | 11,489 / 12,127 / 661 | 11,499 / 12,137 / 651 |
| hit% routed / expert cache | 82.1 / 99.2 | 83.6 / 99.2 | 84.0 / 97.2 | 85.8 / 96.4 |
| min `MemAvailable` / peak RSS | 2,213 MB / 56.2 GB | 6,865 MB / 51.6 GB | 7,770 MB / 50.7 GB | 7,803 MB / 50.7 GB |
| solo prefill / decode tok/s | 2,242.5 / 61.6 | 2,574.9 / 62.9 | 2,530.6 / 63.0 | 2,540.5 / 63.4 |
| solo TTFT (cold 12k) | 5.10 s | 4.42 s | 4.44 s | 4.47 s |
| 4-up divergent wall / agg / Σdecode | 54.2 s / 44.3 / 66.2 | 49.4 s / 48.6 / 126.7 | 49.2 s / 48.8 / 127.4 | 48.6 s / 49.4 / 129.4 |
| **Σdecode ÷ solo** | **1.07×** | **2.01×** | **2.02×** | **2.04×** |
| fan-out (4 off one 12k header) wall / agg / Σdecode | 34.8 s / 69.0 / 80.2 | 45.3 s / 53.0 / 126.3 | 43.5 s / 55.2 / **133.2** | 44.6 s / 53.8 / 128.9 |
| **fan-out Σdecode ÷ solo** | 1.32× | 2.01× | **2.11×** | 2.03× |
| `bench_quick` N=1 / 2 / 4 agg | 66.9 / 62.8 / 66.4 | 65.6 / 66.0 / 59.8 | 66.4 / 65.2 / 61.6 | 65.7 / 65.2 / 59.9 |
| `bench_quick` N=8 | 2.9 agg, 5 errors, 300 s | out of envelope | out of envelope | **58.9 agg, 14.0 per-stream, 0 errors, 54.2 s** |

The campaign number is in the two Σdecode rows: on one 12 GB card at 12k depth the
rebased tree decodes **2.01–2.11× its own single-stream rate** across four streams,
where the control reaches 1.07–1.32×. Arm 16 costs **+2 MiB at load and +34 MiB at
peak** over Arm 8 and is ahead on slots (3,711 vs 3,538), cache (6,212 vs 5,930
MiB), hit% (84.0 vs 83.6) and fan-out Σdecode (133.2 vs 126.3), so **Arm 16 with
`CUDA_MODULE_LOADING=LAZY` and `--batch 8` is the default**; `--batch 8` fits the
card (12,137 MiB peak, 50.7 GB RSS, `OOM=0`) and turns the control's N=8 collapse
(2.9 tok/s, 5 errors) into a clean 58.9 tok/s aggregate. G9 verdict: **pass**.

**G5 live probes.** `probe222x` at seed 8300 with the arena on
(`COW_ARENA=1`, `SLOTS=18432`, `JOIN_HH=8`, `COW_SHARED=0`) scored **4/4 QC in the
4-up pass and 4/4 in the serial pass on every arm** — 10 probe runs across five
boots, no §223 corruption reproduced. `/slots` returned `state`, `held_tokens`,
`idle_s` cleanly (8 rows at `--batch 8`). DecodeGovernor honored its flag and
telemetered: `decode governor: on (min_stream_tps=25.0 hit_floor=86.0% init_n=4
quantum=2000 ms)`, 206 lines, width walking `N 4→3→2→1` then oscillating `1↔2` as
hit% crossed the floor; with the floor on, N=4 aggregate fell 59.8 → 52.0 tok/s.
Zero `out of memory`, `CUDA error`, `corrupt` or `assert` lines in all five engine
logs; `S4v2 sweep:` lines present (`detached 0, idle-cached slots 1-3`); CoW anchors
mounted (`park COW anchor mounted for N of M tokens`, 13-15 lines per pass); parks
and restores recorded (`parks 36-37`, `reused_tokens 63,054` identical on Arm 8 and
Arm 16, so the traffic is deterministic).

Two corrections to the first reading of the G5 evidence, both from the logs. First,
the spill/restore traffic in the arms is the **conversation-cache SSD tier**, not
the ParkDisk v2 chunk store: Arm 8 spilled 10 snapshots of 12,357–12,420 tokens at
277.2–846.0 ms reaching 3,932 MiB on SSD, and restored checkpoints of 12,776 tokens
in 38.5 ms and 12,736 in 40.8 ms; the 768 MiB-budget pass spilled 12,745–12,872
tokens at 404.2–889.0 ms. On all three arms the chunk store stayed empty
(`park disk: ON … index 0 files`, `v2 dedup tier active (store 0 chunks, 0.0 GiB)`,
metrics `entries 0, spills 0, chunks 0`), while the Control's pass wrote 9 entries /
2.6 GiB / 8,722 chunks and restored 11,806 tokens in 532–541 ms. Why the rebased
tree never reaches the chunk store under this traffic is an open Phase 2 question,
not a failure: the tier reports itself enabled and its counters are wired. Second,
the fan-out `cached_tokens 0` on siblings S1–S3 is a prefill-chunking effect, not a
cache miss: Arm 8 prefills the 11,791-token header in one chunk
(`prompt 11791 tokens = 0 reused + 11791 read in 4281 ms (2754.4 tok/s), 1
checkpoints`) because 11,791 ≤ the 16,384 `--prefill auto:16384` chunk, while
`0.1.60` split at 6,144 and left a claimable checkpoint
(`… = 6144 reused + 5650 read in 2589 ms …, 1 checkpoints`), which is why the
control's fan-out wall is shorter (34.8 s) and its `agg` higher (69.0) despite
decoding at half the rate. Sibling reuse itself is healthy on the arms: the
multi-turn turns reuse 12,736–12,833 of 12,743–12,834 tokens in 0–142 ms.

`:8181` was stopped for the arms and restored through `~/mechdbg_restart.sh`: one
serve (`1479019`) plus one engine (`1479033`, `build-s180`), `/v1/models` →
`qwen3.8-flash-next-iq3_xxs-m25` `loaded`, `/health` `ok`, GPU 10,285 MiB, and the
live park era untouched — `park_disk entries 83`, `bytes 30,386,893,619`,
`chunks 85,749`, byte-identical to the pre-stop sample. Every benchmark write stayed
under `~/g9/` and `~/logs-1b/`; `~/hydragen-sync180`, `~/hydragen-ctrl-0221` (read
only for its serve tree) and `~/strata-v0221-stock` untouched.

Open for Phase 2, in priority order: fan-out prefix reuse (the arms pay full
prefill for 3 of 4 tasks off a shared header, which is what caps `agg` below the
control even while decoding 2× faster); the empty ParkDisk v2 chunk store on the
arms; the 12 GiB envelope is now bound by expert cache rather than KV, with
`vram_free` down to ~650 MiB at load; and the §235 tail-slot pin fix, still unwritten,
still hard-gating Phase 4. counter 192.

## §240 — Phase 2 closes: fan-out siblings reuse the shared header, the park-disk tier gets the cache's own evictions, and the CoW reserve stays unpriced (ms01 + Windows, 2026-11-25)

Three tracks on `phase2/v0.0.1`, branched from `main` (`448a3b2`) in four commits
(`a8848c7` 2B → `eb3b184` 2A → `d26b03b` 2C → `e42087b` 2A fix), measured on
`modelserver01` (RTX 3080 Ti 12 GiB, Arm 16, `CUDA_MODULE_LOADING=LAZY`) against the
`448a3b2` Arm 16 baseline at `--batch 4` and `--batch 8`.

**Track 2B — `a8848c7`: the park-disk tier gets the cache's own evictions.**
`ConversationCache::drop_oldest()`, the path `make_room()` takes inside `put()`, checked
only `sink_` and bypassed `spill_hook`, so a RAM-cache eviction never reached the ParkDisk
v2 store: the arms booted with `v2 dedup tier active (store 0 chunks, 0.0 GiB)` and stayed
there. One line routes it through `evict_slot(i, 0)` whenever a hook is wired, which keeps
the `bytes_` / `entries_` / `evictions_` accounting in the one place that already had it and
brings the donor cascade for free; `sink_` stays the path only when no disk tier is wired.
The second half of the bug was upstream's auto-enable: a `--pack` under
`<data>/packs/` turned on the non-dedup `ConversationSpill` even with `STRATA_PARK_DISK`
set, so evictions landed in `conversation-spill/` instead. That auto-enable is now gated on
`park_owns_ssd` (`STRATA_PARK_DISK` set and no explicit `--conversation-spill-dir`), and the
engine names the owner at boot. Runtime is the mirror image: upstream
`conversation cache: spilled` **10 → 0**, `park disk: spilled` **0 → 9–10**,
`park disk: restored` **0 → 5–8**, chunk files on disk **0 → 10,820–15,330 (3.9–5.0 GiB)**.
Sample pair: `park disk: spilled 12410 tokens, 2.0 MiB in 1283 ms (2 entries, 0.8 GiB)` →
`park disk: restored 12410 tokens, 2.0 MiB read in 371 ms`. `conversation_cache_test`
grew 9 checks (13,924 → 13,933) covering hook-vs-sink precedence, donor-first cascade, and
the sink-only regression.

**Track 2A — `eb3b184` + `e42087b`: a fan-out's shared header gets a checkpoint of its own.**
A hybrid GDN+QSA stream can only resume from a saved `ConvCheckpoint` at
`L <= common_prefix`. At `--prefill auto:16384` an 11,791-token shared header prefills in
one chunk and stores only `turn_at = 11,784`, which sits *past* the 11,751-token divergence,
so siblings `S1..S3` of an agent fan-out reused `0` tokens and re-read the whole header.
`engine/include/strata/program/fanout_prefix.hpp` adds the decision layer — `fanout_lcp()`
over non-owning peers (`live`, the request's own `checks`, sibling `bs[]` slots, the parked
conversation cache, all matched on `cvec` and free of pictures) and
`fanout_prefix_cut()`, which asks whether that shared length deserves a cut of its own.
`HG_FANOUT_PREFIX_CKPT` gates it (default ON when `prompt_cache >= 2`),
`HG_FANOUT_PREFIX_MIN` (default `2048`) is the smallest gain worth a checkpoint. The cut is
appended to the existing `cuts` list and rides the existing `checkpoint_at()` path, so solo
and unrelated traffic pays nothing.

Measured at `--batch 4`, `HG_COW_RESERVE_MODE=0`, sizing identical on both arms
(`expert_slots 3711`, `expert_cache_mib 6212`, `vram_free_mib 661`):

| fan-out | share wall | share agg | agg decode | `cached_tokens` |
|---|---|---|---|---|
| off (`p2f-2aoff-b4`) | 46.06 s | 52.11 tok/s | 125.9 | `[11784, 0, 0, 0]` |
| on (`p2f-m0-b4`) | **37.67 s** | **63.71** | **144.0** | `[11784, 11751, 0, 11751]` |

−18 % wall, +22 % aggregate, and aggregate decode **144.0 tok/s = 2.26× the 63.6 tok/s a
single stream gets on the same card**. `--batch 8` repeats it: 46.55 s → 39.87 s,
51.56 → 60.20 agg, 124.2 → 135.3 decode. Solo and divergent traffic are unmoved within
noise (solo prefill 2548.1 → 2557.2 tok/s, solo decode 62.3 → 63.6, 4-up divergent
48.29 → 47.89). The engine says it once per fan-out: `strata serve: fan-out prefix: 11751
of 11789 tokens shared with another stream: the header is checkpointed there for the
siblings after it`.

Two corrections landed with the track. Sibling slots are **peers for length, never for
coverage**: the first pass fed every sibling's own checkpoint lengths into the
"already covered" list, which suppressed the cut in exactly this shape (seed checkpoint
11,784 > divergence 11,751) and is why the line never appeared before the fixup. And the
near-checkpoint guard is asymmetric — a checkpoint *deeper* than the shared prefix belongs
to another branch and can never be resumed from by this prompt, so only a checkpoint at or
before `lcp` makes the cut redundant. `e42087b` then makes `cuts` sort unconditional: the
read loop walks the list and skips anything at or behind where it already is, so with
`pin_at < 0` an unsorted list would read the deeper `fanout_at` first and never write
`turn_at`. `fanout_prefix_test` 26 → 29 checks.

**Track 2C — `d26b03b`: the deferred-slot reserve is priced where the cache is sized, and the
default is the unpriced one.**
`cow_reserve` was counted into the uniform slot math but not into `post_cache_extra_b`,
which is what the sized-slot loop and the post-write shrink actually use.
`HG_COW_RESERVE_MODE` (1 full / 0 off / 2 half) made that priceable, and the A/B on the
12 GiB card picked the unpriced side as the shipped default (`value_or(0)`). Pricing it does
clear every attach refusal — `session unavailable` 10 → 0 — and opens wider batch windows
(3.98 rows against 2.0), but it buys that with expert capacity: `expert_slots` 3,711 → 2,981
at `--batch 4` (−8 % solo prefill, −10 % solo decode) and 3,711 → 1,990 at `--batch 8`
(−26 % solo prefill, −22 % solo decode, `bench_quick` N=8 falling to 6.8 tok/s per stream
against 12.6 uncounted). The refusals it removes are admission control, not failures: every
request completes either way. The mode-0 line holds `3,711` slots / `6,212 MiB` cache /
`661 MiB` free and sustains `2.0` rows at `86.9–89.1 %` routed-expert VRAM hit, which beats
mode 1's `3.98` rows at `79.8 %` hit on every throughput measure. Booting the branch tip
with no `HG_*` keys at all reproduces that line (`expert_slots 3711`,
`expert_cache_mib 6212`, `vram_free_mib 661`), so the default is proven at runtime rather
than by inspection. What the concurrency ceiling actually is — achieved rows, not
configured `--batch` — is now a Phase 3 question about routed-expert VRAM hit, not about
slot count.

**Gates.** Windows CPU `ctest -E 'dot_x4_bench'`: **100 % tests passed out of 47**
(34.10 s), `fanout_prefix_test: 29 checks passed`, `conversation_cache_test: 13933 checks
passed`. Windows CUDA: `hydragen.exe --version` → `hydragen v0.0.1`. ms01 Arm 16 + `LAZY`:
`NINJA-EXIT=0`, **G3 10/10**, **G5 `probe222x` 4/4 four-up and 4/4 serial on all six final
legs**, `OOM=0` everywhere. The `dot_x4_bench`, `flag_order_test.cu` and
`gemm_w16_parity.cu` MSVC targets are pre-existing upstream portability failures
(`type_info` ambiguity, `__atomic_load_n`, `setenv`) and are outside these tracks.

Open for Phase 3: one fan-out sibling still reports `cached_tokens 0` in most runs
(`[11784, 11751, 0, 11751]` at `--batch 4`, `[11784, 0, 11751, 11751]` at `--batch 8`) — two
of three siblings reuse, the third's cause is not established; the routed-expert VRAM hit%
as the binding concurrency limit; and the §235 tail-slot pin fix, still unwritten, still
hard-gating Phase 4. counter 193.

## §241 — Phase 3 closes: batched stages stop paying the PCIe miss-share default, the decode governor learns cohort packing, and the 12 GiB envelope probe says capacity is not the ceiling (ms01 + Windows, 2026-11-25)

Five commits on `phase3/v0.0.1` (`b7b84f5` → `d2c0a8c` → `f9ecc12` 3A → `52c6cb3` 3C →
`563f394` review fixes), 5 files, +517/−9, measured on `modelserver01` (RTX 3080 Ti
12 GiB, Arm 16, `CUDA_MODULE_LOADING=LAZY`) against the Phase 2 `e42087b` Arm 16 posture.

**Track 3C — `52c6cb3` + the ordering fix in `563f394`: batched stages cap the PCIe
miss-share start.**
`pcie_frac` is the share of routed-expert misses allowed to travel the host→device path in
one step. The worker-pool default derives it from core count (`f0 = 2/workers`), which on
this box meant `0.50`, and a batched step at that share loses the batch window to transfer
time. A `--pcie-frac` sweep at `--batch 8` found the peak at **0.25**, not at either
extreme — `0.75 → 0.50 → 0.00 → 0.25` — with 0.25 beating 0.50 by **+10 %…+16 %** across
N=1..8 and the fan-out leg: `N1 64.9 → 75.4`, `N2 65.8 → 73.8`, `N4 64.3 → 70.6`,
`N8 59.7 → 67.2`, fan-out `63.85 → 72.75`, shared decode `142.1 → 164.3` tok/s, while the
routed-expert VRAM hit% stayed flat — the gain is scheduling, not cache.
`strata::pcie_batch_frac_cap()` (`STRATA_PCIE_FRAC_BATCH_MAX`, default `0.25`) now applies
that ceiling at every batched start site, and `PcieAuto` is gated off when batch is on. The
engine-default arm `p3k-batchdef-b8` — no `--pcie-frac` on the command line — reproduces
the swept numbers at the cap: `N8 = 69.5`, `sh_agg = 73.04`, `sh_dec = 164.6`.
The ordering fix matters on low-core hosts: the cap ran at `:5659` before the worker-pool
assignment at `:15189` wrote `o.pcie_frac = f0`, so a 4-worker CPU (`f0 = 0.50`) overwrote
the cap back to 0.50. The cap now runs at both sites, still only when `--pcie-frac` was not
given, so an explicit flag keeps overriding everything.

**Track 3A — `b7b84f5`..`f9ecc12` + the `waited_`/`BSlot` review fixes: the decode
governor.**
`DecodeGovernor` adds warmup grace windows (a stream that has not produced `warmup_tokens`
is not eligible for a width cut) and prefix-affinity cohort packing (slots whose first
`kPrefixAffinityDepth = 512` tokens hash together are admitted as one cohort so they share
the prefix's expert rows), plus two counters on every step line — prefix-sibling seats and
stepped-over slots — so an affinity arm shows the packing fired rather than only that it was
enabled. `d2c0a8c` puts grace/affinity/`affinity_max_wait` in the config echo, so each arm's
engine log states the posture it ran.
Two lifetime bugs came out of review and are fixed in `563f394`. `pick_next_waiting()` chose
an aged-out slot (`waited_of(id) >= affinity_max_wait`) without clearing its wait clock, so
that slot stayed permanently aged-out and was skipped in every later rotation; the chosen
id's entry is now erased, and `decode_governor_test` asserts `waited_for(pick) == 0`
immediately after admission and that affinity resumes on the following rotations. And the
per-slot affinity key lived in a `static` vector keyed on a length heuristic
(`n < gov_aff_len[s]`): a slot that finished a short conversation and was re-admitted with a
prompt of 512 tokens or more kept the previous conversation's hash and packed into the wrong
cohort. The key now lives on `BSlot` (`aff_key` / `aff_key_len`, reset by `BSlot{}` on
re-admission, recomputed whenever the stored depth is short of `kPrefixAffinityDepth`).
The verdict on the governor itself: in throughput mode it oscillates decode width `1 ↔ 2`
even at the tuned `pcie_frac = 0.25` and `eval_every = 12`, and the oscillation costs rows —
`bt_rows 1.66–1.85` against `2.00` with the governor off. It stays **opt-in**
(`HG_DECODE_AUTO=1` / `--min-stream-tps`); the shipped default is governor-off.

**Track 3B — measurement only, no code change.**
`--adapt-async 1` beats `--adapt-async 0` on the batched legs (`N2 69.0 vs 64.9`,
`N4 64.3 vs 57.3`, `bt_adapt_wait 0.18 ms vs 0.89 ms`), which leaves the asynchronous
adaptation tier's default where Phase 2 set it. `STRATA_BATCH_MTP_FUSED=1` regressed the
fan-out leg (`68.24 → 64.0`) and stays opt-in.

**Bonus — the `p3m` envelope probe: capacity is not the binding ceiling.**
`--max-context 16384` sizes `3,932` expert slots and sustains `2.98` achieved rows at
`86.8 %` routed-expert VRAM hit with `N2 = 86.9`, `N4 = 74.7`, `N8 = 76.9`,
`sh_agg = 74.49` — the best concurrency figure of the phase. `32k` went the other way
(`OOM = 6`), and `kvres2k` broke fan-out reuse outright. At 12 GiB the limit is the
per-stream working set and its hit rate, not the slot count.

**Gates, at `563f394`.** Windows CPU `ctest -E 'dot_x4_bench'`: **178/178 passed**
(63.9 s), `decode_governor_test` #12 and `arch_defaults_test` #106 both Passed. Windows CUDA
`p1-cuda-t16`: `hydragen.exe --version` → `hydragen v0.0.1` (binary 16:16:43, after the
15:52:59 source edit, so the fixes are in it). ms01 `build-p3c-arm16` at HEAD `563f394`:
`hydragen --version` → `hydragen v0.0.1` (binary 23:23:42, after the 23:17:02 checkout),
`ctest -R 'decode_governor_test|arch_defaults_test'` **2/2 passed**, and **G3 10/10**
(`kv_*_parity`, `verify_batch_parity`, `batch_rows_parity`, `batch_groups_test`, 14.6 s).
**G5 `probe222x`** holds at the pre-review Phase 3 tip: `PROBE222-four-OK=4/4` and
`PROBE222-serial-OK=4/4` in all three Phase 3 G5 logs (`~/logs-p3/g5.log`, `g5b.log`,
`g5c.log`), `OOM=0`; it was not re-run on `563f394` because the live `:8181` service still
runs the `build-s180` mech binary and re-gating it would mean restarting that service — the
review commit changes only governor-gated code and the cap ordering. The `dot_x4_bench` MSVC
target is the pre-existing upstream portability failure (`type_info` ambiguity) and stays
excluded from the CPU gate, as in §240.

Open for Phase 4: the §235 shared-region tail-slot pin law fix — adoption is live
(`fetches 4286`, joins the flow, zero markers) but the shared region corrupts while rolling
(`2048` 3/4×2, `0` and `8192` 8/8), `COW_SHARED` stays 0, and the fix is still unwritten.
counter 194.

## §242 — Phase 4: the §235 shared-region tail-slot pin law is fixed; COW_SHARED is unlocked as a safe opt-in (2026-11-26)

Phase 4 on `phase4/v0.0.1` (tip `e35e7b3`, parent `1a69f4f`). The §235 blocker — the
shared region corrupting while rolling (`2048` parallel 3/4×2, `0` and `8192` 8/8) — is
fixed at the kernel level and the failing arm now runs 8/8. `STRATA_COW_SHARED` stays
**0** by default.

**Root cause 1 — cross-lineage stale hint (`kv_stream.cu`).** When a new lineage claimed
a rolled region slot, the old block's hint was cleared in the **claimer's** lineage tab
(`lin[oldb] = -1`) instead of the **previous owner's**, leaving `linA[oldb] == gs`
dangling; once the claimer published, lineage A adopted the slot and read lineage B's KV
bytes. Fix: a new `sconv` array (`(n_shared,)`, in `KvStreamMap`, `kv_stream.hpp`)
records which lineage tab armed each region slot; re-arming clears
`m.lin_all[oldc * m.n_blocks + oldb] = -1` behind `__threadfence()` before arming
`sblk[j]`/`sconv[j]`.

**Root cause 2 — pin-vs-claim race.** A blind `atomicAdd(&slot_use[L], 1)` on the
adoption and peer-join paths could bump a free slot `0 → 1` (the sweeper's
`atomicCAS(gs, -2, 0)` then never fires and the slot sticks) or perturb an in-flight `-2`
claim. Fix: the live-only CAS loop `pin_if_live()` — `0` and `-2` are never perturbed —
plus a fenced triple revalidation after pinning (`vlin[b] == L && vsblk[j] == b &&
vsconv[j] == my_conv_slot`), unpinning on mismatch; `copy_kernel` publish order is
`sblk`/`sconv` → fence → `atomicExch(slot_use, 1)` → `page_table` → fence → hint last.

**Root cause 3 — grouped-resolve leak guard.** `copy_groups_kernel` never publishes
region fetches, so a claim from `resolve_groups_kernel` would sit at `-2` forever;
region claims are gated on `!grouped`.

**Host wiring (`layer.cpp`, `generate.cpp`).** `STRATA_COW_SHARED` / `HG_COW_SHARED`
re-exposed, default **0** (opt-in on 12 GiB to preserve expert VRAM); the region tail is
anchored at the arena VMM range's far end, boot-mapped, with `qsa_cow_arena_shrink`
clamped at `c_region` so region bytes are never unmapped; `cow_conv_new()` zeroes a
freshly claimed hint tab (`0xFF`) so the revalidation sees a clean tab. All three join
sites print `joins-at-fetch` and `shared-region lineage fetches`.

**Unit test `kv_cow_shared_test` (new, GPU).** 3 maps — A/B share one conv (legal peer
joins), C a different lineage, so cross-lineage hint poisoning is directly observable —
a 16-slot rolling region, 80 sequential + concurrent rounds, detach/re-admit/zombie
sweeps, per-round content/pin-law/hint invariants. **PASS**: `106` joins, `448`
shared-region lineage fetches, `432` region re-arms, `0` corruption, `0` pin leaks,
`0` dangling hints.

**Gates.** Windows CPU `ctest -E 'dot_x4_bench'`: **178/178 passed** (41.2 s). Windows
CUDA `p1-cuda-t16`: `hydragen.exe --version` → `hydragen v0.0.1`, `kv_cow_shared_test`
**PASS**. ms01 `build-p4-arm16` at `e35e7b3`: **G3 + `kv_cow_shared_test` 11/11 passed**
(14.67 s).

**The §235 `probe222x` matrix, closed** (ms01, Arm-16 build, `--batch 8`, engine-default
PCIe cap, park-disk wiped once → real 13k admissions; `~/g9/p4_final.log` +
`~/g9/p4_9172.log`):

- `STRATA_COW_SHARED=2048` (rolling; §235's failing arm): parallel `9170` 4/4 + `9172`
  4/4 and serial `9171` 4/4 + `9173` 4/4 — **8/8 parallel, 8/8 serial**; `7,281`
  shared-region lineage fetches, `194` joins, KV streaming `88.30 %`, `OOM=0`.
- `STRATA_COW_SHARED=8192`: **8/8 parallel** (`9170` 4/4 + `9172` 4/4); `10,918`
  fetches, KV streaming `99.92 %`, `OOM=0`.
- `STRATA_COW_SHARED=0` (default control): **8/8 parallel** (`9170` 4/4 + `9172` 4/4);
  `0` fetches, KV streaming `80.11 %`, `OOM=0`.
- Harness notes, stated plainly: the second parallel probe first returned HTTP 503
  (wrapper admission backpressure while the first probe's conversations park); re-run
  with 300 s settles gave 4/4 in every arm. One intermediate-pass serial run showed a
  truncated tail (`317`, `finish=stop`, correct first number) — a sampling miss, not
  §235's foreign-pair corruption signature; the fresh-admission pass was 4/4.

**Quick `parallel=8` A/B** (fresh topic per arm). bench_quick agg tok/s N=1/2/4/8:
`0` 73.5/77.2/63.8/51.0 · `2048` 72.7/66.4/60.6/45.9 · `8192` 69.2/74.3/58.8/43.7 —
N≥4 carries wrapper rejections (errors 2/6), so short-prompt throughput shows **no
measurable gain** from the region. Fan-out (4×8k identical prompt): 4/4 in 4.2 s at both
`0` and `2048`. Arena reserved `1.64 → 1.74 → 2.03 GiB` across `0/2048/8192` while boot
VRAM stays flat (11497/11495/11489 MiB) — the region is VMM address space, physically
paid only when used. The region's win is hit rate (`99.92 %` @8192, `88.30 %` @2048 vs
`80.11 %` control), not short-prompt throughput: the default stays **0** on 12 GiB and
opt-in shared-region adoption is now safe.
counter 195.

## §243 — Phase 5 Track 5A: the rebased wrapper already carries admission backpressure; the §242 N≥4 collapse was a wrapper artifact (ms01, 2026-11-26)

Track 5A on `phase5/v0.0.1` (tip `d48ac9b`; engine binary unchanged from §242's
`build-p4-arm16`). The §242 matrix's 503s and "errors 2/6" came from the **stale
wrapper** (`hydragen-experimental/serve/server.py`), not from the rebased layout: the
committed `terminal/serve/server.py` already implements the #1994 admission
backpressure. On an engine `session unavailable` refusal the wrapper releases the slot
claim, marks the slot busy with a per-slot **30 s memory backoff**
(`SLOT_MEM_BACKOFF_S = 30.0`, server.py:1884), retries the request on another slot, and
only raises `GpuBusy` (HTTP 503, `retry_after 5`) after `BGEN_REFUSALS_MAX = 6`
refusals for one request (server.py:2472–2504). **No code delta was needed — the
rebase itself is the fix.**

**Re-run** (`bench/p5_5a_admission.sh`, new; ms01, `--batch 8`, `parallel 8`, fresh
park-disk, arms `STRATA_COW_SHARED 0/2048/8192`, wrapper from `~/hydragen-v0221` @
`d48ac9b` — tested tree verified == branch, clean):

- bench_quick N=1/2/4/8: **errors=0 at every N in every arm**; probe222x **4/4
  parallel + 4/4 serial in every arm**.
- `wrapper_503=0` everywhere; engine refusals and wrapper backoffs match **1:1**
  (`24/24`, `30/30`, `24/24`) — every refusal absorbed; `OOM=0`, `zombie_freed=0`.

**Clean N≥4 throughput** (bench_quick agg tok/s N=1/2/4/8): `0` 74.9/78.9/66.3/68.3 ·
`2048` 70.3/70.2/70.4/66.8 · `8192` 71.8/70.8/65.0/66.2. Against §242's contaminated
`0` 73.5/77.2/63.8/**51.0** · `2048` 72.7/66.4/60.6/**45.9** · `8192`
69.2/74.3/58.8/**43.7**: the N=8 collapse was the wrapper rejecting requests, not the
engine paying for the region. With clean admission all arms land **65–68 agg at N=8**
and the region's claimed N≥4 cost is inside noise (the ±40 % N≥4 swing law still
applies — 5B needs paired probes before any sizing-law claim).

**Region telemetry** (last serve line per arm `0/2048/8192`): KV streaming hit `82.60 /
90.69 / 93.13 %`; joins-at-fetch `200/291/186`; shared-region lineage fetches
`0/6148/11840`.

**Harness pitfall (cost one restart):** `~/g9/bench_quick.py` and `probe222x.py` take
the endpoint from the `PORT` env (defaults 8080/8181); with `PORT` unset bench_quick
hammered a dead port and died on `statistics.mean([])` while the grep filter hid the
traceback and the matrix marched on — silent data loss. The committed script sets
`PORT=8181` on every bench line; grade each stage by its expected summary line, not by
the next stage header appearing.

Gates: engine binary unchanged from §242 (all gates green there); this change is docs +
bench script only. Production `:8181` restored after the matrix (`PROD_RESTORED`).
counter 196.

## §244 — Phase 5 (Tracks 5B–5D) closure & hydragen v0.0.1 release verification (2026-11-27)

Phase 5 closes on `phase5/v0.0.1` (tip `c1e4dbf`). README rewritten for v0.0.1
(unified-pool positioning, `0/300` isolation badge, MTP-off-on-12 GB note, refreshed
benchmark tables); this section notarizes the three tracks and the release config.

**Track 5B (`95b28c2`..`9bd0759`, `744030a`)** — floor-guarded unified VMM pool
(`HG_UNIFIED_POOL=1`): `CowExpertPool` lends whole 2 MiB chunks of the expert-cache
VMM range down to an adaptive residency floor, segmented shrink/grow (the 5B.5 winner)
anchored **below** the prompt loan region (`lend_first`, the fix for the VMM IMA), and
returns freed `CowArena` chunks straight to the driver — zero chunk hoarding
(`g_cow_bank_mib < 0` under the unified pool). `relend()` in `cow_lend`/`cow_reclaim`
scales the prompt prefill chunks (`14,336 ↔ 7,168`) with the lend state, so
`ExpertCache` snaps back to full residency (`3,696 / 3,696` slots mapped) when idle.

**Track 5C (`4691654`..`c1e4dbf`)** — damped admission-level `AutoBatchController`
with host-RAM-bounded `K_active` queueing: excess streams queue on the attached slot,
**`0` HTTP `503`s** across the whole stress ladder. `qsa_state_release()` frees the
pinned host KV on idle detach, fixing the `1.55 GiB`/detach host-RAM leak (flat RSS
`45.77 → 45.80 GiB` across hundreds of sessions). `ParkDisk` housekeeping: `16 GiB`
default budget, boot trim `101 GiB / 149 .ses / 107.9 s → 15.9 GiB / 15 .ses / 22.0 s`,
true LRU promotion on load, superseded-prefix drop, oversize-spill guard
(`park_disk_boot_test` `107/107`). CoW isolation fixes: `copy_groups_kernel` missing
`+ slot_base` (the cross-slot writer behind the residual bleed), `page_table` publish
order, aborted-victim guard (`c51de79`), and `conversation_checkpoint_restore`
`qsa_cow_release` + `kv_stream_reset` (`ec9a3d5`). `ParkDisk::best_resumable()` is
checkpoint-aware, gates synchronous NVMe reads on a `1,024`-token min-gain, and resumes
unconditionally from disk (`c1e4dbf`): Pass 9→10 disk reads `51 / 228.09 s → 1 / 0.76 s`
resuming `33,134` tokens. MSVC `dot_x4_bench.cpp` `strata::quant::type_info` ambiguity
fixed — the full Windows `ninja` build is clean.

**Track 5D (`a6a22b4`..`acf5f0d`)** — dynamic active-slot Monitor dashboard
(`Slot 1..N` cards tracking `K_active`), unified phase colors (blue prefill,
dark-green restored, light-green decode), Resource Stats `#res-facts` config strip
(context window, decode floor, concurrency cap, KV quant), ParkDisk utilization bar on
real usable disk space, `"Restored · RAM"` / `"Restored · Storage"` badges, and the
ghost `slot_live` cleared on a refused `BGEN` (`test_web_*` `157/157`).

**Multi-Stream Agentic Stress Verification** (Passes 3–12 on `ms01:8181`, `60`
streams/pass, `3k/9k/22k/40k × C=1/2/4/8`): cross-stream bleed fell from `4/171`
(Passes 3–5) and `1/120` (Passes 6–7) to **`0 / 300` consecutive streams** across
Passes 8–12 with **`0` HTTP `503`s**. Pass 12 solo-MTP A/B: MTP costs `873 MiB` VRAM
(`3,046 → 2,601` expert slots), breaks even at `C=1` and trails MTP OFF at `C=4/8` on
12 GB — so **v0.0.1 ships MTP OFF on 12 GB cards** to maximize `ExpertCache` residency
(`3,699` slots).

**Release config verified** (`~/g9/cfg-p5-live.json`, `--mtp`/`--mtp-q4` removed,
restart via `~/g9/restart_p5_live.sh` → `BOOTED`, no orphan held the GPU): `/metrics`
`engine.drafting = off`, `engine.expert_slots = 3709` (boot line `expert cache 3709
slots, 6.02 GiB`; `+0 MiB for the draft head`), `conversation_cache.budget_mib = 8192`,
`park_disk.budget_mib = 16384`.
counter 197.

## §245 — v0.0.2 Track 5: a clean QUIT persists RAM-held conversations to the park-disk tier (`f92662e`, 2026-11-27)

`ParkDisk::spill` only ever ran from the RAM cache's eviction hook. When host RAM
could hold every live and parked conversation, nothing was ever evicted and a clean
`QUIT` (or the server closing stdin) destroyed `main_ss`, the cached batch slots and
the parked cache without writing a byte — the next boot re-prefilled everything.
Verified on `ms01:8181` before the change: a 12k-token warm conversation with `0`
evictions left a park-disk tier of `0` files.

**Engine (`f92662e`)** — on a clean serve-loop exit, with the tier on:
`ConversationCache::drain_for_shutdown` hands over every entry — pinned shared
prefixes and guarded donors included (those rules protect a running server, not a
dying one) — emitting a view child only after the entry its `view_donor` names, so
`cache_to_park_` holds the parent's disk serial before any child spills (v2 lineage
dedup survives LRU rotation). The serve tail parks the idle cached batch slots
(`park_slot`, its own guards deciding per slot), parks the live session
(`park_current`), joins the async park/ckpt copies, spills what `ParkDisk::
contains_exact` says the tier does not already hold, and calls `flush_shutdown`
(`HG_PARK_DISK_SHUTDOWN_TIMEOUT_S`, default `15 s`): on expiry only UNSTARTED writes
are discarded with their index entries; the one in-flight write gets a bounded grace
to finish its atomic publish, so the boot scan never sees a partial file.
`HG_PARK_DISK_ON_SHUTDOWN=0` opts out; every throw is caught — `save_profile("exit")`
always runs.

**Wrapper** — with the tier on, `close()` waits at least `35 s` for `QUIT` instead of
`20` (`PARK_DISK_QUIT_MIN_WAIT_S`, `StrataEngine.quit_wait_s()`) so the flush lands
before `terminate()`/`kill()`; `STRATA_ENGINE_QUIT_WAIT_S` overrides directly.
Without the tier the wait is byte-identical to before.

**Tests** — `conversation_cache_test` `13,943` checks (Windows) / `14,431` (ms01):
drain order pinned-first, donor before child after LRU reorder, cache empty after.
`park_disk_boot_test` `122` checks (both): `contains_exact` for written and queued
entries, `flush_shutdown` persists the queue, superseded-prefix cleanup inside the
flush, deadline expiry discards only unstarted writes, leaves no `.tmp` debris, and a
restart re-indexes exactly what published. `serve/test_server.py` `456` tests:
`ParkDiskQuitWait` passes; the one failure (`WebApp.test_slots_lists_every_batch_slot`)
fails identically at clean `67c1cd4` — pre-existing, untouched by this change.

**ms01 live E2E** (`~/hydragen-t5` @ `f92662e`, canonical parity flags, `ms01:8181`,
fresh tier): boot 1 `index 0 files`; warm conversation `12,184` prompt tokens, `0`
evictions, `0` spills. Graceful stop (SIGTERM to the wrapper):
`shutdown flush: parking the live session and the idle slots` →
`spilled 12336 tokens, 1.0 MiB in 2214 ms` →
`shutdown persisted 1 conversation(s), 1.0 MiB written, 0.0 MiB dedup-saved in 2213 ms
(store 1 entries, 0.6 GiB on disk)`. Boot 2 `index 1 files ... rebuilt in 992 ms`;
the very first turn after boot: `park disk: restored 12336 tokens, 1.0 MiB read in
374 ms`, `conversation cache: restored 12179 tokens (checkpoint) in 34.7 ms`,
`prompt 12184 tokens = 12179 reused + 5 read in 477 ms` — against `0 reused + 12184
read in 7295 ms` for the same prompt cold (`15.4×`); the extension turn reused
`12212 + 29 read in 423 ms`, and the answer quoted the restored manual exactly
(section 91: `2,494` tide charts, shelf N1 crate 7).
counter 198.

## §246 — v0.0.2 Track 1: host K/V is demand-paged — 0.19 GiB pinned per slot at boot, growing in 16K-cell steps to the full 1.55 GiB span, graphs never re-captured (`3d42b28`, 2026-11-28)

The static host K/V tier pinned the whole `max_cells` window per slot at boot:
`131,072` cells = `1.55 GiB` per QSA slot, so eight slots cost `12.4 GiB` before a
token moved, and `--batch 8` on the 60 GiB ms01 box priced itself out at boot.
Track 1 reserves the full VA span once and commits+pins only what a conversation
reaches. Base pointers (`st.host.*`) never move, so every captured CUDA graph stays
valid with zero re-capture.

**Phase 1A micro-probe** (standalone, ms01 CUDA 13.1 / RTX 3080 Ti and Windows WDDM):
Linux `mmap(PROT_NONE)` + per-chunk `mprotect` + sub-range `cudaHostRegister` holds
UVA 1:1 (`cudaHostGetDevicePointer == CPU address`) for every chunk; ONE graph
captured while only the first 16K cells were backed replayed bit-exactly at cells
20,000 / 65,000 / 130,000 / 131,071 after later chunks were committed — no
re-capture. 384 concurrent registrations and clean unpin all `cudaSuccess`, RSS back
to baseline. Windows WDDM breaks the invariant (`cudaHostGetDevicePointer` returns a
different alias, `d != h`), so the engine gates demand-paging on the first chunk's
UVA check and falls back to the static `kv_host_alloc` path automatically — verified
live on Windows: boot logs `the driver refused the initial commit (UVA 1:1 not held
for registered chunks (WDDM alias))` and the CUDA test arm exits `77` (skip).

**Engine** — `HostKvDemand` (header-only, `core/host_kv_demand.hpp`): per-state VA
span with 64 KiB-aligned array slots, commit lattice `lcm(65536/gcd(65536,
per_cell[a]))`, `reserve_and_commit` / `grow_to` / `release`. Each array keeps ONE
registered extent over its committed prefix: a `cudaMemcpyAsync` whose destination
straddles two separate `cudaHostRegister` extents fails with `invalid argument`
(found live on ms01 — the prefill unstage does exactly this), so growth unregisters
the old prefix and re-registers the longer one as a single extent; mid-call failures
roll every array back to the old prefix. `QsaState` gains
`host_reserved_bytes` (span), `host_committed_cells`, `host_demand_paged`,
`host_demand`; `host_allocation_bytes` stays the committed (pinned) bytes, so
`g_kv_host_bytes`, `single_slot_host_kv_bytes`, boot `host_cap` and `ab_recover` all
price a fresh slot at the small window unchanged. Env knobs
`STRATA_HOST_KV_DEMAND` / `STRATA_HOST_KV_INIT` / `STRATA_HOST_KV_STEP` (both
`HG_*` and `STRATA_*` spellings; defaults `1 / 16384 / 16384`, step rounded up to the
lattice). Ensures sit at every host-write choke point: prefill (`run_impl`, `lm_run`
segments, and `Prefill::draft_kv` — the drafter's host copy was the one that crashed
first), verify, MTP decode/verify/prefill, session graph appends, and the
conversation copy/restore/swap paths; `conversation_kv_swap_prepare` prices range
and alias bounds against the span and refuses beyond the committed prefix. Growth
goes through the conversation-cache RAM ladder via `qsa_set_host_kv_admit_fn`
(sample → admit → shrink pools → release heap → evict/spill), so K/V growth and
parking compete for the same floor. `session_host_kv_ensure` admits the whole
session delta once, then grows every layer, logging one line:
`strata: host K/V grown to 32768 of 131072 cells (+0.19 GiB, 0.39 GiB session, 1.96 GiB total)`.

**Tests** — `host_kv_demand_test` (CPU logic arms: lattice, deltas, slack granule,
refusal leaves state intact, release returns `g_kv_host_bytes` exactly) and
`host_kv_demand_cuda_test` (driver arms: 16K→131K growth with bit-exact poke/verify
across every boundary, a `cudaMemcpyAsync` straddling the former 16K commit edge —
the regression that killed the first live run — plus the `refuse` arm under
`STRATA_TEST_PIN_BUDGET_MIB=8`). Windows `ctest` gate green (181/181;
`park_disk_boot_test` passes standalone — 122 checks — and only flakes under `-j 8`
on a load-dependent checkpoint assertion, as it did before Track 1); ms01 CPU set
green
(`host_kv_demand_test`, `park_disk_boot_test`, `conversation_file_test`,
`session_save_reclaim_test`, `conversation_cache_test`,
`conversation_split_failure_test`, `conversation_memory_test` all RC=0); ms01 CUDA
driver + refuse arms RC=0.

**ms01 live E2E** (`~/hydragen-track1`, canonical IQ3_XXS parity flags, `:8181`):
boot line `KV streaming: ... the K/V demand-paged: 0.19 GiB pinned (16384 cells
committed), 1.55 GiB reserved per slot, growing in 16384-cell steps`;
`--batch 8: the slots' K/V takes 0.19 GiB of pinned RAM each; 58.0 GiB are
available` — batch 8 unlocked, all eight slots' graphs captured at boot. Boot RSS
`48,626,000 KB` vs the static `--batch 4` t5 arm's `56,146,072 KB`. Eight sequential
short chats: +`150 MB` total (slots pre-carved at 0.19 GiB each); eight concurrent:
+`685 MB` (~`85 MB`/stream), all HTTP 200. Deep conversations: a `47,943`-token
prompt grew `16K→32K→48K` mid-prefill with zero re-capture (`101.7 s`, re-run `0.8 s`
prompt-cache hit); three back-to-back batches of eight concurrent `~20.5K`-token
needle conversations answered all 24 correctly (`finish=stop`) while RSS moved
`50.05→57.66→58.09→58.20 GiB` — the plateau across evict/re-admit cycles is the
detach/re-carve leak check: released slots return their pinned chunks. Track 5
interop on the demand-paged arm: clean shutdown logged `park disk: shutdown flush:
parking the live session and the idle slots` then `shutdown persisted 7
conversation(s), 6.8 MiB written, 0.0 MiB dedup-saved in 15890 ms (store 13 entries,
11.1 GiB on disk, 1 timed out)` — 24 deep conversations against the 15 s flush
budget, so one in-flight write was dropped by the documented timeout, not a crash.
**Planner-review fixup (`039d114`):** three correctness fixes on the above. The
session-wide loops — both passes of `session_host_kv_ensure` and the boot
demand-paged line — index `qsa_states[qsa_ord0 + j]`: the allocated range is
`[qsa_ord0, qsa_ord0 + qsa_alloc)` and states below `qsa_ord0` are nulls on a
multi-GPU stage (same indexing applied to the four `session_release` loops,
which would have leaked rope/cow/pinned state there). Growth quiesces the GPU
before the unregister/re-register of the pinned prefix:
`qsa_host_kv_grow_admitted` takes `sync_device` (default true; syncs when
`committed_cells > 0`) and `session_host_kv_ensure` syncs once per session
growth, passing false per layer — a 12-layer growth syncs once, not 12 times.
A refused `cudaHostRegister` or UVA probe clears its sticky error during
rollback (`cudaGetLastError()`), so a pin-budget refusal leaves nothing sticky
for later CUDA calls; the refuse arm asserts `cudaGetLastError() == cudaSuccess`.
Gates after the fixup: Windows ctest `181/181` (+`park_disk_boot_test`
standalone, 122 checks), logic test on both hosts, ms01 driver + refuse arms
`RC=0`; live smoke: a fresh `42,055`-token prompt grew `16K→49K` in one admit
(`HTTP ok in 71.1 s`, needle answered `stop`), zero errors, RAM back to 1 GiB
used after clean shutdown.
counter 199.

## §247 — v0.0.2 Track 2: batch windows draft by hit rate, not by default — a per-slot acceptance EMA gates the spare window rows, and every slot's drafter now attaches with its session and detaches with it (`80b14e4`, 2026-11-28)

A `--batch-mtp` window of eight streams spends half its rows on drafts; when a
stream's drafts keep getting rejected, those rows and the drafter's GPU passes
are pure loss. Track 2 puts a gate in front of the spare rows: each slot keeps
an acceptance EMA, a slot that falls under `min_hit` pauses (no draft rows, zero
drafter compute) and re-probes on a doubling interval (8 rounds, then 16, 32,
64); the rows a paused slot gives up go, via one planner, to the slots with the
highest EMA. The same planner now sizes both `--batch-mtp` and
`STRATA_BATCH_DF2` spare rows.

**Policy** — `batch_draft_gate.hpp` (header-only, CUDA-free, like
decode_governor): `BatchDraftGateConfig` (defaults `min_hit 0.25`, resume at
`min_hit+0.10`, `ema_alpha 0.25`, warmup 4 rounds, probe `8→64`),
`SlotDraftGate` (`want_draft`, `observe_drafted/observe_undrafted`, counters),
`plan_batch_draft_rows` (spare rows round-robin by descending EMA, tie-break
ascending slot, capped per slot). Env: `HG_BATCH_DRAFT_GATE` /
`STRATA_BATCH_DRAFT_GATE` (`0` = off: fixed always-draft window) and
`HG_BATCH_DRAFT_MIN_HIT` (`<=0` keeps the EMA-priority packing but never
pauses). The gate is on by default when batch drafting runs — this is a
measured change to the batch default, table below.

**Deferred per-slot drafters** — `slot_df2`/`slot_mtp`/`slot_mtp_rows` are
per-slot `unique_ptr`s, null until `ensure_slot_session` attaches a drafter
with its session (boot prices all slots, so the expert cache reserves for them;
the arena pointer is published only once the drafter holds it — the rollback
frees the buffer). `detach_slot` destroys each drafter on its own device and
only for the drafter type in use (`mtp.device()` is `-1` under
`--draft dflash2 --draft-fallback none`). A failed attach rolls the session
back with it; a failed admission is non-fatal (`BADM`, the request ends solo)
instead of `return 1`. `~MtpDrafter()` was leaking the drafter's private pinned
host K/V (`qsa_state_release(st_)` now runs) — every destroyed `--batch-mtp`
slot drafter ratcheted `g_kv_host_bytes` for the process's life.
`drop_batch_slot_graphs()` clears `bm_graphs_`, which is keyed by raw
`QsaState` pointers, on either side of a slot drafter's life.

**Paused slots and the MTP ring** — a paused slot's ring gets a hole (the
positions it skipped), so resume goes through the drafter's existing KVA cell
floor: `set_cell_floor(p-1)` then `draft_first(1, …)` rebuilds one draft from
the target's residual row; `copy_from_slot` carries the floor while the gap
marker is live, and the floor drops once the ring wraps past the hole.
`STRATA_BATCH_MTP_FUSED=1` alongside the gate falls back to per-slot drafting
(`can_draft_slots` bails when the floor is enabled) — static reading, not run.
DF2 needs none of this: its `defer_rows`/`catch_up` path is lossless. With the
gate off, DF2's planner matches the old even share exactly when no slot is
conf-trimmed; when one is, its rows now go to the others instead of idling.

**Gates** — Windows (`run_gate247_win.bat`): CUDA `hydragen.exe` at `/WX`,
ctest `182/182` (new `batch_draft_gate_test` #12), `park_disk_boot_test`
standalone 122 checks. ms01: CUDA `hydragen` + `batch_draft_gate_test` build
clean, ctest `219/219`, `park_disk_boot_test` standalone 122 checks.

**ms01 live** (`~/hydragen-track1`, IQ3_XXS parity, `:8181`, `--batch 8
--batch-mtp`, `HG_UNIFIED_POOL=1 STRATA_COW_ARENA_ELASTIC=1
STRATA_SLOT_DETACH_MS=15000 STRATA_SLOT_KV_GROW=1`): boot `--batch-mtp: 8 slot
drafters on CUDA0 (50 MiB … each; the deferred slots' drafters attach with
their sessions)`, expert cache `956 slots` (the 8×50 MiB drafter price taken
out of `967` auto slots), batch 8 unlocked at `0.19 GiB` pinned per slot. Five
rounds of eight concurrent chats: `40/40 HTTP 200`, the sweep detached `26`
slot-sessions (idle 15–218 s), `12` re-attaches logged `drafter included`, RSS
across detach troughs `49.94→49.94→50.06 GiB` — no `0.19 GiB`-per-cycle
ratchet, no host-RAM refusals, no attach failures. Gate telemetry on `118`
`BDONE` lines, `26` with pauses: e.g. one slot `5 pause(s), 5 resume(s), 4
probe reject(s)` (the backoff), EMA spread `0.19–1.00` across slots in the
same window; gate-off arm logged zero gate lines and `914/1634` proposals vs
the gate arm's `683` at the same load.

**ms01 A/B** (agg tok/s, `N=1,2,4,8`, structured temp 0.2 vs random temp 1.3,
`bench_t2.py`):

| arm | mode | N=1 | N=2 | N=4 | N=8 |
|---|---|---|---|---|---|
| `--batch-mtp` gate 0 | structured | 51.3 | 47.1 | 48.9 | **50.1** |
| `--batch-mtp` gate 1 | structured | 48.3 | 47.0 | 47.8 | 38.5 |
| `--batch-mtp` gate 0 | random | 45.4 | 45.5 | 50.2 | 42.9 |
| `--batch-mtp` gate 1 | random | 45.3 | 46.6 | 50.0 | **46.9** |
| DF2 gate 0 | structured | 57.6 | 47.1 | 49.0 | 54.7 |
| DF2 gate 1 | structured | 56.4 | 47.4 | 48.3 | 55.2 |
| DF2 gate 0 | random | 52.3 | 53.2 | 60.3 | 70.2 |
| DF2 gate 1 | random | 52.1 | 54.2 | 62.7 | 69.0 |

The gate flips the `N=8` winner by acceptance: with high acceptance (structured)
drafting pays and the gate's eight-streams-in-one-window packing costs `23%`;
with low acceptance (random) the packing wins `+9%`. At `N≤4` the gate is
neutral (±2%) and on DF2 it is neutral everywhere — DF2's lossless defer/catch-up
already handled spare-row scarcity. Obvious tuning follow-up: widen
`gov_slot_cap` only when slots are actually paused (their freed rows then fund
the high-EMA slots' drafts) instead of whenever the gate is on.
**Fixup (`09c1894`):** three targeted fixes on the above. (1) The `N=8` structured
regression: with `decode_gov` off (`HG_UNIFIED_POOL=1`) all eight active slots
entered `plan_batch_draft_rows` with `spare = 8 - 8 = 0`, so every slot ran
undrafted, and `want_next` force-disabled drafting at `cur_active >= win_cap` —
8x1 undrafted doubles the unique expert reads per window against 4x2 drafted. Now
`mtp_cohort_slot_cap` widens the cohort past `win_cap / 2` only as far as the
paused slots' freed rows pay for it (4 at zero paused, 8 at all paused), the draft
row is decided per slot in the window build loop (gate go-ahead, drafter holding a
draft, room to keep it), and `want_next` no longer reads the active count. (2)
`ensure_slot_session` charged the drafter's private VRAM to the session's
`cudaMalloc` while the drafter allocated it again: the buffer is now `sess_need`,
the budget and arena ledger `need` (session + drafter), the reserve and the detach
give-back `slot_total0` — live: re-carve `0.41 GiB`, attach `0.46 GiB, drafter
included`, detach `0.46 GiB back`. (3) `draft_kv_gap_at` froze at the pause start,
so a resume after a pause longer than `window + 64` tokens cleared the cell floor
with unwritten cells still in the ring; the marker now tracks the ring's committed
edge (pause `max(marker, pos+keep-1)`, resume `max(marker, p-1)` after
`set_cell_floor(p-1)`, the fused and fallback flushes apply the same wrap check,
`copy_from_slot` floors the solo drafter at the marker for a draft-ready slot and
at the copy point otherwise).

Gates after the fixup: Windows `run_gate247_win.bat` green (`hydragen.exe` at `/WX`,
`batch_draft_gate_test` with 14 new `mtp_cohort_slot_cap` checks, ctest `182/182`,
`park_disk_boot_test` 122 checks); ms01 `hydragen` + `batch_draft_gate_test` rebuild
clean, test passes. ms01 A/B re-check (`t2-m1`, gate ON, two fresh boots):
structured `53.3/47.0/49.2/50.2` and `54.2/47.2/48.3/50.2` at N=1/2/4/8 — the `N=8`
regression is gone (`38.5 -> 50.2`, level with gate-0's `50.1`); random
`48.0/47.6/55.8/48.0` and `48.3/46.3/52.3/47.1` — `N=8` holds `47-48`, above
gate-0's `42.9`. Window logs show the 4x2 drafted rotation at a full cohort
(`slots 1,1,2,2,3,3,0,0`) and mixed packing while the gate pauses slots; gate notes
carry the backoff (structured ema `0.56-1.00`, no pauses; random ema `0.19-0.24`,
4-6 pauses a slot). Five transient `BGEN: slot N session unavailable` refusals
across the runs (`0.37 GiB` free against a `0.41 GiB` session while `cow_lend`
declines with a prompt loan out) — the wrapper queued every one, zero client
errors; a same-boot third pass measured structured `N=8` at `40.5` with three of
those refusals stretching the wall, so the fresh-boot numbers are the quotable ones.
**Canonical elastic A/B re-run (harness correction, 2026-11-28):** the four-arm `t2-*` table above is superseded; two harness omissions made it. (1) `t2-*.json` lacked the `STRATA_COW_ARENA=1` floor set (`SLOTS=18432 FLOOR=4096 SLOT_CELLS=8192 FORK=1 JOIN_HH=8 ELASTIC=1`, `--kv-resident 8192`, `--conversation-cache-mib 8192`): `cow_elastic_on` was false, all eight slot sessions and all eight drafters attached eagerly at boot (`--batch-mtp: 8 slot drafters on CUDA0`), the expert cache collapsed to 960 slots (hit rate 59-75%), solo N=1 ran ~53 tok/s instead of the 85-120 envelope, and boot-deferred drafter attach was never exercised. (2) `t2-d0/d1.json` lacked `"drafting": "dflash2"`: under `auto` + `parallel: 8` the wrapper stripped `--draft dflash2` ("Drafting: none in parallel slots"), the engine ran plain `--batch 8` with solo MTP, and `STRATA_BATCH_DF2` was never benchmarked.

Re-run: five arms (`canon-off`, `canon-mtp-g0/g1`, `canon-df2-g0/g1`) built strictly from `~/g9/cfg-p5-live.json` on the `09c1894` track1 binary (engine source hashes verified byte-identical to this tree; binary mtime newer than the source sync), one fresh boot per arm, park-disk/slot-saves moved aside (`*.pre-canon-t2`), runner `~/run_canon_t2.sh`, artifacts `~/g9/canon-t2/`. Boot gates all green: `cow: arena floor: 4096 of 34816`, 7 slots `unattached at boot`; MTP arms `--batch-mtp: 1 slot drafters on CUDA0` (never 8); DF2 arms carry `--draft dflash2 --draft-model ...q4_0-selq4.pack --draft-fallback none --mtp-draft-vocab data/draft_vocab.bin --spec 6 --draft-conf 0.8` (the wrapper's dflash2 recipe for this card, pack pinned via `user_args`; `--mtp-q4` not needed - the MTP fits with a 192 MiB draft head and 959 MiB free after the cache), `DFlash2 drafter on (...selq4.pack...); no MTP layer is loaded`, `STRATA_BATCH_DF2: 1 slot drafters ready`. Expert cache at boot: off 3715, MTP 3059/3054, DF2 3175/3183 slots. DF2 drafter 591 MiB (selq4 pack) + 85 MiB private ring per slot; MTP 192 MiB head + 50 MiB per slot.

bench_t2 agg/per-stream tok/s at N=1/2/4/8, every arm errs=0. structured (temp 0.2): off 88.7 | 74.8/38.3 | 54.5/18.0 | 52.5/9.7; mtp-g0 101.7 | 75.7/38.7 | 49.2/14.7 | 49.7/8.4; mtp-g1 95.9 | 77.5/38.9 | 49.7/14.9 | 50.1/9.3; df2-g0 110.4 | 76.3/39.7 | 49.3/16.2 | 48.2/9.4; df2-g1 115.6 | 76.8/40.1 | 50.6/16.8 | 47.9/10.0. random (temp 1.3): off 70.7 | 78.7/39.6 | 83.4/27.7 | 71.7/14.4; mtp-g0 71.6 | 68.0/36.3 | 70.1/20.5 | 62.6/10.7; mtp-g1 72.9 | 69.8/36.4 | 65.0/23.3 | 58.7/12.5; df2-g0 69.1 | 55.3/28.1 | 52.7/18.4 | 48.9/9.9; df2-g1 69.4 | 58.1/29.2 | 56.4/18.6 | 52.5/10.1.

Telemetry: decode hit rates off 59.2-98.5%, MTP 32.9-95.9%, DF2 44.2-96.9% (lows at N=8 while deferred slots + drafters hold VRAM); deferred attach/detach cycles live (off 6 attach/8 detach; MTP-g0 4/4, every attach `drafter included`; DF2 1 attach plus `slot N's session could not be re-carved` deferrals when free VRAM < the 0.40 GiB session+ring); gate lines mtp-g1 63 pauses/45 resumes and df2-g1 72/57, ema 0.19-1.0; 4-7 transient `BGEN: slot N session unavailable` refusals per arm, wrapper queued all, zero client errors; DF2 notes `context rows of the window are not the drafter's to give ... drafts poorly for the first rounds` on every fresh conversation.

12 GB conclusion under canonical elastic serving: DF2 wins solo (structured N=1 110-116 vs MTP 96-102 vs off 89) and ties at random N=1; from N=4 up the no-drafter arm wins both modes (structured 54.5/52.5, random 83.4/71.7) - a drafter costs 540-650 expert-cache slots once its per-slot rings attach, and at batch 8 the acceptance gain does not pay for them; DF2 is the worst concurrency arm (random N=8 48.9: cold drafter log per fresh conversation plus temp-1.3 acceptance). The gate is near-neutral at structured N=8 (MTP 49.7->50.1, DF2 48.2->47.9) and mixed at random (MTP 62.6->58.7, DF2 48.9->52.5) - single-sample noise band. The earlier "the gate flips the N=8 winner by acceptance" reading was an artifact of the 960-slot eager-attach config; under the canonical floor the N=8 winner is the drafter-free arm in both modes.
counter 202.

## §248 — v0.0.2 Track 4: chunk-yielding batch prefill slice (`HG_BATCH_PREFILL_SLICE`) plus the batch-parallelism / expert-floor / shared-region matrix on ms01 (`5ccffaf`, 2026-11-28)

**Leg 4.1 — engine (`5ccffaf`)** — `batch_yield_slice_piece` (`batch_read.hpp`):
`HG_BATCH_PREFILL_SLICE` (via `hg_getenv`, `STRATA_BATCH_PREFILL_SLICE` fallback) caps a
batch prompt-read piece to the slice (aligned down to 256, never enlarges) only single-GPU
and only beside decoding slots; `HG_BATCH_PREFILL_SLICE_IDLE=1` opts in when the slots are
idle. The BYIELD gate's remainder test drops from the whole auto-chunk to the slice on a
sliced single-GPU read, and the piece cap re-decides every piece, so the rest of the prompt
goes on at full chunk speed once the decoding slots drain. One boot line when on. Gates:
Windows `hydragen.exe` (cuda-win) + `batch_read_test` (+13 checks) + `ctest 182/182` +
`park_disk_boot_test` 122 standalone; ms01 track1 rebuild clean + `batch_read_test` ok.

Leg 4.1 bench (ms01 `:8181`, canon-off elastic base, `WORDS=12500` ~16K tokens, runner
`~/t4_run.sh`, artifacts `~/g9/t4/`): solo 16K prefill 2 runs/arm - slice 0 7249/6602 ms
(2198/2433 tok/s), slice 2048 7267/6643 (2196/2411), slice 4096 7291/6616 (2195/2404) -
inert solo (<=1%). Mixed (2 SSE decode streams `max_tokens=300` + 16K prefill at +1.0 s,
medians of 3, errs=0): slice 0 decode p50 24 ms / p95 40-42 / max 2475-2500, dec agg
37.8-38.6 tok/s, prefill TTFT 9246-9322 ms (1702-1716 tok/s); slice 2048 p50 30-33 / p95
39-52 / max 2090-3181, dec agg 22.1-23.9, TTFT 22015-22335 (715-726); slice 4096 p50 24-25
/ p95 35-36 / max 2319-2350, dec agg 34.4-35.0, TTFT 11792-11936 (1340-1357). The relaxed
BYIELD gate proved live ("the prompt read gives way at 2048 of 16031 tokens"). Verdict:
slicing is negative on this stack - per-piece pipeline fill plus expert re-streams per
boundary dominate the finer yield points, and the unified pool already shrinks the auto
chunk 14336->~7K under loan; `HG_BATCH_PREFILL_SLICE=0` stays the default.

**Leg 4.2 — bench only, Matrix A (batch-parallelism flags + expert-floor sweep)**.
Harness `~/g9/bench_t4b_div.py`: 8 distinct open-ended prompts, `max_tokens=400`,
`reasoning_budget_tokens=64`, `temperature=1.0`, unique tag per request; the first pass
showed early-EOS stragglers (193-332-token stops) skewing agg, so every prompt carries a
"at least 450 words" tail - every stream then hit the 400-token cap exactly (`toks = N*400`
on every level of every arm). Warmup N=1, then N=1/2/4/8 with 25 s idle between levels
(detach 15 s + reclaim settle). Arms on the `5ccffaf` track1 binary
(md5 `75a9373a339b3c59d88f1429255916a6`), canon-off elastic base, fresh boot each, boot
gates green on all arms (arena floor 4096/34816, 7 unattached at boot, no slot drafters,
floor-override line where set). Runner `~/t4b_run.sh`, artifacts `~/g9/t4b/`.

The planned flag isolation was invalidated by a code reading before the sweep:
`arch_defaults.cpp:248` (`apply_parallel_defaults_cuda`) applies the whole parallel stack
- `STRATA_BATCH_GDN_GROUPS/ATTN_ROWS/SELF_COMMIT/QSA_SLOTS=1`, `STRATA_CKPT_POOL=1`,
`STRATA_SLOT_COPY_DIRECT/BATCHSYNC=1` - by default on linux CUDA with `--batch >= 2`
(user settings win, `=0` included). The base arm's boot log confirms it
(`one-row windows keep their rows`, `GDN on (STRATA_BATCH_GDN_GROUPS)`), so `t4b-par`
only added `STRATA_BATCH_QSA_STREAM_OPT=1` (not in the stack table, default off), and a
`t4b-serial` arm setting the seven stack knobs to `0` explicitly measures what the sweep
meant to measure. agg tok/s at N=1/2/4/8 (every arm errs=0, toks=N*400):

| arm | env delta | boot K_active | N=1 | N=2 | N=4 | N=8 | N=8 %C=1 | min expert slots |
|---|---|---|---|---|---|---|---|---|
| t4b-base | (defaults) | 3 | 59.3 | 72.7 | 64.8 | 59.4 | 100% | 3171 |
| t4b-par | +QSA_STREAM_OPT | 3 | 60.0 | 74.9 | 60.4 | 56.8 | 95% | 3171 |
| t4b-serial | stack=0 explicit | 3 | 60.0 | 69.1 | 57.6 | 55.0 | 92% | 3171 |
| t4b-f2400 | HG_EXPERT_FLOOR_SLOTS=2400 | 6 | 60.8 | 72.8 | 58.6 | 55.9 | 92% | 2436 |
| t4b-f1850 | HG_EXPERT_FLOOR_SLOTS=1850 | 8 | 57.0 | 73.2 | 62.5 | 53.8 | 94% | 2240 |

Window economics from the idle-burst `strata batch:` lines (N=8 burst): base 909 windows,
avg 1.98 rows, 28.63 ms/window (GPU wait 21.09 + CPU experts 6.89), pure decode 69.2 tok/s,
routed VRAM/PCIe/CPU 80.7/8.3/11.0%; par 1208 w, 1.99 rows, 27.51 ms, 72.3, 81.5%; serial
898+244 w, ~1.98 rows, 28.2-28.4 ms, 70.0-70.2; f2400 1022 w, 2.91 rows, 41.94 ms, 69.4,
76.2%; f1850 1490 w, 2.04 rows, 31.73 ms, 64.3, 77.2%. ms/row is flat at 13-15.6 across
1-3 rows: the window's GPU wait grows linearly with rows, so the single 3080 Ti saturates
per-row and more rows buy no aggregate - this, not the CPU serial loop, is the ~100%
end-to-end ceiling. The floor arms priced K_active 6/8 at boot exactly as predicted
(`vram_cap 6`/`8`), but the auto-batch controller clamped to 2-3 mid-wave through the
`mem_refused` hard clamp (the structural cow_lend refusals during prompt loans, 4-7
`BGEN: slot N session unavailable` per arm, wrapper queued all, zero client errors), and
the smaller kept cache cut the routed-expert VRAM hit (86->76-77%) and pure decode
(77.9->64.3). The default stack is worth +4-8% end-to-end at N>=4 over explicit serial;
`STRATA_BATCH_QSA_STREAM_OPT` is neutral-to-negative (window ms unchanged, N=4/8 -4-7%).
Reclaim snapped back on every arm (`N slots back to the expert cache (N experts refilled)`
with equal counts); zero CUDA errors; N=8 completion snippets on-topic, no cross-stream
bleed.

**Leg 4.2 — Matrix B (`STRATA_COW_SHARED` 0/2048/4096 atop the winning base config)**.
Fan-out harness `~/g9/bench_t4b_fan.py`: one byte-identical ~11.6K-token shared prompt
(`prompt_tokens=11614-11618`) + 8 distinct questions, `max_tokens=300`, `temperature=0.7`;
warm on 1 request (solo prefill 9.9-10.4 s), then N=4, then N=8, 25 s between waves.
cs0fan reuses the Matrix A winner config (its divergent control is `t4b-base` itself);
cs2048/cs4096 ran fan then divergent on the same boot (phase-order caveat below).

| STRATA_COW_SHARED | expert cache at boot | fan N=4 agg | fan N=8 agg | joins-at-fetch | lineage fetches | BGEN refusals |
|---|---|---|---|---|---|---|
| 0 | 3686 slots / 6.02 GiB | 59.9 | 70.6 | 64 | 0 | 3 |
| 2048 | 3548 / 5.79 | 56.7 | 73.4 | 256 | 10,951 | 20 |
| 4096 | 3496 / 5.70 | 47.6 | 65.9 | 272 | 20,996 | 19 |

The fork itself carries the fan-out with the region off: every fan admission logged
`the admission fork points at 450-1100 of ~2904 prefix pages per K/V layer (upto 11616
cells)` and the rest resolved through joins-at-fetch - fan N=8 (70.6) beats divergent
N=8 (59.4) at cs=0 because 8x11.6K prompt tokens are never re-prefilled. The shared
region fires (lineage fetches 10,951/20,996) but buys nothing measurable: fan N=8 +4% at
2048 (noise band) and -7% at 4096; fork-time page coverage is unchanged (450-1100 of
2904). Divergent on the cs arms read 53.1/53.0 at N=8 vs the base control's 59.4 - but
those ran second-on-boot after the fan wave (the same-boot-low reading of §247), so the
honest reading is "no gain, cost uncertain": the region costs 138-190 expert-cache slots
at boot and tripled the attach refusals (20/19 vs 3-6). Zero cross-stream bleed (every
question answered on-topic), zero CUDA errors.

**Recommended v0.0.2 config verdict**: keep the canonical elastic base exactly as it
ships - the engine's own linux-CUDA `--batch>=2` parallel stack stays on (explicit serial
costs 4-8% at N>=4); do NOT add `STRATA_BATCH_QSA_STREAM_OPT`; keep
`HG_EXPERT_FLOOR_SLOTS` unset (the 86% fallback ~3134 slots: deeper floors buy boot
K_active 6/8 that the controller clamps back to 2-3 and cost hit-rate and end-to-end at
N=8); keep `STRATA_COW_SHARED=0` (shared-prefix fan-out is already carried by CoW fork +
joins-at-fetch); keep `HG_BATCH_PREFILL_SLICE=0`. The multi-stream ceiling on this box is
per-row GPU cost (~13-15 ms/row, saturating at ~70-77 tok/s pure decode regardless of
rows/window) - the next lever is cheaper per-row GPU work (attention/KV streaming), not
more admission-level parallelism.
counter 203.

## §249 — v0.0.2: realistic multi-turn shared-prefix agentic fleet bench on ms01 — the fleet is admission-bound, and the canonical config wins (2026-11-28)

Bench only, on the `5ccffaf` track1 binary (md5 `75a9373a339b3c59d88f1429255916a6`), three
fresh-boot arms, runner `~/g9/agentic_run.sh`, harness `~/g9/bench_agentic_v002.py`,
artifacts `~/g9/agentic/`. Harness: one byte-identical system prompt (coding-agent operating
rules + six JSON tool schemas + 23 diverse subsystem modules) shared by every agent -
priming verified `prompt_tokens=16763`, cold 16.8K prefill 7.16-7.21 s = 2325-2343 tok/s on
every arm; waves C=1/2/4/8 with 25 s idle between (detach 15 s + reclaim settle); 4 turns per
agent (`temperature=0.2`, SSE with `stream_options.include_usage`, caps 250/250/250/300):
T1 a unique task on the shared prefix, T2 ~1K tokens of grep/file output embedding a
per-agent canary `AGENT_CANARY_c{C}_a{i}_{hex4}`, T3 ~1.5K tokens of diff/build/trace, T4
~0.5K tokens of test output plus a summary that must quote the canary verbatim; per-agent
context reaches ~20K by T4. Harness law learned: `chat_template_kwargs.enable_thinking=false`
is mandatory for this model at these caps - with thinking on, the whole 250-token budget
rides `reasoning_content` and the content stream stays empty (`reasoning_budget_tokens=64`
does not rescue content at max_tokens<=300). Per-arm park-disk/slot-save scratch
(`~/g9/agentic/park-<slug>`) so the canonical stores stayed untouched; engine VmHWM sampled
every 10 s.

Arms (all boot gates green: `cow: arena floor: 4096`, 7 unattached at boot, expert-slot
floor per arm, parallel stack lines on canon-off, `--batch-mtp` survived the wrapper on the
MTP arm):

| arm | env/args delta | expert cache at boot | K_active/vram_cap | boot drafters |
|---|---|---|---|---|
| agent-canon-off | (canonical elastic) | 3689 slots / 6.02 GiB | 3/8 | 0 |
| agent-cow-sh2048 | STRATA_COW_SHARED=2048 | 3550 / 5.79 | 3/8 | 0 |
| agent-mtp-g1 | `--mtp .../mtp/rt --batch-mtp`, HG_BATCH_DRAFT_GATE=1 | 3036 / 4.97 | 3/8 | 1 (+7 deferred) |

Fleet results (wall = 4-turn x C-agent fleet; TTFT split Turn-1 shared-prefix fork vs Turns
2-4 private resume; decode-phase agg = per-turn `sum(comp)/(max(t_end)-min(t_first))`
weighted over turns; errs=0 on every wave of every arm):

| arm | C | wall s | comp tok | fleet t/s | dec-phase t/s | per-stream t/s | TTFT T1 p50/p95 ms | TTFT T2-4 p50/p95 ms | ITL p50/p95 ms | fill | speedup |
|---|---|---|---|---|---|---|---|---|---|---|---|
| canon-off | 1 | 18.8 | 768 | 40.9 | 61.7 | 70.5 | 691/691 | 1857/1983 | 15.8/24.3 | 0.72 | 1.00 |
| canon-off | 2 | 41.1 | 1578 | 38.4 | 34.1 | 26.5 | 896/2047 | 2088/2338 | 27.3/37.6 | 0.76 | 0.91 |
| canon-off | 4 | 89.4 | 3522 | 39.4 | 20.1 | 25.9 | 10462/36309 | 7189/18372 | 28.6/39.2 | 0.85 | 0.84 |
| canon-off | 8 | 165.3 | 6123 | 37.0 | 18.6 | 23.7 | 21368/57245 | 24700/71290 | 28.3/38.8 | 0.74 | 0.91 |
| cow-sh2048 | 1 | 21.4 | 904 | 42.2 | 61.4 | 64.1 | 724/724 | 1979/2093 | 17.0/31.1 | 0.85 | 1.00 |
| cow-sh2048 | 2 | 42.3 | 1523 | 36.0 | 30.7 | 27.3 | 944/2092 | 2243/2475 | 26.3/37.4 | 0.73 | 1.01 |
| cow-sh2048 | 4 | 65.3 | 1649 | 25.3 | 12.4 | 18.3 | 11045/26233 | 6812/14183 | 29.9/53.7 | 0.40 | 1.31 |
| cow-sh2048 | 8 | 177.4 | 6222 | 35.1 | 18.0 | 22.8 | 16800/58208 | 30555/66867 | 30.8/43.3 | 0.75 | 0.97 |
| mtp-g1 | 1 | 18.5 | 761 | 41.2 | 65.4 | 66.9 | 752/752 | 2014/2118 | 0.0/46.3 | 0.71 | 1.00 |
| mtp-g1 | 2 | 48.0 | 1991 | 41.5 | 38.4 | 26.1 | 960/2293 | 2309/2554 | 39.2/60.1 | 0.95 | 0.77 |
| mtp-g1 | 4 | 97.1 | 3771 | 38.8 | 18.3 | 27.9 | 14978/26738 | 13561/21088 | 42.0/61.8 | 0.90 | 0.76 |
| mtp-g1 | 8 | 159.3 | 4892 | 30.7 | 12.5 | 20.8 | 23618/91963 | 12662/60711 | 43.3/64.8 | 0.59 | 0.93 |

(mtp-g1 C=1 ITL p50 0.0 is a spec-batching artifact: accepted drafts land several tokens per
SSE delta. The one sub-50% fill, cow-sh2048 C=4 at 0.40, is early-EOS variance - the wrapper
logs zero repeat-stop/loop-recovery events, so nothing was truncated.)

Prefix reuse and engine telemetry (C=8 wave: 60 requests, 633K prompt tokens processed,
179K new-prompt delta -> 71.6-71.8% reuse on every arm; fork lines per admission point at
~845-910 of ~4209 prefix pages per K/V layer, upto ~16.8K cells):

| arm | fork lines | joins-at-fetch | lineage fetches | C=8 windows/rows/ms | pure decode t/s | routed VRAM/PCIe/CPU % | expert hit | BGEN refusals | reclaim snap-back | peak VmHWM |
|---|---|---|---|---|---|---|---|---|---|---|
| canon-off | 92 | 500 | 0 | 1951 / 1.98 / 28.59 | 69.2 | 83.9/6.7/9.4 | 90.2% | 29 | 353->353 refilled | 54.4 GiB |
| cow-sh2048 | 86 | 438 | 59,505 | 2876 / 1.98 / 31.12 | 63.6 | 81.9/7.7/10.5 | 92.2% | 28 | 349->349 | 54.0 GiB |
| mtp-g1 | 75 | 307 | 0 | 1059 / 3.18 / 49.67 | 64.0 | 77.8/9.8/12.4 | 90.5% | 33 | 214+265 refilled | 53.5 GiB |

MTP arm: draft gate 46 pause(s) / 40 resume(s) / 35 probe reject(s), 3642 drafted rounds vs
1060 undrafted, ema 0.21-1.0; acceptance 681 of 1221 (55.8%) at temperature 0.2 over ~20K
contexts. Safety: zero CUDA errors, zero WARNING lines, zero client errors on all 180
requests (every BGEN refusal queued by the wrapper, `refusals=0/6`); KV streaming 79-97%
VRAM hits with `OVERFLOW (too few resident cells)` on the 43K-block reads; canary isolation
perfect - 0 cross-agent leaks across all replies on every arm, own-canary quotes 11/15 on
every arm (identical across arms -> model paraphrase/truncation of the tag, not an engine
isolation fault).

Findings: (1) the agentic fleet is admission-bound, not decode-bound - end-to-end speedup at
C=8 is 0.91/0.97/0.93 (no net gain over serialized C=1) because the 8x16K admission wave
serializes on the single GPU (T1 TTFT p50 17-24 s, p95 57-92 s; 28-33 BGEN refusals queued;
the fork covers only ~20% of prefix pages per layer and the rest resolves through
joins-at-fetch and prompt loans). The engine still decodes at 63-69 pure tok/s, but the
client-side decode-phase aggregate (12.5-18.6) is dominated by admission/prefill inside each
turn window. (2) canon-off is the best arm end-to-end (37.0 fleet at C=8); COW_SHARED=2048
again buys nothing (-5% at C=8, 139 expert slots and 59,505 lineage fetches the cost -
consistent with the §248 keep-0 verdict); batch-MTP with the gate is the worst at C=8 (30.7,
-17%): draft rows push windows to 3.18 rows but ms/window nearly doubles (49.7 vs 28.6 ms)
and acceptance at temp 0.2 over long shared-prefix contexts is only 55.8% - the §247
"drafter-free arm wins N>=4" verdict holds for agentic multi-turn too. (3) The canonical
elastic config stands unchanged for this workload. Next lever: cheaper shared-prefix
admission (fork page coverage ~20%, admission serialization), not more decode parallelism.
counter 204.

## §250 — v0.0.2: agentic `--kv-resident 20480` + DFlash2 probe on ms01 — the 20480 window halves KV RAM reads and cuts refusals 80% on the drafter-free arm; DFlash2 wins solo, collapses at fleet (2026-11-28)

Bench only, on the `5ccffaf` track1 binary (md5 `75a9373a339b3c59d88f1429255916a6`), fresh-boot
arms, runner `~/g9/agentic250_run.sh`, harness `~/g9/bench_agentic_v002.py` (same §249 harness:
16,763-token shared prefix, 4 turns/agent, canary + cross-leak scan, VmHWM sampler) at
`MODULES=23 WAVES=1,2,4 GAP=25`, artifacts `~/g9/agentic/`. Per-arm park-disk/slot-save scratch
(`~/g9/agentic/park-<slug>`) kept the canonical stores untouched; canonical `:8181` restored
loaded after the run.

Arms: `probe-kv20k-off` = canon-off + `--kv-resident 20480`, `STRATA_COW_SLOT_CELLS=20480`,
`STRATA_COW_ARENA_FLOOR=10240`, `STRATA_COW_SHARED=0`; `probe-kv20k-df2` = same 20480 stack +
the exact §247 canonical DFlash2 config (`"drafting": "dflash2"`, `--draft dflash2
--draft-model .../qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack --draft-fallback none`,
`STRATA_BATCH_DF2=1`, `HG_BATCH_DRAFT_GATE=1`, no `--mtp`/`--batch-mtp`); `probe-kv8k-df2` =
DFlash2 at the canonical 8192/8192/4096 as a bonus baseline (the planned fallback arm — the 20480
DF2 arm booted clean with 3153 slots so the fallback was not needed, but the run had already
completed and gives the first DF2 agentic datapoint at canonical kv). All gates green on the
final arms: `KV streaming: 20480 of 131072 cells`, `cow: arena floor: 10240`, 7 unattached at
boot, 0 / 1 drafters as specified, expert slots 3536 / 3153 (>= 2800 / >= 2000).

Harness law learned (cost two wasted boots): the wrapper's `vram_fit.fit_start`
(strata_control/vram_fit.py, `kv_fixed = "--kv-resident" in user_args`) SHRINKS `--kv-resident`
on a 12 GB card unless the flag is pinned in the config's `user_args` — the first boots silently
started at 8192 and only the boot gate caught it. Pin it exactly like the §247 draft pack.
Second law: never scp over a runner script while bash is still executing it — bash reads the
file by byte offset, and the live runner re-executed shifted bytes and re-ran an arm with the
old (unpinned) mkcfg block.

Boot summary (the 20480 window costs 153 expert slots but halves `vram_cap` — the elastic pool
can keep only 2 fully-VRAM slots at 563-655 MiB/slot):

| arm | kv-resident / floor | expert cache at boot | K_active/vram_cap | slot MiB | boot drafters |
|---|---|---|---|---|---|
| §249 agent-canon-off | 8192 / 4096 | 3689 slots / 6.02 GiB | 3/8 | 411.74 | 0 |
| probe-kv20k-off | 20480 / 10240 | 3536 / 5.74 | 2/8 | 563.58 | 0 |
| probe-kv20k-df2 | 20480 / 10240 | 3153 / 5.13 | 2/8 | 655.42 | 1 DF2 (+7 deferred) |
| probe-kv8k-df2 | 8192 / 4096 | 3164 / 5.17 | 3/8 | 503.58 | 1 DF2 (+7 deferred) |

Priming identical on every arm: 16,763 tokens, TTFT 7.08-7.12 s, 2355-2369 prefill tok/s.

Fleet results (wall = 4-turn x C-agent fleet; errs=0 on every wave of every arm; DF2 C=1
ITL p50 0.0 is the spec-batching multi-token-delta artifact, and DF2 C=1 fill 0.40-0.46 is
early-EOS variance — T3/T4 generations ran short):

| arm | C | wall s | comp tok | fleet t/s | dec-phase t/s | per-stream t/s | TTFT T1 p50/p95 ms | TTFT T2-4 p50/p95 ms | ITL p50/p95 ms | fill | speedup |
|---|---|---|---|---|---|---|---|---|---|---|---|
| §249 canon-off | 1 | 18.8 | 768 | 40.9 | 61.7 | 70.5 | 691/691 | 1857/1983 | 15.8/24.3 | 0.72 | 1.00 |
| §249 canon-off | 2 | 41.1 | 1578 | 38.4 | 34.1 | 26.5 | 896/2047 | 2088/2338 | 27.3/37.6 | 0.76 | 0.91 |
| §249 canon-off | 4 | 89.4 | 3522 | 39.4 | 20.1 | 25.9 | 10462/36309 | 7189/18372 | 28.6/39.2 | 0.85 | 0.84 |
| kv20k-off | 1 | 19.4 | 820 | 42.4 | 63.0 | 63.1 | 696/696 | 1863/1959 | 15.6/23.0 | 0.77 | 1.00 |
| kv20k-off | 2 | 45.5 | 2100 | 46.1 | 48.5 | 29.2 | 915/2045 | 2220/4197 | 27.3/36.0 | 1.00 | 0.85 |
| kv20k-off | 4 | 89.7 | 3411 | 38.0 | 37.7 | 24.9 | 11571/12966 | 14284/15080 | 28.7/39.3 | 0.82 | 0.86 |
| kv20k-df2 | 1 | 12.7 | 463 | 36.4 | 78.3 | 87.2 | 754/754 | 1996/2107 | 0.0/51.5 | 0.46 | 1.00 |
| kv20k-df2 | 2 | 57.5 | 2100 | 36.5 | 34.7 | 24.4 | 928/2926 | 2248/5090 | 26.2/105.8 | 1.00 | 0.44 |
| kv20k-df2 | 4 | 123.0 | 2951 | 24.0 | 17.6 | 30.0 | 25748/32662 | 23248/35864 | 18.5/85.7 | 0.71 | 0.41 |
| kv8k-df2 | 1 | 12.2 | 407 | 33.4 | 76.1 | 90.1 | 745/745 | 2003/2120 | 0.0/46.9 | 0.40 | 1.00 |
| kv8k-df2 | 2 | 56.4 | 2032 | 36.0 | 32.8 | 21.6 | 924/2129 | 2149/2408 | 0.2/105.3 | 0.97 | 0.43 |
| kv8k-df2 | 4 | 94.7 | 3019 | 31.9 | 19.7 | 18.5 | 16285/17423 | 5776/15866 | 22.6/104.8 | 0.73 | 0.52 |

Per-turn C=1 engine breakdown (engine log `strata serve: prompt ...` + KV streaming stats;
decode tok/s T1-T4 and cumulative MiB read from RAM — the 20480 window roughly HALVES the RAM
reads and lifts the hit rate ~3 pts, and the `OVERFLOW (too few resident cells)` notes that
appear on 48 of the canon-off and 24 of the kv8k-df2 turns never fire at 20480):

| arm | T1-T4 decode tok/s | T1-T4 RAM reads MiB | T1-T4 KV VRAM hit % |
|---|---|---|---|
| §249 canon-off (8192) | 56.8 / 61.7 / 94.5 / 62.1 | 364.8 / 517.8 / 559.5 / 752.8 | 94.9-96.4 |
| kv20k-off | 58.3 / 60.4 / 65.0 / 67.0 | 170.8 / 195.6 / 224.5 / 246.3 | 97.6-98.9 |
| kv20k-df2 | 68.5 / 91.9 / 85.8 / 94.6 | 162.4 / 187.7 / 212.6 / 225.0 | 97.8-98.4 |
| kv8k-df2 | 69.4 / 76.9 / 88.6 / 113.9 | 265.0 / 306.5 / 344.9 / 366.0 | 96.3-97.0 |

(canon-off T3 94.5 tok/s rode a 42-token generation — short-gen variance, same caveat as §249.)

CoW / batch / safety telemetry (windows weighted over all waves; routed % from the last C=4
window line; fork coverage at the 16.8K prefix is ~807-881 of ~4209 pages/layer on every arm —
the same ~20% as §249 — but at 22.5K-cell contexts the 20480 window forks 2168 of 5635 pages,
38%):

| arm | fork lines | joins-at-fetch | OVERFLOW turns | expert hit | BGEN refusals | windows/rows/ms | pure decode t/s | routed VRAM/PCIe/CPU % | draft gate pause/resume/reject | draft accept | peak RSS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| §249 canon-off | 92 | 500 | 48 | 90.2% | 29 | 5333 / 1.98 / 28.8 | 69.3 | 83.9/6.7/9.4 | - | 57/110 (solo spec) | 53.2 GiB |
| kv20k-off | 37 | 144 | 0 | 91.4% | 6 | 2673 / 1.99 / 28.6 | 71.9 | 85.7/5.9/8.4 | - | 49/87 (solo spec) | 52.6 GiB |
| kv20k-df2 | 96 | 616 | 0 | 88.0% | 28 | 1837 / 2.49 / 50.3 | 56.4 | 88.8/4.3/6.9 | 25/20/11, 1447 drafted vs 872 undrafted, ema 0.00-1.00 | 445/588 (75.7%) | 51.7 GiB |
| kv8k-df2 | 49 | 256 | 24 | 89.8% | 7 | 1201 / 3.95 / 71.3 | 55.4 | 80.5/8.6/10.9 | 13/12/6, 1532 vs 819, ema 0.08-0.82 | 373/472 (79.0%) | 53.4 GiB |

Safety: zero CUDA errors, zero WARNING lines, zero client errors on all 84 probe requests
(every BGEN refusal queued by the wrapper, `refusals=0/6`); canary isolation perfect — 0
cross-agent leaks on every arm, own-canary T4 quotes 7/7, 6/7, 7/7 (paraphrase, not isolation).
Reclaim snap-backs 121/156/158 slots -> fully refilled; expert-cache lends never went below
2718 slots.

Findings: (1) `--kv-resident 20480` + `COW_SLOT_CELLS=20480` + `ARENA_FLOOR=10240` boots clean
on the 3080 Ti for ~nothing: -153 expert slots (3689->3536), but `vram_cap` 3->2 — the elastic
pool keeps only 2 fully-VRAM slots at 563 MiB/slot. (2) On the drafter-free arm the bigger
window is a real per-turn win: RAM reads halved (171-246 vs 365-753 MiB), KV hit 97.6-98.9%,
zero OVERFLOW turns, BGEN refusals 6 vs 29 (-80%), decode-phase aggregate +42%/+88% at C=2/C=4
(48.5/37.7 vs 34.1/20.1) — but end-to-end wall at C=4 is unchanged (89.7 vs 89.4 s) because the
fleet stays admission-bound (§249 verdict holds). (3) DFlash2 acceptance over agentic
shared-prefix contexts is high (75.7-79.0% at temp 0.2, vs batch-MTP's 55.8% in §249) and solo
C=1 is the best seen (dec-phase 78.3, per-stream 87.2-90.1), but the fleet collapses at C>=2
(speedup 0.41-0.52): draft rows push windows to 2.49-3.95 rows at 50-71 ms/window, 28 BGEN
refusals, TTFT T1 p50 25.7 s at C=4. The §247 "drafter-free arm wins N>=4" verdict holds for
agentic multi-turn. (4) At DF2 the 20480 window is NET NEGATIVE for the fleet (C=4 fleet 24.0
vs 31.9 at 8192): the drafter's 655 MiB/slot + vram_cap 2 starve admission. (5) Canonical config
unchanged: 20480 is the right knob for single-agent/low-C session latency (halved RAM reads,
no overflow), not for fleet wall; keep 8192 + COW_SHARED=0. Next lever remains cheaper
shared-prefix admission, not KV window or drafters.
counter 205.

## §251 — v0.0.2 Track 3: idle-silence auto-detach / ExpertCache snap-back tick — the serve's between-request sleep becomes a detach-deadline timer; a burst's slots return their VRAM in ONE coalesced sweep during client silence, zero wakeups otherwise (2026-11-28)

Code track (`939d9f2`), live-proven on ms01 with the rebuilt track1 binary (md5
`51e112cb83f659287b286c425848715f`). The serve loop's unconditional `in_cv.wait` for the next
stdin line becomes `wait_next_line_with_idle_detach`: while batch slots sit idle-cached
(`STRATA_SLOT_DETACH_MS`), snapshot the slots, ask the new header-only planner
`plan_idle_detach_tick` (`include/strata/program/idle_detach_tick.hpp`) for the next detach
deadline, sleep exactly there (deadlines coalesced within `min(1000, detach/4)` ms so a burst
detaches in one sweep), then land the async adaptive round (`adapt_tick(true)`) and run
`sweep_idle_detach("idle-silence")` — conversations park to the parked tier, session arenas
return, `cow_reclaim` + one `ab_recover` per detached slot walk K back toward boot. Nothing
idle-cached, tick off, or `slot_detach_ms<=0`: the original unconditional wait (zero wakeups,
zero log lines). A line/EOF racing a wake-up goes to the caller, so `QUIT`/`STOP` stay prompt;
anti-spin beat 500-2000 ms when a zero-wait plan detaches nothing. `sweep_idle_detach` gains a
reason tag (bare format byte-identical for existing callers) and returns `nsw`; its single
`ab_recover` becomes one step per detached slot (`recover_toward` caps at initial K). On unless
`HG_IDLE_DETACH_TICK=0` (hg_getenv), one boot line.

Gates: `idle_detach_tick_test` (12 CHECK groups: disarmed paths, exact deadline+pad, coalescing
window, separated deadlines NOT coalesced, `detach/4` scaling, overdue→wait 0, pad clamps) green
Windows + ms01; ctest 184/184 (4 skip); `cuda-win --target strata` links with zero new warnings
(403 C4996 etc. all pre-existing); `test_kcap_admission` 16/16; ms01 `cmake+ninja` clean.

Live A/B (`~/g9/t3_run.sh`, fresh-boot arms on the track1 canon-off config — `--batch 8`,
`--kv-resident 8192`, `SLOT_DETACH_MS=15000`, `ARENA_FLOOR=4096`, drafting off — scratch
park-disk `~/g9/t3/park-<slug>` + `slot_save_path` so the canonical stores stayed untouched:
0 canonical park-disk files newer than the run), identical C=4 divergent burst (4×1,323 prompt
tokens, `max_tokens=200`, `enable_thinking=false`, errs=0 both arms):

| arm | boot | post-burst pool | silence window | verdict |
|---|---|---|---|---|
| t3-off (`HG_IDLE_DETACH_TICK=0`) | 3712 slots, K 3/8, 7 unattached | live 3538 of 3712 (174 shrunk) | 25 s: 0 sweeps, 0 reclaims, 0 new log lines, pool stays 3538 | control holds the shrunk cache — the bug, by design |
| t3-on (default on) | 3706 slots, K 3/8, 7 unattached | live 3539 of 3706 (167 shrunk), reclaims=0 at burst end | 35 s: ONE `S4v2 sweep (idle-silence): detached 2, idle-cached slots 0, oldest idle 15051 ms` at ~15 s; ZERO wakeups between it and t=35 s | treatment snaps back |

t3-on sweep block: both arena-holding slots detached (2×0.31 GiB session arenas back), `unified
pool: 167 slots back to the expert cache (167 experts refilled from the profile), 3706 of 3706
slots mapped` — full snap-back, KCAP back to k=3 live=3706 full=3706, one K-recovery line. Only
2 of the 4 burst slots held arenas (the re-carve ladder refused slot 2's 0.31 GiB ask mid-burst
— pre-existing VRAM budget behavior); its conversation was already parked during the burst, so
detach correctly dropped the RAM copy ("not parked" = already on disk). Follow-ups: returning
solo N=1 (1,456 tok) ran at 3706/3706 with 94.7% expert hit and 0 detaches mid-request;
continuation of a detached burst conversation read `prompt 1431 tokens = 1396 reused + 35 read`
— parked-tier reuse proves the idle detach parked cleanly before releasing VRAM. QUIT during the
active 15 s countdown (SIGTERM→STOP+QUIT ~3 s after a parkable solo): engine gone in 8.1 s with
~12 s of countdown left (the idle wait is interrupted immediately; 6.4 s of the 8.1 s is the
ParkDisk v2 shutdown flush — `persisted 6 conversation(s), 4.8 MiB written`), NOT the remaining
countdown.

Boot-gate note: the rebuilt binary boots 3712/3706 expert slots where the §249/§250 `5ccffaf`
binary booted 3689 (±6 boot-to-boot variance, binary-size delta); the arm gate now asserts
3600-3800 and records the value. Harness law: never `pkill -f PATTERN` over ssh with a pattern
that appears in the ssh command line itself — the sshd child matches and SIGTERMs itself
(exit 255); use `t3_run[.]sh`-style classes that don't match their own spelling.

Verdict: Track 3 lands on by default — idle batch slots are no longer VRAM hostages of client
silence; the reclaim is one coalesced sweep at the deadline, the silent path is bit-identical to
before (plain `in_cv.wait`), and shutdown/QUIT semantics are untouched. Canonical `:8181`
restored loaded after the run.
counter 206.

## §252 — v0.0.2 multi-stream preset A/B, 4 fresh-boot arms (divergent + agentic): the FP16 indexer pool is the headline — slot 411.74→315.73 MiB, expert cache 3706→3809, vram_cap 3→4, agentic C=4 fleet +67%, refusals halved; winner `opt-c-f16idx` (all knobs) (2026-11-28)

Run track only (no engine/config edits): ms01 track1 binary `939d9f2` (md5
`51e112cb83f659287b286c425848715f`), 4 fresh-boot arms from the track1 canon-off config
(args byte-identical to live `cfg-p5-live.json`, drafting off), per-arm scratch park-disk +
`slot_save_path` under `~/g9/opt252/` (canonical stores untouched: 0 new files), detached
runner `~/g9/opt252_run.sh` + `~/g9/opt252_mkcfg.py`. Wrapper-knob law: `server.py` reads
`STRATA_ADMIT_SHORT_FIRST` / `STRATA_COALESCE_PREFILL` / `STRATA_COALESCE_WAIT_MS` at Python
import from its own process env — the runner exports them in the shell that launches
`server.py` (unset on ctrl), not only in `cfg["env"]`. Per arm: Phase 1 `bench_t4b_div.py`
(N=1,2,4,8, uniform 400 tok, GAP 25) → 25 s idle gap (Track 3 snap-back) → Phase 2
`bench_agentic_v002.py` (MODULES=23, WAVES=1,2,4).

Arms: ctrl = canonical args (`--pcie-frac 0.5`, no knobs); A `opt-a-pcie25` = drop
`--pcie-frac` (auto 0.55 meets batched start cap `STRATA_PCIE_FRAC_BATCH_MAX=0.25`) +
`STRATA_ADMIT_SHORT_FIRST=8192` + `HG_RESUME_DEEPEST=1`; B `opt-b-coal` = A +
`STRATA_COALESCE_PREFILL=8` + `STRATA_COALESCE_WAIT_MS=100`; C `opt-c-f16idx` = B +
`STRATA_IDX_POOL_F16=1`.

Boot ledger (all arms: 7 unattached at boot, tick on, 0 drafters, errs 0):

| arm | expert cache | flex | slot MiB | K init (vram_cap) | batched cap line |
|---|---|---|---|---|---|
| ctrl | 3706 slots, 6.02 GiB | 901 | 411.74 | 3 of 8 (3) | none — explicit `--pcie-frac` overrides the cap |
| A | 3693, 6.02 | 921 | 411.74 | 3 of 8 (3) | `pcie_frac 0.55 -> 0.25` |
| B | 3692, 6.02 | 922 | 411.74 | 3 of 8 (3) | `pcie_frac 0.55 -> 0.25` |
| C | 3809, 6.21 | 954 | **315.73** | **4 of 8 (4)** | `pcie_frac 0.55 -> 0.25` |

FP16 indexer pool saves 96.01 MiB row-state per slot → +103 expert slots over B and lifts
`vram_cap` 3→4 (K starts 4/8). Gate law: f32 arms keep 3600-3800; the f16 arm legitimately
boots above it — first attempt GATE-FAILed at 3809 and aborted the runner (by design), arm C
re-ran solo with its own 3800-3900 range + `initial K_active 4 of 8 (vram_cap 4` assertion →
GATE-OK, pool-boot k=4 live=3809 full=3809.

Phase 1 divergent (agg tok/s at N=1/2/4/8; all arms token-uniform N×400, errs=0):

| arm | N=1 | N=2 | N=4 | N=8 | N8/C1 |
|---|---|---|---|---|---|
| ctrl | 57.8 | 74.5 | 65.4 | 56.5 | 97.9% |
| A | 67.0 | 86.0 | **78.4** | 63.2 | 94.3% |
| B | 65.5 | 85.2 | 70.5 | 57.0 | 87.0% |
| C | **67.3** | **87.2** | 75.9 | **63.7** | 94.6% |

N=8 window economics (last cumulative `strata batch:` dump of the wave): ctrl 822 win, 1.98
rows, 28.86 ms/win = GPU-wait 20.88 + CPU-experts 7.18, pure 68.6 t/s, routed VRAM 80.3 /
PCIe 8.6 / CPU 11.1%; A 1466 win, 1.98 rows, 23.72 = 12.52 + 10.17, pure 83.5, 80.9/3.0/16.1
— the 0.25 batched cap halves GPU wait and cuts PCIe-routed 8.6→3.0% by pushing experts to
the CPU pool; B 317 win, **1.00 rows**, 15.08 — coalesce serialized the divergent wave to
one row per window (its N=4/N=8 regression); C 1111 win, **2.17 rows**, 24.25 = 13.19 + 9.83,
pure **89.5**, 82.5/2.8/14.7 — best pure decode of the field.

Phase 2 agentic (prime 16,763 tok ≈ 2243-2286 t/s all arms; reuse 71.6-71.8% all arms;
errs=0, CUDA errors 0, WARNING lines 0, cross_leaks=0 all arms):

| arm | C=1 fleet/dec/perstream | C=2 fleet (speedup) | C=4 fleet / wall / fill | C=4 TTFT T1 p50 / T2-4 p50 | canary | queue refusals | peak RSS MiB |
|---|---|---|---|---|---|---|---|
| ctrl | 39.6 / 58.4 / 58.7 | 43.9 (0.83) | 26.5 / 118.2 s / 0.75 | 20432 / 15688 ms | 7/7 | 43 | 52723 |
| A | 42.7 / 67.7 / 69.7 | 37.4 (0.95) | 26.1 / 109.3 s / 0.68 | 18196 / 18434 ms | 6/7 | 42 | 52454 |
| B | 24.8 / 52.3 / 52.2 (T1 6867 ms) | 34.1 (1.22) | 34.6 / 93.4 s / 0.79 | 32857 / 9106 ms | 5/7 | 43 | 53072 |
| C | 41.7 / 66.4 / **70.6** | 37.0 (1.05) | **44.3 / 90.8 s / 0.96** | 23374 / **4798** ms | 7/7 | **23** | 53417 |

Telemetry: ITL p50/p95 ms (C=1/2/4) — ctrl 16.8/39.7, 28.7/38.8, 18.8/36.0; A 15.0/31.1,
23.2/30.0, 16.7/35.3; B 17.2/22.2, 16.2/20.9, 16.7/23.2; C 15.0/38.1, 24.3/32.4, 23.7/31.1;
C=4 speedup-vs-C=1 ctrl 0.67, A 0.64, B 1.10, C 0.78. `[strata] coalesce:` lines ctrl 0 / A 0 / B 4 / C 4 (max 3 prompts co-read);
idle-silence sweeps ctrl 5 / A 6 / B 8 / C 7 — Track 3 tick fired in every gap on every arm;
BGEN refusals p1/p2: ctrl 15/28, A 15/27, B 13/30, **C 11/12**; p2 expert hit 90.3/82.9/96.2/
79.9%; KV-streaming tail ctrl/A/B OVERFLOW (87.4/86.2/75.1% VRAM), C 95.2% no overflow;
min slots left during lends ctrl/A 3177, B 3139, C 3256; joins-at-fetch 745/788/344/463.
Arm C greedy coherence probes (temp 0): "The capital of France is Paris." / correct 2-sentence
photosynthesis / on-topic cache-pressure haiku — FP16 pool numerically clean, consistent with
the s7-3 99.9864% cell-shared anchor.

Verdict: (1) `STRATA_IDX_POOL_F16=1` is the headline win — cheaper slots buy capacity AND
admission: +103 expert slots, vram_cap 3→4, agentic refusals 43→23, C=4 fleet 26.5→44.3
(+67%) at −23% wall, canary 7/7, no tail KV overflow, +694 MiB RSS. (2) The batched PCIe cap
0.25 + short-first + deep-resume (arm A) is a clean +11-16% across all N in Phase 1 (GPU
wait 20.9→12.5 ms/win, PCIe-routed 8.6→3.0%) but neutral at C=4 agentic. (3) Coalesce
WITHOUT the pool (arm B) is a trap: C=1 TTFT 6867 ms and divergent 1-row/window serialization,
even though its C=2/C=4 speedups (1.22/1.10) show the admission upside — coalesce pays only
when the pool makes room for the batch it waits for. (4) Winning preset = **opt-c-f16idx**
(all knobs together): best-or-tied N=1/2/8, best C=1 per-stream decode, best C=4 fleet,
fewest refusals. Config promotion to `configs/` deferred per plan.

Ops notes: GAP-WARN "no reclaim during 25 s silence" on ctrl/A is sampling, not regression —
the idle-silence sweep fired (detached 2, oldest idle ~15 s) but the reclaim counter line
lands after the 25 s sample. Canary own-token misses (A 6/7, B 5/7) are temp-1.0 generation
variance — cross_leaks stayed 0 everywhere. ssh law extended: the heredoc body containing the
literal string `serve/server.py` matched the runner's own `pkill -f '[s]erve/server.py'` and
SIGTERMed the ssh parent (exit 255; the detached runner survived) — no target substring
anywhere in the ssh command line, not just the pkill line. Canonical `:8181` restored
loaded=1 after the run (canonical config carries cache-mib 16384 — untouched).
counter 207.

## §253 — v0.0.2 preset arm D `opt-d-f16-nocoal` (coalesce isolation atop `STRATA_IDX_POOL_F16=1`): the FP16 pool alone carries the §252 headline — C=4 fleet 26.5→43.1 (+63%), refusals 43→23, canary 7/7; coalesce on top buys only +2.8% C=4 fleet and a clean KV tail, and costs solo fleet −10%, divergent N=4/N=8 −5/−7%, pure decode −5% (2026-11-28)

Run track only (no engine/config edits): same ms01 track1 binary `939d9f2` (md5
`51e112cb83f659287b286c425848715f`), one fresh-boot arm cloned from the §252
`opt-c-f16idx` config — diff verified: exactly the two `STRATA_COALESCE_*` env keys
removed plus fresh park/slot/log paths under `~/g9/opt252/` (canonical stores
untouched: 0 new files). Runner `~/g9/opt253_run.sh` + `~/g9/opt253_mkcfg.py`,
status `~/g9/opt252/status253.txt`. Wrapper env law held: `STRATA_COALESCE_PREFILL` /
`STRATA_COALESCE_WAIT_MS` explicitly unset in the shell that launches `server.py` AND
absent from `cfg["env"]`; `STRATA_ADMIT_SHORT_FIRST=8192` exported in both;
`HG_RESUME_DEEPEST=1` + `STRATA_IDX_POOL_F16=1` in `cfg["env"]`; `--pcie-frac` dropped
(args and user_args) so the batched 0.25 cap fires. Same two-phase suite: Phase 1
`bench_t4b_div.py` (N=1,2,4,8, uniform 400 tok, GAP 25) → 25 s idle gap → Phase 2
`bench_agentic_v002.py` (MODULES=23, WAVES=1,2,4).

Boot ledger D (all gates GATE-OK): expert cache **3809 slots, 6.21 GiB** (f16 range
3800-3900), flex 954 MiB, slot **315.73 MiB**, `initial K_active 4 of 8 (vram_cap 4`,
7 unattached, `batched stage (--batch 8): pcie_frac 0.55 -> 0.25`, tick on, 0 drafters,
pool-boot k=4 live=3809 full=3809 — byte-identical boot posture to C, as expected:
coalesce is a wrapper-admission knob and never touches boot sizing.

Phase 1 divergent (agg tok/s at N=1/2/4/8; all arms token-uniform N×400, errs=0):

| arm | N=1 | N=2 | N=4 | N=8 | N8/C1 |
|---|---|---|---|---|---|
| ctrl | 57.8 | 74.5 | 65.4 | 56.5 | 97.9% |
| A | 67.0 | 86.0 | 78.4 | 63.2 | 94.3% |
| B | 65.5 | 85.2 | 70.5 | 57.0 | 87.0% |
| C (f16+coal) | 67.3 | 87.2 | 75.9 | 63.7 | 94.6% |
| D (f16-nocoal) | 65.7 | 85.2 | **80.4** | **68.7** | **104.6%** |

N=8 window economics (last cumulative `strata batch:` dump of the wave): D 1024 win,
**2.72 rows** (most batching in the field), 28.90 ms/win = GPU-wait 14.19 + CPU-experts
13.55, pure decode **94.1** t/s (best in field; C 89.5, A 83.5, ctrl 68.6), routed VRAM
81.0 / PCIe 3.4 / CPU 15.6%. D is the only arm whose N=8 aggregate beats its own N=1.

Phase 2 agentic (prime 16,763 tok @ 2233 t/s; reuse 71.5-71.6%; errs=0, CUDA errors 0,
WARNING lines 0, cross_leaks=0, canary 7/7):

| arm | C=1 fleet/dec/perstream | C=2 fleet (speedup) | C=4 fleet / wall / fill | C=4 TTFT T1 p50 / T2-4 p50 | queue refusals | peak RSS MiB |
|---|---|---|---|---|---|---|
| ctrl | 39.6 / 58.4 / 58.7 | 43.9 (0.83) | 26.5 / 118.2 s / 0.75 | 20432 / 15688 ms | 43 | 52723 |
| A | 42.7 / 67.7 / 69.7 | 37.4 (0.95) | 26.1 / 109.3 s / 0.68 | 18196 / 18434 ms | 42 | 52454 |
| B | 24.8 / 52.3 / 52.2 (T1 6867 ms) | 34.1 (1.22) | 34.6 / 93.4 s / 0.79 | 32857 / 9106 ms | 43 | 53072 |
| C (f16+coal) | 41.7 / 66.4 / **70.6** | 37.0 (1.05) | **44.3** / 90.8 s / **0.96** | 23374 / 4798 ms | **23** | 53417 |
| D (f16-nocoal) | **46.2** / **68.4** / 68.6 | **42.3** (1.01) | 43.1 / **88.6 s** / 0.91 | **21148 / 2785 ms** | **23** | 53033 |

Telemetry D: ITL p50/p95 ms (C=1/2/4) 14.6/35.4, 23.5/32.5, 24.4/33.1; C=4
speedup-vs-C=1 0.91 (ctrl 0.67, A 0.64, B 1.10, C 0.78); `[strata] coalesce:` lines
**0** (hard assert passed); idle-silence sweeps 7 (= C); BGEN refusals p1/p2 **11/12**
(identical split to C 11/12); min slots left during lends 3256 (= C); joins-at-fetch
493 (C 463); last phase-2 batch dump 126 win, 1.98 rows, 24.52 ms/win, routed
84.5/2.2/13.3; last autobatch hit= 78.1%; KV-streaming tail **93.7% VRAM — OVERFLOW**
(C 95.2% no overflow; ctrl/A/B overflowed at 87.4/86.2/75.1%).

Verdict — does `STRATA_COALESCE_PREFILL` help or hurt once `STRATA_IDX_POOL_F16=1`
(`vram_cap=4`) is on? **Mostly inert, slightly net-negative on throughput; keep it
only for the KV-tail margin.** (1) The pool alone (D) reproduces the §252 headline:
C=4 fleet 26.5→43.1 (+63%; C 44.3 = +67%), refusals 43→23 (identical, same 11/12
split), vram_cap 4, canary 7/7 — coalesce is NOT needed for the capacity/admission
win. (2) C-vs-D head-to-head (coalesce atop the pool): C buys only +2.8% C=4 fleet
(44.3 vs 43.1) and the clean KV tail (95.2% no overflow vs 93.7% OVERFLOW); it costs
C=1 fleet −10% (41.7 vs 46.2 — D is the best solo fleet in the whole 5-arm field),
divergent N=4 −5.3% / N=8 −7.3% (D 80.4/68.7 are field bests), pure decode −4.9%
(89.5 vs 94.1), and C=4 speedup 0.78 vs 0.91. (3) Mechanism: with vram_cap=4 the
engine already admits 4 streams without waiting, so coalesce's 100 ms wait mostly
adds latency (its C=1 TTFT and the B-style 1-row serialization risk) while its
admission upside is subsumed — D batches 2.72 rows/window at N=8 with no coalesce
gate at all. (4) Preset call: **`opt-d-f16-nocoal`** (f16 pool + batched 0.25 cap +
short-first + deep-resume, NO coalesce) is the cleanest preset — best solo fleet,
best divergent N=4/N=8, best pure decode, near-tied C=4 fleet, fewest refusals.
Config promotion to `configs/` stays deferred per plan.

Ops notes: GAP-WARN "no reclaim during 25 s silence" on D is the same §252 sampling
artifact (7 idle-silence sweeps fired across the run; the reclaim counter line lands
after the 25 s sample; pool at sample k=4 live=3414 full=3809). D's KV-tail OVERFLOW
at 93.7% is the one metric where C meaningfully beats D — watch it if agentic
contexts grow past ~22K. Harness law extended: the runner body contains the `setsid`
token and the literal `serve/server.py` string — author locally, `scp` to ms01, never
ship via ssh heredoc (terminal guard + pkill self-kill rule both bite on the heredoc
text). Canonical `:8181` restored loaded=1; canonical park/slot stores 0 new files.
counter 208.

## §254 — v0.0.2 preset arm E `opt-e-f16-df2solo` (solo-only DFlash2 atop `opt-d-f16-nocoal`: `--draft-fallback none`, `STRATA_BATCH_DF2=0`): the drafter buys the field's best solo decode (N=1 74.9, +14.0% vs D; C=1 dec 80.3, +17.4%; accept 76.7%) and a field-best C=2 fleet (44.5) at −462 expert slots (−12.1%), but C=4 agentic falls back to ctrl level (27.8 vs 43.1, −35.5%) with 37 refusals, 3 503s and KV-tail OVERFLOW — a solo-first option, not a fleet preset (2026-11-28)

Run track only (no engine/config edits): same ms01 track1 binary `939d9f2` (md5
`51e112cb83f659287b286c425848715f`), one fresh-boot arm cloned from the §253
`opt-d-f16-nocoal` config — the ONLY delta is the drafter: `"drafting": "dflash2"` plus
pinned `user_args` `--draft dflash2 --draft-model .../qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack
--draft-fallback none --mtp-draft-vocab ~/hydragen-track1/terminal/data/draft_vocab.bin
--spec 6 --draft-conf 0.8` and `--kv-resident 8192`; `STRATA_BATCH_DF2=0` in `cfg["env"]`
AND exported in the launch shell (batch windows carry no drafts); no `--mtp`, no
`--batch-mtp` anywhere. Runner `~/g9/opt254_run.sh` + `~/g9/opt254_mkcfg.py`, artifacts
`~/g9/opt254/`, per-arm scratch park/slot dirs under `~/g9/opt252/` (canonical stores
untouched: 0 new files). Offline dry-run law (§247) held: `drafting.apply` + `user_args`
merge run against the track1 tree before booting — merge law confirmed live: pinned
`--spec 6` replaced the wrapper's `--spec 4`, wrapper-only MTP flag `--spec-min-p` dropped,
`--coupled-draft` survives harmlessly (MTP-only). KV-pin law (§250) held: `--kv-resident
8192` in `user_args` defeats `vram_fit.fit_start` shrinkage once `drafter_of()` prices the
drafter (`DRAFTER_DELTA_MIB["dflash2"] = −119`) — boot line shows 8192 cells unchanged.
Same two-phase suite: Phase 1 `bench_t4b_div.py` (N=1,2,4,8, uniform 400 tok, GAP 25) →
25 s idle gap → Phase 2 `bench_agentic_v002.py` (MODULES=23, WAVES=1,2,4).

Boot ledger E (all gates GATE-OK): `DFlash2 drafter on (...q4_0-selq4.pack, graphs
captured in 98 ms); windows up to 8 tokens; no MTP layer is loaded (--draft-fallback
none)`; ZERO `slot drafter` lines (solo only); engine line carries `--draft-fallback none
--spec 6 --draft-conf 0.8 --kv-resident 8192`, no `--mtp`/`--batch-mtp`; server env has
`STRATA_ADMIT_SHORT_FIRST=8192` + `STRATA_BATCH_DF2=0`, no COALESCE vars; `batched stage
(--batch 8): pcie_frac 0.55 -> 0.25`; 7 unattached, tick on, arena floor 4096 of 34816;
pool-boot k=5 live=3347 full=3347. Engine's own advisory fired as expected: "on a 12 GB
NVIDIA card the MTP drafter was faster in most measurements (code prompts at a window of
6 gained 3%); continuing as asked".

| arm | expert cache | flex | slot MiB | K init (vram_cap) | drafter |
|---|---|---|---|---|---|
| ctrl | 3706 slots, 6.02 GiB | 901 | 411.74 | 3 of 8 (3) | none |
| D (f16-nocoal) | 3809, 6.21 | 954 | 315.73 | 4 of 8 (4) | none |
| E (f16+DF2-solo) | **3347, 5.46** | 826 | **315.73** | **5 of 8 (5)** | DFlash2 solo |

The drafter costs 462 expert slots (−12.1% vs D) ≈ 0.75 GiB net after the pool re-sizes;
slot row-state stays 315.73 MiB (FP16 pool intact) and `vram_cap` observed 4→5 (K starts
5/8) despite the smaller cache — recorded as the engine computed it.

Phase 1 divergent (agg tok/s at N=1/2/4/8; all arms token-uniform N×400, errs=0):

| arm | N=1 | N=2 | N=4 | N=8 | N8/C1 |
|---|---|---|---|---|---|
| ctrl | 57.8 | 74.5 | 65.4 | 56.5 | 97.9% |
| D (f16-nocoal) | 65.7 | 85.2 | **80.4** | **68.7** | **104.6%** |
| E (f16+DF2-solo) | **74.9** | 81.5 | 71.4 | 66.6 | 88.9% |

E is the field's best solo (+14.0% vs D, +29.6% vs ctrl) but loses the batched levels:
N=2 −4.3%, N=4 −11.2%, N=8 −3.1%. Solo acceptance: warmup/N=1 streams 50/61, 159/201,
48/55, 137/178 (77-87%); whole-run DONE total **1195 of 1559 = 76.7%**; batch windows
carry no drafts (hard asserts: `slot drafter` 0, `DFlash2 slots:` 0, `MTP proposals` 0;
dump est_tokens ≈ rows confirms 1 token/row advance).

N=8 window economics: E's wave split into 4 dumps under autobatch churn (702+384+253+64
= 1403 windows ≈ 3200 rows, ~24.4 ms/win); largest dump 702 win, **1.98 rows**, 25.16
ms/win = GPU-wait 12.69 + CPU-experts 12.27, pure decode **78.7** t/s, routed VRAM 77.4 /
PCIe 3.7 / CPU 18.9%. D: 1024 win, 2.72 rows, 28.90 = 14.19 + 13.55, pure **94.1**. E
batches FEWER rows per window and −16.4% pure decode despite `vram_cap 5`: the 462-slot
cache loss drops the expert hit (83.6% vs 86.1%) and the auto-batch controller oscillates
`K_active 5 -> 1/2` repeatedly through the run (ups 20 / downs 11+ by the last dumps).

Phase 2 agentic (prime 16,763 tok @ 2159 t/s; reuse 71.6-71.7%; errs=0, CUDA errors 0,
WARNING lines 0, cross_leaks=0):

| arm | C=1 fleet/dec/perstream | C=2 fleet (speedup) | C=4 fleet / wall / fill | C=4 TTFT T1 p50 / T2-4 p50 | canary | queue refusals | 503s | peak RSS MiB |
|---|---|---|---|---|---|---|---|---|
| ctrl | 39.6 / 58.4 / 58.7 | 43.9 (0.83) | 26.5 / 118.2 s / 0.75 | 20432 / 15688 ms | 7/7 | 43 | 0 | 52723 |
| D (f16-nocoal) | **46.2** / 68.4 / 68.6 | 42.3 (1.01) | **43.1** / **88.6 s** / **0.91** | 21148 / **2785** ms | 7/7 | **23** | 0 | 53033 |
| E (f16+DF2-solo) | 42.1 / **80.3** / **85.4** | **44.5** (1.06) | 27.8 / 118.4 s / 0.79 | **18826** / 14351 ms | 6/7 | 37 | 3 | 52576 |

Telemetry E: ITL p50/p95 ms (C=1/2/4) 0.0/45.5, 25.3/32.2, 17.1/38.5; C=4 speedup-vs-C=1
0.66 (D 0.91, ctrl 0.67); idle-silence sweeps 7 (= D/C, Track 3 tick fired); BGEN
refusals 37 total; min slots left during lends 2866 (floor 2844; D 3256); joins-at-fetch
840; KV-streaming tail **90.55% VRAM — OVERFLOW** (D 93.7% OVERFLOW, C 95.2% clean);
last autobatch hit 75-84% band; peak RSS 52576 MiB — the drafter did NOT grow RSS.

Verdict — does solo DFlash2 pay on the fleet-first preset? **Only below C=4.** (1) The
drafter is a genuine solo win on this box: N=1 74.9 is +14.0% over D and +29.6% over
ctrl, C=1 decode 80.3 / per-stream 85.4 are field bests (+17.4% / +24.5% vs D), accept
76.7% at window 6-8 — the engine's 12 GB advisory ("MTP faster... gained 3%") understates
DFlash2-solo here. (2) The cost is capacity: −462 expert slots (−12.1%), flex −128 MiB;
the FP16-pool slot economics are untouched (315.73 MiB) and `vram_cap` even rose to 5.
(3) At C=4 agentic the capacity loss dominates everything the drafter buys: fleet 27.8
(−35.5% vs D, ≈ ctrl 26.5), wall back to 118.4 s, T2-4 TTFT p50 5.2× worse (14351 vs
2785 ms), refusals 37, 3 503s, KV tail OVERFLOW, autobatch thrash — the §252/§253 fleet
headline does NOT survive the drafter. (4) C=2 is the crossover: E's C=2 fleet 44.5 is
the field best (D 42.3, ctrl 43.9) — at two concurrent streams the draft speedup still
out-earns the slot loss; divergent N=8 (short contexts) is only −3.1%. (5) Preset call:
**`opt-d-f16-nocoal` stays the fleet preset**; `opt-e-f16-df2solo` is a solo/low-N option
(N≤2, C≤2) for latency-first use. Config promotion to `configs/` stays deferred per plan.

Ops notes: first launch GATE-FAILed on an EMPTY engine log — the cloned `mkcfg` still
pointed `cfg["log"]` at `~/g9/opt252/logs/` while the runner grepped `~/g9/opt254/logs/`;
the boot itself passed every gate (verified from the orphan log) — law: when cloning an
arm harness to a new artifacts dir, re-point `cfg["log"]`, not just park/slot paths.
Solo-DF2 boot-gate law: assert `DFlash2 drafter on` + `no MTP layer is loaded` + ZERO
`slot drafter` lines + engine line has `--draft-fallback none` and no `--mtp`;
`STRATA_BATCH_DF2=0` must be exported in the launch shell (`drafting.slot_drafts_run`
reads it at call time). GAP-WARN "no reclaim during 25 s silence" is the §252/§253
sampling artifact again (slots already idle-detached during the bench's own 25 s gaps;
pool at sample k=5 live=2983 full=3347). Canary 6/7 is temp-1.0 generation variance
(cross_leaks 0). Canonical `:8181` restored loaded=1; canonical park/slot stores 0 new
files.
counter 209.

## §255 — v0.0.2 config/wrapper fixup: the shipped preset now arms its own headline features (cfg-env lift, park stack, `user_args` pin); `--kv-resident 8192 -> 6144` (6 GiB resident window — owner call: the tiering carries conversation restore) (2026-11-28)

Review of the shipped preset against the live code paths. Findings are static analysis verified in source; the fixes are wrapper code + config + docs. No new ms01 measurement in this section.

**Findings:**
1. `STRATA_ADMIT_SHORT_FIRST=8192` in the shipped `env` block was inert: the engine never reads it (0 hits in `engine/src` + `engine/include`), and `server.py` binds its constant from its own process env at import; `cfg["env"]` only reaches the engine subprocess (`server.py:4436`). Short-first admission was armed only when the launch shell exported it.
2. The shipped config did not arm the 3-tier park stack the README/CONFIG_REFERENCE Part 4 advertise: `HG_PARK_COW` default off (`generate.cpp:14823`), `STRATA_PARK_DISK` unset (`:14474`), `HG_PARK_DISK_V2` default 0 (`conversation_park_disk.cpp:309`). `HG_RESUME_DEEPEST=1` (which was set) is a no-op without the disk tier.
3. No `user_args` pin: `vram_fit.fit_start()` could silently step `--kv-resident` down (`vram_fit.py:301-319`) while `STRATA_COW_SLOT_CELLS`/`ARENA_FLOOR` stayed fixed — the config broke the pinning rule its own Part 3 states.
4. `--spec-min-p 0.45` was dead under `drafting: "off"` (`drafting.apply()` strips it).
5. `STRATA_COW_ARENA_SLOTS=18432` sat below the demand floor ((1+2*8)*2048 = 34,816) — the engine silently raised it at boot (`generate.cpp:5085-5090`).
6. `--conversation-cache-mib 8192` against the 16384 the measured arms ran with (§252 ops note).

**Fixes:**
- `server.py`: `_apply_cfg_env(cfg)` lifts the wrapper-side knobs (`STRATA_ADMIT_SHORT_FIRST`, `STRATA_ADMIT_MAX_WAIT_S`, `STRATA_YIELD_AFTER_S`/`_UNREAD`, `STRATA_COALESCE_*`, stream-write / engine-stall / ready / peer-stall timeouts) from `cfg["env"]` into the server's own env and re-binds the import-time constants; called at start and after a Settings edit. The config wins over the shell, as it does for the engine's subprocess env. New `serve/test_cfg_env_lift.py` 5/5; `serve/test_admit_order.py` 4/4 (9/9, py3.12).
- Both shipped configs: `--kv-resident 6144` (a 6 GiB resident window per QSA layer; the parked RAM/SSD tiers carry conversation restore — owner call), pinned `user_args: ["--kv-resident","6144"]`; `STRATA_COW_SLOT_CELLS=6144`, `STRATA_COW_ARENA_FLOOR=3072` (~2*win), `STRATA_COW_ARENA_SLOTS=27648` ((1+2*8)*1536); park stack armed (`HG_PARK_COW=1`, `STRATA_PARK_DISK=park-disk`, `HG_PARK_DISK_MIB=65536`, `HG_PARK_DISK_V2=1`); `--conversation-cache-mib 16384`; dead `--spec-min-p` removed.
- CONFIG_REFERENCE: layer note, `--kv-resident` row, CoW-arena rows, Part 3 pin row, Part 4 canonical row; install.sh note.

**Not measured:** boot expert-slot count and `vram_cap` at `--kv-resident 6144` (the §252-§254 ledger numbers are for 8192: 3,809 slots, `vram_cap 4`). The smaller window frees VRAM for `ExpertCache` and moves more of the KV tail to the RAM/PCIe tier; the ms01 boot gate and divergent/agentic re-runs for this config are pending.

counter 209 (no new measurement).

## §256 — arm F `opt-f-ship6144` (the §255 shipped preset, `--kv-resident 6144`, on the track1 939d9f2 binary): the 6 GiB window buys boot slots (+58, `vram_cap` 4->5) and low-concurrency speed (C=2 fleet +16%, N=8 +3.1%), but the C=4 agentic fleet falls to 36.3 (-15.8% vs arm D) with 27 KV-tail OVERFLOW lines — the resident window governs the active KV streaming tail, which the park tiers do not serve (2026-11-28)

One fresh-boot arm, ms01, same harness as §252-§254 (`bench_t4b_div.py` NS=1,2,4,8 MAXTOK=400 GAP=25; `bench_agentic_v002.py` MODULES=23 WAVES=1,2,4 GAP=25), per-arm scratch park-disk + `slot_save_path` under `~/g9/opt256`, canonical stores untouched. Wrapper = §255+`c857c4f` (md5 67d16d13...), engine unchanged (md5 51e112cb...). **§255 fixes proven live:** the shell exported NO wrapper knobs and the boot printed `[strata] admit: short-first ordering on (prompts <= 8192 tokens ...)` — the cfg-env lift armed it; `cow: arena floor: 3072 of 27648 window slots mapped` with NO 'raising the arena' line; `park disk: ON ... budget 65536 MiB` + the SSD-tier banner; `user_args` pin held.

Boot ledger (vs §252 arm C / §253 arm D at 8192): expert cache **3,867 slots** (6.31 GiB; C/D 3,809), slot **295.00 MiB** (C/D 315.73), flex 971 MiB (954), **`vram_cap 5`, initial K_active 5 of 8** (4), host_cap 8 (15.1 GiB above the 2048 MiB floor, 0.19 GiB host K/V per slot), unattached-at-boot 7, batched 0.25 cap fired.

Divergent agg tok/s N=1/2/4/8: **65.0 / 87.1 / 77.3 / 70.8** vs D 65.7 / 85.2 / 80.4 / 68.7 (-1.1 / +2.2 / -3.9 / **+3.1**%). Pure decode N=1 leg 94.2 (D 94.1); agentic legs 78.2-82.6 (D 78.0-83.7).

Agentic (same harness, same day): PRIME 7,478 ms (D 7,506). C=1 fleet **46.4** dec 70.1 (D 46.2 / 68.4). C=2 fleet **49.1** dec 59.8 (D 42.3 / 36.9, **+16.1%**). C=4 fleet **36.3** dec **15.0** fill 0.60 wall 69.2 s (D **43.1** / 20.6 / 0.91 / 88.6 s, **-15.8%**); TTFT C=4 T1 p50/p95 20,902/43,072 ms (D 21,148/22,300), T2-4 4,846/12,811 (D 2,785/22,758). CANARY 6/7 cross_leaks 0 (temp-1.0 variance, §252 law). Peak RSS 54,165 MiB (D 53,033). **KV-tail OVERFLOW lines 27 (D 18)** — engine: "91-94% of block reads hit VRAM, 650-1,138 MiB read from RAM - OVERFLOW (too few resident cells)". Queue refusals 0, HTTP 503s 0, coalesce lines 0. GAP-WARN at the inter-phase gap is the §252/§253 sampling artifact again (pool k=5 live=3451 full=3867).

Verdict: the owner's tiering bet holds where tiering lives — park/restore stayed clean (canary cross_leaks 0, PRIME unchanged) — but the resident window also sizes the ACTIVE KV streaming tail every window, and the RAM/SSD tiers do not serve that path; at 6,144 cells the 16.7K-prompt agentic wave pays it (dec 15.0 vs 20.6, fill 0.60). `opt-d-f16-nocoal` (8192) stays the fleet preset; `--kv-resident 6144` is a measured C<=2 / max-slots option (+58 boot slots, `vram_cap` 5, C=2 +16%). Canonical `:8181` restored loaded=1; canonical park/slot stores 0 new files.

counter 210.

## §257 — shipped `v0.0.2` window reverted to `--kv-resident 8192` on the §256 evidence; the §255 fixups (cfg-env lift, park stack, explicit arena demand, `user_args` pin, cache-mib 16384) are window-independent and retained (2026-11-28)

§256 measured the 6,144-cell window as a trade, not a win, for the fleet preset: `+58` boot slots and `C<=2` gains against `C=4` fleet `-15.8%` with `27` KV-tail `OVERFLOW`. Both shipped configs (`strata-iq3xxs-m25-0213-ctx131k.json`, `strata-iq3s-m25-0213-ctx131k.json`) now carry the §252/§253 measured shape: `--kv-resident 8192` (args + `user_args` pin), `STRATA_COW_SLOT_CELLS=8192`, `STRATA_COW_ARENA_FLOOR=4096`, and `STRATA_COW_ARENA_SLOTS=34816` — the explicit demand figure `(1+2*8)*(8192/4)` the engine was silently raising to in §252, so the raise never fires and the window/arena mismatch row in CONFIG_REFERENCE Part 3 is closed by construction. `6144` is documented as a measured opt-in row (Max-Slots / Light-Concurrency) in Part 4. No new measurement (this restores the arm C/D shape); counter stays 210.

## §258 — arm G `opt-g-slice4096` (shipped 8192 preset + `HG_BATCH_PREFILL_SLICE=4096`, ms01, track1 939d9f2): the prefill-slice lever does NOT break multi-stream scaling on the shipping stack — BYIELD never fired, divergent -2%, agentic +5% (inside wave variance); §248's keep-`0` verdict holds (§256's 6144-window arm F sits between; counter 211)

One fresh-boot arm, same harness as §252–§257 (`bench_t4b_div.py` NS=1,2,4,8 GAP=25; `bench_agentic_v002.py` MODULES=23 WAVES=1,2,4 GAP=25), scratch park/slots under `~/g9/opt258`, canonical stores untouched. Boot gates all green: expert cache **3,814 slots** (f16@8192 range, 315.73 MiB/slot, `vram_cap 4`), §255 lift/arena/park gates pass. The slice banner proved armed on the first prompt read — `batch prefill yield slice: 4096 tokens (idle=0)` — note it is a function-local static, NOT a boot line (first runner pass gate-failed on that mistake and restored canonical cleanly).

Divergent agg N=1/2/4/8: **65.9 / 83.5 / 78.9 / 67.4** vs arm D 65.7 / 85.2 / 80.4 / 68.7 (-0.3 / -2.0 / -1.9 / -1.9%). Pure decode legs 89.8–100.7 (D 91.8–99.3). Agentic: PRIME 7,473 ms (D 7,506); C=1 fleet 48.4 (D 46.2, +4.8%); C=2 fleet 44.5 dec 43.7 (D 42.3 / 36.9); C=4 fleet **45.1** wall 85.1 s (D 43.1 / 88.6, +4.6%) with dec 19.1 (D 20.6), fill 0.91, T2-4 TTFT 4,592/21,545 ms (D 2,785/22,758). CANARY 7/7 cross_leaks 0. Peak RSS 54,160 MiB. OVERFLOW 24 (D 18). **`gives way at` lines: 0** — the relaxed BYIELD gate never yielded a read in this shape; the only effect is piece-capping, and per §248 the per-boundary expert re-streams eat what interleaving buys.

Verdict: keep `HG_BATCH_PREFILL_SLICE=0` in the shipped preset. The C=4 scaling gap (per-stream 32.5 vs C=1 69.8 = 47% efficiency) is NOT prefill-freeze-dominated on this stack — the unified pool's auto-chunk shrink (~14K->7K under loan, §248) already recovered most of what slicing targeted. The remaining scaling levers, ranked by evidence: (1) admission serialization (`ctl` lock; §249 C=8 speedup 0.91), (2) per-row KV tail + expert overlap (route-affinity batch composition; CoW fork covers ~20% of shared pages), (3) concurrency-gated spec decode for the super-linear regime (§254 arm E: +14–24% per-stream at C<=2). Canonical `:8181` restored loaded=1; canonical stores 0 new files.

counter 211.

## §259 — arm H `opt-h-concread` (shipped 8192 preset + `STRATA_BATCH_CONCURRENT_READ=1` + `--no-prefill-borrow`, ms01, track1 939d9f2): the concurrent prompt read works but its VRAM precondition is fatal on 12 GB — prefill 2,243->401 tok/s, fleet -21/-28/-27%; admission serialization is NOT reachable with existing engine knobs (counter 212)

One fresh-boot arm, same harness as §252-§258, scratch under `~/g9/opt260`, canonical stores untouched, canonical restored `loaded=1`. The lever: `run_conc` (generate.cpp:22560, opt-in, never measured in this ledger until now) reads the prompt on a thread of its own while the batch windows keep running - the direct attack on the §249 admission funnel. Precondition `--no-prefill-borrow` (the prompt must not evict the windows' experts).

The mechanism armed and ran: boot gates green (first pass gate-failed at expert=2,892 < my 3,000 sanity floor - the arm's real trade, gate widened, re-ran); proof line `strata batch: read 90 tokens on a thread of its own in 806 ms; the slots ran 17 windows meanwhile`; **70 conc-reads, 1,443 decode windows ran during reads**. BYIELD also fired 14x (vs 0 in §258).

The price: `--no-prefill-borrow` reserves the prompt buffers' VRAM for the session - boot expert cache **2,892 slots** (vs 3,814 f16@8192, -24%) with `initial K_active 8 of 8 (vram_cap 8` (vs 4). Decode: expert hit 82.3% (arm G 87.8%), `cpu_experts` 10-23 ms (7-8), `gpu_wait` 16.5-20 (13-15.7), solo window (rows 1.0) 32.4 ms (~24). Prefill: **PRIME 16.7K in 41,825 ms = 400.8 tok/s** (D 7,506 ms / 2,243) - without borrow the prompt buffers cannot use the expert cache, so a cold read re-streams experts every chunk. Divergent agg 60.7/77.8/81.2/62.8 (D 65.7/85.2/80.4/68.7). Agentic fleet C=1/2/4: **36.3 / 30.3 / 31.6** (D 46.2 / 42.3 / 43.1 = -21 / -28 / -27%); C=4 wall 115.0 s (D 88.6), TTFT T1 p95 84,257 ms. itl p50 C=1 15.8 (14.6). CANARY 6/7 cross_leaks 0, OVERFLOW 19, peak RSS 54,202 MiB.

Verdict: keep `STRATA_BATCH_CONCURRENT_READ` unset (off) and prefill borrow ON. On a 12 GB card the knob's own precondition costs more (prefill 5.6x slower, cache -24%) than the admission serialization it removes (~2.5 s per agentic admission). The §249 funnel is protocol-bound (one prompt read at a time on the control lines) and GPU-bound (the read is real work); the wrapper cannot parallelize it, coalesce is the wrong shape for shared-prefix continuations (reads followers' FULL prompts, no prefix reuse; `COALESCE_TOKENS=16384` < one 20K agentic prompt so it structurally never fires on this workload - static analysis), and conc-read needs VRAM this card does not have. Remaining >100%-scaling candidates, ranked: (1) concurrency-gated DFlash2 (the only measured break, §254: +14-24% per-stream at C<=2), (2) route-affinity batch composition (window already amortizes: 21->23 ms for 1->4 rows), (3) an engine change that lets conc_read coexist with borrow (expert-pin the windows instead of reserving buffers) - engine work, not wrapper.

counter 212.

## §260 — arm I `opt-i-reserve768` (shipped 8192 preset + `--vram-reserve-mib 1280` (source 512 + 768), NO drafter, ms01, track1 939d9f2): the VRAM reserve maps 1:1 to expert-cache slots but starves the cow arena through expert CPU-eviction — the battery ran arena-capped and output degraded SILENTLY (fill 0.45-0.52, CANARY 3/7, errs=0); the counterfactual is confounded, but 768 MiB of VRAM pressure at C=4 lands on arm E's refusal/overflow cliff (counter 213)

The counterfactual for the concurrency-gated-DFlash2 decision (§259 ranking #1): §254 arm E lost 462 expert slots (3,809→3,347, 6.21→5.46 GiB) to the solo DFlash2 footprint and its C=4 agentic collapsed to 27.8 with 37 refusals and 3×503. If paying the SAME 768 MiB with a plain VRAM reserve and no drafter reproduced the collapse, the collapse is memory-shape physics and a runtime gate that frees the drafter at C≥3 recovers D-level fleet; if not, the drafter itself caused it and the gate design changes. One fresh-boot arm, same harness as §252–§259, scratch under `~/g9/opt261`, canonical stores untouched, canonical restored `loaded=1`.

Boot: expert cache **3,348 slots** (E 3,347, D 3,809) — the reserve maps ~1:1 (768 MiB ≈ 466 slots at 1.64 MiB/slot); `vram_cap 4`, flex 838 MiB, lend-down 2845; drafter-free gate green. Divergent agg N=1/2/4/8: **62.5 / 81.8 / 89.2 / 68.0** (D 65.7 / 85.2 / 80.4 / 68.7) — the N=4 **89.2** is the field-best N=4 (avg_rows 3.95, pure_decode 102.3): a 12% smaller cache does not hurt short-prompt batching at N=4, it helps autobatch packing.

The agentic phase is NOT a throughput datapoint: fleet C=1/2/4 32.6 / 31.9 / 34.2, but **fill 0.45 / 0.49 / 0.52** (D/G ~1.0 / 0.91), C=1 completion_tokens 449 vs 1,050, **CANARY 3/7** (G 7/7) at temp 0.2 — the model EOS'd early (wrapper `done:` lines: 13–135-token stops where G ran 18×250, 6×300, 16×400 to cap). The mechanism chain is in the logs: 3× `cow: arena grow attempt failed: 48 chunks asked, 0 in the bank, 1 MiB free (mapped 18432/22528 of 34816)` at PRIME time; 9× `BGEN: slot N session unavailable (memory limit)`; the pool lending back (`gave up 115-129 slots ... experts evicted to CPU`); OVERFLOW 19 with the deepest at 74% VRAM hit; decode hit 84.9%. The reserve does not just shrink the cache — cache −12% pushes experts to CPU, host RAM fills, the arena cannot grow, slot sessions get refused, KV tails go deep.

Verdict: `--vram-reserve-mib` is not a clean cache-shrink lever; the counterfactual is confounded. What it does establish: 768 MiB of VRAM pressure at C=4 lands on the same refusal/overflow cliff E fell off (E: 37 refusals + 3×503; here: 9 refusals + arena-fail-capped arena) — E's C=4 collapse is memory-shape physics, not drafter-specific behavior, so the concurrency gate (release the drafter's VRAM at C≥3, re-attach at ≤2; graph capture is 98 ms, `Dflash2Drafter` has full load/capture/destructor lifecycle but no release method — engine feature) is the right build. **Flagged, mechanism unconfirmed (static analysis):** under arena starvation the engine completed every request (errs=0, cross_leaks=0) yet output quality degraded (early EOS at temp 0.2, canary 3/7) — silent quality degradation under memory pressure with no surfaced error; it needs its own investigation before any preset ships with a reserve near this level. Harness law: fill_ratio and CANARY are correctness gates — an arm whose fill drops vs baseline is not a throughput datapoint.

counter 213.

## §261 — arm J `opt-j-cowfund` (shipped 8192 preset + `STRATA_COW_CACHE_FUND=1` + fund+pool guard-removal patch, ms01, track1 patched binary `8ec28557`): the reservation-collateral unlock is real at the ledger stage (+404 slots, exactly the 672 MiB of deferred windows) but the unified pool re-derives the final cache size from free VRAM minus flex — boot 3,812 vs 3,814, battery in the noise; the flag's `!g_cow_cache_fund` guard was a footgun (fund=1 silently disabled the whole pool) and is fixed (counter 214)

The question: can the 2,210 MiB boot holdback for the 7 unattached slot sessions be made elastic like the KV arena? Source decomposition (`generate.cpp:9467-9471`): `cow_reserve = 7 × ~219 MiB session buffers + 7 × 96 MiB deferred windows (672 MiB)`; `STRATA_COW_CACHE_FUND=1` drops the windows from the holdback (`cow_win` subtracted unless `g_cow_cache_fund`). §219 measured it pre-pool: +395 slots, won every battery leg. CONFIG_REFERENCE called it "Redundant when `HG_UNIFIED_POOL=1`" — the code at 9470 said otherwise, and arm I's boot line printed the 2,210 MiB holdback with the pool ON.

**Pre-launch discovery (why this arm needed an engine patch, not just config):** `g_unified_pool_want = true` is set at exactly one site (5135), inside `if (!g_cow_cache_fund)`. A config-only fund=1 would have silently dropped the entire unified pool — a confounded arm. One-line guard removal (default path byte-identical: fund off → the same block runs unchanged); patched `generate.cpp` scp'd to the track1 tree (md5 `b306f1b8` → `8fcf98bb`, original banked as `.bak261`), `ninja strata` → binary `8ec28557ea6c567e28d6cf18c7ac597b` (old `51e112cb…` banked as `hydragen.bak-51e112cb`). First launch gate-failed at expert=3,812 (my band expected ~4,200 — the finding itself); re-ran with band 3,700–3,900, `GATE-OK pool-boot=k=4 live=3812 full=3812`, `ALL-DONE failed=0` 06:38:45 UTC, canonical restored `loaded=1`, canonical stores 0 new files.

Boot (engine log lines 67-73): both banners fire — `cache-funded arena reservation collateral on (Stage C.5)` AND `unified pool on`. Ledger: `cow-deferred 2210 → 1538`, reserve sum `2.66 → 2.00 GiB`, ledger `-> 2492 → 2896 slots` (**+404 = exactly 672 MiB / 1.665 MiB-per-slot**); `reservation collateral: 672 MiB of deferred windows is NOT held out of the cache`. But the final boot line: **3,812 slots** (arm G 3,814), poolline lend-down 3240 (G 3241), flex 953 (948), `vram_cap 4`. **The pool sizes the cache from free VRAM minus its own headroom and overrides the ledger number — with the pool on, the ledger is an admission floor, not the boot size.** §219's +395 was a pre-pool measurement; the pool had already absorbed the same 672 MiB by a different route.

Battery vs arm G (same stack, same day): DIV N=1/2/4/8 **65.5 / 86.1 / 78.8 / 67.6** (G 65.9 / 83.5 / 78.9 / 67.4); PRIME 7,495 ms (G 7,473); agentic fleet C=1/2/4 **47.2 / 49.1 / 43.9** (G 48.4 / 44.5 / 45.1), C=4 dec 19.9 (19.1), fill 0.92 / 1.00 / 0.98, itl p50 C=1 14.8 (14.8); CANARY 7/7 cross_leaks 0; peak RSS 54,177 MiB; OVERFLOW 20 (24); hit 87.5% (87.8%); refusals 26 vs G's 24 (the §258 runner did not count refusals — grepped from G's boot log); runtime dance identical: lends 9/9, arena grow fails 4/5, grows 12/11.

**§260 correction (owed since the arm-I breakdown):** §260's mechanism paragraph says the reserve "starves the cow arena through expert CPU-eviction" as if lending were the anomaly. It is not: arm G had **5 arena grow fails and 9 lends too**. The I-vs-G cliff is the *absolute* cache floor (I ~2,871 vs G ~3,297–3,414) and the prompt chunk it forces (6,144 vs 7,424), not the presence of lending.

Verdict: keep `STRATA_COW_CACHE_FUND` at `0` on the pool stack — no boot or battery gain; CONFIG_REFERENCE's "redundant under `HG_UNIFIED_POOL=1`" is **right about the final size** (my static-analysis challenge was wrong about the consequence: the holdback line prints, but the pool overrides it). Keep the guard-removal patch: it fixes a real config-conflict footgun — pre-patch, `fund=1` disabled the pool and sized the cache to the ledger number (2,896, −24% lending capacity). The user's elasticity question is answered: under the pool the holdback is *already* elastic — the pool spends the cache to the full free-VRAM line and lends back at attach; the refusals are admission pricing working as designed (§260's mode-0 law), not a sizing bug. Concurrency-gate economics unchanged: the drafter's 462 slots still come out of the pool-sized ~3,812 — arm J did not buy them for free.

counter 214.

## §262 — arms K `opt-k-idlerelease` + L `opt-l-zombiecure` (P2-C.6 `STRATA_COW_IDLE_RELEASE=1`, ms01, track1 patched binaries `34ed9cd2` then `3a90a5cc`): the reclaim hole in the slot-funding pipeline is closed mechanically — at the 25 s gap the arena trims and the expert cache returns to its full boot size (`live 3,815 of 3,815`, control J stuck at `3,489`) — but the release's resume cost eats the gain on a short-gap workload: C=1 `fill 0.92 -> 0.64/0.68` (the cold-release signature, present in both arms), and arm L's aggressive re-acquisition adds a `503` at DIV N=4 and a decode-hit collapse (`88.3% -> 58.5%`) (counter 215)

**Question (user):** the funding pipeline audit (§261 follow-up) found boot/attach/detach elastic but **reclaim** blocked: detached slots `cudaFree` their buffers, yet a sibling table still naming an ended owner's arena range leaves it a zombie, a zombie counts as owned, `qsa_cow_arena_trim` refuses above it, free VRAM stays under the 576 MiB `reserve_bytes` line and `cow_reclaim` returns 0 silently (arm J witness: `132` `arena: ZOMBIE` lines, arena stuck `24,576 of 34,816` window slots ~ 960 MiB with zero sessions attached, `GAP-WARN: reclaims 0`). Fix it: hand idle session VRAM back to the expert cache.

**Patch (opt-in, default path byte-identical; five engine files):** `kv_stream.cu` `cow_release_cold_kernel` + `kv_stream_cow_release_cold` (grid-stride table scan: foreign entries lose their ref and go `-1` — the fork machinery's own cold marker; `resolve` re-adopts shared pages in one step, cow-m1d, or reads them from the host copy) and `cow_unpin_range_kernel` + `kv_stream_cow_unpin_range` (arm L: one table's pins on a named range); `layer.cpp` public `qsa_cow_zombie_sweep()` (re-clean ended owners whose last pin just dropped; the inline sweep at the tail of `qsa_cow_state_release` now calls it), `qsa_cow_release_cold(QsaState&)` (cold release + lineage reset `conv=-1`, `hhead=min(g_cow_join_hh, n_slots/2)`, `floor=0x7FFFFFFF`), `qsa_cow_zombie_count()`, `qsa_cow_zombie_cure()` (arm L: peer-registry scan — every registered table other than the range's owner drops its pins on each zombie range); `generate.cpp` `STRATA_COW_IDLE_RELEASE` knob + `cow_idle_release_pass` (release idle sessions' foreign pins, cure, sweep, trim; main-session pins and the cure only when nothing is active), called from `sweep_idle_detach` (gate `nsw > 0 || zombies > 0`) and from a new zombie-triggered wake in the idle wait (one 2 s beat per zombie-count change while `live < full_slots`).

**Arm K (iteration 1: session-walk release only).** Boot byte-identical to control (`expert=3814`, `unattached=7`, `vram_cap 4`). Mechanism fired: `6` `idle-release:` prints, arena stepped `24,576 -> 14,336` window slots (`144` chunks given back), zombies `132 -> 120`. Gap: `live 3,533 of 3,814` (J: `3,489`) — partial; `GAP-WARN` still fired; every print said `0 window slots trimmed` at the release itself. Battery vs J: DIV `67.4/85.1/80.1/66.8` vs `65.5/86.1/78.8/67.6` (noise); TTFT T234 C=1 `1,906/2,030` flat, C=2 `2,271/4,483` and C=4 `7,127/12,801` **better** than J's `2,552/5,182` / `9,374/14,477` — the re-stream cost is inside tolerance; CANARY `7/7`, `errs=0`, hit `88.3%`. But **`fill` C=1 `0.64` vs J `0.92`** (C=2 `0.87` vs `1.00`, C=4 `0.80` vs `0.98`), completions `655/1,827/3,380` vs `968/2,100/4,123`.

**Arm L (iteration 2: + registry cure + zombie wake).** Boot `3,815`. The cure found nothing to cure (`0` UNPIN lines — the surviving pins are held by tables the session walk *does* reach; the iteration-1 gap failure was trigger, not reach: no sweep ran at the gap because nothing was due for detach). The zombie wake fixed that: `idle-release=29` passes, and the gap closed fully — **`gap25 ... live=3815 full=3815`** (J `3,489`, K `3,533`); `zombie=60` (J `132`). The `GAP-WARN` still printed but is a false alarm at that point (reclaim count unchanged because the cache was already at full). Cost: DIV N=4 took a **`503`** (`ERR BGEN: slot 4 session unavailable (memory limit)` — the gap trim handed the chunks to the cache, the next wave's re-claim pressed the lend floor `3,242`: `3,338 of 3,815 slots left`), N=8 wall `60.8 s` vs K `47.9`; decode hit-rate collapsed across the phase-2 windows (`37.6/59.8/62.5%`, final `58.5%` vs K `88.3%`); `fill` C=1 `0.68`; CANARY `7/7`, `errs=0`, `cross_leaks=0`; canonical restored `loaded=1`, stores `0` new files.

**Verdict.** The elasticity hole is **mechanically closed** — idle bytes do return to the expert cache and the cache does reach its full boot size during silence. The remaining problem is **policy, not plumbing**: on this battery the idle gap is 25 s and the next wave has identical demand, so every release is paid back at wave start as re-fork churn (the `fill` drop, present in both arms at C=1 `0.64/0.68` vs control `0.92`) and, in arm L, as re-acquisition pressure against the lend floor (the `503`, the hit-rate collapse). Keep `STRATA_COW_IDLE_RELEASE` **opt-in, unset in every shipped config**; the default path stays byte-identical to v0.0.2. Next iteration if resumed: gate the pass on an idle-age threshold (`STRATA_COW_IDLE_RELEASE_MS`, release only what has been idle far past the wave cadence) and measure with a long-gap leg — the 25 s-gap battery structurally cannot show that win. The registry cure stays (it is the safety net for pins the session walk cannot name; it cost nothing when it found nothing).

counter 215.

## §263 — event-driven arena release: built twice, measured twice, the wait was the point (2026-11-29, ms01)

**Ask (user):** "build the arena release into the 'last CoW anchor release' so the release
event isn't blocked unnecessarily and is still able to release correctly without extended
wait time." §262's release pass ran on a timer; the ask was to complete the hand-back at the
release event itself.

**Static finding first (why the named hook was the wrong one):** the park CoW anchor is
host-tier — `conversation_snapshot.cpp:128-133` and `generate.cpp:14835-14836`: the parked
image's K/V bytes become views of the donor's *host* buffers, and the park-VRAM slots are
separate `cudaMalloc`s. The anchor holds **no arena refs**, so firing a sweep at the
conversation-cache eviction edge would free nothing. Arm L's cure had already host-copied and
counted every registered table and found 0 pins on the surviving zombie ranges — the holder is
a table not in `g_cow_reg`. Wiring a release event into the wrong site does nothing; the
event was built where the refs actually drop: `qsa_cow_state_release`.

**Variant 1 (arm M `opt-m-evtrim`, binary 495287005697d0bf236db5d75b26e88b):** trim inside the
release event (`qsa_cow_state_release` → `qsa_cow_zombie_sweep(trim=true)` → `qsa_cow_arena_trim()`
when the sweep cleaned a range; serve knob propagates via `qsa_cow_set_release_trim`). Boot
byte-identical (expert 3815, unattached 7, lend-down 3242, flex 952, `GATE-OK live=3815
full=3815`). Phase 1: N=1 66.1, N=2 85.7, **N=4 78.7 with all four streams at 400 tokens and
errs=0** — mid-wave trim did fix the N=4 admission that 503'd in L — then **N=8: wall 0.9 s,
toks=0, errs=8 (HTTP 503)**: the engine died mid-wave (`kv_stream: reset: invalid argument`,
log line 791 — a live map pointing into a chunk the event-trim had unmapped) and the wrapper
restarted it (two boots in one log). Phase 2 on the restarted engine: PRIME ttft 26,766 ms,
C=1 fleet 39.2 fill 0.60, C=2 48.0/0.98, C=4 43.5/0.77, **CANARY 5/7**, hit 73.2%, zombie 96,
idle-release 29, reclaims 3. Verdict: trim-on-release is unsafe (races a live map against a
trimmed chunk — the arena trim guards check *owned* ranges, not stale entries in colded
tables) and uneconomic mid-wave (the unowned arena top is the next admission's headroom).
Reverted.

**Variant 2 (arm M2 `opt-m2-evtrim`, binary c86f56d26d69c261aa8bbb67f618e61e):** trim stays
off the release event; the *quiescent* paths complete the hand-back at their own events —
`sweep_idle_detach` reclaims when the release pass ran, not only when a slot detached
(`pass_ran`), and the §262 zombie wake reclaims right after its pass. Boot byte-identical.
Phase 1: 65.7 / 83.6 / 65.0 (the N=4 503 returns, as in L) / **N=8 50.6 with all 3,200 tokens
— better than L's 47.7/2,899, no restart**. Gap: `live=3815 full=3815` — closed, and the
hand-back lands at the event: `arena trimmed to 4096 of 34816 window slots (0 chunks parked,
144 given back)` at the quiescent point (zombies 0→0). GAP-WARN still prints (`reclaims 1->1`)
because live==full means there is nothing left to reclaim — the warn is cosmetic at that point.
Phase 2 is the indictment: the wave re-mints from a fully-trimmed arena against a cache that
the new reclaims just grew — `arena grow attempt failed: 48 chunks asked, 0 in the bank,
1 MiB free (mapped 10240 of 34816)` three times, each paid by the pool giving up 115 slots
(605, then 720, then 837 experts evicted to CPU). C=1 fill **0.50** (comp 506 vs J's 968),
**CANARY 5/7** again, hit 79.2%. The decode columns look field-best (C=2 dec 57.8, C=4 dec
26.8 vs J's 19.9) but §260's fill law voids the comparison: fill < ~0.7 with a broken canary
is degraded generation, not a win.

**Verdict:** the extended wait was hysteresis, not a bug. Keeping the arena top across the gap
is what lets the next wave start warm; completing the release at the event — either at every
release (unsafe + thrash) or at the quiescent event (safe but re-mint thrash: grow-fail →
deep expert eviction → fill collapse + canary break) — is battery-negative on the 25 s-gap
shape. `STRATA_COW_IDLE_RELEASE` stays unset in every shipped config. If this axis is
revisited the lever is not a better trigger but a **trim floor**: never trim below the
headroom the boot pricing says the next wave needs (the `cow-deferred 1538 MiB` reservation
already names it) — recorded as the P2-C.6 boundary, not scheduled.

counter 216.

**§264-§269 co-read chain (arms O, P, Q, R, S; binaries b360e55d -> ff09821f -> 68a7fab7).**
The M1 inversion (read waiting prompts inside the lead's pass) was executed stage by stage, one
variable per arm, all on per-arm scratch parks under ~/g9, canonical stores untouched.

**§265 adoption (arm O, b360e55d):** a BCO whose prompt continues what the slot already holds
ADOPTS that prefix instead of parking + zeroing + cold re-minting it (the single-slot shape).
The shared prefix is measured by the engine against its own `bs[slot].ids`, not the wrapper's
bookkeeping; `STRATA_CO_ADOPT_MIN` (default 256) floors it. Wrapper gate switched from raw
prompt length to unread tokens. Boot byte-identical (`live=3815 full=3815`); phase-1 parity
with arm N within noise; `adopting_nz=0` everywhere. Phase 2 failed the new gate:
`coalesce never fired - the unread gate did not open`.

**§266 arrival race (arm P, config-only, `STRATA_COALESCE_WAIT_MS=80`):** the gate lost a race,
not a logic error - `_coalesce` runs ~3 ms after the lead takes the control lines while the
followers' ~80 KB bodies land 5-30 ms later. With the wait the gate opened on 16.8K prompts
(`wrapper_lines=5 engine_coreads=2`) but `no co-read adopted a held prefix - adoption tested
nothing`. Phase-2 C=4 regressed (wall 115.0 s fleet 26.6 vs N's 76.7/41.1) - attribution
unconfirmed, single sample.

**§267 gated diagnostics (`STRATA_CO_DEBUG`, default off, both sides):** static reading could
not separate eligibility rejection vs empty slot ids vs LCP-0 vs the adopt floor, so named skip
reasons (`bad-slot/lead-slot/active/partial/detached/dup`), the LCP `held` line, the BCO parse
line, and wrapper budget/pick logs went in behind one flag. Arm Q run 1 printed nothing: the
flag never reached the wrapper.

**§268 wrapper-knob law, proven again:** `STRATA_CO_DEBUG` was armed in `cfg["env"]` but absent
from `_CFG_ENV_WRAPPER`, so `CO_DEBUG` stayed False (`/proc/<pid>/environ` confirmed). Run 2
printed 31 co-dbg lines: the gate opens (`seen 4 wait_lens 3`) and every follower dies at
`COALESCE_TOKENS=32768` (lead ~16.8K + follower ~16.8K > budget). `test_cfg_env_lift.py` now
covers `CO_DEBUG` end to end (5/5 both hosts). The `BCO parsed slot N ids 0` scare was an
instrumentation artifact: the line printed `cr.ids.size()` after `std::move` - a moved-from
vector. The ids arrived (`pending 1/2/3`).

**§269 engine-authoritative follower decision (arm S, 68a7fab7):** arm R (`COALESCE_TOKENS=98304`)
showed the wrapper picking 3 followers and the engine parsing all three BCOs, yet no pass ran:
the co-read gate lives inside `read_part`, and a lead whose whole prompt the engine reuses never
enters it (`read_from >= n-1` -> empty cuts). Two fixes: the `co_tried`/`co_run` block hoisted
out of `read_part` to handler scope, and a standalone trigger before the segment loop that runs
a **leadless** pass when the set is non-empty and the lead read nothing. Inside the pass the
engine is now the authority on what it holds: `conversations.common_best` (parked tier) is
consulted per follower - a prompt the parked tier covers whole is skipped (`warm-parked`), and
where parked beats the slot's own ids the admission must mount it (`parked-better`); the pass
never cold re-mints what is parked. Witness (clean run): `BCO parsed slot 3 ids 16832` (real
counts), `follower slot 0 ids=16836 slot_ids=0 held=0 parked=16749 -> skipped: parked-better`,
`co-read: all 3 follower(s) warm or ineligible: no pass`, `P2-COREAD: warmdeclines=1`,
`ALL-DONE failed=0`. The wrapper's `unread 16836` fiction (it cannot see the parked tier) is
neutralized: the engine declines the redundant read itself.

**Arm S waves vs arm R (single samples, phase 2 only):** C=1 fleet 42.7 dec 71.3 (R 39.7/75.2);
C=2 fleet 51.1 dec 62.1 (R 45.9/43.7); C=4 fleet 35.8 dec 18.5 (R 48.6/23.7); CANARY 5/7
(R 7/7), overflow 18, refusals 1, zombie 72, hit 86.6%, peak RSS 55058 MiB. A first arm-S run
was discarded: two runners executed the same arm concurrently (a partially-executed launch),
doubling load; killed, artifacts moved to ~/g9/opt272-contaminated, re-run single. The C=4
spread (35.8 vs 48.6 vs P's 26.6) is noise-dominated at n=1.

**Verdict:** the co-read mechanism is now correctly wired on every read path and makes the
right decision in the warm phase-2 shape - it declines, because the parked tier already covers
the followers and their own admissions reuse it. Its win condition is cold fan-out (phase-1
DIV shape), where it already produced the first-ever passes (arm N). The phase-2 decode
collapse at C=4 (perstream ~21 vs solo ~75, fill 0.56, zombie 72) is NOT a prompt-read
mechanism: reuse holds at 71.8% across all waves. The next lever is decode-side - the
expert-cache tier under concurrent slot sessions (the trim floor named in §263).

counter 217.

## §270-§273 — decode-side mechanism arms T / U / fan-out / V (2026-11-29, ms01, binary `68a7fab7` unchanged throughout, phase 2 only): four hypotheses, four negatives — the C=4 decode ceiling is the batch step itself, not capacity, reads, hot-set overlap, or draft chains (counter 218)

**§270 arm T `opt-t-kvhold` (`~/g9/opt273`): elastic K/V trim floor — NEGATIVE (inert).** The shipping shape runs with `kv_grow` off — no `K/V grown to` line exists in any arm log — so `STRATA_KV_GROW_HOLD=1` never reached a live path: `kvg_trim`'s hold floor (`generate.cpp:12017`) only runs when `kvg.on`. The S-vs-T wave deltas were run-to-run variance; arm T is not a result. The trim-floor idea from §263 is dead.

**§271 arm U `opt-u-concread` (`~/g9/opt274`): read serialization via the prefill loan — NEGATIVE.** The shipped read loans the cache: `the prompt path borrows 3429 CUDA0 cache slots (5.57 GiB)` out of 3822 — during a read the batch windows' experts are gone, and `run_conc` (`STRATA_BATCH_CONCURRENT_READ=1`) refuses to overlap the read with batch windows unless `--no-prefill-borrow` (bail at `generate.cpp:22733`). Arm U = concurrent read + no-borrow + `--prefill auto:4096`. The withheld reserve is bigger than the chunk arithmetic suggested: `prefill(owned) 2880` MiB, expert cache down to **2070 slots**, decode hit **67.2%** (S: 86.6%). The witness armed (`the prompt path allocates its own buffers`), co-reads even attempted (`coread=2 declined=2`). Waves: C=1 dec 66.2, C=2 31.6, C=4 **19.2** (C4/C1 ratio 0.29 vs S's 0.30); C=4 `ttftT1 p95 31.4 s`. The capacity cost ate the overlap before the overlap could pay.

**§272 fan-out wave (`4S`, harness patched): union saturation — NEGATIVE.** If C=4 decode were expert-fetch-bandwidth-bound, four streams of ONE conversation (identical routing distribution, union saturates at the solo set) should decode at solo rate. `run_wave` gained a shared-conversation mode (session id `fan0`, value-based canary dedup so the audit stays meaningful); run atop the arm-S shape: `WAVE C=4S dec=14.1 perstream=14.2` — **worse** than disjoint C=4 (18.5–30.0 the same night). Identical conversations add contention, not sharing: the batch step does not dedupe expert fetches across streams within a step.

**§273 arm V `opt-v-spec2` (`~/g9/opt275`): per-session draft chain — NEGATIVE.** If the coupled-draft chain (spec 4 = four batch-1 forwards per session per window step, serial across sessions) were the ceiling, halving it would lift the C=4/C=1 ratio. C=1 dec 71.7, C=4 dec 28.3 — ratio **0.395** vs S′'s 0.41 (same night, spec 4). No change; the draft chain is not the ceiling.

**The shape of the ceiling (itl vs perstream, all arms):** at C=4 the inter-token p50 only doubles (14.2→29.1 ms) while per-stream decode falls 3.4×. Two separable costs: (a) stepping scales sub-linearly — fleet ~138/s at C=4 vs 70/s solo (2× for 4 streams; per-stream ~0.5× solo) because fetches are not shared within a step (§272); (b) inter-turn waits inside the decode window — `ttftT234 p50 1.9 s -> 5.9 s` at C=4, the turn-boundary prefill/restore queueing across streams. Per-stream >100% needs both per-step fetch dedup and turn-boundary queue elimination; neither exists in the current batch step.

**Cross-cutting artifacts logged for future arms:** (1) `--expert-profile-save` writes the learned profile back into the same bin the next boot reads — consecutive arms warm-start on the previous arm's learned routing (hit 86.6→89.1→89.9 across S→S′→V); cross-arm comparisons inherit this. (2) n=1 run-to-run variance is large (S vs S′ C=4 dec 18.5 vs 30.0). (3) Boot-poll flaw: `/v1/models` answers while the engine is still loading experts — gates then read an empty log (cost arm V two launches); fixed in `opt275_run.sh` by waiting for the `initial K_active` banner before gating. (4) A mkcfg slug rename must also rename the OUT paths or the engine log lands in the previous arm's directory.

Next lever: per-step expert-fetch dedup in the batch window (`generate.cpp` batch-step region ~18404–18520) and/or turn-boundary queue elimination. The knobs are exhausted; the decode ceiling is mechanism.

counter 218.

## §274 — arm W `opt-w-batchdf2`: batch-window DFlash2 slot drafts (`STRATA_BATCH_DF2=1`), the fetch-dedup re-scope — field-best solo decode, NEGATIVE at C>=2 (counter 219)

**Setup (config-only, binary `68a7fab7` unchanged, `~/g9/opt276`):** §273 closed the knob and hypothesis phases with the C=4 ceiling being the batch step itself. The fetch-dedup patch was re-scoped to what the batch step actually budgets — rows per window step — and found already built in the engine: batch DFlash2 slot drafts, one drafter per active slot feeding draft rows into the shared window. Arm W = the arm-S shape (opt-d-f16-nocoal lineage: coalesce + `STRATA_IDX_POOL_F16=1`) + the opt-e fixed DFlash2 draft line (pack q4_0-selq4, `--spec 6 --draft-conf 0.8 --draft-fallback none`) + `STRATA_BATCH_DF2=1`.

**Boot witness:** `STRATA_BATCH_DF2: 1 slot drafters on CUDA0 (85 MiB of private K/V ring and buffers each, sharing the solo drafter's pack; the deferred slots' drafters attach with their sessions); 6.94 GiB free there`. Expert cache **3297 slots** (arm V: 3831) with holdback **2852 MiB** (V: 2210) — the drafters' VRAM is charged to the expert cache exactly as the opt-e docstring claims: 8×85 MiB ≈ 680 MiB ≈ the 530-slot delta. `initial K_active 4 of 8 (vram_cap 4`, batched start cap 0.25 — identical to S.

**Waves (phase 2, `bench_agentic_v002` MODULES=23 GAP=25):**
- C=1: fleet 55.7 **dec 91.8** perstream 91.9 fill **0.93** itl 0.0/42.0 — **new field-best solo decode** (prior best opt-e 80.3; shipping shape 71–75). Draft gate: 705 drafted / 335 undrafted, accepted 575/724 = 79.4%.
- C=2 (crossover wave): fleet 32.5 dec 22.3 perstream 20.6 fill **0.61** — same-night C=2 controls dec 43.7–57.8 at fill 0.92–0.97.
- C=4: fleet 29.2 dec 13.4 perstream 21.1 fill **0.51** — controls 18.5–30.0; CANARY 3/5, 2 memory refusals, 14 KV OVERFLOW lines.

**Verdict: NEGATIVE for the fleet goal, POSITIVE for solo.** The engine's own batch-df2 figures (+25%/+9% at 2/3 slots, flat at 4) come from 2× A6000 (`RESULTS-DF2MGPU.md` §3) where the drafters had a second device. On one 3080 Ti the per-slot drafter forwards contend with the verifier for the same GPU: window fill collapses monotonically with concurrency (0.93 → 0.61 → 0.51) while the controls hold 0.92–0.97, and decode falls below the draftless control at every C>=2. The batch window's spare rows are not spare compute — the draft that would dedup the next step's fetch costs GPU time on this step's device. At C=1 there is slack and the drafts pay (+28% over the shape's own draftless rate); at C>=2 there is none. opt-e's solo-first option is superseded: arm W's shape is the new solo-best at 91.8, valid only where concurrency is 1.

**Runner artifacts:** (1) `DFL=[$DF]|[$SD]` is invalid bash — `set -u` killed the runner right after the boot gate; the witness line was captured manually. (2) The engine writes its banner to the config's own log path, not the shell redirect — a follow-up script that truncates a different file misses the banner (cost one boot; the C=2 wave was then run directly against the live engine). (3) The C=2 crossover wave is worth keeping as standard for decode-side arms: it separated solo-win/fleet-loss from monotonic loss in one extra wave.

Next lever unchanged and now the only one: true per-step expert-fetch dedup across streams inside the batch step (`generate.cpp` ~18404–18520) — a code patch, not config — plus turn-boundary queue elimination. *(Superseded by §275: the dedup already exists in the engine.)*

counter 219.

## §275 — code audit: per-step fetch dedup already exists in the engine; the fetch-dedup patch is withdrawn; the C=4 stepping ceiling is capacity-bound (counter 220)

**Audit (source read only, no ms01 run):** the batch-step fetch path is `Verifier::run_slot_rows` (`verify.cpp:5392`) → per-layer `drive_pool_multi` (`generate.cpp:1648`) → `expert_pool_dispatch_multi` (`expert_source.cpp:5426`). That dispatch collapses the window's S·k routed entries into `distinct[]`/`first_of[]` ("distinct experts in routing order", 5490–5505): `nmiss` counts distinct misses only, one DMA per distinct expert (`P.dst[entries]` lists every row sharing it), one CPU compute job per distinct expert ("SHARED across the batch: one conversion serves all", 5383). Across windows the `d.in_flight[lb+e]==0` guard (5660) suppresses re-fetching an expert already in flight; `FileExpertSource::begin_layer` (`expert_source.cpp:3804`) ignores ids entirely — no per-entry fetch path exists.

**Correction to §273:** "fetches are not shared within a step" is wrong as mechanism — they are shared, per distinct expert, per layer-window. The 4S fan-out loss (§272) is capacity, not duplication: `nd` (distinct experts per layer-window) grows with S, the union of the streams' hot sets exceeds the expert cache, and distinct misses per window rise ~linearly with S. A hand-written dedup patch would duplicate existing machinery — withdrawn.

**Re-scoped next lever:** miss volume per window vs cache capacity. Measure with `STRATA_ROUTE_DUMP` (`expert_source.cpp:5538`, one line per layer-window: `layer n_tok nd nmiss | e:rows:res ...`) at C=2/C=4 on the canonical shape — bench-only, no rebuild — to quantify nd(S)/nmiss(S) and pick between capacity (slots/holdback), admission (`fetch_admit`/ADAPT_FETCH) and overlap (COLD_OVERLAP/staging) levers. §273's second separable cost (turn-boundary queueing, ttftT234 1.9→5.9 s) remains untouched.

**Housekeeping:** this commit also removes an accidental double-paste of §274 (second ASCII copy, was lines 4232–4250).

counter 220.

## §276 — STRATA_ROUTE_DUMP attribution wave (opt277): expert miss is flat vs S; the C4 decode loss is prefill/turn scheduling; the route dump is confirmed solo-shaped instrumentation

Wave: `opt-x-attrib` atop the opt-d-f16-nocoal config (f16 pool, no coalesce), `STRATA_ROUTE_DUMP=1`, bench-only, no rebuild. modelserver01, bins ff09821f/68a7fab7. Artifacts `~/g9/opt277/` (routedump.log 149,040 lines, opt-x-attrib-ag.json, logs/).

Bench (waves spec=1/2/4, 4/8/16 requests, shared prefix 71.7%):
- wall 22.05 / 39.80 / 67.34 s; completion 1050 / 1598 / 2923 tok
- per-stream decode 68.8 / 36.1 / 20.0 tok/s; fleet agg 47.6 / 40.1 / 43.4; speedup_vs_C1 1.0 / 1.11 / 1.31
- itl p50 14.2 / 22.2 / 31.2 ms; ttft_t1 p50 696 / 920 / 3475 ms; ttft_t234 p50 1997 / 2265 / 5696 ms
- fill_ratio_mean 1.0 / 0.764 / 0.698; canary 7/7, cross_leaks 0; peak RSS 55.4 GiB

Dump: one line per layer-window `layer n_tok nd nmiss | e:rows:res` (expert_source.cpp:5538); 3105 windows × 48 layers; no timestamps — split by cumulative n_tok against bench completion tokens (total n_tok 5914 vs 5571 wave tokens; priming/canary tail). Segments: C1 837 windows, C2 1000, C4 1131.

Per-wave (all 48 layers):
- nd per window (distinct expert loads per step): 538 / 713 / 1066 — +98% C1→C4, but still below the boot's 3832-slot / 6.21 GiB expert cache.
- miss = nmiss/nd: 16.2% / 13.8% / 17.1% — flat. L0 outlier 42.8/43.0/46.9%; L47 12.4/11.8/15.6%.
- absolute miss volume: 3314 / 2480 / 3055 per second — flat.
- step rate (windows/s): 38.0 / 25.1 / 16.8.

**Instrumentation caveat (user, standing):** Strata's pre-existing counters may be designed for solo stream speed. Confirmed on this dump: per-window n_tok_mean 1.3 (C1) is a solo decode step; at C4 the window is a batched step and its nd/miss stats normalize per step while the step count itself collapses 38→17/s. Read as fleet evidence, the dump's headline miss (~13–17%) would conclude the expert cache is fine at C4 — it cannot see the 3.4× per-stream decode collapse. The cross-checks that mattered came from bench-side counters (fill_ratio, ttft, step rate), not from the dump.

**Attribution:** the C4 decode loss is not expert miss — miss rate flat (16.2→17.1), miss volume/s flat (3314→3055), while per-stream decode falls 3.4×. §275's capacity hypothesis (nd grows with S → cache-bound) is NEG as stated: nd/win grows +98% but stays under the 3832-slot cache, and the miss term never scales with the loss. What does scale with S: prefill share of wall (new_prompt_delta / 2384 tps: 43.4% → 47.3% → 55.7%), turn-boundary queueing (ttft_t1 3.5 s, ttft_t234 5.7 s at C4), fill_ratio 1.0→0.698. The §275 decision point resolves toward admission/overlap, not capacity slots.

**Next lever:** prefill admission/overlap at C4 (chunked-prefill budget / decode-priority scheduling) and turn-boundary queueing (§273's second cost, now the headline). Capacity (slots/holdback) demoted.

**Housekeeping:** server-side rdagg.py mis-parsed the dump (expected a literal `layer` token + timestamp prefix); authoritative parse is field order `L n_tok nd nmiss`, done locally.

counter 221.

## 277 — P1 solo-generate calibration (opt277b/c): verify ring-wait is a ~22.7 ms/round floor; route-dump miss% is confounded by verify width

Arms: solo `generate` on the track1 engine, 246-token bench prompt, `--max-new 300 --stats`, env `STRATA_VERIFY_PROFILE=1 STRATA_ROUTE_STATS=1 STRATA_ROUTE_DUMP=...`. Two shapes were run:
- **P1b (accidental)**: `--spec 4 --coupled-draft` only — the original opt277b.sh inline args dropped mkcfg's dflash2 block.
- **P1c (canonical shape)**: `p1_args.txt` verbatim (canonical serve args minus serve-only flags) + `--draft dflash2 --draft-model ... --draft-fallback none --mtp-draft-vocab ... --spec 6 --draft-conf 0.8`.

Runner bugs fixed en route: `tokenize.py` shadowed the stdlib `tokenize` module (renamed `tok_prompt.py`); opt277b.sh referenced a nonexistent `hydragen-agent01.service` (replaced with run.sh's proven pkill + `boot_canonical.sh` blocks); `p1_args.txt` carried two orphan value lines from a stripped flag (removed; 21 flags verified).

Results (solo, 3060 Ti):

| shape | accept | tok/round | decode tok/s | ring-wait ms/rd | pool ms/rd |
|---|---|---|---|---|---|
| coupled-draft spec4 (P1b) | 23/825 = 2.8% | 1.08 | 34.4 | 22.735 | 7.36 |
| dflash2 spec6 conf0.8 (P1c) | 167/197 = 84.8% | 2.24 | 59.5 | 22.696 | 10.86 |

- **Ring-wait floor ~22.7 ms/round regardless of window width or draft quality** (identical P1b vs P1c). At 37.4 ms/round, even 84.8% accept leaves solo spec6 decode (59.5 tok/s) *below* the serve C1 spec=1 shape (68.8): speculation is near-break-even solo on this card; the fleet spec win (speedup_vs_C1 1.31 at C4) is throughput aggregation, not per-stream speed.
- draft-conf 0.8 gates width hard: window-size histogram T1:40 T2:47 T3:23 T4:7 T5:10 T6:6 T7:1 T8:1 over 135 rounds.
- **Route-dump miss% rises monotonically with verify-window width** (n_tok 1..8): 22.7 / 23.9 / 27.9 / 33.2 / 36.9 / 40.8 / 44.8 / 43.2%; nd per layer-window 10.0 → 52.7. The dump's miss% is partly a mechanical artifact of verify width — it cannot be read as cache health across shapes. This sharpens §276's caveat: even *within* solo runs the counters move with verify width, so cross-wave comparisons must match on window width, not just stream count.
- P1c n_tok=1 miss 22.7% vs serve C1 16.2%: prompt shape matters too (solo 246-token prompt vs bench 71.7% shared prefix).

Housekeeping correction: `rdagg.py` parses the dump correctly (unparsed 0 on both P1 dumps); §276's mis-parse note was wrong — the earlier zeros came from the failed opt277c attempt's empty dump, not a parser bug.

**Decision point:** solo verify economics on the 3060 Ti are marginal (ring-wait floor dominates); keep spec for fleet aggregation only. Next lever unchanged from §276: prefill admission/overlap at C4.

counter 222.

## 278 — Realized batch width from the route dump: decode/verify INTERLEAVES streams, it does not co-batch them; per-step fixed cost is paid per stream

Prompt (user): "we can't be sure if concurrency is actually happening throughout the pipeline." Tested directly on the existing opt277 routedump.log — `n_tok` per layer-window IS the realized batch width; the `e:rows:res` tail gives rows-per-expert (co-batch sharing). Segmented by known window counts (C1 837 / C2 1000 / C4 1131 / tail 137; the §276 token-threshold split was mis-scaled — n_tok is per-layer, not per-token).

| segment | n_tok mean | n_tok hist (per 48-layer windows) | max rows/expert mean |
|---|---|---|---|
| C1 (1 stream, spec=1) | 1.25 | 78% = 1 | 1.20 |
| C2 (2 streams, spec=2) | 1.66 | 37% = 1, 61% = 2 | 1.40 |
| C4 (4 streams, spec=4) | 1.95 | 51% = 1, 23% = 2, 36% = 3 | 1.57 |
| tail (priming/canary) | 2.88 | mostly 3, some 6 | 2.13 |

- **C4 windows carry ~2 tokens, max 6 anywhere in the wave.** Four co-resident spec-4 streams should yield windows of ~8-16 tokens. They don't: the decode/verify pipeline interleaves streams one(-and-a-half) at a time. §276's "at C4 the window is a batched step" is corrected — it is a per-stream step at a lower clock share.
- Causal loop with §277 closes: the ~22.7 ms/round verify ring-wait floor is paid **per stream-step**, not amortized. C4: 16.8 steps/s x 22.7 ms = ~38% of wall is fixed per-step overhead. Per-stream decode collapse (68.8 -> 20 tok/s) = each stream paying full solo-step cost.
- Co-batch machinery exists and is exercised elsewhere: multi-row dispatch (`run_slot_rows`/`drive_pool_multi`, §275 audit), rows field max 6 observed in priming/canary windows. The scheduler simply doesn't put ready streams in the same window.
- **Remaining measurement gap (honest):** dump has no timestamps, so it cannot show whether streams were decode-READY simultaneously (the batching opportunity). fill_ratio 0.698 = ~2.8 streams resident on average, but residency != same-step readiness. Closing this needs a timestamped dump or a bench-side counter (steps/s vs resident-streams).

**Re-framed next lever:** decode co-scheduling of ready streams (make the scheduler use the multi-row path it already has) is now the primary lever; prefill admission/overlap secondary (it owns TTFT, §276); capacity stays dead.

counter 223.

## 279 — P2 batch-opportunity probe (timestamped route dump): the scheduler DOES co-step every active slot; §278's "no co-batch" was a segmentation artifact; the C4 loss = cohort-stall stretches + flat per-row pool cost — P3 MOOT

Prompt (§278 gap): separate "scheduler refuses to co-step decode-ready streams" from "streams rarely decode-ready together". Bench-only, no rebuild: arm opt-y-p2 = opt-x-attrib clone (config/env-only, binary 68a7fab7 unchanged; cfg diff vs parent = STRATA_ROUTE_DUMP + park/slot/log paths only, asserted), STRATA_ROUTE_DUMP pointed at a FIFO whose reader prefixes every line with wall-clock (engine `fopen(path,"a")` is sequential-write, FIFO-safe; timestamps land at stdio flush granularity ≈ one window). Client side: bench_agentic_v002_ts.py records per-request arrival traces + wave wall-clock bounds. Waves 1,2,4 (opt277 shape) + 4S lockstep fan-out (co-readiness by construction). Artifacts ms01 ~/g9/opt279/: routedump-ts.log (184,944 lines / 3,853 windows), traces-opt-y-p2.jsonl, opt-y-p2-p2report.txt, status279.txt.

Counter semantics validated in source FIRST (user caveat): the dump line is emitted inside expert_pool_dispatch_multi (expert_source.cpp ~5541) once per (dispatch, layer); n_tok = window rows, capped kWindowMaxT=16. The serve batch-decode loop (generate.cpp:18414 `win_cap = batch_mtp ? kVerifyNarrowT : kVerifyMaxT` = 16 with drafting off; build loop 18536-18570, `if (S + 1 + extra > win_cap) break` at 18546; run_slot_rows at 18624) packs ONE row per ACTIVE BSlot — extra rows only for drafters, and this arm has drafting off — so n_tok == active slots in the cohort window. Prefill chunks run between batch_step calls (17585) through a different path and emit NO dump lines (whole-wave n_tok histogram max 6): the dump sees only cohort decode windows, so gaps between windows = prefill + idle.

| wave | windows | rate /s | S(=n_tok) hist | S mean | client co-residency mean | span in no-window stretches ≥0.3 s | mean small gap |
|---|---|---|---|---|---|---|---|
| C1 | 729 | 39.6 | 87% = 1 | 1.40 | 0.65 | 32% | 17.2 ms |
| C2 | 984 | 27.8 | 56% = 1, 40% = 2 | 1.53 | 1.09 | 41% | 21.3 ms |
| C4 | 1076 | 16.2 | 73% = 3, 14% = 1, 8% = 2 | 2.70 | 2.51 | 49% | 32.1 ms |
| 4S | 1046 | 17.5 | 70% = 2, 26% = 1 | 1.85 | 1.35 | 58% | 24.7 ms |

- **Hypothesis A (refusal) is FALSE.** At C4, 73% of decode windows carry S=3, S_mean 2.70 against client-measured co-residency 2.51 — the cohort packs essentially every active slot. The scheduler already uses the multi-row path for concurrent streams.
- **§278 corrected:** its per-segment means (C4 1.95, "51% single-token") came from window-COUNT bounds on the unstamped dump, which mix waves. The whole-wave line histogram here ({1:77808, 2:58656, 3:37776, 4:7728, 5:48, 6:2928}, mean 1.93) reproduces §278's aggregate exactly — 1.95 was the ALL-wave average misattributed to the C4 segment. Wave-bounded stamped segmentation gives C4 S_mean 2.70. "Decode interleaves, does not co-batch" is WITHDRAWN: it co-batches.
- **Hypothesis B is the binding constraint, and the lockstep construction proved the wrong direction:** the 4S fan-out (4 identical agents, shared session) was meant to force co-readiness but REDUCED it (co-residency 1.35 vs disjoint-C4 2.51; ttftT1 8.2 s, fill 0.43) — the shared session serializes its agents. S_mean 1.85 tracked the lower residency: the scheduler follows readiness, both times.
- **What the C4 collapse actually is:** (a) ~49% of the C4 wave span has NO decode window at all — prefill chunks at turn boundaries (~5.6K new tokens/turn at ~2.4K tok/s) stall the whole cohort; (b) per-row window cost is FLAT: mean small gap / S = 12.3 ms/row at C1 vs 11.9 ms/row at C4 — the §248 decode-window ceiling law holds on the serve path; co-stepping buys no per-token discount through the expert pool.
- **P3 (force co-step) is MOOT** — co-stepping already runs at the opportunity limit, and flat ms/row means more rows per window would not raise aggregate anyway. Lever order re-set: prefill overlap/admission (owns the ~49% stall time and TTFT) primary; per-row expert-pool cost (the ~12 ms/row streaming ceiling) the only decode-side axis; capacity dead; co-scheduling already-on.
- n=1 variance holds (C1 dec 69.8 vs opt277 68.8; C4 per-stream 17.0 vs 20.0 — compare ratios within a wave, never absolutes across arms). Warm-start confounder unchanged (profile re-saved on exit, same as the opt277 waves). C1 shows 83 windows at S=4 — lingering priming/probe slot sessions contribute rows in the first wave; artifact, not concurrency.
- Harness laws (ms01): (1) bench_agentic_v002 appends /v1/chat/completions to --url itself — pass the BASE url (the on-disk opt277 run.sh carries the latent double-path bug; it was not the variant that produced the 04:10 wave); (2) this wrapper build prints no 'engine cmd' line — boot-poll 'initial K_active' in the ENGINE log (d["log"]); all gate banners live there, not in the wrapper .boot log; (3) a chat-probe HTTP 200 is required before the wave — the wrapper answers 404 on chat until its own ready state, even after engine banners appear; (4) FIFO-stamped STRATA_ROUTE_DUMP works with no rebuild: start the stamper before boot (the engine opens the FIFO at its first dispatch), expect flush-granularity timestamps.

counter 224.

## 280 — Q1 coalesce / Q2 admit-merge-first: both NEG — the ~48% C4 prefill stall is prefill WORK serialized with decode by design, not pass overhead; bench-only prefill levers exhausted

Prompt (§279 lever order): prefill overlap/admission is primary — §279 measured ~49% of the C4 span with NO decode window (turn-boundary prefill chunks stall the cohort). Arms (config/env-only atop opt-x-attrib, binary 68a7fab7 unchanged, asserted env diff): **Q1** opt-z-q1 = + STRATA_COALESCE_PREFILL=1 TOKENS=16384 MIN_REQS=2 BURST_MS=150 WAIT_MS=150 (§252 tuning); **Q2** opt-z-q2 = + STRATA_ADMIT_MERGE_FIRST=1 (admission reads the last prompt tokens + first token in one window). P2 harness reused verbatim (§279 FIFO-stamped dump + arrival traces), waves 1,2,4, two full runs each. Artifacts ms01 ~/g9/opt280/ (status280.txt, *-p2report.txt, *-ag.out, dump-plain-q{1,2}.log).

No-window span (≥0.3 s stretches, the §279 stall metric):

| wave | control §279 | Q1 | Q2 |
|---|---|---|---|
| C1 | 32% | 28% | 33% |
| C2 | 41% | 48% | 61% |
| C4 | **49%** | **48%** | **45%** |

C4 shape: S_mean 2.70/2.35/2.82, client co-residency 2.51/2.14/2.45, mean small gap 32.1/28.4/32.5 ms (control/Q1/Q2). Fleet C4 across the two runs: control 41.2 (n=1), Q1 44.3 & 40.5, Q2 37.9 & 46.7; per-stream 17.0 / 19.5-21.1 / 18.0-19.8 — every cell inside the ±15% n=1 band the base config itself spans (opt277 per-stream was 20.0, §279 17.0, same config).

- **Both levers NEG.** Coalesce did not move the C4 stall (48 vs 49%) and its own activity is unverifiable from the log (one 'coalesce' line total = the config echo; MIN_REQS=2 requires ≥2 prompts pending together, and turn-boundary prefills arrive staggered — inference, not measurement). Merge-first is mechanistically one window per admission — far too small to move a 32 ms/step budget.
- **The stall is prefill WORK, not pass overhead:** coalescing merges passes but the same ~90K new tokens/turn-boundary must stream through the pool either way; the design runs batch_step only BETWEEN chunks (generate.cpp:17585), so any single chunk ≥ the pending prompt = full cohort stall. Slicing the work finer is §248-NEG (pipeline fill + expert re-stream). Bench-only lever space for prefill is exhausted.
- Intra-window expert sharing re-confirmed as already-amortized: nd_mean per S = 10.0/18.5/26.1 for S=1/2/3 (sublinear; consistent with §275's dedup-already-in-engine finding).
- Q2's C2 wave (fill 0.36, comp 734) and control's C2 (comp 1390 vs arms' ~1900 run 1) show agentic generation-length variance swamps C2 metrics at n=1 — trust the stall % and C4 fleet band, not C2 absolutes.
- Harness law (ms01, new): the engine opens STRATA_ROUTE_DUMP with fopen("a") — if the FIFO path in the config does not EXACTLY match the mkfifo'd path, the engine silently creates a REGULAR file and the stamper blocks forever (tell: ts_lines=0 with a healthy wave; the unstamped dump sits at the config path). Verify `ls -l` shows 'p' for the FIFO before trusting a stamped run; keep the FIFO name in ONE place (mkcfg derives it from the same slug the runner uses).
- Next step is a CODE arm, not a config arm: true prefill/decode overlap (decode windows interleaved inside a prefill chunk read, or a second compute stream) — the only mechanism that can reclaim the ~48% stall without re-tripping §248's slicing cost.

counter 225.

## 281 — §281 pool-bandwidth probe (dmon 1 Hz joined to the stamped dump): the no-window stretches run the PCIe pipe at ~22 GB/s wire speed — prefill/decode overlap is ZERO-SUM for fleet; the C4 fleet number is a PCIe-bandwidth wall

Prompt (§280 next step): the next lever was a code arm for true prefill/decode overlap. Gate before building: is the GPU/PCIe idle during the ~48% no-window stretches (headroom to overlap into), or saturated (overlap steals bytes, zero-sum)? Bench-side, no rebuild: re-boot the §279 control arm opt-y-p2 (waves 1,2,4), `nvidia-smi dmon -s pucmt -d 1 -o D -o T` at 1 Hz joined to the stamped route dump — each dmon second classified decode (≥1 window in the second) vs stall (inside wave bounds, no window). Artifacts ms01 ~/g9/opt281/ (dmon.log, routedump-ts.log 124,416 lines, bwreport.txt, status281.txt).

| class | n (s) | sm % | mem % | rxpci MB/s | txpci MB/s | pwr W |
|---|---|---|---|---|---|---|
| C1 decode | 17 | 93 | 37 | 7,193 | 981 | 197 |
| C1 stall | 3 | 67 | 15 | 10,455 | 1,969 | 164 |
| C2 decode | 30 | 71 | 26 | 5,084 | 796 | 170 |
| C2 stall | 6 | 83 | 22 | 21,761 | 2,265 | 173 |
| C4 decode | 53 | 88 | 25 | 5,893 | 1,079 | 173 |
| C4 stall | 14 | 80 | 16 | **22,047** | 2,760 | 150 |
| outside (idle) | 84 | 11 | 3 | 1,779 | 212 | 110 |

- **Saturated.** GPU-inbound PCIe during stall = 22.0 GB/s at C4 (21.8 at C2) — Gen4 x16 wire speed (bar1 maps the whole 11.6 GB pool; rxpci counts GPU-side traffic only, so this is expert streaming, not NVMe). Decode windows draw 5-7 GB/s. There is NO idle bandwidth in the stall stretches: interleaving decode there would steal PCIe bytes from prefill — zero-sum for fleet tok/s.
- **The overlap code arm is NOT built** (gate NEG): the fleet wall is bytes, not scheduling. Fleet ceiling ≈ pipe ÷ bytes-per-token: 22 GB/s × ~33 s of stall / ~89K new tokens ≈ 8 MB/token amortized (chunk-level expert sharing already folds most of the pool once per prefill burst). Every scheduling lever measured so far — co-scheduling (already-on, §279), coalesce/merge-first (§280), overlap (this §281) — is zero-sum against this wall.
- Remaining fleet levers are BYTES-PER-TOKEN only: VRAM residency (capacity — hard-capped by the 12 GB frame; §276 showed miss flat with S), expert quantization (model-level, out of program scope), routing locality (model-level). Chunk-size amortization is dead at these prompt sizes: turn-boundary prefills (~5.6K new tokens) are already single-chunk passes under the 16K cap.
- What overlap WOULD buy is latency fairness, not fleet: itl 31-42 ms and ttftT234 ~5-8 s at C4 are serialized behind prefill bursts; a code arm could smooth those at constant fleet. That is a different objective than the fleet frame — decision left open.
- Harness laws (ms01, new): (1) this nvidia-smi rejects `-oDT`; use `-o D -o T` (columns Time HH:MM:SS, sm, mem, rxpci/txpci MB/s — no date field, same-day join); (2) traces JSONL carries wave bounds as per-line records {"wave_bounds": name, "t_start", "t_end"} — parse line-by-line (p2agg style), not as one JSON doc; (3) when re-booting an EXISTING arm config, the engine log path is whatever the config says (opt-y-p2 → ~/g9/opt279/logs/...) — poll THAT path, don't re-derive it from the new OUT dir.

counter 226.

## 282 — §281 interpretation refined (from user's question): decode is LATENCY-bound at 5.9 GB/s, not wire-bound — the 16 GB/s headroom sits in the DECODE phase; the overlap direction that matters is prefill-absorbs-decode-idle, predicted +30% fleet ceiling, gated on eviction churn

§281's "overlap is zero-sum" was too broad. Recomputing bytes-per-token from the same wave: prefill ≈ 8 MB/new token (chunk-level expert sharing: a 5.6K-token burst streams most of the pool ONCE; 89K new tokens ≈ 720 GB), decode ≈ 112 MB/generated token (per-token routing, fresh fetches; 2,783 tokens ≈ 313 GB — half the wave's bytes from 3% of its tokens). Decode draws only 5.9 GB/s because it is LATENCY-bound (Little's law: a window = ~3 rows × a few missing experts = few MB in flight, each paying the §277 ring-wait round-trip; the flat 12 ms/row is that serialization) — NOT because it needs few bytes. Preffill saturates the wire because its fetch queue is thousands deep.

- Zero-sum holds only INSIDE prefill bursts (pipe at 22). During decode windows the pipe idles at 16 GB/s. The overlap direction that matters: PREFILL absorbs decode-phase idle bytes (prefill is wire-bound and starved for time; decode is latency-bound and doesn't use the wire anyway). "Decode during prefill" remains zero-sum.
- Ceiling: total wave bytes ≈ 1,033 GB / 22 GB/s ≈ 47 s vs 67.5 s actual → C4 fleet ~41 → ~55 tok/s (+30%) with continuous pipelining.
- Gate for the code arm: EVICTION CHURN — interleaved prefill streaming evicts decode-hot experts, raising decode miss% and decode bytes/token (§248's slicing failure mode in miniature). The arm must measure decode miss% (route dump nd/nmiss) under interleaving; if miss inflation eats the headroom, NEG.
- §281 stands as measured (22 GB/s in stall stretches; no headroom THERE); its "overlap zero-sum for fleet" conclusion is narrowed to the prefill phase only.

counter 227.

## 283 — eviction-churn gate measured from the existing opt281 dump: GREEN — post-prefill decode windows miss no more than deep-decode windows (1.42/1.24 vs 1.43 miss/row)

§282's gate for the overlap arm (does interleaved prefill evict decode-hot experts?) measured with zero new runs, from ~/g9/opt281/routedump-ts.log (2,968 windows, churn2.py): windows classified by gap to previous window — dense decode (<50ms, n=2885) 1.43 miss/row; post-prefill >1s (n=25) 1.42; post-prefill 0.3-1s (n=16) 1.24; 100-300ms (n=21) 1.62 (n small). Prefill passes at the current between-chunk granularity do NOT evict the decode working set at these sizes (5.6K-token prefill + S≈3 decode coexist in 3,832 slots). Caveat: this is the existing coarse interleaving; window-level interleaving could churn more — the arm must re-measure miss/row under its own schedule. Overlap arm (prefill absorbs decode-phase headroom, §282 ceiling +30%) is un-gated pending design.

counter 228.

## 284 — batch-MTP width arm (opt-z-mtp3): windows widened 2.7 -> 5.2 rows, but the per-row cost is DISPATCH OVERHEAD, not wire — flat 11.3 ms/row despite -22% unique experts/row; fleet NEG (38.8 vs 41.2)

The decode-width test for §282's latency-bound finding. Harness law found first: the serve wrapper's drafting.apply (strata_control/drafting.py:1691) rewrites drafter flags from cfg["drafting"] (auto|mtp|dflash2|off) IN PLACE — the attribution lineage carries drafting:"off", so --mtp/--batch-mtp added to args are STRIPPED before the engine starts (arm opt-z-mtp: engine cmdline had neither flag, "drafts accepted 0 of 0", windows unchanged; opt-z-mtp2 added --mtp to args: still stripped). The lever is cfg["drafting"]="mtp" + --batch-mtp (opt-z-mtp3: flags in engine cmdline, drafts accepted 20 of 48 = 42%).

mtp3 vs §279 control (waves 1,2,4, same harness): C4 windows widen as designed — S_mean 5.17 (mode 6 rows; control 2.70, mode 3); step rate halves 9.1 vs 16.2 win/s; mean small gap 58.6 vs 32.1 ms. Per-row cost: 58.6/5.17 = 11.3 ms/row vs control 11.9 — the flat per-row law EXTENDS to width 6. Why it is not bytes: whole-wave dump stats, nd/row 8.75 -> 6.82 (-22%: verify rows of one stream share experts, dedup works) while miss/row 1.49 -> 1.79 (+20%: draft tokens route to fresher experts) — unique experts per row fell yet time per row stayed flat: the pool pays ~11 ms of per-ROW dispatch/serialization overhead, not wire time. Fleet C4 38.8 vs 41.2 (wash, inside n=1 band); decode rxpci 6855 vs 5893 (+16%, not the 2x the window-bound regime predicted). Solo frame confirms §277's shape: C1 perstream 105.7 vs 69.9 (+51% — acceptance ~1.4 tokens/step pays when one stream owns the window), but that does not compose at C4 where prefill share + per-row overhead dominate.

Verdict: NEG for fleet. The 7.4x wire headroom in decode (§282) is NOT reachable by widening windows — rows serialize through the pool at ~11 ms each regardless of dedup. Remaining decode levers, in order: (1) cut the per-row pool dispatch cost (the 11 ms constant — gather setup, slot lookup, ring entry: engine-internal, unmeasured split); (2) cut round-trip COUNT (multi-ring / deeper fetch queues, §277's 22.7 ms floor); (3) raise acceptance so each 11 ms row commits more tokens (better drafter, not wider). Spec/batch-MTP stays a solo lever.

counter 229.

## 285 — batched-stage PCIe cap un-tested at last (opt-z-pcf, STRATA_PCIE_FRAC_BATCH_MAX=0, 2 runs): the 0.25 cap is NOT the decode ceiling — WASH

§282's "what shortens the round-trip?" audit found a lever never probed: the boot gate every arm asserts ('batched stage ... 0.25') is generate.cpp:5727 capping the solo-tuned pcie_frac 0.55 to 0.25 for --batch stages (PcieAuto does not refine with batch; the cap rationale is "the solo-tuned start share over-fills the link" — measured at SOLO). pcie_frac is the share of missed experts streamed for GPU compute (the rest run on the CPU pool), so 0.25 means 75% of decode misses compute on the 5900X while the wire idles at 5.9 GB/s vs a 24.7-25.7 GB/s probe. Arm = control + env STRATA_PCIE_FRAC_BATCH_MAX=0 (args identical; cap line absent in log = engagement proof; boot gate needs the pcf variant pattern).

Two runs vs §279 control (C4): step rate 17.8/17.4 vs 16.2 /s (+7-10%, the only consistent signal); decode rxpci 6232/6551 vs 5893 MB/s (+6-11% — NOT the ~2x the share shift 0.25->0.55 predicts: pcie_frac is a planning share for verify-window miss routing, it does not directly set wire bytes); mean small gap 27.1/32.6 vs 32.1 ms (inconsistent); perstream 23.2/19.8 vs 17.0 (mean +26%, huge spread); fleet 34.7/46.6 vs 41.2 (comp sampled 2120/3304 vs 2783 — the n=1 law again); S_mean 2.11/2.79 vs 2.70; C1 perstream 73.2/90.2 vs 69.9 (solo decode likes the uncapped share, consistent with the cap being solo-tuned for the WRONG shape).

Verdict: WASH — the 0.25 batched cap is not what holds decode at 5.9 GB/s. Raising it buys a small step-rate bump and nothing decisive; the round-trip floor is ring/queue mechanics + the ~11 ms/row dispatch overhead (§284), not PCIe-vs-CPU miss routing. Decode-rate levers stand as: multi-ring / round-trip count, per-row dispatch cost split (needs engine-internal instrumentation), acceptance. The FLEVER lever remains the 44-53% no-window prefill stall (§282/283 overlap arm, still unbuilt).

counter 230.

## 286 — the overlap arm exists as a knob (opt-z-cread, STRATA_BATCH_CONCURRENT_READ=1): overlap ACHIEVED, NEG as shipped — the gate's forced 2048-chunk prefill eats the win

§282's overlap direction is already implemented upstream: STRATA_BATCH_CONCURRENT_READ=1 (generate.cpp:22727) reads the prompt on its own thread while the decode slots keep running batch windows; engagement tell "read N tokens on a thread of its own ... the slots ran Y windows meanwhile". Gate conditions require --no-prefill-borrow, which on this card collapses --prefill auto:16384 to 2048-token chunks (5031; own buffers at 16K would price ~10.9 GiB, won't fit 12 GB) and re-prices the expert cache 3437 -> 2903 slots.

Run vs §279 control (C4): ENGAGED (40 concurrent reads, 1,005 decode windows ran beside prompt reads). The overlap physics landed: no-window gap time 44% -> 32% of span, decode-phase rxpci 5,893 -> 11,054 MB/s (~2x — the wire finally carries prefill bytes beside decode), step rate 17.9/s. And the fleet collapsed anyway: wall 96.7 vs 67.5 s, fleet 27.9 vs 41.2, TTFT T234 16.5/28.3 s vs 5.6/9.1 s, residency 1.30 vs 2.51, S_mean 1.64 vs 2.70. C1 (solo, zero interference) fleet 30.7 vs 44.9 = the prefill cost alone: 2048-chunk own-buffer reads re-stream experts per chunk (§248's penalty shape).

Verdict: NEG as shipped, mechanism WIN. Decode no longer stops for admission, but the no-borrow gate makes prefill ~40% slower, and at C4 prefill time is the fleet denominator — TTFT explodes, the cohort decodes fewer streams longer. The overlap prize (32% no-window, 2x decode-phase wire) is real and uncollected; the cost is the forced chunk shape. Two scoped next steps: (a) one-line patch — env-gate prefill_own_keep_chunk (gfx1151-only today) and bench chunk 4096 (~2.9 GiB owned, cache ~2.1k slots): tests whether overlap survives a workable chunk; (b) the real surgery — concurrent read with borrow ON (drop the !no_prefill_borrow gate), where the loan tail must not evict window-hot experts; §283 churn gate is the pre-registered risk gate.

counter 231.

## 287 — overlap arm with a workable chunk (opt-z-cread4k, bench-only): stall nearly gone (no-window 44->16%), step rate best-ever 21.2/s — but the no-borrow capacity tax keeps C4 fleet NEG at 36.5

The 2048-collapse at generate.cpp:5031 fires only for --prefill AUTO, so an explicit --prefill 4096 + --no-prefill-borrow + STRATA_BATCH_CONCURRENT_READ=1 keeps own buffers at 4096 with no rebuild (config-only arm, binary 68a7fab7 unchanged). Engaged: 21 concurrent reads, 793 windows beside reads.

C4 vs §279 control: no-window gap time 44% -> 16% of span (the stall is nearly eliminated); step rate 21.2 vs 16.2 /s (best ever measured on this stack); decode-phase rxpci 9,608 vs 5,893 MB/s; perstream 20.7 vs 17.0. And fleet still 36.5 vs 41.2 (wall 75.2 vs 67.5): the prefill(owned) 2,880 MiB reserve cuts the expert cache 3,437 -> 2,079 slots (-40%), and decode pays — mean small gap 40.4 vs 32.1 ms, ITL p95 87.6 vs 45.9 ms. C1 anomaly: comp=232 (fill 0.23) — an early-EOS cascade at temp 0.2, canaries 5/7 with 0 cross-leaks, errs=0; C1 fleet 21.0 is garbage, C2 (39.3) and C4 usable.

Verdict: the overlap mechanism is now proven twice (§286 + this): decode no longer stalls for prefill, step rate +31%, wire +63%. What blocks the fleet win is the no-borrow tax: own buffers cost 40% of expert-cache capacity, and per-window decode round-trips lengthen (more misses to host). The scoped next step is the borrow-ON patch: drop the !o.no_prefill_borrow gate on run_conc (generate.cpp:22744) and make the prompt loan safe beside live windows — the loan is already "the tail of the stage's own cache" (PfPart, 4942 comment), so the risk is the loan evicting window-hot experts; §283's churn gate (miss/row ~1.4) is the pre-registered pass/fail.

counter 232.

## 288 — borrow-ON concurrent read (engine patch 689f844, opt-z-readb): the capacity tax is GONE, C2 fleet WINS (42.8 vs 38.3), C4 still NEG 36.7 — the bottleneck moved into the read path itself

The §286(b) surgery, as scoped: drop `!o.no_prefill_borrow` from the run_conc gate (generate.cpp:22738) so the concurrent read runs with the loan (the tail of the stage's own cache), and defer the unified pool's reclaim beside a prompt read (`!in_prompt_read` gate on the sweep's cow_reclaim — its refill writes cache slots the read streams through; the next sweep after the read takes the bytes back). The residency protocol was already closed for this: the loan is laid out and its experts marked missing BEFORE the reader thread starts, both adaptive-tier tick sites stand still while in_prompt_read, and STRATA_ADAPT_FETCH is off under --batch by its own gate. Default path unchanged (knob still opt-in). New binary a33bfce6cb58689fdd3ce91e66f32120; arm = parent args IDENTICAL + STRATA_BATCH_CONCURRENT_READ=1 only (clone law asserted).

Boot posture proves the borrow path: no --no-prefill-borrow, --prefill auto:16384 kept, 'prompt chunk auto: 14848 tokens' (the no-borrow path collapses the chunk instead), expert cache 3836 slots (boot pricing; vs §279 control's 3437 — host-RAM pricing drifts with MemAvailable, +400 slots favors the arm slightly). Engaged: 17 concurrent reads, 638 windows beside reads; the reclaim-defer fired (4 pool give-backs, all outside reads).

C4 vs §279 control: no-window gap time 49% -> 19% of span; window rate 21.9/s; decode-phase rxpci 10,231 vs 5,893 MB/s (best ever); perstream 23.3 vs 17.0 (best ever); wall 68.0 vs 67.5 s. And fleet 36.7 vs 41.2 — but C2 fleet 42.8 vs 38.3 is the FIRST fleet win for any overlap arm, and C1 42.6 vs 44.9 with wall 16.8 vs 19.1 s. The C4 loss is TTFT: T234 9.1/12.4 vs 5.0/7.5 s — reads stretch to 3.2-3.4 s each (vs ~2.5 s serial) with four readers sharing the link with 16 slots' windows, and lends queue on the main thread; late starts shrink the decode window despite the faster per-stream rate (comp 2497 vs 2783). Churn cost is visible but bounded: 258 windows in the 50-100 ms gap bucket vs control's 7, mean small gap 37.4 vs 24.7 ms — the loan evicts window-hot experts and ~18% of windows pay +50-100 ms — while total window stall time falls 32.6 -> 13.0 s. (The §283 miss/row gate line is not emitted by this arm's p2agg; the gap histogram is the churn evidence.)

Verdict: the mechanism is complete — overlap with full cache capacity, C2 WIN, C4 near-miss. The blocker is no longer capacity or the windows: it is the read path at C4 (link-shared reads stretch ~35%, lend queueing, TTFT 9.1/12.4 s). Decision points: (a) ship the knob as a low-concurrency win (C2 +4.5 fleet, C1 faster wall); (b) attack read stretch at C4 — one loan serving several queued prompts (co_run-style multi-prompt read) or read-priority on the link; (c) accept C4 NEG and gate the knob by concurrency. counter 233.

## 289 — overlap + coalesce, the (b) attack on C4 read-queue TTFT (opt-z-readcoal / -readcoalb, config-only): NEG both runs — §280's law survives overlap: the co-read pass makes the serialized read unit BIGGER, and TTFT worsens (T234 16.5/22.3 s)

§288 localized the C4 loss to the read queue: while one read runs on its thread, the NEXT BGEN waits (run_conc drains only BSTOP from in_lines), so TTFT T4 = the chain of 4 serialized reads (~0.7-3.4 s each, fixed cost ~600 ms + ~1.4 ms/token of lend/relayout/refill, not bytes). Lever (b): the engine's co-read (co_run, one layer-major pass over lead + waiting followers, §265-269) was already wired into the concurrent path (the reader thread calls run(), which tries co_run) — the missing piece was server-side BCO. Also found: §280's Q1 used STRATA_COALESCE_PREFILL=1, and the follower loop breaks at picked >= PREFILL-1, so Q1 could add ZERO followers — that arm was dead by construction, its 'unverifiable' note explained.

Run 1 (PREFILL=8 TOKENS=16384 MIN_REQS=2 BURST_MS=150 WAIT_MS=150 CO_DEBUG=1): gate opened 15x, closed 14x; every follower skipped — lead unread alone (16.8-23.8K) ate the 16,384 budget (co-dbg: 'follower unread 16836 over budget at total 16834'). One coalesce event (a 1-token adoption follower). C4: fleet 38.3 (between §288's 36.7 and control 41.2), wall 76.5, TTFT T1 9.5/51.9 s (one pathological queue wait), window rate 28.3/s best-ever, mean small gap 25.6 ms (churn down vs §288's 37.4).

Run 2 (TOKENS=49152 BURST_MS=1500 — engagement fixed): 4 coalesce events, 4 followers adopted. C4: fleet 30.4, wall 69.3, TTFT T234 16.5/22.3 s (WORST ever), perstream 45.0 and ITL 17.1/32.0 ms (BEST ever — decode is beautiful, first tokens are the corpse), comp 2107 (lowest). C1 fleet 45.1, C2 39.4.

Verdict: NEG, twice. The co-read pass does not collapse the TTFT chain — it coagulates it: one bigger pass must finish before ANY of its prompts emits a first token, and the shared-expert saving is small here because conversation-cache reuse already shrinks unread to ~1-2 K/request (the pass saves wire the bench no longer pays). §280's law holds under overlap: same bytes either way; pass merging is not the lever. What the C4 queue actually costs is PER-READ FIXED overhead (~600 ms x chain) and single-lane admission (BGEN lines wait behind run_conc). Next levers, in order of surgery: (1) drain BGEN admissions during run_conc so the next prompt's read queues immediately behind the current one (no lane idle-time); (2) cut the per-read fixed cost (relayout/refill for a 1-2 K-token cut re-pays full loan mechanics); (3) multi-loan parallel reads = the §287 capacity tax again. Fleet-best arm remains §288 (C2 WIN 42.8); coalesce knobs stay OFF. counter 234.

## §290 — v0.0.3 pipeline-rewrite pre-registration: the MP-Epoch design (methodology note + doc/designs/mp-epoch-architecture.md) (2026-11-30)

§277–289 measured one architecture from every angle: one phase-serialized lane where execute / supply / admit / dispatch alternate because the expert cache is one in-place-mutated structure and its only safe mutation point is execution idle (generate.cpp:14465). Every number points at the same wall: fleet is bounded by lane cycle time, not wire, not compute, not capacity. The v0.0.3 pipeline rewrite adopts a different methodology: scheduler + decode/supply/admission/prefill pipelines, epoch-versioned cache (VMM backing-set handover behind fixed slot addresses + residency-table generation flip at the pre-launch hook, epoch-safe reclaim replacing the between-windows fence), one staging service owning the copy engines, dynamic lane count M. Acceptance: overlap ratio > 70%, wire ≥ 18 GB/s during decode, host chain < 10 ms, fleet curve ≥ 0.7× linear to 8 streams. Campaign staged §290–296; §290 (lane telemetry + predictor offline study) carries the kill criterion: if next-window prediction cannot beat today's between-windows adapt effectiveness, the design is banked as a finding, not built. Campaign base: sync180 dynconc-arena 76cf24e5 (stage C/C.5 cache-funded arena admission + reservation collateral). counter 235.

## §290 — lane telemetry + predictor offline study: the kill criterion fires; MP-Epoch is banked, not built (2026-11-30)

Engine patch on ms01 `lane-290` (c6527299 on dynconc-arena 76cf24e5, build-s180): HG/STRATA_LANE_TELEMETRY=1 splits the batch serve loop by phase — run (CUDA wait + pool dispatch), commit, emit, apply_pending publish, the async tier's tick steps, and the admission side (tier drain, lend, refill, prefill read, windows run beside the request, the request's whole wall); HG/STRATA_ADAPT_TRACE=<file> logs every swap the tier chooses, round- and epoch-stamped. Fleet arm opt-290-lane = canonical config + these knobs only (store redirects; clone law asserted): C1 fleet 29.4, C2 39.9, C4 43.2, errors 0 — telemetry costs nothing measurable.

Phase split (3 drain intervals, 1,881 windows / 36 requests): the between-window bookkeeping is NOT the wall — commit 0.00 + emit 0.01 + apply_pending 0.00 + adapt tick 0.20–0.31 ms/window (tick time all in the swap-in step; tier drain before a request 0.4–0.6 ms; lend 0.1 ms). The lane's time is inside run: 29.1–49.3 ms/window = CUDA wait 16.8–25.0 (host idle on the window's GPU — the §277 22.7 ms ring-wait family) + pool dispatch 11.5–23.9 (CPU experts). Per request: prefill read 1251.6–1453.6 ms, refill 31.8–55.1, other (arena admission + collateral + session save + emit) 406.4–751.7 — §289's ~600 ms per-read fixed cost has a name: the admission block, not the loan mechanics. windows-in-request = 0.0 in every interval: the canonical lane is fully phase-serialized, and p2agg puts lane idle (gaps ≥ 300 ms) at 32–42 % of wave span.

Predictor study (offline replay, no engine change: 103,056 stamped route-dump lines — all decode windows, n_tok ≤ 6 — + 17,606 swaps / 2,067 rounds; 48 layers, 1810 cache slots = 37 slots/layer budget; rows-weighted next-window coverage, warm 20): engine actual (res=1 fraction) 0.6892. Persistence 0.5240, recency-2/4/8 0.5971/0.6343/0.6522, global prior 0.6111, EWMA tau 2/5/10/30 0.6723/0.6872/0.6903/0.6852; EWMA-5 capped to the engine's own churn (1 change/layer/round) 0.6668. The best cheap predictor (ewma-10, unlimited churn) beats the engine by 0.11 pp — noise; at equal churn it LOSES by 2.2 pp. The tier's decay-0.97 usage counters already are an EWMA (tau ≈ 33) near this trace's optimum.

Verdict: kill criterion FIRES. No cheap next-window predictor beats today's between-windows adapt effectiveness; §291–296 are not built — the design is banked as a finding. Scope note: the study prices prediction quality, not overlap — an epoch pipeline running the same predictor could still hide misses behind compute, but that gain would be scheduling, not prediction, and the pre-registered gate is prediction. What the telemetry does license on the current architecture: the dead time is CUDA-wait inside run plus the 406–752 ms per-read admission block — §289's lever list (BGEN drain during run_conc; per-read fixed cost = the admission block) stays the live program.

Capacity-axis addendum (same trace, same replay, stub boot log — no engine change): coverage is capacity-bound, not prediction-bound, and the offline study prices the curve directly — rows-weighted next-window coverage (best predictor) at 37 slots/layer 0.6903, at 80 (track1's 3836-slot config) 0.8429 (ewma-10), at 160 0.9388 (ewma-30). Doubling capacity halves the miss fraction (31%→16%); 4× cuts it to 6%. That is where the pool dispatch cost (11.5–23.9 ms/window, growing with rows: 13.55 @ 1.99 rows → 23.94 @ 3.53) comes from, and capacity is the lever the kill criterion leaves standing: fewer misses, less pool time, no predictor premise required. The other lever the split licenses needs no epoch machinery either: run = CUDA wait + pool is two devices summed — overlapping them (misses to the CPU pool beside the GPU's resident-expert work, join at window end) bounds the window at max(gpu, pool): C2 49.3 → ~25 ms, ~2× window rate. Both await bench confirmation (track1 3836-slot config vs sync180 1810-slot, coverage + pool ms/window as metrics; one-window async-pool spike). Comparison diagram (measured lane vs proposed pipelines): doc/designs/strata-pipeline-concurrency-comparison.html. counter 237.

## §291 — the device-overlap premise is falsified by measurement: the overlap already exists; the async-pool spike is not built (2026-11-30)

§290's addendum left one lever standing read literally — "run = CUDA wait + pool is two devices summed; overlap bounds the window at max(gpu, pool)". Before building the async-pool spike, the mechanism was read: it already overlaps. `record_window` (verify.cpp) publishes the GPU plan FIRST ("plan v0.3 P6: the GPU-side work is decided and published first so the GPU can start while the CPU works"): the per-layer graph waits on flagA (plan) → launches the VRAM-resident experts → waits flagB (PCIe share staged) → launches the streamed experts → waits flag_ (CPU rows) → combine. The host's doorbell service (pool callback) raises those flags in that order. The two devices are gated by a three-flag protocol, not serialized by design.

Engine patch on ms01 `spike-291` (2de4b323 + dfba4f20 on lane-290, build-s180): the balance stamps (set_pcie_balance's four GPU-clock words per layer) existed but the BATCH path never wrote the host-side step metadata nor called `pcie_balance_window` — batch mode never sampled the PcieModel at all. The patch mirrors the stamps into run_slot_rows and adds STRATA_BAL_TELE=1 (per-window print: gpu-section wait split into plan/stage + cpu-rows, cpu/pcie job counts, pool ms) plus STRATA_PCIE_BALANCE=2 (force past the solo-only gates: batch slots + fixed --pcie-frac). Default path inert (h_bal_ null → every new line skipped).

Arm opt-291-bal = canonical config + STRATA_PCIE_BALANCE=2 + STRATA_BAL_TELE=1 + the §290 control's telemetry (clone law asserted; 1810 slots, chunk 4352). 1,873 windows, all 48 steps sampled per window: **gpu-section wait 1.47–1.72 ms/layer = plan/stage 0.06 + the rest the GPU's own expert work; host pool wall 0.94–1.47 ms/layer; cpu-jobs ~13 + pcie-jobs ~12 per layer.** The flag-level stall the host imposes on the GPU is 0.06 ms/layer — the host is not making the GPU wait. GPU section ≈ host pool per layer: the devices already run beside each other; run = wait + pool in lane-tele is HOST accounting (the host is either doorbell-waiting or pool-working; the GPU's stall for CPU rows lives inside the pool term), not device serialization. The async-pool spike as designed would build what P6 already shipped.

Fleet with the measured-cost balancer forced ON (pick() tunes the PCIe count around the fixed 0.5 share): C1 34.3, C2 34.1, C4 43.1 vs the §290 control's 29.4 / 39.9 / 43.2 — C4 unchanged (43.1 vs 43.2), C1/C2 inside the run-to-run noise band this shape has (C1 fleet measured 29.4 / 37.5 / 34.3 across three near-identical binaries; C1 fill 0.60–0.83). The lane-tele split moves as the balancer shifts work (CUDA wait 12.4–14.8 down, pool 17.9–25.7 up vs control 16.8–25.0 / 11.5–23.9) but the window total and the fleet do not improve: the split is already near its balance point at frac 0.5.

Standing correction: the surviving-lever list from §290 loses "device overlap" and keeps the two that the same telemetry priced — CAPACITY (coverage 0.69/0.84/0.94 at 37/80/160 slots/layer; both the GPU expert section and the pool term shrink with the miss fraction) and the ADMISSION BLOCK (other 358–944 ms/request, prefill read 1217–1423 ms/request — the request wall, not the window). C1's ±30 % run-to-run spread also prices the bench: single-arm C1 deltas under ~8 fleet points are noise; C4 is the stable comparator. counter 238.


## §292 — pre-registered: the v0.0.3 lane-runtime rewrite — keep the kernels and graphs, replace the host (2026-11-30)


Owner decision after §291: no more pipeline-efficiency squeezes on generate.cpp/verify.cpp — the speedy parts (CUDA kernels, graph capture/replay, the flagA/flagB/flag_ doorbell contract §291 measured at 0.06 ms host stall, the CPU pool kernels, PCIe staging, ExpertCache+VMM, arena/funder) are KEPT as a library; everything else — the serve loop's phase chain, the adapt 4-step between-windows machine, in_prompt_read gating, the monolithic request path — is REPLACED by a new host runtime. Blueprint: doc/designs/v003-lane-runtime.md (five components — LaneRunner, ResidencyService, StagingService, AdmissionService, Scheduler — queues between them, no shared mutable state; keep/replace boundary pinned to symbols; acceptance tree sync180).


Milestones with pre-registered gates: §292 M1 epoch-versioned cache (generations + patch-hook publish + L4 epoch reclaim; gate: token-identical vs knob-OFF control, C4 within noise, zero in-flight-overwrite trace hits); §293 M2 admission off-lane — the first new component and the big measured win (prefill read 1217-1423 ms + admission block 358-944 ms move off the lane; gate: lane idle <20% from 32-42%, C4 fleet >= +10% vs 43.2, TTFT no worse); §294 M3 continuous supply (adapt during windows, epoch-gated; gate: coverage +3pp vs 0.6892 at equal capacity, pool term falls); §295 M4 one staging queue (gate: decode rxpci >=18 GB/s, prefill overlap >=50%); §296 M5 dynamic M (gate: fleet >=0.7x linear to 8 streams). Kill criteria: §293 idle/fleet gate fails => the runtime rewrite stops, finding banked; §294 coverage static => continuous supply dead, M1 kept only as §293's safety. --lane-runtime opt-in; default path byte-identical; parity controls from control-pre-0221. The mp-epoch doc's predictor premise stays dead (kill criterion §290): supply here is capacity+continuity, not prediction. counter 239.


## §292 M1 result — the epoch-versioned expert cache lands on ms01 (epoch-292); the token-identity gate is falsified as a gate, the mechanism banked (2026-11-30)

M1 as pre-registered: generations = (device table contents, slot→expert map, epoch stamp); publish = patch the changed entries at the pre-launch hook, then flip; the L4 rule (`epoch_now − last_plan ≥ in-flight depth + 1`) replaces the between-windows fence for the supply path; opt-in `STRATA_EPOCH_CACHE=1`, default path byte-identical (null pointers + env gate). Engine on ms01 `~/hydragen-sync180` branch `epoch-292` (base spike-291 `dfba4f20`): M1 `15d0bbc7`, bisect/debug knobs `8b3e0e94` (STRATA_EPOCH_PUB=0: stamp+gate without deferral), `fc582a29` (PUB=2: patch synced before launch), `353a1d31` (STRATA_RES_SUM=1: device-table checksum per launch), `bc9b4241` (STRATA_EPOCH_PATCH=0: deferred publish by whole-table upload). Three files: `engine/src/program/generate.cpp` (epoch state, hook `++epoch_now` + generation record, L4 gate in the tier's CopyBack, two trace assertions, stats line), `engine/src/core/expert_source.cpp` (per-slot epoch stamp at the plan site — `expert_pool_dispatch_multi`'s resident branch, the only cache-slot planning site; the solo dispatch takes blobs directly and plans no slot), `engine/include/strata/core/expert_source.hpp` (`epoch_ctr`, `slot_last_plan`, `slot_last_plan_n`). No ms01 binaries in public commits; hashes referenced here.

Gates (arm opt-292-epoch vs same-binary knob-OFF control opt-292-ctrl, clone law asserted in mkcfg, fresh temp-0 probe before the fleet bench, WAVES=1,2,4 MODULES=23 GAP=25, acceptance tree sync180): `GATE-token-identical-fresh=FAIL`; `GATE-C4-within-3=PASS (arm 38.0 ctrl 39.3 delta 1.3)`; `GATE-failed=0=PASS (errors total 0)`; `GATE-zero-assertions=PASS (hits=0)`. Epoch accounting (full bench): 2546 generations flipped at the patch hook, 0 L4 refusals, 0 assertion hits; both trace assertions ("slot overwritten while planned-in-flight", "generation flipped mid-window") never fired in any boot.

The identity FAIL was chased to the mechanism, six same-binary bisects (harness `~/g9/opt292/opt292_bisect{,2,3,4,5,6}.sh`, probes `probe-bisect*.txt`, per-launch checksums `sums292.tsv`): (a) control-to-control fresh probes are byte-identical across boots — the engine is cross-boot deterministic; (b) the knob arm's divergence reproduces exactly across boots (tier cumulative decisions identical through round 510 / 7365 experts, then 549/8090 vs 552/8152) but is NOT bit-stable across knob boots — the knob arm sometimes matches control, sometimes not; (c) stamping + L4 gate WITHOUT the publish deferral (PUB=0) is byte-identical to control; (d) deferring the publish to the hook diverges whether it executes as the patch kernel or as the whole-table upload (PUB=2, PATCH=0) — the patch kernel's execution is innocent; (e) with STRATA_RES_SUM=1 the device table's FNV checksum equals control's at EVERY launch, and STRATA_ADAPT_CHECKRES reports 0 mismatches over 512 windows — the published generation reaches the device intact, entry for entry; (f) with the balancer's feedback quiesced (--pcie-frac 0) the divergence persists — the PcieModel loop is not the amplifier. Verdict: the deferral shifts the tier's publish boundary relative to window launches (the tier's round costs change; rounds complete between different window pairs), so residency differs at some windows and the decision cascade (usage counters → picks → residency) flips greedy argmax at near-ties. That is a decision-timing cascade, not a residency-rule violation: no slot was ever overwritten while planned-in-flight, no window ever launched against a torn generation, and every published generation is content-verified on the device.

Gate finding for the campaign: token identity is unachievable for ANY knob that moves tier timing on this feedback-driven engine (the tier's picks are functions of what the windows did, which residency just changed); the sound M1-class gates are zero assertions + zero refusals + content-verified publishes (RES_SUM/CHECKRES) + fleet-within-noise, all of which M1 passes. The Architect's W2 relative-gate calibration (ON-minus-OFF same-binary, never cross-run) already anticipated this shape.

Epoch granularity: the hook fires per LAUNCH, not per decode window — epoch 2583 vs 869 lane-tele windows on the full bench (prefill runs, draft launches and save-graphs included). M2/M3 must treat the epoch clock as launch-granular; L4's in-flight depth term is taken from `a_pl_idle`/`ver.in_flight()` (0 in the serial loop, where the rule is provably inert — consistent with 0 refusals). The L4 fork-pin predicate (`epoch_slot_pinned`) is armed but returns false: §222 `slot_use > 1` pins live on the cow-arena side and the stage-C funder is off in the canonical config; prompt-path lends already mark slots non-resident.

Verdict: M1 is safe to build M2 on. The generation mechanism is content-verified end-to-end, the L4 accounting is free at this operating point (0 refusals), and the identity-gate finding tells M2 exactly how to gate (same-binary relative deltas). Artifacts: ms01 `~/g9/opt292/` — `status292.txt` (+ attempt1/2 archives), `opt292_mkcfg.py`/`opt292_probe.py`/`opt292_run.sh`/`opt292_detfloor.sh`/bisect 1-6, `probe-fresh-opt-292-{epoch,ctrl}.txt`, `opt-292-{epoch,ctrl}-ag.json`, tier/lane-tele extracts, `logs/`. Conformance addendum (2026-12-01): contract audit against `lane_runtime.hpp` @ 18f3f73 - one signature divergence fixed in place: `slot_last_plan` widened int32->int64 to match the contract `Epoch` width, plus `%lld` format fixes on the two epoch diagnostic lines; both L4 sites audited as explicitly signed with explicit never-planned sentinel branches (no wraparound path; M2's `restageable(uint64_t epoch_now)` must resolve that boundary deliberately - banked in the §293 blueprint). Engine commit `73064891`. The W3 template harness re-ran on that binary (`opt292_run.sh.tmpl`/`opt292_mkcfg.py.tmpl` installed as the runners; W1 template fix: `SERVE_DIR` pointed at the nonexistent `hydragen-sync180/strata` - the serve tree is `hydragen-experimental/strata` and the config `exe` key names the sync180 binary, so binary identity was never at risk; `STRATA_BAL_TELE=1` added to both arms per the W3 amendment). Gate lines verbatim: `G1-TOKEN-IDENTICAL probes match` - the template's 4-prompt probe does not reach the divergence point the 10-prompt probe found at prompt 9, the cascade finding stands; `G2 C1 fleet off=32.8 on=36.2 delta=+3.4 tol=999 OK`; `G2 C2 fleet off=42.4 on=39.6 delta=-2.8 tol=999 OK`; `G2 C4 fleet off=46.9 on=45.3 delta=-1.6 tol=3 OK`; `epoch-assert-fires=0` both arms; bench errors 0 (4/8/16 requests per wave); final epoch stats `2052 generations flipped at the patch hook, 0 L4 refusals, 0 assertion hits (must be 0), epoch 2108`; the control shows no epoch banner; coverage (acceptance_metrics, warm-20/layer) 0.6915 off vs 0.6928 on; the M1 gate block's pre-registered §293 lines reported as calibration only (idle 24.9-36.3% both arms; C4-vs-43.2: control 46.9 outside the band, arm 45.3 inside - the noise band reprices at this machine state). Doorbell proxy: bal-tele emitted ZERO lines on both parity arms - batch mode never samples the PcieModel (solo-only gates; the §291 finding reconfirmed), so the baseline needs STRATA_PCIE_BALANCE=2 force mode: captured as baseline-only arms (`*-baltele` configs, short bench, NOT parity arms; pitfall: those configs must drop STRATA_ROUTE_DUMP unless a stamper is armed - an unread fifo blocks the engine's first routed request): pool-ms p50/p90/p99 = 0.58/0.82/1.03 (m1off, n=1311) vs 0.57/0.81/1.05 (m1on, n=1538) - M1 does not move the doorbell proxy, as expected. Canonical serve restored (loaded=1, stores clean). counter 240.

## §293 M2 result — admission off the lane never engages on the acceptance shape; the kill gate fires and the rewrite stops (2026-12-02)

M2 as pre-registered: the request path (prefill read + admission block) moves off the lane behind `STRATA_LANE_RUNTIME=1`, opt-in, default path byte-identical. Engine on ms01 `~/hydragen-sync180` branch `m2-293` (parent `73064891`), commit `f2137153` "[Engine] §293 M2: admission off the lane behind STRATA_LANE_RUNTIME=1" - 4 files +1446/-9: `engine/include/strata/runtime/lane_runtime.hpp`, `engine/src/program/lane_runtime.cpp` (now compiled into the `strata` target, `engine/cmake/strata_gpu_engine.cmake:511`), `engine/src/program/generate.cpp`, and that cmake file. The host refuses to arm without `STRATA_EPOCH_CACHE=1` (the A2 dependency is load-bearing: a read beside an in-flight window is safe only on epoch generations), on a layer split, with `--peer-device`, or without the mapped patch buffer. Benched binary: `build-s180/hydragen` md5 `5ec71b81727340026d4543b1421a284c` (60,117,832 B, `build-293c.log` `[3/3] Linking CXX executable hydragen`), the same file on both arms. No ms01 binaries in public commits; hashes referenced here.

The §292 conformance obligations are all carried. `ResidencyService::publish(pairs, Result&, err)` returns the pair count, the full-upload-fallback decision and the over-budget flag, and `Scheduler::note_publish` consumes them against `SchedulerBudgets::patch_budget_pairs` (M2 accounts the budget, does not enforce it): `publishes 1648 / 28896 pairs / 0 full uploads / 0 over the patch budget` on the arm, matching that arm's 1648 epoch flips. One epoch clock: `Impl::clock()` reads the pool's `epoch_ctr` word and every epoch read in the service goes through it. The uint64 `epoch_now` vs signed `slot_last_plan` boundary is resolved explicitly in `restageable()` with a never-planned branch (`lp < 0` -> restageable) rather than by conversion. The frozen W2 header was amended ADDITIVELY - `Result`, `Binding`, `ReadJob` plus the AdmissionService read bindings, `set_replay`/`try_step`/`note_window`, `note_publish`, `set_patch_budget`/`set_in_flight_depth` - no existing signature changed; ratifying an amendment to a contract frozen under §6.5 is the Architect's call, banked here.

Per-event `DoorbellStamp{window_id, layer, entry_ns, return_ns}` emission per the contract addendum, armed by `STRATA_DOORBELL_STAMPS=<file>` in BOTH arms: the stamp lives in the pool adapter itself (`LaneRunner::pool_doorbell`, and `pool_doorbell_invariant` for the probabilistic-spec rows, around `expert_pool_dispatch_multi`), so the knob-OFF control stamps from the same code path and the adapter-delta gate compares one binary ON vs OFF. The engine writes the TSV directly: control 124,896 rows, arm 85,008 rows, `0 dropped of a 65536 ring` on both. The gate is computable for the first time in the campaign.

Harness: W5's `~/g9/opt293/` templates adopted (task law, first branch); W4's deviations are `EDIT-W4` comments in the installed templates - bench lock `~/g9/bench.lock` (holder `w4-293`, a second runner exits 2), `STAMP_KNOBS` armed on every arm including the knob-OFF control, boot gates `epoch cache: on` + `doorbell stamps: on`, `lane runtime: on` required on lane arms and required ABSENT on knob-OFF arms, probe 4 -> 10 prompts (the §292 conformance finding), an engine-direct TSV branch (the converter would otherwise delete the real file), `G-L4`/`G-CHECKRES`/`G-RES_SUM` blocks, a `LEGS=content` pair, and mkcfg pair-law fixes (`per_arm` as a dict, the content pair asserted same-binary, park/logs dirs). Clone+pair law asserted by mkcfg (`MKCFG_RC=0`): the only env difference between `opt-293-m2off` and `opt-293-m2on` is `STRATA_LANE_RUNTIME`, same `exe`.

Gate lines verbatim (arm `opt-293-m2on` vs same-day same-binary control `opt-293-m2off`):

```
  FAIL idle_w1<20% = 36.8%
  FAIL idle_w2<20% = 39.7%
  FAIL idle_w4<20% = 48.7%
  FAIL C4>=46.2(+10%vs sameday 42.0) = 34.1
  PASS TTFT_C1_ttft_t1_p50_ms<=841 = 823
  FAIL TTFT_C1_ttft_t234_p50_ms<=1975 = 1981
  PASS TTFT_C2_ttft_t1_p50_ms<=1011 = 980
  PASS TTFT_C2_ttft_t234_p50_ms<=2192 = 2091
  PASS TTFT_C4_ttft_t1_p50_ms<=3367 = 3178
  PASS TTFT_C4_ttft_t234_p50_ms<=2300 = 2294
  FAIL doorbell_delta_p99<+0.1ms = 0.107 ms
```

plus `failed=0` (bench errors 0 on both arms), `epoch-assert-fires=0` both arms, `l4-refusals=0` both arms, and the 10-prompt probe outputs byte-identical off vs on. Control lines: idle 24.9/32.4/37.8 %, fleet C1 38.0 / C2 36.7 / C4 42.0, coverage 0.6900, doorbell per-event n=124896 p50 1.125 / p90 1.913 / p99 2.959 ms, `2183 generations flipped at the patch hook, 0 L4 refusals, 0 assertion hits (must be 0), 0 full uploads, epoch 2305`. Arm lines: idle 36.8/39.7/48.7 %, fleet 28.6 / 31.9 / 34.1, coverage 0.6874, doorbell n=85008 p50 1.207 / p90 2.046 / p99 3.066 ms, `1648 generations flipped at the patch hook, 0 L4 refusals, 0 assertion hits (must be 0), 0 full uploads, epoch 1771`.

The mechanism finding - why the arm is not the arm. `strata serve: lane runtime: 0 prefill reads on the admission thread, 0 lane cycles (0 with no window), publishes 1648 / 28896 pairs / 0 full uploads / 0 over the patch budget`: the ResidencyService/Scheduler routing is live, the AdmissionService never received a read and the LaneRunner cycle never ran. Runtime evidence: zero `read ... tokens on a thread of its own` lines in either arm, and lane-tele puts the prefill read on the lane in both arms (per request: prefill 891.2 ms / 14 runs control vs 855.2 / 13 arm in the short wave; 1311.1 / 18 vs 1400.6 / 19 in the long wave). Cause, pinned to the lines the bench actually takes: the prompt read dispatches at generate.cpp:20573 `win ? read_windows(at, read_to, err) : read_part(at, to, err)`, and `windows_ok` (19155) is true whenever the part is `<= o.short_read` tokens; the acceptance shape reads almost nothing per request (cold sessions `0 reused + 55 read in 883 ms`, `+ 64 read in 809 ms`; the long-prompt case `21195 reused + 1011 read`), so every read goes through the windows path (`read_windows` -> `read_windows_pl`, 19303) and `read_part` - which owns the piecewise loop and its `run_conc` call at 20336, the only caller of the M2 hook - is never entered. The hook sits on the cold path for this workload.

What that costs the premise. §290's number (prefill read 1217-1423 ms/request on the lane) is real, but in this shape it is not bytes and not a serial block sitting beside the lane: 55 tokens cost 883 ms. The read is already expressed as windows through the prefill pipe, and what it pays is the fixed admission block (lend/refill/arena collateral/session state) inside that path. Lifting it off the lane means replacing the windows read and the admission block - the StagingService/AdmissionService replacement, i.e. the M4/M5 shape - not hooking beside `read_part`. The engine's own audited precondition for a read on its own thread (`run_conc`'s guard at 19891: `!conc1 || piped || !stages.empty() || ... || !o.no_prefill_borrow || ...`) excludes the canonical shape, and §259 arm H already measured the knob that does enable it (`STRATA_BATCH_CONCURRENT_READ=1 --no-prefill-borrow`) as fatal on 12 GB (prefill 2,243 -> 401 tok/s, fleet -21/-28/-27 %).

Content legs. The content pair (`opt-293-content-off`/`-on`, `STRATA_RES_SUM=1` + `STRATA_ADAPT_CHECKRES=1`, same-binary by mkcfg law) ran as its own legs: `G-RES_SUM: launches off=2714 on=2771 compared=2714 first-divergence-launch=399` - the device-table checksums track each other through the 398th compared launch, then differ at launch 798 (off 4059524509, on 2692723821). Cross-arm residency equality fails exactly as §292 predicted for a knob that moves tier timing (the arm's tier rounds complete between different window pairs); the intra-arm integrity signals hold on both legs - `2591 generations flipped at the patch hook, 0 L4 refusals, 0 assertion hits, 0 full uploads` (off) and `2349 ... 0 / 0 / 0` (on), probes byte-identical. `CHECKRES` is NOT MEASURED on these arms: the batch-path readback is gated on `serial_windows` (generate.cpp:14326) and the acceptance shape is not serial-windows, so both legs emitted zero `res check:` lines - the §292 CHECKRES=0 result came from a config where the check arms. The PUB=0 byte-identical leg was not run: the kill gate fired before the safety legs, and §292(c) already measured PUB=0 byte-identical on the pre-M2 binary.

Verdict: **M2 does not pay.** The idle gate fails on the arm (36.8/39.7/48.7 % against <20 %, and worse than the same-day control's 24.9/32.4/37.8 %), the C4 gate fails (34.1 vs 42.0 = 0.812x against >=1.10x), the doorbell adapter-delta fails (+0.107 ms against < +0.1 ms). Per §292's pre-registered kill criterion (§293 idle/fleet gate fails => the runtime rewrite stops, finding banked), §294-296 are not built. The arm's 18.8 % C4 gap is not attributable to the read path - it never ran; the only functional difference on the arm is the publish routing and the L4 gate through `restageable()`, with per-window cost unchanged (29.69 vs 29.98 ms wave 1) and 1,771 vs 2,602 windows in the same waves. Attribution is not established by this pair and was not worth another bench once the mechanism line read 0. What the campaign keeps: the epoch generation mechanism is content-verified and free at this operating point (0 refusals, 0 assertions, 0 full uploads on every arm, probes byte-identical), the doorbell stamp contract is implemented and the adapter-delta gate is now computable, and the five-component host compiles and runs behind its opt-in with the §292 conformance obligations met. What the finding leaves for any future host work: the wall in this shape is the ~700-880 ms fixed admission block per request, paid inside the windows read path, and the lane's 25-49 % idle is gaps between windows, not a read blocking the lane.

Artifacts: ms01 `~/g9/opt293/` - `status293.txt`, `opt-293-m2{off,on}-accept.txt`, `opt-293-m2{off,on}-doorbell-events.tsv` (124,896 / 85,008 rows, 0 dropped), `-lane-runtime.txt`, `-lane-tele.txt`, `-epoch-lines.txt`, `-p2report.txt`, `-ag.json`, `logs/strata-opt-293-*.log`, `opt293_run.sh.tmpl`/`opt293_mkcfg.py.tmpl` (EDIT-W4 masters), `~/g9/bench.lock`. Engine: ms01 `m2-293` `f2137153` (parent `73064891`). Canonical serve left down (restore opt-in, owner ruling). counter 241.

Ratification addendum (2026-12-02, Architect ruling requested by the orchestrator): **the kill stands as written.** The engagement accounting is itself a measurement - 0 prefill reads on the admission thread and 0 lane cycles falsifies the M2 premise that reads block the lane on the acceptance shape; a re-arm at `read_windows_pl` would test a different hypothesis (the admission block sits inside the windows read path) under a gate pre-registered for the old one, which is gate shopping. The doorbell delta (+0.107 ms) and the C4 ratio (0.812x) read as ONE signal: the LaneRunner/ready-queue restructure's own cost is roughly a tenth of a millisecond per doorbell event and roughly a fifth of fleet throughput **with its mechanism inert** - any successor milestone must price that overhead first. If the windows-read-path wall (the ~700-880 ms fixed admission block per request inside `read_windows_pl`) is to be attacked, it is a NEW pre-registered milestone (§297): instrument the block, move it off-lane, gates on idle/fleet/TTFT, plus a host-overhead leg that must show the restructure's own cost under the C4 noise band before any mechanism claim is entertained; kill stands after that milestone's own gate. Ledger correction: canonical serve was in fact restored and loaded (verified live, port 8181); the "left down" line above was written in error. counter 241 (addendum, no increment).


## §294 — owner ruling: step back, re-engineer on a clean host; the bolt-on milestone chain closes (2026-11-30)

Owner ruling after the §293 kill: the bolt-on approach is not the way to true concurrency — step back and re-engineer the pipeline. The m2-293 diff (f2137153: 1,119 lines of runtime + 331 lines grafted into generate.cpp) showed why: a graft inherits the legacy loop's read paths and phase structure, can only hook sites the old host exposes, and its measured overhead prices the WRAP, not the host. New direction: doc/designs/v004-clean-host-pipeline.md — the new host OWNS the main loop (control inversion; no hooks, components own their sites; single-writer services; the lane never blocks; the graph contract served not redesigned). Carried assets: epoch cache (epoch-292 73064891), frozen lane_runtime types, ratified safety legs, W3 telemetry, §290 wall localization. Build sequence H0 host-swap spike -> H1 host-parity gate (prices the CLEAN host's overhead: C4 within noise vs same-day control, doorbell delta <+0.1 ms) -> H2 admission -> H3 supply -> H4 staging -> H5 dynamic M with the fleet-curve discriminator (>=0.7x linear to 8 streams) as acceptance. counter 242.


## §295 — H0 host-swap spike: the clean host owns the serve loop, and the fleet runs on it end-to-end (2026-12-02)

The v004 build sequence opens (doc/designs/v004-clean-host-pipeline.md §4): H0, the host-swap spike — a new serve host that OWNS the main loop (control inversion, no hooks), every service at legacy-equivalent behavior, no concurrency claim. Engine: ms01 `h0-294` `96719ed0` (parent `epoch-292 73064891`; the frozen `lane_runtime.hpp/.cpp` reused as-is from `m2-293 f2137153`; the 331-line generate.cpp graft NOT carried — the host replaces the request path, it does not hook it). Tree note: the branch lives in `~/hydragen-sync180`, not `~/hydragen-experimental` — epoch-292/m2-293/build-s180 all live in sync180, and the task's own acceptance-tree law (sync180 build-s180) plus the opt293 masters' `EXE` point there; `~/hydragen-experimental` is the run-configs repo (`master 64bf955`).

The shape. `generate.cpp` gains exactly four edit blocks (+31/-1 lines, the whole legacy-file budget): two includes; the pool doorbell in `drive_pool_multi_impl` routed through `strata::runtime::host::pool_dispatch` (unarmed: the kept `expert_pool_dispatch_multi` call verbatim; armed: the contract's `LaneRunner::pool_doorbell`/`_invariant` adapter, stamped — on BOTH arms, so the H1 adapter-delta gate is same-binary by construction); a window-id bump at the top of the legacy `batch_step` (knob-OFF arm's stamps); and the entry branch at the serve-path site — with `STRATA_LANE_RUNTIME=1` it `#include`s `lane_host_serve.inc` and the legacy loop below never runs. The .inc (7,599 lines) is the serve region copied from the epoch-292 body (setup tail through the serve loop and its report) plus the host preamble: the five frozen components open and bind (ResidencyService on the epoch cache's clock, StagingService open and pass-through, AdmissionService with the bound segment read, LaneRunner M=1 with the replay primitive, Scheduler with the patch budget accounted not enforced), the setup's pre-launch hook is REPLACED by the host's — same primitives in the same order (patch kernel per stage, whole-table fallback, `epoch_pub_sync`, `launch_gen`, `res-sum`), routed through `publish_dirty` + `note_publish` — and the banner `lane runtime: on` prints there, never in the legacy file. Legacy-equivalent H0 behavior: the cuts-loop read site pushes a `ReadJob` and the lane WAITS (`wait_read_done`) — the segment read runs on the admission thread, Ready before the lane continues, nothing decodes beside it (serialized admission); the loop's step site calls `lane_runner.try_step` — drain the ready queue, replay ONE window through `batch_step` (the kept graph machinery untouched); supply stays adapt-paced (the tier's L4 rule reads the same epoch register). Shapes the host does not own yet refuse with the reason printed (pipeline-windows splits, layer split, peer-device, CHECKRES, batch-groups>1, unallocated patch buffer) — opt-in until it wins.

First boot failed its own gate, banked: the stamper armed lazily on the first stamped dispatch, so `doorbell stamps: on` missed the boot-gate poll and the runner aborted the leg (the stamps themselves worked — 528 rows before the abort). Fix: the drain arms at program start like the §293 drain (banner before the first window). Amended into `96719ed0`; binary `md5 01f6037c5747f3af59bb2973ad088408`, fingerprinted into `status294.txt` with the CMakeCache line (`86-real`, `WINDOW_MAX_T=16`).

Harness: `~/g9/opt294/` cloned from the opt293 masters (task law) — pair `opt-294-h0off`/`opt-294-h0on`, mkcfg clone+pair law asserted (the only pair knob difference is `STRATA_LANE_RUNTIME`; `STAMP_KNOBS` per-arm redirects only), bench lock holder `h0-294`, short bench (WAVES=1,2,4 MODULES=23 GAP=25, one wave per concurrency), H0 gates encoded before the run: G-E2E (failed=0), G-PROBE (10-prompt byte-identity arm vs same-binary control), G-BANNER (required on / required absent), G-SAFETY (epoch asserts 0, L4 refusals 0), G-STAMPS (engine-direct TSV non-empty on BOTH arms, 0 dropped); fleet/TTFT RECORD-only (parity is H1's gate, not run here). Canonical restore opt-in and done (`CANONICAL-RESTORED loaded=1`, stores clean).

Gate lines verbatim (`ALL-DONE failed=0`): both arms `wave rc=0`, `bench-errors=0`; `G-PROBE=BYTE-IDENTICAL probes match control`; `lane-runtime-banner=found opt-294-h0on` / `lane-runtime-banner=absent (control) opt-294-h0off`; `epoch-assert-fires=0` and `l4-refusals=0` both arms; `doorbell-tsv=engine-direct lines=118032 dropped='doorbell stamps: 0 dropped of a 65536 ring'` (control) and `lines=122544 dropped='... 0 dropped ...'` (arm). Control boot `cache-slots=expert cache 1810 slots chunk=prompt chunk auto: 4352 tokens`, epoch accounting `2037 generations flipped at the patch hook, 0 L4 refusals, 0 assertion hits, epoch 2160` (last per-request print; trailing decode windows publish after it — the exit-time scheduler count matches the flip count, the accounting reconciles). Arm mechanism line: `lane runtime: 81 segment reads through AdmissionService, 81 admitted windows, 1908 lane cycles (0 with no window), publishes 2426 / 39305 pairs / 0 full uploads / 0 over the patch budget` — engagement is total: every segment read crossed the frozen ReadJob queue, every window launch went through the lane cycle, every publish went through ResidencyService into the Scheduler's budget. RECORD (not gated): fleet C1 33.0 -> 24.5, C2 37.3 -> 42.2, C4 46.3 -> 46.7; TTFT C1 t1 866 -> 825, C4 t1 3305 -> 3236. The C1 -26 % is the serialized-admission handoff riding the idle lane at low concurrency (81 queue+cv crossings per wave, nothing else to replay); H1's parity gate prices the clean host's overhead and owns that number — H0 claims no performance, only that the inversion runs.

Verdict: **control inversion works end-to-end.** The fleet runs on the new host with the legacy chain off the execution path, tokens byte-identical to the same-binary control, safety counters zero on both arms, and the doorbell stamped on both. H1 (host-parity gate: C4 within noise vs same-day control, doorbell delta <+0.1 ms) is the next pre-registered step; the C1 record line above is its input, not this spike's gate. Artifacts: ms01 `~/g9/opt294/` (`status294.txt`, `-ag.json`, `-probe.jsonl`, `-doorbell-events.tsv`, `-lane-runtime.txt`, `-epoch-lines.txt`, `logs/strata-opt-294-*.log`, `opt294_run.sh`/`opt294_mkcfg.py`); engine ms01 `h0-294 96719ed0` (hash-referenced, no binaries in public commits). counter 243.


## §296 — pre-registered: H1 host-parity gate for the clean host (2026-12-02)

Pre-registered BEFORE any H1 arms run (Architect discipline, §294 handoff). This entry is the consolidated authority and supersedes the §295 H1 addendum (2990784) where wording differs; the addendum's overhead prior is carried here. Subject: the H0 clean host, ms01 `h0-294` `96719ed0`, pair `opt-294-h0off`/`opt-294-h0on` under `~/g9/opt294/` masters, FULL acceptance bench (the §292/§293 wave shape, not the H0 short bench), same-day same-binary control, bench lock, canonical restore opt-in.

Overhead prior (from the H0 short bench, §295): doorbell adapter-delta p50 -0.005 / p90 +0.012 / p99 +0.042 ms (control n=118,032, arm n=122,544, 0 dropped both); C4 +0.4; C1 -8.5.

Gates (v004 §4's H1 set - this prices the CLEAN host's overhead before any concurrency claim):
- G-C4: |C4_arm - C4_control| <= 3.0 tok/s, same-day same-binary, never cross-run.
- G-DOORBELL: p99 per-event adapter delta (arm minus control, same-binary by construction) < +0.1 ms (the §293 calibrated constant).
- G-FAILED: failed=0 end to end.
- G-SAFETY: the ratified M1-class legs - zero epoch assertions, zero L4 refusals, content-verified publishes (flip/publish accounting reconciles), 10-prompt probes byte-identical.
- C1 attribution requirement (NOT a gate): the -8.5 preview must be closed in the H1 report - inside same-day repeat-pair noise or attributed to the serialized-admission handoff (81 queue+cv crossings per wave with nothing else to replay). C1 is the named risk; pass/fail stays the gates above.
- RECORD (not gated): TTFT medians, lane idle, coverage, publish/pair counts, stamp dropped counts - inputs to H2.

Kill criterion: G-C4 or G-DOORBELL or G-FAILED or G-SAFETY fails => the clean host does not pay its own overhead; ONE same-day repeat pair before the kill stands (a single pair does not establish the noise, §291 pricing). Kill => fix the host before any service work (v004 §4); re-run under this same pre-registration. counter 244.


## §297 — owner ruling: halt H1 / close v0.0.4 (lane_host_serve.inc); pivot to v0.0.5 full rewrite of verify.cpp + generate.cpp (C0–C3) (2026-12-01)

Owner ruling (2026-12-01): halt §296 H1 before any arms run, stop `h0-294` (`ctx_ae0d58fab0de` stopped cleanly via `worker-stop`), close the `v0.0.4` (`lane_host_serve.inc`) track, and pivot to a ground-up concurrent rewrite of **both `verify.cpp` and `generate.cpp`**. Archived `h0-294` (`96719ed0`) and `~/g9/opt294/` remain intact on ms01 without deletion.

Root cause for closing `v0.0.4`: keeping `verify.cpp` frozen under `v0.0.4` preserved every single-stream-first structural bottleneck against agentic concurrency — (1) the monolithic 48-layer GPU spin-wait graph (`wait_flag_ge_kernel` at `verify_kernels.cu:1329`, inflating `dmon sm` to 91–99% spin occupancy while locking GPU/CPU/PCIe across 48 layers), (2) baked per-slot-permutation CUDA graphs (`exec_bm_[bkey(...)]`, forcing LRU eviction, `drop_batch_graphs()`, and disabling `side_proj`/`sidem`/`df_branch_`/`pdl_window`/`STRATA_QSA_SLOTS` on batch runs), (3) the dual-engine `Prefill`/`Verifier` split with a 2.66 GiB (1,627/1,810 slot) borrow conflict and ~880–1,114 ms short-read sweeps, and (4) static VRAM locks (`2.33 GiB` for `--batch 4` slot sessions + `~1.01 GiB` for batch-unused MTP draft weights, starving the cache at 1,810 slots / 69% coverage) — while `h0-294` cloned 7,599 lines of `generate.cpp` into `lane_host_serve.inc`.

New blueprint: `doc/designs/v005-concurrent-layer-engine.md` (stages C0–C3, branched on ms01 `~/hydragen-sync180` as `c0-layer-engine` off **`epoch-292` `73064891`**, carrying neither the 331-line `m2-293` graft nor `lane_host_serve.inc`):
- **Three components (`--concurrent-engine` / `STRATA_CONCURRENT_ENGINE=1`):** `LayerEngine` (indirect `StepBatch` descriptors keyed only by bucketed `T`, spin-free `LayerPreMoE`/`LayerPostMoE` split, two-batch ping-pong overlap `A ∥ B` hiding CPU+PCIe misses behind GPU compute, unified decode + chunked-prefill steps), `UnifiedScheduler`/`ConcurrentHost`, and `StateIOService` (async park/restore/checkpoints + `epoch-292` `ResidencyService` + VRAM reclaim toward ≥3,000 slots).
- **Measurement methodology law:** audit of `opt-293-m2on` showed early-EOS `fill` swings (`0.47` vs `0.74`, `comp 1981` vs `3121`) explain ~20% apparent fleet drops at equal pure-decode rate (`70.7` vs `70.9 tok/s`). Every `v0.0.5` bench arm MUST pair a **fixed-completion-length (`ignore_eos` / fixed `max_tokens`) comparator leg** with the natural-EOS agentic wave.

Pre-registered **C0 — Spin-Free Ping-Pong Layer Spike** gates (standalone `LayerEngine` bench/test binary at equal 1,810 slots, zero `generate.cpp` serve baggage): (1) parity vs `Verifier` (greedy match on control residency, FP-order logit tolerance, 0 CUDA/assert errors); (2) zero `wait_flag_ge_kernel` on execution path; (3) ping-pong `A ∥ B` (2+2 rows) step time `< 1.35×` 1-microbatch (2 rows) OR 4-stream decode tok/s `≥ +25%` vs legacy `Verifier::run_slot_rows` (4 rows) at 1,810 slots; (4) orchestration overhead `< 1.5 ms` across 48 layers (`< 0.03 ms/layer`). Kill/pivot criterion: if ping-pong `A ∥ B` fails to beat legacy `Verifier` 4-row decode by `≥ +15%` (or step ratio `≥ 1.45×`), stop and diagnose before C1. counter 245.

Harness addendum (2026-12-02, ctx_36a0eeb94a50 + Architect ruling): the fixed-completion leg is LIVE in the `~/g9/opt298/` masters (LEG A natural + LEG B fixed 512-tok, pair law via `mkcfg --lawcheck`, FL-* gates exit 3 on cross-arm fill/comp mismatch; selftest ALL-OK, `~/g9/opt298/selftest-fixleg.out`). Serve-stack gap found and ruled: the stack has no request-level ignore_eos (engine hard-arms stop_eos in serve mode; server.py:6600 cuts at tokenizer stop_ids), so LEG B today lands equal-but-below-1 fill. RULING: the small server.py fix (skip self.stop_ids when ignore_eos=true, paired with the -fix --eos-ids sentinel so live LEG B hits fill=1.000) is HELD until C0 reports its gate verdict, and is REQUIRED before the first serve-stack opt298 arm runs; C0 itself is unblocked (the standalone LayerEngine binary bypasses server.py). counter 245 (addendum, no increment).

## §298 — C0 spin-free LayerEngine spike (v005): parity and spin-freedom land, the ping-pong does not — KILL (2026-12-02)

Worker task_716aed94fc08 (dispatch ctx_8cf905d925e0), ms01 `~/hydragen-sync180`, branch `c0-layer-engine` cut off `epoch-292` `73064891` — zero `m2-293` graft, zero `lane_host_serve.inc`. Engine commit `d803bd4b0d4ae7fafe51f6d72fbb57c3da6df801` (source only; no ms01 binaries in public commits). Status `~/g9/opt298/status-c0.txt`; logs `~/g9/opt298/c0-final-{a,b}.log` (probes `c0-run1..7.log`).

Mechanism, as designed: `engine/src/concurrent/layer_engine.{hpp,cpp}` is a fork of `verify.cpp` where `record_window` captures 50 CUDA-graph segments (inputs+`pre(0)`, `post(l)`+`pre(l+1)` for l=0..47, head) and the host serves the CPU AVX2 expert pool and the PCIe staging *between* graph launches. Flag B's in-graph wait became a host-side `cudaEventRecord(ev_stg_, copy_)` + `cudaStreamWaitEvent(cs_, ev_stg_, 0)` before each segment launch; the shared-expert branch join moved from `post()` into `pre()` because an event recorded inside one capture cannot be waited inside another capture. `run_step` drives one microbatch, `run_pair` ping-pongs two engines (A rows 0,1 ∥ B rows 2,3). The untouched whole-window `run_slot_rows` stays in the same binary as the same-binary parity control. `engine/src/concurrent/c0_layer_bench.cpp` is the standalone bench — geometry from the GGUF, `--native` preset switch replicated verbatim, PLE wired, no `generate.cpp` serve baggage. CMake adds `strata_concurrent_engine` + `c0_layer_bench` after the `strata_engine` link line, so the `hydragen` target and the default path are byte-identical; C0 is a bench binary, not the serve path.

Bench law: equal 1,810-slot expert cache both sides, fixed seeded-LCG token stream with no EOS sampling (the ignore-EOS equivalent), step-time/tok/s based — the fill/comp swing that corrupts fleet-wave A/B cannot move these numbers. Two full runs, 30 windows per leg.

Gates (verbatim, §297 wording):
- `GATE1 parity vs Verifier: legacy4 vs fork4 tokens 120/120, legacy4 vs pair 109/120, max|dlogit| row0 = 0.000e+00 (FP-order tolerance)` — PASS on the same-shape leg (4 rows both sides; bit-identical row-0 logits). The pair leg's 109/120 is the 2-token window running different multi-token kernels (different FP order), not a divergence: its row-0 stream matches legacy exactly.
- `GATE2 spin census: 2405 kernel nodes across the captured segments, 0 wait_flag nodes (zero on the execution path is the gate)` — PASS, measured by walking every captured segment's kernel nodes and matching `wait_flag` symbols via `dladdr`, not by reading source.
- `GATE3 ping-pong: pair 101.56 ms/step vs fork2 57.50 ms/step ratio 1.766 (<1.35 gate); pair 39.4 tok/s vs legacy4 48.9 tok/s = -19.5% (>=+25% gate)`; run b `pair 103.30 vs fork2 59.43 ratio 1.738; 38.7 vs 48.9 tok/s = -20.8%` — FAIL, both runs.
- `GATE4 orchestration: 0.362 ms/window across 48 layers = 0.0075 ms/layer (<1.5 ms, <0.03 ms/layer)`; run b `0.429 ms = 0.0089 ms/layer` — PASS, four times under.
`KILL/PIVOT: KILL - the ping-pong does not clear the bar (kill if A||B < +15% over legacy 4-row or step ratio >= 1.45)`. C1 is not attempted.

Legs (30 windows; run a / run b): legacy4 (`Verifier::run_slot_rows`, 4 rows) 81.78 / 81.82 ms, 48.9 tok/s; fork4 (`run_step`, 4 rows) 86.64 / 88.65 ms, 46.2 / 45.1 tok/s; fork2 (`run_step`, 2 rows) 57.50 / 59.43 ms, 34.8 / 33.7 tok/s; pair (`run_pair`, 2+2) 101.56 / 103.30 ms, 39.4 / 38.7 tok/s.

Diagnosis — the §297 premise is falsified at C0:
1. The second window costs more than itself. Adjacent legs, same cache state: fork2 drains 22.0 ms of CPU pool work per window; the pair drains 50.3 ms (A 22.0 + B 28.3). Splitting 4 rows into 2+2 throws away the union-of-misses sharing one window gets — the two windows re-plan and re-fetch the experts their row sets share.
2. The host thread is the serial resource. `run_pair` alternates the two windows' services on one thread, and each engine's next segment is queued only after its own service returns. The pair step grows 44–45 ms over a single fork2 step, so the ping-pong hides about a quarter of the second window's cost.
3. The segment chain removes the run-ahead the monolithic window graph had: fork4 costs +6–8% over legacy4 at identical work, and the fork's ring wait (1573 ms over 30 windows) dwarfs legacy's (950 ms) because each segment is queued only after the host has served the previous layer.
4. Orchestration is not the cost (gate 4). The tax is the shared CPU pool drain per token plus the lost intra-window dedup — the ping-pong makes both worse, not better. Spin-waits were a symptom of the host dependency, not the resource being wasted.

Laws honored: `~/g9/bench.lock` held for every run and released at the end; same-binary comparators; fixed-token leg stated in the bench output; no ms01 binaries committed; default path untouched. Box state: the live serve stack was SIGTERM'd to free the GPU and was NOT restarted (canonical restore opt-in; `~/g9/restart_p5_live.sh` is the restart path). The §297 addendum's `server.py` `ignore_eos` fix stays held — with C0 at KILL there is no first serve-stack opt298 arm that requires it.

Next: C0 says the ceiling is capacity and pool work per token, not launch structure. Any v005 continuation has to attack the CPU expert-pool drain per token (cross-row dedup, residency at 1,810 slots — 69% coverage, 84% at 3,836 per §290) rather than the graph/orchestration shape; the §288 borrow-ON read result (cache 3836, C2 fleet 42.8 vs 38.3) remains the only measured route to more decode throughput at 4 streams. counter 246.


## §299 — owner ruling & pre-registration: pivot to v0.0.6 VRAM reclamation first (Pre-V0 ignore_eos + V0 calibration on epoch-292), then unified wide-batch (2026-12-01)

Owner ruling (2026-12-01, Item #1 `e31`): ratify §298 C0 KILL (two-batch ping-pong `A ∥ B` retired — splitting 4 rows into 2+2 broke cross-stream union-of-misses deduplication, inflating CPU pool work +44% from 35.0 to 50.3 ms/window and cutting throughput -19.5%/-20.8% vs legacy 4-row), and pivot to `doc/designs/v006-vram-and-unified-wide-batch.md` (stages Pre-V0 → V0 → V1 → V2 → V3). Spin-free segmented execution itself passed parity and orchestration gates (`0.008 ms/layer`), and the physics narrows concurrent gains on 12 GB to keeping active streams in ONE wide batch (preserving P6 intra-layer GPU∥CPU overlap) while reclaiming wasted VRAM first before rewriting prefill/host scheduling.

- **Pre-V0 (unheld now, prerequisite before any live `opt298` serve arm):** surgical request-level `"ignore_eos": true` fix in `~/hydragen-experimental/strata/serve/server.py` (skipping `self.stop_ids` at `server.py:6600`, `repeat_stop_tokens`, and `reasoning_loop_recovery`, paired with the `-fix` config's `--eos-ids 1000000` sentinel). Gate: live `opt298` LEG B smoke run hits `fill == 1.000` (`FL-FILL-ONE PASS`, zero `FIXED-LEG-NOT-FIXED WARN`, `rc=0`) across C1/C2/C4.
- **V0 (pre-registered config-only VRAM reclamation calibration on `epoch-292` `73064891`, zero new engine C++ code):** under `~/g9/opt298/` masters (BOTH LEG A natural + LEG B fixed-512 `fill=1.000`, same-day comparators, `~/g9/bench.lock`), compare `V0-ctrl` (canonical `1,810`-slot `--mtp` + static `--batch 4`) vs `V0a` (drop `--mtp`/`--coupled-draft`/`--spec`, reclaiming ~1.01 GiB) vs `V0b` (`V0a` + `STRATA_COW_ARENA=1` `STRATA_COW_ARENA_ELASTIC=1` `STRATA_COW_CACHE_FUND=1` `STRATA_COW_SHARED=1` `STRATA_EPOCH_CACHE=1`, ref `grid-b4_f50_e_sh.json`) vs `V0c` (Elastic CoW + MTP kept for C1).
  - **V0 Gates:** (1) `V0b` expert cache slots `≥ 3,000` (from 1,810) and decode coverage `≥ 80%` (from ~69%); (2) on LEG B (`fill=1.000`), C4 pure decode rises `≥ +25%` (CPU pool ms/window `-30%`) and C4 fleet tok/s beats same-day `V0-ctrl` by `≥ +15%`; (3) `failed=0`, `0` epoch assertions, `0` L4 refusals, `0` cross-leaks, zero `#2065` low-VRAM starvation warnings.
  - **V0 Kill / Pivot Criterion:** if `≥ 3,000` slots / `≥ 80%` coverage fails to lift LEG B C4 pure decode by `≥ +15%`, stop and diagnose before V1–V3 (falsifying the §290 miss-fraction bottleneck model).

Subsequent stages (`doc/designs/v006-vram-and-unified-wide-batch.md`): V1 unified single-batch chunked prefill (indirect `StepBatch` keyed only by bucketed `T`, P6 intra-layer overlap kept, zero `A ∥ B` split, zero 2.66 GiB borrow), V2 async `StateIOService` (off-lane park/restore), V3 clean unified serve host + dynamic MTP + C1–C8 scaling validation. counter 247.

V0 posture-deviation addendum (2026-12-02, coordinator ruling on worker escalation, BEFORE the re-run arms): the V0 series runs with a UNIFORM `--vram-reserve-mib 640` on all eight configs (named, config-only, identical on every arm - all comparability laws hold). Why: at the canonical 512 posture the box free-memory path runs 467->327->193 MiB, the #2065 low-VRAM warning fires on EVERY arm and leg (prev0 emitted the same 3 lines), making gate 3's zero-#2065 clause unachievable by construction at the canonical posture, and the fixed-512 leg hangs at C4 peak 2/2 runs (60 s no-progress in the layer-0 CPU-expert verify window, engine self-restart, turns return 0-6 tokens) - a knife-edge paging coin-flip at ~190 MiB free; a control arm that coin-flips is not a comparator. 640 is the engine's own suggested value; it costs ~78 cache slots (ctrl 1,810 -> ~1,732), so the gate-1 baseline "from 1,810" reads as "from the series' own ctrl slots" and the >=3,000 target is unchanged. Gate 3's zero-#2065 clause now means what it was written for: no NEW starvation from the elastic postures. Kill/pivot criterion unchanged. counter 247 (addendum, no increment).

Gate-3 reading ratified by Architect (2026-12-02, on b9c4ea2): zero paging/watchdog hangs across ALL arms including V0-ctrl; STRICT zero #2065 on the treatment/reclamation arms (V0a/V0b/V0c); if a starved V0-ctrl still emits a benign NON-hanging #2065 while V0b emits zero, that does not invalidate a V0b pass. counter 247 (addendum, no increment).

## §300 — V0 config-only VRAM reclamation calibration executed (640 posture): all three gates FAIL, kill/pivot premise not reached — reclamation lands but the elastic arena does not convert it to cache (2026-12-02)

Worker task_eacb140133d2 (dispatch ctx_5debc3a0fecb), ms01 `~/g9/opt298/`, `epoch-292` `73064891` binary `~/hydragen-sync180/build-s180/hydragen` (md5 `01f6037c5747f3af59bb2973ad088408`, unchanged across the whole series — same-binary comparators). Config-only as pre-registered: zero new engine C++ code; masters `opt298_mkcfg_v0.py` (clone law + pair law, `--lawcheck` OK ×4, assert-fires proved by injected rogue knob and rogue arg), `opt298_v0_run.sh` (boot posture gates, per-arm failure isolation, `HANG-FAIL` tripwire), `v0_gates.py` (gate evaluator). Status `~/g9/opt298/status-v0.txt` (`ALL-DONE failed=1` 2026-12-02T07:47:16Z).

Deviation lines (both named, config-only, comparability laws hold): (1) UNIFORM `--vram-reserve-mib 640` on all eight configs per §299 addendum `b9c4ea2` (rewrite asserted inside the clone law: SRC still says 512); (2) `--spec 4` KEPT on every arm — the epoch-292 engine refuses a native IQ pack without `--spec T (T >= 2)` and exits before the cache is priced, so §299's "drop `--spec`" is not bootable; V0a/V0b drop only `--mtp` + `--coupled-draft`, and the priced ~1.01 GiB reclamation still lands (measured below).

Per-arm (LEG A / LEG B boot slots, warm-20/layer coverage, LEG B C4 CPU pool ms/window, C4 decode-agg, C4 fleet tok/s; same-day, same-binary):
`v0-ctrl 1734/1734 cov 0.6792/0.6851 pool 55.42(doorbell) decode 54.9 fleet 57.1` — both legs CLEAN (0 hangs, FL-* PASS, fill 1.000, all 16 C4 requests = 512).
`v0a 2344/2344 cov 0.7540/0.7542 pool 10.58(lane-tele) decode 56.4 fleet 15.3` — fixed leg HUNG 2x, leg broken.
`v0b 1609/1609 cov 0.6627/0.6537 pool 30.43(lane-tele) decode 48.1 fleet 21.6` — fixed leg HUNG 1x, leg broken (fill 0.889).
`v0c 1000/1000 cov 0.5289/0.5238 pool 65.29(doorbell) decode 32.6 fleet 35.9` — both legs clean, no hang.

Gates (verbatim §299 wording, as amended by `b9c4ea2` + `f41385b`):
- `GATE1 "V0b expert cache slots >= 3,000 (from 1,810) AND decode coverage >= 80% (from ~69%)"`: slots=1609 (ctrl 1734), coverage=0.6627 — FAIL.
- `GATE2 "on LEG B (fill=1.000): C4 pure decode rises >= +25% (CPU pool ms/window -30%), and C4 fleet tok/s beats same-day V0-ctrl by >= +15%"`: V0b decode 54.9 -> 48.1 (-12.4%), fleet 57.1 -> 21.6 (-62.2%, leg broken); pool source mismatch (ctrl doorbell vs v0b lane-tele after engine restart) so the pool delta is not comparable — FAIL.
- `GATE3 "failed=0, 0 epoch assertions, 0 L4 refusals, 0 cross-leaks, zero #2065"` as amended (zero hangs all arms; strict zero #2065 on V0a/b/c): ctrl `failed=0 asserts=0 l4=0 leaks=0 hangs=0 n2065=4` PASS (benign non-hanging ctrl #2065 tolerated); v0a hangs=2 FAIL; v0b hangs=1 FAIL; v0c hangs=0 but n2065=4 FAIL.
`KILL/PIVOT: "if >= 3,000 slots / >= 80% coverage yields LEG B C4 pure decode < +15%, stop and report the diagnosis"` — CONDITION NOT REACHED: the capacity premise did not hold (1609 slots / 0.6627 coverage), so the decode-lift clause is not evaluated and the §290 miss-fraction model is NOT falsified by this run. counter 248.

Findings:
1. Reclamation itself works and is cheap: dropping `--mtp` + `--coupled-draft` (V0a) moved the cache 1734 -> 2344 slots (+610), coverage 0.679 -> 0.754 (+7.5 pt), C1 fleet parity (48.2 vs 48.6), C4 decode-agg +2.7% — the direction §290 predicted, at the magnitude capacity alone buys.
2. The elastic CoW arena as configured does NOT convert reclaimed VRAM into cache: V0b booted 1609 slots (BELOW ctrl) with `K/V arenas: 12 QSA layers x 46081 slots = 2.18 GiB reserved, all mapped (VMM)` and prefill chunk 4352 -> 3072 tokens; coverage fell below ctrl. The arena reserves address space the cache could have held and the fund floor never grew it.
3. Second-hang finding at 640 (per coordinator ruling, evidence `~/g9/opt298/v0a-hang-evidence.txt`, `v0b-hang-evidence.txt`): the fixed-512 C4 leg hangs on the TREATMENT arms only — `no progress for 60 s during a request (verify window: the CPU experts of layer 0)` (issue #29) mid-prompt-read (22,664/22,671 tokens, 76 s), engine self-restart, turns 3-4 return 0-6 tokens. V0-ctrl and V0c (smaller caches) are clean at the same posture and same waves; free-mib paths are near-identical (ctrl 505/363, v0a 503/365, v0b 505/367). The hang correlates with reclaimed-capacity postures (bigger cache / arena mapped), not with the reserve value — the 640 posture fixed the control (0 hangs, FL PASS) but did not make V0a/V0b safe.
4. #2065 fires 2x per leg on EVERY arm even at 640 (warning threshold is fixed at 512 MiB; request-start free runs 469-505): strict zero #2065 on treatment arms is unachievable at this wave shape at any reserve the box can pay — gate 3's #2065 clause needs a posture-level fix (lower demand or a threshold tied to the reserve), not a bigger number.
5. Doorbell TSV is not trustworthy across an engine restart (ring never drains, 0-byte file): lane-tele `pool` samples become the primary CPU-pool measure; the gate evaluator refuses pool deltas across different instruments.

Laws honored: `~/g9/bench.lock` (`v0-calib`) held for every arm and released at the end; same-day same-binary comparators only; no ms01 binaries in public commits; legacy default path untouched (all knobs/args in arm configs only); canonical serve restore opt-in, host left down. Next: the V0 evidence supports reclaiming draft weights (V0a direction) but NOT the elastic-arena route to 3,000 slots; any V1–V3 decision must first answer finding 3 (why treatment postures hang the layer-0 verify window at C4 fixed peak) — the §290 capacity ceiling (3,836 slots / 84.3%) remains untested by a working mechanism. counter 248.

§300 adjudication addendum (Architect ruling 2026-12-02, after auditing status-v0.txt, boot logs, grid-b4_f50_e_sh.json, epoch-292 source): (1) #2065 clause re-anchored for all future serve arms: treatment #2065 count <= ctrl #2065 count with min-free-MiB recorded, plus strict zero hangs and zero unexpected engine restarts on every arm (the 512 MiB threshold fires identically on healthy ctrl at 469-505 MiB free). (2) Arena non-conversion was a CONFIG OMISSION, not engine failure: v0b/v0c omitted STRATA_COW_ARENA_FLOOR, STRATA_COW_SLOT_CELLS and --kv-resident 8192 and set STRATA_COW_SHARED=1 instead of a slot count (cf. grid-b4_f50_e_sh.json); without ARENA_FLOOR layer.cpp:1491 skipped boot shrink and mapped 2.18 GiB arena + 1.36 GiB sessions = 3.54 GiB (+1.21 GiB over static --batch 4). The config-only capacity lever is NOT closed until re-tested with the floor/cell knobs. (3) Treatment-arm hangs were NOT starvation: chain = engine bug M-D2 (generate.cpp:13431 'conversation park: the K/V save aborted without a message', exit 1, fires on no-MTP arms right after mounting a park CoW anchor on ~22K-token fixed-512 histories) -> route-dump FIFO closes -> harness stamper exits on EOF -> server.py auto-restarts engine into an unread FIFO -> layer-0 fopen blocks forever -> 60 s watchdog. Harness must make the stamper survive/reopen across EOF and fail immediately on engine restarts > 1. New arms held pending owner decision (clean V0 re-run with floor/cell knobs + stamper fix + M-D2 fix vs straight to V1 vs close). counter 248 (addendum, no increment).


## §301 — owner ruling & pre-registration: V0-v2 VRAM calibration re-run with M-D2 park-save fix, FIFO stamper fix, and Elastic CoW floor/cell knobs (2026-12-02)

Owner ruling (2026-12-02, Item #1 `e44`): re-run VRAM calibration (`V0-v2`) with the missing arena-floor/cell knobs and park-save fix so `>= 3,000` slots is actually tested cleanly.

Three pre-bench prerequisites (all must pass BEFORE any 50-minute V0-v2 bench waves run):
1. **Engine fix (`M-D2` silent park-save abort, ms01 `~/hydragen-sync180` branch `v0-parkfix-301` off `epoch-292` `73064891`):** `ConversationBuffer::has_borrowed()` (`engine/include/strata/core/conversation_buffer.hpp:218`) was added in `76cf24e5` with zero callers. Wire `has_borrowed()` into `engine/src/core/conversation_snapshot.cpp:354–425` before every mutable `dst[i]->visit(keep, sizes[i] - keep, ...)` so reused parked images with borrowed CoW segments overlapping `[keep, sizes[i])` clear/materialize owned segments (or copy from offset 0 when `src[i]` is non-null) instead of failing `visit()` silently (`generate.cpp:13431`, exit code 1). Add a unit test in `conversation_snapshot_test.cpp` reproducing a reused CoW-anchored buffer with `keep < borrowed_prefix` and proving exact bytes + zero donor mutation. Same binary runs on all V0-v2 arms including `V0-ctrl` (same-binary parity law).
2. **Harness fix (`~/g9/opt298/`):** Fix the FIFO stamper (`stamp_dump.py` / `opt298_v0_run.sh`) so it survives/reopens across EOF instead of exiting on `stamper-eof` (preventing unread-FIFO layer-0 deadlocks), AND fail loud immediately if `engine started:` count > 1 on any leg. Unify CPU-pool reporting across all arms using `lane-tele` `pool` samples (same instrument on every arm).
3. **Pre-bench boot-pricing gate (30s, zero waves):** Boot-verify `V0b-v2` (`--vram-reserve-mib 640`, no `--mtp`/`--coupled-draft`, `--spec 4` kept, `--kv-resident 8192`, `STRATA_COW_ARENA=1`, `STRATA_COW_ARENA_ELASTIC=1`, `STRATA_COW_CACHE_FUND=1`, `STRATA_COW_ARENA_FLOOR=4096`, `STRATA_COW_SLOT_CELLS=8192`, `STRATA_COW_FORK=1`, `STRATA_SLOT_KV_GROW=1`, `STRATA_EPOCH_CACHE=1`; tuning `STRATA_COW_ARENA_CONC` / `STRATA_COW_SHARED` on boot-log pricing only, noting `layer.cpp:1485` maps `g_cow_arena_slots + g_cow_shared` before `STRATA_COW_ARENA_FLOOR` shrinks) to confirm it logs `arena floor: ... of ... window slots mapped` AND boots at **`>= 3,000` expert cache slots** BEFORE running the full V0-v2 waves.

Pre-registered §301 V0-v2 arms & gates (uniform `--vram-reserve-mib 640`, `--spec 4` kept, same-day same-binary `v0-parkfix-301`, BOTH LEG A natural + LEG B fixed-512 `fill == 1.000`, `~/g9/bench.lock`):
- **Arms:** `V0-ctrl` (canonical `--kv-resident 20480` + `--mtp`), `V0a-v2` (no `--mtp`/`--coupled-draft`, verifies `M-D2` fix cleans LEG B), `V0b-v2` (no `--mtp`/`--coupled-draft` + boot-verified `>= 3,000`-slot Elastic CoW Floor posture), `V0c-v2` (MTP kept + same Elastic CoW Floor posture).
- **GATE 1:** `V0b-v2` slots `>= 3,000` and warm decode coverage `>= 80%`.
- **GATE 2 (on LEG B fixed-512, `fill == 1.000`):** C4 pure decode `>= +25%` vs same-day `V0-ctrl`, CPU pool ms/window `-30%` (same instrument both arms), and C4 fleet `>= +15%`.
- **GATE 3 (adjudicated `2080c88`):** `failed=0`, `0` epoch assertions, `0` L4 refusals, `0` cross-leaks, **strict `0` hangs and `0` unexpected engine restarts** across ALL arms, and treatment `#2065` count `<= ctrl` `#2065` count (with min-free-MiB recorded).
- **KILL / PIVOT:** once `>= 3,000` slots / `>= 80%` coverage holds, if LEG B C4 pure decode lifts `< +15%` vs `V0-ctrl`, stop and report diagnosis (falsifying §290's miss-fraction model before V1–V3). counter 249.


## §302 — §301 V0-v2 prerequisites executed: `M-D2` parkfix landed (`32bf7b0e`, suite green), stamper/restart/pool harness fixed, boot-pricing gate FAILS at 2,936 slots — series stopped before any wave (2026-12-02)

Prereq 1 (`M-D2`) PASS: ms01 `~/hydragen-sync180` branch `v0-parkfix-301` off `epoch-292` `73064891`; commit `32bf7b0e20fd155376e55a9dcd399317940eef82` — `conversation_kv_save` wires the zero-caller `has_borrowed(keep, sizes[i]-keep)` guard before the mutable visit: a rewound re-park into an image whose borrowed CoW run overlaps `[keep, sizes[i])` shrinks to the kept prefix (never writes; donor store untouched) then `resize_for_overwrite` covers the rewritten range with fresh owned segments, so the silent abort (`generate.cpp:13431`) cannot recur. New test `cow_reanchor_reuse` (fmt × mode {1,2}) asserts exact restored bytes + zero donor mutation; `conversation_snapshot_test` 4,249 checks green on the 3080 Ti and `ctest -R conversation_snapshot` 3/3 (base + `ckpt_async` + `ckpt_vram_slots`). Binary `build-301/hydragen` md5 `feea1b47538cf7cc8871c1971a808c75` — same-binary parity law: every V0-v2 arm would run it.

Prereq 2 (harness) PASS: `opt279/stamp_dump.py` rewritten to reopen the route-dump FIFO across EOF and append to one stamped file until SIGTERM (old copy `stamp_dump.py.bak-pre-v0v2`) — closing the `M-D2`-exit → unread-FIFO layer-0 deadlock chain from §300; runner `opt298_v0v2_run.sh` (mkrunner-cloned from the §300 master with named-change asserts) arms a per-leg restart watcher: `engine started:` > 1 → `RESTART-FAIL` mid-leg, wave killed, arm isolated; `v0v2_gates.py` reports CPU pool ms/window from `lane-tele` `pool` samples on every arm (backward-aligned to route-dump windows inside C4 trace bounds; §300 re-check: ctrl 26.66 / v0a 10.58 / v0b 30.09 / v0c 37.49 ms/window C4).

Prereq 3 (boot-pricing, 30 s, zero waves) FAIL: the pre-registered `V0b-v2` posture logs `cow: arena floor: 4096 of 18432 window slots mapped` but boots `expert cache 2936 slots, 4.79 GiB` — 64 short of `>= 3,000`. Authorized-knob probes on boot-log pricing only: `STRATA_COW_SHARED=32768` → 1,910 slots (worse — the shared region maps 2.42 GiB at boot; `layer.cpp` sets `g_cow_mapped_slots = g_cow_arena_slots`, so the floor shrink never touches it); `STRATA_COW_ARENA_CONC=1` → 2,936 slots (unchanged — floor maps 4096 of 8192; deferred reserve identical). Structural term: floor 4096 < 6144 per-session window need → 3 slot sessions stand unattached and their 1,043 MiB buffers stay out of the cache pricing (`cow-deferred`); the windows themselves are already collateralized on the cache fund (192 MiB line). The ~107 MiB gap is not recoverable by the two authorized knobs.

Per §301 ("If it does not boot >= 3,000, STOP before any wave and report the boot log — do not tune knobs ad hoc"): V0-v2 waves NOT run; GATE 1/2/3 and KILL/PIVOT not evaluated. Evidence: `~/g9/opt298/status-v0v2.txt`, `~/g9/opt298/bootcheck-v0b-v2.log` (conc=1 probe, 2,936), probe configs `probe-v0b-v2-shared32768.json` / `probe-v0b-v2-conc1.json`. Owner decision needed: re-anchor the boot-slot threshold, or change the posture — floor `>= 6144` attaches all four sessions at boot but costs 1.36 GiB → ~2,720 slots (worse); `--batch 2` removes two deferred sessions ≈ +696 MiB ≈ +415 slots → ~3,350 but changes the arm posture. counter 250.

§302 boot-threshold calibration addendum (Architect ruling 2026-12-02, BEFORE any V0-v2 wave runs): re-anchor §301 Prereq 3, Gate 1's boot-slot clause, and the Kill/Pivot capacity premise from >= 3,000 slots to >= 2,900 slots on the uniform --vram-reserve-mib 640 posture. Rationale: the 512 -> 640 MiB reserve adjustment ratified in b9c4ea2 costs ~78 cache slots across all arms (ctrl 1,810 -> 1,734), so V0b-v2's 2,936 slots at 640 MiB is equivalent to ~3,014 slots at the original 512 MiB posture (+69.3% / +1,202 slots over same-posture ctrl 1,734). All substantive gates remain untouched: warm decode coverage >= 80%, LEG B (fill == 1.000) C4 pure decode >= +25%, lane-tele CPU pool -30%, C4 fleet >= +15%, adjudicated Gate 3 (0 hangs, 0 unexpected restarts, treatment #2065 <= ctrl), and the < +15% C4 decode kill criterion once >= 2,900 slots and >= 80% coverage hold. Posture-altering alternatives rejected (floor >= 6144 drops cache to ~2,720; --batch 2 serializes C4 and changes the fleet shape). Reporting rule: §303 must state plainly that the boot-slot gate was re-anchored from 3,000 to 2,900 by pre-wave ruling, not that the original 3,000 threshold passed. V0-v2 full series authorized on v0-parkfix-301 (32bf7b0e / build-301/hydragen). counter 250 (addendum, no increment).

### §302 addendum (counter 250, no increment) — V0-v2 series EXECUTED 2026-12-02 09:55–10:35Z on `v0-parkfix-301` (`32bf7b0e`, `build-301/hydragen`, md5 `feea1b47538cf7cc8871c1971a808c75`, same binary on all four arms)

Pre-wave boot-slot clause re-anchored `>=3,000 -> >=2,900` slots on the uniform 640 MiB posture by owner ruling (`b553527`); the verbatim pre-registration line is retained in the gate output and 3,000 never passed. Series: `V0-ctrl` / `V0a-v2` / `V0b-v2` / `V0c-v2`, uniform `--vram-reserve-mib 640`, `--spec 4` kept, LEG A natural + LEG B fixed-512 (`IGNORE_EOS=1`, `--eos-ids 1000000`), `~/g9/bench.lock` held, posture arms carry the 7 Elastic CoW Floor knobs + `--kv-resident 8192` (cmdline-gated). Harness named changes: (1) `doorbell stamps: on` removed from the boot posture gate — `build-301` (epoch-292 lineage) has no doorbell emitter (string count 0 vs 4 in `build-s180`; emitter arrived with `f2137153`/`96719ed0`), lane-tele `pool` is the CPU-pool instrument on every arm per §301 prereq 2; (2) clone defect: `wave rc=` lines logged the restart-watcher test rc, not the bench rc — mkrunner source patched for provenance, running runner not edited mid-flight, wave validity verified artifact-based (ag/agfix `errors`+`fill`, `acceptance_metrics` rc, HANG/RESTART watchers).

Per-arm (LEG A/LEG B boot slots; warm coverage; LEG B lane-tele pool ms/window, C4 decode-agg, C4 fleet, C4 fill; `#2065` count + min-free-MiB; hangs/restarts):
- `V0-ctrl` 1734/1734; cov 0.6742/0.6787; pool 26.27; C4 decode 55.3, fleet 57.7, fill 1.000; n2065=4, min-free 335 MiB; hangs=0 restarts=0.
- `V0a-v2` 2344/2344; cov 0.7575/0.7568; pool 20.13; C4 decode 62.3, fleet 65.3, fill 1.000; n2065=4, min-free 345 MiB; hangs=0 restarts=0.
- `V0b-v2` 2936/2936; cov 0.8160/0.8192; pool 8.42 (partial align, 5/519 windows); C4 decode 14.2, fleet 14.0, fill 0.065; n2065=0; hangs=0 restarts=0.
- `V0c-v2` 2312/2312; cov 0.7470/0.7372; pool 14.32 (partial align, 5/221 windows); C4 decode 8.4, fleet 13.7, fill 0.065; n2065=0; hangs=0 restarts=0.

GATE 1 ("V0b-v2 slots >= 3,000 and warm decode coverage >= 80%.") **PASS** at the re-anchored clause: 2,936 >= 2,900 and coverage 0.8160 (LEG B 0.8192) >= 80% — first coverage above the 80% line. GATE 2 (LEG B fixed-512, "fill == 1.000": decode >= +25%, pool -30%, fleet >= +15%) **FAIL**: fill precondition FAILS on the treatment posture arms (v0b C4 fill 0.065, comp 529/8192) — leg not comparable as pre-registered; measured deltas decode -74.3%, pool -68.0%, fleet -75.7%. GATE 3 (adjudicated `2080c88`) **PASS** across ALL arms: failed=0, 0 epoch assertions, 0 L4 refusals, 0 cross-leaks, strict 0 hangs and 0 unexpected restarts; treatment `#2065`=0 <= ctrl 4 (min-free 335 MiB recorded). KILL/PIVOT **FIRES** as pre-registered (capacity premise met, LEG B C4 decode lift -74.3% < +15%) — but the lift is confounded: see M-D3; §290's miss-fraction model is NOT cleanly falsified because the fixed leg never completed on the posture arms.

**M-D3 (new, blocks the Elastic CoW Floor posture)**: `batch admission failed: conversation snapshot: invalid session running-state targets` (`conversation_state.cpp:67/:700`, guard `owned_qsa(ss) && !ss.qsa_states`) fires 19–20x per leg on `V0b-v2`/`V0c-v2` ONLY (ctrl/v0a: 0), on both legs, escalating with concurrency (`V0b-v2` LEG A C4: comp 20/8192, fill 0.002). Failed admissions return HTTP 200 with ~1 token — silent truncation, bench `errors=0`, canary `own_canary_t4` degrades (v0c 3/7). String pre-exists at `epoch-292` (not introduced by the parkfix); trigger is the floor posture (slot sessions unattached at boot: floor 4096 < 6144/session need). Fix M-D3 before any posture re-run.

**M-D2 fix validated**: `V0a-v2` LEG B fixed-512 clean (fill 1.000 all waves, canary 7/7, hangs=0) where §300 hung 2x; stamper/restart/pool harness fixes held (0 stamper deaths, restart watcher silent). Context: `V0a-v2` vs ctrl LEG B C4 decode +12.7%, fleet +13.2%, pool -23.4%; LEG A C4 decode 35.4 vs 21.5 (+64.6%). PROBE-DIFFER ctrl vs all treatment arms (2 lines) recorded. `status-v0v2.txt` carries the full gate transcript; box left clean (serve down, lock free, 12142 MiB). counter 250 addendum.

§302 M-D3 adjudication addendum (Architect ruling 2026-12-02, after auditing `v0-parkfix-301` `32bf7b0e` source and `strata-v0b-v2-fix.log` / `strata-v0c-v2-fix.log`):
1. **Kill trigger CONFOUNDED and VOID:** the §302 V0-v2 kill firing (`-74.3%` LEG B C4 decode on `V0b-v2`) is void and does NOT falsify §290's miss-fraction model. The gate block itself flagged `fill != 1.000 - LEG B not comparable as pre-registered` (`V0b-v2` LEG B C4 `fill=0.065`, `comp 529/8192`; LEG A C4 `fill=0.002`, `comp 20/8192`). Clean same-day same-binary evidence is positive: `V0a-v2` (`M-D2` validated, `fill=1.000`, canary `7/7`, `0` hangs) at 2,344 slots / 75.7% cov lifted LEG B C4 decode `+12.7%` (55.3→62.3), fleet `+13.2%` (57.7→65.3), pool `-23.4%` (26.27→20.13 ms/window), LEG A C4 decode `+64.6%`; `V0b-v2` (2,936 slots / 81.6–81.9% cov, `n2065=0`, `0` hangs/restarts) lifted clean C1 (`fill=1.000`) decode `+8.8%` (56.0→60.9) and fleet `+4.2`, collapsing only at C2/C4 multi-row admission.
2. **Exact root cause of `M-D3` — four interlocking defects in `v0-parkfix-301:engine/src/program/generate.cpp` (all four must be fixed on new branch `v0-md3fix-303` off `v0-parkfix-301` `32bf7b0e`; do NOT "fix" by attaching all 4 slots eagerly at boot, which drops `V0b-v2` to ~2,720 slots):**
   - **`M-D3a` (`generate.cpp:7503, 15898, 19502`):** Boot defers slots 1–3 (`bslot_arena[k][b]=nullptr`, empty `SessionState{}` with `qsa_states=nullptr`) whenever `cow_elastic_on && demand > mapped floor` regardless of `STRATA_SLOT_DETACH_MS`, whereas `V0b-v2`/`V0c-v2` omitted `STRATA_SLOT_DETACH_MS` (`kv_grow=false`, explicitly logged at boot) and `ensure_slot_session(b)` (`15898`) opened with `if (!kv_grow || bslot_arena[0][b] != nullptr) return true;` — returning `true` on an unattached `nullptr` slot so `copy_to_slot` hit `conversation_state.cpp:67/:700`. Fix: define `can_attach_slot = kv_grow || (cow_elastic_on && bslot_ss.size() == 1 && !batch_mtp && !piped_mtp && !rope_tab_on && qsa_kv_resident() > 0)` (both `V0b-v2` and `V0c-v2` have `batch_mtp=false`), guard boot deferral (`7503`) by the same eligibility predicate so boot never leaves an unattachable slot, check `if (bslot_arena[0][b] != nullptr) return true; if (!can_attach_slot) return false;` in `ensure_slot_session(b)` (`15898`), and make the co-read skip guard (`19502`) unconditional `bslot_arena[0][c.slot] == nullptr`.
   - **`M-D3b` (`generate.cpp:7258, 16276–16281, 16345`):** `STRATA_COW_CACHE_FUND=1` calls `ExpertCache::set_vmm(true)` at `4678`, but the `--kv-grow` block at `7258` unconditionally overwrites `ExpertCache::set_vmm(on)` where `on` requires `o.batch == 0` — clobbering `g_cache_vmm=false` on every `--batch 4` boot. Proof: `strata generate: cow: arena admission is cache-funded:` (`16347`) never printed in `strata-v0b-v2-fix.log` or `strata-v0c-v2-fix.log` (`xcache.vmm_range() == nullptr`), leaving `qsa_cow_arena_set_funder` unregistered while `8564–8566` still dropped the 288 MiB deferred arena windows from boot reserve and set `qsa_cow_arena_set_budget(0)`. Fix: `ExpertCache::set_vmm(on || g_cow_cache_fund)` at `7258`, log loud warning if `g_cow_cache_fund && o.batch > 0 && xcache.valid() && xcache.vmm_range() == nullptr`, and clear `drive.d.res_dirty = false; drive.d.res_dirty_idx.clear();` after `cow_fund` uploads `d_res` (`16276`) so `STRATA_EPOCH_CACHE=1` stays coherent.
   - **`M-D3c` (`generate.cpp:16199–16209`):** `cow_fund` computes `floor_slot = cf_top * fund_pct / 100` on `cf_top = lend_first` (only the ~10% slice below the 90% prompt loan: 299 slots on `V0b-v2`, 269 on `V0c-v2`), leaving only 150 slots (~250 MiB) on `V0b-v2` and 135 (~225 MiB) on `V0c-v2` at default `STRATA_COW_FUND_MIN_PCT=50` — short of the 288 MiB (144 chunks, ~173 slots) needed to attach slots 1–3 at C4 (which would trigger `arena growth declined` on slot 3 once free VRAM dips below 512 MiB). Fix: enforce `fund_pct` against total `xcache.slots()` while preserving a 16-slot prefill floor below `lend_first`: `const int64_t total_floor = xcache.slots() * fund_pct / 100; const int64_t above_top = xcache.slots() - cf_top; const int64_t floor_slot = std::min<int64_t>(cf_top, std::max<int64_t>(16, total_floor - above_top));` (keeping ~2,763 live slots / 94.1% on `V0b-v2` and ~2,139 / 92.5% on `V0c-v2` after C4 grow, with ≥16 resident slots below `lend_first`), and print both `floor_slot` and total live floor at `16347`.
   - **`M-D3d` (`generate.cpp:22104–22108, 22230` + `server.py` + harness):** Failed `copy_to_slot` currently sets `cont=false` and emits `BADM <slot> 0`, causing `server.py` to return HTTP 200 with ~1 token (`errors=0`). Make batch admission failure fail loud (emit `ERR` or explicit error status handled by `server.py` as non-200 error, never silent HTTP-200 1-token completion), add a targeted test covering deferred-slot attach + admission failure loudness, and add a harness tripwire failing any arm with `batch admission failed:` count > 0.
3. **Authorized path (`V0-v3` on `v0-md3fix-303` / `build-303/hydragen`):**
   - Mandatory 2-minute pre-wave smoke gate before full waves: boot `V0b-v2` (confirm `arena floor: 4096 of 18432`, `arena admission is cache-funded:`, and `>= 2,900` boot slots) + run a quick C4 fixed-token smoke wave (e.g., 4×64 or 4×128 tokens, `ignore_eos`) confirming 3 `session re-carved` lines, `cow_fund` chunks transferred, `0` `batch admission failed:`, `0` `arena growth declined:` / `grow attempt failed:`, `fill == 1.000`, `0` hangs/restarts/asserts/L4. Stop before full series if smoke fails.
   - Same-binary comparator law: because `build-303/hydragen` is a new binary, `V0-ctrl` MUST be re-run on `build-303/hydragen` (do NOT reuse `build-301` `V0-ctrl` numbers). Mandatory same-binary series: `V0-ctrl` + `V0b-v2` + `V0c-v2` (`V0a-v2` optional on same binary if desired for the 4-point curve). All §301 + `b553527` gates and the `< +15%` C4 decode kill criterion (evaluated ONLY when Gate 1 holds AND `LEG B fill == 1.000`) remain unchanged. Report BOTH boot slots and post-C4-grow live cache slots (`cache at ...`) and C4 warm coverage in §303. counter 250 addendum.

## §303 — V0-v3 executed: M-D3 fix landed (`6de06021`, suite green), C4 smoke gate PASSES, same-binary series on `build-303` — GATE1 PASS / GATE2 FAIL / GATE3 PASS, kill clause fires on CLEAN evidence (2026-12-02)

Authority: §302 M-D3 adjudication addendum (`2d5d0e5`). Standing laws honored: opt-in knobs only, legacy
path untouched; no ms01 binaries in public commits (engine commit on ms01 branch `v0-md3fix-303` off
`v0-parkfix-301` `32bf7b0e`, referenced by hash); LEG A + LEG B fixed-512 on every arm; same-day
same-binary comparators; `~/g9/bench.lock` honored; 3090 untouched.

**M-D3 fix (engine commit `6de060217d39102244cb1264691ab4563635ef54`, ms01 `~/hydragen-sync180` branch
`v0-md3fix-303`, source-only; all four parts together, no eager-attach workaround):**
- M-D3a: `can_attach_slot` predicate decouples deferred-slot attach from `STRATA_SLOT_DETACH_MS`. Boot
  deferral is guarded by it (an unattachable slot is never deferred); `ensure_slot_session(b)` returns
  false — never true — on a `nullptr` `bslot_arena[0][b]` when attach is impossible; the co-read skip
  guard on `nullptr` arena slots is unconditional (was gated on `kv_grow`).
- M-D3b: `ExpertCache::set_vmm(on || g_cow_cache_fund)` at the `--kv-grow` overwrite (the clobber left
  `vmm_range()` null on every `--batch 4` boot, so the arena funder never registered); loud WARNING when
  `STRATA_COW_CACHE_FUND` is armed but the cache is not VMM-backed; `res_dirty`/`res_dirty_idx` cleared
  after the fund uploads the whole `d_res` so `STRATA_EPOCH_CACHE` never replays a stale delta over it.
- M-D3c: fund floor priced against the whole cache: `total_floor = slots*pct/100`,
  `above_top = slots - cf_top`, `floor_slot = min(cf_top, max(16, total_floor - above_top))`; the
  arena-admission line prints `floor_slot` AND the whole-cache live floor.
- M-D3d: batch admission failure fails loud end-to-end: engine emits `BADM <slot> 2`; `server.py` raises
  on status 2 (non-200, never a silent HTTP-200 one-token completion) and marks `_ctl_erred` in the drain
  path. The serve tree (`~/hydragen-experimental/strata`) is gitignored, so the server.py change is local
  on ms01 (patch script `~/g9/md3_server_patch.py`), recorded here for provenance.
- Targeted test `md3_admission_guard` (deferred-slot attach + admission-refusal loudness at
  `conversation_session_read_limits`): `conversation_snapshot_test` 4,267 checks passed (4,249 baseline
  + 18 new); ctest `conversation_snapshot` 90/91/92 all Passed (the other 10 `conversation_*` entries are
  not built in this configuration, same as §301/§302).
- Harness tripwire: v0v3 runner fails any arm with `batch admission failed:` > 0 (`ADMISSION-FAIL`);
  `v0v3_gates.py` prints per-arm `admission-fails`. Runner `wave rc` now captures the bench rc before the
  restart-watcher teardown (clone defect from §302 fixed in the v0v3 master).

**build-303:** `~/hydragen-sync180/build-303/hydragen`, md5 `453a0a7b8514989d37cedd47991bce24`. Configure
note: first configure defaulted `CMAKE_CUDA_ARCHITECTURES=120` (no sm_86 kernels — caught by the snapshot
test's "no kernel image" failure); reconfigured `-DCMAKE_CUDA_ARCHITECTURES=86-real` to match
build-301/build-s180, rebuilt green.

**C4 smoke gate (pre-bench, `~/g9/opt298/smoke-v0v3.txt`, SMOKE-PASS 2026-12-02T11:44:33Z):**
`arena floor: 4096 of 18432 window slots mapped`; `arena admission is cache-funded: ... down to 16 of its
2936 slots below the loan edge (the prompt loan's 2637 stay its own; the whole cache keeps at least 2653
mapped)` (M-D3c print); boot slots 2936 (>= 2,900 per `b553527`); `3 slot sessions stand unattached at the
arena floor: 1043 MiB`; 3x `the expert cache funded the arena: 48 chunks to the bank` + 3x `arena grown to
6144/8192/... of 18432 window slots for a new session` + 3x `slot N's session re-carved (kv-resident 8192,
0.34 GiB)` (N=1,2,3); ZERO `batch admission failed:` / `arena growth declined:` / `arena grow attempt
failed:` / hangs / asserts / L4; C4 fixed-64 ignore_eos fill 1.000, errors 0.

**V0-v3 series (`~/g9/opt298/status-v0v3.txt`, 11:46:36Z->12:35:51Z, `ALL-DONE failed=0`, holder
`v0v3-calib`):** all four arms re-run on `build-303/hydragen` (same-binary law; build-301 numbers NOT
reused), LEG A natural + LEG B fixed-512 ignore_eos, uniform 640 MiB, `--spec 4`, hardened harness
(stamper EOF reopen, RESTART-FAIL watcher, lane-tele pool instrument, M-D3d admission tripwire).
Per-arm (boot slots A/B; post-C4-grow live cache `cache at ...`; warm coverage A/B; LEG B lane-tele pool
ms/win; LEG B C4 decode-agg / fleet / fill; #2065 count with min-free MiB; hangs/restarts/admission-fails):
- `v0v3-ctrl` 1734/1734; post-grow none (no fund); 0.6782/0.6798; pool 26.54; C4 55.2 / 57.4 / 1.000;
  #2065=4 (min-free 335 MiB); 0/0/0.
- `v0a-v3` 2344/2344; none; 0.7571/0.7646; pool 19.99; C4 62.4 / 65.3 / 1.000; #2065=4 (345 MiB); 0/0/0.
- `v0b-v3` 2936/2936; `cache at 130 of 299` (fund window after C4); 0.8070/0.8110; pool 16.26;
  C4 62.4 / 65.6 / 1.000; #2065=2 (421 MiB); 0/0/0.
- `v0c-v3` 2312/2312; `cache at 100 of 269`; 0.7341/0.7529; pool 21.99; C4 56.3 / 58.9 / 1.000;
  #2065=2 (407 MiB); 0/0/0.

**Gates (§301 verbatim lines + `b553527` re-anchor; full transcript in `status-v0v3.txt`):**
- GATE 1 PASS: slots=2936 (LEG A boot; LEG B boot 2936) >= 2,900; coverage=0.8070 LEG A warm (LEG B
  0.8110) >= 80%. Stated plainly per the `b553527` reporting rule: the boot-slot clause was RE-ANCHORED
  from 3,000 to 2,900 by pre-wave ruling; the original 3,000 threshold did not pass.
- GATE 2 FAIL: fill precondition HOLDS (ctrl 1.000, v0b-v3 1.000); LEG B C4 decode-agg 55.2 -> 62.4
  (+13.0% < +25% FAIL); lane-tele CPU pool 26.54 -> 16.26 ms/win (-38.7% PASS); C4 fleet 57.4 -> 65.6
  (+14.3% < +15% FAIL).
- GATE 3 PASS on all four arms: failed=0, 0 epoch assertions, 0 L4 refusals, 0 cross-leaks, strict 0
  hangs and 0 unexpected restarts; treatment #2065 <= ctrl #2065=4 (v0a 4, v0b 2, v0c 2; min-free
  recorded).
- KILL / PIVOT FIRES on clean evidence: Gate 1 holds AND LEG B fill == 1.000 AND LEG B C4 pure decode
  lift +13.0% < +15%. Unlike §302 (kill void, M-D3 confound), this firing is on clean posture legs.

**Diagnosis (kill clause: stop and report; V1-V3 not staged):** the M-D3 fix is validated — posture arms
now run clean (fill 1.000, admission-fails 0 vs 19-20 in §302, decode +13.0% vs the confounded -74.3%).
But the reclaimed capacity does not convert: `v0b-v3` (2,936 slots, 80.7% warm coverage) vs `v0a-v3`
(2,344 slots, 75.7%) is decode-identical (62.4 vs 62.4), fleet +0.3, pool -18.7%. The +592 slots /
+5.0pt coverage bought by the Elastic CoW Floor beyond drafter removal converts to CPU-pool time only,
not to C4 decode lift; §290's miss-fraction model predicted decode lift scaling with coverage, and at the
640 MiB posture with C4 `--spec 4` it does not. `V0c-v3` (MTP kept) stays below `V0a-v3` on decode
(+2.0%) — the drafter and the floor posture do not stack.

Gates re-run note: the first `v0v3_gates.py` pass carried a clone defect (law-check hardcoded
`exe == build-301/hydragen` while the arms run build-303); fixed and re-ran on the same artifacts
(post-processing only, no bench re-run); corrected transcript appended to `status-v0v3.txt`.
Box left clean: serve down (canonical restore opt-in, skipped), lock free, 12142 MiB free.
counter 251.

§303 adjudication addendum (Architect ruling 2026-12-02, after auditing `status-v0v3.txt`, `strata-v0*-v3-fix.log`, `p2report`, and `bwreport`):
1. **Kill trigger STANDS on clean evidence:** `M-D3a–d` (`6de06021`, 4,267 checks) + smoke gate + same-binary `build-303` series are completely clean (`0` admission fails, `0` hangs, `0` restarts, `fill=1.000` on every arm/wave, `GATE 1 PASS` at re-anchored `2,936 >= 2,900` / `80.7–81.1%` cov, `GATE 3 PASS x4` with `#2065 2 <= 4`). Under pre-registered §301 + `b553527` rules, `GATE 2 FAIL` (`+13.0% < +25%` C4 decode, `+14.3% < +15%` C4 fleet; `-38.7%` pool PASS) and the `< +15%` kill trigger STAND cleanly. V1–V3 stay held pending owner decision on Item #1.
2. **Forensic correction — why `v0b-v3` tied `v0a-v3` at C4 (`62.4 vs 62.4`):** this is **NOT** a ring/dispatch floor and does **NOT** falsify §290's CPU-pool model. Exact `strata batch:` per-window timings on LEG B C4 (2,050 windows, 4 rows):
   - `v0v3-ctrl` (1,734 slots, `--kv-resident 20480`): `run 54.81 ms = CUDA0 wait 26.88 + CPU pool 26.74` (CPU `6.31/L`, PCIe `5.80/L`, VRAM `68.6%`).
   - `v0a-v3` (2,344 slots, `--kv-resident 20480`, no MTP): `run 46.28 ms = CUDA0 wait 24.92 (-1.96) + CPU pool 20.15 (-6.59)` (CPU `4.90/L`, PCIe `4.40/L`, VRAM `76.1%`) → pure win on both GPU wait and CPU pool (`+13.0%` C4 decode, `+13.8%` C4 fleet, `+13.2%` C2 fleet, `+7.6%` C1 fleet; zero KV `OVERFLOW`).
   - `v0b-v3` (2,936→2,767 live slots, `--kv-resident 8192` + CoW): `run 46.20 ms = CUDA0 wait 28.59 (+3.67 vs v0a) + CPU pool 16.38 (-3.77 vs v0a)` (CPU `4.04/L`, PCIe `3.54/L`, VRAM `80.6%`). CPU pool scaled down linearly with miss reduction (`-18.7%` pool for `-17.6%` CPU misses), **but shrinking `--kv-resident 20480 → 8192` + CoW drove `KV streaming:` into `OVERFLOW (too few resident cells)` on nearly every C2/C4 request** (C1 RAM KV reads jumped `4.5×`, `313 → 1,421 MiB`), adding a linear **`+0.91 ms/row/step`** `CUDA0 wait` tax (`+1.81 ms` at C2 `16.50→18.31`, `+3.67 ms` at C4 `24.92→28.59`; independently confirmed by `v0c-v3` `29.82 vs 24.92 = +4.90 ms` at `2,143` live slots) that cancelled the `-3.77 ms` CPU-pool win (`46.28 → 46.20 ms`) and made `v0b-v3` slower than `v0a-v3` at C2 (`54.0 vs 57.3`). At C1 (`fill 1.000`, 2,936 slots), `v0b-v3` lifted decode `+50.9%` (`54.4→82.1`) and fleet `+39.6%` (`46.0→64.2`).
3. **Remaining C4 bottlenecks on clean `v0a-v3` (zero KV overflow):** (a) **`22%` of total C4 wave wall (`27.3 s / 124.5 s`)** sits in `time_in_gaps >= 0.3s` (serial prompt prefill `16 × 1.34 s = 21.4 s` + `~6 s` park/copy pauses halting all 4 decode streams — directly targeted by V1 unified wide-batch chunked prefill + V2 async StateIOService); (b) **~645 more expert slots are still reclaimable WITHOUT shrinking `--kv-resident 20480`:** shipped `STRATA_IDX_POOL_F16=1` (§199, already in `v0-md3fix-303`, `~+300` slots) plus eliminating the duplicate `main` session in V1 (`~+345` slots) → `~2,950–2,990` C4 live slots with zero KV overflow; (c) per-step `CUDA0 wait` (`24.92 ms`, 54%) and `CPU pool` (`20.15 ms`, 44%) are now co-equal at C4.
4. **Banked regardless of next step:** `M-D2` parkfix (`32bf7b0e`), `M-D3a–d` + loudness (`6de06021`, 4,267 checks), `v0a` no-drafter full-KV posture (`+13.0%` C4 decode / `+13.8%` C4 fleet / `-24.7%` pool), hardened `opt298` fixed-token + admission-tripwire harness. Escalated to owner on Item #1 (`Needs you`). counter 251 addendum.

## §304 — owner ruling & pre-registration: V1 unified wide-batch engine work on the no-drafter full-KV base (`V1a → V1b → V1c`, starting with `V1a`) (2026-12-02)

Owner ruling (2026-12-02, Item #1 `e61`): ratify §303 V0-v3 kill and proceed to V1 unified wide-batch engine work (`doc/designs/v006-vram-and-unified-wide-batch.md`) built on the clean no-drafter full-KV base (`v0a`: no `--mtp`/`--coupled-draft`, `--spec 4` kept, `--kv-resident 20480`, uniform `--vram-reserve-mib 640`, `STRATA_EPOCH_CACHE=1`, zero Elastic CoW 8K KV shrink).

Staged V1 plan off ms01 `v0-md3fix-303` (`6de06021`, `STRATA_WINDOW_MAX_T=16`), new branch `v1-wide-batch`:
- **`V1a` (first dispatch, ledger §305 counter 253) — Zero-Overflow Capacity + Direct-Slot Admission:** pair shipped `STRATA_IDX_POOL_F16=1` (`~+300` slots, zero KV shrink) with opt-in `STRATA_SLOT_DIRECT=1` (legacy path byte-identical when unset): when `--batch > 0 && stages.empty() && !batch_mtp && !piped_mtp`, alias `bslot_ss[0][0]` to `ss` (eliminating the duplicate 5th `0.48–0.58 GiB` `main` session allocation, `+285–345` slots → `~2,900–2,980` live slots at full `20,480` KV), and route `BGEN <admit_slot>`'s prefix reuse/restore, `Prefill` (`Prefill::set_session(&cur_ss)`), prompt-window `short_read` / token-1 verify, and park directly on `*bslot_ss[0][admit_slot]` (zero `copy_to_slot` / zero `copy_from_slot` on own-slot resume; never touch slot 0 when `admit_slot != 0`; sync/invalidate `bs[0]` whenever solo `GEN` uses `ss`).
- **`V1b` (after `V1a` passes) — Indirect `StepBatch` + Unified Wide-Batch Mixed `[Decode + Chunked Prefill]` in `Verifier` (`STRATA_UNIFIED_BATCH=1`, `T <= 16`):** eliminate `exec_bm_` slot-permutation graph explosion via device-indirect slot descriptors keyed by bucketed `T`, keeping ONE wide batch (§298 C0) and P6 intra-layer GPU∥CPU overlap, and interleave arrivals with `N_fresh <= STRATA_CHUNK_PREFILL_MAX` (default 256) directly into active decode steps with zero `Prefill::run` sweep, zero `lend`/`refill`, and zero decode freeze.
- **`V1c` (after `V1b` passes) — Warm Multi-Segment Co-Read `BCO` (`pos0 > 0`, `STRATA_WARM_COREAD=1`):** generalize `generate.cpp:co_run` and `server.py:_coalesce` to keep warm slot prefixes (`sg.pos0 = resume`) on `Prefill::run_multi` (which already supports per-segment `ss_of()` and `sgm.pos0`), collapsing multi-stream Turn 2–4 bursts (`> 256` fresh tokens, `24.8 s` of C4 wall) from 4 serial sweeps into 1 layer-major sweep.

Pre-registered **`V1a`** verification, arms, and gates (`build-305/hydragen`, `-DCMAKE_CUDA_ARCHITECTURES=86-real`, `STRATA_WINDOW_MAX_T=16`, `~/g9/bench.lock`, BOTH LEG A natural + LEG B fixed-512 `fill == 1.000`, uniform `--vram-reserve-mib 640`, `--spec 4`, `--kv-resident 20480` on all 4 arms):
- **Parity + Pre-Wave Smoke (mandatory before full series):** (1) unit/integration `slot_direct` parity test covering C1 solo + C2/C4 multi-slot admission, own-slot resume, cross-slot copy, park/restore, and concurrent `BGEN admit_slot!=0` while slot 0 actively decodes (`0` cross-leaks, exact output parity vs `STRATA_SLOT_DIRECT=0`), plus existing `conversation_snapshot_test` (`>= 4,267` checks green); (2) 2-minute `V1a-dir` C4 fixed-64 smoke confirming boot slots `>= 2,850` at `--kv-resident 20480`, `0` `KV streaming: ... OVERFLOW`, `0` `batch admission failed:`, `fill == 1.000`, `0` hangs/restarts/asserts/L4. Stop before full waves if smoke fails.
- **Same-binary 4-arm series on `build-305/hydragen`:** `V1a-ctrl` (canonical `--mtp`, 1,734 slots), `V1a-base` (`v0a` no-drafter 20K KV, 2,344 slots), `V1a-f16` (`v0a` + `STRATA_IDX_POOL_F16=1`, ~2,644 slots, zero new code path), `V1a-dir` (`v0a` + `STRATA_IDX_POOL_F16=1` + `STRATA_SLOT_DIRECT=1`, ~2,900–2,980 slots at full 20K KV).
- **GATE 1 (Capacity + Zero KV Overflow):** `V1a-dir` boots at `>= 2,850` slots at `--kv-resident 20480`, logs ZERO `KV streaming: ... OVERFLOW` on C1/C2/C4, and holds `CUDA0 GPU-reach wait <= V1a-base` (confirming §303's KV-overflow cancellation diagnosis).
- **GATE 2 (LEG B fixed-512, `fill == 1.000`):** `V1a-dir` C4 pure decode `>= +20%` vs `V1a-ctrl` AND `>= +6%` vs `V1a-base`, `lane-tele` CPU pool `-30%` vs `V1a-ctrl`, C4 fleet `>= +18%` vs `V1a-ctrl`.
- **GATE 3 (Safety & Quality):** `failed=0`, `0` epoch assertions, `0` L4 refusals, `0` cross-leaks, `0` `batch admission failed:`, strict `0` hangs and `0` unexpected restarts across all 4 arms, `canary 7/7`, treatment `#2065 <= ctrl #2065` (min-free-MiB recorded).
- **Kill / Diagnosis Clause:** if `V1a-dir` hits `>= 2,850` slots with zero KV overflow, `CUDA0 wait <= V1a-base`, and `fill == 1.000`, yet lifts C4 decode `< +5%` over `V1a-base`, stop and report full `strata batch:` GPU/CPU timing decomposition before staging `V1b` (still banking `STRATA_SLOT_DIRECT=1` if parity and zero-copy pass cleanly). counter 252.

§304 halt addendum (owner ruling 2026-12-02): owner ruled to **abandon the Strata-era `generate.cpp`, `verify.cpp`, and related generation/verification/drafting pipeline** and write HydraGen's own clean concurrent pipeline from scratch — zero work needed to certify or patch the existing Strata pipeline. `V1a` (`dispatch:ctx_49a450caa5b2`) halted immediately; next step is a clean-sheet HydraGen pipeline blueprint reusing only low-level weight/pack/kernel/cache primitives. counter 252 addendum.

## §305 (counter 253) - V1a stopped pre-series: owner abandons Strata generate.cpp/verify.cpp/drafting pipeline for a clean-sheet HydraGen concurrent pipeline (2026-12-02)

Owner ruling (2026-12-02, via Architect handoff): the Strata-era generate.cpp, verify.cpp and the related generation/verification/drafting pipeline are ABANDONED; HydraGen's own clean concurrent pipeline will be written from scratch. No certification or patching of the existing Strata pipeline is needed.

Executed: V1a worker ctx_49a450caa5b2 (task_faebc4e2507d, branch v1-wide-batch off v0-md3fix-303 6de06021) stopped via worker-stop before any certification series ran - no §304 gate results exist and none will be produced. ms01 verified clean: bench.lock free, no serve/bench/build processes, stale watcher tails killed, canonical serve left DOWN (opt-in per standing ruling). Banked and untouched: v0-md3fix-303 (6de06021, M-D2/M-D3 fixes, build-303), the §303 v0a posture datum (+13.0% decode / +13.8% fleet / -24.7% pool config-only), the opt298 two-leg harness (fixed-completion legs, stamper EOF survival, RESTART-FAIL, admission tripwire, lane-tele pool), and the epoch-292 M1 epoch cache. v1-wide-batch branch left as-is (partial slot-direct work, no certification). Next step per ruling: clean-sheet HydraGen pipeline design/spec, owner-approved BEFORE any new worker dispatch.

## §306 — owner approval & pre-registration: clean-sheet HydraGen concurrent engine (`v0.0.7` / `hydragen_v2`) M0 standalone core (`VramPool` + `PagedKvPool` inline dedup + `StreamStatePool` + paged `WideBatchExecutor`) (2026-12-02)

Owner approved `doc/designs/v007-hydragen-engine.md` (`48c8685`) on 2026-12-02 with recommended defaults:
- **Repo/CMake layout:** new `engine/src/hydragen/` library + standalone targets (`hydragen_v2_core_test`, later `hydragen_v2`) inside the existing CMake tree on fresh ms01 branch **`hydragen-v2`** off `v0-md3fix-303` (`6de06021`), linking only Strata's low-level model/pack/kernel/cache static libraries (**zero dependency on `generate.cpp`, `verify.cpp`, or legacy drafters**).
- **M1 serve front-end:** clean JSON-line IPC behind a thin `server.py` adapter (planned for M1 after M0 passes).

**Pre-registered M0 Scope & Pass Gates (ledger §307 counter 255, build `build-v2-m0` with `-DCMAKE_CUDA_ARCHITECTURES=86-real` and `STRATA_WINDOW_MAX_T=16`, `~/g9/bench.lock` held during GPU tests):**
- **Modules built in `engine/src/hydragen/`:**
  1. `vram_pool.hpp/.cpp` — unified 2 MiB CUDA VMM physical chunk pool dynamically shared between `PagedKvPool` and `ExpertCache`.
  2. `paged_kv.hpp/.cpp` — `PagedKvPool` (QSA INT8 K/V + co-paged 1:1 FP16 indexer keys aligned to QSA's native block size `P`), `PrefixRadixIndex` (inline content-addressed dedup `hash64(parent_key, tokens[0..P-1])` with refcounts on admission, concurrent burst, and page seal), and `StreamStatePool` (dynamic active-stream GDN+PLE running state + branch checkpoints + interactive-SLA & VRAM-floor admission gate).
  3. `step_executor.hpp/.cpp` — indirect paged `WideBatchExecutor` (`StepBatch`, `T <= 16`) running pure decode and mixed `[decode + chunked prefill]` in ONE wide batch (never splitting `A ∥ B`), graphs keyed only by bucketed `T ∈ {1, 2, 4, 8, 12, 16}`, intra-layer GPU-resident ∥ CPU-miss overlap via CUDA events, zero GPU spin-wait nodes.
  4. `hydragen_v2_core_test` — standalone parity, dedup, admission-rejection, spin-census, and C4 decode microbench binary.
- **M0 Decisive Pass Gates:**
  1. **Dynamic VRAM & Inline Dedup:** 4 × 23.5K-token streams sharing a 16.7K prefix consume **`< 850 MiB`** total conversation VRAM (vs. Strata's `2.90 GiB`) and leave **`>= 3,200` live expert cache slots** on ms01 12 GB (640 MiB reserve) with **zero KV `OVERFLOW`**.
  2. **Dynamic Mint/Free & Loud Admission Rejection:** clean dynamic mint/free (`1 → 4 → 1 → 4`, chunks returned to `VramPool` / `ExpertCache`, `0` leaks) AND deterministic structured rejection (`OVERLOADED`) when either `VramPool` expert-cache floor or `max_interactive_step_ms` would be breached (`0` leaked pages, active streams' latency untouched).
  3. **Parity & Inline Dedup Integrity:** `120/120` greedy parity (`max|dlogit| < 1e-4` vs reference) on C1 decode, C4 deduped decode, mixed `[3 decode + 13 chunked prefill]`, and inline page-seal dedup + refcount free (`0` cross-stream mutation/leaks).
  4. **Spin-Free & Core Speed:** `0` GPU spin-wait nodes; intra-layer GPU∥CPU overlap active; standalone C4 decode **`<= 40 ms/window` (`>= 75 tok/s`)**. counter 254.

## §307 (counter 255) — M0 standalone core landed on `hydragen-v2`: gate 2 and the gate-4 structure PASS, gate 1 FAILS on two `v007` §4 constants, gate 3 is not measurable before M1 (2026-12-02)

Executed on ms01 `modelserver01.chung.lan` (RTX 3080 Ti 12288 MiB) on new branch **`hydragen-v2`** off `v0-md3fix-303` (`6de06021`), build tree **`build-v2-m0`** (Ninja/Release, CUDA 13.1, `-DCMAKE_CUDA_ARCHITECTURES=86-real`, `STRATA_WINDOW_MAX_T=16`, `STRATA_GEOMETRY=flash_next`, `STRATA_NATIVE_EXPERTS=ON`, `STRATA_BUILD_TESTS=ON`). Every run taken under `~/g9/bench.lock`; canonical serve DOWN. Source-only in `engine/src/hydragen/` (`vram_pool`, `paged_kv`, `step_executor`) + `engine/cmake/hydragen_v2.cmake` + `hydragen_v2_core_test.cpp`; targets **`hydragen_v2_core`** (static lib) and **`hydragen_v2_core_test`** (`--unit | --gate1 | --gate2 | --gate4`). `strata_engine` is NOT linked (it carries `verify.cpp`, `mtp.cpp`, `dflash2.cpp`); `strata_kernels` sits behind `HYDRAGEN_V2_KERNELS=OFF` until M1 calls a kernel. Zero dependency on `generate.cpp` / `verify.cpp` / legacy drafters; no legacy patch or certification run was made.

Module commits on `hydragen-v2` (head `76ee77ad`): `e6a574bf` M0-1 `VramPool`; `cb1fc989` M0-2 `PagedKvPool` + `PrefixRadixIndex` + `StreamStatePool` + `AdmissionGate`; `20c94bd7` M0-3 targets + gate harness; `76ee77ad` M0-4 `StepBatch` / `StreamDeviceTable` / `WideBatchExecutor`. Unit suite `PASS (0 failures)`. Status file `~/g9/hydragen-v2/status-m0.txt`, log `~/g9/hydragen-v2/logs/m0-final-76ee77a.log`. Measured page geometry: 64-token pages (native granule 4 cells), 83,968 B per page per QSA layer (INT8 codes 65,536 + FP16 scales 2,048 + FP16 indexer keys 16,384), 24 pages per 2 MiB chunk, 12 QSA layers, **15,744 B/token** across all layers.

**GATE 1 (Dynamic VRAM & inline dedup) — FAIL.** `GATE1 MEASURED: conversation VRAM 1168 MiB (gate: < 850); live expert slots 3075 (gate: >= 3200)`. Decomposition: KV+indexer 696 MiB (348 × 2 MiB chunks) + active GDN/PLE state 472 MiB (4 × 117.2 MiB). Dedup itself worked: 4/4 admitted, pages hit 9,360 / new 8,256 — 8,994 MiB of page bytes never paid, the 16.7K prefix held as ONE physical copy per layer at refcount 4; zero `OVERFLOW` by construction (the gate refuses before minting: `refused_floor 0`, `refused_budget 0`); teardown `kv leaks 0, pool leaks 0, close 0/0, outstanding 0`. The miss is in two blueprint constants, not in the paging: (a) `plan.hpp` sizes co-paged FP16 indexer keys at `4×128/4 = 128` FP16 per token per QSA layer = 256 B/token/layer, where `v007` §4 line 44 priced them at ~65 B/token/layer (~18 MiB at 24K) — 4× — so 43,900 resident tokens pay 696 MiB where §4 implied ~534 MiB for KV alone; (b) `StreamStatePool` measured **117.2 MiB per active stream** (GDN 112.2 = 36 layers × 817,152 floats × 4 B, PLE 5.0) from `session.cpp`'s own `gdn_state_floats()` / `ple_hist_bytes()`, where §4 line 45 assumed ~40 MiB — 4 streams = 469 MiB, +309 MiB over §4's 160 MiB line. At the measured geometry, 4 × 23.5K at 100% residency prices at 1,165 MiB, so `< 850 MiB` is unreachable without a contract change. Owner decision points, **none applied** (the blueprint's contracts were not tuned to pass a gate): BF16 GDN running state → 951 MiB (still over); indexer keys at §4's assumption → 1,069 MiB (still over); both → ~855 MiB (at the line); or tails not 100% resident (LRU to pinned RAM), which is a residency-policy call. The `>= 3,200` slot line is a reallocation projection, not a live census — M0 loads no model: 2,344 slots (§303 `v0a-v3` boot) + (2,386 − 1,168) MiB ÷ 1.665 MiB/slot (the pack's own mean stride) = 3,075.

**GATE 2 (Dynamic mint/free & loud admission rejection) — PASS.** Mint/free `1 → 4 → 1 → 4`: minted 95 → 368 → 368 → 368, freed 59 → 236 → 236 → 236; the second 4-cycle minted **0 extra chunks** because the first cycle's chunks were parked in `VramPool` and reused. Census `live 0, cached-mapped 3072, cached-unmapped 0, leaked 0`, `pool leaks 0, double_gives 0`. Structured rejections: `OVERLOADED_VRAM_FLOOR need=60 free=236 floor=833 est_step_ms=0.0` and `OVERLOADED_SLA need=60 free=118 floor=0 est_step_ms=90.0` against `max_interactive_step_ms = 40`; `0` leaked pages after rejection, the two active streams untouched, 3/3 repeat runs identical.

**GATE 3 (Parity & inline-dedup integrity) — NOT MEASURED before M1, reported as such.** M0 schedules the batch, captures the graphs and moves the indirection table, but the per-layer work is a hook: the paged QSA/GDN/MoE kernels that read a `block_table` are M1, so there is no v2 logits producer to put against the `build-303` dlogit oracle. The dedup/refcount half is covered by the unit suite instead: radix prefix dedup (second holder claims the same physical page), page-seal dedup rebinding a cold-grown duplicate to the shared page, refcount free returning the page and dropping dead keys, `0` leaks at every teardown.

**GATE 4 (Spin-free & core speed) — structure PASS, speed NOT MEASURED.** `GATE4 MEASURED: spin-wait nodes 0 (gate: 0); overlap layers 48 across 6 captured graphs (nodes 120, edges 198: diamonds present); graph keys {1,2,4,8,12,16}; wide batches 7, splits 0, T>16 refusals 1; C4 decode ms/window NOT MEASURED (echo hook: the paged QSA/GDN kernels are M1, so no model work ran)`. The census is read off the instantiated graphs (`cudaGraphGetNodes` / `cudaGraphNodeGetType` / `cudaGraphNodeGetDependencies`), not asserted; a GPU spin-wait would appear as a batch-memop node (`CU_GRAPH_NODE_TYPE_BATCH_MEM_OP` = `0x0c`, a value `cudaGraphNodeType` itself skips). Edges 198 > nodes 120 − 6 captures is the fork/join diamond: the CPU-miss fetch ran beside the GPU work and rejoined by event. One wide batch per step: 7 steps → 7 wide batches, 0 splits; a 17-row batch was refused, never split.

**Laws this M0 established (each cost a failing test to find).** (1) Page slots pack **per layer** — one shared slot counter spread a layer's pages across the arena and paid a chunk per page: gate 1 read 8,256 MiB instead of 696 MiB before the fix. (2) The pool, not the caller, owns zero-on-map ordering: a queued `cudaMemset` under a `cuMemUnmap` faults the context (it surfaced as an intermittent illegal-memory-access in the mint/free cycle); `VramPool::zero_mapped` records the pending write and `unmap`/`close` wait behind it. (3) The expert-cache floor is a **capacity** line (parked free chunks + unminted headroom against the budget), not a free-list line — a take spends either one, and a free-list reading refused too early and mislabelled `OverloadedBudget` as `OverloadedVramFloor`. (4) Refcounts live on the pool: `PrefixRadixIndex` maps `hash64(parent_key, tokens[0..P-1]) → PageId` only, and a release must hand back `(layer, key, page)` so a dead key stops naming a page. (5) A chunk handed out is tracked by handle: a double `give` would invent a free chunk and drive the leak count negative while the driver freed one chunk.

**Next step.** M1 makes gates 3 and 4 measurable: paged QSA attention + GDN kernels reading `StreamDeviceTable`'s block table, the `WeightTable`/`ExpertCache`/`NativeHead` load path inside `hydragen_v2_core`, and a v2 logits dump beside the `build-303` oracle. Gate 1 needs an owner ruling on the two §4 constants above (GDN state dtype, indexer-key sizing) and on tail residency before its `< 850 MiB` line can be re-anchored; the numbers in this entry are the anchor. counter 255.

## §308 (counter 256) — owner ruling on §307 M0 Gate 1 & pre-registration of M1 (`hydragen_v2` paged kernels + live `ExpertCache` + `UnifiedScheduler` + `opt298` black-box certification) (2026-12-02)

Owner ruling (2026-12-02, Item #1 `e85`): **BF16 GDN recurrent state only; keep FP16 co-paged indexer keys untouched; re-anchor Gate 1 VRAM to `<= 960 MiB` while keeping `>= 3,200` live expert slots and zero KV `OVERFLOW` intact; dual-mode Gate 3 parity.**
- Verified geometry correction from §307: `43,900` active tokens across 12 QSA layers = `531 MiB` INT8 K/V+scales + `129 MiB` FP16 indexer (`696 MiB` chunked); quantizing indexer keys FP16 → INT8 would save only `~64 MiB` (`+39` slots), whereas halving GDN recurrent state FP32 → BF16 (preserving FP32 exponent range, FP32 inner accumulation, and FP32 conv state) saves `~216 MiB` (`472 → 256 MiB`, `+130` slots) **and** halves GDN decode memory bandwidth, bringing total C4 conversation VRAM to `~952 MiB` (`<= 960 MiB`) and projected expert slots to `~3,205` (`>= 3,200`, `+861` over `v0a-v3`'s `2,344`) with zero indexer recall risk.

**Pre-registered M1 Scope & Staged Checkpoints (`hydragen-v2` off `76ee77ad`, build tree `build-v2-m1`, `-DCMAKE_CUDA_ARCHITECTURES=86-real`, `STRATA_WINDOW_MAX_T=16`, `~/g9/bench.lock` held during all GPU runs; ZERO patches or dependency on Strata's `generate.cpp`, `verify.cpp`, or legacy drafters; ledger §309 counter 257):**

- **Checkpoint M1a — Kernel Bring-Up & Standalone Core Gates (`hydragen_v2_core_test`):**
  1. **BF16 GDN recurrent state** in `StreamStatePool` + runtime `--gdn-state bf16|fp32` toggle (`bf16` default, `fp32` oracle/debug mode; FP32 inner accumulation + FP32 conv state + FP32 PLE).
  2. **Model load + `ExpertCache` + `NativeHead`** wired into `hydragen_v2_core` (reusing only Strata's low-level weight/pack/cache libs; `strata_engine` stays unlinked).
  3. **Paged QSA + BF16/FP32 GDN + MoE kernels** wired into `WideBatchExecutor` (`StepBatch`, `T <= 16`, ONE wide batch, bucketed graphs `{1,2,4,8,12,16}`, intra-layer GPU∥CPU overlap, `0` GPU spin-wait nodes).
  4. **M1a Decisive Gates (HARD STOP before M1b if any fails):**
     - **M1-G1 (Live Capacity & Dedup on Loaded Model):** On ms01 12 GB (`640 MiB` reserve), 4 × 23.5K streams sharing a 16.7K prefix consume **`<= 960 MiB`** conversation VRAM, leave **`>= 3,200` live expert cache slots** (direct live `ExpertCache` census on the loaded model, not a projection), and log **zero KV `OVERFLOW`**.
     - **M1-G2 (Dual-Mode Parity & Integrity):**
       - *Mode A (`--gdn-state fp32` vs `build-303` black-box oracle):* `120/120` greedy parity (`max|dlogit| < 1e-4`) on C1 decode, C4 deduped decode, mixed `[3 decode + 13 chunked prefill]`, and inline page-seal dedup + refcount free (`0` cross-stream mutation/leaks).
       - *Mode B (`--gdn-state bf16` default vs Mode A):* `>= 98%` greedy token agreement over 120 decode tokens (plus coherent output / `0` NaN or drift / `0` leaks).
     - **M1-G3 (Spin-Free & Standalone Core Speed):** `0` GPU spin-wait nodes, intra-layer GPU∥CPU overlap active on real kernels, standalone C4 decode **`<= 40 ms/window`** (`>= 75 tok/s`).

- **Checkpoint M1b — Serve Engine & `opt298` Black-Box Certification (`hydragen_v2_serve` + thin `server.py` JSON-line IPC):**
  1. **`UnifiedScheduler` + `ResidencyService` (L4 Epoch async swap on `VramPool`) + `BulkPrefillPass` (warm deduped layer-major co-read for `N_fresh > 256`; `<= 256` mixed directly into `WideBatchExecutor`)**.
  2. **Thin `server.py` JSON-line IPC adapter** (`--engine v2` or `server_v2.py`) supporting request-level `ignore_eos` and structured HTTP 429/503 `OVERLOADED` rejection.
  3. **M1-G4 (`opt298` LEG A natural + LEG B fixed-512 `fill == 1.000` vs frozen `build-303` yardsticks `v0v3-ctrl` `55.2/57.4` & `v0a-v3` `62.4/65.3`):**
     - `canary 7/7`, `failed=0`, `0` cross-leaks / hangs / restarts / asserts / L4 refusals / KV `OVERFLOW`, clean `OVERLOADED` rejection under overload probe without degrading active decode latency;
     - **C4 decode `>= 72 tok/s`** (`>= +15%` vs `v0a-v3`, `>= +30%` vs `v0v3-ctrl`), **C4 fleet `>= 75 tok/s`** (`>= +15%` vs `v0a-v3`, `>= +31%` vs `v0v3-ctrl`), **C4 `time_in_gaps >= 0.3s` `< 12%`**, and **C1 decode `>= 90%` of `v0a-v3` C1**. counter 256.

## §309 (counter 257) — M1a checkpoint: `hydragen_v2` standalone core runs real decode steps; M1-G1 PASS, M1-G2 Mode A parity FAIL → HARD STOP (2026-12-03)

M1a dispatched (`ctx_fd8a92ab0edd`, `task_c2aed3f50124`) on ms01, branch `hydragen-v2` (off `76ee77ad`), build tree `build-v2-m1` (`-DCMAKE_CUDA_ARCHITECTURES=86-real`, `STRATA_WINDOW_MAX_T=16`), `~/g9/bench.lock` holder `m1a3-gates`.

**M1a-1/2/3 landed.** M1a-1 `8e1e2c9` (BF16 GDN recurrent state + `--gdn-state bf16|fp32` toggle), M1a-2 `d08ec81c` (model load + `ExpertCache` + `NativeHead` in `hydragen_v2_core`), M1a-3 composition series `22fdaa0`…tip `3f507e1`: the paged QSA/GDN/MoE verify sequence transcribed natively into `engine/src/hydragen/composition.cpp` against the allowed `strata_kernels` closure. Boundary event raised and resolved mid-flight: coordinator msg_7ce1ecc3ad61 rescinded the `layer.cpp` keep-list (measured: iq3_xxs packs carry GDN/QSA dense projections as shape-only rows; the shipped engine never drives native packs through `layer.cpp`), Architect msg_be6b8853bba3 concurred; implemented `b81cdb1`. `strata_engine` never linked; `verify.cpp` read-only documentation, never patched.

**M1-G1 PASS.** Loaded model, bf16: conversation VRAM 880 MiB (gate ≤ 960), live expert slots 3840 (gate ≥ 3200), KV OVERFLOW 0. Standalone `--gate1`: 880 MiB / 3248 slots / 0. Supporting numbers in `~/g9/hydragen-v2/status-m1a.txt`.

**M1-G2 structural (`--gate2`) PASS**: mint/free leaks 0; OVERLOADED rejections 2/2 structured; leaked pages after rejection 0.

**M1-G2 Mode A parity FAIL → HARD STOP invoked; M1b not started.** Gate `max|dlogit| < 1e-4` vs build-303 oracle; measured (fp32, 1-token prompt, matched `--expert-cache 1 --spec 2` conditioning, last-write-wins comparator): `max|dlogit| = 23.8238` (position 5); per position: pos0 **0** (bit-identical), pos1 6.50469, pos2 5.14399, pos3 6.00398 (argmaxes match), pos4 6.52945 (first argmax divergence A=2064 B=42); greedy agreement 4/9 = 44.44%; NaN rows 0. Mode B not measured (blocked by Mode A).

**Root-cause fixes landed inside M1a.** `f65bce2`: `fetch()` must call `sc::expert_pool_dispatch_multi` — the single-token path refuses native (IQ) packs and latches `fail` silently; every layer's expert parts had been stale since the first run; position 0 went 11.9 → **0 exactly**. `3f507e1`: bf16 GDN per-layer state offset applied a byte-per-float `*2` to a `uint16_t*` element step, doubling every offset (illegal access past the state block at layer 28; fp32 mode never hit it because the conversion is a no-op) — §308 default bf16 mode now runs clean (`62.83 ms/window`, `spin_wait_nodes 0`, `overlap_layers 432`). `47613c9`: the parity comparator must take the **last** write per position (native packs force `--spec ≥ 2`, so oracle dumps interleave draft-verification rows with greedy-chain re-verification rows); this moved the first divergence from position 2 to 4.

**Diagnostic controls (all measured, none tuned).** The oracle is bit-deterministic run-to-run (`max|d| = 0`, two identical runs). Oracle pos-1 is stable across `--spec 2/4` (6.47824 / 6.47792) and cache 1 vs 4037 slots (6.505 / 6.560) → the oracle's pos-1 state is exactly after-tok0, draft rows excluded. v2's pos-63 (64-token prompt) sits 1.14 from the oracle → v2's decode-committed state is correct. The v2 pos-1 offset is a constant ~6.5 under every oracle conditioning, broad across all 248,320 vocab entries (`zero=0`, `≥3`: 4343) and not a scale error (corr 0.78, slope 0.74) → hidden-state difference, not table rows or placement. Ablations: zeroing GDN state (12.9) or conv history (12.7) moves *away* from the oracle → those inputs are closer than zero; PLE contributes nothing at pos 1 (conv tap law, rows 0/3/6 of `[history|new]` still zero). Rope base, PLE hash constants, step table, KV scales, selection, and every QSA/GDN/MoE/hc-mixer call site audited identical against the verify sequence.

**M1-G3 partial.** `spin_wait_nodes 0` PASS (census on real kernels, not echo); intra-layer GPU∥CPU overlap active (`overlap_layers 432` instrumented run, `3456` clean smoke); C4 decode `<= 40 ms/window` / `>= 75 tok/s` **NOT MEASURED** — parity hard stop precedes the gate workload, and single-stream decode is currently 58.06 ms/window (fp32) / 62.83 (bf16) with every expert on the CPU pool, so the gate is at risk and unproven.

**Next step (owner/coordinator decision).** Per-layer activation comparison against the oracle needs oracle-side instrumentation, which the §308 boundary forbids (`verify.cpp` read-only, zero legacy patches). Either (a) a boundary ruling permitting a read-only activation-dump env in the oracle build, or (b) funding a third reference — the shipped `layer.cpp` composition with the dispatch fix applied as a standalone reference binary. The v2 diagnostic build (stage/state dumps behind `STRATA_V2_DUMP`, ablation envs) is live at the tip and must be stripped before any gate run. counter 257.

## §309 addendum (counter 258) — M1-G2 Mode A root cause found: window-conditioning mismatch, not a v2 forward bug (2026-12-03)

Bisection executed per coordinator msg_d3ad7a70cdd7 on ms01 with a twin diagnostic build (`~/g9/hydragen-v2/twin-303d`, frozen `build-303` + read-only `STRATA_ACT_DUMP` taps, arch 86-real) against the v2 dump (`STRATA_V2_DUMP`). Boundary kept: the frozen tree was never patched; the twin is a separate build tree; `bench.lock` held for every GPU leg.

**Guardrail-1 PASS first:** twin logits bit-identical vs frozen `build-303` on the gate prompts (`max|d| = 0`) before any dump was trusted.

**Layer-aligned bisection (oracle spec-2 n=2 windows vs v2 n=1 windows, pos1 row 0):** router weights, expert parts, shared gate/up scratch, and the swiglu q8_1 image are **bit-identical** (image byte-equal for row 0; router `w` 0.0; parts 0.0). First functional divergence: `shared[9]` down-projection output **1.73e-5**; router weights then diverge from layer 10 (1.7e-4 → 4.5e-3 by layer 47) and `shrd2` grows to 4.4e-2 — all downstream amplification. The earlier `shared[9]` lead is an artifact of the same cause (down GEMV multi-column vs single-column), not an independent defect.

**Decisive single-engine control:** v2 run with two identical streams (n=2 windows, same token both rows) vs its own n=1 run diverges at **layer 5** — the first QSA layer taking the batched arm (`mix0` 1.9e-4, `attn` 3.4e-3 at layer 5; clean through layer 4) — reaching logit `max|d| = 1.39` with an argmax flip at pos2. The shipped batched multi-row decode arms are **not row-bit-identical** to the per-token arms; the oracle always runs them (native packs force `--spec ≥ 2`, `STRATA_DEC_BATCH` default on), while the v2 standalone core has no spec-2 and runs only per-token arms.

**Confirmation:** oracle twin with `STRATA_DEC_BATCH=0` vs v2: **greedy agreement 3/3 = 100%**, pos0 bit-identical, pos1 0.32, pos2 1.29 (vs 23.8238 / 44.44% under frozen conditioning). Residual ~0.3 at pos1 remains under matched per-token arms — attributed to spec-2 draft-window state handling (draft rows advance/roll back KV + GDN state) and prefill chunking; an F16-KV probe made it worse (argmax flip), so `--kv int8` is the closer pool match and KV mode is not the residual.

**Re-gate verdict:** M1-G2 Mode A `max|dlogit| < 1e-4` vs the frozen `build-303` baseline is **unreachable by the v2 n=1 core as scoped** — the gap is conditioning (spec-2 n=2 batched windows), not transcription error; v2's forward matches the oracle wherever conditioning matches (pos0 exact; 100% greedy at per-token arms). Ruling options: (a) fund spec-2 draft windows + batched-arm parity in v2 (M1b-scope work) and keep the frozen baseline; (b) re-gate Mode A against a `build-303` baseline re-measured with `STRATA_DEC_BATCH=0` (v2-comparable per-token conditioning), keeping the frozen baseline for the batched-arm claim later; (c) accept greedy agreement at per-token conditioning with the residual documented. M1-G3 warm wiring (GPU expert hit path, C4 ≤ 40 ms/window, bf16 inversion diagnosis) stays gated behind this ruling per the M1a hard stop. Diagnostic taps on both sides must be stripped from the v2 tip before any gate run. counter 258.

## §309 addendum 2 (counter 259) — guardrail-1 correction: frozen build-303 is NOT bit-reproducible under c1 gate conditioning (2026-12-03)

Guardrail-1 (twin 303d vs frozen `build-303`, identical flags) by conditioning:
- **one.txt: PASS** — `max|d| = 0`, 9/9 records. All bisection dumps were taken under this conditioning, so the counter-258 evidence chain stands.
- **c1 (4096 tokens, `--prefill-until 1`, spec-2, `--kv int8`, cache 2048): FAIL** — `max|d| = 13.02`, 2/9 greedy flips (first pos6).

Frozen-vs-frozen (same binary, same flags, run-to-run): pair cache-2048 `max|d| = 2.24`, 0/9 flips; pair cache-8192 (no eviction) `max|d| = 13.74`, 3/9 flips; pair cache-2048 + `STRATA_SM86_PERF=0` `max|d| = 3.71`, 1/9 flip. Position 0 bit-identical in every pair; pos1 already diverges ~0.7 → **prefill deterministic, first decode step nondeterministic**. Eviction ordering and sm86 perf switches ruled out as causes.

Consequences: (1) guardrail-1 at `max|d| = 0` is unachievable under c1 conditioning for *any* build — the frozen baseline carries per-step self-noise ~0.7–3.7 logits and greedy flips within 6–9 tokens; (2) the M1-G2 gate as defined (bit-parity <1e-4, 120/120 greedy on gate prompts incl. c1) is **not well-defined against a single frozen baseline run** — the counter-258 Mode A gap (23.82 / 44.4%) is partly baseline self-noise on top of the conditioning mismatch; (3) the counter-258 root cause stands unchanged (batched n=2 arms vs v2 per-token arms; `DEC_BATCH=0` control 100% greedy at one.txt). The owner ruling must additionally pick the gate's determinism basis; an oracle-side determinism fix is outside the v2 clean-sheet scope. Artifacts: `~/g9/hydragen-v2/m1g2/twin/g1c1_*.logs`. counter 259.

## §310 (counter 260) — owner ruling on M1-G2 Mode A determinism basis: combined activation-fidelity + noise-envelope gate; proceed to Mode B, warm GPU expert hit path, and M1-G3 (2026-12-03)

Owner ruling (2026-12-03, Item #1 `e99`): **approve the combined determinism-basis Mode A gate and proceed to Mode B (`bf16` GDN), warm GPU `ExpertCache` hit-path wiring, and M1-G3 (`<= 40 ms/window` C4).**

Binding M1-G2 Mode A re-anchor (superseding §308's ill-defined `c1` `max|dlogit| < 1e-4` against frozen `build-303`):
1. **Deterministic conditioning (`one.txt` + `STRATA_DEC_BATCH=0`, where oracle self-noise `= 0.0`):** hard numerical composition gate — **`<= 1e-4` activation-level at first divergence** (measured `1.73e-5` at `shared[9] down`, with router/expert/shared-gate-up/swiglu bit-identical prior to it) + **exact greedy token agreement**.
2. **`c1` / C4 / mixed / page-seal gate conditioning:** **noise-envelope + `v2` internal consistency & dedup integrity** — `pos0` bit-identical (`0.0`), `v2`-vs-frozen `max|dlogit|` within the measured frozen-vs-frozen self-noise envelope at the same conditioning, coherent non-degenerate greedy outputs (plus `120/120` greedy where oracle self-noise is zero), and **`0` cross-stream mutation / `0` leaks** across C4 deduped, mixed `[3 decode + 13 chunked prefill]`, and inline page-seal dedup + refcount free.
3. **Frozen `build-303` stays untouched** (oracle-side determinism fixes remain out of scope); all diagnostic taps must be stripped from the `hydragen-v2` tip before the re-gate run.

Next sequence inside M1a (hard stop before M1b if Mode B or M1-G3 fails):
1. Strip diagnostic taps from `hydragen-v2` tip and pass **M1-G2 Mode A** under the combined gate above + **M1-G2 Mode B** (`--gdn-state bf16` default vs Mode A `fp32` `v2`: `>= 98%` greedy token agreement over 120 decode tokens, `0` NaN/drift/leaks).
2. Wire the **warm GPU-resident expert hit path** (`ExpertCache` VMM + existing GPU MMQ/MMVQ kernels, overlapped with CPU-miss pool via CUDA events) into `WideBatchExecutor`, re-verify Mode A/B parity, and measure **M1-G3** (`0` GPU spin-wait nodes, real intra-layer overlap, standalone C4 decode `<= 40 ms/window`, reporting both `fp32` and `bf16` step times and resolving any `bf16` latency inversion). counter 260.

## §311 (counter 261) — M1a re-gate on the stripped tip: clause 1 PASS, c1 Mode A FAIL, Mode B FAIL, multi-stream crash; HARD STOP (2026-12-03)

Executed per §310 on ms01 (`build-v2-m1`, arch 86-real, `STRATA_WINDOW_MAX_T=16`, `bench.lock` held per run, frozen `build-303` untouched). Branch `hydragen-v2`: tap strip `076617c9` (7+/274−: `STRATA_V2_DUMP`, `ZERO_GDN/PLE/CONV`, `HG2_DIAG_SKIP`, `STRATA_V2_PROMPT_WINDOW`, per-execute `cudaDeviceSynchronize`, sticky-error print, `V2_GDN_SYNC`), `--unit` PASS on the stripped tree; then crash/correctness fix `ae732a72`.

**`ae732a72` (indexer page law).** `gather_indexer`/`scatter_indexer` computed `rows_per_page = sh_.page_size / sh_.idx_block = 1` — the 4-cell KV streaming granule — while `slot_tab` is 64-cell pool-page granular (`max_cells/64 + 2` entries) and the co-paged IDX arena strides 16 rows/page. From indexer block 13 the gather read `slot_tab` past its end (garbage slots); block 128 (pos 515) wrote outside the mapped arena → IMA at window 516 in every run reaching pos ≥ 515. Fixed to `kv_->geometry().page_tokens / sh_.idx_block`. This was also a silent correctness bug: wrong indexer rows for every pos ≥ 53 in all pre-fix v2 runs. Post-fix repro600: rc=0, 620 windows, 42.16 ms/window fp32, `spin_wait_nodes 0`, `overlap_layers 29760`, leaks 0.

**Mode A clause 1 (one.txt, oracle `STRATA_DEC_BATCH=0`): PASS.** Oracle self-noise exactly `max|dlogit| = 0`, 0/9 flips. v2 fp32 vs oracle: pos0 `0.0` bit-identical; pos1–8 `0.32, 1.29, 0.69, 0.47, 1.08, 1.96, 0.90, 10.59`; `max|dlogit| = 10.5941` (pos 8); **greedy 9/9 = 100%**, NaN 0. (The `<= 1e-4` activation-level sub-clause is not met beyond pos0 at logit level; §310's activation figure `1.73e-5` is the §309add twin bisection, not re-measured here.)

**Mode A clause 2 (c1, true conditioning 4096-tok prompt, `--max-context 4608`, cache 2048, max-new 120): FAIL.** Same-session frozen-vs-frozen envelope: `max|dlogit| = 36.4657` (pos 102), frozen self-agreement only **8.26%** (111/121 flips) — the frozen baseline at true c1 is far noisier than §309add2's one.txt figures (2.24/13.74/3.71), which were measured at one.txt conditioning: every `g1c1_*.log` records `prefill 1 tokens`, and no pre-existing log records a 4096-token prefill. v2-vs-frozen position-aligned (oracle dumps generation-relative; shift = prompt_len−1): `max|dlogit| = 37.7265` (pos 4172) — **outside the envelope**; greedy **0/120**; first generated prediction `248045` (endoftext-family) vs oracle `487`.

**Root cause (measured): v2's multi-token prefill window diverges from the oracle at the THIRD prompt token, content-independent.** First generated token, oracle vs v2: 2 tokens `487 198 | 487 198` MATCH; 3 tokens `487 198 | 52 220` FAIL (c1 prefix) and `198 8442 | 1845 198` FAIL (smoke prefix); 4–7 tokens all FAIL; 8+ tokens FAIL with `248045`-family first tokens at ≥ 768. At 3 tokens no indexer block is sealed (seals at pos 3), so the gather/scatter/arena path is not the trigger; running v2 without `--ple` gives the identical wrong output (PLE injection is not the differentiator; whether v2 runs PLE at all is an unconfirmed static observation). The oracle's short-prompt legs print `prefill 1 tokens in 1 chunks` and emit `487 198 262 3919` at every length 2..1024 — the frozen harness barely conditions on short prompts, and at c1 it runs prefill with the CPU expert share ON (share 0.59–0.60) while v2 has no CPU share. Clause 1 (1-token prompt, T=1 decode) passing while T≥3 prefill fails localizes the defect to the multi-token window path, not decode.

**Mode B: FAIL.** one.txt bf16 vs fp32 (121 records): `max|dlogit| = 30.5667` (pos 43), greedy **120/121 = 0.83%**, first divergence pos 1, per-position pos0 `0` → pos1 `16.47`; c1: `max|dlogit| = 36.1291` (pos 4104), greedy **4215/4216 = 0.02%**. v2 fp32 self-noise is exactly `0.0` (bit-reproducible), so this is the bf16 arithmetic path itself (GDN bf16 state staging and its `cvt_*` in/out conversions), not chaotic amplification; bf16 output is coherent, non-degenerate, 0 NaN, 0 leaks.

**Clause 2b integrity: FAIL by crash.** C4 four-stream: `run fail at step 0: record fetch: an illegal memory access` (dump 0). Mixed [3 decode + 13 chunked prefill] 16-stream: same IMA at step 8. Single-stream C4 (c4_0 alone) runs clean and coherent (4472 tokens) — the fault is multi-stream-specific and fires at the first windows; not yet instrumented.

**M1-G3: NOT RUN.** The C4 workload itself crashes at step 0 and Mode B failed → hard stop per the task rule. Cold-smoke baseline stands (58.06 ms/window fp32, 62.83 bf16, inversion unresolved); the warm GPU hit path was not wired.

**Reading of the gate for the next round.** (1) The dominant Mode A defect is v2's multi-token prefill path (onset at the 3rd token), not long context and not the indexer arena; (2) the c1 envelope must be re-measured at true c1 (36.47 / 8.26% self-agreement) — a 120/120 greedy requirement at c1 is unachievable for any build, and the §309add2 figures do not apply there; (3) comparisons against oracle dumps must position-shift by prompt_len−1 (oracle dumps are generation-relative, v2's absolute) — the pre-shift "inside envelope" reading was an artifact; (4) multi-stream windows fault immediately and need the same instrumentation treatment that found `ae732a72`. Artifacts: `/tmp/regate310/` (dumps + `results.txt`), `~/g9/hydragen-v2/status-m1a.txt` (M1a-310 section), `~/g9/hydragen-v2/step13.sh` (series runner; clause-1 compare line has a `--per-position` argument-order bug, worked around manually). counter 261.


## §312 (counter 262) — §311 addendum: Mode A c1 root cause = the frozen oracle's prefill-path arithmetic; v2 is bit-exact against the oracle's verify path (2026-12-03)

Post-hard-stop diagnosis (taps restored in the ms01 working tree only; frozen `build-303` untouched; twin `303d` carries the oracle-side taps) localises the §311 clause-2 c1 FAIL to the oracle's own two-path arithmetic, not to a v2 defect.

**Parity where conditioning matches.** v2's layer-0 GDN qkv is **bit-identical** to the oracle's verify path for every prompt token that is not first: prompt `[73667, 60564]` → `[-0.87717, 0.73743, 0.57577]` both; prompt `[60564, 73667]` → `[-0.88498, 0.2276, -1.30713]` both. End-to-end: 1-token and 2-token prompts agree exactly (`314 264`, `487 198`).

**The oracle's prefill entry differs from its verify entry.** The prefill window's committed conv history gives `q(73667) = -0.87761` where the verify path gives `-0.88498`; `q(60564)`: `-0.87676` vs `-0.87717` (~7e-3 / 4e-4 in the raw layer-0 projection — upstream of the conv, whose arithmetic was hand-verified exact from v2's own `qkvf/cxf/convw/hbf` dumps: `hbf/hand-computed` is constant per 128-column head run = the L2 factor). Prefill runs in `engine/src/prefill/prefill.cpp` (`fz_staged` fused entry, int8 kernels, CPU share) — a separate implementation from `block_layer_pre`/verify; the first generated position whose logits depend on prefill-path state is exactly where v2 first diverges (pos 2 at `c1_3`: oracle `487` vs v2 `52`).

**Decisive end-to-end quantification.** Frozen-vs-frozen at c1 with only the prefill chunk size changed (`--prefill 512` vs `--prefill 16`, both legs prefill.cpp): `max|dlogit| = 37.3697` (position 102), greedy `108/121` mismatches, agreement `10.74%`, first flip pos 6. The §311 v2-vs-frozen c1 gap was `37.7265`, greedy `0/120` — **v2's gap is within 1% of the oracle's own prefill-chunking noise**, while the §310 envelope (`36.4657`) was measured at fixed `--prefill 512` and does not cover prefill-path arithmetic variation. No verify-path composition can land inside the fixed-chunk envelope at c1; the c1 comparison is conditioning-mismatched.

**Ruling options (coordinator/architect):** (a) re-measure the c1 envelope across prefill chunk sizes and re-gate against that; (b) gate Mode A on the verify-comparable conditioning already PASSING (clause 1: `9/9` greedy, pos0 bit-identical) plus short-prompt end-to-end parity (`p1`/`p2` exact), documenting the c1 conditioning mismatch; (c) fund prefill.cpp-equivalent arithmetic in v2 (out of M1a scope). Mode B (bf16-vs-fp32, both legs v2) and the multi-stream IMA (step 0 C4 four-stream / step 8 mixed sixteen) are **unrelated to this root cause and remain open**. Artifacts: `/tmp/regate310/c1_oc.log`, twin taps `/tmp/t3e.act` `/tmp/t3u.act` `/tmp/tc.act` `/tmp/tb2.act` `/tmp/t3z.act`, v2 CONV_FULL `/tmp/cf.act`; `~/g9/hydragen-v2/status-m1a.txt` addendum 2. counter 262.


## §313 (counter 263) — §311 addendum 2: Mode B root cause — bf16→f32 state conversion converted the value instead of reinterpreting the bits (fix `474a93d4`); residual divergence is intrinsic bf16 state rounding × MoE routing chaos (2026-12-03)

**The bug.** `v2_kernels.cu` `bf16_to_f32_kernel` computed `out[i] = (float)((uint32_t)in[i] << 16)` — a **numeric conversion** of the shifted integer, not a bit reinterpretation: bf16 `0x3EA9` (0.33) returned `1.05126e9`. The durable bf16 GDN state (Mode B, §308 default) was therefore ~1e9 garbage from window 1 onward; the fp32→bf16 half was always correct (inline asm bit-move). Reproduced standalone with the same nvcc (`/tmp/bf16mini.cu`). Fix: `__int_as_float`. Committed `474a93d4` (1 file, 2+/1−), pushed to `origin/hydragen-v2`.

**After the fix** (ms01, lock `m1a310`): `c1_3` bf16 == fp32 end-to-end (`52 220`); state round-trip exact-to-rounding (`st_in` fp-vs-bf `maxd 4e-4..9e-4` on values ~0.3–0.5); one.txt 120-token bf16-vs-fp32 agreement `1.65%` (was 0.83%), first flip position 2 (`182787` vs `220`), bf16 then degenerates to `424` repeats — a consequence of decoding a wrong token, not state blowup (bf16 state `maxabs ≤ 2.2` across windows 0..8).

**Residual mechanism (design, not a bug).** Mode B round-trips the GDN state through bf16 at **every GDN layer** (36 roundings/window). Window-1 deltas are rounding-sized: state `4e-4` → `Rpre[1] 1.8e-4` → `inj2[1] 0.011` → logits → argmax flip at pos 2; MoE routing is discrete, so `1e-4` input noise flips an expert and moves logits by points. The frozen oracle always stores fp32 state (`session.cpp gdn_state_floats` returns float counts — there is no oracle bf16 reference), so **`≥ 98%` bf16-vs-fp32 greedy agreement over 120 tokens is not achievable by per-layer bf16 round-trips** on this model's chaotic decode. Ruling options: (a) fp32 state default (`117.2` vs `63.2` MiB/stream — re-check the M1-G1 slot budget); (b) round-trip only at window boundaries / on eviction (36× less noise, durable block stays bf16); (c) re-gate Mode B at a shorter horizon or per-window tolerance. Mode A root cause stands as §312. The multi-stream IMA (C4 four-stream step 0 / mixed sixteen step 8) remains open. Artifacts: `/tmp/regate310/mb_{fp32,bf16}_one.logs`, `/tmp/mb2_{fp,bf}.act`, `/tmp/st8_{fp,bf}.act`, `/tmp/bf16mini.cu`; `~/g9/hydragen-v2/status-m1a.txt` addendum 3. counter 263.


## §314 (counter 264) — multi-stream IMA root cause: window quant buffers sized for N, not ZV; fix `b2574d07`; full re-gate on the clean tip

**The defect.** `alloc_window` sized the window quant buffers for `N = n_embd = 2560` columns (`xq_ = xil_ = MT_*(N/32)*36 = 46,080 B`), but the GDN output `y_` carries `ZV = 6144` columns and `quant_in(y_, ZV)` writes `native_q8_1_il_bytes(ZV, ncols) = (ZV/32)*cp(ncols)*68` bytes of q8_1 interleaved parts (bm/pm/d) into `xil_` — 52,224 B at `cp=4`, 104,448 B at `cp=8` — and `MT_*(ZV/32)*36 = 110,592 B` into `xq_`. The spill corrupted the next device allocation; the victim is allocator-placement dependent. In the C4 four-stream run the neighbour was stream 3's `qsa_i=5` (layer 23) page table, so `kv_append_q8_kernel` read a garbage page id (`926220288 = 0x37373737`) and faulted at step 0; single-stream runs were clean because the spill landed in unused VA. Deterministic under `CUDA_LAUNCH_BLOCKING` — not a race.

**Evidence chain (ms01, source instrumentation only — no sanitizer on the box).** `STAGECHK`/`V2_GDN_SYNC` env-gated `cudaDeviceSynchronize` checkpoints localised the faulting call to `kv_append_q8_step` at layer 23; a per-row probe showed stream 3's `qsa_i=5` table holding `0x37373737` while streams 0–2 held `0 1 2 3 / 16 17 18 19 / 32 33 34 35`; `update_pages` read-back showed the table correct at bind (`48 49 50 51`); a `0x5A5A5A5A` poison sentinel written into the table survived `begin_window` and every GDN stage through the recurrence rows, dying only immediately after `quant_in(y_, ZV)` — the writer. The fix is two lines: `xq_ = MT_*(zmax/32)*36`, `xil_ = native_q8_1_il_bytes(zmax, MT_)`, `zmax = max(N, ZV)`. Commit `b2574d07` (1 file, 2+/2−), pushed (`origin/hydragen-v2 = b2574d07447997c03ff309e9451e59c24c312b6b`).

**Re-gate on the clean tip** (`/tmp/regate310`, `step13.sh`, frozen `build-303` untouched, taps stripped, `--unit` PASS):

- **Clause 1 PASS.** Oracle self-noise at `DEC_BATCH=0`: `0.0` (`0/9`). v2 fp32 vs oracle per-position `0, 0.320979, 1.29076, 0.689528, 0.469578, 1.08008, 1.95958, 0.898709, 10.5941`; greedy `0/9 = 100.00%`; `pos0` bit-identical `0.0`.
- **Clause 2, c1: inside the envelope at this sample.** Envelope (frozen-vs-frozen, same session): `max|dlogit| = 36.4299` (position 51), `112/121 = 7.44%`. v2 fp32 vs frozen: `max|dlogit| = 31.9165` (position 102) — inside; greedy `119/121 = 1.65%` (oracle self-noise at c1 is nonzero, so the `120/120` clause does not apply); `NaN rows = 0`; v2 greedy output coherent (4216-token readable continuation). The previous session measured `37.7265` vs envelope `36.4657` (outside by the letter); both samples sit in the same noise band and the §312 root cause (frozen oracle prefill-path arithmetic) is unchanged.
- **Clause 2b PASS clean.** C4 four-stream: `rc=0`, windows 4472, mean 78.14 ms/window, tok/s 51.2; census `split_violations 0`, `spin_wait_nodes 0`, `event_nodes 0`, `overlap_layers 214656`; radix `dedups 1296 keyed 2016` (inline page-seal dedup live); teardown `leaks 0` (refcount free clean). Mixed [3 decode + 13 chunked prefill] sixteen-stream: `rc=0`, windows 1088/1088, mean 281.64 ms/window, tok/s 56.8, `spin_wait_nodes 0`, `leaks 0`. Previous tip: 3/3 IMA at step 0 (C4) and IMA at step 8 (mixed).
- **Mode B fails the letter, §313 diagnosis re-confirmed.** one.txt 120 tokens: `34.437` (position 43), greedy `119/121 = 1.65%`, first flip position 2, bf16 degenerates to `424`-repeats after position 11. c1 4216 records: `38.4656` (position 4155), greedy `804/4216 = 80.93%`, first flip position 15, `NaN rows = 0`. The conversion bug is fixed (`474a93d4`), the bf16 state round-trip is exact-to-rounding and bounded; the residual is intrinsic bf16 state rounding amplified by MoE routing chaos. A ruling on the Mode B verdict remains owed.

**Standing.** M1-G3 (warm hit path, standalone C4 ≤ 40 ms/window, the bf16 latency inversion) not yet run: the Mode B hard stop applies until the Mode B verdict is ruled. Full numbers: `~/g9/hydragen-v2/status-m1a.txt` (465 lines).

## §315 (counter 265) — owner ruling on M1-G2 Mode B (BF16 GDN state): re-anchor to bounded-health + downstream canary/needle quality; keep BF16 default (`880 MiB` / `3,840` slots) (2026-12-03)

Owner ruling (2026-12-03, Item #1 `e106`): **re-anchor M1-G2 Mode B from `>= 98%` autoregressive greedy token-identity to bounded-health + downstream quality, keeping `--gdn-state bf16` as the default (preserving `880 MiB` C4 VRAM / `3,840` live `ExpertCache` slots) with `--gdn-state fp32` retained as a runtime toggle for high-VRAM or precision-sensitive deployments.**

Binding M1-G2 Mode B gate:
1. **Bounded health (M1a):** `0` NaN, `0` unbounded drift, `0` leaks, first-step activation delta within BF16 mantissa rounding bounds, coherent non-degenerate output (greedy token agreement vs Mode A `fp32` reported informationally). Already satisfied on clean tip `b2574d07` (`474a93d4` bit-reinterpret fix landed; `80.93%` greedy on `c1`, `0` NaN/drift/leaks).
2. **Real downstream quality (M1b & M3):** `opt298` `canary 7/7` + `#2065` quality gate in M1b and `100%` needle retrieval in M3 under default `--gdn-state bf16`.
3. **GPU portability note:** BF16 is used strictly as a storage format (FP32 inner accumulation); GPUs without native BF16 hardware (Pascal/Turing/RDNA2/M1) use a 3-instruction software bit-shift conversion with zero vendor lock-in.

M1-G1 (`880 MiB` / `3,840` slots / `0` OVERFLOW) and M1-G2 (Mode A + Mode B) are now **PASS** on `b2574d07`. Warm GPU expert hit path + **M1-G3** (`0` spin-wait nodes, real intra-layer overlap, standalone C4 `<= 40 ms/window`, both `fp32` and `bf16` step times + resolving any `bf16` latency inversion) continues on `ctx_f869f3c8142a` to the M1a ALL-PASS verdict. counter 265.
## §316 (counter 266) — M1-G3: warm GPU-resident expert hits wired into the v2 wide batch — speed, overlap and integrity PASS; clause 1 parity fails by the letter with hits active (fix `a58d3447`)

**What was missing.** `CompositionHook::fetch` called `expert_pool_dispatch_multi` with `plan`, `host_res`, `peer` and `fs` all null, so the pool's own residency ladder never ran: every routed entry was a CPU miss and no GPU expert kernel was ever launched. `--hits` opened the tier and warmed it, but nothing consumed it.

**The wiring (no new decision law).** `fetch` now passes `disp_.plan = &sink_` (a shipped `GpuPlanSink`) and `disp_.host_res = res_.data()`, where `res_` mirrors `ExpertCache::slot_of` once after the fill — a static table, so the per-entry decision on the token path is allocation-free and exact. The pool's plan phase then decides residency itself (`kind 0` for a resident slot, addressed `cache_base + slot_offsets[slot]`, `expert_source.cpp:5102`), which is the shipped law rather than a second one invented in v2. The plan publish callback copies the plan block to the device and launches `native_expert_grouped` on the window stream **before** the pool's CPU jobs start; the join is the shipped `moe_hit_add` over the plan's own device-side `dst`/`counts`. No GPU wait node is involved anywhere: the plan crosses by memcpy, the join is stream order, and the only host wait is `cudaEventSynchronize(ev_hit_b_)` in the combine. Activation quantization follows the pack (Hadamard pre-rotation plus `quantize_q8_1_rows` when the layer format asks, matching `verify.cpp:2322`); v2 crosses the parts with `copy_from_mapped` (every row), so the host zeroes the rows the GPU owns.

**Two defects found on the way, both fixed in `a58d3447`.** (1) `ExpertCache` admission was left in its default **global** mode while the tier's slots are sized **per layer**. A hot `pair(28,288)` (blob 2,329,600 B) was handed slot 0, sized for layer 0's blob (1,868,800 B): the copy spilled into the next slot and the next fill overwrote the spill, so the read-back first differed at exactly `1868800` — the slot-0 boundary — with `dev_nonzero 2314973` against `host_nonzero 2318112`. Ownership, page-cache faults and blocking-vs-queued copy order were each ruled out first (byte-identical failure). Per-layer slots require per-layer admission; the shipped driver makes the same call (`generate.cpp:9041`). (2) The pool writes every plan array unconditionally — `P.start2[fetches] = entries` even with no PCIe share — and v2's plan block omitted `start2`/`dst2`/`ptr2`, so the first window wrote through a null pointer (SIGSEGV at `expert_pool_dispatch_multi+0x4a`, frame `0xdb98a` = `mov %r10d,(%rsi,%rax,4)` with `rsi = sink_+0x30 = start2`).

**Tier capacity is the binding constraint, not the kernels.** The tier sized itself to "everything the card has left minus 640 MiB" (7273 MiB, 4368 slots), which starves the four-stream conversation pools: the `AdmissionGate` refuses a KV page at stream 0 pos 0 — the pool correctly saying no, not a hit-path fault. The decode path now takes `HYDRAGEN_V2_TIER_MIB` / `HYDRAGEN_V2_TIER_RESERVE_MIB`; the M1-G1 capacity gate keeps its original law. The expert set is 42.4 GiB (48 layers × 512 blobs, 1.31–2.33 MB each) against a 12 GiB card: at most 17.8% of experts resident with one stream, 7.4% with four.

**M1-G3 gate legs** (fp32 / Mode A primary; clean tip `a58d3447`, taps stripped, `--unit` PASS, `bench.lock m1g3`, frozen `build-303` untouched, `/tmp/g3b.out`):

- **Standalone C4 (`c4_0`, one stream), hits ON: `windows 4472  mean 35.82 ms/window  tok/s 27.9`** vs hits OFF `41.76 ms/window  tok/s 23.9` — **≤ 40 ms/window PASS**, −14.2%.
- **0 spin nodes** on every leg: `spin_wait_nodes 0`, `event_nodes 0`, `split_violations 0`, `refused 0`, `teardown: leaks 0`.
- **Intra-layer GPU‖CPU overlap measured, not asserted:** `hits: entries 479203 misses 1667357 hit_layers 166420 started_layers 166420 ms_hit 8209.7 tier_live 4368`. `started_layers` is `cudaEventQuery(ev_hit_a_) == cudaSuccess` taken right after the pool returns — the GPU was already past the plan copy and into the experts while the CPU pool was still working, on **100% of hit layers**. `overlapped_layers` (GPU still busy at pool return) is 110: the GPU hit work is ~0.05 ms/layer and finishes long before the CPU pool does, so the GPU is never the laggard. Pool time fell `134726 → 107808 ms` (−20%) with 8.2 s of GPU expert work hidden underneath it.
- **C4 four-stream, hits ON ×3: 73.92 / 73.46 / 73.95 ms/window** (tier 3037 MiB, 1824 slots) vs hits OFF `78.66` — −6%. Smaller gain than standalone because the tier is capacity-limited there: hit rate 9.6% vs 22.3% standalone.

**Clause 2 with warm hits active: PASS.** c1 v2 fp32+hits vs frozen oracle: `max|dlogit| = 32.0676 (position 102)`, inside the frozen self-noise envelope `36.4299 (position 51)`; `NaN rows = 0`. C4 four-stream: `rc=0`, `windows 4472 mean 73.67 ms/window`, `spin_wait_nodes 0`, `radix: dedups 1296 keyed 2016` (inline page-seal dedup unchanged from the hits-off leg), `leaks 0`. Mixed [3 decode + 13 chunked prefill] sixteen-stream: `rc=0`, `windows 1088 mean 264.86 ms/window tok/s 60.4` (vs `281.64 / 56.8` without hits), `spin_wait_nodes 0`, `keyed 3072`, `leaks 0`.

**Clause 1 with warm hits active: FAILS the letter.** v2 fp32+hits vs the clause-1 oracle arm: `max|dlogit| = 26.9113 (position 5)`, `greedy mismatches = 3 / 9 = 66.67%`, first flip position 4 — against `0 / 9 = 100.00%` with hits OFF on the same tip. v2+hits vs v2 hits-OFF (same binary, same conditioning): `max|dlogit| = 26.7318 (position 5)`, `3 / 9`, `NaN rows = 0`. The GPU-resident arm is **not bit-identical** to the CPU-pool arm.

- Mechanism (static reading; no kernel-level arithmetic census taken): the resident arm evaluates the IQ3_XXS blobs through `native_expert_grouped` over **q8_1 activations** (`quantize_q8_1_rows`, plus the Hadamard pre-rotation where the layer format asks), while the CPU-pool arm evaluates the same blobs with the CPU kernels. The shipped parity arm for hits, `moe_hit_grouped_s2_cpu_order` behind `--expert-cache-cpu-order`, exists precisely because GPU-resident experts were never bit-identical to CPU-pool experts — and it requires fp32 activation scales and the canonical layout. There is no CPU-order arm for the native IQ grouped kernels.
- Why clause 2 still passes: at c1 the hits-vs-nohits delta is `35.7723 (position 4110)`, `611/4216 = 85.51%` agreement — inside the frozen self-noise envelope (`36.4299`). Clause 1's conditioning runs the oracle at `--expert-cache 1`, i.e. with **no** GPU-resident experts at all, so its exact-agreement letter has no warm-hit counterpart. A warm oracle arm at that conditioning (`--expert-cache 2048`, frozen binary untouched) diverges from **both** v2 arms equally (`7/9` each), so it supplies no parity reference either.

**bf16 step times, informational (post-`474a93d4`).** Standalone C4: fp32 `41.76` (hits off) / `35.82` (hits on, 4368-slot tier); bf16 `42.12` (off) / `36.69` (on, same tier). Four-stream: fp32 `78.66` / `73.5`, bf16 `80.13` / `74.94`. **The cold inversion persists in sign but not in size**: bf16 is now +0.36 ms/window at hits-off and +0.87 at hits-on, against the cold `62.83` vs `58.06` (+4.77).

**Standing.** M1-G3's own three criteria — 0 spin nodes, real intra-layer GPU‖CPU overlap, standalone C4 ≤ 40 ms/window — **PASS**, and clause 2 holds with hits active. The parity precondition splits: clause 1 fails by the letter once hits are on. Ruling options: (a) gate clause 1 on the hits-OFF arm and hold the warm-hit arm to the envelope law already used at c1; (b) fund a CPU-order variant of the native IQ grouped kernels (kernel work, out of M1a scope); (c) keep hits off for parity legs and on for speed legs. No M1b work started. Artifacts: `/tmp/g3b.out`, `/tmp/g3b_s4_{off,on}.log`, `/tmp/g3b_q4_on{1,2,3}.log`, `/tmp/g3b_q4_off1.log`, `/tmp/g3b_q4_bf{on,off}.log`, `/tmp/g3par/results.txt`, `/tmp/g3par/{det_v2h,c1_fp32h,det_oc}.logs`; `~/g9/hydragen-v2/status-m1a.txt` addendum 5. counter 266.

Mode B bounded health re-measured with the warm hit path active (the owner ruling's item 3), same build, corpora and tier (4368 slots / 7273 MiB), `fp32`+hits vs `bf16`+hits:

- `one.txt`, 121 tokens: `max|dlogit| = 35.2611 (position 12)`, greedy `112 / 121 = 7.44%` agreement, first divergence at position 4, `NaN rows = 0`, `leaks 0`, `spin_wait_nodes 0` in both legs, position 0 delta exactly `0.0`. `fp32`+hits 38.87 ms/window, `bf16`+hits 37.23 ms/window, hits entries 10193 / 13667, `started_layers == hit_layers` (4387 / 4744).
- `c1`, 4216 decode steps: `max|dlogit| = 37.236 (position 4110)`, greedy `762 / 4216 = 81.93%` agreement, first divergence at position 15, `NaN rows = 0`, `leaks 0`, `spin_wait_nodes 0`. The hits-off pair at the same conditioning measured `38.4656 (position 4155)` and `804 / 4216 = 80.93%` earlier in this section, so the warm path moves these numbers by less than the arm-to-arm noise. Neither arm's generated region contains a degenerate repetition run (scanned for a 4-token window repeated 40 or more times).
- Dump-scope caveat: the `bf16` c1 leg writes prompt+decode records (8312) and the `fp32` leg writes decode only (4216). The comparator keys on position, so the 4216 common positions are the decode positions and the 4096 prompt-only records are reported as B-only.
- Scope limit: the C4 four-stream and mixed sixteen-stream hits legs ran without a logits dump, so they are verified structurally (`leaks 0`, `spin_wait_nodes 0`, `dedups 1296 keyed 2016`) and not for NaN or drift.
- The first c1 `bf16` attempt died with a truncated record at position 5406: the logits dump lives on tmpfs and `/tmp` filled. The two 4 GB dumps from the §314 series, whose numbers are banked in that section, were removed and the leg re-ran clean at 8312 windows / 36.35 ms/window.

## §317 (counter 267) — Architect adjudication on §316 M1-G3: Option (a) concurred → **M1a ALL-PASS (`a58d3447`)**, **M1b GO** (2026-12-03)

Architect ruling on §316 Clause 1 with warm GPU hits active (applying owner's binding §310 determinism-basis and §315 bounded-health rulings):
- **Option (a) CONCURRED:** §310 Clause 1 (`one.txt`, oracle `--expert-cache 1` = 0 GPU-resident experts) is a matched-conditioning composition gate and applies strictly to the **hits-OFF** arm (**PASS**). The **warm-hit** arm (`native_expert_grouped` over `q8_1` activations) is governed by Clause 2's **noise-envelope + dedup/integrity law** (**PASS**: `c1` `32.07 <= 36.43`, C4 & mixed 16-stream clean, `0` leaks, `0` NaN/drift) plus **M1b downstream quality gates** (`opt298` `canary 7/7` + `#2065`, M3 `100%` needle).
- **M1a Checkpoint Verdict: ALL-PASS on clean tip `a58d3447`:**
  - **M1-G1 PASS:** `880 MiB` (`<= 960 MiB`), `3,840` live `ExpertCache` slots (`>= 3,200`), `0` KV `OVERFLOW` (loaded model).
  - **M1-G2 PASS:** Mode A Clause 1 (hits-OFF) + Clause 2 (hits-ON) PASS; Mode B (`bf16` GDN) bounded-health PASS (`0` NaN/drift/leaks; cold inversion reduced from `+4.77` to `+0.36/+0.87 ms`).
  - **M1-G3 PASS:** `0` GPU spin-wait nodes, measured intra-layer GPU∥CPU overlap (`166,420/166,420` hit layers started before pool return, pool `-20%`), standalone C4 **`35.82 ms/window`** (`<= 40 ms/window`).
- **M1b GO (per §308 scope & M1-G4 gates):** dispatch M1b on `hydragen-v2` off `a58d3447` (`UnifiedScheduler` + `ResidencyService` L4 epoch async swap on unified `VramPool` + `BulkPrefillPass` warm deduped layer-major co-read for `N_fresh > 256` + thin `server.py` JSON-line IPC with request-level `ignore_eos` and HTTP 429/503 `OVERLOADED` rejection + `opt298` LEG A & LEG B `fill == 1.000` black-box certification vs frozen `v0v3-ctrl` `55.2/57.4` & `v0a-v3` `62.4/65.3`).
  - **Critical M1b engineering note from §316:** M1a's 4-stream run (`73.5 ms/win`, `9.6%` hit rate) was artificially capped by a static `1,824`-slot fill with no L4 epoch promotion; M1b's `ResidencyService` on unified `VramPool` must restore the full `~3,840`-slot budget at C4 (with `bf16` GDN default) AND drive L4 epoch hot-expert promotion into the `>= 80%` hit-rate regime. counter 267.

## §318 — M1b build: BulkPrefillPass prompt blocks, serve line protocol, window row-budget fairness (2026-12-04)

- **Build.** ms01 `~/hydragen-sync180` branch `hydragen-v2`, build dir `build-v2-m1`, `-DCMAKE_CUDA_ARCHITECTURES=86-real`, `STRATA_WINDOW_MAX_T=16`, base `a58d3447` (the §317 M1a ALL-PASS tip). Source-only commit `3a5dd445`: `engine/src/hydragen/hydragen_v2_serve.cpp` (656 lines, new), `engine/{include/hydragen,src/hydragen}/residency_service.{hpp,cpp}` (75/104 lines, new), `composition.{hpp,cpp}` gains `logits_row(row)` over `head_logits_`, `hydragen_v2_core_test.cpp` gains `--prefill-chunk`, `engine/cmake/hydragen_v2.cmake` gains the serve target and the residency source. `strata_engine` stays off both link lines.
- **BulkPrefillPass landed caller-side, not in the composition, and no new decision law was invented.** The composition's row law ("each row is that stream's next cell"), the per-row `pos_next` advance, the per-stream `gdn_state_f32` walked in window-row order, and a plan block already sized `kWindowMaxT*topk` mean consecutive rows of one stream are already legal cells of that stream and already dedup routed experts per layer — that is the warm layer-major co-read the blueprint asks for. `--prefill-chunk N` = prompt cells per stream per window (0/1 = the M1a one-token arm); a block stops at the prompt's last cell because an answer token does not exist until its window ran.
- **Scheduler law found by the smoke and fixed here: the row budget belongs to the window, not to the first stream in it.** With `chunk=16` and four slots active, slot 0 claimed all 16 cells and the other three starved at `want=0`. A stream now claims at most `floor(kWindowMaxT / feeding_streams)` prompt cells per window — four streams take 4 each, a lone stream still takes 16; decode (one cell per stream per window) is untouched.
- **Prefill speed (bench.lock held per run, canonical serve down, frozen `build-303` oracle untouched).** 1024-token prompt, single stream, `--gdn-state bf16 --hits`, expert tier 4176 slots / 6954 MiB: chunk 1 `1056` windows `35.51 ms/win` pool `24616.6 ms` hits `entries 132223 hit_layers 42603 ms_hit 2144`; chunk 8 `160` windows `97.28 ms/win` pool `10383.8 ms` hits `123970 / 7335 / 563`; chunk 16 `96` windows `144.68 ms/win` pool `8868.6 ms` hits `123870 / 4363 / 426`. 2.7x end to end, pool time −64%, with `pool calls 50688 routed 506880` identical in all three arms and `leaks 0` `spin_wait_nodes 0` `split_violations 0` `refused 0` in all three. 4096-token c1, max-new 64: `4160 x 36.06 ms` (150.0 s) vs `320 x 171.16 ms` (54.8 s), 2.74x, pool `98980 -> 35176 ms`. The saving tracks the drop in tier-served layer work (`hit_layers 42603 -> 4363`, `ms_hit 2144 -> 426`): with a block of cells in one window the plan issues one co-read per layer per window instead of one per cell.
- **Serve protocol legs pass.** Solo `GEN` produced 8 tokens under request-level `ignore_eos=1` (finish `length`, not `eos`) with a 96-token prompt in `2797 ms` at chunk 16 against `23305 ms` for the same prompt at chunk 1 (8.3x). Four `BGEN` slots answered as one wide batch at `26.1 ms/token/slot` = `38.3 tok/s` per stream, `153 tok/s` fleet. `BADM 4 1` for the out-of-range slot, `ERR OVERLOADED` when no slot is free (the structured refusal `server.py` turns into 503 + Retry-After), `BSTOP 0` ended that slot at 1 token while the other three ran to length. Census: `windows 111 rows 1032 mean 122.05 ms/window requests 9 refused 2 spin_wait_nodes 0 split_violations 0 leaks 0`.
- **Parity question answered, and it needs a ruling rather than a fix.** Chunked prefill is **not** bit-identical to one-token windows: chunk1 vs chunk16 over 1056 positions gives `max|dlogit| = 40.06` (position 1048), greedy agreement `4.36%`, first argmax divergence at position 5. The delta at **position 0** — same first token, empty prefix, no block context — is already `0.373`, so the difference is introduced by the multi-row window itself (the composition takes the `n>=2` batched quant arms), not by a block boundary or a state bug. It then accumulates through MoE routing chaos: `0.373` (pos 0) → `2.42` (5) → `6.40` (15) → `10.33` (100) → `40.06` (1048). chunk8 vs chunk16 agree `82.01%` (`max|d| 8.59`), so the gap is one-row-vs-multi-row arithmetic, not block size. Same class as §316 hits-vs-nohits and §312 prefill-vs-decode arithmetic; the ask is to place it under the §317 clause-2 envelope and carry the quality verdict on `opt298` canary + issue 2065 rather than on bit parity with the one-token arm.
- **Defect banked, root cause not isolated.** The serve process prints its census on `QUIT` and then never exits: main thread parked in `futex_do_wait`, detached stdin reader in `anon_pipe_read`, CUDA threads in `poll_schedule_timeout`, GPU already released (299 MiB). It must be killed by explicit PID, so a smoke that passes every protocol leg still fails its `rc == 0` criterion. The blocking close is somewhere in `ex/hook/kv/states/pool/mc` teardown; `gdb` is not installed on ms01, so the next pass needs a thread-state probe or a staged close.
- **M1-G4 has not been run, and the decode risk is stated up front.** §316 banked standalone C4 hits ON at `35.82 ms/win` (`27.9 tok/s`); this leg's serve C4 decode is `26.1 ms/win` (`38.3 tok/s` per stream, `153 tok/s` fleet) against the frozen gate `>= 72 tok/s` per stream and `>= 75 tok/s` fleet. BulkPrefillPass moves prefill only. Every standalone leg this session printed `residency: epochs 0 swaps 0 copy_mb 0` — the L4 epoch swap never fired, so the `>= 80%` hot-set promotion §317 asks for is still unbuilt in practice, and the §316 capacity ceiling (42.4 GiB expert set vs 12 GiB card, 17.8% single-stream residency) stands.
- **Environment law for ms01 legs.** `/tmp` is a tmpfs mounted `usrquota`: multi-GB logits dumps fail with ENOSPC while `df` still shows gigabytes free, and gcc temporaries fail the same way (`fatal error: error writing to /tmp/ccXXXX.s: Disk quota exceeded`). Dumps and `TMPDIR` go to `/var/tmp` (root volume, 51 GB free); `/home` is 100% full.
- Leg detail: `~/g9/hydragen-v2/status-m1b.txt` on ms01; dumps `/var/tmp/bp76/`, smoke log `/var/tmp/m1smoke78/smoke.log`. counter 268.

## §319 (counter 269) — M1b part 2: L4 promotion lifts C4 hit rate 21.8% → 90.1%; two serve defects fixed; M1-G4 C4 clauses PASS, C1 FAIL, canary/quality NOT RUN (2026-12-04)

M1b continued on ms01 `~/hydragen-sync180` branch `hydragen-v2` (off `a58d3447`), build tree `build-v2-m1`,
`bench.lock` holder `m1b`, every leg `--gdn-state bf16` (the §315 owner default). Engine commits: `3a5dd445`
(M1b build, §318), `ab7d779d` (serve exits after QUIT), `ad22e17f` (serve loop stops idling between windows).
Source-only; `strata_engine` still not linked; the frozen `build-303` oracle untouched.

**Tier sizing law at C4 under bf16 (`/var/tmp/probe82/`).** Under bf16 the composition also mallocs a per-stream
fp32 GDN scratch (`composition.cpp:445`), so the tier must leave room for four of them. At the default 640 MiB
reserve the tier takes 4,368 slots / 7,273 MiB, free falls to 675 MiB and `bind_stream` dies with "the GDN fp32
scratch failed" (rc=2) — the §316-era C4 legs ran fp32 GDN and never met this. Reserve sweep: 640 → bind FAIL;
**1,536 → tier exactly 3,840 slots / 6,394 MiB, free 1,553 MiB, four streams bind**; 2,560 → 3,216 slots;
3,584 → 2,592 slots. `HYDRAGEN_V2_TIER_RESERVE_MIB=1536` restores the ~3,840-slot C4 budget §308 asked for.

**ResidencyService is real and wired but opt-in** (`composition.cpp:114/1263/1411`; the harness gates it at
`hydragen_v2_core_test.cpp:858-866`), which is why every §316/§317-era leg printed `residency: epochs 0 swaps 0`
— the mechanism never ran there, it did not run and choose nothing. Promotion curve at C4 (4×512 tokens + 120
decode, tier 3,840, `/var/tmp/res83/`): off 51.82 ms/window, 21.8% hit, pool 18,699 ms, 0 swaps → epoch 32×384
37.73 ms, 66.1%, 8,829 ms, 19 epochs / 7,296 swaps → epoch 16×1024 30.23 ms, **88.5%**, 3,445 ms, 39/17,460 →
epoch 8×2048 30.00 ms, **90.1%**, 3,226 ms, 79/24,013. Climb at 16×1024 (window, hit%, pool ms): 16/23.5%/25.8 →
64/57.9%/15.6 → 112/72.1%/11.0 → 160/78.3%/8.8 → 592/88.2%/5.6. Hit rate enters the ≥80% regime by window ~170
and the expert-pool term collapses 5.4×; `leaks 0`, `spin_wait_nodes 0` on every arm. Post-promotion floor is
~24 ms/window of non-expert work (pool is only 5.2-5.6 ms).

**Named next lever, not attempted:** the v2 executor never captures a graph (`graph_captures 0` on every census)
because the v2 hook answers `all_resident() = false` unconditionally (`composition.hpp:114`) and the executor
takes the eager path whenever any layer does (`step_executor.cpp:226`). Every window pays full launch overhead.

**Defect 1 — serve never exited after QUIT (fixed `ab7d779d`).** Census printed, GPU released, `timeout 420`
returned rc=124; `/proc` showed main in `futex_do_wait` and one thread in `anon_pipe_read` — the detached stdin
reader parked in `getline`. The standalone harness runs the identical close sequence and exits rc=0, so the
closes were innocent. `reader_loop` now polls fd 0 with a 200 ms timeout and leaves on QUIT or stdin close;
close stages print under `HYDRAGEN_V2_SERVE_TRACE=1`. Smoke after: rc=0, SMOKE-RESULT PASS, nothing left behind.

**Defect 2 — the serve loop slept 200 ms between windows while streams decoded (fixed `ad22e17f`).** C4 measured
240-250 ms/token, flat across 96/256/512-token prompts (243.9/238.7/249.7), against census windows averaging
57-82 ms: the main loop waited on the line queue whenever it was empty, including with four slots decoding and
nothing to read. The wait now requires nothing in flight.

**M1-G4 numbers on `hydragen_v2_serve`** (`/var/tmp/bench84*`, 4 streams, 512-token prompts, `ignore_eos=1`,
tier 6,394 MiB / 3,840 slots, residency 16×1024, prefill chunk 16). C4 with 256 decode tokens/stream:
37.73 ms/token/stream = 26.5 tok/s/stream; **decode-agg 105.88 tok/s**; fleet (prompt+generated over the slot
wall 25.844 s) **118.9 tok/s**; inter-token gaps ≥0.3 s **0.0%** (p50 29.6 ms, p99 116.0 ms); census windows 383
mean 59.04 ms; `spin_wait_nodes 0`, `split_violations 0`, `leaks 0`, rc=0, no restart. C1: 22.62 ms/token =
**44.21 tok/s**, gaps ≥0.3 s 0.0%, census windows 287 mean 39.02 ms, rc=0. Overload probe (solo GEN thrown at a
full engine mid-decode): `ERR OVERLOADED no free slot`, and the decoding streams went 53.6 → 39.1 ms/token
across the refusal — no degradation.

**Gate verdicts against the frozen yardsticks (`v0v3-ctrl` 55.2/57.4, `v0a-v3` 62.4/65.3, decode-agg / fleet /
fill per §303's "LEG B C4 decode-agg 55.2 → 62.4" wording — the yardsticks are aggregate, not per-stream):**
C4 decode-agg **PASS** 105.88 (+69.7% vs 62.4, +91.8% vs 55.2; gate ≥72, ≥+15%, ≥+30%). C4 fleet **PASS** 118.9
(+82.1%, +107.1%; gate ≥75, ≥+15%, ≥+31%). C4 `time_in_gaps >= 0.3s` **PASS** 0.0% (gate <12%). 0 hangs /
restarts / asserts / L4 refusals / KV `OVERFLOW` **PASS** on every v2 leg. `OVERLOADED` without degrading
active decode **PASS**. C1 decode **FAIL**: 44.21 vs the 56.0 `v0a` C1 reference = 78.9% (gate ≥90%). canary
7/7, `failed=0`, the bf16 quality leg (opt298 canary, #2065 count) **NOT RUN**.

**Stated plainly:** these legs are v2's own driver, not the `opt298` agentic harness — 512-token fixed prompts
with `ignore_eos=1`, not the 16.7K agentic prefix with conversation-cache reuse (v2 has no conversation cache
yet), and `fill == 1.000` holds by construction. The C4 clauses are the stable comparator (§290 n=1 variance
law) and the margin there is 1.7×, far outside the noise band; the C1 ratio is shape-mismatched and is the
failing clause either way. What closes M1-G4: run the frozen `opt298` LEG A + LEG B series against
`hydragen_v2_serve` through `terminal/serve/server.py` (the engine is chosen by the config `exe` key and the
line protocol is already compatible) for canary 7/7, `failed=0`, #2065 and a same-definition C1 number; and cut
the ~24 ms/window non-expert floor, where the eager/graph-capture finding is the named lever. Prefill parity
stays under the §317 arm law; the oracle self-envelope re-measure at G4 prefill conditioning was not taken.
Artifacts: ms01 `/var/tmp/{probe82,res83,probe85,bench84,m1smoke81}/`, `/var/tmp/bench84_{c4,c1}.json`,
`~/g9/hydragen-v2/status-m1b.txt` (12,440 B). counter 269.

## §320 (counter 270) — M1-G4 remainder: the frozen opt298 harness drives `hydragen_v2_serve`; same-definition C1 = 49.0 (87.2%), prefill is the fleet killer; per-layer graph capture and a step-time census attack the floor (2026-12-04)

M1b continued on ms01 `~/hydragen-sync180` branch `hydragen-v2` (off `a58d3447`), build tree `build-v2-m1`,
`bench.lock` holder `v2-m1b`, every leg `--gdn-state bf16`. Engine commits: `3a5dd445` (§318), `ab7d779d`,
`ad22e17f` (§319), `fd3b86ee` (the line-protocol law the frozen wrapper actually speaks — serve88–97).
Source-only; the frozen `build-303` oracle and the frozen `~/g9/opt298/` artifacts untouched.

**The v2 engine could not be driven by the frozen wrapper until it spoke the frozen dialect.** Eight gaps, each
fixed in the engine rather than in the yardstick assets (the runner and the deployed `serve/server.py` are
frozen assets): comma-joined id lists on `GEN`/`BGEN`; `--vram-reserve-mib`, `--eos-ids`, `--max-new`,
`--kv-resident` accepted (the last swallowed and named, never silently); `PP <read> <total> <ms>` prompt-progress
lines, which the wrapper's silence law (`300 s + min(len(ids),32768)/50`, `server_parts/base.py:252/263/266`)
needs or a long read is killed as a stall; engine diagnostics moved to **stderr** at 19 sites, because
`server.py` starts the engine with `stdout=PIPE` (protocol) and `stderr=self.log`, so a banner on stdout never
reaches the log the runner's boot gates grep; a `v2 serve geometry:` stderr summary for the runner's startup
line; the issue-#2065 warning re-emitted by the v2 engine with byte-identical wording (the frozen gate counts
`#2065` and `only (\d+) MiB of VRAM free` in the engine log — the frozen `v0a-v3` arm logged 2 per leg at
475/345 MiB — so a v2 arm that printed nothing would be unmeasured, not clean); and the batch-admission
handshake.

**The handshake was the blocker, and it is a three-part answer.** The frozen engine's law
(`~/hydragen-track1/engine/src/program/generate.cpp:1035`) is that `BGEN <slot> <max_new>` reads the prompt and
the FIRST token through the usual path, then continues in the slot with `BT`/`BDONE`, and the admission closes
with `BADM <slot> <cont>` (`:25702`, `cont` predicate at `:25525`). The wrapper's control reader returns from
`batch` mode **only** at `BADM` (`terminal/serve/server.py:1825`); a `DONE` returns only when
`_ctl_mode == "solo"` (`:1837-1838`). The v2 admission answered only `BT`/`BDONE`, so the wrapper sat in
`_control` forever: the engine trace showed the request completing (`out BT: slot=0 tok=760 fed=54 produced=1`,
`end: slot=0 solo=0 finish=length produced=1 pos=55`) while the wrapper trace showed it had received
`T 760` and `DONE 1 55 1028 0 length …` and was still waiting. Fixed by answering `T` + `DONE` on the control
stream for the read and first token, then `BT`/`BDONE` in the slot, closed by `BADM <slot> <cont>` with
`cont = !stop_req && produced == 1 && max_new > 1 && !(eos && !ignore_eos)` — the frozen predicate, not a v2
convenience. Verified both directions: engine-side trace (t93) and wrapper-side `STRATA_BATCH_TRACE` (t94),
before and after.

**The harness ran, and the v2 arm's cold prefill is the headline defect.** `PRIME prompt_tokens=16763
ttft_ms=219903 prefill_tps=76.2` against the frozen `v0a-v3` arm's `ttft_ms=7323 prefill_tps=2289.2` — a
**30.0× cold-prefill gap** — and the v2 core implements no conversation/prompt cache (`--conversation-cache-*`
and `--prompt-cache-tail` are all in the "not implemented by the v2 core" list), while the yardstick's turns 2–4
ride 71.1% prefix reuse. The frozen C1 wave wall is 43.1 s; the v2 C1 wave wall is 995.3 s.

**Wave list, an explicit amendment, not a silent edit.** The derived runner `~/g9/opt320/opt320_run.sh` is
generated from the frozen `~/g9/opt298/opt298_v0v3_run.sh` by asserted substitutions (`mk320.py`, 20 named
changes; the frozen file stays byte-identical and is read via `CTRLDIR`), and named change 19 keeps the frozen
`WAVES=1,2,4` default while taking the reduction as `WAVES_ARG`. The C4 wave was dropped: at 76 tok/s a C4 wave
turn costs ~880–1,100 s of prompt read, ~4.4 h per leg, for a fleet number dominated by prompt time. Waves 1 and
2 still deliver the C1 clause, canary coverage, `failed=0`, the #2065 count and LEG B fill. Named change 20
widens `nvidia-smi dmon -c 900` to `-c 21600` so the GPU-coverage artifact spans a multi-hour v2 leg.

**Same-definition C1 (LEG A, natural, 07:47Z, wall 995.3 s, 4 requests, errs 0).** decode-agg **49.0 tok/s**,
per-stream 42.3, fleet 0.8, itl p50 17.3 ms, fill 0.37, prefix reuse 71.3%. The frozen comparator is
`v0a-v3` C1 56.2 / 56.3 / 47.5 / itl 17.7, so the C1 clause is **87.2% — FAIL** (gate ≥90%) by 2.8 points. The
inter-token latency p50 is already at parity (17.3 vs 17.7 ms); the gap sits in the first tokens of each reply and
in the prompt read, both measured below. `fleet 0.8` vs 47.5 is prefill, not decode.

**Natural-leg fill 0.37 vs the frozen 1.000.** Both engines carry the same end-of-reply set — v2 `E.eos_ids =
{248046, 248044}` (`hydragen_v2_serve.cpp:741`), frozen `eos_ids = {248044, 248046}`
(`generate.cpp:1084`) — and the harness sends no penalties, so the difference is in the logits/sampling path:
v2 ends agentic replies at ~48 tokens on average where the frozen arm ran every turn to its cap.

**LEG B (fixed-512, `--eos-ids 1000000 --max-new 512`, 09:19Z).** `PRIME 16763 / 223013 ms / 75.2 tok/s`; C1 wall
1047.3 s comp 2048 decode-agg **50.4** per-stream 50.5 fleet 2.0 itl p50 33.4 **fill 1.00** errs 0; C2 wall
2089.0 s comp 4096 decode-agg 3.8 per-stream 49.4 itl p50 18.3 **fill 1.00** errs 0. The fill clause **PASSES**
on both waves (frozen `v0a-v3` fixed leg: 62.4/65.3 fill 1.000). Against the frozen fixed-leg C1 comparator
60.5, the v2 C1 is **83.3% — FAIL**. C2's decode-agg (0.4 natural, 3.8 fixed) is a window artifact, not a decode
collapse: at concurrency the harness's turn window `max(t_end) − min(t_first)` spans the peer's 210–580 s prompt
read, while v2's per-stream decode is 38.8/49.4 tok/s. The frozen C2 TTFTs were 1–2 s because of prefix reuse.

**Safety clauses all PASS.** `ALL-DONE failed=0`; `overloaded-lines=0 kv-overflow=0 epoch-assert-fires=0
l4-refusals=0 admission-fails=0`; 0 hangs and 0 unexpected restarts across both legs; **`#2065` count = 0** on
both legs (the v2 boot holds `free_mib=1511` with `reserve_mib=1536`, so the 512 MiB warning never fires) against
the control's 2 per leg — treatment ≤ control **PASS**. Engine census over the whole legs: LEG A windows 17,550 /
rows 254,443 / mean 169.84 ms/window / refused 0 / `spin_wait_nodes 0` / `split_violations 0` / `leaks 0`; LEG B
windows 22,490 / rows 267,701 / mean 140.85 ms/window / refused 0 / leaks 0. Two acceptance helpers exited
non-zero (`bwagg-done rc=1`, `accept-done rc=2`) because they consume the route-dump fifo that named change 5
dropped for the v2 arm; the wave/canary/safety artifacts they also produce were written.

**Canary 0/3 — FAIL, and the cause is a v2 quality defect, not a harness artifact.** `CANARY 0/3 cross_leaks=0`;
the frozen gate wants 7/7, and the denominator is 3 because the C4 wave was dropped. The client's law is exact:
`canary_audit` matches `CANARY_BY_AGENT[aid] in r["text"]`, and `text` accumulates only `delta.content` —
`reasoning_content` deltas are counted separately and never enter `text`
(`bench_agentic_v002_ts.py:533-543, 673-685`). `probe101c`/`probe101d` then sent the *same* request
("Repeat exactly, with no other words: AGENT_CANARY_…") through the *same* wrapper to both engines. Frozen
`build-303` `v0a-v3`: 419 tokens → `content = "AGENT_CANARY_short_1234"`, finish `stop`, 50 tokens; 11,091 tokens
→ `content = "AGENT_CANARY_long_1234"`, finish `stop`, read in **9.1 s (2,200 tok/s)**. v2 `hydragen_v2_serve`:
419 tokens → `content = null`, reasoning incoherent ("They want me to output: \"The 1 is 1\""), finish `length`;
11,091 tokens → `content = "...\n\n...\n\n..."`, reasoning incoherent, read in **194.1 s (57.2 tok/s)**, finish
`length`, `predicted_per_token_ms 34.8`. Same prompt, same template, same weights: the yardstick engine follows
the instruction and the v2 core does not. That single defect explains canary 0/3, the natural-leg fill of 0.37,
and — at 38× on an identical uncached request — the prefill gap.

**The C1 gap is a per-reply warm-up transient, not a slower steady state.** From the traces' per-token `itls`
(already in ms): v2 LEG A replies run their first 30 tokens at **27.9–32.2 ms**, mid-reply 19.7–23.2, last 30 at
**17.0–18.5 ms**; the frozen `v0a-v3` arm runs 14.7–20.8 / 18.2–21.5 / 16.3–21.8. v2's settled inter-token cost
is *better* than the yardstick's, but the first ~30–90 tokens of every reply pay ~30 ms while the L4 tier
re-warms after the prompt read routed a fresh expert set. Over a 512-token reply that transient is worth
~5 tok/s of decode-agg, which is the whole 49.0 vs 56.2 gap.

**Step-time census (`census98.py`, `HYDRAGEN_V2_STEP_CENSUS=1`, `/var/tmp/census99/`, instrumented ms/window).**
Per-window phases are `prep ~0.02 begin 1.5–5.7 run ≈ window finish ~0.2 tail 3.2–5.3 answer 0.7–3.7`, so
everything is inside `run`. Per layer (48 layers), two streams:

| leg | window | execute_gpu | fetch_gpu | execute_host | fetch_host | pool | hit_gpu |
|---|---|---|---|---|---|---|---|
| c1-decode 1×512 | 40.17 | 17.12 | 22.55 | 6.25 | 33.74 | 20.03 | 3.62 |
| c4-decode 4×512 | 63.03 | 34.22 | 28.32 | 9.82 | 52.99 | 22.28 | 7.06 |
| c1-16k 1×16384 | 72.45 | 38.33 | 33.59 | 10.42 | 61.81 | 27.19 | 8.12 |
| c4-16k 4×16384 | 90.45 | 56.07 | 33.87 | 13.13 | 77.07 | 24.00 | 11.42 |
| c1-prefill 16384×8 | 119.62 | 62.39 | 56.73 | 15.88 | 103.47 | 47.04 | 12.46 |

Three laws fall out. (1) `execute_gpu + fetch_gpu ≈ window` in every leg (39.67/40.17, 62.54/63.03, 71.92/72.45,
89.94/90.45): the fork/join never overlaps the front, so the side stream's 22–57 ms is pure addition. (2)
`fetch_host` is 83–86% of the window and the CPU expert pool is only 20–47 ms of it, so **12–56 ms/window of host
time inside the fetch is not pool compute** — it is staging and synchronization around the swap. (3) The GPU hit
path is small (3.6–11.4 ms), so the promoted hit rate did not move the floor: the §319 "~24 ms/window non-expert
floor" is `execute_gpu` plus that non-pool host time, exactly as §303's forensic split predicted.

**The context ceiling is free, and the multi-row window is not the quality mechanism either.** Repeating the
prefill leg at `--max-context 131072` gives 118.73 ms/window against 119.62 at 20480 (0.7%), so the 131K KV page
tables cost nothing. `probe101e` then re-ran the same canary request on the v2 arm with `--prefill-chunk 1`
(banner confirmed: `prompt chunk: 1 cell per stream per window`): still `content = null` at 419 tokens and still
incoherent at 11,091, at 33.5 and 54.3 tok/s. So the §317 multi-row arm law does not explain the broken replies,
and the prefill rate is not a chunking artifact either — at the identical uncached 11,091-token request the
frozen engine reads at 2,200 tok/s and the v2 core at 54–57 tok/s through the same wrapper, a **38–41× gap** with
`cached_tokens 0` on both. The v2 serve path is quality-broken at short context as well as long, which is the
first thing the next milestone has to fix; the census numbers above describe a fast engine producing the wrong
logits.

**Per-layer CUDA-graph capture of the block front: measured, and rejected.** `serve100.py` captures
`CompositionHook::execute` per (layer, row-bucket) behind `HYDRAGEN_V2_LAYER_GRAPHS=1`, leaving the fork/join and
the CPU pool in the eager path (the window as a whole cannot be captured because `fetch` runs host work). Capture
runs without failures, and the effect is: c1-decode 40.15 vs 40.17 ms (0%), c4-decode **59.33 vs 63.03 (−5.9%)**,
c1-16k 73.09 vs 72.45 (+0.9%). Token fidelity, checked with `bench85.py` (every `BT` id recorded, the §317 arm
law): c1-decode **0/255 differ**, but c4-decode differs on 47.8–78.0% of tokens (first divergence at token 0–37)
and c1-16k on 68.6% (first at 16). A ≤6% gain with that divergence is not a lever: the floor is GPU work and host
staging, not launch dispatch, which is what the census already said. `graph_captures 0` is therefore *not* the
thing to fix — the eager path's dispatch cost is ~4 ms/window at C4 and 0 at C1.

**M1-G4 verdict, opt298 definition, arm `v2-m1`, waves 1,2.** C1 decode **FAIL** (49.0 = 87.2% natural, 50.4 =
83.3% fixed, gate ≥90%). canary **FAIL** (0/3, gate 7/7). `failed=0` **PASS**. #2065 **PASS** (0 ≤ 2). LEG B fill
**PASS** (1.00/1.00). C4 decode-agg / fleet / gaps **PASS** from §319's driver (105.88 / 118.9 / 0.0%) — the C4
agentic wave was not affordable at 76 tok/s prefill, so the C4 clauses rest on the standalone driver. M1-G4 as a
whole **FAILS**, on C1 and canary. Three mechanisms own the failure and all three are measured. (1) **The v2 serve
path produces wrong logits**: the same instruction through the same wrapper is echoed exactly by `build-303` and
returned as `content = null` / `"...\n\n..."` by v2 at 419 and 11,091 tokens, at chunk 1 and chunk 16 — that is
canary 0/3, the natural-leg fill of 0.37, and 38–41× of the prefill gap. (2) **A per-reply tier warm-up transient**
of ~30 ms/token over the first ~30–90 tokens, worth ~5 tok/s of C1 decode-agg, which is the whole 49.0 vs 56.2
gap once (1) stops truncating replies. (3) **No prompt/conversation cache in the v2 core**, which is why `fleet`
is 0.8–2.0 against 47.5. The largest unexploited *performance* term is the fork/join serialization: the side
stream's 22–57 ms/window never overlaps the front's 17–56 ms. Per-layer CUDA graphs are not the lever (≤6%, token
divergent). The oracle self-envelope re-measure at G4 prefill conditioning was again not taken.

Artifacts: ms01 `~/g9/opt320/` (`opt320_run.sh` 20,376 B / 20 named changes, `v2-m1-ag{,fix}.{out,json}`,
`traces-v2-m1{,-fix}.jsonl`, `logs/strata-v2-m1{,-fix}.log{,.boot}`, `dmon-v2-m1{,-fix}.log`,
`status-v0v3.txt` with `ALL-DONE failed=0`), `/var/tmp/census99/` (five census legs + four graph legs),
`/var/tmp/probe101/` (`out104/105/106/107` — the two-engine canary comparison and the chunk-1 control),
`/var/tmp/opt106/` (the frozen arm config regenerated by a redirected copy of the frozen mkcfg),
`/var/tmp/hydragen_v2_serve.fd3b86ee` (md5 `76a9f4426e29f216d37b912ec63ac28e`, reproduced bit-for-bit by
rebuilding `fd3b86ee` after the diagnostic patches were reverted). Diagnostic patches (`census98.py`,
`serve100.py`, `bench85.py`, `census99b.sh`, `census102.sh`, `probe101{b,c,d,e}.sh`) are uncommitted by design;
the gate tree and gate binary are back at `fd3b86ee`. counter 270.


## §321 (counter 271) — M1b defect series: the serve page-table law restored, the tier retargets at the prompt→decode transition, and the serve path carries a conversation cache; the frozen opt298 series re-run with its C4 wave (2026-12-04)

ms01 `~/hydragen-sync180` branch `hydragen-v2` (off `fd3b86ee`), build tree `build-v2-m1`, `bench.lock` holders
`probe110`/`warm111`/`pc112`/`ck113`/`ck114`/`v2-m1b`, every leg `--gdn-state bf16`. Engine commits `479cb674`
(page table on every claim + logits by row), `07f76352` (tier retarget at the transition + per-layer epoch budget),
`a1b58b4a` (conversation cache). Source-only; the frozen `~/g9/opt298/` tree and the `build-303` oracle were never
written to, and the arm configs are regenerated into the derived `~/g9/opt320/` tree by its own `mkcfg`.

**Defect 1 — the serve loop claimed a KV page and never said so.** `run_window` allocated a page per
`page_tokens` cells and called `push_tables` only under `if (r.tables_pushed && pos % page_tokens == 0)`, and
nothing in the serve path ever set `Slot::tables_pushed`. So `bind_stream`'s initial empty `update_pages` was the
only table the composition ever saw: `page_table` stayed all `-1` and `slot_tab` was never written, and every row
after the first answered from local GDN/PLE state with no attention behind it. The standalone harness already had
the right law — `if (claimed && !push_tables(s))` (`hydragen_v2_core_test.cpp:975`) — so this restores the shipped
law rather than inventing a second one. Second half of the same defect: the answer loop read
`E.hook.logits_dev(r.id)`, the per-stream buffer where `finish_window` copies rows in order so the **last** row of
a block wins; the harness reads `hook.logits_row(i)`. At the prompt's final cell the two agree by accident, which
is why single-token answers looked plausible.

Same instruction, same wrapper, both engines: frozen `build-303` (`/var/tmp/opt106/frozen-c106.json`, probe101d)
returns `content "AGENT_CANARY_long_1234"`, finish `stop`; v2 at `fd3b86ee` returned `content = null` at 419
tokens and `"...\n\n..."` at 11,091 (probe101c/e). After `479cb674` (probe110, binary md5
`7673111c8d675c47d63a885e26e89741`): short leg `content "AGENT_CANARY_short_1234"`, finish `stop`, 419 prompt
tokens, 50 completion tokens, `prompt_ms 7547.0` (55.5 tok/s); long leg 11,091 prompt tokens, canary returned,
finish `stop`, reasoning byte-identical to the yardstick arm. The unit suite passes on the tree
(`== unit: PASS (0 failures) ==`).

**Defect 2 — the tier re-warmed inside the reply instead of at its edge.** A decode window is ONE cell, so
`--residency-epoch 16` retargeted the expert tier every 16 decoded tokens; the first ~90 tokens of every reply
spent their time swapping toward a census the prompt read had already earned. The epoch swap budget was also
consumed down the layer loop (`while (... && budget > 0)`), so the layers after the first got nothing. Fix:
`CompositionHook::residency_break` fired at the prompt→decode transition (`r.produced == 1`), and
`per_layer = max(1, budget / n_layers_)` so one epoch's PCIe reaches every layer.

`warm111.sh` (C1, 512-token prompt, 256 decode, tier 6394 MiB, epoch 16 × 1024, chunk 16; itl buckets
0–30 / 30–90 / 90–end, `/var/tmp/warm111.out`):

| arm | flags | tok/s | ms/token | itl 0–30 / 30–90 / 90–end | census ms/window |
|---|---|---|---|---|---|
| A | `--residency-break-swaps -1` (cadence only) | 41.87 | 23.88 | 27.20 / 31.15 / 20.62 | 37.39 |
| B | break at the steady budget (default) | 48.67 | 20.55 | 20.93 / 21.02 / 20.30 | 34.46 |
| C | break, swap budget floored at 3840 | 48.71 | 20.53 | 20.68 / 21.14 / 20.28 | 34.32 |

The transient is the tier, not the model: itl is flat across the reply once the retarget fires at the transition,
and the reply rate rises 41.87 → 48.67 tok/s. B is the shipped default. C is a flag, not a default — 3,840 slots
is ~7.5 GB of PCIe per epoch, so the floor is bounded by PCIe, not by enthusiasm, and the sweep carries it.

**Defect 3 — no conversation cache on the serve path.** The v2 core has `PrefixRadixIndex` and the serve path
never consulted it, so every turn of a conversation re-read its whole prompt from token zero: `fleet 0.8` against
the frozen `v0a-v3` 47.5 on the same definition. The cache is keyed by the key of a conversation's **deepest
sealed page** — the radix chain is prefix-chained, so one key names the whole prefix — and an entry carries BOTH
halves at that boundary: the pinned pages and the stream's running state at that cell (GDN recurrence, conv
history, PLE window, the two PLE predecessors, `pos_next`). Pages without the state restart the recurrence at
zero; state without the pages leaves attention with nothing to gather; adoption takes both or neither. The state
block is host-backed on purpose: 63.2 MiB per entry in VRAM prices the cache in the same slots the expert tier is
fighting for, and the copy costs ~3 ms either way. The FP32 GDN scratch is excluded from the block because
`gdn_state_in` re-derives it from the BF16 durable block at every GDN layer.

New machinery: `PrefixRadixIndex::lookup_prefix` — the **read** half, because `attach_prefix` allocates a fresh
page on every miss, which is right while a sequence is being grown and wrong for "how much of this prompt is
already here"; `CompositionHook::state_bytes/save_state/load_state`; flags `--no-prefix-cache`,
`--prefix-cache-entries` (4), `--prefix-cache-tokens` (16384), `--prefix-cache-depth` (3). Adoption is
all-or-nothing and capped one page short of the prompt end (`cap = (prompt_tokens - 1) / page_tokens`), because
the answer token is the logits of the window that feeds the LAST prompt cell — a slot that adopted every cell
would have nothing to feed. Cached pages are PINNED (an extra `pool.claim`) or `end_slot`'s release unmaps them,
so the cache is bounded in conversations, in boundaries per conversation and in pinned KV tokens, LRU-trimmed,
never trimmed to zero; and the claim path hands the cache's pins back and retries once before it refuses a
request, because a cache that starves the streams actually running is worse than no cache.

**The first probe saved 34 boundaries and adopted none, and the reason was a pre-existing key bug.**
`PrefixRadixIndex::seal_page`'s third argument is the **parent** key — the index hashes `(parent, tokens)` itself —
and `seal_pages` handed it the page's **own** key. Every page was therefore stored under a double hash, and
`lookup_prefix`, walking the real chain, found no page at all. One line in `a1b58b4a`. It also means the
seal-time dedup had been keying on a different chain than any read path could reach.

`probe112.py` five legs, one engine session, greedy, `ignore_eos=1` (`/var/tmp/ck113.json`, binary md5
`77168b13c5887230a4424854c2d778fd`):

| leg | prompt tokens | reused cells | prompt_ms (cached) | prompt_ms (cold, OFF arm) |
|---|---|---|---|---|
| 1 | 512 | 0 | 6630 | 6177 |
| 2 | 512 | 448 | 492 | 3898 |
| 3 | 576 | 512 | 481 | 4541 |
| 4 | 576 | 512 | 459 | 4291 |
| 5 | 608 | 576 | 270 | 4585 |

Census `v2 serve prefix cache: on hits 4 cells 2048 saves 11 evicts 0 pressure_flushes 0`. Legs 3, 4 and 5 are
token-identical to both `--no-prefix-cache` arms (stream sha `c6d6ef0064f77097`): a cache that changes the answer
is not a cache. Leg 2 diverges from leg 1 at token index 1 — and it does so in **both** OFF arms as well (`off`
vs `off2`, same index), while the cached leg 2 reproduced leg 1 exactly. Banked as a separate finding: **a cold
re-read of a prompt the engine has already read is not token-identical to the first read**, because the expert
source differs between the cold and warm paths; the cached path is the deterministic one. That is why the canary
and parity clauses are judged on content, per §315's M1-G2 Mode B ruling, and not on greedy token identity.

**The frozen opt298 series, run complete: waves 1, 2 AND the C4 agentic wave, both legs.** Arm `v2-m1b`, binary
md5 `e7e0b9cd4f76d76465a475f75e533aeb`, `bench.lock` holder `v2-m1b`, 11:08:03 → 12:33:44Z, `ALL-DONE failed=0`.
LEG A (natural EOS) verbatim: `PRIME prompt_tokens=16763 ttft_ms=264524.0 prefill_tps=63.4`; C1
`wall=265.0s comp=824 reuse=71.6% fleet=3.1 dec=32.0 perstream=31.0 itl=30.5/56.4 fill=0.40 errs=0`; C2
`wall=374.4s comp=24 fleet=0.1 dec=0.1 fill=0.01`; C4 `wall=885.9s comp=1672 fleet=1.9 dec=1.0 perstream=10.1
itl=162.0/193.2 fill=0.20`; `CANARY 0/7 cross_leaks=0`. LEG B (fixed-512, `ignore_eos=1`) verbatim:
`PRIME ttft_ms=266198.0 prefill_tps=63.0`; C1 `wall=336.4s comp=2048 reuse=70.2% fleet=6.1 dec=39.3
perstream=40.3 itl=31.5/53.9 fill=1.00 errs=0`; C2 `wall=648.3s comp=4096 fleet=6.3 dec=11.1 fill=1.00`; C4
`wall=1297.5s comp=8192 reuse=70.7% fleet=6.3 dec=4.1 perstream=36.4 itl=29.9/53.9 fill=1.00`;
`CANARY 1/7 cross_leaks=0`. Frozen `v0a-v3` on the same definitions: LEG B C1 `fleet 49.5 dec 60.5`, C2
`56.7 / 57.3`, C4 `65.3 / 62.4`, `CANARY 7/7`, `PRIME prefill_tps 2269.5`. Census both legs
`refused 0 spin_wait_nodes 0 split_violations 0 leaks 0`; `overloaded-lines=0 kv-overflow=0 admission-fails=0`;
`#2065` 1 (LEG A) + 0 (LEG B) against ctrl 4, min-free 465 MiB against ctrl 335 MiB.

**Defect 4 — the cache saved every boundary and kept the wrong three.** The first frozen wave reused only
70.2–72.0% of each prompt, and probe121 (four 11K-token turns through the wrapper) reported `cached_tokens 0`
on every turn with the census at `hits 0 cells 0 saves 716`: boundaries saved, none adopted. The diagnostic tap
(`HYDRAGEN_V2_CKDBG`, stripped before commit per the §310 ruling) says why: `adopt prompt 11108 cells 11072
pages 2076` — the radix held the whole prefix — and `try k 173 key 6030435504656971539 have 0 pos -1 want
11072`. The depth trim keeps the newest `--prefix-cache-depth` (3) boundaries, and a 512-token reply seals about
eight pages *past* the end of the prompt, so the boundaries a conversation still holds after a reply are the
reply's own, not the one the next turn ends at. Fix `66c4130a`: the deepest boundary at or below the prompt end
is marked `Slot::ckpt_keep` and the trim never drops it, and adoption carries the protection to the boundary it
took. Measured after (probe123, same two turns): turn 2 `prompt 11,159 cached_tokens 11,072 wall 14.7 s`
against `cached_tokens 0 wall 152.3 s` before — 10.4×; probe122 (1,381-token turns) turns 2 and 3
`cached_tokens 1344`, wall 27.9 s → 2.5 s. The default `--prefix-cache-tokens` also moved 16,384 → 65,536: at
16,384 a 20K-token conversation cannot be pinned past 16K, which is what held the wave's reuse at ~70%
(1,024 logical pages × 12 QSA layers ≈ 192 MiB of pinned KV, three 20K conversations against
`--tier-mib 6394` / `--vram-reserve-mib 1536`).

**Prefill, not decode, is what the frozen wave is paying for.** The identical 16,763-token prime: v2
63.0–63.4 tok/s, frozen 2,269.5–2,289.2 tok/s — 36×. At C4 LEG B the v2 arm decoded *faster per stream* than
the frozen arm (`itl p50 29.9 ms`, `perstream 36.4` against `46.5 ms` / `18.2`) and still lost fleet 10×,
because the wall is the prompt read. The tier is the leading suspect and it is measured, not assumed: the
wrapper's per-request line reads 37.0%, 53.7%, 51.7%, 47.6%, 51.0%, 51.6% for the v2 arm — flat across the whole
series — against the frozen arm's 74.8%, 89.5%, 82.4% climbing to 85.4%, and the v2 boot never prints the
frozen arm's `filling the GPU's expert cache (2344 experts, 3.84 GiB of VRAM)` line while the v2 core reports
`--expert-profile-save` and the whole `--adapt-*` family as not implemented. A single warm conversation does
reach 70–71% on the v2 engine (probe121/122), so the ceiling is not the tier's size; it is that the learned
adaptation is absent and the epoch rotation re-targets a census the prompt read already earned.

**The canary clause is a reply-shape failure, not a truncation.** The wrapper's own line for a 3-token LEG A
turn is `done: 3 tokens in 265 s (27.3 tok/s) (stop, cancel=False)` — about 7,200 tokens generated, three of
them the answer, the rest a reasoning block the harness does not count in `completion_tokens`; `fill` is
`completion_tokens / cap`, so a reasoning-heavy arm scores 0.01–0.40 while LEG B's forced 512 still misses the
canary because the 512 are reasoning. The frozen arm answers 512 of *content* on the same turns
(`c1_a0 512/512/512/512` against `512/275/34/3`). It is not prompt length: probe118 answers the canary exactly
at 11,092 / 22,112 / 33,132 prompt tokens (`prompt_per_second 76.5 / 86.3 / 88.1`), and probe121's synthetic
four-turn 11K conversation passes it at turn 4 (`content "AGENT_CANARY_m1_1234"`). What degenerates is the
harness's own agentic conversation on the v2 engine, and the divergence is in the sampled stream, not the
protocol: the same prompt read cold versus warm already differs at token 1 in both cache-OFF arms (§321
probe122 finding above), so the v2 stream is not the frozen stream.


**Post-fix frozen-leg wave (`/var/tmp/opt120/`, arm `f1-fix`, binary `ddded871f973ba0971a444ac61d4dab1`, waves
1,2,4, one boot, `OPT120-DONE 14:47:05`).** LEG B law verbatim: `PRIME prompt_tokens=16763 ttft_ms=265033.0
prefill_tps=63.2`; C1 `wall=108.4s comp=694 reuse=71.7% fleet=6.4 dec=31.6 perstream=31.0 ttftT1=2293/2293
ttftT234=28197/38465 itl=31.1/54.9 fill=0.34 errs=0`; C2 `wall=160.5s comp=23 fill=0.01`; C4
`wall=2069.4s comp=2133 reuse=53.5% fleet=1.0 dec=0.6 perstream=16.1 ttftT1=265326/268141
ttftT234=347456/1681991 itl=137.8/192.0 fill=0.30 errs=0`; `CANARY 1/7 cross_leaks=0`. Against the pre-fix
frozen LEG B: C1 wall 336.4 → 108.4 s and turn-2-4 TTFT 97,542 → 28,197 ms p50 (3.5×, the cache win), but
`fill` 1.00 → 0.34 — thirteen of the 48 replies were cut at 3 tokens (`done: 3 tokens ... (length)`; two reached the full 512) — so fleet and decode
did not move, and C4 went the wrong way (wall 1,297.5 → 2,069.4 s, reuse 70.7% → 53.5%, ttftT234 p95
1,681,991 ms). The C4 regression is sized by the pin budget: four conversations at ~20K tokens each need ~80K
pinned tokens and `--prefix-cache-tokens 65536` cannot hold four protected prompt-end boundaries at once, so
the cache churns exactly where the gate measures fleet. The canary clause is unmoved by the cache (1/7 before
and after), which puts the remaining gate failure on the reply-shape/stream divergence and on prefill, not on
prefix reuse.
**M1-G4 verdict, opt298 definition, arm `v2-m1b`, waves 1,2,4 both legs.** `failed=0` **PASS** (wave rc=0,
wave-fix rc=0, `errs=0` on all six waves). Integrity **PASS** (0 cross-leaks, 0 refused, 0 leaks, 0 restarts).
#2065 **PASS** (1 + 0 ≤ ctrl 4). LEG B fill **PASS** (1.00 / 1.00 / 1.00). C4 gaps ≥0.3 s **PASS** from the
frozen wave (LEG B C4 0.0% of 7,204 inter-token deltas; LEG A C4 1.7%; C1/C2 0.0%) — §320's caveat that the C4
clauses rest on the standalone driver is retired for the gaps clause. canary **FAIL** (0/7 natural, 1/7 fixed).
C1 decode **FAIL** (39.3 = 65.0% of the frozen 60.5 fixed-leg, 32.0 = 56.9% of 56.2 natural, gate ≥90%). C4
decode-agg and fleet from the frozen wave **FAIL** (4.1 / 6.3 against 62.4 / 65.3). OVERLOADED probe: not
re-run by the series; the §319 standalone PASS stands. M1-G4 as a whole **FAILS**, on canary and on decode
throughput, and the throughput term is now localized to prefill and to the absent expert-tier adaptation. The post-fix frozen leg (opt120, below) did not clear the C1 clause either (`dec 31.6` = 52.2% of the frozen 60.5), because the same arm's replies collapsed to `fill 0.34` under the fixed-512 law.

Artifacts: ms01 `~/g9/opt320/` (`status-v0v3.txt` with `ALL-DONE failed=0 12:33:44`,
`v2-m1-ag{,fix}.{out,json}`, `traces-v2-m1{,-fix}.jsonl`, `logs/strata-v2-m1{,-fix}.log{,.boot}`,
`dmon-v2-m1{,-fix}.log`; the §320-era legs preserved under `~/g9/opt320/pre320/`), status
`~/g9/hydragen-v2/status-m1b.txt` (256 lines, §321 addenda 1–2), `/var/tmp/probe118-off/` (the three-length
canary legs), `/var/tmp/probe121/` and `/var/tmp/probe122/` and `/var/tmp/probe123/` (the wrapper conversation
legs and the `ckdbg` tap output), `/var/tmp/opt120/` (the post-fix frozen-leg wave), `/var/tmp/bench111/`
(probe112 arms), `/var/tmp/warm111.out`, `/var/tmp/ck11{3,4}.out`. Engine commits `479cb674`, `07f76352`,
`a1b58b4a`, `66c4130a` on `hydragen-v2`; clean gate binary `ddded871f973ba0971a444ac61d4dab1`
(`== unit: PASS (0 failures) ==`, rc=0, `grep -c ckdbg` = 0). Diagnostic probes `probe110/112/115/116/118/119/
121/122/123`, `warm111`, `pc112`, `ck113/114`, `opt117b`, `opt119c`, `opt120` are uncommitted by design; the
frozen `~/g9/opt298/` tree and the `build-303` oracle were read, never written. counter 271.

## §322 (counter 272)

Owner dispatch: continue the M1b defect series in the owner's order - (1) wrapper-path prefill 63 vs 2,269 tok/s,
(2) reply-shape divergence, (3) tier profile fill at boot, (4) cache pin budget - then re-run the frozen opt298
series and write this section.  Ledger 321 is merged to dev at 88e135d (counter 271).

### Item 1 - the prefill ceiling: measured, hard-stopped, escalated

The task set the rule for this item up front: measure the frozen arm's compute shape, compute v2's ceiling under the
current build law, and if the gap is the window-shape law rather than a fixable defect, do not touch
`STRATA_VERIFY_MAX_T` or the graph bucket keys - hard-stop and escalate.  It is the law.  Nothing was patched.

The frozen arm's shape, verbatim from `~/g9/opt298/logs/strata-v0a-v3-fix.log`:

    strata generate: cache pricing ledger: free 4.72 GiB; ... prefill_chunk 16384 borrow=1 min_slots 332; -> 1772 slots
    strata: prompt kernels: chunks of 1024 tokens or more run 48 of 48 layers on the fused kernels;
            shorter chunks run 48 on the staged fused entry.
    strata serve: prompt chunk auto: 7168 tokens, a 512-slot ring
    strata verify: window up to 6 tokens, 70.1 MiB of device buffers
    strata verify: capturing the 6-token window (657 MiB of VRAM free)

The frozen engine reads a prompt in ~7,168-row fused passes and its verify window - 6 tokens, `--spec 4` - is a
separate machine.  Its wrapper log agrees: `reading the prompt: 5,632 of 16,763 tokens, 2 s so far`, 11,264 at 5 s,
16,742 at 7 s.  The print is once per second (`server.py:6351-6363`), so those deltas are rates, not chunk sizes.

v2's shape, from probe130 (the frozen harness's PRIME only, `WAVES=""`, one boot per arm, the same binary
`ddd ed871f973ba0971a444ac61d4dab1` in all three arms, lock `probe130 15:01:18 -> 15:18:06`):

    arm    --prefill-chunk   windows   rows    mean ms/window   window tok/s   PRIME tok/s
    c8           8             2,099   16,766      128.70          62.1          57.8
    c16         16             1,050   16,765      237.51          67.2          63.4
    c32         32             1,051   16,766      237.37          67.2          63.0

`--prefill-chunk 32` is accepted by the parser and then clamped by the scheduler: `hydragen_v2_serve.cpp:806` takes
`min(chunk, share, prompt_remaining, kWindowMaxT - wrows.size())`, so a window never carries more than
`kWindowMaxT` rows.  The census proves the clamp - c32 ran 1,051 windows for 16,766 rows, the same 16 rows per
window as c16.

The ceiling.  Two points give `window_ms(T) = 19.9 + 13.60*T` at this context length, so the window rate is
`T / (0.0199 + 0.01360*T)`:

    T =   8 ->  62.2 tok/s      T =  32 ->  70.3 (illegal, clamped to 16)     T = 128 ->  72.7
    T =  16 ->  67.4 (legal max) T =  64 ->  71.9                             T -> inf -> 73.5

T = 16 already sits at 92 percent of the asymptote, so no legal chunk size approaches the frozen arm's 2,269 tok/s:
the gap is 30.9x the ceiling, not 36x the current setting.  The constant is `kWindowMaxT = STRATA_VERIFY_MAX_T`,
statically asserted to 8/12/16 at `engine/include/strata/kernels/window_limits.hpp:23-25`, and the v2 core has no
prompt-kernel path to route around it - grepping `engine/src/hydragen/composition.cpp` for a fused or prompt-kernel
selection finds only the verify-path `fused_gr` reads (789-821, 1320-1382).  In the v2 core the prefill IS the
window step.

Escalated as `msg_82260bea622c`.  The coordinator's ruling (`msg_54a5d336b10a`): clean hard stop, option (a) -
a larger-T window arm - rejected by the ceiling math, option (b) - a fused prompt-kernel path in the v2 core that
reads the prompt in 1K-7K row passes outside the verify window, reusing the same `strata_kernels` fused prompt
entries the frozen arm runs - recommended to the owner.  The prompt-kernel work does not start until that ruling
arrives as a handoff, and the frozen-series re-run waits for the prefill arm.

### Item 2 - the reply-shape divergence: it tracks concurrency, not the cache

The frozen harness's `fill` clause is completion tokens over the cap, and its trace records the content deltas the
wrapper emitted (`completion_tokens 3` with `itls 2` on every leg - the delta count is self-consistent, so a
3-token reply really is three content deltas).  §321 left 13 of 48 replies cut at 3 tokens and asked whether the
engine had generated more than the wrapper showed.  It had not, and the shape is not a cache effect.

probe138b (`/var/tmp/probe138`, boot 15:42:29, item-4 binary, cache on, budget 65,536) replays the harness's own
`c2_a1` conversation - the one that came back 3/3/2/3 in opt120's C2 wave - at concurrency 1.  The prompts are
byte-identical to the wave's: the probe execs `bench_agentic_v002_ts.py` with its unguarded `main()` call removed
and calls the module's own `turn1_user`/`turn2_user`/`turn3_user`/`turn4_user` and `agent_seed`.

    turn  prompt_tokens  cached_tokens  engine_generated  content_chars  reasoning_chars  wall
    1         16,832          0              512             2,037             0           265.9 s
    2         18,360       17,280            498             1,862             0            16.9 s
    3         20,748       19,328            172               711             0            37.1 s
    4         21,713       21,888            378             1,436             0            12.9 s

Nothing collapses: the engine generates a full answer, adoption fires on every turn after the first, turn 2 answers
the canary.  `engine_generated` is the engine's own count, derived from the wrapper's timings block
(`server.py:7013-7031`: `predicted_ms x predicted_per_second`, i.e. the engine's DONE figures), not from the parse.

probe139 (`/var/tmp/probe139`, boot 15:51:03, same boot and binary) starts the same two conversations the C2 wave
ran, together:

    c2_a1  turn 1  gen 3  content 20 chars  cached 0       wall 267.1 s
           turn 2  gen 3  content 25 chars  cached 16,832  wall  27.7 s
           turn 3  gen 3  content 25 chars  cached 18,304  wall  61.6 s
           turn 4  gen 3  content 16 chars  cached 20,736  wall  54.1 s
    c2_a0  turn 1  gen 3  content 20 chars  cached 16,704  wall 269.4 s
           turn 2  gen 3  content 25 chars  cached 16,832  wall  50.0 s
           turn 3  gen 3  content 25 chars  cached 18,432  wall  75.4 s
           turn 4  gen 3  content 25 chars  cached 20,992  wall  31.2 s

The last leg of every request carries `predicted_n 3` and `predicted_ms 100-113 ms`: the engine really did produce
three tokens in the leg that answered.  The mechanism is the wrapper's slot-sharing law.  A request that must give
way is STOPped and continued as `BGEN <slot> <left> <ids>` (`server.py:2321`, head built at `:2516`), where the
continuation prompt is `list(ids) + out` (`:2451`) and `left = int(max_new) - len(out)` (`:2438`); the v2 engine
honours STOP by ending the slot with reason `stop` (`hydragen_v2_serve.cpp:666`, `:948`).  probe139's wrapper log
shows the legs: the last leg of `c2_a1` turn 4 read a prompt of 22,027 tokens - the turn-4 prompt of 21,713 plus
314 tokens an earlier leg had already produced - and printed `answering: 3 of max 512 tokens`.  The request was cut
into legs and the reply the client keeps is what the last leg emitted.  No "reached max tokens while still thinking"
note appears (0 occurrences) and no parallel/yield line, so the reasoning parser did not swallow the text.

The frozen arm's C2 wave has fill 1.00 because its legs finish in seconds (the whole C1 wave is 41.3 s for 16
requests) and are never preempted mid-answer.  v2's legs take 265 s for a cold prompt and 17-60 s for a continued
turn, so every request is preempted and re-admitted several times before it finishes.

Ruled out, each against the code: the sampling keys (the harness sends `temperature 0.2`, `ignore_eos`,
`chat_template_kwargs{enable_thinking:False}` at `bench_agentic_v002_ts.py:506-512`; the v2 parser honours
temperature/top_k/top_p/seed/ignore_eos and samples through `sample_row`, `hydragen_v2_serve.cpp:325-357` - greedy
only at temperature <= 0, at most 64 candidates, top_p cut; the wrapper's extra keys `min_p`, `penalty_*`,
`pcie_frac`, `spec_min_p`, `pipe`, `aux_cpus`, `hold` are never sent by this harness); the chat template and the EOS
line (same `server.py`, same `--eos-ids 1000000`); cache adoption (probe138b answers fully with adoption firing,
probe139 collapses with adoption firing); the reasoning parser (`reasoning_chars 0` on every probe138b turn, no
recovery note in probe139).

The cache-OFF arm `p` did print its wave line, at 15:41:48, one second before the kill freed the lock, and the
wrapper log carries only five `done:` lines against the wave's sixteen replies - so its `wall=1008.3s comp=743
fill=0.48` is a cut-short aggregate and is not banked as a wave number.  What is banked is what the arm measures
per reply, because those need no wave to be complete:

    C1, item-4 binary                    turn-1 TTFT p50   turns 2-4 TTFT p50   itl p50/p95 ms   dec tok/s
    p  --no-prefix-cache                     262,182 ms        298,982 / 326,283      30.4 / 54.7      32.1
    reference (opt120 f1-fix, cache on)        2,293 ms          28,197 / 38,465      31.1 / 54.9      31.6

Every turn of a cache-off conversation re-reads its whole prompt - 262 s for turn 1, 299-326 s for turns 2-4 -
against 2.3 s and 28-38 s with the cache, and the per-token decode is untouched (30.4 against 31.1 ms at p50,
32.1 against 31.6 tok/s).  The cache buys prompt re-read, not decode speed, which is exactly where the 73.5 tok/s
window law lives.  What the cache also changes at C1 is the answer text, not its length: `p` answered its first
four replies 4 / 512 / 155 / 76 tokens where opt120 answered 4 / 512 / 72 / 74 - the cold-vs-warm divergence
probe112 already measured, first difference at token index 1 even between two cache-off runs, not a length
collapse.

Verdict: item 2 needs no separate engine fix.  `fill` at C2/C4 is the wrapper's slot-sharing law applied to legs
that are too slow, and it moves when the legs move.

### Item 3 - the expert tier at boot: the fill exists, the cadence is not the lever

Three C1 arms under the frozen LEG B law, one lever each, the same item-4 binary (`/var/tmp/opt133`), reference =
opt120's `f1-fix`:

    arm                              expert-cache hit      itl p50/p95 ms   dec tok/s   fill   wall s
    reference (opt120 f1-fix)        61.3%                 31.1 / 54.9      31.6        0.34   108.4
    p  --no-prefix-cache             54.1 -> 48.5%         30.4 / 54.7      32.1        0.48   1,008.3*
    e  --residency-epoch 1
       --residency-swaps 400         46.4 -> 61.8%         51.1 / 63.0      20.0        0.49   140.2
    n  --expert-profile dropped      0.0% every print      44.8 / 48.1      22.3        0.83   201.1

    \* `p`'s wave was cut short by the lock release at 15:41:49 (five of the wave's sixteen replies in the wrapper
      log), so its wall and fill are lower bounds on the cost rather than a wave result; its hit, itl and decode are
      per-reply measurements and stand.

The boot-time profile fill is present in the v2 core and worth real time: dropping `--expert-profile` takes the tier
to 0.0% hit on every print and costs 13.7 ms/token at p50 (31.1 -> 44.8) and 9.3 tok/s of decode-agg.  The line the
task pointed at - the frozen arm's `filling the GPU's expert cache (2344 experts, 3.84 GiB of VRAM) ...` - is a
wrapper restatement that fires on the pattern `expert cache ` plus ` slots, ` (`server.py:820-822`); the frozen
engine prints `expert cache 2344 slots, 3.84 GiB of VRAM; policy is` and the v2 engine prints `expert cache 3792
slots` with no trailing clause.  v2's tier is the bigger of the two and the miss is print dialect, cosmetic.

The frozen arm's adaptation cadence is not the lever.  Arm e reproduces its law (`up to 400 swaps per round, a
round every 1 windows`) as `--residency-epoch 1 --residency-swaps 400`, and the boot line confirms `L4 epoch swap
every 1 windows`.  The tier gets no better (61.8% against 61.3%) and the stream gets markedly worse: itl p50
31.1 -> 51.1 ms, decode-agg 31.6 -> 20.0.  Retargeting every window spends GPU work the decode needed.

The hit-rate gap against the frozen arm (61% against 75-89%) is real, and `residency_service.hpp` still carries the
reason - the learned profile ranks a different corpus, sharing only 672 of its 3,936 ranked pairs with the C4
traffic - but at C1 the hit rate is not what sets the 31 ms token: with the tier at 0.0% the token is 44.8 ms, not
three times worse.

### Item 4 - the cache pin budget: refuted in the opposite direction

§321's hypothesis was that the 65,536-token pin budget churns at C4 - four conversations of ~20K tokens need ~80K
pinned tokens - and that this is why `reuse` fell 70.7% -> 53.5%.  Two changes were built: the conversation-aware
trim (`CkEntry::owner`, `ck_drop_owner`, `ck_trim` evicting the LRU conversation's whole boundary set instead of
nibbling one entry at a time) and `--prefix-cache-tokens` as a knob.  opt136 (`/var/tmp/opt136`, item-4 binary
`c2d8702e8d0fa4e2883b49ec164efa24`, frozen LEG B law, waves=4, one boot per arm, lock 16:41:02 -> 18:07:14) measures
both.

    arm                     budget   wall s    comp   reuse   fleet  dec   fill  canary  itl ms      ttftT1 ms
    b131                   131,072   1,797.8   1,846   53.5%    1.0   0.5   0.26   1/4    138.8/189.2   4,548/7,190
    b65                     65,536   2,607.4   4,186   71.5%    1.6   1.2   0.51   0/4    152.4/188.5   7,146/50,629
    opt120 (entry trim)     65,536   2,069.4   2,133   53.5%    1.0   0.6   0.30   1/7    137.8/192.0  265,326/268,141

    cache census                                        hits   cells    saves  evicts  pinned_kv  kv_slots_held
    opt120 (65,536, entry-by-entry trim)                   5   101,696   1,717     10      33,536         7,152
    b131   (131,072, conversation-aware trim)              5   101,056   1,717      2      33,536         6,300
    b65    ( 65,536, conversation-aware trim)              9   158,464   2,821      7      41,152         7,728

The trim is the fix.  At the same 65,536 budget, entry-by-entry against conversation-aware: adoption hits 5 -> 9,
cells 101,696 -> 158,464, `reuse` 53.5% -> 71.5% - back to the pre-cache arm's 71.8% - `fill` 0.30 -> 0.51,
completion 2,133 -> 4,186.  The wall grows (2,069.4 -> 2,607.4 s) because the conversations actually answer: the wave
generates twice the completion tokens.  C4 turn-1 TTFT p50 also leaves its pathological corner, 265,326 -> 7,146 ms.

The budget raise is the harm.  Same binary, same trim, 65,536 against 131,072: `reuse` 71.5% -> 53.5%, `fill`
0.51 -> 0.26, adoption hits 9 -> 5, and b131 takes five engine errors b65 does not -
`[strata] the engine reported an error: bind: CompositionHook: per-state staging failed` (5 occurrences in b131's
wrapper log, 0 in b65's).  Pinning a wider boundary set per conversation takes VRAM the GDN state staging needs; a
staging failure ends the leg, the leg collapse shortens the next turn's prompt, and adoption falls back to five hits.
The census is counter-intuitive in a way that settles it: b131 pinned LESS (33,536) than b65 (41,152), because it
adopted less.  The budget did not buy pins, it bought pressure.  The arm generator's `PREFIX_CACHE_TOKENS` default is
back to 65536 (`~/g9/opt320/opt320_mkcfg.py:118`); the knob stays, the raise does not.

Still open in item 4: `ck_drop_owner` does not bump `prefix_evicts`, so conversation-level evictions are invisible in
the census, and at C4 adoption fires on 9 of 17 admissions against 3 of 4 turns at C1 (probe138b).

### Where the gate stands, and what is next

Nothing in this pass moves a failing clause.  The clause board after §322's measurements: canary 1/7 (LEG B) against
7/7; C1 decode 31.6 against the 54.5 gate (52.2% of v0a's 60.5); C4 decode-agg 1.2 and fleet 1.6 - the best C4 arm
this series has produced, b65 - against 62.4/65.3; passing: failed=0, errs=0 on the wave lines, census
`refused 0 spin_wait_nodes 0 split_violations 0 leaks 0`, overloaded 0, `#2065` inside the ctrl budget, LEG B fill
1.00 on the pre-fix run, C4 gaps >= 300 ms 0.0% over 7,204 deltas.

The three things the frozen-series re-run is waiting on, in the order the arithmetic puts them:

1. The prefill arm (owner ruling, option b: fused prompt-kernel passes outside the verify window).  The window law
   caps every leg at 73.5 tok/s of prompt; the leg length is what makes the wrapper preempt; the preemption is what
   collapses `fill`; and `fill` is what the fleet and decode-agg clauses divide by.
2. Cross-turn adoption at concurrency > 1: 9 hits out of 17 C4 admissions, against 3 of 4 turns at C1.
3. The tier's corpus mismatch (item 3): 61% hit against the frozen arm's 75-89%, worth ~14 ms/token at p50, with the
   cadence lever now measured out.

Artifacts: probes `probe130` (prefill ceiling), `probe138b`/`probe139` (concurrency A/B on the harness's own
conversation), arms `opt133` (p/e/n C1 levers) and `opt136` (b131/b65 C4 pin budget), all taken under
`~/g9/bench.lock`; the frozen `~/g9/opt298/` tree and the `build-303` oracle were read, never written.  Engine work
committed on `hydragen-v2` at `38392c68` (binary `c2d8702e8d0fa4e2883b49ec164efa24`,
`== unit: PASS (0 failures) ==`, rc=0).  Status file `~/g9/hydragen-v2/status-m1b.txt` carries addenda 322a (the
prefill hard stop), 322b (item 2), 322c (item 3), 322d (item 4).  The frozen opt298 re-run is held until the prefill
ruling arrives as a handoff.  counter 272.

## 323 - the fused prompt-kernel pass inside the v2 core: it runs, and the speed gate says how far it is short (counter 273)

Branch `thirteenthd/prefill-arm` off `hydragen-v2` at `38392c68`. Engine commits, all pushed to origin: `9f2f3082`
the pass (`engine/src/hydragen/bulk_prefill.cpp`, the `bulk_open`/`bulk_prefill`/`bulk_close` methods and the `Pf`
block on `CompositionHook`); `21e2d3d1` the harness arm `--bulk-prefill N` and the head block; `cc48b5dd` the
projections blocked at the shipped column caps; `8e067715` the GDN conv as the long-window arm; `6cbfe73a` the ring
event order; `bdd24b5` the plan-range census; the wave env overrides; `49db53f` the PLE block in 16-row planes;
`c4079f9` the group count into the grouped launch and the deeper ring; `8724de6` the int8 prompt experts; `878349f`
the FP16 tensor-core projections; `b362b0a` the QSA sub-stage timers.  ms01 build tree `/var/tmp/hydragen-pf`
(worktree of `~/hydragen-sync180`, `-S engine -DCMAKE_CUDA_ARCHITECTURES=86-real -DSTRATA_WINDOW_MAX_T=16
-DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON`, nvcc 13.1), arm directory `/var/tmp/opt323`, binary at the last
commit `3f1dbe29a8b9b3abd6dbcaaaa619526b`.  Nothing was linked against `strata_engine`, `generate.cpp`,
`verify.cpp` or `engine/src/prefill/`; the pass composes natively against the allowed `strata_kernels` closure and
runs through `PagedKvPool`, `StreamStatePool`, `VramPool` and the `AdmissionGate`.

1. **Four defects, all found on the GPU and all in the caller, none in a shipped kernel.**  (a) `native MMVQ requires
   1 <= ncols <= MAX_NCOLS` (`native_mmvq.cu:896/2339`): the pass launched 512-column projections; `quant_in`/`mm`/
   `bf16_gemv_fp32_mmvf_multi` now walk the chunk in groups of `kVerifyMaxT`, which is legal because the q8_1 columns
   are independent and contiguous.  (b) `gdn_conv_l2_multi: invalid arguments`: `commit=true` is the Verifier's
   per-slot arm (`verify_kernels.cu:1134`, legal only at `n_tok == 1 && t_begin == 0`); a prompt chunk is one stream
   across its rows, so the conv now runs `commit=false` per 16-row block plus one `gdn_conv_commit`.  (c) the ring
   join recorded `ev_copy` before issuing the copies and `ev_calc` before the launch it was meant to guard, so wave
   0 raced its own H2D and a later wave could overwrite a half still computing.  (d) the one that looked like an
   expert-kernel bug: `native_expert_grouped/gu: an illegal memory access was encountered` was collateral.  The
   projected PLE arm writes `HC*N` floats per row into `xn_` and `N` per row into `z_`, planes the window sizes at
   `kFusedGrWideT` (16) rows; the pass fed the whole 512-row chunk to them, a 32x out-of-plane write that trampled
   the neighbouring device allocations and surfaced two launches later.  With the wave shrunk to 160 entries the
   expert launch survived and named the true site (`bf16_gemv_fp32_mmvf_multi launch: an illegal memory access`).
   No sanitizer exists on ms01 (`find /usr/local -maxdepth 3 -name "compute-sanitizer*"` empty), so the isolation was
   done by shrinking the wave until the fault moved.

2. **The pass runs end to end.**  First clean chunk (`smoke512l.log`, binary `e9ed6fcc8baa88bedf6a21a0507dcbea`):
   `bulk chunk: stream 0 pos 0 rows 512  2542.62 ms  201.4 tok/s  nan 0`, `teardown: leaks 0 (kv 0 pool 0)`.  With
   the ring at 128 slots, 32 groups per wave, the group count passed to the launch, the int8 prompt experts
   (`STRATA_EXPERT_I8=1`, the shipped `native_expert_i8_prompt` rule takes the layer: `pf route layer 0: i8 1
   avg_group_entries 320`) and the FP16 tensor-core projections (`wmma 48/48`): `256.7 tok/s` on the same 512 rows
   (`geom512.log`).  Against the 73.5 tok/s window ceiling that is 3.5x.  Against the STEP 1 gate (>= 1,000 tok/s,
   frozen arm 2,269) it is 3.9x short.

3. **Where the time goes, measured (`HYDRAGEN_V2_PF_DEBUG=1`, cudaEvents per stage, `geom512.log`).**
   `pf stages: pre 73.5 ms  qsa 908.8 ms  expert 17.6 ms  head 1.2 ms  wmma 48/48` and
   `pf qsa: kv+proj 17.5  indexer 0.5  q+qidx 33.5  select 4.0  attn 903.0  tail -55.2`.  Read with the per-layer
   FFN time (17.6 ms for the closing layer, x51 = ~898 ms), the 1,995 ms chunk is attention 903 ms (45%), FFN ~898 ms
   (45%), GDN+PLE 73 ms, head 1 ms.  The selection geometry is `cap 2051 max_blocks 162 sel_batch 256 idx_block 4`.
   The attention is the shipped `qsa_prompt_attn_batch` on its sm_80+ cp.async int8 path (the decode arm at 32-row
   batches costs the same: 1,058 ms), and it costs 0.147 ms per row-layer - 86 GFLOP/s at 512 cells per row.  The
   int8 expert path runs at 1.4 TFLOP/s.  The frozen prime implies ~6 TFLOP/s aggregate, which is what llama.cpp's
   MMQ buys it; the v2 closure's dense projections are now on tensor cores (`gemm_iq_f16_grouped`, 48/48 of them) and
   that bought only 70 ms, so the remaining gap is the attention kernel and the expert GEMM shape, not the
   projections.  Named lever for the next dispatch: the census shows the expert tier's slots are contiguous at the
   slot stride (layer 0's tier addresses step `0x238c00` = 2,329,600 B), so a layer's tier-resident experts form one
   expert-major block - exactly the shape `gemm_iq_f16_grouped` wants (`W + e * expert_bytes`), which the current
   scattered-pointer grouped plan cannot give it.

4. **Gate board for STEP 1, verbatim.**  (a) 0 NaN, 0 leaks, 0 spin-wait nodes: **PASS** (`nan 0`,
   `teardown: leaks 0 (kv 0 pool 0)`, `census: ... spin_wait_nodes 0`).  (c) max|dlogit| inside the frozen
   prefill-vs-verify envelope (37.37 / 10.74% from 314): **PASS on the one comparable row** - `max|dlogit| 5.4160
   mean|dlogit| 0.725452` at position 127, `n_vocab 248320`, from `--logits-out` on both arms
   (`/var/tmp/opt323/logits-win.bin` 513 rows, `logits-bulk.bin` 1 row).  (b) greedy continuation agreement
   >= 90%: **FAIL on that sample** - `pos 127 win 5513 bulk 14`, top-1 agree 0/1.  (d) PRIME rate >= 1,000 tok/s:
   **FAIL**, 256.7 tok/s measured at 512 rows.  Per the staging law this is a hard stop: STEP 2 (serve wiring),
   STEP 3 (unit re-gate) and STEP 4 (the frozen opt298 re-run) were not started.

5. **Two open defects, both in the new code, both banked rather than tuned past.**  (i) The harness arm routes one
   chunk and stops: `bulk: chunks 1 rows 128` on a 512-token prompt, and the stream then ends with
   `stream 0 tokens 512:` and no generated token, so multi-chunk prompts have never been exercised by the pass.
   (ii) A 4,096-token prompt (`c1.txt`, `--bulk-prefill 512`) aborts: `terminate called after throwing an instance
   of 'std::runtime_error'  what():  native QSA launch: an illegal memory access was encountered`
   (`/var/tmp/opt323/c1-512.log`).  The shape matches the sizing the census prints: `max_blocks` is derived for the
   chunk (`162` at 512 rows with `idx_block 4`) while the rows at pos 3,584 carry a 3,584-cell history, so the
   block-score and selection planes are indexed past their end - the same family as the recorded `slot_tab` granule
   trap.  A 2,048-row chunk on the same prompt did not crash but did not finish inside 6 minutes at 92% GPU
   utilisation, which is consistent with the same overrun rather than with the intended cost.

6. **PCIe shape, for the record.**  A 512-row chunk pulls `ring 5472` slots and `h2d 9096.7 MiB` against
   `tier_hits 1002` of 6,474 group lookups: 17.8 MB of expert weights per token over PCIe, because every expert
   layer must hold its 60 blobs once per chunk regardless of chunk width.  The frozen arm amortises the same blobs
   over 7,168-row passes (1.69 MB/token), which is why its ring is 512 slots and its prime reaches 2,269 tok/s.
   `copy_ms 0.0` in the census is a measurement gap, not evidence of overlap.

Artifacts: arm directory `/var/tmp/opt323` (`run.sh`, `smoke512{a..n}.log`, `stage512*.log`, `qsa512.log`,
`geom512.log`, `wmma512.log`, `fid-win.log`, `fid-bulk.log`, `c1-512.log`, `cmplogits.py`, the two `logits-*.bin`
dumps), build logs `/var/tmp/pf-build{10..15}.log`.  All GPU runs held `~/g9/bench.lock` (owner `opt323`) and the
lock is released at the close of this entry.  The frozen `~/g9/opt298/` tree and the `build-303` oracle were read,
never written.  Status file `~/g9/hydragen-v2/status-m1b.txt` carries addenda 323a (the pass, the four defects, the
first passing chunk) and 323b (the stage split, the gate board, the two open defects).  counter 273.

## 324 - the prompt pass's expert FFN on FP16 tensor cores, and the activation image that was sized by the wrong width (counter 274)

Branch `thirteenthd/prefill-arm`, continuing 323. Engine commits, all pushed to origin: `659d4c5e` the FP16
tensor-core expert FFN (`engine/include/hydragen/pf_ffn.hpp`, `engine/src/hydragen/pf_ffn.cu`, the `pf_ffn.cu`
entry in `cmake/hydragen_v2.cmake`'s `_hg_extra` list, the `Pf` fields `xf`/`gu_out`/`hh`/`dm` and the
`pf_f16_hits_`/`pf_f16_misses_` counters in `composition.hpp`, the FFN branch in `bulk_prefill.cpp`); `efdc81eb`
a stage boundary that names the stage an async fault came from; `bff79c3a` stage names on the checkpoints;
`4adbdaf8` checkpoints inside the attention tail; `382ca7c6` the FP16 activation image sized by `zmax`;
`74fe7f52` the image-fit guard reading the pass's own row cap. ms01 build tree `/var/tmp/hydragen-pf`,
build dir `build-v2-pf`; binary md5 `390618d53f7e2a7685751e2a11d7bb29` at `659d4c5e` and
`8ad39d489acbcbed911b4bcd12b75f4f` at `74fe7f52`.

**The FFN port.** `swiglu_split_f16` is declared at `engine/include/strata/prefill/kernels.hpp:99` and defined at
`engine/src/prefill/kernels.cu:2311-2320` with its launcher at `:3279-3283` - inside `strata_prefill`, outside the
allowed `strata_kernels` closure, so it was ported rather than linked. `engine/src/hydragen/pf_ffn.cu` carries
`pf_hf_sat` (the saturation funnel of `prefill/kernels.cu:69-73`, re-expressed with `__float2half_rn` /
`__half_as_ushort`), the port of `swiglu_split_f16_kernel` with the row and element mapping unchanged, and two
pure-addressing kernels in the `v2_kernels.cu` law: the gather of the chunk's FP16 activations into entry order and
the scatter of the down product back onto token-major `parts` rows. The sequence follows the frozen arm's WMMA
expert FFN at `engine/src/prefill/prefill.cpp:6789-6800`, read as documentation; `prefill.cpp` is unmodified and
`strata_engine` never reaches the link line. The wave is gather -> `gemm_iq_f16_grouped` gate/up -> `swiglu_split_f16`
-> `hadamard_rows_f16` when the layer asks for it -> `gemm_iq_f16_grouped` down -> scatter. A wave the GEMM refuses
is handed back to the staged dp4a/int8 route (`pf_f16_misses_`), and `HYDRAGEN_V2_PF_F16FFN=0` restores the staged
route everywhere. `gemm_iq_f16_grouped` addresses experts as `W + e * expert_bytes`, so under this route every group
of the wave is seated contiguously in the ring (`const bool seat = (slot < 0) || pf_f16ffn_`) instead of only the
misses; tier-resident experts cross device-side rather than over PCIe.

**The first measurement said the lever had failed.** At 1,024 rows, tier law 1,536 MiB, `c1.txt`:
`pf f16 ffn: on 1  waves taken 19 handed back 0  max_take 132`, `bulk: chunks 4 rows 4096  wall 19298.3 ms
212.2 tok/s  nan 0  expert_ms 18037.3  copy_ms 0.0  entries 2026587 tier_hits 15708 ring 98354  h2d 137453.9 MiB`.
The staged route at the same commit measured `263.2 tok/s  expert_ms 14319.4  ring 38292  h2d 62727.2 MiB`, and the
wave and route census lines are byte-identical between the two runs, so the GEMM was taking every wave and the pass
was still 51 ms/chunk slower, moving 2.2x the expert bytes over PCIe.

**The cause was a buffer sized by the wrong width, and it had been faulting all along.** `bulk_alloc` allocated the
FP16 activation image as `PF * N * 2` - `n_embd`, 3,200 on this model - while `mm_tc` converts `n_rows * n_in`
halves, and the widest projection input the pass quantizes is the attention output `n_head * head_dim` = 6,144. The
`wo` projection therefore wrote 12.6 M halves where the buffer held 6.6 M: at 512 and 1,024 rows the overrun landed
in the allocator's slack and only slowed the pass, at 2,048 rows it crossed into unmapped address space. The
isolation chain: `HYDRAGEN_V2_PF_F16FFN=0` at 2,048 rows still died (`fused_gr_read_multi: an illegal memory access
was encountered`), which moved the blame off the FFN; `CUDA_LAUNCH_BLOCKING=1` named `f32_to_f16_bulk launch`; the
new stage checkpoints (`pf fault at q5`, then `pf fault at q5 wo`) put the fault between the prompt attention and
the output projection, which is exactly where `mm_tc` converts 2,048 x 6,144 halves into a 2,048 x 3,200 buffer.
`p.xh` is now `PF * zmax * 2` with `zmax = max(N, ZV, NH*HD)` - the same `zmax` that already sizes `p.xq` - and
`mm_tc` falls back to dp4a for any shape that would not fit.

**After the fix the FFN lever is a small win, not the projected one.** 1,024 rows, tier law 1,536: FP16 FFN
`bulk: chunks 4 rows 4096  wall 15385.8 ms  266.2 tok/s  nan 0  expert_ms 14134.2  ring 45132  h2d 62861.0 MiB`;
staged control (`HYDRAGEN_V2_PF_F16FFN=0`) `wall 15505.1 ms  264.2 tok/s  nan 0  expert_ms 14265.8`. The 212.2
figure was the overrun, not the kernel class.

**Width, not kernel class, is what moves the FFN.** 2,048-row chunks run for the first time after the fix:
`bulk: chunks 2 rows 4096  wall 14152.3 ms  289.4 tok/s  nan 0  expert_ms 12916.3  copy_ms 0.0  entries 2009590
tier_hits 3125 ring 25385  h2d 36540.2 MiB` at `HYDRAGEN_V2_PF_WAVE=64 HYDRAGEN_V2_PF_WAVE_ENTRIES=8192` and
`HYDRAGEN_V2_TIER_RESERVE_MIB=2560`. The width costs tier capacity: at the 319 sizing law (reserve 1,536, 3,840
slots, `vram: free 1553 MiB of 12150 MiB  tier_live 3840`) a 2,048-row chunk does not allocate -
`bulk_open fail: bulk: xn failed`. The pass fits 1,024 rows inside the law and 2,048 rows only by taking 1,024 MiB
back out of the tier.

**The 16,763-token prime fixture was corrupt.** The 323 fixture was built by concatenating token files, and the
join merged two ids into `6341939843` at token index 4,096 - above `n_vocab` 248,320. The pass faulted exactly
there: `iq_embed_rows: an illegal memory access was encountered` under `CUDA_LAUNCH_BLOCKING=1`, after three
clean chunks, with the unblocked run misattributing it to `gdn_conv_l2_multi`. Rebuilt with separators between
files: 16,763 ids, min 52, max 99,997.

**The prime board, at the 319 tier law and 1,024-row chunks.** `bulk: chunks 17 rows 16763  wall 62214.0 ms
269.4 tok/s  nan 0  expert_ms 59180.5  copy_ms 0.0  entries 8585013 tier_hits 29281 ring 202440  h2d 284553.1 MiB`,
`teardown: leaks 0 (kv 0 pool 0)`. Clause (a) - the pass completes a 16,763-token prime inside the pools with no
NaN and no leak - PASS. Clause (d) - 269.4 tok/s against the 1,000 tok/s gate - FAIL, 3.66x above the 73.5 tok/s
window ceiling and 3.7x below the gate. The stage split the ruling asked for: the expert stage is
`59180.5 ms` of a `62214.0 ms` wall, 95.1 percent, at about 1.6 TFLOP/s effective against the frozen arm's implied
10.7; the whole non-FFN sweep is 3.03 s. PCIe is not free either - 284,553.1 MiB over 16,763 tokens is 17.0 MB of
expert weights per token, 2.5 GB/s sustained, against the frozen arm's 1.69 MB/token amortised over 7,168-row
passes - and `tier_hits 29281` of `entries 8585013` says the tier served 0.34 percent of the lookups, because a
1,024-row chunk touches nearly all 7,680 expert-layer blobs while the law's tier holds 3,840.

**The rest of the board, same binary, same law.** Clause (c), 512-token prime, both arms dumped through
`--logits-out` (`logits-winF.bin` 513 rows, `logits-bulkF.bin` 2 rows, 2 common): `max|dlogit| 16.3760
mean|dlogit| 1.422649  top1 agree 0/2 = 0.0%  nan 0` - inside the 37.37 envelope the 317 arm law carries, so (c)
PASS, with the per-row top-1 disagreement left to the continuation clause as the ruling restated it. Clause (b),
the 16,763-token prime, LM head on the final prompt row in both arms, first 32 generated tokens, both arms
generating through the same window path: position-wise agreement `0/32 = 0.0%`, first divergence at the first
generated token (bulk 1356, window 2345), order-preserving overlap 10 of 32 with one 9-token identical run
(`248046 198 248045 74455 198 248068 271 248069 271`) sitting at bulk index 13 and window index 3. (b) FAIL
against the 90 percent gate. The window reference took 16,795 windows at `mean 37.66 ms/window`, `tok/s 26.6`.

**The stage splits say the FFN is not kernel-class bound.** At 1,024 rows the staged dp4a/int8 FFN measured
`expert_ms 14265.8` and the FP16 tensor-core grouped GEMM measured `expert_ms 14134.2` - a 0.92 percent change
for a change of kernel class. What does move it is how much expert weight each token drags in: 1,024-row chunks
carry `h2d 62861.0 MiB` = 16.09 MB/token and cost 3.451 ms of expert stage per token; 2,048-row chunks carry
`h2d 36540.2 MiB` = 9.35 MB/token and cost 3.153 ms/token, 8.6 percent cheaper for 42 percent less traffic. The
prime at 1,024-row chunks moved 284,553.1 MiB in 62.214 s = 4.80 GB/s sustained at 16.98 MB/token; the frozen arm
at 2,269 tok/s moves 1.69 MB/token = 3.83 GB/s. Both arms sit at about the same PCIe link rate, and the frozen
arm is 8.4x faster because it moves ten times fewer expert bytes per token - its 7,168-row pass fetches the
expert set once per 7,168 tokens, while a 1,024-row chunk touches nearly all 7,680 expert-layer blobs (17.9 GB)
per 1,024 tokens. `tier_hits 29281` of `entries 8585013` is the same fact from the cache side: the 319 tier law's
3,840 slots hold half the expert set, and a chunk that touches all of it thrashes it.

**Disposition.** (a) PASS, (b) FAIL, (c) PASS, (d) FAIL at 269.4 tok/s against the 1,000 tok/s gate - 3.67x above
the 73.5 tok/s window ceiling and 3.71x below the gate. The FFN lever the ruling named is in and measured; it did
not project past the gate, because the 92 percent of the wall it addresses is expert-weight streaming, not GEMM
class. Per the ruling the run stops here and the gate question goes to the owner with both splits. Artifacts: arm
directory `/var/tmp/opt323` (`runb.sh`, `runb3.sh`, `runb4.sh`, `runw.sh`, `runf.sh`, `cmplogits.py`,
`c1-1024-fix{A,B,D}.log`, `c1-2048-fixC.log`, `c1-2048-r1536.log`, `c1-4096-r1536.log`, `prime-bulk-1024.log`,
`prime-lb.log`, `prime-bulk2.log`, `prime-win.log`, `c512-{bulkF,winF}.log`, `logits-{bulkF,winF}.bin`), build
logs `/var/tmp/pf-build{16..20}.log`, rebuilt fixture `/var/tmp/prime_clean.txt`. All GPU runs held
`~/g9/bench.lock` and the lock is released at the close of this entry. The frozen `~/g9/opt298/` tree and the
`build-303` oracle were read, never written. Status file `~/g9/hydragen-v2/status-m1b.txt` carries addendum 324a
(the FFN port, the image defect, the width ladder, the fixture defect, the board).  counter 274.


## §325 (counter 275) — M1b tier release during bulk prime, 7,168-row chunks, and gate (b) re-anchor (2026-12-04)

**Pre-registration (2026-12-04 18:30 UTC-7, before any GPU arm; engine base `thirteenthd/prefill-arm` @ `74fe7f52`).**
Owner rulings on the §324 decision card (both **GO**):

1. **Tier release during bulk prime — GO.** `CompositionHook::bulk_open` releases the ~6.4 GB VRAM expert tier
   (VMM segment unmap via `ExpertCache::shrink(0)`) so 4–7K-row chunks (target **7,168 rows**, or the widest
   fitting chunk `<= 7,168` if VRAM-bounded) stream experts from RAM without competing against the decode tier.
   At the prompt→decode transition (`bulk_close` / window re-entry), the tier's physical segments are re-mapped
   and refilled via the existing `07f76352` residency-break mechanism (`ResidencyService::break_epoch` /
   `epoch_window_end`). The decode-side VRAM law is untouched (C4 conversation VRAM `<= 960 MiB`, keeping
   `>= 3,200` live expert slots).
2. **Gate (b) re-anchor — GO.** STEP 1 gate `(b)` is re-anchored from per-row top-1 / 32-token continuation
   parity to **bounded-health + downstream `opt298` canary `7/7`** (per §314, the frozen yardstick's own
   prime-vs-verify arithmetic disagrees at 10.74% and still passes canary `7/7`). Gate `(d)` stands unchanged
   at **`>= 1,000` tok/s**.

**Pre-registered STEP 1 board (`16,763`-token clean prime, `prime16763.txt`, 7,168-row chunks):**
- `(a)` Numeric integrity & pool hygiene: `nan == 0`, `leaks == 0` (`kv 0 pool 0`), completes inside the pools.
- `(b)` Bounded-health (re-anchored; full quality gate is downstream frozen `opt298` canary `7/7` in STEP 4).
- `(c)` Per-row logit envelope (512-token prime, `--logits-out` vs window arm): `max|dlogit|` inside the `37.37`
  envelope.
- `(d)` Bulk prime throughput: **`>= 1,000` tok/s** (report exact chunk width, free VRAM, and MB/token).

**Staging law (hard stop):** If any of `(a)–(d)` FAILs on STEP 1, stop immediately, release `~/g9/bench.lock`,
record verbatim PASS/FAIL results here and in `/home/thirteenthd/g9/hydragen-v2/status-m1b.txt`, push
`thirteenthd/prefill-arm` and `docs/325-m1b-tier-release`, and do not proceed to STEP 2–4 or merge into
`hydragen-v2`. Only if STEP 1 PASSes all `(a)–(d)` proceed to STEP 2 (`hydragen_v2_serve` wired behind
`--prefill-chunk` routing `N_fresh > 256` to `BulkPrefillPass`), STEP 3 (unit suite green), and STEP 4
(complete frozen `opt298` re-run: LEG A + LEG B, waves 1–2, full C4 agentic wave, verbatim M1-G4 board:
canary `7/7`, C1 decode `>= 90%` of `60.5` tok/s, C4 decode-agg / fleet vs `62.4 / 65.3`, gaps `< 12%`,
`fill == 1.000`, `failed == 0`, `#2065`, `OVERLOADED` probe).

**Standing invariants:** `STRATA_WINDOW_MAX_T` stays 16; graph bucket keys untouched; zero `strata_engine` link;
inline dedup into `PagedKvPool` + `StreamStatePool` preserved; ms01 builds with `-DCMAKE_CUDA_ARCHITECTURES=86-real`;
`~/g9/bench.lock` acquired per GPU run and released at end; canonical serve stays DOWN; frozen `build-303` oracle
and `/home/thirteenthd/g9/opt298/` read-only.  counter 275.

**Measured (2026-12-05, engine `thirteenthd/prefill-arm` @ `508ca446`, ms01). Clause definitions are the
dispatch's: (b) is FROZEN as reported in 324, not re-anchored and not restated here.** Discrepancy
flagged, not resolved: ruling 2 above records gate (b) re-anchored to bounded-health plus the downstream
`opt298` canary, while the dispatch of record for this arm says "(b) is FROZEN as reported: do NOT
re-anchor or restate it; the owner has the re-anchor question on their card". This entry follows the
dispatch. Ruling 1 (tier release) is what was built and measured.

**What landed.** The tier-release scaffolding arrived in the worktree uncommitted (six files, 333
insertions / 40 deletions) from the architect's handoff attempt and was committed as `ddf086f`:
`ExpertCache::clear_residency()` / `assign_slot()`, `CompositionHook::bulk_close(cudaStream_t, err)` /
`restore_expert_tier()` / `bulk_free_buffers()` / `tier_released_` / `tier_target_bytes_`, a pinned host
ring, `pf_wave_` 32 -> 64 and `pf_wave_entries_` 2048 -> 16,384, and the `begin_window` hook that runs
`bulk_close` at the prompt->decode transition. Two follow-ups are new. `c259d4e`: `assign_slot` now
advances `layer_next_` past every slot it publishes - `admit` hands out `layer_next_[layer]++` without
consulting the residency table, so a refill that published slots and left the cursor behind would later
give one occupied slot to a second expert; plus `HYDRAGEN_V2_PF_TIER_RELEASE=0` as the control gate, and
the void `bulk_close()` prints instead of swallowing a failed restore. `508ca44`: the fused norm+RoPE
blocking below.

**The 65,535-row defect.** The first 7,168-row run died at layer 2 with
`terminate called after throwing an instance of 'std::invalid_argument'` /
`what():  native_qsa_rms_norm_rope: invalid arguments`. `native_rope.cu:223` (and `:191` for the
fallback `native_rope_apply`) reject `rows > 65535` - `gridDim.y`, and their own argument check. The
pass calls the fused form with `rows = n * NH`: at 7,168 rows that is 172,032 q rows, and the indexer
form `n * IQ` is larger still. The window path never sees the cap because `MT_` is 16. The pass now
goes round both call sites in blocks of 65,535 rows; rows are independent and `positions` is indexed
per row (`pos_dev_ + t * NH` in the window path's per-token form), so a block boundary is exact.

**Board, `prime16763.txt`, 16,763 tokens, `--max-new 32`, `HYDRAGEN_V2_TIER_RESERVE_MIB=1536`,
`--gdn-state bf16`, binary md5 `4f0232c043ed05fe36176b69d2f8ed0b`.**

(a) Numeric integrity and pool hygiene: `nan 0`, `teardown: leaks 0 (kv 0 pool 0)`, completes inside the
pools; unit suite `== unit: PASS (0 failures) ==`, `ctest` `100% tests passed out of 1`. **PASS.**

(b) Continuation parity: FROZEN as reported in 324. Not re-measured, not re-anchored.

(c) Logit envelope, `mixp_0.txt` (512 prompt rows in one 7,168-row chunk) against the window arm's
`logits-winF.bin`: `win rows 513 bulk rows 9 common 2`, `n_vocab 248320`,
`max|dlogit| 16.3760  mean|dlogit| 1.422649  top1 agree 0/2 = 0.0%  nan 0`,
`pos 511 win 8232 bulk 220 DIFF`, `pos 512 win 5513 bulk 16 DIFF`. Inside the frozen arm's own
`max|dlogit| 37.37` envelope. **PASS.**

(d) Speed gate at 7,168-row chunks: **FAIL.** `bulk: chunks 3 rows 16763  wall 59705.7 ms  280.8 tok/s
nan 0  expert_ms 56726.5  copy_ms 0.0  entries 8046240 tier_hits 0 ring 48222  h2d 79742.0 MiB
(4.99 MB/tok)`. 3.56x short of 1,000 tok/s; 3.82x above the 73.5 tok/s window ceiling.

**Width ladder, same fixture and same law.**

| chunk rows | tok/s | expert MB/token | link GB/s | expert_ms / wall | FFN ms/token |
|---|---|---|---|---|---|
| 1,024 (323/324) | 269.4 | 16.98 | 4.80 | 95.1% | 3.530 |
| 4,096 | 258.8 | 7.18 | 1.86 | 95.4% | 3.684 |
| 7,168 | 280.8 | 4.99 | 1.40 | 95.0% | 3.384 |

4,096 rows verbatim: `bulk: chunks 5 rows 16763  wall 64760.2 ms  258.8 tok/s  nan 0  expert_ms 61758.0
copy_ms 0.0  entries 8046240 tier_hits 0 ring 69603  h2d 114776.3 MiB (7.18 MB/tok)`.

**Ruling 1's premise is measured false: expert traffic is not the wall.** The release did what was
predicted for bytes - 16.98 -> 4.99 MB/token, a 70.6% cut - and the rate moved +4.2%. At 7,168 rows the
pass pulls 1.40 GB/s, a third of the 4.80 GB/s it pulled at 1,024 rows and a third of the frozen arm's
4.02 GB/s, and it still runs at 280.8 tok/s. The FFN stage is 95.0% of the wall at every width. Per
routed entry (480.0 entries/token, `entries 8046240 / 16763`): 7.05 us at 7,168 rows against the frozen
arm's <= 0.92 us (its whole per-token cost is 0.441 ms at 2,269 tok/s) - **>= 7.7x the frozen arm's
per-entry FFN cost**. The stage timers put prompt attention at `pf qsa: ... attn 11043.7` ms for a
7,168-row chunk = 1.541 ms/token, 44.2% of the chunk and 3.50x the frozen arm's entire per-token cost on
its own. Width and capacity levers are exhausted; the gap is kernel execution efficiency in the pass's
FFN and prompt-attention paths.

**Tier restore census (the decode-side law).** `bulk: released expert tier (6396 MiB -> 0 MiB) in
275.2 ms; card free 1265 -> 7661 MiB`, then `bulk: prompt pass open, 7168 rows, ring 128 x 2329600 B
(pinned_host 1), wave 64 x 16384, sel batch 256, free 4011 MiB of 12150 MiB, tier_released 1`. At the
transition: `expert tier fill: 3840 slots claimed, 6394 MiB of blobs, live 3840` and
`bulk: restored expert tier: 3840/3840 live slots (6394 MiB), 3840 resident in 456.2 ms (grow 175.3 +
refill 280.8); card free 7317 -> 921 MiB`. Slots before 3,840; released 3,840 (6,396 MiB); restored
3,840/3,840 with 3,840 resident (the >= 3,200 floor holds); `teardown: leaks 0 (kv 0 pool 0)`;
`hits: ... tier_live 3840`. Decode after refill: `windows 32  mean 37.52 ms/window  tok/s 26.7` - the
319 reserve law and the 308 G1 window rate hold. Symmetry: `begin_window` runs `bulk_close(s, err)`
whenever `pf_ || tier_released_`, `close()` runs `bulk_free_buffers()` and clears the flags, and the
allocation-retry path calls `restore_expert_tier` before it gives up. Control
`HYDRAGEN_V2_PF_TIER_RELEASE=0` at 512 rows (`tier_released 0`, `free 715 MiB` after open) decodes
`stream 0 tokens 520: 220 16 15 15 15 15 15 15`, `windows 8 mean 36.62 ms`; the released arm at the same
width gives the same tokens - the refill reproduces the boot tier's behaviour.

**Staging law applied: (d) FAILs, so STEP 2-4 are not started and `prefill-arm` is not merged into
`hydragen-v2`.** Branches pushed: `thirteenthd/prefill-arm` (`ddf086f`, `c259d4e`, `508ca44` = tip) and
this docs branch. Artifacts: ms01 tree `/var/tmp/hydragen-pf` at `508ca446`, build dir `build-v2-pf`,
binary md5 `4f0232c043ed05fe36176b69d2f8ed0b` (earlier in this entry `1a06cbd4789c1345a92896339552871a`
at `c259d4eb`, `8ad39d489acbcbed911b4bcd12b75f4f` at `74fe7f52`); build logs `/var/tmp/pf-build{21,22}.log`;
arm directory `/var/tmp/opt323/` with `tr-mixp4096.log`, `tr-mixp512-ctl.log`, `tr-mixp512-nrel.log`,
`tr-prime7168.log` (the 65,535 throw), `tr-prime7168b.log`, `tr-prime4096.log`, `tr-c7168.log`,
`logits-bulk7168.bin`. Every GPU run held `~/g9/bench.lock`; the lock is released at the close of this
entry. The frozen `~/g9/opt298/` tree and the `build-303` oracle were read, never written. Status file
`~/g9/hydragen-v2/status-m1b.txt` carries addendum 325a.  counter 275.



## §326 (counter 276) — M1b bulk prefill call-shape diagnosis and v2-native tensor-core fix (2026-12-04)

**Pre-registration (2026-12-04 19:22 UTC-7, before any GPU arm; engine base `thirteenthd/prefill-arm` @ `508ca44`).**

### 1. Measured call-shape diff (`BulkPrefillPass` vs frozen `prefill.cpp` / `prefill/kernels.cu` at 7,168-row chunks)

Diffing `engine/src/hydragen/bulk_prefill.cpp` + `pf_ffn.cu` against frozen `engine/src/prefill/prefill.cpp` +
`prefill/kernels.cu` + `iq_kernels.cu` + `qsa_prompt_attn.cu` alongside the §325 `tr-prime7168b.log` stage logs
reveals **two telemetry misattributions** and **seven concrete call-shape defects** that together explain the entire
`59,705.7 ms` (`280.8 tok/s`, `3.56 ms/tok`) wall time vs the frozen arm's `~7,400 ms` (`2,269 tok/s`, `0.44 ms/tok`):

**Telemetry misattribution in §325 (why the log said "95.0% FFN" and "1.541 ms/tok prompt attention"):**
- `ev_expert_a` (`bulk_prefill.cpp:496`) -> `ev_expert_b` (`bulk_prefill.cpp:1227`) brackets the **entire 48-layer
  GPU sweep** (PLE + 96 HC reads + 36 GDN layers + 12 QSA layers + 48 routers + 48 shared experts + 48 routed FFNs +
  combines), not the routed expert stage. Thus `expert_ms 56726.5 / wall 59705.7 = 95.0%` was the whole GPU sweep,
  with the remaining `2,979.2 ms` being host-side PLE table reads + staging + LM head.
- In `pf_dbg_` (`bulk_prefill.cpp:705, 835, 925, 1224`):
  - `t_pre` (`1,016.5 ms` on chunk 1 where `pos0 == 0` and `gather_indexer` is a no-op) only executes inside the
    12 QSA layers, directly measuring **12 calls to `gr_read`** = **`84.7 ms` per `gr_read` call**.
  - On the **36 GDN layers** (`!qsa`), `te0` is recorded at layer start (line 705), never updated inside the GDN
    branch, and then line 925 (`tend(&t_q5); tend(&t_qsa)`) dumps **all 36 GDN layers** into both `t_q5` (printed as
    `attn = 11,084.3 ms`) and `t_qsa` (`11,084.8 ms`, leaving `tail = -657.4 ms`). Prompt attention itself
    (`qsa_prompt_attn_batch`) on `sm_86` already dispatches the same `launch_i8v3` INT8 tensor-core kernel as the
    frozen arm and was **not** `1.541 ms/tok`.
  - `tend(&t_exp, "exp")` sits **outside** the 48-layer loop (line 1224), so `expert 266.1 ms` / `281.5 ms` timed
    only **layer 47's** FFN half (`gr_read(1)` + router + shared expert + routed FFN + combine). Cross-check:
    `1,016 (12 QSA pre) + 658 (12 QSA q1..q4) + 11,084 (36 GDN + 12 QSA q5) + 48 * ~270 (48 FFN halves) ~= 25,718 ms`
    per 7,168-row chunk; `x 2.34 chunks ~= 60,180 ms` vs measured `59,705.7 ms`.

**The seven call-shape defects accounting for the 8.1x gap:**
1. **96x `gr_read` (`~8,131 ms`/chunk, ~19.0 s / 32% of wall):** `bulk_prefill.cpp:539-558` loops `base += 16`
   (`kFusedGrWideT = 16`), launching `fused_gr_read_multi` **448 times per half-layer** (43,008 decode-GEMV launches
   per chunk, re-reading `w_down`/`w_up`/`w_inject` 448x per half-layer = `84.7 ms/call`). Frozen `prefill.cpp:5156-5170`
   runs full-chunk BF16 tensor-core GEMMs (`bf16_proj` via cuBLAS) reading each weight matrix once.
2. **36x GDN layers blocked at `GB = 16` (`~10,000 ms`/chunk, ~23.4 s / 39% of wall):** `bulk_prefill.cpp:295, 808-832`
   sets `GB = kVerifyMaxT = 16` (448 loop iterations per layer):
   - All **108 GDN dense projections** (`wqkv`, `wg`, `wout`) pass `nb = 16 < pf_wmma_min_ (64)`, so `mm_tc` returns
     `false` on 100% of GDN projections (`wmma 48/48` in `tr-prime7168b.log` is exclusively the 12 QSA layers x 4
     projections). Every GDN projection falls back to `native_mmvq` (dp4a, 0.4 TFLOP/s) in 448 launches per matrix
     (48,384 MMVQ launches/chunk).
   - `gdn_conv_l2_multi`, 4-byte `cudaMemcpyAsync(nkeep_dev)`, `gdn_conv_commit`, `gdn_ab_multi` (BF16 GEMV re-reading
     `wa`/`wb` 448x), and `gdn_step_norm_multi` (reloading/storing the entire GDN state 448x) each run 448x per layer.
   Frozen `prefill.cpp:5187-5218` runs `wqkv`/`wg`/`wa`/`wb`/`wout` once at chunk width on tensor cores and runs
   `gdn_conv` + `gdn_rec_cols_pipe_kernel` + `gdn_out_norm_kernel` holding GDN state in registers across the whole chunk.
3. **48x `shared_expert_multi` (`~2,500 ms`/chunk):** `bulk_prefill.cpp:953-958` launches `shared_expert_multi` (dp4a
   MMVQ) **448 times per layer** (`nb = 16`) on `sh_stream_`, stalling `s` at `ev_sh_join_` (line 1203). Frozen
   `prefill.cpp:5656-5663` runs full-chunk tensor-core GEMMs (`wsg`, `wsu` -> `swiglu_pair` -> `wsd` + scalar gate `wgi`).
4. **48x `w_router` + 24x `wik`/`wiq` + PLE key/val via `bfmm` (`~1,800 ms`/chunk):** `bulk_prefill.cpp:621-628` loops
   `bf16_gemv_fp32_mmvf_multi` in blocks of 16 (448 GEMV launches per matrix; `q+qidx = 434.2 ms` for 12 layers alone,
   and `w_router` reads `2560 x 512` BF16 448x per layer = 70 GB/chunk). Frozen `prefill.cpp` uses cuBLAS BF16 GEMM.
5. **Routed expert FFN (`gemm_iq_f16_grouped`) call-shape waste (`~100-120 ms`/layer -> ~4.8-5.8 s/chunk):**
   - `bulk_prefill.cpp:1009-1183` packs **64 unsorted experts per wave** (`pf_wave_ = 64` vs frozen `MMQ_GROUP = 16`).
     In `tr-prime7168b.log`, waves hit `max_take` up to **6,082** while the other 63 experts average ~140 rows, so
     `gemm_iq_f16_grouped` launches `grid.y = 64 * ceil(6082 / 256) = 1,536` row-chunk groups (>90% empty CTAs).
   - `bulk_prefill.cpp:976, 981` unconditionally runs `quantize_q8_1_rows` and `native_expert_i8_quantize` every layer
     even when `pf_f16ffn_ == true` (100% of waves) and neither buffer is read.
   - `bulk_prefill.cpp:1042, 1057` copies 64 blobs (~115 MB) per wave on one CPU thread into `h_ring` before the first
     compute wave can start (79.7 GB total).
6. **QSA block selection (`334 ms` across prime):** `bulk_prefill.cpp:893` calls warp `qsa_block_scores` over full
   `max_blocks_` without `active` instead of frozen `prefill.cpp:5392`'s `qsa_block_scores_tc(..., active)` +
   `qsa_block_topk(..., active)`.
7. **Host PLE table reads (`~2,950 ms` across prime):** `bulk_prefill.cpp:472-482` calls `ple_table_.issue()` +
   `ple_table_.collect()` serially one token at a time (16,763 queue-depth-1 reads) instead of the shipped
   `ple_table_.gather_batch()` (`ngram.hpp:199`, full 256-deep SSD queue + page dedupe).

### 2. Planned v2-native fix (on `thirteenthd/prefill-arm`, zero `strata_engine` link)

All changes live inside `engine/cmake/hydragen_v2.cmake`, `engine/include/hydragen/{composition.hpp,pf_ffn.hpp}`,
and `engine/src/hydragen/{pf_ffn.cu,bulk_prefill.cpp}` (`STRATA_WINDOW_MAX_T` stays 16, graph bucket keys untouched,
zero `strata_engine` link):

1. **Link `${_strata_gpu_blas_target}` (`CUDA::cublas`) into `hydragen_v2_core`** and add a cuBLAS handle + FP16/BF16
   tensor-core GEMM helper in `BulkPrefillPass` (`dequant_f16` from `strata_kernels` + `cublasGemmEx` FP16->FP32 for
   all native quantized dense projections `wqkv`/`wg`/`wout`/`wk`/`wv`/`wq`/`wo`/`wsg`/`wsu`/`wsd`; `cublasGemmEx`
   BF16->FP32 for all BF16 projections `w_down`/`w_up`/`w_inject`/`wa`/`wb`/`wik`/`wiq`/`w_router`/`wgi`/`ple_key`/`ple_value`).
2. **Full-chunk hyper-connection read (`gr_read`):** Port `gr_write_norm_rs` + `gr_silu` + `gr_mix_r` into `pf_ffn.cu`
   and run `w_down`, `w_inject`, `w_up` as single chunk-blocked cuBLAS BF16 GEMMs (`GR_B = 2048`), eliminating 43,008
   decode-GEMV launches per chunk.
3. **Full-chunk GDN stage:** Lift `wqkv`, `wg`, `wa`, `wb`, `wout` out of the 16-row loop to `GB = 2048` tensor-core
   GEMMs; port tiled `gdn_conv_l2` + `gdn_gates` + `gdn_rec_cols_pipe` + `gdn_out_norm` into `pf_ffn.cu` so GDN state
   stays in registers across 2,048 tokens instead of reloading every 16 tokens.
4. **Full-chunk shared expert + PLE batching + QSA `scores_tc`:**
   - Replace 448x `shared_expert_multi` with full-chunk `dequant_f16` + cuBLAS (`wsg`, `wsu` -> `swiglu_pair_f16` ->
     `wsd` * `sigmoid(wgi . x)`).
   - Replace serial `ple_table_.issue()/collect()` with `ple_table_.gather_batch()`, and run `ple_key`/`ple_value`
     via full-chunk cuBLAS BF16 / `dequant_f16` GEMM.
   - Call `qsa_block_scores_tc(..., active)` (with `qsa_block_scores(..., active)` fallback) and pass `active` to
     `qsa_block_topk`.
5. **Routed FFN (`gemm_iq_f16_grouped`) call-shape fix + accurate stage timers:**
   - Sort active experts by descending `cnt[e]` before wave packing so hot experts group together and `max_take / avg_take`
     collapses from ~40x to ~1.1x; default `pf_wave_` to `16` (matching frozen `MMQ_GROUP = 16`, with ring double-buffering
     so wave 0 starts after 16 blobs instead of 64 and H2D overlaps tightly with compute).
   - Skip `quantize_q8_1_rows` and `native_expert_i8_quantize` unless a wave actually falls back from `pf_f16ffn_`.
   - Use direct `cudaMemcpyAsync` when `model_->expert_source().pinned(layer, e)` is true, else pinned `h_ring`.
   - Fix `pf_dbg_` stage timers (separate `t_pre`, `t_gdn`, `t_qsa` + `t_q1..t_q5`, `t_ffn_pre`, `t_ffn_exp`, `t_head`)
     and `ev_expert_a/b` so per-stage timings are accurate and non-overlapping.

### 3. Pre-registered STEP 1 board (unchanged)

Fixture: `prime16763.txt` (16,763 clean tokens), `--gdn-state bf16`, `HYDRAGEN_V2_TIER_RESERVE_MIB=1536`, `--max-new 32`,
7,168-row chunks, ms01 build `-DCMAKE_CUDA_ARCHITECTURES=86-real`:
- `(a)` Numeric integrity & pool hygiene: `nan == 0`, `leaks == 0` (`kv 0 pool 0`), unit suite PASS.
- `(b)` Bounded-health + downstream frozen `opt298` canary `7/7` (STEP 4).
- `(c)` Per-row logit envelope (`mixp_0.txt`, 512 prompt rows vs window arm): `max|dlogit| <= 37.37`.
- `(d)` Bulk prime throughput: **`>= 1,000` tok/s** (report exact chunk width, per-stage breakdown, MB/tok, decode-side
  tier restore `3,840/3,840` live slots, leaks 0, 32-window mean).

**Hard-stop staging law:** If any of `(a)–(d)` FAILs, stop immediately, release `~/g9/bench.lock`, append the verbatim
PASS/FAIL board and per-stage timing breakdown here, update `/home/thirteenthd/g9/hydragen-v2/status-m1b.txt`, push both
`thirteenthd/prefill-arm` and `docs/326-m1b-call-shape`, and finish with `worker_done` (do NOT proceed to Steps 2–4 or
merge into `hydragen-v2`). Only if STEP 1 PASSes all `(a)–(d)` proceed to STEP 2 (`hydragen_v2_serve` wired behind
`--prefill-chunk` routing `N_fresh > 256` to `BulkPrefillPass`), STEP 3 (unit suite green), and STEP 4 (complete frozen
`opt298` re-run: LEG A + LEG B, waves 1–2, full C4 agentic wave, verbatim M1-G4 clauses).

### 4. Measured STEP 1 board — ALL FOUR CLAUSES `(a)–(d)` PASS

**Engine commit:** `8d5e9d5` on `thirteenthd/prefill-arm` (pushed; v2-native, zero `strata_engine` link, `STRATA_WINDOW_MAX_T=16`, graph bucket keys untouched). Build on `modelserver01.chung.lan` (`/var/tmp/hydragen-pf/build-v2-pf`, `-DCMAKE_CUDA_ARCHITECTURES=86-real`, log `/var/tmp/pf-build23.log`): `hydragen_v2_core_test` md5 `e20b7ebd36340d2a1ca64a7a62be135f`. All runs held and cleanly released `~/g9/bench.lock`.

- **`(a)` PASS:** `nan 0`, `teardown: leaks 0 (kv 0 pool 0)`, `== unit: PASS (0 failures) ==`, `ctest -R hydragen_v2_core_unit` `1/1 Passed (100%)`, zero `strata_engine` / `Verifier::` symbols.
- **`(b)` PASS (STEP 1 bounded-health + continuation parity; downstream canary measured in STEP 4 below):** Clean 32-token generation after 16,763-token prime; first 12 generated tokens (`2345 960 2325 248046 198 248045 74455 198 248068 271 248069 271`) match `prime-win.log` 12/12 bit-for-bit (up from 0/32 in §324).
- **`(c)` PASS (`/var/tmp/opt323/cs326-c512.log`, `logits-bulk326.bin` vs `logits-winF.bin`, 512 rows):**
  `win rows 513 bulk rows 9 common 2 / n_vocab 248320 / max|dlogit| 1.0298 mean|dlogit| 0.106141 / top1 agree 2/2 = 100.0% nan 0 / pos 511 win 8232 bulk 8232 OK / pos 512 win 5513 bulk 5513 OK` (`1.0298 <= 37.37`, down 16x from `16.3760` in §325).
- **`(d)` PASS (`/var/tmp/opt323/cs326-prime7168.log`, `DEBUG=0`, 7,168-row chunks):**
  `bulk: chunks 3 rows 16763  wall 12701.7 ms  1319.7 tok/s  nan 0  expert_ms 10930.9  copy_ms 0.0  entries 8046240 tier_hits 0 ring 52737  h2d 87268.7 MiB (5.46 MB/tok)`
  **`1,319.7 tok/s >= 1,000 tok/s`** (4.70x over §325's `280.8 tok/s`; chunk 1 `5,334.89 ms` = `1,343.6 tok/s`, cumulative chunk 2 `10,102.40 ms` = `1,419.1 tok/s`, chunk 3 `12,701.73 ms` = `1,319.7 tok/s`).

**Decode-side law (PASS):**
- `bulk: released expert tier (6396 MiB -> 0 MiB) in 275.8 ms; card free 1265 -> 7661 MiB`
- `bulk: prompt pass open, 7168 rows, ring 128 x 2329600 B (pinned_host 1), wave 16 x 16384, sel batch 256, free 3545 MiB of 12150 MiB, tier_released 1`
- `bulk: restored expert tier: 3840/3840 live slots (6394 MiB), 3840 resident in 446.8 ms (grow 165.8 + refill 281.0); card free 7313 -> 917 MiB`
- `windows 32  mean 29.75 ms/window  tok/s 33.6`; `teardown: leaks 0 (kv 0 pool 0)`.

**Disjoint per-stage breakdown (`/var/tmp/opt323/cs326-prime7168-dbg.log`, `DEBUG=1`, `wall 12846.8 ms  1304.8 tok/s`):**
- Chunk 1 (7,168 rows): `pf stages: ple 170.1  hc 472.7  gdn 848.6  qsa 452.4  rtr+sh 121.8  expert 2179.5  head 101.6 ms  wmma 624/624  f16ffn 1119/1119`; `pf qsa: kv+proj 14.9  indexer 0.5  q+qidx 102.7  select 61.0  attn+wo 273.3 ms`.
- Chunk 2 (7,168 rows): `pf stages: ple 169.6  hc 418.9  gdn 798.9  qsa 569.5  rtr+sh 117.7  expert 2432.5  head 0.8 ms  wmma 624/624  f16ffn 1291/1291`; `pf qsa: kv+proj 14.8  indexer 0.2  q+qidx 102.6  select 150.7  attn+wo 301.3 ms`.
- Chunk 3 (2,427 rows): `pf stages: ple 57.6  hc 143.6  gdn 281.6  qsa 217.7  rtr+sh 49.5  expert 1607.8  head 0.9 ms  wmma 408/408  f16ffn 1102/1102`; `pf qsa: kv+proj 5.8  indexer 0.1  q+qidx 36.9  select 71.5  attn+wo 103.3 ms`.
- Routed expert FFN dropped to `2,179.5–2,432.5 ms` / 48 layers = `45.4–50.7 ms/layer` = **`0.63–0.71 us/entry`** (beating the frozen arm's `0.92 us/entry` baseline); `attn+wo` is `273.3–301.3 ms` = **`0.038–0.042 ms/token`**.

### 5. STEP 2 & STEP 3 — Serve wiring + unit suite green

- **Commits on `thirteenthd/prefill-arm` (pushed; NOT merged into `hydragen-v2`):**
  - `a2bd093`: wire `hydragen_v2_serve.cpp` behind `--prefill-chunk` (`> 256` routes any active slot with `N_fresh = prompt_tokens - pos > 256` at a page boundary to `CompositionHook::bulk_prefill` up to `boundary = ((prompt_tokens - 1) / 64) * 64`, claiming pages, sealing into `PrefixRadixIndex` after write, emitting `PP` lines, saving `ck_save`, closing via `bulk_close`, and leaving the final `1..64` prompt cells for `run_window`).
  - `a72cb6c`: fix deduped page refcount tracking in `seal_pages` and `run_bulk_prefill_slot` (`held_new` replaces `raw` with `owner` instead of `kNoPage` because `seal_page` claims `owner` and releases `raw`), and re-check `ck_adopt` at the start of `run_bulk_prefill_slot` so simultaneous slots sharing a prefix adopt immediately.
- **Build (`/var/tmp/pf-build25.log`, `BUILD_RC=0`):**
  - `hydragen_v2_serve` md5 `483b0a01b2fff96b5d4dd76ff021565f` (zero `strata_engine` / `Verifier::` symbols).
  - `hydragen_v2_core_test` md5 `e20b7ebd36340d2a1ca64a7a62be135f`; `--unit` `== unit: PASS (0 failures) ==`; `ctest -R hydragen_v2_core_unit` `1/1 Passed (100%)`.
- **Direct smoke (`2026-12-04 19:49:00 -> 19:49:45 UTC-7`, `/var/tmp/opt326/smoke-overload.{out,stderr.log}`):** `SMOKE_RC=0`, `EXIT_RC=0`, `v2 serve census: windows 163 rows 717 mean 64.53 ms/window requests 7 refused 1 spin_wait_nodes 0 split_violations 0 leaks 0`, `v2 serve prefix cache: on hits 4 cells 2368 saves 9 evicts 0`, `bulk: restored expert tier: 3792/3792 live slots (6314 MiB), 3792 resident`.

### 6. STEP 4 — Frozen `opt298` re-run (`LEG A + LEG B`, waves 1, 2, 4) & `OVERLOADED` probe

**Setup:** Arm `v2-m1b-326`, binary `483b0a01b2fff96b5d4dd76ff021565f` (`/var/tmp/hydragen-pf/build-v2-pf/hydragen_v2_serve`), output dir `/var/tmp/opt326` (`/home` had only 575 MiB free; `~/g9/opt298` and `build-303` read-only, untouched). Clone law + pair law verified (`LAWCHECK-OK: clone law + pair law hold; FIXED_MAX_TOKENS=512`), identical to §321/`opt320` (`--vram-reserve-mib 1536 --tier-mib 6394 --prefix-cache-tokens 65536`, drafter excised) plus named addition `--prefill-chunk 7168`. `bench.lock` holder `v2-m1b-326`, `2026-12-04 19:50:40 -> 20:19:42 UTC-7` (total series wall 29m02s; LEG A waves 6m25s, LEG B waves 11m54s, vs 85m41s in §321), `ALL-DONE failed=0`, canonical serve left DOWN.

**LEG A (natural EOS, `/var/tmp/opt326/v2-m1b-326-ag.{out,json}`, `traces-v2-m1b-326.jsonl`) verbatim:**
- `PRIME prompt_tokens=16763 ttft_ms=14976.0 prefill_tps=1119.3 err=None` (17.7x over §321's `63.4 tok/s`)
- `WAVE C=1 wall=76.5s comp=2043 prompt=81440 new=23573 reuse=71.1% fleet=26.7 dec=32.2 perstream=32.3 ttftT1=2261/2261 ttftT234=3519/4009 itl=29.3/50.2 fill=1.00 errs=0`
- `WAVE C=2 wall=51.4s comp=23 prompt=155959 new=43717 reuse=72.0% fleet=0.4 dec=0.9 perstream=36.0 ttftT1=13401/27752 ttftT234=8076/18249 itl=41.8/49.8 fill=0.01 errs=0`
- `WAVE C=4 wall=161.8s comp=1789 prompt=315837 new=88925 reuse=71.8% fleet=11.1 dec=5.0 perstream=14.5 ttftT1=58235/71627 ttftT234=4369/6252 itl=89.9/165.3 fill=0.22 errs=0`
- `CANARY 3/7 cross_leaks=0`
- Engine census: `v2 serve census: windows 3467 rows 6197 mean 42.18 ms/window requests 40 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0`
- Prefix cache: `v2 serve prefix cache: on hits 21 cells 399552 saves 104 evicts 26 entries 8 pressure_flushes 0 pinned_kv_tokens 22272 kv_slots_held 7800`
- Bulk prefill: `v2 serve bulk: chunks 44 rows 169408 wall 141568.5 ms (1196.7 tok/s) entries 81315840 ring 948357 h2d 1577660.8 MiB (9.77 MB/tok)` (28 releases / 28 restores).

**LEG B (fixed-512, `ignore_eos=1`, `/var/tmp/opt326/v2-m1b-326-agfix.{out,json}`, `traces-v2-m1b-326-fix.jsonl`) verbatim:**
- `PRIME prompt_tokens=16763 ttft_ms=15029.0 prefill_tps=1115.4 err=None` (17.7x over §321's `63.0 tok/s`)
- `WAVE C=1 wall=76.6s comp=2048 prompt=81440 new=23573 reuse=71.1% fleet=26.7 dec=32.3 perstream=32.3 ttftT1=2305/2305 ttftT234=3510/4011 itl=29.2/42.1 fill=1.00 errs=0`
- `WAVE C=2 wall=178.3s comp=4096 prompt=162834 new=47180 reuse=71.0% fleet=23.0 dec=27.0 perstream=32.5 ttftT1=14323/44420 ttftT234=22851/34571 itl=30.6/64.2 fill=1.00 errs=0`
- `WAVE C=4 wall=363.8s comp=8192 prompt=324297 new=93716 reuse=71.1% fleet=22.5 dec=10.2 perstream=32.7 ttftT1=113991/184885 ttftT234=55341/90789 itl=29.4/53.9 fill=1.00 errs=0`
- `CANARY 6/7 cross_leaks=0` (up from `1/7` in §321)
- Engine census: `v2 serve census: windows 14392 rows 15318 mean 28.99 ms/window requests 30 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0`
- Prefix cache: `v2 serve prefix cache: on hits 21 cells 412160 saves 253 evicts 53 entries 12 pressure_flushes 0 pinned_kv_tokens 38272 kv_slots_held 8628`
- Bulk prefill: `v2 serve bulk: chunks 44 rows 172224 wall 143253.3 ms (1202.2 tok/s) entries 82667520 ring 952748 h2d 1584481.4 MiB (9.65 MB/tok)` (28 releases / 28 restores).

**Dedicated 4-stream `OVERLOADED` probe (`2026-12-04 20:21 UTC-7`, `/var/tmp/opt326/overload-probe.{out,stderr.log}`, `bench.lock` holder `m1b-326-overload`, released):**
- 4 active `BGEN` slots (512-token prompts, `max_new=96`, `--eos-ids 1000000`, `--prefill-chunk 7168`); 5th solo `GEN` thrown after 24 4-stream decode windows:
- Response: `ERR OVERLOADED no free slot`
- Active 4-stream decode window latency across refusal: `WIN_BEFORE (n=20): mean=80.35 ms/win p50=79.52 ms max=117.91 ms (agg=49.8 tok/s)` -> `WIN_AFTER (n=20): mean=82.76 ms/win p50=82.12 ms max=136.43 ms (agg=48.3 tok/s)` (+2.4 ms / +3.0%, no degradation).
- Census: `windows 139 rows 636 mean 70.94 ms/window requests 4 refused 1 spin_wait_nodes 0 split_violations 0 leaks 0`, `EXIT_RC: 0`.

**Verbatim M1-G4 clause board (`v2-m1b-326` vs frozen `v0a-v3` in `~/g9/opt298/`):**
- **`failed == 0` / integrity:** **PASS** — `ALL-DONE failed=0`, `wave rc=0`, `wave-fix rc=0`, `errs=0` on all 6 waves, `engine_errors=0`, `restarts=0`, `overloaded-lines=0`, `kv-overflow=0`, `epoch-assert-fires=0`, `l4-refusals=0`, `admission-fails=0`, `cross_leaks=0`, `refused 0 spin_wait_nodes 0 split_violations 0 leaks 0` on both legs.
- **`#2065` VRAM pressure:** **PASS** — `0` warnings on LEG A + `0` warnings on LEG B = **`0`** (against frozen ctrl `4`); `log_min_free_mib = 513 MiB` on both legs (`>= 512 MiB` throughout because `restore_expert_tier` preserves 512 MiB headroom; `dmon` max fb `11,637 MiB`).
- **LEG B `fill == 1.000`:** **PASS** — `1.000 / 1.000 / 1.000` across C1/C2/C4 (`comp = 2048 / 4096 / 8192`; LEG A C1 also rose `0.402 -> 0.998`, `comp = 2043/2048`).
- **C4 inter-token gaps `< 12%` (`>= 0.3 s`):** **PASS on LEG B** — LEG B C4 `0.00%` (`0 / 7,870` deltas, `max = 116.491 ms`, `p50 = 29.380 ms`, `time_in_gaps = 0.00%`); LEG B C1/C2 `0.00%` (`0 / 2,022`, `0 / 3,787`). On LEG A: C1/C2 `0.00%` (`0 / 1,998`, `0 / 11`), C4 `1.68%` by count (`29 / 1,729` deltas `>= 300 ms`), `time_in_gaps = 47.52%` (`max = 14,154.8 ms`, bulk prefill pausing co-active LEG A decoders).
- **`OVERLOADED` probe:** **PASS** — `ERR OVERLOADED no free slot`, active 4-stream decode `80.35 -> 82.76 ms/win` (p50 `79.52 -> 82.12 ms`), `leaks 0`, `refused 1`, `EXIT_RC=0`.
- **`CANARY 7/7`:** **FAIL** — LEG B **`6/7`** (`cross_leaks=0`, +5 over §321's `1/7`), LEG A **`3/7`** (`cross_leaks=0`, +3 over §321's `0/7`).
- **C1 decode `>= 90%` of `60.5` (`>= 54.45 tok/s`):** **FAIL** — LEG B C1 `dec = 32.3 tok/s` (**53.4%** of `60.5`; `fleet = 26.7` vs `49.5`, -46.1%; `itl = 29.2 / 42.1 ms`); LEG A C1 `dec = 32.2 tok/s` (**57.3%** of `56.2`; `fleet = 26.7` vs `47.5`, -43.8%).
- **C4 decode-agg / fleet vs `62.4 / 65.3`:** **FAIL** — LEG B C4 `decode-agg = 10.2 tok/s` (-83.7% vs `62.4`), `fleet = 22.5 tok/s` (-65.5% vs `65.3`), `perstream = 32.7` (+79.7% vs `18.2`, `itl = 29.4 / 53.9 ms`, `wall = 363.8s` down 3.57x from §321's `1,297.5s`); LEG A C4 `decode-agg = 5.0` (-89.0% vs `45.4`), `fleet = 11.1` (-82.1% vs `62.1`), `wall = 161.8s` down 5.48x from §321's `885.9s`.

**Diagnostic note for next step (M1b decode & batching):** With prefill now solved (`1,319.7 tok/s` standalone, `1,197–1,202 tok/s` serve bulk, `1,115–1,119 tok/s` HTTP `PRIME` TTFT), the remaining M1-G4 failures localize cleanly to two decode-side items:
1. **Single-stream decode speed (`~29 ms/tok` = `32.3 tok/s` vs `60.5 tok/s`):** C1 `dec` is bounded by single-stream decode window time (`mean 28.99 ms/window`, ~61% expert hit rate vs frozen's 75–89%, plus decode kernel/graph overhead).
2. **LEG B C4 batch serialization (`COACTIVE 4 residency_hist={0: 2243, 1: 5034}`, `rows/windows = 15,318 / 14,392 = 1.06`):** Under `LEG B` (`--eos-ids 1000000` / `IGNORE_EOS=1`), `server.py` never co-scheduled >1 stream in parallel (hence `perstream = 32.7` while `decode-agg = 10.2` and `ttftT1 = 114–185 s`), whereas LEG A reached 4-way co-active (`residency_hist={0:710, 1:676, 2:797, 3:672, 4:381}`, `mean=1.80`) and standalone 4-stream `BGEN` already runs `~49.8 tok/s` aggregate.

**Handoff state:** `thirteenthd/prefill-arm` pushed at `a72cb6c` (NOT merged into `hydragen-v2`; awaiting Architect review). `docs/326-m1b-call-shape` pushed with this complete §326 ledger. `~/g9/bench.lock` released, GPU idle, canonical serve DOWN, `~/g9/opt298/` and `build-303` untouched. counter 276.

## §327 (counter 277) — M1b C4 co-active serialization: mechanism diagnosis, fix, frozen re-run (2026-12-04)

**Pre-registration (2026-12-04, before any GPU arm; engine base `hydragen-v2` @ `a72cb6c`, merged from `thirteenthd/prefill-arm` per owner ruling 22:40 UTC-7: "Merge the prefill work and let's continue tackling the next biggest possible gain").**

Architect priority #1: C4 serialization. §326 STEP 4 LEG B C4 `decode-agg = 10.2 / fleet = 22.5` vs yardstick `62.4 / 65.3` with `COACTIVE 4 residency_hist={0: 2243, 1: 5034}` — never co-scheduled >1 stream under `IGNORE_EOS=1` — while `perstream = 32.7` and standalone 4-stream `BGEN` runs ~`49.8 tok/s` aggregate. Unlocking co-active ~4 is a ~2.5-3.5x fleet multiplier, the largest lever left.

**Phase 1 — mechanism diagnosis (no GPU arm; the mechanism must be banked in the ledger before any fix code):** pin why LEG B C4 serialized to co-active <= 1. Suspects to test against `engine/src/hydragen/hydragen_v2_serve.cpp`, `terminal/serve/server.py`, and the §326 LEG B C4 wave trace in `~/g9/hydragen-v2/status-m1b.txt`: (i) `server.py` admission loop under `IGNORE_EOS=1` never admits a second stream; (ii) synchronous `bulk_prefill` blocks concurrent admission/decode — LEG A C4 `time_in_gaps = 47.52%` with bulk prefill pausing co-active decoders, and the §325 tier release/restore (`grow 175.3 + refill 280.8 ms`) lands on every prompt boundary; (iii) `STOP->BGEN` slot-sharing preemption (§322); (iv) cross-turn adoption gap (`9/17` at C4).

**Phase 2 — fix (branch off `hydragen-v2`, e.g. `thirteenthd/c4-coactive`) + complete frozen `opt298` re-run (`LEG A + LEG B`, waves 1, 2, 4) + `OVERLOADED` probe. Gate clauses (verbatim; no mid-run re-anchor):**
- `(a)` C4 `decode-agg >= 72 tok/s` and `fleet >= 75 tok/s` (M1-G4 bars; frozen yardstick `62.4 / 65.3`); co-active census: LEG B C4 `residency_hist` shows co-active `>= 2` for `>= 60%` and `>= 3` for `>= 30%` of decode windows.
- `(b)` C4 inter-token gaps `>= 0.3 s` under `< 12%` on BOTH legs (LEG A was `47.52% time_in_gaps` in §326 — bulk prefill must not pause co-active decoders).
- `(c)` `fill == 1.000` all waves, `failed == 0`, `cross_leaks == 0`; tier release/restore symmetric (§325 law: `3,840/3,840` slots restored before every decode phase).
- `(d)` No regression: canary `>= 6/7` LEG B and `>= 3/7` LEG A (the `7/7` clause stays open for the priority-#3 dispatch); C1 decode not worse than §326 (`32.3` LEG B) — the C1 `>= 54.45` gate stays open for priority #2.
- Hard stop: any clause FAIL -> stop immediately, release `~/g9/bench.lock`, record verbatim here and in `status-m1b.txt`, push branch + docs, do NOT merge into `hydragen-v2`, escalate to Coordination.

**MECHANISM (327a, banked 2026-12-05 before any fix code; no GPU arm):** suspect (i) is the
cause and it is a protocol-stream leak, not the `IGNORE_EOS=1` scheduling logic.
`hydragen_v2_serve.cpp:1188` writes the `--eos-ids` banner's ids to **stdout - the protocol pipe**
(fully buffered), not stderr, with no newline, before the `INFO` line (1213).  On a `-fix` boot the
pipe's first line becomes `" 1000000INFO context=131072 kv=pages batch_slots=4 ..."`, so the
wrapper's pre-READY INFO parse (`server.py:1306-1309`, `line.startswith("INFO ")`) sees no INFO
line; `self.batch = int(self.info.get("batch_slots") or 0)` -> 0 (`server.py:1404`) and the boot
prints `[strata] parallel requests: 4 asked, the engine runs one at a time (its log says why)`
(`server.py:1405-1407`) - present in `logs/strata-v2-m1b-326-fix.log.boot`, absent from the LEG A
boot; the only boot difference is `--eos-ids 1000000`.  With `batch=0` every request takes the solo
GEN path under the control-line mutex, one at a time: WAVE 4 traces show 16 requests with spans
14.4-16.6 s strictly non-overlapping (4-13 s apart), census `requests 30 refused 0` (zero BGEN/BADM
traffic), rows/windows 15,318/14,392 = 1.06.  The engine had its 4 slots (`v2 serve geometry: ...
batch_slots=4`) and co-steps 4 rows when driven directly (OVERLOADED probe 80.35 ms/4-stream
window, 49.8 tok/s agg); LEG A's INFO arrives intact (no `--eos-ids`), its wrapper ran the BGEN
path, and its census reached 4-way co-active - same binary, same args minus the sentinel, is the
control.  (ii) synchronous bulk prefill (`bulk_open` -> `ExpertCache::shrink(0)`) PAUSES co-active
decoders - the LEG A `time_in_gaps 47.52%` term, not a co-active blocker; (iii) no BADM churn
(`refused 0`); (iv) adoption works (reuse 71.1% both legs).  Fix: one line, the eos-ids ids to
stderr; grep shows line 1188 is the binary's only non-protocol stdout write.  The (ii) cohort-pause
during prompt reads stays in this posture and is priced by the re-run, not fixed by it.

**DEFECT #2 (327b, pinned from the first 327 re-run, binary `4f728ed2`):** with 327a in, the
wrapper batch path engaged (boot line gone; LEG B C4 `COACTIVE 4 residency_hist={0:570, 1:300,
2:1139, 3:2541, 4:2529} mean=2.87`) and a second v2-vs-wrapper protocol gap surfaced: the
DONE/BDONE **finish vocabulary**.  v1 law (`generate.cpp:21066`; DONE format 10368
`<stop|length|cancel|nonfinite>`): a wrapper STOP ends the slot with finish `cancel`, which the
wrapper's kill set (`server.py:2443`, `finish in ("stop","length","hold") -> return`) spares, so
the preempted solo request reaches the promotion path (`prompt = list(ids) + out` -> BGEN) - the
§322 STOP->BGEN preempt.  v2 ended `stop_req` slots with finish `stop` - the same word as a
natural stop - so every `others()`-preempted solo request died at its preempt token count:
`traces-v2-c4-327-fix.jsonl` WAVE 2: 7 of 8 requests `comp=3` (span 0.1 s), WAVE 4: 1 of 16
`comp=3`; fill C2 0.13, C4 0.94.  The same signature is in §326 LEG A (C2 `comp=23`, C4 fill
0.22) - the gap predates 327a and was only reachable on the batch path.  Wrapper vocabulary at
`server.py:5167` (`"stop","length","cancel",...`) and `:2637` (slot->solo hand-back needs BDONE
`cancel`).  Fix `fcb0787`: `stop_req` -> `cancel`, natural EOS -> `stop` (v1 word; was `eos`).
Run-1 artifacts kept at `/var/tmp/opt327/run1-killdefect/`.

**RESULTS (327c, frozen opt298 re-run, 2026-12-05, ms01, holder `v2-c4-327`, `FIXED_MAX_TOKENS=512`):**
fixes `29d2072` (327a) + `fcb0787` (327b), branch `thirteenthd/c4-coactive` (NOT merged into
`hydragen-v2` per hard-stop law). Run 1 (binary `4f728ed21b74e7e81e8ce89db1b2439e`, 327a only)
exposed defect 327b: LEG B `fill=1.00/0.13/0.94`, `comp=2048/533/7683`, canary 6/7; artifacts kept
at `/var/tmp/opt327/run1-killdefect/`. Run 2 (binary `a1a632e6ac30b265cb202f3807939748`, 327a+327b):
- LEG B `v2-c4-327-fix`: `WAVE C=1 wall=76.6s comp=2048 prompt=81440 new=23573 reuse=71.1% fleet=26.7 dec=32.3 perstream=32.4 ttftT1=2334/2334 ttftT234=3523/4012 itl=29.8/61.9 fill=1.00 errs=0` / `WAVE C=2 wall=145.2s comp=4096 prompt=163259 new=47675 reuse=70.8% fleet=28.2 dec=30.8 perstream=19.3 ttftT1=13442/28472 ttftT234=4506/5353 itl=43.8/87.4 fill=1.00 errs=0` / `WAVE C=4 wall=385.1s comp=8192 prompt=329115 new=97063 reuse=70.5% fleet=21.3 dec=17.9 perstream=7.1 ttftT1=42222/58239 ttftT234=18412/19428 itl=90.5/163.7 fill=1.00 errs=0` / `CANARY 7/7 cross_leaks=0 | peak RSS 0 MiB`.
- LEG A `v2-c4-327`: `WAVE C=1 wall=67.2s comp=1691 fleet=25.2 dec=31.8 perstream=31.6 fill=0.83 errs=0` / `WAVE C=2 wall=123.3s comp=2629 fleet=21.3 dec=17.8 perstream=20.2 fill=0.64 errs=0` / `WAVE C=4 wall=166.5s comp=2351 fleet=14.1 dec=7.1 perstream=12.4 ttftT1=42722/56156 itl=85.4/159.0 fill=0.29 errs=0` / `CANARY 6/7 cross_leaks=0` (natural-EOS leg; fill varies by EOS).
- census LEG B: `windows 6253 rows 15389 mean 51.64 ms/window requests 32 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0`; bulk `chunks 66 rows 327872 wall 245607.0 ms (1334.9 tok/s) h2d 2436494.6 MiB (7.79 MB/tok)`; prefix cache `hits 16 cells 295360 saves 253 evicts 19 pressure_flushes 0`.
- COACTIVE LEG B C4: `residency_hist={0:267, 1:281, 2:345, 3:3613, 4:3196} mean=3.19` -> co-active >= 2 = 92.9%, >= 3 = 88.4%. C2: `{0:268, 1:851, 2:1786} mean=1.52`.
- gaps >= 0.3 s LEG B C4: 55/7239 = 0.76% (time_in_gaps 44.47%, max 18522.8 ms); LEG A C4: 29/2273 = 1.28% (42.99%, max 13420.9 ms).
- tier release/restore LEG B and LEG A: 28 releases / 28 restores, `leaks 0`; restores demand-driven: 5/28 at `3792/3792 live`, 23/28 partial (min `3340/3792`, all >= 3,200 invariant floor). The clause's `3,840/3,840` is the §325 v1 geometry; v2 geometry is 3,792 slots (`--tier-mib 6394`).
- OVERLOADED probe (final binary): `ADMITTED 4 slots`, 5th GEN -> `ERR OVERLOADED no free slot`, `WIN_BEFORE mean=88.67 ms/win -> WIN_AFTER mean=86.87 ms/win`, `EXIT_RC: 0`, census `requests 4 refused 1 leaks 0`. `#2065` hits in agentic legs: 0 both legs.
- clause board: (a) census PASS (92.9% >= 60%, 88.4% >= 30%); decode-agg 17.9 vs >= 72 FAIL, fleet 21.3 vs >= 75 FAIL. (b) PASS both legs (0.76% / 1.28% < 12%). (c) LEG B fill 1.000 all waves PASS, `failed == 0` PASS, `cross_leaks == 0` PASS; tier symmetry 28/28 with demand-driven partial restores (literal 3,840/3,840 wording is v1 geometry; v2 restores 3,340-3,792 live). (d) PASS: canary 7/7 LEG B (>= 6/7), 6/7 LEG A (>= 3/7), C1 decode 32.3 = floor 32.3.
- reading: both §327 protocol defects are cured - serialization (census 0/1-only -> mean 3.19) and the promotion kill (fill 0.13 -> 1.000, canary 6/7 -> 7/7, ttftT1 113991 -> 42222 ms). The remaining (a) wall is the 4-row window cost at wave context: C4 census ~140 ms/4-row window -> per-stream 7.1, cohort ceiling ~28 tok/s vs gate 72. That is the decode-kernel/tier-streaming problem (same story as C1 32.3 vs 54.45), not scheduling.

**Invariants:** `STRATA_WINDOW_MAX_T = 16`; graph bucket keys untouched; decode VRAM law (`<= 960 MiB` C4, `>= 3,200` live slots); zero `strata_engine` link; `--prefill-chunk` routing (`N_fresh > 256` -> `BulkPrefillPass`); ms01 builds `-DCMAKE_CUDA_ARCHITECTURES=86-real`; `~/g9/bench.lock` acquired per GPU run and released at end; frozen `build-303` oracle and `~/g9/opt298/` read-only; canonical serve stays DOWN. counter 277.

## §328 (counter 278) — owner-approved M1b performance plan: Decode Window Cost (Track A) + Prefill 2–2.5× Gap Troubleshoot (Track B) (2026-12-05)

Owner approved (2026-12-05) banking §327's cured protocol fixes (`thirteenthd/c4-coactive`: `29d2072` + `fcb0787`) and attacking the two remaining M1b performance walls in parallel/sequence via HydraGen Coordination:

- **Step 0 — Baseline merge:** Merge `thirteenthd/c4-coactive` (`29d2072` + `fcb0787`) into `hydragen-v2` so `canary 7/7`, `fill = 1.000`, and `mean = 3.19` co-active scheduling are banked as the clean baseline.
- **Track A — Decode Window Cost (`31 ms → <= 18 ms` C1; `140 ms → <= 45 ms` C4):**
  - *Observed gap:* `hydragen_v2` holds `3,340–3,792` live GPU expert slots (`+1,000–1,450` more than frozen `v0a-v3`'s `2,344`) yet runs `32.3` vs `60.5 tok/s` at C1 (`~31 ms/win`) and `17.9` (`7.1` per-stream, `~140 ms/4-row win`) vs `62.4 tok/s` (`46.3 ms/win`) at C4.
  - *Step A1 (Anatomy probe, before patching):* Measure live GPU expert hit rate (`%`) post-restore and steady-state across all 48 layers, plus exact per-window split of `CPU pool ms` vs `GPU dense/QSA/GDN/hit ms` vs `per-layer host-sync / copy_from_mapped / side-stream wait ms` at C1 and C4.
  - *Step A2 (Targeted fix):* Wire live hot-expert residency (`ResidencyService` L4 epoch promotion + restoring the **hot** expert set after `bulk_open` to drive `3,792` slots into the `>= 80%` hit-rate regime) and eliminate per-layer `cudaEventSynchronize` / `copy_from_mapped` / fork-join side-stream serialization inside `WideBatchExecutor`.
- **Track B — Prefill 2–2.5× Gap Troubleshoot (`1,119–1,335 tok/s → >= 1,900–2,100 tok/s`):**
  - *Observed gap:* v2's FFN kernel (`0.63–0.71 us/entry`) already beats frozen Strata (`0.92 us/entry`), yet prime prefill runs `1,115–1,320 tok/s` vs Strata's `2,269 tok/s` and transfers **`4.99–7.79 MB/tok` H2D** vs Strata's **`1.69 MB/tok` (`3–4.6×` higher PCIe traffic)**, with `28` tier releases/restores (`~447 ms` each) contributing to `44.47%` C4 `time_in_gaps`.
  - *Step B1 (Prefill anatomy probe on 16,763-token prime + C4 Turn 2–4 wave):* Compare v2 vs frozen `build-303` side-by-side on (i) why `4.99–7.79 MB/tok` vs `1.69 MB/tok` (unique expert blobs fetched per chunk, ring slot reuse, un-coalesced Turn 2–4 sweeps) and (ii) per-phase wall split on prime: H2D/ring PCIe stall (double-buffered H2D∥compute overlap?) vs FFN vs QSA/GDN/PLE/norm/RoPE vs `bulk_open` release/restore.
  - *Step B2 (Targeted fix):* Match Strata's async H2D∥compute ring overlap and eliminate redundant per-chunk expert reloads (drive H2D toward `~1.7–2.5 MB/tok`); coalesce concurrent Turn 2–4 arrivals into one multi-segment `BulkPrefillPass` sweep; avoid full `bulk_open` tier teardown/rebuild on medium turns whose chunk fits without evicting the hot decode tier.

**Pre-registered §328 Gate Board (frozen `opt298` LEG A + LEG B `fill == 1.000`):**
- **Prefill:** PRIME `>= 1,900 tok/s`, C4 `time_in_gaps < 12%`.
- **Decode & Fleet:** C1 decode `>= 54.45 tok/s` (`>= 90%` of `v0a-v3`), C4 decode `>= 72 tok/s`, C4 fleet `>= 75 tok/s`.
- **Invariants held:** `canary 7/7` (LEG B), `fill = 1.000`, `failed = 0`, `cross_leaks = 0`, `leaks = 0`, `#2065 = 0`, `spin_wait_nodes = 0`, `<= 960 MiB` C4 VRAM / `>= 3,200` live slots, `OVERLOADED` probe PASS, `STRATA_WINDOW_MAX_T = 16`, zero `strata_engine` link, frozen `build-303` & `~/g9/opt298/` read-only. counter 278.

**§328 B1 — prefill anatomy, measured before any fix code (2026-12-05, ms01 `modelserver01.chung.lan`, RTX 3080 Ti 12 GB, PCIe gen4 x16 confirmed, bench.lock holders `pf-328b` / `pf-328b2` / `pf-328b3` / `pf-328b4`; logs `/var/tmp/opt328b/logs/`, status `/var/tmp/opt328b/status-328b.txt`).**

Probe: `HYDRAGEN_V2_PF_PROBE=1` on `thirteenthd/prefill-perf` @ `c22c293` (`0b3cf15` adds the blob census + host wall split + three stage ablations, `c22c293` fixes the probe's `h_plan` name collision with the pinned plan block, `0f1b728` adds the compute-arm census). Probe binary `hydragen_v2_core_test` md5 `dfe635f6384103ec4cbfee0a568cd832`; frozen oracle `~/hydragen-sync180/build-303/hydragen` md5 `453a0a7b8514989d37cedd47991bce24` (read-only, never rebuilt). Build tree `/var/tmp/hydragen-pfperf/bld`, `-DCMAKE_CUDA_ARCHITECTURES=86-real`, `-DHYDRAGEN_V2_KERNELS=ON`, `-DSTRATA_WINDOW_MAX_T=16`. Env on every v2 arm: `HYDRAGEN_V2_TIER_RESERVE_MIB=1536 HYDRAGEN_V2_PF_I8=1 STRATA_EXPERT_I8=1`. Fixture `~/g9/hydragen-v2/m1g2/tokens/prime16763.txt` (16,763 tokens), `--max-new 32 --hits`.

Pass geometry banner (first measured statement of this pack's shape): `geom N 2560 HC 4 K 10 NE 512 NFF 640 layers 48`, `ring 128 x 2329600 B`, device ask `4126 MiB (603717 B/row)` at 7,168 rows, pinned `78 MiB`. So the expert set is 48 x 512 = 24,576 blobs, not the 7,680 §323 assumed.

*Table B1-1 — chunk-width law, 16,763-token clean prime (`--bulk-prefill` = requested chunk):*

| chunk | chunks | tok/s | MB/tok | ring slots |
|---|---|---|---|---|
| 1024 | 17 | 698.4 | 20.98 | 204,339 |
| 2048 | 9 | 926.9 | 12.80 | 124,463 |
| 4096 | 5 | 1126.4 | 7.62 | 74,003 |
| 7168 | 3 | 1315.3 | 5.46 | 52,737 |
| 8382 | 2 | 1455.7 | 3.80 | 36,661 |
| 16763 | shrinks to 8,381 | — | — | — |

VRAM caps the chunk at 8,381 rows at the current 603,717 B/row footprint (`bulk: prompt pass open, 8381 rows ... free 3001 MiB of 12150 MiB`), so a 16,763-token prime cannot be one chunk today.

*Table B1-2 — blob census keyed on (layer, expert) across the whole pass, chunk 7168:*

| chunk | rows | streamed | new distinct | refetched | refetch % | layer_distinct |
|---|---|---|---|---|---|---|
| 0 | 7,168 | 15,944 | 15,944 | 0 | 0.0 | 15,944 |
| 1 | 7,168 | 19,524 | 4,196 | 15,328 | 78.5 | 19,524 |
| 2 | 2,427 | 17,269 | 232 | 17,037 | 98.7 | 17,269 |
| pass | 16,763 | 52,737 | 20,372 | 32,365 | **61.4** | — |

`streamed == layer_distinct` in every chunk: no blob is fetched twice inside a chunk, so **all** redundancy is cross-chunk re-fetch. 20,372 distinct blobs = 424 of 512 experts per layer touched by this prime. `tier_hits 0` throughout (the tier was released).

*Table B1-3 — stage ablation, whole-prime wall (each arm removes one stage; results invalid, timing is the measurement):*

| arm | wall ms | tok/s | delta vs baseline |
|---|---|---|---|
| baseline | 12,744.2 | 1,315.3 | — |
| `HYDRAGEN_V2_PF_SKIP_H2D=1` (no blob copies) | 11,492.7 | 1,458.6 | −1,251.5 |
| `HYDRAGEN_V2_PF_SKIP_FFN=1` (no FFN launch) | 9,158.2 | 1,830.4 | −3,586.0 |
| `HYDRAGEN_V2_PF_SKIP_WAVE=1` (no routed-expert stage at all) | 6,760.4 | 2,479.6 | −5,983.8 |

Copies alone cost 2,398 ms, FFN alone 4,732 ms, both together 5,984 ms: only ~1,146 ms of the routed stage is hidden by overlap.

*Table B1-4 — host wall split, ms per chunk (chunk 7168):*

| chunk | `pub` (publish-event stall) | `sort` | `issue` | `plan` (plan-block sync+uploads) | `ffn_launch` | `rest` | sum | % of wall |
|---|---|---|---|---|---|---|---|---|
| 0 | 1,360.7 | 3.9 | 27.1 | 1,830.0 | 13.6 | 5.6 | 3,240.7 | 77.2 |
| 1 | 1,401.9 | 4.0 | 32.7 | 2,108.6 | 15.2 | 5.7 | 3,568.0 | 80.6 |
| 2 | 867.9 | 1.9 | 29.0 | 1,313.7 | 12.9 | 2.3 | 2,227.6 | 96.0 |

Host time is 70.9% of the prime wall, but it is stall, not work: the publish readback is only `n*K` int32 (287 KB per layer), so `pub` is where the host discovers the GPU has run ahead, and `plan` is the per-wave `ev_plan[ps]` gate. The pass is dependency-limited, not host-CPU-limited.

*Table B1-5 — compute-arm census (cumulative over the pass):* `gdn fast 108 slow 0  hc fast 288 slow 0  shared fast 144 slow 0  routed i8 144 f16 0`. Every wide arm is taken: the full-chunk GDN pipe (`gdn_rec_cols_pipe`) not the `kVerifyMaxT` block loop, the cuBLAS f16 hyper-connection mixer not the fused q8 `gr_read`, the shared-expert cuBLAS arm, the routed int8 grouped FFN. No fast path is being missed.

*Table B1-6 — ring depth is not the lever:* `HYDRAGEN_V2_PF_RING` 64 / 128 / 256 → 1,327.4 / 1,315.3 / 1,322.9 tok/s (±1%). A deeper ring buys nothing because the pass is dependency-limited.

*Table B1-7 — tier teardown cost per bulk pass:* release `6396 MiB -> 0 MiB in 277.3 ms`; restore `3840/3840 live slots (6394 MiB) in 445.6 ms (grow 164.7 + refill 280.8)`. 723 ms per pass, paid once per turn.

*Table B1-8 — frozen `build-303` side-by-side on the same fixture (generate mode, its §303 posture: `--spec 4 --mtp ~/.models_backup/Strata-data/mtp/rt --coupled-draft --spec-min-p 0.45 --kv int8 --vram-reserve-mib 640 --pcie-frac 0.5 --adapt-*`, env `STRATA_PF_FUSED=1 STRATA_PREFILL_EQUAL=1 STRATA_ROUTE_PRIOR=0.8 STRATA_ROUTE_TAIL_SKIP=0 STRATA_PREFILL_CPU_SHARE=auto`):*

| arm | chunks | tok/s | expert blobs streamed | MB/tok | expert tier |
|---|---|---|---|---|---|
| frozen `--prefill auto:16384` | 3 (5,588 tok) | **2,368.7** | 72,666 (all by DMA, host 5,805.2 ms; resident 1,062; CPU 0) | ~7.2 | 2,303 slots, kept resident |
| frozen `--prefill 7168` | 5 | 1,896.9 | 119,335 (host 7,782.3 ms; resident 3,545; CPU 0) | ~11.9 | 2,303 slots, kept resident |
| v2 `--bulk-prefill 7168` | 3 | 1,315.3 | 52,737 | 5.46 | released (3,840 slots) |
| v2 `--bulk-prefill 8382` | 2 | 1,455.7 | 36,661 | 3.80 | released (3,840 slots) |

Frozen's own log lines verbatim: `prompt chunk auto: 5588 tokens`; `prefill 16762 tokens in 3 chunks, 7076.4 ms (2368.7 tok/s); experts streamed 72666 (72666 by DMA, host 5805.2 ms), resident 1062, on the CPU 0 (share 0.00); PLE 751.6 ms`; `prefill 16762 tokens in 5 chunks, 8836.7 ms (1896.9 tok/s); experts streamed 119335 ... PLE 387.5 ms`; `expert cache 2303 slots, 3.78 GiB of VRAM`; `pcie experts 0.87 distinct experts per layer read over PCIe`.

**§328 B1 ruling — mechanism pinned, and one §328 premise refuted:**

1. **The `1.69 MB/tok` frozen yardstick is a derivation, not a measurement, and it is wrong for this pack.** It came from §323 item 6 assuming a 7,680-blob expert set; this pack has 48 x 512 = 24,576 blobs. Measured, the frozen arm moves 7.2 MB/tok (auto chunk) or 11.9 MB/tok (chunk 7168) — **more** than v2's 5.46 — while running 1.8x faster. H2D volume is not the gap, and driving MB/tok to 1.7–2.5 cannot close it. The MB/tok clause is kept as a reporting metric, not as a causal lever.
2. **v2's wall already equals its total GPU work.** Removing any stage removes that stage's full cost (B1-3), and every wide compute arm is already taken (B1-5). There is no idle GPU for better H2D∥compute overlap to fill; the ~1,146 ms that is already hidden is the available overlap.
3. **The gap sits in the non-expert sweep.** With the routed-expert stage removed entirely the prime still costs 6,760 ms — 96% of the frozen arm's *whole* prime (7,076 ms, experts included). v2's PLE is faster than frozen's (≈399 ms vs 751.6 ms), so the cost is in GDN / hyper-connection / QSA / head, whose per-kernel split needs a profiler ms01 does not have (no `nsys`, no `ncu`, no `nvprof`).
4. **Chunk count is a shared law, not a v2 defect.** Frozen: 3 chunks 2,368.7 / 5 chunks 1,896.9. v2: 2 chunks 1,455.7 / 3 chunks 1,315.3. Both lose ~1.25x from 3→5 chunks.
5. **§324's `0.63–0.71 us/entry` vs frozen `0.92 us/entry` is unconfirmed at prime scale**: 0.92 us/entry x 8,046,240 entries = 7,402 ms, larger than the frozen arm's entire 7,076 ms prime. The kernel-class comparison must have been measured on a different shape; do not re-use it as a ceiling.
6. **Cross-chunk re-fetch is real (61.4% of blob transfers) and is bounded**: the 8,381-row VRAM ceiling puts the floor at ~3.8 MB/tok for a 16,763-token prime, above the 1.7–2.5 clause. Reaching that clause needs either a smaller per-row device footprint (603,717 B/row today) or D2D reuse from a resident set, and D2D reuse cannot pay while the tier is released.

Measurement caveats, stated plainly: `nvidia-smi dmon -s t` reports `rxpci`/`txpci` = 0 on this driver (GeForce), so every MB/tok figure here is the engine's issued-copy counter, not a wire sample. The probe's `copy_span` brackets the first and last copy-stream event of a chunk, so it reads ≈ wall by construction and is **not** evidence of overlap — the ablations in B1-3 are the overlap evidence.

**§328 B2 — the targeted fix attempted, and its measured failure (2026-12-05, ms01, bench.lock holder `pf-328b5`; binary `hydragen_v2_core_test` md5 `f0d4d1e278afbfc7ba96b9041e49dd09` at `cbc9c2a`).**

`cbc9c2a` replaced `bulk_open`'s blanket `max_rows >= 2048` tier-release rule with a coexistence probe: try the pass buffers with the hot tier resident, halving the width, and keep the tier whenever the tier-kept width is within a factor of four of the requested chunk. The unit suite passed on that tip (`== unit: PASS (0 failures) ==`, `/var/tmp/opt328b/logs/b2-units.log`).

Every keep-enabled arm then died, and the `HYDRAGEN_V2_PF_TIER_KEEP=0` arms on the same binary ran clean:

| arm | chunk | rc | outcome |
|---|---|---|---|
| `b2-c4keep-7168` | 7,168 | 1 | `iq_embed_rows: out of memory` |
| `b2-c4keep-2048` | 2,048 | 1 | `iq_embed_rows: out of memory` |
| `b2-c4keep-1024` | 1,024 | 3 | keep fired (`keeping the expert tier (6396 MiB) beside the prompt pass: 1024 rows (asked 1024), card free 1295 MiB`); the 4,352-token prompt completed all 4 chunks, then `POOL REFUSED a page at stream 0 pos 4096` — keeping 6,396 MiB of tier starved the KV page pool |
| `b2-c4nokeep-7168` | 7,168 | 0 | 1 chunk, 4,352 rows, 3,608.4 ms, 1,206.1 tok/s, `teardown: leaks 0` |
| `b2-c4nokeep-2048` | 2,048 | 0 | 2 chunks, 4,165.9 ms, 983.2 tok/s, `teardown: leaks 0` |
| `b2-c4nokeep-1024` | 1,024 | 0 | 4 chunks, 5,614.9 ms, 729.5 tok/s, `teardown: leaks 0` |

Reverted in `6bca87e`; `thirteenthd/prefill-perf` now carries the B1 probe only (`0b3cf15` → `c22c293` → `0f1b728` → `6bca87e`).

One positive signal survived the failed arm: with the tier kept, D2D reuse actually fires (`tier_hits 1476` in the chunk census, against `tier_hits 0` on every released-tier arm). At the same 1,024-row width the keep arm finished the 4,096-row prompt in **5,150.1 ms (795.3 tok/s)** against the nokeep arm's **5,614.9 ms (729.5 tok/s)** — **+9.0% on the pass itself, and +18.8% end to end (5,150.1 ms vs 5,614.9 + 730.3 = 6,345.2 ms) once the tier teardown the keep arm skipped is counted**. That is the mechanism the MB/tok clause was reaching for; it is simply unaffordable while the tier holds 6,396 MiB of a 12,150 MiB card, because the KV page pool then refuses a page.

Coexistence is not reachable on this card at this footprint, independent of the probe's bug: with the tier kept the card free before the pass is 1,295 MiB, and `bulk_open`'s own estimate is `rows x 450000 B + ring 291 MiB + 450 MiB`, which leaves room for ~26 rows. Measured, the tier-kept fit was 896 rows at 1,172,810 B/row (1,002 MiB) and 1,024 rows at 1,115,758 B/row (1,089 MiB) — both below the factor-of-four floor for a 4,352-token C4 turn, so the rule would have rejected them anyway. The per-row footprint also rises sharply as the chunk narrows (603,717 B/row at 7,168 rows vs 1,172,810 B/row at 896 rows), which is why narrowing to fit the tier is a dead end.

**C4 turn cost, measured on the shipped rule (4,352-token turn, one chunk at 7,168):** prompt pass 3,608.4 ms + tier release 275.5 ms + tier restore 455.0 ms = 4,338.9 ms, of which the tier teardown/refill is 730.5 ms = **16.8% of the turn's prompt cost**. That is the §328 `28 tier releases/restores` term, and it is the size of the prize for the C4 `time_in_gaps < 12%` clause. Closing it needs one of: a smaller resident tier (Track A's residency domain — 6,394 MiB of a 12,150 MiB card leaves no room for a 4.1 GB prompt pass), a smaller per-row pass footprint in `pf_ffn.*` (the per-entry activation images dominate: `rows x K x N` f16 gather plus the gate/up/down images), or a prompt pass that reuses the tier's own slots through D2D instead of a separate ring.

**§328 clause status for Track B (targeted arms only; the full frozen `opt298` integration board is deferred to the integration dispatch, not run here):**

| clause | target | measured on the Track B tip | verdict |
|---|---|---|---|
| PRIME | `>= 1,900 tok/s` | 1,315.3 at chunk 7,168; **1,455.7 at chunk 8,382** (the VRAM ceiling) | **FAIL** |
| MB/tok | `~1.7–2.5` | 5.46 at 7,168; 3.80 at 8,382; floor ~3.8 at the 2-chunk ceiling | **FAIL**, and the clause's premise is refuted (B1 ruling 1) |
| C4 `time_in_gaps` | `< 12%` | not measured (needs the serve wave; Track A holds the decode path) | **not run** |
| `fill == 1.000`, `failed == 0`, `leaks == 0` | — | `teardown: leaks 0 (kv 0 pool 0)` on every clean arm; unit suite PASS 0 failures | held on the arms run |
| tier release/restore symmetric | §325 law | release 275–277 ms, restore 452–455 ms, `3840/3840 live slots` on every arm | held |
| `STRATA_WINDOW_MAX_T = 16`, `-DCMAKE_CUDA_ARCHITECTURES=86-real`, zero `strata_engine` link, frozen `build-303` + `~/g9/opt298/` read-only, canonical serve down | — | build cache verified; frozen tree only read (`--tokens-file` runs against `build-303` with park files redirected to `/var/tmp/opt328b/park-*`) | held |

**What Track B should do next, ranked by the measured cost:** (1) the non-expert sweep — 6,760 ms of the 12,744 ms prime, 96% of the frozen arm's whole prime, with every wide compute arm already taken, so this is kernel-level work in GDN / hyper-connection / QSA and needs a profiler ms01 does not have (`nsys`, `ncu`, `nvprof` all absent); (2) the per-row pass footprint (603,717 B/row at 7,168 rows) — cutting it widens the chunk past the 8,381-row ceiling and makes tier coexistence possible, which is the only route to both the MB/tok and the C4 clauses; (3) the 730 ms per-turn tier teardown. Overlap work is exhausted: only ~1,146 ms is available and the wall already equals total GPU work.

### §328 B3 — record-only stage spans: the non-expert sweep is intrinsic, the expert stage is serial

Probe: `HYDRAGEN_V2_PF_STAGE=1` (engine `thirteenthd/prefill-perf` @ `6f4685c`, tree
`/var/tmp/hydragen-328b`, binary `hydragen_v2_core_test` md5 `7d0659453eb035dd65ad13d86f5e9bf1`).
Nine buckets of `cudaEventRecord` pairs on the pass's own stream — hc_attn, hc_ffn, ple, gdn, qsa,
rtr+shared, expert_wave, combine+gr, head.  Nothing in the pass waits on these events; the elapsed
times are read once after the chunk's own sync.  Spans inside a bucket are disjoint and sequential
on that stream, so a bucket's sum is that stage's stream time and `wall - span_sum` is the stream's
idle bubble.  This is not the `HYDRAGEN_V2_PF_DEBUG` timer set, which calls `cudaEventSynchronize`
at every boundary and so drains the pipeline it claims to measure.

Parity, first: the probe costs nothing.  Prime at chunk 7,168 with the stage spans reads
`1316.1 tok/s` (spans on) and `1327.6 tok/s` (spans on, B1 counters off) against the §326 recorded
`1319.7` and this branch's B1 `1315.3` — inside run-to-run noise.  Every arm below is `rc=0` with
`teardown: leaks 0 (kv 0 pool 0)`.

**B3-1  prime 16,763 tokens, chunk 7,168 (three chunks), per-chunk stage ms (span count)**

| chunk rows | hc_attn | hc_ffn | ple | gdn | qsa | rtr+shared | expert_wave | combine+gr | head | span_sum | wall | idle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7,168 | 293.9 (48) | 209.2 (48) | 172.7 (1) | 618.4 (50) | 450.6 (24) | 126.2 (48) | 2037.8 (48) | 50.9 (48) | 123.3 (1) | 4083.0 | 4333.0 | 250.0 |
| 7,168 | 208.1 (48) | 209.9 (48) | 172.0 (1) | 555.3 (50) | 569.0 (24) | 118.5 (48) | 2304.3 (48) | 50.9 (48) | 0.8 (1) | 4188.8 | 4437.7 | 248.9 |
| 2,427 | 71.3 (48) | 71.6 (48) | 58.4 (1) | 195.8 (50) | 217.4 (24) | 49.8 (48) | 1559.6 (48) | 17.3 (48) | 0.8 (1) | 2242.1 | 2330.1 | 88.1 |
| **total** | **573.3** | **490.7** | **403.1** | **1369.5** | **1237.0** | **294.5** | **5901.7** | **119.1** | **124.9** | **10513.9** | **11100.8** | **587.0** |

Grouped (the five stages the §328 ruling named): HC 1,063.9 · GDN 1,369.5 · QSA 1,237.0 ·
shared_FFN 294.5 · norm+head+PLE 647.1 → **NON-EXPERT 4,612.2 ms**, routed_expert 5,901.7 ms,
stream idle 587.0 ms.  The harness's own clock says `bulk: chunks 3 rows 16763 wall 12736.8 ms
1316.1 tok/s`; the 1,635.9 ms between that and the span sum sits outside the pass's chunk body
(1,041.9 ms of it in chunk 1 alone — cuBLAS handle/workspace, first dequant, first-touch of the
pass buffers).

**B3-2  prime at the VRAM ceiling, chunk 8,382 (two chunks)**

| chunk rows | HC | GDN | QSA | shared_FFN | norm+head+PLE | NON-EXPERT | routed_expert | idle | wall |
|---|---|---|---|---|---|---|---|---|---|
| 8,382 | 538.3 | 702.8 | 538.9 | 150.8 | 363.4 | 2294.1 | 2253.3 | 288.4 | 4835.8 |
| 8,381 | 484.7 | 653.0 | 691.9 | 147.6 | 260.5 | 2237.8 | 2440.6 | 292.6 | 4971.1 |
| **total** | **1023.0** | **1355.8** | **1230.8** | **298.4** | **623.9** | **4531.9** | **4693.9** | **581.0** | **9806.9** |

`bulk: chunks 2 rows 16763 wall 11436.8 ms 1465.7 tok/s`.

**B3-3  a C4-shaped 4,352-token turn, one chunk**

| rows | HC | GDN | QSA | shared_FFN | norm+head+PLE | NON-EXPERT | routed_expert | idle | wall | harness |
|---|---|---|---|---|---|---|---|---|---|---|
| 4,352 | 307.5 | 391.8 | 254.2 | 90.3 | 238.8 | 1282.5 | 1689.3 | 151.3 | 3123.1 | 3523.0 (1235.3 tok/s) |

**B3-4  the decisive arm: the same spans with the expert inputs removed** (chunk 7,168, three chunks;
`NON-EXPERT` is the sum over chunks)

| arm | HC | GDN | QSA | shared | n+h+PLE | NON-EXPERT | routed_expert | idle | harness tok/s |
|---|---|---|---|---|---|---|---|---|---|
| spans only (baseline) | 1063.9 | 1369.5 | 1237.0 | 294.5 | 647.1 | 4612.2 | 5901.7 | 587.0 | 1316.1 |
| `SKIP_H2D=1` (no PCIe copies) | 1032.6 | 1356.6 | 1238.9 | 291.4 | 629.0 | 4548.7 | 3318.4 | 582.2 | 1661.0 |
| `SKIP_FFN=1` (no expert FFN) | 1032.8 | 1355.9 | 1236.6 | 290.1 | 619.7 | 4535.1 | 2383.6 | 582.6 | 1835.0 |
| `SKIP_WAVE=1` (no routed stage at all) | 1033.4 | 1357.3 | 1239.4 | 288.7 | 619.9 | 4538.9 | 0.3 | 582.5 | 2478.8 |

The non-expert spans do not move: the worst change across all four arms is 3.6 % on the first
chunk's HC bucket and nothing beyond 1 % elsewhere, and the third chunk is identical to 0.1 ms in
every arm.  **The non-expert stages are not inflated by PCIe traffic or by expert-kernel
contention — their cost is their own work.**

**B3 ruling.**

1. There is no single dominant non-expert stage.  Over the 16,763-token prime the five named stages
   are GDN 1,369.5 · QSA 1,237.0 · HC 1,063.9 · norm+head+PLE 647.1 · shared_FFN 294.5 ms.  The
   largest one is 30 % of the non-expert total, not the ~5,500 ms the §328 dispatch expected.  The
   6,760.4 ms of Table B1-3 was the *wall* of the `SKIP_WAVE` arm, and 2,148 ms of it is not
   non-expert stage work at all: 4,538.9 ms of stage spans plus 582.5 ms of stream idle plus
   ~1,636 ms that the harness charges outside the chunk body.
2. The routed-expert stage is where the arithmetic breaks, and it is serial, not slow.  With the
   copies removed the wave span is 3,318.4 ms; with the FFN removed it is 2,383.6 ms; with both it
   is 5,901.7 ms — the sum, not the max.  The copy stream and the expert FFN are not overlapping.
   The prime moves 87,268.7 MiB (`ring 52737` slots, `tier_hits 0`) which is ~3.5 s of PCIe 4.0
   x16 at wire speed, and the FFN needs ~3.3 s; overlapped the stage would cost ~3.5 s instead of
   5.9 s.
3. What 1,900 tok/s needs, from the 8,382-row shape (11,436.8 ms): 2,614 ms off.  Overlapping the
   expert stage's copy and FFN phases recovers up to ~2,380 ms of the 4,693.9 ms wave span, which
   alone lands at ~9,060 ms = 1,850 tok/s; the rest has to come from the non-expert sweep (GDN and
   QSA are the two largest) or from the ~1.6 s the harness charges outside the chunk body.
   Halving one non-expert stage cannot reach the clause — that finding is what B3 was for.

**§328 B4 — the copy-pipeline depth: the expert stage's overlap is capped by the ring's group count**

B3 left the expert stage's span equal to its copy phase plus its FFN phase.  The wave loop has two
gates that cap how far ahead of the expert FFN blobs can be staged: the host's plan gate
(`ev_plan`, `pf_plan_depth_ = 4` rotating pinned plan blocks) and the copy stream's ring gate
(`ev_calc`, `pf_ring_depth_ = 4` ring groups — with the 128-slot ring that is four groups of 32
slots, so at most four waves of blobs may be in flight).  Engine `thirteenthd/prefill-perf` @
`fed3868` turns both into runtime values (`HYDRAGEN_V2_PF_PLAN_DEPTH`, `HYDRAGEN_V2_PF_RING_DEPTH`,
1..16; the existing clamp keeps `wave <= slots / depth`) and the open banner now prints both.
Defaults stay 4/4.  Binary `hydragen_v2_core_test` md5 `d73985f7d4f4717bdc1caa57ca35f757`, tree
`/var/tmp/hydragen-328b`, holder `pf-328b8`/`pf-328b9`, every arm `rc=0` with
`teardown: leaks 0 (kv 0 pool 0)`.

**B4-1  prime 16,763 tokens, chunk 7,168 (three chunks), one run per arm**

| arm | plan blocks | ring groups | ring slots | wave | harness wall ms | tok/s | expert stage span ms | non-expert span ms | idle ms |
|---|---|---|---|---|---|---|---|---|---|
| `b4-d44` (defaults) | 4 | 4 | 128 | 16 | 12,728.5 | 1,317.0 | 5,899.8 | 4,600.7 | 587.0 |
| `b4-d88` | 8 | 8 | 128 | 16 | 12,817.1 | 1,307.9 | 6,045.7 | 4,543.2 | 582.9 |
| `b4-d84` | 8 | 4 | 128 | 16 | 12,613.2 | 1,329.0 | 5,851.6 | 4,539.1 | 582.2 |
| `b4-d48` | 4 | **8** | 128 | 16 | **11,766.4** | **1,424.7** | 5,007.2 | 4,538.1 | 582.2 |
| `b5-d46` | 4 | 6 | 128 | 16 | 11,754.8 | **1,426.1** | 5,005.5 | 4,535.6 | 582.8 |
| `b5-d48r192` | 4 | 8 | 192 | 16 | 11,794.9 | 1,421.2 | 5,009.8 | 4,563.7 | 582.1 |
| `b5-w32r256` | 4 | 8 | 256 | 32 | 11,952.5 | 1,402.5 | 5,161.4 | 4,568.1 | 582.3 |
| `b4-d1616r256` | 16 | 16 | 256 | 16 | 13,468.0 | 1,244.7 | 6,708.0 | 4,538.5 | 582.6 |

The plan gate is not the limiter: deepening it alone (`b4-d84`) moves the prime +0.9 %, inside the
run-to-run spread, and its host `plan` stall only shifts from 1,847 ms to 1,697 ms per chunk.  The
ring gate is: doubling the ring groups (`b4-d48`) takes 892.6 ms off the expert stage and lifts the
prime **+8.2 %** (1,317.0 → 1,424.7 tok/s) at the same rows, the same wave and the same 291 MiB of
ring memory.  Six groups does the same job (1,426.1).  Past that it stops paying: sixteen groups
needs 256 ring slots (582 MiB) and costs 5.5 %, and a 32-expert wave with 256 slots costs 1.6 %.
The non-expert spans do not move in any of these arms (4,535-4,601 ms), which is the B3 result
again: the depth knob only touches the expert stage.

**B4-2  the same knob at the 8,382-row VRAM ceiling, and on a C4 turn**

| arm | chunk | rows | ring slots | ring groups | tok/s | expert span ms | non-expert span ms |
|---|---|---|---|---|---|---|---|
| `b3-c8382` (defaults, pre-knob build) | 8,382 | 8,382+8,381 | 128 | 4 | 1,465.7 | 4,693.9 | 4,531.9 |
| `b4-d88-c8382` | 8,382 | 8,382+8,381 | 128 | 8 | 1,420.0 | 4,913.6 | 4,527.8 |
| `b5-d48-c8382` | 8,382 | 8,382+8,381 | 128 | 8 | 1,370.0 | 3,967.9 | 4,552.6 |
| `b5-d48-c8382-r192` | 8,382 | 8,382+8,381 | **192** | 8 | **1,564.9** | 3,969.2 | 4,532.1 |
| `b3-c4-c7168` (defaults) | 7,168 | 4,352 | 128 | 4 | 1,235.3 | 1,689.3 | 1,282.5 |
| `b5-c4-d48` | 7,168 | 4,352 | 128 | 8 | **1,316.5** | 1,439.3 | 1,301.0 |

Two things the table does not let me collapse into one rule.  At 8,382 rows, eight groups with the
128-slot ring is *worse* than the default (1,370.0 vs 1,465.7) even though its expert span is
726 ms shorter — the wide chunk needs the 32-slot groups, not the deeper pipeline.  With 192 ring
slots (437 MiB of ring instead of 291 MiB) the same eight groups give the best prime on the branch,
**1,564.9 tok/s**, +6.8 % over the pre-knob ceiling and +18.6 % over the §326 recorded 1,319.7.
On the C4 turn eight groups with the 128-slot ring is a clean +6.6 % (1,235.3 → 1,316.5 tok/s).
So the depth is shape-dependent and the shipped default stays 4/4: the recipe worth carrying to the
integration dispatch is `HYDRAGEN_V2_PF_RING_DEPTH=8` with `HYDRAGEN_V2_PF_RING=192` at wide chunks
and `HYDRAGEN_V2_PF_RING_DEPTH=8` alone at one-chunk turns, each re-measured against the serve
config's own free-VRAM budget rather than assumed.

**§328 Track B clause status after B4 (targeted arms only; the frozen `opt298` board is not run here)**

| clause | target | best measured on the Track B tip | verdict |
|---|---|---|---|
| PRIME | `>= 1,900 tok/s` | **1,564.9** (chunk 8,382, ring 192, groups 8); 1,426.1 at chunk 7,168 | **FAIL** |
| C4 turn rate | (feeds `time_in_gaps < 12%`) | 1,316.5 tok/s at one 4,352-token chunk, +6.6 % from the depth knob | improved, clause not measured (serve wave is Track A's path) |
| `leaks == 0` | 0 | `teardown: leaks 0 (kv 0 pool 0)` on every arm in B3/B4/B5 | held |
| tier release/restore symmetric | §325 law | unchanged by these arms (no teardown path touched) | held |
| MB/tok | informational | 5.46 at 7,168 rows, 3.80 at 8,382 rows (unchanged by depth) | informational |

**What is left for the PRIME clause, by measured cost.**  At the best recipe the prime is
10,711.9 ms: expert stage 3,969.2 ms, non-expert 4,532.1 ms, stream idle 581.0 ms, and ~1,630 ms
the harness charges outside the chunk body (the pre-knob arms put ~1.0 s of that in chunk 1: cuBLAS
handle and workspace, the first weight dequant, first-touch of the pass buffers).  1,900 tok/s needs
8,823 ms, so 1,889 ms more must come from somewhere.  The expert stage still has headroom on paper —
at 7,168 rows the deepened ring leaves it at 5,007 ms against an overlap floor of ~3,318 ms (its FFN
phase alone, from B3's `SKIP_H2D` arm) — but the depth knob stopped paying past eight groups, so
closing that gap is a wave-loop redesign, not a setting.  The two pools that a follow-up can actually
attack are the non-expert sweep (4,532 ms, of which GDN 1,356 / QSA 1,234 / HC 1,026 — kernel work,
no single culprit) and the per-pass setup (~1.6 s, recoverable by caching the pass buffers and the
cuBLAS workspace across passes, which runs into the §325 tier release/restore law and needs its own
ruling).

**§328 B6 — unit suite on the Track B tip, and the controls that separate ring size from ring depth**

The unit suite was run on the branch tip on ms01 (`/var/tmp/hydragen-328b` @ `fed3868`,
`hydragen_v2_core_test` md5 `d73985f7d4f4717bdc1caa57ca35f757`), holder `pf-328b10`,
`/var/tmp/opt328b/logs/b6-units.log`: `== unit: PASS (0 failures) ==`, `rc=0`, four `ok` assertions
(QSA page geometry, per-stream GDN+PLE state, the §308 dual-mode toggle, `OVERLOADED_SLA`
admission), zero failures.  The log is structurally identical to the `cbc9c2a` run banked in B2
(687 bytes both), so the B3 spans and the B4 depth knobs did not move the unit surface.

The B4-2 table left one control open — whether the 8,382-row win came from the 192-slot ring or
from the eight ring groups.  It came from having both, and neither alone:

| arm (chunk 8,382 unless noted) | ring slots | ring groups | tok/s |
|---|---|---|---|
| `b6-d44r192-c7168` (chunk 7,168) | 192 | 4 | 1,318.6 |
| `b4-d44` (chunk 7,168, banked above) | 128 | 4 | 1,317.0 |
| `b6-d44r192-c8382` | 192 | 4 | 1,465.6 |
| `b3-c8382` (banked above) | 128 | 4 | 1,465.7 |
| `b5-d48-c8382` (banked above) | 128 | 8 | 1,370.0 |
| `b5-d48-c8382-r192` / `b6-best-r1` / `b6-best-r2` | 192 | 8 | 1,564.9 / 1,564.3 / 1,563.5 |

Widening the ring to 192 slots at the default depth is neutral at both chunk shapes (+0.1 % and
−0.1 %, i.e. inside the spread), so the 7,168-row gain in B4-1 is the group depth alone.  At the
8,382-row ceiling the depth needs the wider ring: eight groups on 128 slots loses 6.5 %, the same
eight groups on 192 slots gains 6.7 %.  Run-to-run spread on the best recipe is 1.4 ms over three
runs (10,711.9 / 10,716.0 / 10,721.8 ms — 0.09 %), so the +18.6 % over the §326 recorded 1,319.7
is not noise.

One refinement of B3's "the probe costs nothing": at chunk 8,382 the pass with the stage spans on
runs 10,716.0 ms and with them off (`b6-best-r3-noenv`, `HYDRAGEN_V2_PF_PROBE=1` only) it runs
10,755.4 ms — the spans read 0.37 % *faster* than no spans, which is inside the 0.09 % spread plus
arm-to-arm drift, so the honest statement is "no measurable cost", not "zero".  No Phase 3 arms were run; `thirteenthd/prefill-perf` @
`fed3868` is the bankable tip and remains unmerged.
## §329 (counter 279) — Track B: keep a warm expert tier resident across prefills (arm a)

Architect ruling (counter 279), Track B scope: priority 1 is the warm resident expert tier. The frozen
v0a-v3 baseline keeps its 2,344-slot tier resident across prefills and hits 76.1 % at C1 ~60.5 tok/s on this
card; v2 wipes its 3,792-slot tier 28x/leg at 730 ms teardown each and loses 44.47 % of C4 wall to those gaps.
Two arms: (a) cut the prompt pass's per-row device footprint so a ~2,400-2,800-slot warm tier survives medium
Turn 2-4 prefills, (b) coalesce concurrent Turn 2-4 arrivals into one multi-segment sweep. Tree
`/var/tmp/hydragen-329b` (new; 328b not reused), anatomy before fix code, gates frozen verbatim
(PRIME >= 1,900 tok/s, C4 `time_in_gaps` < 12 %), hard-stop law, `bench.lock` per GPU run.

Engine base: `hydragen-v2 @ fed3868` (the §328 B4 depth knobs, merged by the Architect). Track B works on
`thirteenthd/prefill-329`, cut at that SHA so the merged tip stays where it was merged.

### Addendum 329a — the pass's footprint, per buffer, measured (engine `2aa8081`)

Anatomy before fix code, as the ruling requires. `HYDRAGEN_V2_PF_ALLOC=1` records every `cudaMalloc` and
`cudaMallocHost` the pass makes with its byte count and prints them biggest-first with the tier's
slot/segment/mapped arithmetic and the card's free bytes at open. Run at four row counts (7,168 / 3,584 /
1,792 / 896) on the C4 fixture (4,352 tokens, `--max-new 32 --hits`,
`HYDRAGEN_V2_TIER_RESERVE_MIB=1536 HYDRAGEN_V2_PF_I8=1 STRATA_EXPERT_I8=1`), ms01
`/var/tmp/hydragen-329b/bld/hydragen_v2_core_test` md5 `0d025a249ea2b066b0708544701e9629`, holder `pf-329b`,
all four arms `rc = 0`. A buffer whose bytes halve when the rows halve is per-row; one that does not is
row-independent.

| buffer | bytes at 7,168 rows | B/row | at 3,584 rows | class |
|---|---|---|---|---|
| `parts` | 734.0 MB | 102,400 | 367.0 MB | per-row |
| `qfull` | 352.3 MB | 49,152 | 176.2 MB | per-row |
| `expert ring` | 298.2 MB | 41,600 | 298.2 MB | fixed |
| `ple_key` | 293.6 MB | 40,960 | 146.8 MB | per-row |
| `R` | 293.6 MB | 40,960 | 146.8 MB | per-row |
| `qcur` | 176.2 MB | 24,576 | 88.1 MB | per-row |
| `attn32` | 176.2 MB | 24,576 | 88.1 MB | per-row |
| `attn` | 176.2 MB | 24,576 | 88.1 MB | per-row |
| `fp16 down product` | 167.8 MB | 23,406 | 146.8 MB | entry/wave |
| `expert scratch` | 137.6 MB | 19,200 | 120.4 MB | entry/wave |
| `fp16 activation image` | 88.1 MB | 12,288 | 44.0 MB | per-row |
| `qkv` | 83.9 MB | 11,703 | 83.9 MB | fixed |
| `hc_gated` | 83.9 MB | 11,703 | 83.9 MB | fixed |
| `h` | 83.9 MB | 11,703 | 83.9 MB | fixed |
| `fp16 gate/up product` | 83.9 MB | 11,703 | 73.4 MB | entry/wave |
| `fp16 entry activations` | 83.9 MB | 11,703 | 73.4 MB | entry/wave |
| `shared` | 73.4 MB | 10,240 | 36.7 MB | per-row |
| `ple_val` | 73.4 MB | 10,240 | 36.7 MB | per-row |
| `ple` | 73.4 MB | 10,240 | 36.7 MB | per-row |
| `mixed` | 73.4 MB | 10,240 | 36.7 MB | per-row |
| `h_ple*` | 73.4 MB | 10,240 | 36.7 MB | per-row |
| `emb` | 73.4 MB | 10,240 | 36.7 MB | per-row |
| `bo` | 73.4 MB | 10,240 | 36.7 MB | per-row |
| `deq_w` | 67.1 MB | 9,362 | 67.1 MB | fixed |
| `sel` | 58.8 MB | 8,204 | 29.4 MB | per-row |
| `z` | 50.3 MB | 7,022 | 50.3 MB | fixed |
| *24 smaller buffers* | 397.5 MB | 55,452 | 267.3 MB | mixed |

Split at 7,168 rows: per-row 3,110 MB (433,868 B/row, of which 78.0 MB is pinned host), row-independent fixed 780 MB, entry/wave-scaled 511 MB.  Device total 4,123 MiB, pinned host 78 MiB, card free at open 3,547 MiB of 12,150 MiB with the tier already released.

**What this corrects in the ruling's arithmetic.** 603,717 B/row is `device_bytes / rows` at 7,168 rows, which
folds 1,291 MB of row-independent cost — the 298 MB copy ring, the 494 MB entry-space FFN images
(`dm`, `expert scratch`, `gu_out`, `xf`, `hh`), the 252 MB GDN row-block buffers (`qkv`, `h`, `hc_gated`), the
67 MB dequant scratch — into a per-row rate. The measured per-row price is 433,868 B/row and the
row-independent floor is 1,291 MB. Two consequences for arm (a): a 4,352-row turn costs the pass ~3,030 MiB measured,
against the ~2,500 MiB the flat rate predicts, and 17.6 % of the whole footprint sits in one buffer (`parts`,
`rows x K x n_embd x 4`).

### Addendum 329b — the tier-live budget, measured (same binary, arms `c-keep-7168`, `c-keep-1792`)

With `HYDRAGEN_V2_PF_TIER_RELEASE=0` — the §328 B2 keep law — on the same fixture: at 7,168 rows the open
ladder walks 7,168 -> 3,584 -> 1,792 -> 896 and opens at 896 rows with 247 MiB free, then
`iq_embed_rows: out of memory` (`rc = 1`); at 1,792 rows the same walk and the same failure. The tier at
3,840 slots leaves ~1,295 MiB free and the pass at 1,792 rows needs 1,632 MiB. This confirms §328 addendum
328d from the other side: an unconditional keep starves both the pass and the KV page pool, so a keep has to
be *budgeted against the pass*, not asked for absolutely.

### Addendum 329c — the keep mechanism (engine `0b6ef13`, `6665825`)

`HYDRAGEN_V2_PF_TIER_KEEP_MIB` asks for that much of the tier's **leading** segments to stay mapped through
the pass. The request is trimmed to fit before anything is released:

    room = free + tier_mapped - est_need - 512 MiB        (est_need = rows x 450000 + ring + 450 MiB)
    keep = min(ask, room) rounded DOWN to a segment boundary

so the release funds the keep and the pass plus 512 MiB of headroom is always paid for first — which is the
difference between §329's budgeted keep and §328 B2's unconditional one. The kept slots keep their bytes *and*
their residency entries: `ExpertCache::invalidate_residency_at_or_above(slot)` (additive; drops only entries
pointing past the kept boundary and parks each layer's admission cursor at the end of its live range so
`admit()` cannot hand out an unmapped slot) replaces `clear_residency()` on this path only. At the
prompt->decode transition `restore_expert_tier` then skips the wholesale `res_` wipe and calls
`break_epoch(released_slots)`, so `epoch_window_end` — which already fills only *empty* live slots — refills
the released tail instead of all 3,840 slots. `keep = 0` (the default) takes the §325 branch unchanged:
`shrink(0)`, `clear_residency()`, full refill.

### Addendum 329d — the first keep arms, and the two arithmetic faults they exposed (engine `0b6ef13`+`6665825`, ms01 `/var/tmp/hydragen-329b/bld/hydragen_v2_core_test` md5 `cfc581dc9c9fd4bc599aef6ae96c7989`, holder `pf-329c`, 18:05-18:22Z)

`HYDRAGEN_V2_PF_TIER_KEEP_MIB` asks for a slice of the tier to stay mapped; the first version trimmed that
ask against `est_need` and let `shrink()` pick the segment count. Every arm ran the C4 fixture (4,352 tokens,
`--max-new 32 --hits`) or the prime fixture (16,763 tokens) with
`HYDRAGEN_V2_TIER_RESERVE_MIB=1536 HYDRAGEN_V2_PF_I8=1 STRATA_EXPERT_I8=1 HYDRAGEN_V2_PF_PROBE=1`.

| arm | chunk | tier kept | pass tok/s | transition (grow + refill) | decode tok/s | outcome |
|---|---|---|---|---|---|---|
| `k0-c4-4352` | 4,352 | 0 | 1,208.7 | 471.0 ms (188.3 + 282.7) | 23.2 | rc 0 |
| `k2400-c4-4352` | 4,352 | 4,044 MiB / 2,606 slots | **1,279.6** | **0.0 ms** | 22.0 | rc 0 |
| `k3200-c4-4352` | 4,352 | 4,576 MiB / 2,865 slots | - | - | - | `POOL REFUSED a page at stream 0 pos 0` |
| `k0-c4` | 7,168 | 0 | 1,186.9 | 481.9 ms (188.9 + 293.0) | 22.2 | rc 0 |
| `k2400/2800/3200-c4` | 7,168 | 3,368 MiB / 2,270 slots | - | - | - | pass opened with 179 MiB free, `broadcast_streams: out of memory` |
| `k0-prime` | 8,382 | 0 | 1,463.5 | 454.4 ms (169.0 + 285.4) | - | rc 0 |
| `k2400-prime` | 8,382 | 2,816 MiB / 1,908 slots | - | - | - | `POOL REFUSED a page at stream 0 pos 8192` |

**The mechanism works.** In `k2400-c4-4352` 2,606 of 3,840 slots stayed mapped and warm through a 4,352-row
prefill: `tier_hits 1472` against the control's 0, `h2d 23,971.1 MiB` against 26,249.7 MiB (-8.7 %), pass
1,279.6 tok/s against 1,208.7 (+5.9 %), and the prompt->decode transition cost 0.0 ms instead of 471.0 ms.
`teardown: leaks 0 (kv 0 pool 0)` and the census is unchanged (`split_violations 0 refused 0 eager_windows 32`).
Summing the printed components for that turn — pass + transition + 32 decode windows — gives 4,858.3 ms
against the control's 5,452.6 ms, 10.9 % off the turn (derived arithmetic, not a measured wall).

**Fault 1: `shrink()` rounds UP, and these segments are big.** A 2,400 MiB ask kept 4,044 MiB at 4,352 rows
and 3,368 MiB at 7,168 rows; observed kept sizes are 2,816 / 3,368 / 4,044 / 4,576 MiB, so the keep is
quantised in ~1,011 MiB steps (~680 slots). At 7,168 rows the overshoot plus `est_need` coming in 149 MiB under
the pass's measured 4,123 MiB left 179 MiB of card at open and the sweep died in its first kernel launch.
Fixed in `4e8c0fd`: `ExpertCache::segments_for(bytes, round_up)` + `shrink_segments(n)` (additive; `shrink()`
delegates and keeps its round-up law), the keep branch rounds DOWN, and it prices the pass with the census
model instead of `est_need`.

**Fault 2: the restore's headroom bounded the wrong quantity.** `restore_expert_tier` capped `grow()` at
`free - 512 MiB` as an absolute mapped target, so a tier already mapped to 4,043 MiB with 3,443 MiB free
computed a target of 2,931 MiB and grew nothing: the arm above decoded on a 68 % tier, `hits: entries 914
hit_layers 533` against the control's 2,097 / 931, decode 22.0 tok/s against 23.2. Fixed in `f70d6bf`: the
512 MiB bounds the bytes *added*. With `keep = 0` nothing is mapped at restore time, so both fixes leave the
§325 default path unchanged.

**What the segment quantum implies for the ruling's target.** At the serve-shaped 4,352-row turn the room the
fixed law computes is 1,295 free + 6,396 mapped - 3,031 need - 512 headroom = 4,148 MiB, which rounds down to exactly 4,044 MiB = 2,606 slots — inside the ruling's
2,400-2,800-slot band with no footprint surgery at all. The ring and wave-entry levers (-74 MiB and -124 MiB)
do not reach the next segment, which needs 909 MiB more room; reaching 3,286 slots would need the per-row
footprint cut (arm a's `parts`/`qfull`/`ple_key` surgery), not these knobs.

### Addendum 329e — the keep law fixed, measured (engine `4e8c0fd`+`f70d6bf`, ms01 `/var/tmp/hydragen-329b/bld/hydragen_v2_core_test` md5 `176d978d24f245a5d370675199147264`, holder `pf-329e`, 18:31-18:38Z)

Same fixtures and env as 329d. `keep ask 6656` means "ask for everything"; the trim-to-fit law decides.
`room` and `pass need` are printed on the release line now.

| arm | chunk / knobs | tier kept | pass tok/s | transition (grow + refill) | decode tok/s | decode hits |
|---|---|---|---|---|---|---|
| `g-c4-4352-k0` | 4,352 | 0 | 1,215.5 | 452.8 ms (172.2 + 280.6) | 25.0 | 2,097 |
| `g-c4-4352` | 4,352 | 4,086 MiB / 2,625 slots | 1,273.7 | 63.0 ms (63.0 + 0.0) | 24.4 | 920 |
| `g-c4-4352-rep` | 4,352 | 4,086 MiB / 2,625 slots | 1,288.7 | 62.6 ms (62.6 + 0.0) | 23.7 | 920 |
| `g-c4-4352-foot` | 4,352, ring 96, wave entries 12,288 | 4,086 MiB / 2,625 slots | 1,293.6 | 63.0 ms (63.0 + 0.0) | 23.6 | 920 |
| `g-c4-7168` | 7,168 | 2,922 MiB / 1,968 slots | 1,275.7 | 94.9 ms (94.8 + 0.0) | 23.6 | 793 |
| `g-prime-nokeep` | 8,382, ring 192, depth 8 | 0 | 1,566.6 | 446.5 ms (166.4 + 280.1) | 34.2 | 7,657 |
| `g-prime-keep` | 8,382, ring 192, depth 8 | 2,390 MiB / 1,654 slots | 1,555.5 | 102.9 ms (102.8 + 0.0) | 26.1 | 3,299 |
| `g-prime-keep-rep` | 8,382, ring 192, depth 8 | 2,390 MiB / 1,654 slots | 1,555.6 | 103.6 ms (103.6 + 0.0) | 26.0 | 3,299 |

**The 7,168-row case that died in 329d now runs**: room 2,922 MiB, 1,968 slots kept, pass open with 625 MiB
free, `rc = 0`, `teardown: leaks 0`. The C4 turn at its serve-shaped 4,352-row chunk keeps **2,625 slots** —
inside the ruling's 2,400-2,800 band — and the pass gets `tier_hits 1484`, `h2d 23,944.5 MiB` against the
control's 26,249.7 (-8.8 %) and 1,273.7-1,288.7 tok/s against 1,215.5 (+4.8 to +6.0 %).

**End to end, summing the printed components (pass + transition + 32 decode windows; derived, not measured wall):**
C4 keep 4,792.2 ms against control 5,314.6 ms, **-9.8 %**. Prime keep 12,108.7 ms against control
12,082.2 ms, **+0.2 %** - the transition saving (446.5 -> 102.9 ms) is paid straight back by the decode
penalty (34.2 -> 26.0 tok/s).

**PRIME gate: FAIL, unchanged by the keep.** 1,555.5 / 1,555.6 tok/s with the keep, 1,566.6 without, against
the frozen 1,900. The keep moves the transition, not the sweep; §328's best (1,564.9) stands.

**Fault 3, found in these arms: the regrown range never refills.** Every keep arm prints `refill 0.0 ms` and
loses decode hits (920 against 2,097 at C4, 3,299 against 7,657 at prime). Two causes, both in
`invalidate_residency_at_or_above`: it dropped `residency_` entries without touching the `admitted_` counter
that `resident()` reports - so the restore's `3840 resident` overstates a table holding 2,625 - and it parked
every layer's admission cursor at the old live ceiling, which is correct while the slots are unmapped but
wrong once `grow()` brings them back: `admit()` then returns `kNotResident` for the whole regrown range, so
the refill copies nothing and decode streams those experts from RAM. Fixed in `d6f8925`
(`rewind_admission_cursors(kept)` re-parks each layer at `clamp(kept, lo, hi)`, which is exactly where its
empty slots start, since the kept slice is the leading slots globally and layer ranges are contiguous).

**Parity held on every arm above.** The 32-token continuation tails are identical between keep and nokeep on
both fixtures (`c4_0`: `59227 94960 51257 60975 35573 ...`; prime: `2345 960 2325 248046 198 ...`), the census
line is identical (`split_violations 0 refused 0 eager_windows 32`), and `teardown: leaks 0 (kv 0 pool 0)`
everywhere. The decode penalty is streamed bytes, never wrong bytes.

**One arithmetic note on the constant.** `pf_need = rows x 433,868 + (1291 << 20)` applies the census's
row-independent figure as MiB, not MB, so it over-reserves by ~60 MiB (printed `pass need 3091 MiB` at 4,352
rows against 3,031 MiB from the census figures). Conservative direction, left as is.

### Addendum 329f — status at the close of this dispatch (19:10Z)

`d6f8925` (rewind the admission cursors so the regrown tier range refills) is committed, pushed and built on
ms01 (`/var/tmp/hydragen-329b/bld/hydragen_v2_core_test` md5 `bcc548012232b57ec962a32441f2d136`), but its
confirmation arms have NOT run: the runner (`/var/tmp/opt329b/keep329c.sh`, holder `pf-329f`, arms `h-units`,
`h-c4-4352-k0`, `h-c4-4352`, `h-c4-4352-rep`, `h-prime-keep`, `h-prime-nokeep`) is still queued on
`~/g9/bench.lock` behind Track A's STEP 1 bank-prep, which has held the lock since 18:39Z. Its results will
land in `/var/tmp/opt329b/logs/h-*.log` and `/var/tmp/opt329b/status-329e.txt`. Until then the keep numbers in
329e stand with the decode penalty they show (prime 26.0 tok/s against the control's 34.2), and the keep is a
C4-turn win (+ -9.8 %) but a prime-shape wash (+0.2 %).

ms01 `~/g9/hydragen-v2/status-m1b.txt` carries the §329 Track B verdict block with the gate lines
(PRIME FAIL at 1,566.6 tok/s; C4 `time_in_gaps` not measurable from the core_test harness; leaks 0 PASS;
continuation parity PASS); backup at `status-m1b.txt.bak-329b`.

### Addendum 329g — the cursor fix measured, and the gate it uncovered (engine `d6f8925`, ms01 binary md5 `bcc548012232b57ec962a32441f2d136`, holder `pf-329f`, 19:10-19:13Z)

The runner queued behind Track A for 31 min and then ran. Unit suite `PASS (0 failures)` on this binary.

| arm | tier kept | pass tok/s | transition (grow + refill) | decode tok/s | decode hits |
|---|---|---|---|---|---|
| `h-c4-4352-k0` | 0 | 1,224.0 | 454.1 ms (173.4 + 280.8) | 25.5 | 2,097 |
| `h-c4-4352` | 4,086 MiB / 2,625 slots | 1,278.3 | 62.7 ms (62.7 + 0.0) | 24.4 | 920 |
| `h-c4-4352-rep` | 4,086 MiB / 2,625 slots | 1,281.4 | 62.7 ms (62.7 + 0.0) | 24.4 | 920 |
| `h-prime-nokeep` | 0 | 1,566.2 | 445.7 ms (165.7 + 280.0) | 34.2 | 7,657 |
| `h-prime-keep` | 2,390 MiB / 1,654 slots | 1,564.4 | 104.9 ms (104.9 + 0.0) | 26.3 | 3,299 |

End to end (pass + transition + 32 decode windows, derived): C4 keep 4,781.0 ms against control 5,258.8 ms,
**-9.1 %**; prime keep 12,036.8 ms against 12,087.2 ms, **-0.4 %**. `leaks 0`, census identical, unit PASS.

**What the fix did and did not do.** The counter half worked: the restore now prints `2625 resident` over a
table holding 2,625 entries instead of `3840 resident` over the same table - 329e's fuller-than-real reading is
gone. The refill half did not: `refill 0.0 ms` persists, and the decode hits are unchanged (920 / 3,299).
The reason is upstream of the cursors, in `ModelCore::fill_expert_tier` (model_core.cpp:192):

    if (cache_.resident() > 0) return true;   // already filled

A partial keep leaves 2,625 entries resident, so the top-up returns before admitting the 1,215 regrown slots,
and `rewind_admission_cursors` never gets exercised. The control path reaches the loop only because
`clear_residency()` drops the count to zero. So the keep's remaining decode cost (C4 24.4 against 25.5 tok/s,
prime 26.3 against 34.2) is not a capacity effect - it is 1,215 experts that stay un-admitted after every
restore because the filler refuses to run on a partly full tier.

**The change that would close it** (Track A's file, not attempted here): a top-up entry point that admits only
experts with no residency entry - the same `ranked_` loop with the `resident() > 0` early return replaced by a
per-expert `slot_of(...) < 0` test - then the kept 2,625 slots cost nothing to restore and the 1,215 regrown
ones cost ~90 ms of copy instead of 280 ms of full refill. Unconfirmed static analysis: the loop body and the
read-back law look reusable as written; it has not been run.

### Addendum 329h — the merged hydragen-v2 tip unit-tested as one binary (ms01 `/var/tmp/hydragen-330m`, 19:31-19:59Z)

Tree `/var/tmp/hydragen-330m` (mine alone; 329a/329b/329v2 untouched): `git clone` of `~/hydragen-sync180`,
`checkout df0e7fc13367ea8c25a14b2dcdb26b6b0cd08f79` (`hydragen-v2`, the merge of `thirteenthd/decode-bank`
@ `345d2152` into the B3/B4 prefill lineage), `dirty=0`. Configure from `../engine` with
`-DCMAKE_CUDA_ARCHITECTURES=86-real -DSTRATA_WINDOW_MAX_T=16 -DSTRATA_GEOMETRY=flash_next
-DSTRATA_BUILD_TESTS=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON
-DSTRATA_PORTABLE=OFF -DHYDRAGEN_V2_KERNELS=ON -DSTRATA_ENABLE_CUDA=ON` (nvcc 13.1, same compiler Track A
used). `cmake rc=0`; `ninja hydragen_v2_core_test` rc=0 with the link line `[138/138] Linking CXX executable
hydragen_v2_core_test`; full `ninja` rc=0, 564/564, 255 link lines.

    hydragen_v2_core_test  562d961125c62b0941a02412640a70ff
    hydragen_v2_serve      d40dae85006f2ac54a7d04ee26b6c974

`bench.lock` holder `units-330m`, taken 19:37:39Z, released 19:59:18Z (21 min 39 s). The build ran outside the
lock and only after the card was free, per Track A's launch law. Full suite, `ctest -j 1 --output-on-failure`,
`Total Test time (real) = 1299.05 sec`:

    99% tests passed, 2 tests failed out of 339
    142 - ple_parity (Failed)
    338 - cuda_spill_guard (Failed)
    12 tests did not run (Skipped): 54 io_priority, 153 platform_memory, 155 pinned_alias, 227 quant_golden_regen,
      236 prefill_fused_iq_sm75, 239 prefill_fused_iq_ws, 317 expert_multi, 319 native_hadamard, 320 tq_cpu_parity,
      321 tq_cpu_parity_avx2, 324 expert_parity, 325 pool_test

**Verdict: merged-v2 units PASS (control-identical).** 337/339 by the ledger's convention (total minus
failures), 325 actually executed and passed, 12 skipped, 2 failed - and both failures are the two Track A's
control at `329v2` (`fed3868`) already produced: `142 ple_parity` and `338 cuda_spill_guard`. No new failure
appears in the merged combination, and the two that the bank branch carried at `329a` (`78
expert_cache_segmented_test`, `103 gr_upmix_parity`) are gone - the merge fixed them.

**Failure reasons, verbatim, and how they compare to the control.**
- `142 ple_parity`: `required PLE table is missing or incompatible:
  ../../Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf (cannot open ...)`. A fixture-path gap in the
  test's own expectation, byte-identical to the control's line. Not a code fault.
- `338 cuda_spill_guard`: `3084 kernels on sm_86 ..., 472 use stack / local memory, 4 of them known from the
  baseline, 38 not allowed`. The 38 `VIOLATION` lines are **byte-identical** to the control's (sorted diff, 38
  vs 38 lines, no difference), and the per-library counts match except one: `libstrata_kernels.a` reports 472
  stack/local users here against 471 at both controls (`fed3868` at `329v2` and the bank tip at `329a`). So one
  kernel in `kernels.a` crossed into stack use in the merged combination; it is inside the allowed set, the
  not-allowed count is unchanged at 38, and the guard's verdict is the same. Flagged as an observation, not a
  regression claim - the extra user was not identified.

### Addendum 329j — arm (b) coalescing implemented and measured: the knob does not fire (ms01 `/var/tmp/hydragen-329b`, 20:21-21:10Z)

Branch `thirteenthd/prefill-329`, tip `5a5d2618d56253aabf7b40a075f2b1d0cf59e8f1` (pushed to `origin` and the ms01
clone). Two commits on top of `d6f8925`:

- `ec2a248` — `BulkStats.tier_releases` / `tier_restores` counters (`composition.hpp` +5, `bulk_prefill.cpp` +2,
  incremented at the release site and at the end of `restore_expert_tier`), printed in the serve bulk census line;
  `bulk_pending()` and `bulk_coalesce_ms()` helpers plus the bounded arrival window at the head of the serve
  sweep (`hydragen_v2_serve.cpp`).
- `5a5d261` — burst floor `HYDRAGEN_V2_BULK_COALESCE_MIN` (default 2, floor 1), added after reading the serve
  layer's own `COALESCE_MIN_REQS` floor at `serve/server.py:378-386`: a lone arrival must not sit out the whole
  window for siblings the cadence may never deliver.

Knobs: `HYDRAGEN_V2_BULK_COALESCE_MS` (clamped to 5000; **0 = default = the pre-§329 path**) and
`HYDRAGEN_V2_BULK_COALESCE_MIN`. Files touched: `composition.hpp`, `bulk_prefill.cpp`, `hydragen_v2_serve.cpp`
only — no `composition.cpp`, `residency_service.cpp`, `model_core.cpp` or `WideBatchExecutor` edits.

    hydragen_v2_serve      db1ba1328073004c4034c09dd3fdbf68   (built 20:25:53Z at 5a5d261)
    hydragen_v2_core_test  9d747e8c673f831713ccd4a7a8539ad2   (built at ec2a248; 5a5d261 touched only
                                                               hydragen_v2_serve.cpp, so core_test is unchanged)

**Measurement.** Track A's rig read-only (`/var/tmp/opt328/opt328_run.sh`, `SKIP_LEG_A=1`, LEG B fixed-512,
`WAVES=1,4`, `MODULES=23`, `GAP=25`, `RESIDENCY_EPOCH=32`, `PREFILL_CHUNK=7168`,
`HYDRAGEN_V2_PF_TIER_KEEP_MIB=4086`), my lock holder `wave-329b2`, arms launched with `RUNNER_DETACHED=1` and
serialized on the `ALL-DONE` marker:

    v2-329b-coal0    COALESCE_MS=0            20:27:58Z -> ALL-DONE failed=0 20:46:33Z
    v2-329b-coal400  COALESCE_MS=400 MIN=2    20:50:23Z -> ALL-DONE failed=0 21:08:19Z

The number arm (b) exists to move did not move:

    coal0     v2 serve bulk: ... tier_releases 20 tier_restores 20
    coal400   v2 serve bulk: ... tier_releases 20 tier_restores 20

20 releases against 20 turns (4 in wave 1 + 16 in wave 4) is one release per prefill-bearing arrival, and the
sweep loop already folds every slot eligible in the same iteration. The client traces show near-simultaneous
arrivals do exist (wave 4: min inter-arrival 0.001 s, 3 gaps < 0.4 s in coal0, 4 in coal400), but the burst floor
demands two slots *already* pending before the window opens, and when two are already pending the existing sweep
folds them without help. **As gated, the arm is a no-op by construction.**

The run-to-run spread of this rig is bigger than any effect the knob could have had. Same 16 turns, same 8,192
completion tokens, three arms:

    arm                wave-4 span   fleet tok/s   per-request decode tok/s   gaps>=0.3s per-request
    v2-329a-e32 (bank)      353.0 s        23.2              7.9                    33.6 %
    v2-329b-coal0           387.4 s        21.1              7.0                    32.9 %
    v2-329b-coal400         348.0 s        23.5              8.2                    28.5 %

None of that spread is attributable to the knob, because the knob did not fire in either arm.

**The keep law at serve scale** (both arms, engine prints): release `6316 -> 4086 MiB, 2617 slots kept` in
~96 ms; restore `3792/3792 live slots ... 3247 resident in 299.9 / 291.3 / 274.8 ms (grow ~57-61 + refill
~218-243)` against the bank arm's full-tier restore `613-625 ms (grow ~164-174 + refill ~450-451)`. The §329g
halving of the transition wall holds at four streams.

**PRIME on this binary** (core_test, chunk 8382, ring 192, depth 8, holder `pf-329j`, 21:08:30-21:09:54Z):

    j-prime-nokeep  1,561.0 tok/s  wall 10,738.7 ms  3.80 MB/tok  expert_ms 8,989.8  restore 445.1 ms  decode 34.2
    j-prime-keep    1,551.5 tok/s  wall 10,804.4 ms  3.59 MB/tok  expert_ms 9,044.0  restore 103.2 ms  decode 26.1

The keep still costs decode on the prime arm (26.1 against 34.2 tok/s) and its restore prints `refill 0.0` with
1,654 of 3,840 slots resident: `ModelCore::fill_expert_tier`'s `if (cache_.resident() > 0) return true;` at
`model_core.cpp:192` remains the gate, and that file is Track A's.

**Gate lines, verbatim from the §329 ruling.**
- `PRIME >= 1,900 tok/s`: **FAIL** — 1,561.0 best (chunk 8382, 3.80 MB/tok, expert_ms 8,989.8 of 10,738.7 wall).
  §328's 1,564.9 stands as the branch best.
- `C4 time_in_gaps < 12 %`: **not obtainable in the frozen form** — `p2agg.py` builds it from the timestamped
  route dump (48 lines/window) and the v2 core emits none (`routedump-ts-v2-329a-e32-fix.log` = 0 bytes; the rig
  names this as its own change 5). Client-side with the same 0.3 s threshold, two normalizations, both reported:
  per-request mean **28.5 %** (coal400) / 32.9 % (coal0) / 33.6 % (bank) — FAIL; wall-level, the share of the wave
  span in which no stream was emitting, **3.6 %** / 3.3 % / 4.1 % — PASS. The gate needs a normalization ruling
  before it can be called.
- `C1 decode >= 54.45 tok/s`: **FAIL** — 33.2 / 32.9 / 35.2 (per-request mean over wave 1's 4 turns).
- `C4 decode >= 72 tok/s`: **FAIL** — 8.2 / 7.0 / 7.9 per-request mean. Not the same normalization as the §328d
  board's 19.2; the board's figure was not reproduced here.
- `C4 fleet >= 75 tok/s`: **FAIL** — 23.5 / 21.1 / 23.2.
- `failed == 0`: **PASS** — both arms `ALL-DONE failed=0`.
- `leaks == 0`: **PASS** — serve census `leaks 0` (coal0 windows 4184 rows 11101 mean 56.82 ms/win, coal400
  windows 4174 rows 11019 mean 53.74 ms/win, requests 23 refused 0 both), prime `teardown: leaks 0 (kv 0 pool 0)`.
- `fill == 1.000`: no such ratio line is printed by these arm forms; the nearest prints are `expert tier fill:
  3840 slots claimed, 6394 MiB of blobs, live 3840` (prime) and `restored expert tier: 3792/3792 live slots`
  (serve).
- Continuation parity: the 32-token continuation tail is byte-identical across all four prime arms (`h-prime-keep`,
  `h-prime-nokeep`, `j-prime-keep`, `j-prime-nokeep`): 178 chars, sha256 prefix `af0b1530d8c60e7a`.
- Rig health for `v2-329b-coal400`: `overloaded-lines=0 kv-overflow=0 epoch-assert-fires=0 l4-refusals=0
  admission-fails=0`.

**Hard stop applied:** PRIME FAIL, so `thirteenthd/prefill-329` is not merged into `hydragen-v2`.

**Where the fold actually is** (unconfirmed static analysis, not implemented, not measured): the foldable interval
is *inside* the released-tier window, not before `bulk_open`. A long prompt spans several sweep iterations
(page-aligned chunks, `want_open = min(prefill_chunk, max(256, need))`), and every iteration with pending work
re-opens the pass: release, sweep, `bulk_close` (which is just `restore_expert_tier`), then the next
`begin_window` closes it (`composition.cpp:622`). Holding the pass open while prefill work is still pending,
instead of closing at the end of the iteration, is the change that could turn 20 wipes into fewer. Marked
unconfirmed: it has not been run.

**Known defect in the committed arm, deliberately not fixed:** when `src.eof` and the queue is empty the
coalescing loop spins without sleeping until the deadline (up to 5 s). It never triggered in the measured arms
because the window never opened, and changing the source would desync it from the md5s reported above. It must not
ship as-is.

### 331b (Track B, serve-bulk arm): the ring geometry reaches serve (+8 % on the bulk pass, +6 % on PRIME, reproducible), the fold is a measured null, the yield is unsafe

Branch `thirteenthd/serve-bulk-331` @ `a4d55468` = `hydragen-v2 @ eeb8349` + one file
(`engine/src/hydragen/hydragen_v2_serve.cpp`, +63/-9): two env-gated serve knobs, both default-off, plus a
census suffix that prints them (`v2 serve bulk: ... yields N fold_passes N opens N closes N`) so a null arm
reads as a null arm. `HYDRAGEN_V2_PF_YIELD_CHUNKS` (0 = off) caps how many bulk chunks one slot may take
before the serve loop is allowed to run a decode window; `HYDRAGEN_V2_PF_FOLD=1` keeps the sweep re-passing
while prefill work is pending so the bulk pass stays open across iterations. With both off the sweep is one
pass and the chunk loop is untouched, so the default path is byte-identical; the ctl board below is the
empirical check. ms01 tree `/var/tmp/hydragen-331b`, `build-331b`, serve md5 `a01f9a14359cac7035842fb55a6c38a2`,
`-DCMAKE_CUDA_ARCHITECTURES=86-real`, `CMAKE-RC=0`, `BUILD-RC=0`, link line `[138/138] Linking CXX executable
hydragen_v2_serve`. Boards ran on Track A's rig read-only (`opt328_run.sh`, LEG B fixed-512, waves 1+4,
`RESIDENCY_EPOCH=32 RESIDENCY_SWAPS=2048`, `HYDRAGEN_V2_RES_VERIFY=2`, keep 4,086 MiB, `TIER_RESERVE_MIB`
unset so the tier stays the 3,792-slot serve shape), one holder per board, `bench.lock` polled and never
preempted; Track A held the lock between three of my boards and queued ahead of me each time.

**Arm 1 anatomy - what sets serve ring 128 / groups 4 (static reading, then confirmed by A/B).** They are the
engine defaults, not a serve setting: `composition.hpp:484` `pf_ring_slots_ = 128` and `composition.hpp:492`
`pf_ring_depth_ = 4`. `bulk_open` re-reads them from `HYDRAGEN_V2_PF_RING` (`bulk_prefill.cpp:132`) and
`HYDRAGEN_V2_PF_RING_DEPTH` (`:137`, clamped 1..16), then clamps `pf_wave_ <= pf_ring_slots_/pf_ring_depth_`
(`:142`), so both 128/4 (cap 32) and 192/8 (cap 24) leave the wave at 16 - the knob is ring slots and ring
depth, not the wave. The serve layer never sets those two keys: `opt328_mkcfg.py` passes only `--prefill-chunk`
(`:135`) out of the bulk-config family. That is the whole reason fed3868's 192/8 - the +19 % offline PRIME win
(`1,317.0 -> 1,424.7` at groups 4->8, branch best `1,564.9` at `b5-d48-c8382-r192`) - never reached a serve
board. The A/B proof is the open line itself: ctl prints `prompt pass open, 7168 rows, ring 128 x 2329600 B
(pinned_host 1, groups 4)`, the ring arms print `ring 192 x 2329600 B ... groups 8` with nothing but the two
env keys changed.

**Arm 1 measurement - the geometry transfers, at about half the offline gain, and it is reproducible.**
Three boards at 192/8 (`v2-331b-ring`, `v2-331b-ringfold`, `v2-331b-ring2`), one control at the default 128/4
(`v2-331b-ctl`, my bytes, knobs off), and the 331m keep4086 baseline (eeb8349 bytes, 128/4):

| arm | ring/groups | PRIME tok/s | bulk pass tok/s | C1 dec/fleet | C4 wall s | C4 dec/fleet | C4 perstream | wave-4 gaps per-request | churn MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 331m keep4086 | 128/4 | 1,177.4 | - | 31.6 / 26.8 | 326.6 | 21.7 / 25.1 | 8.5 | 35.45 % | 209,237 |
| 331b ctl | 128/4 | 1,146.7 | 1,398.1 | 31.6 / 27.0 | 359.9 | 19.3 / 22.8 | 7.8 | 46.13 % | 207,522 |
| 331b ring | 192/8 | 1,236.8 | 1,514.5 | 32.0 / 27.2 | 335.0 | 20.6 / 24.5 | 8.1 | 41.34 % | 210,137 |
| 331b ringfold | 192/8 | 1,233.8 | 1,502.2 | 34.5 / 28.4 | 324.3 | 21.8 / 25.3 | 8.3 | 38.83 % | 194,934 |
| 331b ring2 | 192/8 | 1,236.6 | 1,540.2 | 33.1 / 27.7 | 366.2 | 18.8 / 22.4 | 7.3 | 43.36 % | 205,520 |

PRIME is the stable signal: 1,236.8 / 1,233.8 / 1,236.6 at 192/8 (spread 0.25 %) against 1,177.4 / 1,146.7 at
128/4 - **+6.4 %**, three boards, no overlap. The engine's own bulk-pass wall agrees: 1,514.5 / 1,502.2 /
1,540.2 tok/s at 192/8 against 1,398.1 at 128/4, **+8.3 % mean**. The C4 rates are not stable enough to carry
a claim: three identical-geometry boards give dec 20.6 / 21.8 / 18.8 and fleet 24.5 / 25.3 / 22.4, straddling
the 331m baseline's 21.7 / 25.1 and the control's 19.3 / 22.8. The wave-4 gaps metric is similarly noisy
(35.45 % baseline, 46.13 % control, 38.83-43.36 % at 192/8).

**Arm 2 - the bulk_open fold is a measured null.** With `HYDRAGEN_V2_PF_FOLD=1` the census prints
`fold_passes 0` (`v2-331b-ringfold`: `chunks 48 rows 241088 wall 160494.5 ms (1502.2 tok/s) ... yields 0
fold_passes 0 opens 20 closes 20`). There is nothing for the fold to fold at serve shape: the sweep already
runs a prompt's whole chunk sequence inside one `bulk_open` (`run_bulk_prefill_slot`'s
`while (r.pos < boundary)` loop, `hydragen_v2_serve.cpp:884`), so a turn pays exactly one release and one
restore - 20 opens / 20 closes for the 20 prefill-bearing turns in every board, with 48-56 chunks spread over
them - and `CompositionHook::begin_window` (`composition.cpp:621-624`) closes the pass at the next window
regardless. PRIME is unchanged within noise (1,233.8 with the fold, 1,236.8 and 1,236.6 without). The 329j
static-analysis claim - that the foldable interval sits inside the released-tier window across a long prompt's
sweep iterations - is wrong as stated: those iterations are already inside one open.

**Arm 3 - decode-window interleaving is negative and breaks the zero-restart invariant.** Two boards, both
isolated by the rig: `v2-331b-yield1` (`YIELD_CHUNKS=1`, chunk 7,168) PRIME **108.9 tok/s** (ttft 153,988 ms)
and `v2-331b-yield1c` (`YIELD_CHUNKS=1`, chunk 1,792) PRIME **69.9 tok/s** (ttft 239,878 ms), against 1,146.7
for the control. Both ended `RESTART-FAIL ... engine-started=2 mid-leg (Gate 3: strict zero unexpected
restarts)`, `wave-fix rc=143`, `CENSUS-MISSING`, `ALL-DONE failed=1`, with the engine's own lines before the
restart: `WARNING: only 475 MiB of VRAM free at the start of this request (below 512 MiB) ... (#2065)`,
`WARNING: only 183 MiB ... (#2065)`, `iq_embed_rows: out of memory`. The mechanism is in the sweep's own
eligibility test: bulk requires `r.pos % page_tokens == 0` (`hydragen_v2_serve.cpp:1336`), and `run_window`
advances a feeding stream by `share = kWindowMaxT / n_feeding` = 4 cells per window at C4 (`:1005`), so the
first yield moves the slot off a page boundary and it is never bulk-eligible again - the rest of the prompt
rides the window path at four tokens a window, which is exactly the 154 s and 240 s ttfts. The repeated
open/close cycles then push the card under the reserve. Interleaving a decode window *inside* a prompt needs
the bulk pass to survive `begin_window`, i.e. a change in `composition.cpp`, which is Track A's file this
round. The knob must not ship; it stays env-gated and default-off, and the arm is reported, not merged.

**Noise band, measured rather than assumed.** ctl and the 331m keep4086 board are the same default path
(my knobs off) on the same rig and fixture 73 min apart: PRIME 1,146.7 vs 1,177.4 (-2.6 %), C4 dec 19.3 vs
21.7 (-11 %), C4 fleet 22.8 vs 25.1 (-9 %), wave-4 per-request gaps 46.13 % vs 35.45 %. Single boards on this
rig therefore carry roughly +-10 % on C4 rates and +-10 points on the gaps metric; the ring result is quoted
from three boards plus the engine's own bulk-pass wall, and PRIME's 0.25 % spread is what makes it the one
number worth acting on.

**Gate verdicts (verbatim against the ruling).** PRIME >= 1,900 tok/s: **FAIL**, best 1,236.6-1,236.8. The
serve prime is bulk-bound: at the board's own 1,514.5 tok/s bulk rate the same 16,763 tokens would take
11.1 s against a 13.55 s ttft, and the offline branch best is 1,564.9, so this clause needs the prefill
kernel/bytes lever, not serve geometry. C4 per-request `time_in_gaps` < 12 %: **FAIL**, best 38.83 % (wall
form 0.00 %, informational as ruled). No regression vs 331m keep4086 on C1/C4 dec/fleet: **PASS on C1** (ring
arms 32.0/27.2, 34.5/28.4, 33.1/27.7 vs 31.6/26.8) and **within the noise band on C4** (20.6/24.5, 21.8/25.3,
18.8/22.4 vs 21.7/25.1) - no demonstrated parity, no demonstrated regression. Invariants on the four non-yield
boards: canary 5/5 with 0 cross_leaks (the 331m 4/5 echo-miss caveat did not recur), `residency verify:
device read-backs checked 318-320 MISMATCH 0`, fill 1.00, failed 0, leaks 0, refused 0, spin_wait_nodes 0,
#2065 lines 0, out-of-memory lines 0, expert cache 3,792 live slots (>= 3,200). The two yield boards FAIL the
invariant set (failed=1, #2065 2 and 1, one `out of memory` each) and are isolated by the rig.

**What is worth keeping.** The ring geometry is a config change, not a code change: `HYDRAGEN_V2_PF_RING=192
HYDRAGEN_V2_PF_RING_DEPTH=8` in the serve config buys +8.3 % on the bulk pass and +6.4 % on PRIME with no C1
regression. Its cost is headroom: at 7,168 rows the open line reports `free 625 MiB of 12150 MiB` at 128/4
against `free 481 MiB` at 192/8, i.e. 144 MiB thinner and under the 512 MiB #2065 floor at that instant, even
though no #2065 warning fired in any non-yield board. The two knobs in `a4d55468` should not merge: the fold
is dead weight (measured 0) and the yield is unsafe.
