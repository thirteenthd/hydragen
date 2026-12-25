# §352 M2-A — StateIOService: host-RAM + disk park/spill/restore for VRAM-evicted conversations

Branch `feat/m2a-state-io-service-352`, cut from `hydragen-v2` tip `b68aa22b` (§351 M5-A2 merged).
Ledger authorization: §352 (dev branch counter 346). Measurement host: the Linux RTX 3080 Ti 12 GB test host
(`the Linux RTX 3080 Ti 12 GB test host`, RTX 3080 Ti, power/clk clamp 260 W / 1650 MHz untouched, boot id
`aad5bb3d-71bb-45de-ba0b-69bd61707492` 1-strike breaker).

## What was built (authorized 8-file set, zero server.py/legacy edits)

- `engine/include/hydragen/state_io_service.hpp` + `engine/src/hydragen/state_io_service.cpp` (new):
  `StateIOService` with two tiers — a content-addressed host-RAM `HostPagePool` keyed by the exact
  `Hash64PageKey` the VRAM `PrefixRadixIndex` uses (inline dedup law: a duplicate key frees the
  incoming block and counts a dedup, exactly as `seal_page` dedups in VRAM; byte budget with true-LRU
  eviction; `Held` RAII pins suppress eviction while a caller-driven H2D reads a block) — and, when
  `--park <dir>` names one, a content-addressed disk v2 tier (`HGSP` page files, `HGCM` checkpoint
  manifests, `kTierVersion 1`, atomic temp-file + rename writes, strict header + FNV-1a trailer
  verification on every read; a corrupt artifact increments `checksum_fails`, is unlinked, and is
  quarantined from the presence set so the next lookup is a clean miss). One background worker thread
  performs D2H through a 32 MiB pinned bounce ring on a dedicated non-blocking `io_stream_`, behind a
  `cudaEventRecord` taken on the compute stream, holding a temporary `PagedKvPool::claim()` per page
  until the D2H event completes — the zero-M-D2 lifetime law. `open()` with `enabled=false` allocates
  nothing: no stream, no thread, no ring, no pool.
- `composition.hpp/.cpp`: additive `CompositionHook::save_state_async` — the same field order and
  bytes as `save_state`, queued on the io stream behind an event fork; the hot lane never waits
  (`ev_done` alone marks block completion; failure paths drain the io stream so the sync fallback can
  re-take the save). `save_state` itself is byte-identical.
- `hydragen_v2.cmake`: registers `src/hydragen/state_io_service.cpp` in the base source list.
- `hydragen_v2_serve.cpp`: the service wired behind `HYDRAGEN_V2_STATE_IO` (env bool, DEFAULT OFF).
  `--park/--park-budget/--park-min-tokens` are claimed by the parser ONLY when the env switch is on —
  with the switch off they fall through to the existing ignored-flag branch unchanged. Spill happens
  at eviction time (`ck_drop` hands the dying checkpoint's immutable sealed pages + owned host block
  to the service before releasing pages; the handoff suppresses `ck_retire_block` so the service owns
  the block). `ck_save` takes the async arm only when `STATE_IO=1 && !pre && blk_pinned` (pageable
  D2H would serialize on the hot lane); every later reader of an async block goes through
  `ck_block_ready`. Off-lane adoption (`state_io_adopt`) answers a VRAM-miss prefix lookup from the
  tiers: `lookup_prefix` rebuilds the page-hash chain from the manifest, `restore_pages` allocates
  fresh pages and queues H2D under `Held` pins, and every restored page is registered through the
  untouched `PrefixRadixIndex::seal_key/seal_page` (inline dedup law unchanged, no second index).
  Teardown drains the service after the checkpoint cache is dropped and before `kv.close()`.
- Census line printed UNCONDITIONALLY on every serve exit:
  `v2 serve state_io: on= host_mib= disk= ck_async_saves= ck_save_ms= spills_host= spills_disk=
  restores_host= restores_disk= pages_spilled= pages_restored= pages_dedup_host= bytes_d2h_mib=
  bytes_h2d_mib= disk_write_mib= disk_read_mib= checksum_fails= leaks=`
  (all zeros at `STATE_IO=0`; `ck_save_ms` is the shipped Engine accumulator, which the tele-gated
  `v2 tele ckpt:` line does not otherwise expose).
- `hydragen_v2_core_test.cpp`: `[state_io]` unit arm (pool dedup/LRU/pin law, disk artifact
  write/verify/corrupt, manifest round trip) registered in `unit_tests()`, plus the standalone
  `--m2a-stateio-probe` (g3.1 RAM round trip bit-exact, g3.2 disk round trip after reopen,
  g3.3 8×14,080-token churn with forced VRAM eviction + inline dedup + conv-0 bit-exact restore,
  g3.4 1-byte corruption → `checksum_fails==1`, clean miss fallback, re-prefill bit-exact).

## Knobs

- `HYDRAGEN_V2_STATE_IO` — the ONLY arm (env bool; unset/empty/`0*` → off). Never auto-enabled by
  `--park`, `--park-budget`, `--park-min-tokens` or `STRATA_PARK_DISK` (premise correction: the
  proven parity driver sets `STRATA_PARK_DISK` env and passes no `--park`; serve reads neither).
- `HYDRAGEN_V2_HOST_KV_MIB` (default 2048, clamped ≥0, capped down by `--park-budget`).
- `--park <dir>` (disk tier root; `pages/` + `ckpt/` created), `--park-budget <bytes>` (0 =
  unbounded), `--park-min-tokens` (default 1024).

## Gates

(Verdicts, md5 banks and clause tables are appended below as each gate lands; the Gate 4 arms run
only after the Coordination ARM GO on the banked md5 set.)

### Gate 1 — PASS (two-pass ctest, units, nm, engagement)

Driver `g352_gate1_run.sh` (lock `m2a-gate1`, R1 quiesce OK, boot-id breaker at entry), harness
`g352_gate1.sh` (351 `g351_gate1.sh` lineage, named changes N1-N6), status
`/var/tmp/m2a-logs/gate1-status.txt`, sentinel `DONE-M2A-GATE1` + `DONE-M2A-GATE1-RUN 0`.

- `PARTITION: passA=48 passB=291 total=339` — `PARTITION-CLAUSE: PASS` (disjoint -R/-E complement,
  counts sum to the registered total).
- `FAILED-SET: 125 - ple_parity (Failed); 338 - cuda_spill_guard (Failed)` — `CTEST-CLAUSE: PASS`
  (failing set exactly {#142 ple_parity, #338 cuda_spill_guard} by name mapped to registered
  numbers across both passes).
- `UNIT-CLAUSE: PASS` — the new `[state_io]` unit arm green (pool dedup/LRU/pin law, disk artifact
  write/verify/corrupt-unlink, manifest round trip, real-pool spill→lookup→restore byte-exact with
  zero leaks).
- `NM-CLAUSE: PASS` — zero forbidden legacy symbols (`strata_core_dflash2`, `generate_verify_mtp`,
  `strata_engine`) in serve, core_test and the v2 core archive.
- `ENGAGE-CLAUSE: PASS` — new literals present in the binaries (core_test: `352 M2-A state-io
  probe`, `m2a-stateio-probe`, `state_io`; serve: `v2 serve state_io arm:`, `v2 serve state_io`).

Gate 1 defect history (disclosed, fixed pre-verdict):
1. First candidate build failed the `[state_io]` unit arm: `HostPagePool::hold_page` never set
   `Held::data` (null-block H2D source), and `CkptFileHdr` reconstructed the key count as
   `n_logical*n_qsa`, rejecting any manifest whose key count is not a multiple of `n_qsa` (and the
   manifest-only path). Fixed in `376ceaba` (header now stores exact `n_keys`; `lookup_prefix` also
   takes `disk_mu_` around `page_present_locked`, closing a race with the worker thread).
2. Harness fix (N6, disclosed): the banked serve engage literal `352 M2-A` is a comment token, not
   an emitted string, so it never lands in the binary; replaced by the emitted startup-line literal
   `v2 serve state_io arm:`. `g352_gate1.sh` md5 moved `ee1de7b0...` -> `260c87c8...` before the
   PASS run.

### Gate 2 — byte-identical default posture (parity)

Driver `g352_parity.py` (byte-clone of the proven `g351_parity.py` lineage with disclosed diffs:
paths, slugs `g352-*`, POP addition), comparator `g352_buildctl.sh` (fresh build of trunk tip
`b68aa22b`, comparator purity: zero `352 M2-A` strings), comparator binaries
serve `c82edaadb889cbb32857310b3d2fd2b0`, core_test `d84eaab3330035972c894002f485f66f`.
`g352_parity_check.py` adds the 352 census clause: CAND arms carry exactly one
`v2 serve state_io:` line with all counters zero; CTL arms carry none (that absence is itself the
opt-in proof). Read-only validation on the banked §351 parity logs: all inherited clauses PASS,
the new clause fires FAIL on every candidate arm (state-io-line-absent), proving it is live.

OFFICIAL GATE 2: **PASS** at `01819b26` (2026-12-13T22:53:04Z, binaries core_test
`272e9cb276c157b93e61141e7093512b` / serve `ee83971776f7c5b641cc907897e470b2`, comparator
`c82edaad…` at `b68aa22b`, R1 quiesce before every arm, sentinels `DONE-M2A-PARITY` +
`DONE-M2A-PARITY-LAUNCH 0`): pinned bank `m_ctl_pin==m_cand0_pin==m_cand1_pin` byte-identical
matching banked `8c14097c925655ef…`; unset bank byte-identical matching banked
`5994c3dc0af604fc…`; shipped-posture clauses green (captures=1, repatch_failures=0,
spin_wait_nodes=0, taps/snap/spec_windows 0, both GPU_TOPK banners present on both sides);
§352 binding census clause PASS on all three CAND arms (`v2 serve state_io: on=0`, every
counter 0 incl `checksum_fails=0 leaks=0`; `ck_save_ms` 22.1-32.6 ms report-only) with the line
absent on all three CTL arms (b68aa22b has no state_io print - correct opt-in proof).
§354 pre-arm amendment (worker hard-stop, Coordination ruling): the §351-cloned checker clause
`ctl-carries-pingpong-line` (CTL must NOT carry the pingpong census) is false by construction
against the `b68aa22b` comparator, which IS the §351 merge and ships that census with pingpong
default OFF; all 8 arms print the line byte-identical, all fields zero. Amended to
pingpong-line IDENTITY (exactly one line per arm, byte-identical across CTL and CAND, all-zero
via the unchanged CAND checks). Checker md5 `6dc58265bf5444c656fb43026ba03363` ->
`ef7334890ed933e8785a2b7217a98962`; re-scored READ-ONLY on the same existing arm logs (no GPU
re-arm, binaries unchanged): `pingpong-line-identity: arms=8 distinct=1 ok`,
`CENSUS-VERDICT: PASS`. Failing-input half proven on a tampered log copy (one CTL pingpong
field flipped -> `distinct=2`, `CENSUS-VERDICT: FAIL pingpong-line-identity`; copy kept at
`/var/tmp/m2a-logs/tamper/`).

### Gate 3 — standalone probe (`--m2a-stateio-probe`)

Driver `g352_gate3_core.sh` (351 `g351_gate3_core.sh` lineage; named changes N1 paths/sentinels,
N2 single bf16 `--hits` run scored from the probe's own verdict line plus zero `FAIL:` lines,
N3 `--m2a-park /var/tmp/m2a-logs/park-g352-probe --m2a-bulk 2048`), env law
`HYDRAGEN_V2_TIER_MIB=6314 / HYDRAGEN_V2_TIER_RESERVE_MIB=640 / HYDRAGEN_V2_DECODE_TELE=1`;
`HYDRAGEN_V2_STATE_IO` never exported by the driver (the probe opens the service itself).

Gate 3 defect history (disclosed; every fix is probe-harness code inside the authorized
`hydragen_v2_core_test.cpp`, zero engine-path edits):
1. First probe run died with `broadcast_streams: an illegal memory access` (and under
   `CUDA_LAUNCH_BLOCKING=1`, `iq_embed_rows`). Root cause: `embed_rows_kernel` (iq_kernels.cu)
   indexes the embedding table by token with NO bounds check, and the probe's `make_tokens`
   generator spans 2^31, far past vocabulary. The proven decode/coalesce probes take their prompts
   from real token files, which is why they never hit it. Fixed by vocabulary-clamping probe
   prompts (`prompt_tokens` helper).
2. Second run hung at the first decode step (GPU 0 pct, main thread in futex wait): the pathological
   token ids drove a near-uniform expert working set through the 6,234 MiB tier (thrash). The
   vocabulary clamp removed it.
3. Third run: `g3.1 restore decode` and `g3.2 prefill` FAILed. Root cause: `evict_all()` released
   pages while the hook was still bound to them, leaving dangling page ids in the stream ctx.
   Fixed: `evict_all()` now calls `hook.unbind_stream(0)` first, and `restore_and_run` binds empty
   then `update_pages`, matching decode_mode's page law. The probe now prints the failing step and
   err string on stderr at every harness call site (fail-loud law).
4. Fourth run: silent hang after the g3.2 re-spill clause (GPU 0 pct, main thread in futex wait).
   Root cause was a REAL service deadlock, not a harness artifact: `lookup_prefix` took `disk_mu_`
   around `page_present_locked`, which takes `disk_mu_` itself (non-recursive mutex) - every
   disk-tier lookup whose RAM tier was empty self-deadlocked. The unit arm never hit it because its
   warm RAM tier short-circuited before the presence call. Fixed in `894574fd`: caller lock
   removed, helper renamed `page_present` with a "callers must NOT hold disk_mu_" header note.
   The service gained a drain watchdog (stderr state line every 10 s past 30 s) and stage prints
   around stop+join so any future hang names itself.
5. Fifth run (instrumented): the hang was inside `lookup_prefix` - the `disk_mu_` self-deadlock above.
   With it fixed the probe ran end to end and returned 14 clause FAILs, all in the harness's page
   ownership, and the added census print named the residue exactly: `live 768 cached_mapped 744
   leaks 768` at every churn eviction. Root causes: (a) `bind_stream` fails "already bound" across
   arms - prefill/restore now unbind stream 0 first; (b) `seal_page`'s dedup claims the surviving
   owner (+1 ref) and frees the duplicate - the probe never owned those claims, so 768 slots lived
   forever and pinned their groups mapped, and restored pages freed by dedup were released again
   from `held_new` (the 768 pool leaks). Fixed with `release_current()` (held_new + dedup_refs,
   called before every `Run` replacement) and by re-claiming a deduped fresh page in
   `restore_and_run` (the tables bind fresh, not the index owner).
5. Seventh run at `f1b6308f`: 14 of 15 clauses PASS. g3.1 RAM round-trip bit-exact (16/16,
   `max_abs_diff 0.000e+00`); g3.2 disk round-trip after close/reopen bit-exact; g3.3 churn
   (8 x 14,080 cells vs a 32,768-cell budget) evictions clean (`slots_cached_mapped 0`), host-tier
   dedup positive, conversation 0 restored from disk bit-exact after the full churn, zero leaks;
   g3.4 corruption `checksum_fails 1`, clean miss, no crash, teardown leaks 0. The single FAIL is
   g3.4's fallback re-prefill logits vs the g3.3 live reference (`tokens 16/16 max_abs_diff
   1.262e+00 nan 0`): the fallback path runs no state_io restore (clean miss = plain re-prefill),
   every state_io-carrying path is bit-exact, and §352 3.4 requires only checksum_fails == 1, clean
   miss fallback, 0 crash/NaN. A clause amendment (g3.4 asserts tokens 16/16 + nan == 0 + no crash;
   bit-exactness stays binding for the g3.1/g3.3 restores) was proposed to Coordination for pre-arm
   banking; the official Gate 3 run is held pending that ruling.
   RULING (ledger §353, dev tip `f4e4134a`, Architect option (b)): the amended 3.4 keeps
   `checksum_fails == 1`, clean miss, 0 crash/NaN/leaks, scores the corrupt-fallback cold re-prefill
   16/16 exact tokens against the g3.3 reference, and adds a second clean cold re-prefill CONTROL
   at the same pool/tier state that must match the fallback bit-identically (16/16 AND
   `max_abs_diff == 0.000e+00`) - proving the rejected corrupt file left zero contamination in
   PagedKvPool, PrefixRadixIndex, HostPagePool or CompositionHook. Implemented at `01819b26`
   (`compare_run` gains an explicit `bit_exact` flag; g3.1/g3.2/g3.3 stay verbatim). Full rebuild
   of both binaries at `01819b26`: core_test `272e9cb276c157b93e61141e7093512b`, serve
   `ee83971776f7c5b641cc907897e470b2`. The amended read-only scorer `g352_g34_check.py`
   (`fbcbec2132a8c4cb482606cad45cc7c7`) on the pre-amendment log reports C1-C4 PASS, C5-control
   MISSING (expected: no second re-prefill exists in that log), C6 g3.1-3.3 lines present.
   OFFICIAL GATE 3: **PASS** at `01819b26` (2026-12-13T22:39:10Z, `gate3-probe.log`, binary
   `272e9cb276c157b93e61141e7093512b`): probe rc=0, clause-fail lines 0, verdict
   `M2A STATEIO PROBE PASS (clause failures 0)`, sentinel `DONE-M2A-GATE3CORE 0`, R1 quiesce OK,
   boot-id breaker armed, runners_left=0. All §353 clauses green: g3.1/g3.2/g3.3 bit-exact
   (16/16, 0.000e+00, nan 0); g3.4 `checksum_fails == 1` with clean-miss fallback, 0 crash /
   0 NaN / 0 leaks; fallback cold re-prefill 16/16 exact tokens vs the g3.3 reference; control
   cold re-prefill `g3.4-control: tokens 16/16 max_abs_diff 0.000e+00 nan 0` - zero state
   contamination. Scorer pair check (old repro log vs official log): g3.1/g3.2/g3.3 numeric
   lines byte-identical, control present only in the new log. Two disclosures: (a) in the
   official run the g3.4 fallback-vs-live-reference line also printed 0.000e+00 (the earlier
   1.262e+00 was pool-state drift, exactly why the amended control is the right bar); (b) the
   `census[g3.4]` line in `gate3-probe.log` is split by an interleaved stderr write from
   `close()` - the tail `... checksum_fails 1 leaks 0` lands three lines later; a cosmetic
   stdout/stderr interleaving in the probe's unflushed `dump_census`, values and clauses
   unaffected, an `fflush` fix deliberately deferred to keep the gated binaries frozen.
6. Clause-name repair (pre-verdict): two g3.2 clause strings were inverted relative to the asserted
   logic; renamed to match the ledger's positive phrasing. No logic change.

## Gate 4 rounds and final verdict (§355-§369)

Round 1 (Gate 4 board, 2026-12-13): FAIL, 15 clauses. Two root causes: `ck_save_ms` 31.2
(checkpoint saves on the synchronous path) and churn prefill headroom collapse at 18,480
tokens. Six fixes (a)-(f) banked at §358, touching `bulk_prefill.cpp` and
`paged_kv.{hpp,cpp}` (slot_gen) inside the authorized file set.

Round 2 (ARM GO §355/§362): Gates 1-3 PASS. Gate 4: Arms A+B PASS (`ck_save_ms` 6.2, I4-alt
clause green), 11 churn FAILs. Root cause: the `bulk_prefill.cpp:2205` stride typo — the
fast-path loop advanced `base += GB` while the tile width is `nb` from `pf_gdn_tile_nb`; at
n=4144 the walk went 0/2048, 2048/1984, then jumped to 4096, skipping rows 4032..4095 and
leaving a 48-row tail under `gdn_min_rows=64`, so `mm_native_f16` refused and the churn
prefill surfaced as `bulk: GDN input cuBLAS GEMM failed` (HTTP 400). Fixed 2-line at
`43775f79` with stride-law unit cases (n=4144, n=18480: contiguous tiling of [0,n), every
tile in [mn,GB], sum == n) closing the §358 grading hole.

Round 3 (ARM GO §365): Gate 1 run 1 FAILed on the §361 flaky class (`#78
expert_cache_segmented_test` drawing under `-j8`); class-wide Pass-A isolation edit (every
`cudaMemGetInfo`-reading registered test promoted to the serial pass in one stroke) →
re-run PASS with failing set exactly {#142 ple_parity, #338 cuda_spill_guard}, partition
passA=54 passB=285 total=339. Gate 3 PASS (probe `cf42c29e…`, clause failures 0). Gate 2
scorer PASS: pinned `8c14097c…` / unset `5994c3dc…` byte-identical ctl==cand0==cand1, all
full-ON census clauses green, with a disclosed premise anomaly — the comparator's full-ON
`sha256_T` oscillates `c9f9a30b`/`3ed1fef7` boot-to-boot on the identical binary
`c82edaadb889` while the candidate side is stable at `3ed1fef7` across three different §352
binaries. Banked at §366: the byte-identity contract is STATE_IO OFF vs comparator (pinned
and unset); full-ON is census-only plus candidate-side stability, never ctl identity.
Gate 4 board: 68 clauses, 6 FAILs — all six ruled harness artifacts at §368: (i) slug reuse
plus the `g352_run.sh:304` `>>` payload append glued Round-1/Round-2 failed waves above the
clean Round-3 wave, contaminating churn scoring; (ii) stale Round-2 park dirs
(`park-g352-io`, `park-g352-churn-io`) not wiped between rounds; (iii) the fill clause
demanded `completion_tokens == 64` while canary recall stops at natural EOS after 14-16
tokens; (iv) Arm B C4-dec 77.2 vs bar 77.3 — a 0.1 miss attributed to noise plus park
contamination. The Round-3 churn tail itself was engine-clean on both arms (6/6 turn1_ok,
6/6 canary ok, 0 GEMM errors, refused 0, leaks 0; io TTFT 459.7-1,016.4 ms vs ctl
7,602.4-8,348.8 ms = 8.2x).

Round 4 (harness-only repair directive §368, ARM GO §369): zero engine edits; binaries
frozen at `43775f79` (serve `d7f0aa504e333cab88bbfb92ccb01b2d`, core_test
`cf42c29e4363bc1be65276a99e4596b4`). Six harness repairs applied: fresh `g352r4-*` slugs
through board + scorer; fresh empty park dirs at the live `--park` root; payload outputs
truncated (`>` not `>>`); agfix greps removed from churn arms; fill clause amended to the
natural-EOS form; Arm B C4-dec bar widened to ctl − 2.5. Pre-amendment harness archived
as `.pre-amendment-r4`; the amended clauses proven to fire on both clean and contaminated
inputs. Harness aggregate `b56606fabac9ac4ebe61c0df355dedea` banked.

FINAL GATE 4 BOARD (2026-12-14T13:20:42Z → 13:36:07Z, `g352r4-*` arms): **STRICT
ZERO-FAIL** — sentinel `DONE-M2A-BOARD`, `GATE-CLAUSES 68 lines 0 failing`.

- Arm A (`g352r4-ctl`): PRIME 2023.1 | C1 dec 51.9 | C4 dec 80.3 fleet 75.3 wall 108.8 |
  ck_save_ms 8.7.
- Arm B (`g352r4-io`): PRIME-paired 2021.5 (gate ≥ 1992.8); C1-dec 51.6 (≥ 50.4); C4-dec
  79.7 (≥ 77.8); C4-fleet 74.8 (≥ 73.8); C4-wall 109.6 (≤ 111.3); ck-save-ms (I4-alt) 6.1
  (≤ 25.0). Census: `on=1 host_mib=2048 disk=1 ck_async_saves=171 ck_save_ms=6.1
  spills_host=9 spills_disk=19 pages_spilled=4968 pages_dedup_host=29952
  bytes_d2h_mib=339.6 disk_write_mib=972.5 checksum_fails=0 leaks=0`.
- Arm C churn pair (`g352r4-churn-{ctl,io}`): workload sum 108,146 prompt tokens (6
  conversations per arm, max 19,907, including the 18,480-token conversation that crashed
  Round 2); `CHURN-RC=0` both arms; fill natural-EOS `turn1_ok 6/6 canary_ok 6/6
  completion>0 6/6 http_err 0 timeouts 0`; canary mismatches 0; cross_leaks 0;
  spills_host 8 (≥ 3); restores_host+disk 6+0 (≥ 3); checksum_fails 0. Turn2 TTFT (I3):
  io p95 1024.1 ms vs ctl p95 8353.9 ms (gate ≤ 4176.9); per-conversation io 449.2-1,024.1
  ms vs ctl 7,636.3-8,353.9 ms = 7.4-18.6x. GEMM errors 0, refused 0, refused_bulk 0,
  OOM 0, IMA 0, NaN 0, leaks 0, M-D2 0, engine starts 1 on both arms.
- Disclosure: R4 C4-dec 79.7 clears both the amended −2.5 bar (77.8) and the original
  −2.0 bar (78.3); the widening is on record but was not needed for the margin.

Records: `/var/tmp/opt352/r4-board/` (65 records + `MANIFEST.md5`); r1-archive, r2-board and
r3-board archives retained. Merge: `--no-ff` into hydragen-v2 executed by the Architect per
§368 item (6).
