# 348 M3-2 — interactive-SLA / VRAM-floor admission, C1..C8 scaling, 18K–131K needle battery

Branch `feat/m3-sla-scaling-needle-348` (cut at 76a2d5ac, hydragen-v2 tip).
Engine commit under test: see md5 table below. Board slugs `g348-*`; scratch
`/var/tmp/hydragen-m3b`, `/var/tmp/m3b-logs`, `/var/tmp/opt348`. No 24 GB leg (owner exclusion).

## What shipped (authorized set, 5 files)

1. `engine/include/hydragen/composition.hpp` — `kGraphMaxT` 4 -> 8. T=5..8 capture lazily on
   first window of that size; T=1..4 byte-identical (the constant only widens the capture
   ceiling; composition.cpp:1250/:1551 already scale off it).
2. `engine/src/hydragen/hydragen_v2_serve.cpp` — opt-in admission, default 0 = inert:
   - decode-window EWMA (alpha 0.25 over `ms_window`; reset when `active_non_hold == 0`);
   - `HYDRAGEN_V2_SLA_MAX_MS`: refuse-before-init with
     `ERR OVERLOADED interactive sla (ewma=%.1fms > max=%.1fms active=%d)`;
   - `HYDRAGEN_V2_ADMIT_MIN_TIER_MIB`: refuse-before-init with
     `ERR OVERLOADED vram floor (tier=%lldMiB min=%lldMiB need=%lldMiB)`, need = incoming KV
     minus already-minted pool chunks (`E.pool.stats()` free_chunks x chunk_bytes) plus the
     state block via `E.states.block_bytes()`;
   - solo requests (`active_non_hold == 0`) are never refused; BCO follower adoption is not
     gated; new census line `v2 serve admit: refused_sla %lld refused_vram %lld dec_ewma_ms %.2f`
     (existing census format untouched).
3. `engine/serve/server.py` — `EngineOverloaded(RuntimeError)` beside `QueueWaitExpired`; raised
   at both engine-error sites when the message starts with `OVERLOADED`; handled in
   `Service.generate` WITHOUT engine restart; HTTP (both non-streaming and streaming paths)
   answers 503 + `Retry-After: 1` + `{"error":{"type":"overloaded","code":"overloaded",...}}`
   (OpenAI Responses shape on /v1/responses). `--max-queue` 429 `admission_full` unchanged.
4. `engine/src/hydragen/hydragen_v2_core_test.cpp` — `[m3_admit_graph8]`: T=5..8 capture/replay
   bit-exact vs DEC_GRAPH=0 (0 repatch_failures, 0 spin_wait_nodes) + the admission predicate
   unit (solo never refused, SLA trip, VRAM-floor trip, unset inert).
5. this report.

## Gate 1 — unit/ctest/probe

PASS (chain r3, verdict 2026-12-12T00:51:28Z, gate1-status.txt):
- CTEST-CLAUSE PASS — failing set exactly {#142, #338} (the two banked pre-existing failures).
- UNIT-CLAUSE PASS — vram_pool release_free, dflash2_drafter, specpilot_alloc, v2_gpu_topk,
  coalesce_plan, `m3_admit_graph8 admit` patterns, `== unit: PASS (0 failures) ==`.
- NM-CLAUSE PASS, PY-COMPILE PASS, 503TEST-CLAUSE PASS (ERR OVERLOADED -> 503 + Retry-After +
  code overloaded via serve/server.py; 429 admission_full untouched; 5 tests OK, zero restarts).
- GRAPH8-CLAUSE PASS — probe at HYDRAGEN_V2_TIER_MIB=5800 (probe-only, see disclosures): all four
  sub-runs n=5..8 complete; census `captures 4 replays 104448 repatches 192 repatch_failures 0
  spin_wait_nodes 0`; 26/26 token lines byte-identical DEC_GRAPH=1 vs DEC_GRAPH=0 (bit-exact
  T=5..8 decode graph). rc=0 both arms after the teardown fix.

## Gate 2 — default-unset parity vs 76a2d5ac

ctl build at 76a2d5ac: CTL-BUILD-OK 00:58:24Z, serve md5 42a0be698d626863a77edafaa58f0c57,
core_test md5 b02606dab2ce676814ad8f64036e4637 (/var/tmp/hydragen-m3bctl/build-m3bctl).
PASS (chain2, VERDICT PASS rc=0 at 2026-12-12T02:30:29Z, parity-m3b2.out; driver = byte-clone
m3b_parity2.py, see disclosures). Candidate serve md5 89e4e08f68a7f57a5a65f6ec54423410:
- pinned family (prior 0.8, C2 keys 0): ctl == cand0 == cand1 = 8c14097c925655ef... n_T=128 nan=0,
  matches banked 8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d: PASS.
- unset family (C2 keys 0): ctl == cand0 == cand1 = 5994c3dc0af604fc... n_T=128 nan=0, matches
  banked 5994c3dc0af604fc: PASS.
- shipped posture (env fully unset): ctl == cand sha256_T = c9f9a30bb8b8a3aa, n_T=128 nan=0;
  graph census captures<=4 repatch_failures 0 spin_wait_nodes 0; spec/spec_graph/specpilot/draft
  all off-zero; GPU_TOPK banner on both sides; boot lines identical.
- coalesce census zero (bco_cmds 0 coalesce_passes 0) on all 8 arms.
- §348 admit census on every candidate arm (logs/<tag>.err): `v2 serve admit: refused_sla 0
  refused_vram 0 dec_ewma_ms 0.00` - armed but inert on the shipped default path.

## Gate 3 — needle battery (g348r2-needle)

PENDING (needles-g348r2-needle.json: 12/12 recall, 128k leg prompt_tokens >= 120000, zero
OOM/IMA/CUDA/restarts/leaks/NaN).

## Gate 4A — C1..C8 scaling (g348r2-scale)

PENDING (curve table).

## Gate 4B — overload proof (g348r2-ovl-calib / -sla / -vram / -q429)

PENDING (flood tables).

## Gate 4C — C4 non-regression (g348r2-coal, Arm A = frozen g347r5-ctl)

PENDING (coal board).

## Disclosures

- Probe fix (fd389804): `m3_admit_probe_mode` indexed the per-sub-run `runs[]` vector with the
  globally-distinct stream id (base + s); sub-run 2 read out of bounds -> SIGSEGV in both
  graph8 probe arms (first gate1 run, GRAPH8-CLAUSE FAIL rc=139). Index by (id - base).
  core_test probe only; no shipped-path change.
- Probe teardown leak (8a54f72a): the second gate1 run (23:42Z) completed all four sub-runs at
  the 5800 tier (captures 4, replays 104448, repatch_failures 0, spin_wait_nodes 0; token lines
  26/26 byte-identical graph vs DEC_GRAPH=0 - the T=5..8 bit-exactness evidence) but both arms
  failed one CHECK: `teardown clean: kv 504 states 0 pool 0` - the sub-run end released only
  the unsealed `held_new` pages, never the sealed radix pages. Fixed by handing each
  (key, page) back through `radix.release` at sub-run end. Probe-only.
- Probe telemetry (b6436bfb): the probe prints card-free at tier fill and at each sub-run bind
  (the bind-fail line carries free MiB and bound count).
- Probe tier 5800 (gate1 harness, disclosed): the 8-bind shape costs ~1517 MiB after the tier
  (8 x (63.2 MiB bf16 state block + 126.4 MiB GDN fp32 scratch)); at HYDRAGEN_V2_TIER_MIB=6394
  the card holds 1547 MiB free post-fill and bind 8 of 8 fails 65 MiB short (g8-smoke2 lines:
  `m3a card after tier fill: 1547 MiB free` ... `bind fail ... (card free 65 MiB, bound 7 of 8)`).
  The probe has no tier guard (the shipped wave/PF_BORROW guard is serve-side), so the probe
  arms run at 5800 MiB. Serve arms stay at 6394 exactly as banked.
- Parity driver (disclosed, per coordination msg_25eec58ae67d): my hand-authored m3b_parity.py is
  retired - it merged serve stderr into stdout and SIGTERM-killed the process group instead of
  QUIT+wait, so census lines never printed, and its tok_lines check demanded 4 where the banked
  family has 128 (18-defect FAIL at 01:09:14Z). The driver now used is m3b_parity2.py, a
  BYTE-CLONE of the proven board7 driver /var/tmp/m3a-logs/m3a_parity.py (source md5
  66477514a817fe7e5df614d3173d3a8d -> clone md5 44b4c6f5373fb70ba21d2e009569cf72): the diff is
  header comment + CTL/CAND/OUT/HOLDER paths + parity-m3b.json + M3B sentinel names only. The
  §348 admit census (v2 serve admit: refused_sla 0 refused_vram 0) is verified from
  logs/<tag>.err after the run, not by editing the driver.
- chain1d parity resume (harness, disclosed): gate1 PASSed 00:51:28Z and CTL-BUILD-OK landed
  00:58:24Z at the same binaries; only the parity harness changed after, so the resume re-runs
  parity only (m3b_chain1d.sh) instead of re-spending ~35 min of GPU on gate1 + ctl build. The
  DONE sentinel still lands in the watched m3b-chain1-status.txt.
- gate1 ctl-arm GPU-release wait (harness, disclosed): the standalone smoke showed the DEC_GRAPH=0
  arm bind-failing at 3 of 5 because it started while the dead graph arm's 5.9 GB was still being
  reclaimed (589 MiB free post-tier-fill vs 2107 for the graph arm). gate1 now waits for
  nvidia-smi used < 500 MiB (up to 120 s) before the ctl arm.
- Harness clones (ms01, not repo): m3b_gate1.sh, m3b_build2.sh, m3b_parity2.py, m3b_chain1d.sh,
  m3b_chain2.sh, m3b_board1.sh, m3b_board2.sh, m3b_run.sh, m3b_mkcfg.py, table-m3b.py,
  m3b_clauses.py, m3b_flood.py,
  m3b_payload_{needle,flood}.sh — each carries its named-change header; the 347 artifacts
  (/var/tmp/hydragen-m3a, /var/tmp/m3a-logs, /var/tmp/opt347*) were read-only.
- m3b_flood.py (scratch tool, not in the authorized 5): closed-loop NON-streaming poster so an
  engine refusal lands as a real HTTP 503 + Retry-After (the rig bench always streams, and the
  wrapper sends SSE headers before the first token, so a streaming refusal cannot show the
  header shape).

## Gate 3/4 board-1 round 1 (g348r2-needle/coal/scale) FAIL 02:50:13Z — forensics and fixes

Board-1 round 1 FAILed with 27 binding clauses. All three arms ran 360 s and none ran its
intended load; three harness defects, no engine regression found:

1. Cross-arm env leak (harness defect, fixed): the needle arm exports SKIP_BENCH=1 and PAYLOAD=
   needle via eval (B4) and board1 never cleared them, so the coal and scale arms ALSO ran the
   needle payload instead of the agentic bench — PRIME/wave/canary/coalesce clauses all None, and
   each picked 2 INTEGRITY engine errors from the leaked 128k legs. Fix (B7): arm() now unsets
   SKIP_BENCH PAYLOAD FLOOD_C FLOOD_ROUNDS SERVER_EXTRA PARALLEL_ARM BATCH_ARM before the eval.
2. Needle 128k legs refused with HTTP 503: the boot ERR channel shows the engine's own
   `ERR OVERLOADED the pool refused a KV page` (hydragen_v2_serve.cpp:1765, after drop-all-ckpt
   + retry) at 93,184 and 121,856 read-tokens on the 123,083-token legs. This refusal predates
   §348 (message introduced 3a5dd445, M1b era; 76a2d5ac's server.py already maps OVERLOADED),
   so it is NOT a §348 admission-gate effect — the arm ran with both admission knobs unset. It
   is a KV-pool capacity squeeze first measured by this battery: the posture pins
   --prefix-cache-tokens 65536 (1,024 pages at the 64-token default) while a 123k-token leg
   needs ~1,923 pages against the ~2,368 pages implied by the boot args (context 131,072 +
   --kv-resident 20,480). Fix attempt 1 (posture, needle arm only, disclosed):
   PREFIX_CACHE_TOKENS=0 via the mkcfg rig knob (m3b_mkcfg.py:157) — the battery legs are
   disjoint single-turn conversations, the prefix pin buys nothing here. First attempt used
   SERVER_EXTRA, which reaches the wrapper (argparse rejected it); the mkcfg knob is the
   supported path. That alone did NOT clear it: the g348r3-needle arm with 0 pinned prefix
   tokens still refused the 128k legs at the same place, so the binding constraint is the
   shared VramPool envelope — geometry free_mib=1511 beside the 6314 MiB expert tier, and the
   123k-token leg (~2.9 GiB of int8 KV at the observed ~24 KB/token all-layer rate) outruns the
   ~1.5 GiB plus tier borrow (refusal measured at ~93k tokens ~ 2.3 GiB). Fix 2 (mkcfg named
   change M7, needle arm only, disclosed): TIER_MIB env knob, needle arm runs TIER_MIB=4300 —
   ~2.0 GiB more KV headroom; the battery scores recall and prompt_tokens, not expert-cache
   throughput, and the coal/scale arms keep the banked 6394 tier for the 4C/4A comparisons.
3. Census race (harness, fixed R7): stop_all pkills the wrapper then SIGKILLs the engine; the
   needle arm lost its shutdown census line to the race (coal/scale logs have it, needle's does
   not). m3b_run.sh now sleeps 10 s between the two.

Re-run uses fresh slugs g348r4-needle / g348r4-coal / g348r4-scale (g348r2-* and g348r3-*
consumed), launched 03:11:14Z. Gate 1 (00:51:28Z) and Gate 2 (02:30:29Z) stand; binaries unchanged
(serve 89e4e08f68a7f57a5a65f6ec54423410, core_test b314ee8a5ddd01185f83762659cfa91c).

## Gate 3/4 board-1 round 2 (g348r4-*) verdict 03:35:47Z — HARD STOP, 3 binding FAIL

CLAUSES: 3 binding FAIL, 74 PASS. Verbatim FAIL lines:

    FAIL    [g348r4-coal] PRIME >= 2000                                    1987.4
    FAIL    [g348r4-scale] canary 5/5                                      18/21
    FAIL    [g348r4-scale] INTEGRITY 0 engine errors (log + boot ERR channel) 56

Gate 3 (g348r4-needle) PASS in full: 12/12 recall, 0 request errors, no context-skip line,
per-length prompt_tokens 18k:16,591 32k:31,664 64k:65,099 128k:123,083 (128k legs >= 120000 bar),
NEEDLE-RC=0, zero IMA/CUDA/refusals, census leaks 0. Posture delta vs banked: PREFIX_CACHE_TOKENS=0
+ TIER_MIB=4300 (geometry free_mib 3589, expert_slots 2544) — disclosed above.

Gate 4C (g348r4-coal, batch 4, waves 1,4, COALESCE=4, admission unset): every bar PASSes except
PRIME — C1 dec 52.1 (== frozen g347r5-ctl 52.1), C4 wall 113.5 (<= 116.0), fleet 72.1 (>= 70.5),
dec 76.8 (>= 72.0), fills 1.00, errs 0/0, canary 5/5, cross_leaks 0, verify_mismatch 0 (243
checked), live_slots_min 3284 (>= 3200), coalesce_passes 3 (bco 9 segs 9 rows 14784), refused 0
(census + admit), admit banner absent, graph repatch_failures 0 spin 0, INTEGRITY all zero.
PRIME 1987.4 vs bar 2000 is a single boot-probe reading (prompt 16763, ttft 8434 ms); the scale
arm booted five minutes later on the same rig and read PRIME 2013.4 (ttft 8326 ms) — a 1.3%
boot-probe noise band straddling the bar. Proposed (awaiting ruling): one coal re-spend,
g348r5-coal, to settle it.

Gate 4A (g348r4-scale, batch 8, waves 1,2,4,6,8, COALESCE=4, admission unset):
kGraphMaxT 8 engaged and clean — graph captures 6, active_keys 6 (T>=5 captured), replays 468,336,
repatches 3,936, eager_fallbacks 0, repatch_failures 0, spin 0. Wave curve (wall/fleet/dec/fill):
C1 46.0/44.5/52.1/1.00, C2 69.2/59.2/65.5/1.00, C4 115.3/71.1/75.5/1.00, C6 198.2/59.4/38.9/0.96,
C8 94.4/54.2/26.8/0.67 (comp 5123 of 16384, reuse 39.7%); every wave errs=0. The two binding
FAILs localize to one defect class: 10 boot-channel lines `co_chunk: slot N take X from pos Y
crosses boundary Z` (e.g. slot 1 take 5120 from pos 16384 crosses boundary 16832 — a 448-token
remainder given an 80-page take), all inside the C8 window (t_end 1797046195158 = 03:30:15Z),
plus 36 main-log `finish error` wave-tele lines (produced 0, conc_max 0 — the wrapper retried, so
bench errs stayed 0), canary 18/21, census refused 13. The coalesce census is
bco_cmds 39 bco_adopted_full 0 coprefill_dedup_tokens 0 coalesce_passes 16 coalesce_segs 38
coalesce_rows 100928 — the trips are on the PLAIN coalesce path (zero adoption, zero dedup), at
batch 8, which §347 never measured (347 validated batch 4 waves 1,4 plus coldwave/draft50 boots).

Classification for the ruling: the §348 diff does not touch run_coalesce_wave/co_chunk (the
admission knobs were unset on this arm; kGraphMaxT is the decode-graph capture ceiling; the
server.py change is the 503 map). The guard and planner are byte-identical to ctl 76a2d5ac
(fd44802e + baa3c378 lineage). Proposed (awaiting ruling): one ctl scale arm g348r5-ctlscale
(76a2d5ac binary, same posture) to settle regression-vs-pre-existing at batch 8.

4B calibration inputs banked from this arm: tier dip floor 3856 MiB over 53 shrink / 19 grow
lines (boot tier 6394); wave-8 live tier 4723 -> 6142 MiB (2944 -> 3708/3792 live slots);
live_slots min 2506 over 115 tier-state lines; admit line refused_sla 0 refused_vram 0
dec_ewma_ms 0.00 (knobs unset). Gate 4B (board2, ovl arms) NOT started — hard stop per contract.

Harness notes this round: two m3b_run.sh processes orphaned after their board exited (stuck in
post-ALL-DONE cleanup; one had to be killed by PID before relaunch, the other after the verdict —
both killed by explicit PID, no engine interference; the trips above are from the ORIGINAL scale
arm window, verified by t_end arithmetic).

## Law candidate: KV minting is bounded by card free left behind by the expert tier (capacity, pre-348)

Primary law (coordinator wording correction msg_e0be1b8fcb77): the VramPool budget of 3206 chunks
(6412 MiB) is never the binding constraint on this card — minting is bounded by the card free that
the expert tier leaves behind. Tier 6394 -> 1511 MiB free -> ~755-chunk mint ceiling, while the
needle battery peaks at 816 chunks / 1632 MiB; the refusal (ERR OVERLOADED the pool refused a KV
page, hydragen_v2_serve.cpp:1765, message since 3a5dd445) lands wherever peak KV holding crosses
that ceiling. The RAM-upgrade A/B should read this variable (tier / card-free), not the cache pin.

The prefix-cache pin (mkcfg default 65536 tokens = 1024 pages) is an aggravator that lowers the
crossing point, not the mechanism: with PREFIX_CACHE_TOKENS=0 the 123k legs STILL refused at
banked tier 6394, first leg between 86,016 and 93,184 read-tokens (r1 with the pin on: 93,184 and
121,856). Independent of §348.

Boarded arithmetic (coordinator order msg_3d525444b334):
- VramPool census is identical across arms: chunk 2.00 MiB, budget 3206 chunks (6412 MiB) at
  tier 6394 AND at tier 4300 — the budget is not tier-derived; minting is bounded by card free.
- Banked tier 6394: expert_cache_mib 6314, card free_mib 1511 -> pool mint ceiling ~755 chunks.
- A 123k leg = 123,083 tokens = 1,924 pages (page_tokens 64). Measured peak KV holding for the
  battery: 816 chunks = 1,632 MiB (g348r4-needle census: minted 848, kv 816, free 32).
  1,632 MiB > 1,511 MiB: at the banked tier the leg's KV footprint exceeds the card free the
  expert tier leaves behind — the refusal is a real 12 GB KV/prefill limit, not a §348 effect.
- Observed refusal points: r1 (pin 65536 on) at 93,184 and 121,856 read-tokens; r3 (pin off,
  tier still 6394) first leg died between 86,016 and 93,184, second between 114,688 and 121,856.
- Tier 4300 posture: card free 3589 -> mint ceiling ~1,794 chunks >= 848 peak -> 12/12 found.

Disclosure of ordering: the TIER_MIB=4300 knob was spent before the coordinator's boundary mail
landed. Per that boundary, the banked-tier (6394) result stands as the gate-3 capacity finding
above; the g348r4-needle 12/12 pass is posture-dependent (PREFIX_CACHE_TOKENS=0 + TIER_MIB=4300)
and is reported as such. Context and batch were never lowered.

Harness named change R9 (this round): the STRAY guard now extends to m3b_run.sh itself, not just
engines — after lock-take, any live `bash /var/tmp/m3b-logs/m3b_run.sh` belongs to a dead board
and is killed by explicit PID with `ARM STRAY-RUNNER-KILLED pids=...` logged (a looping stale
runner would otherwise re-arm inside the next board and poison census attribution). Applied to
m3b_board1.sh and m3b_board2.sh, bash -n clean.

## Round 5 (Architect ruling msg_b863560363b0, ledger a8120883): coalesce_plan fix + re-arms

Engine fix (commit 1b11d490, composition.hpp + core_test only): the latent §347 bug in
coalesce_plan — when >=2 live slots share the same NON-ZERO pos0, the Phase-1 scan started at
L=0 with a = segs[0].toks, dedup_prefix became the full prefix from 0, and
end = segs[leader].pos + dedup_prefix (16384+16384=32768) scheduled leader_prefix takes past the
page boundary: the g348r4-scale C8 trips (slot 0 take 7168 from pos 14336 crosses boundary
16768). Secondary: comparisons used segs[0].pos/.toks even when live[0]==0 (the old scan also
read a dead short toks out of bounds). Fix per ruling: leader (first live) resolved before the
>=2-live check; comparisons vs segs[leader]; n_live counted; scan L from pos0 with
lp = ((L-pos0)/pt)*pt; Phase-1 dedup gated on pos0 == 0 (matches the serve.cpp:2149 adoption
gate f->pos == 0); end <= bmin by construction. test_coalesce_plan cases 8a
build(4,16832,16384,16384) -> dedup 0 + leader_prefix empty + invariants(7168); 8b dead segs[0]
(64 tok) + 3 live peers -> leader index 1 + dedup 960 + invariants. g348r5-ctlscale SKIPPED per
ruling (no GPU spend; bug proven at source level).

Round-5 posture: Gate 3 RATIFIED PASS (no needle re-run; board1 needle arm commented out,
disclosed). Gates 1+2 re-run on the rebuilt binary (composition.hpp is a header — the serve TU
changes). Gate 1 adds binding unit patterns for the case-8 OK lines (harness G5). Slugs g348r5-*.

4B calibration conflict BOARDED BEFORE RUNNING (ruling order; values NOT adjusted): the ruling
sets HYDRAGEN_V2_ADMIT_MIN_TIER_MIB=5800. My banked g348r4-scale wave-8 telemetry puts the live
expert tier at 4723 -> 6142 MiB with a dip floor of 3856 MiB (53 shrink / 19 grow lines, boot
6394) — 5800 sits INSIDE the observed range, so vram refusals will dominate the flood arm and
admits will be the minority (the predicate refuses when tier - need < floor; solo never refuses).
Bar (ii) only demands excess 503 + refused_vram > 0 + zero-defect, which this satisfies; it does
NOT demand >=2 admitted (that bar belongs to (i)). If the flood arm's tier trajectory stays
under 5800 - need for the whole run, expect near-total refusal after the first rides — that is
the calibrated floor doing its job, and the telemetry will say so. SLA_MAX_MS=55.0 vs banked
scale census mean 39.04 ms/window at C4-C8 bench shape: under the C=8 closed-loop flood windows
stretch, and the calib arm (SLA_MAX_MS=999999, armed-never-trips) banks the actual dec_ewma_ms
for the record.
