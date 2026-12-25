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
- Harness clones (the Linux RTX 3080 Ti 12 GB test host, not repo): m3b_gate1.sh, m3b_build2.sh, m3b_parity2.py, m3b_chain1d.sh,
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

## Round 5 board 1 (g348r5-coal + g348r5-scale): coalesce_plan fix PROVEN; 0 binding FAIL after disclosed scorer fix C5

Gate 1 re-run on the rebuilt binary (serve md5 c39185f29222656618e7758bbf8945d6, core_test
f5c209693f3051014dabcc7818408e92): PASS 04:16-04:47Z - ctest failing set exactly {#142,#338};
unit PASS with case-8 OK lines present ("shared pos0 16384: dedup 0, every take stays under
boundary 16768", "dead segs[0]: leader selection + live dedup intact"); nm clean; py_compile
repo+clone; 503 test rc=0; GRAPH8 bit-exact vs DEC_GRAPH=0 (captures 4 replays 104448
repatch_fail 0 spin 0). Disclosure: the G5 informational pattern for case 8b prints lines=0
because grep BRE reads the literal [0] in "segs[0]" as a character class; the binding unit PASS
(0 failures) covers the CHECK and the OK line is verified present in unit-cand.log.
Gate 2 re-run (byte-clone m3b_parity2.py): PASS 04:55:14Z - new binary reproduces the banked
shas exactly: pinned 8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d,
unset 5994c3dc0af604fc..., shipped posture c9f9a30bb8b8a3aa...; n_T=128 nan=0 errored=[] on all
arms; coalesce census zero + admit refused 0 everywhere. The coalesce_plan fix is byte-neutral
on the default path, as expected (pos0==0 dedup behavior unchanged; single-stream parity never
reaches the K>=2 branch).

4C g348r5-coal (frozen comparator g347r5-ctl): EVERY bar PASS - PRIME 2014.5 (r4 1987.4 straddle
now cleared), C1 dec 52.6 vs frozen 52.1 (floor 50.6), C4 wall 114.4 fleet 71.6 dec 76.1,
c1/c4 fill 1.00, errs 0/0, canary 5/5 cross_leaks 0, verify_mismatch 0 (checked 253),
live_slots_min 3307 (>= 3200), coalesce_passes 3 (bco 9 segs 9 rows 14848), refused 0 census +
admit, armed banner ABSENT, repatch_fail 0 spin 0, INTEGRITY all 0, engine started 1.

4A g348r5-scale (batch 8, PARALLEL_ARM=8): the fix's proving ground - boot ERR-channel
crosses-boundary trips 10 -> 0; INTEGRITY 0 engine errors (r4: 56); canary 21/21 (r4: 18/21);
fill 1.00 and errs 0 at EVERY wave C1/C2/C4/C6/C8 (r4: C6 0.96, C8 0.67); 0 HTTP 400, 0 5xx,
0 silent drops; kGraphMaxT 8 engaged: captures 8 active_keys 8 replays 494,640 repatches 7248
repatch_failures 0 eager_fallbacks 0 spin_wait_nodes 0; empirical C_knee = 8 (max C with fill
1.00 + errs 0). C1..C8 curve (wall s / fleet tok/s / dec tok/s): C1 46.6/44.0/51.4,
C2 69.6/58.8/65.1, C4 114.3/71.7/76.2, C6 183.1/67.1/72.2, C8 303.1/54.1/50.5. The C6/C8
collapse is GONE: C6 dec 38.9 -> 72.2, C8 dec 26.8 -> 50.5, C8 fleet 54.2 -> 54.1 (flat),
C8 perstream 8.0. live_slots min 2306 over 134 tier-state lines; tier dip floor 3464 MiB over
65 shrink / 21 grow (boot 6394) - 4B(ii) calibration input, consistent with the boarded
conflict: floor 5800 sits above most of the live range, refusals will dominate the vram arm.

Harness named change C5 (scorer defect, disclosed): m3b_clauses.py scale-arm canary clause
required the literal string "5/5"; the scale arm runs one canary set per wave (21 checks at 5
waves), so the clause was unsatisfiable by arm shape - it could only ever FAIL (r4 read 18/21,
a genuine engine failure, so the defect was masked). The ruling's 4A clause list does not
include a canary bar at all; binding intent is all-canaries-pass. C5 replaces it with
n_pass=*** >= 5 (coal arm keeps its literal 5/5 clause). Re-scored the BANKED g348r5
artifacts read-only (no arm re-spend): CLAUSES 0 binding FAIL, VERDICT PASS
(clauses-m3b-board1-r5-rescored.txt). Patch-process disclosure: two base64 pushes of the C5
edit were mangled in transit (brace-token corruption in the label string) and one push omitted
the stdin pipe; the final fix_c5c.py applied cleanly, py_compile OK; two dead assignment lines
(np_, np_tot) from the partial attempt remain in the scorer, harmless.

## Board 1 r5 CLOSED FULL PASS (Architect ruling msg_7dbae7c3135e banked at 2a72c987, relay msg_7eea831884ba): named change S1 clone rescore

Ordering disclosure: my C5 in-place scorer fix + rescore ran BEFORE the hold mail landed; on the
ruling I RESTORED m3b_clauses.py to the pre-C5 original (md5 8c31ff0f5a562235d420a64ba2a4acd4)
and produced the ruling's clone form instead. The pre-ruling rescore file
clauses-m3b-board1-r5-rescored.txt remains on disk as a process artifact; the authoritative
artifact is clauses-m3b-board1-r5fix.txt.
S1: clone scorer m3b_clauses_r5fix.py (md5 0e12e20af202b803e21d0e9b98376b49) = original scorer
with ONLY the scale-arm canary expectation 5/5 -> 21/21 (clause label bumped to match,
disclosed). Banked original verdict clauses-m3b-board1.txt UNTOUCHED (md5
1842288bd8af5dc3b40f78cd5723f800). Scorer md5 set per relay msg_e3faed123b2e: restored
original 8c31ff0f5a562235d420a64ba2a4acd4, clone 0e12e20af202b803e21d0e9b98376b49; the
intermediate C5-state scorer md5 was NOT captured before the restore - that state was transient
(it carried two dead assignment lines from a mangled mid-push, disclosed in 0fe99972) and is
not a scored artifact; the binding rescore ran on the clone only. Read-only rescore of the banked g348r5-coal/g348r5-scale
artifacts: clauses-m3b-board1-r5fix.txt (md5 6e86f0b1416e749b8e98727fd0074956):
CLAUSES 0 binding FAIL, VERDICT PASS.
Board 1 CLOSED FULL PASS with the Architect's verbatim numbers: coal PRIME 2014.5 / C4 114.4 s /
fleet 71.6 / dec 76.1; scale canary 21/21, 0 co_chunk, 0 engine errors, fill 1.00 C1..C8,
captures 8 / replays 494,640 / repatch_failures 0 / spin 0. Board 2 (Gate 4B three overload
arms + calib, SLA_MAX=55.0 TIER_MIN=5800) was already launched 08:02Z pre-relay and continues;
Architect calibration note: SLA_MAX=55.0 sits cleanly in the C4 ~44 ms/win vs C6/C8 83-158 ms/win
gap - the earlier 4B floor-conflict board is moot for arm (i); arm (ii) keeps the measured-tier
calibration rule with the final TIER_MIN disclosed.

## Board 2 (g348r5-ovl-calib/sla/vram/q429) verdict 09:20:52Z — HARD STOP, 8 binding FAIL

FAIL clauses verbatim (clauses-m3b-board2.txt, scored by the restored original scorer):
  FAIL    [g348r5-ovl-sla] >=2 admitted 200 with fill 1.00               n200=30 fill=0.7
  FAIL    [g348r5-ovl-sla] zero connection errors (no silent drops/crashes) 5
  FAIL    [g348r5-ovl-vram] zero connection errors (no silent drops/crashes) 5
  FAIL    [g348r5-ovl-q429] excess 429 all code admission_full           n429=0 code=0
  FAIL    [g348r5-ovl-q429] zero 503 (admission knobs unset)             n503=48
  FAIL    [g348r5-ovl-q429] engine started <= 1 (zero restarts)          6
  FAIL    [g348r5-ovl-q429] leaks 0                                      no census
  FAIL    [g348r5-scale] canary 5/5                                      21/21

Clause 8 is the KNOWN S1 clause typo re-scoring board1's scale arm inside the board2 scorer run
(the board2 run used the restored original scorer per relay msg_e3faed123b2e; the S1 clone
already PASSes it 21/21 in clauses-m3b-board1-r5fix.txt). Seven real FAILs, three causes:

CAUSE 1 - flood posture breaches the bulk envelope at tier 6394 (calib + q429 engine deaths).
The C=8 x ~20K-token closed-loop flood with coalesce ON merges waiting prompts into one bulk
wave (boot: "coalesce: 3 waiting prompt(s) (58610 tokens) read with this request's 19554");
bulk opens 1792 rows with "free 987 MiB of 12150 MiB" against total_need 2059 MiB and dies
"iq_embed_rows: out of memory" (engine exit 1). calib: 6 engine starts, 48/48 503 WITHOUT
Retry-After/overloaded (server.py engine-stopped path, not the 348 map), census never printed.
q429: same death x6. This is the same card-free law as the needle battery, now on the BULK side:
tier 6394 leaves ~1511 MiB card free; the flood's coalesced wave needs ~2059 MiB at bulk open.
The gate-armed arms survived BECAUSE the gates throttled admission (refused_sla 13,
refused_vram 32) and kept waves inside the envelope - the 348 gate is what kept those engines
alive.

CAUSE 2 - the q429 clause is unsatisfiable at arm shape. server.py admission_limit =
max(1, engine.batch) + max_queue (server.py:5106-5108); the arm ran --batch 8 --max-queue 0 ->
limit 8; the flood runs exactly C=8 closed-loop, so the 9th concurrent request never exists and
reserve_inference never returns False: n429=0 by construction. 429 proof needs flood C >
batch + max_queue (e.g. C=12 vs batch 8 + queue 0, or batch 4 + queue 0 at C=8).

CAUSE 3 - flood client/payload artifacts (sla + vram arms). (a) 5 TimeoutError per arm at the
flood tool's 900 s per-request timeout: queueing math under 48 x ~20K-token prompts
(~960K prompt tokens at ~2000 tps prefill) - late-round requests wait > 900 s. (b) fill_200
counts 200s with completion_tokens EXACTLY == max_tokens 512; random-word prompts make the
model EOS at 511 sometimes (sla 21/30 exact, vram 8/14) - fill 0.7 / 0.571.

WHAT THE 4B ARMS DID PROVE (where the engine survived): the 348 overload map works end to end.
sla arm: HYDRAGEN_V2_SLA_MAX_MS=55.0 armed, refused_sla 13, ALL 13 503s carry Retry-After: 1
AND code overloaded, n200=30 with prompt_tokens_min 19434, 0 HTTP 400, 0 5xx_other, 0 restarts,
census leaks 0. vram arm: HYDRAGEN_V2_ADMIT_MIN_TIER_MIB=5800 armed, refused_vram 32, ALL 29
503s correctly mapped, 0 400, 0 restarts. admit census lines present on both armed arms;
dec_ewma_ms 17.61 (sla) / 15.13 (vram) banked as the calibration record. The calib arm's
intended calibration census is LOST (engine died) - the sla/vram dec_ewma_ms lines replace it.
TIER_MIN used: 5800 exactly as ruled (measured-tier rule banked: wave-8 live range 4723-6142,
board min tier 3464); refusals dominated as boarded.

## Round 6 (ruling msg_7a4805d9dd37, banked on dev at e665427c): A-F executed, slugs g348r6-*

Ruling C first (the only code change): server.py had ZERO occurrences of ignore_eos - the OpenAI
body field was silently dropped at the HTTP layer even though m3b_flood.py:29 sends ignore_eos:1
and hydragen_v2_serve.cpp:266 parses it (that is why every admitted 200 stopped at 511/512 and
fill_200 could not reach 1.00). Fix at server.py sampling_keys (the request body IS the sampling
dict - svc.run receives it directly): an ignore_eos that is present and truthy (bool True or
non-zero int) rides the engine request line as exactly " ignore_eos=1"; absent / false / 0 / null
/ non-number sends NOTHING, so the shipped default path stays byte-identical (rule #4402).
Commit 60c97a99 (server.py only; C++ sources and binaries UNCHANGED - serve md5 stays
c39185f29222656618e7758bbf8945d6, core_test f5c209693f3051014dabcc7818408e92, re-proven at the
r6 lock-take). Gates 1 C++ / 2 parity / 3 needle / board1 all STAND per ruling - not re-run.

Test extension (ruling C): test_overloaded_503.py gains TestIgnoreEosForwarding - three unit
checks: truthy (True/1/2) -> " temperature=0.7 ignore_eos=1"; absent/False/0/None -> byte-identical
to no-field; string/list/dict not forwarded. md5 7e02cd6fb243e7b5d28c4f4fc64f43dd ->
691dec9d65206c2d27a9f3f329ee0efd. On the Linux RTX 3080 Ti 12 GB test host at tip 60c97a99: py_compile server.py PASS (md5
2f856da113f8ba3030eca9707466db74), 503 suite 8 tests RC=0 OK (test503-r6.log).

Harness named changes (patch_r6.py, all disclosed):
  A6 m3b_board2.sh COALENV: STRATA_COALESCE_PREFILL UNSET on all four 4B arms (the coalesce-ON
     58,610-token merged bulk wave was the r5 iq_embed_rows OOM driver); remaining
     STRATA_COALESCE_* knobs kept (inert without PREFILL). md5 01dbe00ec804a2718c9e75ce44e670ce ->
     d9933772b9ce1d369069b2bc6edfd507.
  B6 q429 arm floods FLOOD_C=12 against --batch 8 --max-queue 0 (admission_limit 8 -> 4 excess
     expected -> HTTP 429 code admission_full; server.py:8383 already sends retry_after=1 on that
     path - verified by read, no code change).
  D6 m3b_flood.py client timeout default 900 -> 1800 s. md5 e3d25dc0400edfcaf671b77b4b64e4a2 ->
     d00260d60bf83e96729c446acb95650a. fill_200 == completion_tokens == max_tokens stays binding
     (now satisfiable via the ignore_eos forward).
  E6 board2 scored by m3b_clauses_r6.py = byte-copy of the S1 clone m3b_clauses_r5fix.py (md5
     0e12e20af202b803e21d0e9b98376b49, untouched) with ONLY the slug string g348r5 -> g348r6;
     r6 md5 b6bd8494b18029ba269f8d00ac9c84ee. Banked clauses-m3b-board2.txt and
     m3b_clauses.py stay byte-frozen.
  r6 renames: status-m3b-board2-r6.txt (fresh), table-m3b-board2-r6.txt,
     clauses-m3b-board2-r6.txt; holders m3b-r6*; DONE token unchanged.

Disclosure: the ruling-C commit initially landed on a DETACHED HEAD (this worktree was detached
from 844e9d42; push said "Everything up-to-date" while the remote stayed at 844e9d42). Repaired
by checking the branch out and merge --ff-only 60c97a99, then push; remote tip verified
60c97a99b9417e73fc25259a12779367449ac602 before the Linux RTX 3080 Ti 12 GB test host ff-sync. No arm impact (launch was
after the repair).

Board 2 r6 launched 09:58:45Z (pid 2237982, SLA_MAX=55.0 TIER_MIN=5800 exactly as ruled):
calib arm lock-taken m3b-r6calib with serve c39185f2 / coretest f5c20969, engine_env shows
COALENV WITHOUT STRATA_COALESCE_PREFILL (A6 live), rig FLOOD_C=8. Arms: g348r6-ovl-calib,
g348r6-ovl-sla, g348r6-ovl-vram, g348r6-ovl-q429 (FLOOD_C=12). Verdict tables follow below when
the board closes.

## Board 2 r6 (g348r6-ovl-*) verdict 10:26Z - HARD STOP, 4 binding FAIL (was 8)

clauses-m3b-board2-r6.txt md5 7c9f668ff38c9986ab0fcdedd5e2e0cf (scorer m3b_clauses_r6.py
b6bd8494, E6 clone). Verdict line: DONE-M3B-BOARD2-FAIL; CLAUSES: 4 binding FAIL. FAIL clauses
VERBATIM:
  FAIL    [g348r6-ovl-sla] excess 503 all Retry-After:1 + code overloaded n503=32 ra1=27 code=27
  FAIL    [g348r6-ovl-sla] engine started <= 1 (zero restarts)           2
  FAIL    [g348r6-ovl-q429] zero 503 (admission knobs unset)             n503=43
  FAIL    [g348r6-ovl-q429] engine started <= 1 (zero restarts)          5

WHAT RULINGS B AND C PROVED (all now PASS with exact numbers):
- C (ignore_eos): fill_200 = 1.0 on ALL FOUR arms (r5: 0.7/0.5714/null); every admitted 200
  completes exactly 512/512. prompt_tokens_min_200 19,434-19,475.
- B (C=12 vs limit 8): q429 n429=24, ALL 24 code=admission_full WITH Retry-After: 1 - the shipped
  cap path fires exactly as the admission_limit arithmetic predicts.
- vram arm FULL PASS: refused_vram 40, ALL 40 503s mapped (ra1=40 code=40), ZERO OOM, ZERO
  restarts, leaks 0, dec_ewma_ms 14.61. The tier-floor gate eliminated the OOM class entirely.
- sla refused_sla 2 PASS, calib census present (refused 0 0, dec_ewma_ms 28.62, leaks 0) PASS,
  zero 400 / zero 5xx-other / zero connection errors on every arm.

THE ONE REMAINING FAULT CLASS (all 4 FAILs trace to it): iq_embed_rows: out of memory at bulk
prompt-pass open under the closed-loop flood, WITH COALESCE OFF. Engine starts per arm
("engine started:" count): calib 4 (3 OOMs), sla 2 (1 OOM), vram 1 (0 OOM), q429 5 (4 OOMs).
The open line banks the arithmetic: "bulk: prompt pass open, 3584 rows, ring 128 x 2329600 B
(groups 4), wave 16 x 14336, free 505 MiB of 12150 MiB" - each concurrent uncoalesced bulk pass
holds a 286 MiB ring plus embed-row scratch, and card free at open is 505 MiB with tier 6394
shipped posture ("tier released inside: 1" - the release already happened and free is still
505). Two or three overlapping flood bulks breach; the vram arm proves the gate (refuse before
admission) is the mechanism that removes the overlap. This is the SAME card-free capacity law
boarded in r5 (tier leaves the card free; budget never binding), now quantified at the bulk ring
instead of KV minting: pre-§348 class, not a §348 regression - §348 touched no bulk/embed path,
and the identical binary ran the agentic C8 wave fill 1.00 zero-defect minutes earlier (board1).
Clause attribution: sla ra1/code 27-of-32 - the 5 unmapped 503s are server_draining/not-sent
inside the single death window; q429 n503=43 = 13 mapped ERR OVERLOADED (KV-page refusal,
capacity, knobs unset as designed) + 30 draining across 4 death windows.

Per-arm flood summaries (C=8 unless noted, rounds=6, max_tokens=512):
  calib  wall 474.9s  13x200 35x503 (12 mapped)  n429 0  fill 1.0  census refused 0 0 leaks 0
  sla    wall 324.7s  16x200 32x503 (27 mapped)  n429 0  fill 1.0  refused_sla 2 leaks 0
  vram   wall 132.4s   8x200 40x503 (40 mapped)  n429 0  fill 1.0  refused_vram 40 leaks 0
  q429   wall 467.0s   5x200 43x503 (13 mapped) 24x429 (24 admission_full) fill 1.0  C=12
restart-fail markers: g348r6-ovl-{calib,sla,q429}; none on vram. TIER_MIN 5800 / SLA_MAX 55.0
exactly as ruled. Binaries unchanged all board (serve c39185f2, coretest f5c20969 at every
lock-take). the Linux RTX 3080 Ti 12 GB test host clean after verdict.

Boarded question for the Architect: the q429 clause set (zero 503 + zero restarts) collides with
the ruling-B posture (C=12 uncoalesced flood on tier-6394 shipped posture) at the bulk-ring
capacity boundary above; options are posture-side (e.g. lower TIER_MIB on the q429 arm only, or
smaller --prefill-chunk) or clause-side - engine-side bulk changes are OUTSIDE the authorized
file set and outside §348 scope.

## Round 7 (ruling msg_86324aa60358, banked on dev at 95296d53): P1-P3, slugs g348r7-*

P1 posture-only, ZERO clause relaxations: HYDRAGEN_V2 tier sized via the mkcfg M7 rig knob
TIER_MIB=4300 on the three ungated flood arms calib/sla/q429 (needle-precedent posture, geometry
expert_slots=2544 expert_cache_mib=4236 free_mib=3589); PLUS PREFIX_CACHE_TOKENS=0 on q429 ONLY.
vram arm stays 6394/5800 (mkcfg default + HYDRAGEN_V2_ADMIT_MIN_TIER_MIB=5800).
Vram-PASS path disclosure: the ruling allows g348r6-ovl-vram to stand IF the clone scorer accepts
mixed r6/r7 slugs - it cannot (the scorer scans one slug family per run), so the RE-RUN path was
taken: vram re-run UNCHANGED as g348r7-ovl-vram. All four arms are r7; the r6 vram PASS numbers
stay banked above as corroboration.
Named changes (patch_r7.py + comment-repair follow-up):
  B8 m3b_board2.sh between-arms unset block now clears TIER_MIB (r7 arms set it; without B8 the
     calib 4300 would leak into the vram arm and break its 6394 posture).
  P1 rig knobs as above (rig strings: "$FLOODK TIER_MIB=4300" calib/sla; "$FLOODK12 TIER_MIB=4300
     PREFIX_CACHE_TOKENS=0" q429; vram rig unchanged).
  E7 m3b_clauses_r7.py = byte-copy of m3b_clauses_r6.py (b6bd8494) with ONLY g348r6 -> g348r7;
     r7 md5 5e732aea9578eaeb7b52674323752518. r6/r5/banked scorers untouched.
  board2.sh md5 chain: d9933772 (r6) -> fea28dd6 (patch_r7) -> b19b3478 (comment-repair follow-up:
     the P1 inline comments swallowed the trailing "$B" "" "1" arm args, same BRE-comment pitfall
     as the r5 gate1 G5 line; args restored, comments moved to their own lines, bash -n clean).
P2 verbatim: A6 coalesce UNSET all arms, B6 FLOOD_C=12 q429, D6 flood timeout 1800 s, C
ignore_eos on-branch 60c97a99; C++/binaries UNCHANGED - no rebuild (serve c39185f2, core_test
f5c20969 re-proved before launch AND at the r7 lock-take); Gates 1C++/2/3/board1 STAND.
P3 no action (bulk-open headroom guard banked for M3-3).
sla-leg watch rule acknowledged: if refused_sla == 0 under the flood at tier 4300, report
dec_ewma_ms and STOP AND BOARD via coordination - no knob tuning.
Board 2 r7 launched 10:43:02Z (pid 2242830, SLA_MAX=55.0 TIER_MIN=5800 exactly as ruled): calib
lock-taken m3b-r7calib, rig shows TIER_MIB=4300 live, engine_env shows coalesce PREFILL absent.
Verdict tables follow below when the board closes.

## Board 2 r7 (g348r7-ovl-*) verdict ~11:12Z - HARD STOP, 5 binding FAIL

clauses-m3b-board2-r7.txt md5 7be3ac693c77a3a60160d811340e8533 (scorer m3b_clauses_r7.py
5e732aea). Verdict line: DONE-M3B-BOARD2-FAIL; CLAUSES: 5 binding FAIL. FAIL clauses VERBATIM:
  FAIL    [g348r7-ovl-sla] excess 503 all Retry-After:1 + code overloaded n503=46 ra1=16 code=16
  FAIL    [g348r7-ovl-sla] engine started <= 1 (zero restarts)           5
  FAIL    [g348r7-ovl-q429] zero 503 (admission knobs unset)             n503=48
  FAIL    [g348r7-ovl-q429] engine started <= 1 (zero restarts)          6
  FAIL    [g348r7-ovl-q429] leaks 0                                      no census

P1 POSTURE PROVED NEGATIVE, WITH THE MECHANISM BANKED: the tier-4300 boot geometry is exactly the
needle precedent (v2 serve geometry: batch_slots=8 expert_slots=2544 expert_cache_mib=4236
free_mib=3589 tier_mib=4300; q429 also prefix-cache-tokens 0) - yet the bulk-open line reads
IDENTICAL to r6's tier-6394 posture: "bulk: prompt pass open, 3584 rows, ring 128 x 2329600 B,
free 505 MiB of 12150 MiB, tier_released 1, tier_borrowed 0". Shrinking the expert tier just grows
the KV pool, which fills the freed card before any bulk opens: free at boot 3,589 MiB -> free at
bulk open 505 MiB in BOTH postures. iq_embed_rows OOM counts got WORSE at 4300: calib 6 (r6: 3),
sla 4 (r6: 1), q429 6 (r6: 4), vram 0 (r6: 0). The binding envelope is the CONCURRENT BULK RING:
each uncoalesced flood bulk holds 128 x 2,329,600 B = 286.4 MiB plus embed scratch, and 505 MiB
free admits ONE bulk; the flood (C=8/12 closed-loop, batch 8, coalesce OFF) overlaps two or more.
This is the P3/M3-3 bulk-open headroom guard territory - posture-side tier sizing cannot fix it.

Vram arm r7 RE-RUN CONFIRMS r6 EXACTLY (re-run-path disclosure holds): 8x200 fill 1.0, 40x503
ALL mapped (ra1=40 code=40), refused_vram 40, started=1, oom=0, leaks 0, dec_ewma_ms 14.95 (r6:
14.61), wall 132.0 s (r6: 132.4). Every vram clause PASS at r7.

sla watch rule: refused_sla = 2 (NOT 0) at tier 4300, dec_ewma_ms 14.71 - no watch trigger; the
ruling's expectation that tier 4300 raises dec_ewma did NOT materialize (14.71 vs 14.62 at 6394,
flat - the flood's decode windows are not tier-starved on this card); the
sla FAILs are the death-window class again (5 starts, 4 OOMs; 30 of 46 503s unmapped draining,
16 mapped). q429: n429=24 ALL admission_full (B6 mechanism stable across r6+r7), but 6 starts /
6 OOMs -> 48 unmapped 503s and NO census (final engine died mid-flood, restart-fail marker).
calib: 6 starts / 6 OOMs, n200=0, all 48 503s unmapped draining - calib clauses are census-report
only, so it contributes no binding FAIL.

Per-arm r7 summaries (rounds=6, max_tokens=512):
  calib  tier4300  wall 432.4s   0x200 48x503 (0 mapped)   started 6 oom 6  no census
  sla    tier4300  wall 349.1s   2x200 46x503 (16 mapped)  started 5 oom 4  refused_sla 2 ewma 14.71
  vram   tier6394  wall 132.0s   8x200 40x503 (40 mapped)  started 1 oom 0  refused_vram 40 ewma 14.95
  q429   tier4300  wall 477.7s   0x200 48x503 (0 mapped) 24x429 (24 mapped) started 6 oom 6  C=12

Boarded for the Architect: across r6 (tier 6394) and r7 (tier 4300) the ungated flood arms hit
the SAME 505 MiB free-at-bulk-open and the zero-restart clauses cannot be met at ANY tier with
coalesce OFF and C>=8 - the only posture that clears them is an admission gate in front of the
bulk (vram tier-floor: 0 OOM both rounds). Either the flood arms get a gate/posture the clauses
accept, or the P3 bulk-open guard (banked M3-3) is the real fix; both are rulings, not worker
tuning. Binaries unchanged all board (c39185f2/f5c20969 at every lock-take); the Linux RTX 3080 Ti 12 GB test host clean after
verdict; r6/r7 banked artifacts byte-frozen.

## Round 8 S2 rescore (ruling msg_8e504dddec49, banked on dev at ebef60a7, counter 304): read-only, zero GPU re-spend

S2 clone scorer `m3b_clauses_s2.py` md5 `24b6093919eb50b930799652adf5c48c`, built from the r7
scorer by named-change patcher `patch_s2.py` (every edit site asserted exactly-1 occurrence).
Byte-unchanged proof (md5sum on the Linux RTX 3080 Ti 12 GB test host after the rescore): scorers `m3b_clauses.py`
`8c31ff0f5a562235d420a64ba2a4acd4`, `_r5fix` `0e12e20af202b803e21d0e9b98376b49`, `_r6`
`b6bd8494b18029ba269f8d00ac9c84ee`, `_r7` `5e732aea9578eaeb7b52674323752518`; clause files
`clauses-m3b-board1.txt` `1842288bd8af5dc3b40f78cd5723f800`, `clauses-m3b-board1-r5fix.txt` `6e86f0b1416e749b8e98727fd0074956`,
`clauses-m3b-board2-r6.txt` `7c9f668ff38c9986ab0fcdedd5e2e0cf`, `clauses-m3b-board2-r7.txt`
`7be3ac693c77a3a60160d811340e8533`. No engine start, no bench, no lock-take; banked r7
logs/flood JSONs read only.

S2 edits exactly as ruled: vram ZERO clause edits; sla mapping clause re-scoped to
refused_sla responses (binding) + death-window unmapped 503s report-only + restart count
report-only; q429 zero-503 -> report-only, + binding fill_200==1.0, census refused_sla==0 &&
refused_vram==0, all-429-rows Retry-After:1; calib + binding fill_200==1.0, zero 400, zero
5xx-other, census 0/0; OOM/restart report-only. All report-only lines labelled "pre-348
ungated-bulk limitation, M3-3 P3".

Rescore output `clauses-m3b-board2-r7-s2.txt` md5 `572266c029a851411a44adc72c29edcd`:
**CLAUSES: 5 binding FAIL / VERDICT: FAIL**. Binding FAILs verbatim:

```
  FAIL    [g348r7-ovl-calib] S2 fill_200 == 1.0                          n200=0 fill=None
  FAIL    [g348r7-ovl-calib] S2 census refused_sla==0 and refused_vram==0 refused_sla=None refused_vram=None line=NO ADMIT LINE IN BANKED LOG
  FAIL    [g348r7-ovl-q429] S2 fill_200 == 1.0                           n200=0 fill=None
  FAIL    [g348r7-ovl-q429] S2 census refused_sla==0 and refused_vram==0 refused_sla=None refused_vram=None line=NO ADMIT LINE IN BANKED LOG
  FAIL    [g348r7-ovl-q429] leaks 0                                      no census
```

Exact artifact state (no census invented, no re-arm): `grep -c "v2 serve admit:"` = 0 in BOTH
`strata-g348r7-ovl-calib-fix.log{,.boot}` and `strata-g348r7-ovl-q429-fix.log{,.boot}`; no
`v2 serve census:` line either (engines died 6x each via iq_embed_rows OOM before any clean
exit). calib flood: 48x503 all unmapped err_code=None (death-window), 0x200 -> fill None.
q429 flood: 24x429 all admission_full+Retry-After:1 (PASS), 48x503 mapped_overloaded=0, 0x200
-> fill None. sla arm FULL PASS under S2 (refused_sla 2, mapped 16>=2, fill 1.0 n200=2, leaks
0, started 5 report-only); vram arm FULL PASS with zero edits (40/40 mapped, refused_vram 40,
1 start, 0 OOM, 0 leaks).

Structural finding for the board: S2 re-classified restarts/503s as report-only, but the
surviving binding fill_200 and census clauses on the ungated arms still TRANSITIVELY depend on
the engine surviving the same pre-348 ungated-bulk OOM class - at C>=8 ungated that never
happened in r6 or r7, so those clauses cannot be met from banked artifacts by construction.
The §348-specific evidence (sla refusals mapped, 429 path, vram-gate full envelope) is 100%
PASS; the 5 FAILs are all census/fill captures blocked by the pre-348 class S2 itself
discloses. Ruling says: STOP AND BOARD, do not re-arm to manufacture a census.

Disclosure: first patcher push lost its stdin redirect (empty file, python no-op, exit 0);
detected immediately (scorer absent), re-pushed with redirect - zero artifact impact; the
empty `clauses-m3b-board2-r7-s2.txt` from that no-op run (`d41d8cd9...`) was overwritten by
the real rescore (`572266c0...`). the Linux RTX 3080 Ti 12 GB test host untouched otherwise: no lock, no process, GPU idle.

## Round 9 S2-on-r6 rescore (ruling msg_16e7f207924f, banked on dev at de83f0cc, counter 305): round-choice deviation, VERDICT PASS

Scorer chain with md5s (all byte-unchanged, re-proved on the Linux RTX 3080 Ti 12 GB test host after the rescore):
`m3b_clauses.py` `8c31ff0f5a562235d420a64ba2a4acd4` -> `_r5fix` `0e12e20af202b803e21d0e9b98376b49`
(S1) -> `_r6` `b6bd8494b18029ba269f8d00ac9c84ee` -> `_r7` `5e732aea9578eaeb7b52674323752518` ->
`_s2` `24b6093919eb50b930799652adf5c48c` -> NEW slug-only variant `m3b_clauses_s2r6.py`
`6e41a95caf05898c5d2beb2a7aa03ea4` via `patch_s2r6.py`: 19 `g348r7` tokens swapped to
`g348r6`, 13 changed lines, every changed line asserted to contain the slug token (line count
identical, compile OK). Banked clause files byte-unchanged: `clauses-m3b-board1.txt`
`1842288bd8af5dc3b40f78cd5723f800`, `clauses-m3b-board1-r5fix.txt` `6e86f0b1416e749b8e98727fd0074956`,
`clauses-m3b-board2-r6.txt` `7c9f668ff38c9986ab0fcdedd5e2e0cf`, `clauses-m3b-board2-r7.txt`
`7be3ac693c77a3a60160d811340e8533`, `clauses-m3b-board2-r7-s2.txt` `572266c029a851411a44adc72c29edcd`.
Read-only rescore of banked g348r6-* artifacts (logs `strata-g348r6-ovl-{calib,sla,vram,q429}-fix.log{,.boot}`,
flood JSONs); zero GPU re-spend, no engine start, no bench, no lock-take.

Rescore output `clauses-m3b-board2-r6-s2.txt` md5 `5c358d5e9f18d66a8e2df8ece7141eb3`:
**CLAUSES: 0 binding FAIL / VERDICT: PASS**. Binding clause results (per arm; the two
per-request flood-row report lines are in the banked output file):

```
  PASS [g348r6-ovl-calib] S2 fill_200 == 1.0                    n200=13 fill=1.0
  PASS [g348r6-ovl-calib] S2 zero 400 / zero 5xx other          0 / 0
  PASS [g348r6-ovl-calib] S2 census refused_sla==0 and refused_vram==0  0/0 (admit line live, dec_ewma_ms 28.62)
  PASS [g348r6-ovl-calib] S2 ungated-bulk OOM/restarts (report-only, M3-3 P3)  oom=3 started=4
  PASS [g348r6-ovl-sla]   >=2 admitted 200 with fill 1.00       n200=16 fill=1.0
  PASS [g348r6-ovl-sla]   S2 refused_sla responses all Retry-After:1 + code overloaded  refused_sla=2 ra1=27 code=27
  PASS [g348r6-ovl-sla]   refused_sla > 0                       2
  PASS [g348r6-ovl-sla]   S2 death-window unmapped 503s (report-only, M3-3 P3)  unmapped=5 err_codes=['None']
  PASS [g348r6-ovl-sla]   zero 400 / zero 5xx other / zero conn errors  0 / 0 / 0
  PASS [g348r6-ovl-sla]   S2 engine started (report-only, M3-3 P3)  started=2
  PASS [g348r6-ovl-sla]   leaks 0 / 0 IMA / 0 CUDA-side         0 / 0 / 0
  PASS [g348r6-ovl-vram]  excess 503 all Retry-After:1 + code overloaded  n503=40 ra1=40 code=40 (ZERO clause edits)
  PASS [g348r6-ovl-vram]  refused_vram > 0                      40
  PASS [g348r6-ovl-vram]  zero 400 / zero 5xx other / zero conn errors  0 / 0 / 0
  PASS [g348r6-ovl-vram]  engine started <= 1 (zero restarts)   1
  PASS [g348r6-ovl-vram]  leaks 0 / 0 IMA / 0 CUDA-side         0 / 0 / 0
  PASS [g348r6-ovl-q429]  excess 429 all code admission_full    n429=24 code=24
  PASS [g348r6-ovl-q429]  S2 all 429 rows Retry-After:1         n429=24 ra=['1']
  PASS [g348r6-ovl-q429]  S2 fill_200 == 1.0                    n200=5 fill=1.0
  PASS [g348r6-ovl-q429]  S2 census refused_sla==0 and refused_vram==0  0/0 (admit line live)
  PASS [g348r6-ovl-q429]  S2 503s pool-guard + death-window (report-only, M3-3 P3)  n503=43 mapped_overloaded=13
  PASS [g348r6-ovl-q429]  zero 400 / zero 5xx other / zero conn errors  0 / 0 / 0
  PASS [g348r6-ovl-q429]  S2 engine started (report-only, M3-3 P3)  started=5
  PASS [g348r6-ovl-q429]  leaks 0 / 0 IMA / 0 CUDA-side         0 / 0 / 0
```

MANDATORY DISCLOSURE (v), verbatim from the ruling, for the merge message + ledger alongside
(i)-(iv): "S2 closure scored on banked g348r6-* (shipped TIER_MIB=6394, where all four arms
captured live admit censuses, n200 fill_200=1.0, and leaks=0) rather than negative-P1 r7
(TIER_MIB=4300, where dynamic KV expanded into the freed ~2 GiB before bulk_open, pinning card
free at ~505 MiB and causing 6x OOM deaths before census). The r6-vs-r7 inversion is banked
verbatim as the empirical motivation for M3-3 P3 (bulk-open free-headroom guard)."

Note for the merge author: the calib report line prints dec_ewma_ms=None because the scorer's
census_val regex is integer-anchored and the shipped value is 28.62 (float); report-only line,
zero effect on any binding clause - the raw admit line is quoted above. No merge executed here:
the --no-ff merge / prune / ff-sync / closure sequence belongs to coordination per ruling.
