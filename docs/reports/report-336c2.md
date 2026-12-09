# §336-C2 — Tail absorption + skip-prompt-logits + async residency: measurement packet

Branch `feat/tail-and-async-res-336c2` (off `hydragen-v2` @ `dc5b2a0ebd138fa915ba4feea60c16eac7b985be`). Worker session 8478797c. Generated from the run artifacts under `/var/tmp/hydragen-336c2` — no hand-typed numbers.

## 1. What shipped

Three levers, each an `env_bool` default-ON switch resolved once in `CompositionHook::open()`, `=0` restoring the `dc5b2a0e` path byte for byte (rule #4402), plus one housekeeping fix:

| switch | lever |
|---|---|
| `HYDRAGEN_V2_SKIP_PROMPT_LOGITS` | `WindowRow.need_logits`; an emit list in `finish_window` runs `fused_gr_read_multi` + `native_mmvq_il` + the logits copy-out over emitting rows only, and the serve loop skips the D2H + `sample_row` for a prompt cell that is not the prompt's last |
| `HYDRAGEN_V2_BULK_TAIL` | `bulk_prefill(..., snap_at, snap_host)` captures the durable state mid-pass at a page-aligned boundary; the serve loop folds the `rem` (0..63) sub-page prompt tail into the last bulk chunk, so only the prompt's last cell rides a window |
| `HYDRAGEN_V2_RES_ASYNC` | epoch residency H2D moves to a non-blocking copy stream with `ev_res_start_`/`ev_res_done_`; victims evicted at issue, publish by poll at the next `begin_window`; drain barriers at the tier moves and teardown |
| housekeeping | prime-breakdown fires at `fed + 1 == r.prompt_tokens && !r.pr_printed` — one line per bulk-prefilled request (the shipped `>=` re-printed once per decoded token) |

Authorized files touched (exactly 6, zero CMake, zero `engine/src/core/`):

```
engine/include/hydragen/composition.hpp       |  70 +++++++++-
 engine/include/hydragen/residency_service.hpp |  48 +++++++
 engine/src/hydragen/bulk_prefill.cpp          |  73 ++++++++++-
 engine/src/hydragen/composition.cpp           | 149 +++++++++++++++++++---
 engine/src/hydragen/hydragen_v2_serve.cpp     | 157 ++++++++++++++++++++---
 engine/src/hydragen/residency_service.cpp     | 177 ++++++++++++++++++++++++--
 6 files changed, 624 insertions(+), 50 deletions(-)
1ed76c2a [Engine] 336-C2 fix: restore the three shipped residency scrubs, and index the head mix by emit slice
34de23a4 [Engine] 336-C2 fix: ResidencyService::invalidate_at_or_above must not scrub the residency mirror
caf9ea3e [Engine] 336-C2 fix: gate the serve-side prompt-row skip by SKIP_PROMPT_LOGITS, and widen the GDN fast-path row gate to pf_wmma_min_
d7e6082e [Engine] 336-C2 fix: ResidencyService::invalidate_at_or_above takes the residency table by reference - the service does not own it (the hook's res_ is the table), so the scrub could not compile
300d25ee [Engine] 336-C2 core: SKIP_PROMPT_LOGITS emit list, BULK_TAIL mid-chunk snapshot, RES_ASYNC copy-stream publish
```

## 2. Provenance

```
c2     FULL-RC=0 serve=4d803f5ae59471841ece26d01e61f0b9 coretest=a020bc47c9c6bd4cd877617abbdc67af
c2ctl  FULL-RC=0 serve=a9e64636bde3a54fe58df64d3be5f23a coretest=b0857366ed35f67fad873585d8a2ad3c
c2     FULL-RC=0 serve=2c8228bb0cb89b6636c856131a7a2410 coretest=5770bd8a00a2c0be7a4689da6bcff51e
c2ctl  FULL-RC=0 serve=a9e64636bde3a54fe58df64d3be5f23a coretest=b0857366ed35f67fad873585d8a2ad3c
c2     FULL-RC=0 serve=2c8228bb0cb89b6636c856131a7a2410 coretest=5770bd8a00a2c0be7a4689da6bcff51e
c2ctl  FULL-RC=0 serve=a9e64636bde3a54fe58df64d3be5f23a coretest=b0857366ed35f67fad873585d8a2ad3c
c2     FULL-RC=0 serve=2c8228bb0cb89b6636c856131a7a2410 coretest=5770bd8a00a2c0be7a4689da6bcff51e
c2ctl  FULL-RC=0 serve=a9e64636bde3a54fe58df64d3be5f23a coretest=b0857366ed35f67fad873585d8a2ad3c
c2     FULL-RC=0 serve=13db2e93539f53f0167f29bb80232cd2 coretest=743c12667f9c17473e397cf569b518b0
c2     FULL-RC=0 serve=a57abb1c901dd3f349b4d20a9f49ad7f coretest=50f6c2a37bbddaf30f99a8a061b1afcc
c2     FULL-RC=0 serve=a57abb1c901dd3f349b4d20a9f49ad7f coretest=50f6c2a37bbddaf30f99a8a061b1afcc
c2ctl  FULL-RC=0 serve=a9e64636bde3a54fe58df64d3be5f23a coretest=b0857366ed35f67fad873585d8a2ad3c
c2     FULL-RC=0 serve=b5b689c46e8dfc5ff6f106c43f7268f9 coretest=f0ad5489fad9537d47963baf1b0bfadf
c2ctl  FULL-RC=0 serve=a9e64636bde3a54fe58df64d3be5f23a coretest=b0857366ed35f67fad873585d8a2ad3c
cand tree  /var/tmp/hydragen-336c2          = git archive of pushed tip (LF, byte-identical to git show)
ctl tree   /var/tmp/hydragen-336c2ctl  = git archive of dc5b2a0ebd138fa915ba4feea60c16eac7b985be
```

Source md5s recorded by the build (candidate tree): `ch=5b09bb261783ad666ef55e3ba3e1f937`

GATED PAIR (the binaries every clause below was measured on): candidate serve `b5b689c46e8dfc5ff6f106c43f7268f9` / core_test `f0ad5489fad9537d47963baf1b0bfadf`, control serve `a9e64636bde3a54fe58df64d3be5f23a` / core_test `b0857366ed35f67fad873585d8a2ad3c`.  The earlier FULL-RC lines above are superseded builds of the same branch, kept verbatim from the build log.
Tip-vs-tree verification (all six authorized files): `git show <tip>:<path> | md5sum` equals the tree's `md5sum` — 6/6 MATCH, CR=0. The gated binaries therefore come from the pushed tip's bytes verbatim.

## 3. BUILD & UNITS

```
ctest: total=['339'] passed=99 failing=[142, 338]
direct core_test --unit: ('0', '1')
direct-run tail:   ok  OVERLOADED_SLA need=33 free=0 floor=0 est_step_ms=90.0 | [step_executor] | == unit: PASS (0 failures) ==
```

## 4. PARITY HARD GATES (all before any board arm)

```
s_ctl_pin      pin   prompts=4/4 nan=0 secs=47 sha256_T=0da7cce73aabbb0846e70d72c62e42a087c3bb89ddf7d075f337724542ed1707
s_off_pin      pin   prompts=4/4 nan=0 secs=48 sha256_T=0da7cce73aabbb0846e70d72c62e42a087c3bb89ddf7d075f337724542ed1707
s_b1_pin       pin   prompts=4/4 nan=0 secs=48 sha256_T=0da7cce73aabbb0846e70d72c62e42a087c3bb89ddf7d075f337724542ed1707
s_ctl_up       unset prompts=4/4 nan=0 secs=49 sha256_T=beb2313ae991a18ad916774ca17555a6579dd02c6d90b38766f9d1f9c5e77c23
s_off_up       unset prompts=4/4 nan=0 secs=51 sha256_T=beb2313ae991a18ad916774ca17555a6579dd02c6d90b38766f9d1f9c5e77c23
s_b1_up        unset prompts=4/4 nan=0 secs=49 sha256_T=beb2313ae991a18ad916774ca17555a6579dd02c6d90b38766f9d1f9c5e77c23
s_full_pin     pin   prompts=5/5 nan=0 secs=60 sha256_T=a4c8e83200d33d88cfb09e56d6ff4fbab87314148f0da9ba0ca693d5754e1e29
s_full_up      unset prompts=5/5 nan=0 secs=61 sha256_T=b58c96e8e4b6dc650bf99f01304c6adbb7254a3aea5be5d5e4112d96c484946c
```

Clause verdicts, re-evaluated from `logs/parity-336c2.json` with `p336c2_parity.py --verdict-only` (the arms themselves were NOT re-run - the instrument fix costs seconds, not GPU arms):
```
VERDICT-ONLY arms-not-rerun evidence=logs/parity-336c2.json
BANKED-FAMILY pinned: ctl sha256_T=0da7cce73aabbb08 banked=8c14097c925655ef match=False  [informational: the family was banked at 10e9ab46; this ctl is dc5b2a0e, which ships the 336-C1 default-ON levers, so a delta is expected by design.  The binding identity is candidate-all-off == ctl in this harness, clause (a).]
BANKED-FAMILY unset: ctl sha256_T=beb2313ae991a18a banked=5994c3dc0af604fc match=False  [informational: the family was banked at 10e9ab46; this ctl is dc5b2a0e, which ships the 336-C1 default-ON levers, so a delta is expected by design.  The binding identity is candidate-all-off == ctl in this harness, clause (a).]
(a) OFF-identity pinned: PASS sha256_T=0da7cce73aabbb08 vs 0da7cce73aabbb08 nan=0 prompts=4/4
(a) OFF-identity unset: PASS sha256_T=beb2313ae991a18a vs beb2313ae991a18a nan=0 prompts=4/4
(b) SKIP_LOGITS-only pinned: PASS sha256_T=0da7cce73aabbb08 vs 0da7cce73aabbb08 nan=0 prompts=4/4
(b) SKIP_LOGITS-only unset: PASS sha256_T=beb2313ae991a18a vs beb2313ae991a18a nan=0 prompts=4/4
(d) full-candidate pinned: PASS cand nan=0 prompts=5 ctl nan=0 prompts=4 sha256_T=a4c8e83200d33d88 vs 0da7cce73aabbb08
(d) full-candidate unset: PASS cand nan=0 prompts=5 ctl nan=0 prompts=4 sha256_T=b58c96e8e4b6dc65 vs beb2313ae991a18a
EVID s_ctl_pin: c1=hydragen v2 composition: 336-C1 switches - DEC_FAST 1 HIT_TIMING 0 PCIE_STAGED 1 CKPT_STREAM 1 (0 = the 10e9ab46 path) c2=None holdoff=None expert=v2 serve expert: hit 162697 look 176298 rate 92.29% hit_layers 6720 started 6719 overlapped 5621 | pool 886.8 ms over 18240 calls (0.049 ms/call) gpu_hit 161.7 ms | residency epochs 144 swaps 13938 copy 24518.3 MiB counts window 480 bulk 0 (rank window) | pcie entries 6102 groups 5469
EVID s_off_pin: c1=hydragen v2 composition: 336-C1 switches - DEC_FAST 1 HIT_TIMING 0 PCIE_STAGED 1 CKPT_STREAM 1 (0 = the 10e9ab46 path) c2=hydragen v2 composition: 336-C2 switches - SKIP_PROMPT_LOGITS 0 BULK_TAIL 0 RES_ASYNC 0 (0 = the dc5b2a0e path) holdoff=None expert=v2 serve expert: hit 162697 look 176298 rate 92.29% hit_layers 6720 started 6719 overlapped 5620 | pool 873.6 ms over 18240 calls (0.048 ms/call) gpu_hit 143.5 ms | residency epochs 144 swaps 13938 copy 24518.3 MiB counts window 480 bulk 0 (rank window) async 0/0 | pcie entries 6102 groups 5469
EVID s_b1_pin: c1=hydragen v2 composition: 336-C1 switches - DEC_FAST 1 HIT_TIMING 0 PCIE_STAGED 1 CKPT_STREAM 1 (0 = the 10e9ab46 path) c2=hydragen v2 composition: 336-C2 switches - SKIP_PROMPT_LOGITS 1 BULK_TAIL 0 RES_ASYNC 0 (0 = the dc5b2a0e path) holdoff=None expert=v2 serve expert: hit 162697 look 176298 rate 92.29% hit_layers 6720 started 6719 overlapped 5640 | pool 884.2 ms over 18240 calls (0.048 ms/call) gpu_hit 150.4 ms | residency epochs 144 swaps 13938 copy 24518.3 MiB counts window 480 bulk 0 (rank window) async 0/0 | pcie entries 6102 groups 5469
EVID s_full_pin: c1=hydragen v2 composition: 336-C1 switches - DEC_FAST 1 HIT_TIMING 0 PCIE_STAGED 1 CKPT_STREAM 1 (0 = the 10e9ab46 path) c2=hydragen v2 composition: 336-C2 switches - SKIP_PROMPT_LOGITS 1 BULK_TAIL 1 RES_ASYNC 1 (0 = the dc5b2a0e path) holdoff=None expert=v2 serve expert: hit 67280 look 73274 rate 91.82% hit_layers 7680 started 7679 overlapped 6291 | pool 668.5 ms over 7680 calls (0.087 ms/call) gpu_hit 106.2 ms | residency epochs 165 swaps 15215 copy 27025.6 MiB counts window 479 bulk 0 (rank window) async 146/48 | pcie entries 3526 groups 3526
PARITY-OVERALL PASS
```

Harness mutation disclosed: the first `p336c2_parity.py` coded clause (d) as `b.get('prompts_done') == 5`, demanding five completed prompts from the four-prompt control arm, so (d) could never pass whatever the engine did.  Fixed to compare each arm against its own prompt count (candidate FULL arms = 5 prompts, control arms = 4); backup kept as `p336c2_parity.py.pre-dfix`.  The BANKED-FAMILY rows are informational only and now say why: those families were banked at 10e9ab46, while this control is dc5b2a0e shipping the §336-C1 default-ON levers, so a delta there is expected by design; the binding identity clause is (a), candidate-all-off == control in this harness.

Gate (c) — mid-chunk checkpoint byte identity:
```
lot0-pos16704.bin (66314312/66314312 bytes)",
  "state dump parts: slot=0 pos_next=16704 gdn_state=56623104/922a82532d75e982 gdn_conv=4423680/0abaf90d629b2dc6 ple_hist=5242880/beed52b3b982647a idx_state=24624/9c89c6d0c6add840 ple_prev=712,2590 pos_next_field=16704",
  "state dump stats: slot=0 pos_next=16704 gdn_state max=23.5 sum=61900.2551 | gdn_conv max=34.5758591 sum=843010.757 | ple_hist max=14.6342926 sum=25952.4272 | idx_state max=4.25390625 sum=4032.78803"
 ],
 "state_lines": [
  "state dump: site=bulk-end slot=0 boundary=16704 pos_next=16704 bytes=66314312 hash=dc419be314455d68"
 ],
 "prime_lines": []
}
{
 "tag": "snapB_bulk_tail_on",
 "md5": "b5b689c46e8dfc5ff6f106c43f7268f9",
 "env": {
  "HYDRAGEN_V2_SKIP_PROMPT_LOGITS": "1",
  "HYDRAGEN_V2_BULK_TAIL": "1",
  "HYDRAGEN_V2_RES_ASYNC": "1"
 },
 "dumpdir": "/var/tmp/hydragen-336c2/snap-snapB_bulk_tail_on",
 "files": [
  {
   "path": "/var/tmp/hydragen-336c2/snap-snapB_bulk_tail_on/bulk-tail-snap-slot0-pos16704.bin",
   "bytes": 66314312,
   "sha256": "1b8b5dea68b11294b560357afb373d0fd4d40cf9523137a7d2649b2589131e4b"
  }
 ],
 "prompts_done": 1,
 "n_T": 8,
 "nan": 0,
 "dump_lines": [
  "state dump: site=bulk-tail-snap slot=0 boundary=16704 pos_next=16704 bytes=66314312 hash=dc419be314455d68",
  "state dump file: /var/tmp/hydragen-336c2/snap-snapB_bulk_tail_on/bulk-tail-snap-slot0-pos16704.bin (66314312/66314312 bytes)",
  "state dump parts: slot=0 pos_next=16704 gdn_state=56623104/922a82532d75e982 gdn_conv=4423680/0abaf90d629b2dc6 ple_hist=5242880/beed52b3b982647a idx_state=24624/9c89c6d0c6add840 ple_prev=712,2590 pos_next_field=16704",
  "state dump stats: slot=0 pos_next=16704 gdn_state max=23.5 sum=61900.2551 | gdn_conv max=34.5758591 sum=843010.757 | ple_hist max=14.6342926 sum=25952.4272 | idx_state max=4.25390625 sum=4032.78803"
 ],
 "state_lines": [
  "state dump: site=bulk-tail-snap slot=0 boundary=16704 pos_next=16704 bytes=66314312 hash=dc419be314455d68"
 ],
 "prime_lines": []
}
lock-released 336c2-snap
(c) A bulk-end-slot0-pos16704.bin bytes=66314312 sha256=1b8b5dea68b11294b560357afb373d0fd4d40cf9523137a7d2649b2589131e4b
(c) B bulk-tail-snap-slot0-pos16704.bin bytes=66314312 sha256=1b8b5dea68b11294b560357afb373d0fd4d40cf9523137a7d2649b2589131e4b
(c) MID-CHUNK BYTE-IDENTITY: cmp_rc=0 sha256_equal=True bytes_equal=True -> PASS
(c) A engine-digest: state dump: site=bulk-end slot=0 boundary=16704 pos_next=16704 bytes=66314312 hash=dc419be314455d68
(c) B engine-digest: state dump: site=bulk-tail-snap slot=0 boundary=16704 pos_next=16704 bytes=66314312 hash=dc419be314455d68
GATE-C-OVERALL PASS
```

## 4b. Worker analysis of the eight failing clauses

The PRIME request (tok=16763) is instrumented term by term, so the two levers that move it can be
separated without inference.  Both rows are the same request in the same rig, candidate vs control:

```
term        ctl (dc5b2a0e)   cand (3 switches ON)   delta
open                  44.4               43.5        -0.9
chunks              8059.6             9644.7     +1585.1   <- BULK_TAIL cost lands here
ck_save               95.6               63.6       -32.0
close                108.2              116.9        +8.7
tail_win             735.2              106.4      -628.8   <- BULK_TAIL saving lands here
head_emit              0.3                0.7        +0.4
total               8947.6             9912.2      +964.6
bulk_tok            16704            16762       +58
tail_tok                 59                1       -58
```

**BULK_TAIL (lever 2) is mechanically correct and economically wrong as implemented.**  It does what the
gate asked for: the prompt remainder collapses from 59 window rows to 1 (`tail_tok 59 -> 1`), the tail
window falls 735.2 ms -> 106.4 ms, the mid-chunk checkpoint is byte-identical to the shipped save at the
same boundary (gate (c): 66,314,312 bytes, sha256 1b8b5dea..., engine digest dc419be314455d68 on both
sides), and prefix adoption is preserved (p_hits 21 in both arms).  But the 58 absorbed rows add 1,585 ms
to the chunk phase, 2.5x the 629 ms they save.  58 rows cannot cost that much arithmetic; the tail range
runs 1..63 rows, and `gdn_fast` (and every other `mm_native_f16` path) refuses below `pf_wmma_min_` = 64,
so the absorbed range takes the non-tensor-core fallback with a per-layer weight dequant pass.  The fix
direction is to make the absorbed range ride the same fast path - pad it to `pf_wmma_min_` rows, or extend
the last page-multiple chunk by one page and mask the extra cells - not to move the boundary back.

**RES_ASYNC (lever 3) wins the single-stream windows and loses the concurrent one.**  T=1 host 19.85 ->
18.28 ms (-1.57, clause PASS), T=16 host 159.96 -> 159.05 and T16_n 74 -> 43 (both PASS), async commits
3374 / deferred 407 / drains 0.  At C4 the same mechanism costs: T=4 host 47.31 -> 49.50 ms (clause FAIL),
g4_perreq 13.85% -> 22.13%, C4 dec 55.6 -> 47.1, C4 fleet 62.0 -> 54.7, C4 wall 132.1 -> 149.7 s.  The
async arm evicts the victim at issue and publishes the incoming pair only at the next window front, so a
pair that has already been copied is invisible to lookups for up to a window; at 40 concurrent streams
those windows are exactly where the refetches come from, and +8.3 points of PCIe fetch fraction is the
fingerprint.  It also drops the batched pinned staging ring (`use_pin = ... && !amode`), so the copies
themselves get smaller and more numerous.

**SKIP_PROMPT_LOGITS (lever 1) is clean.**  Parity (b) is byte-identical to the control in both postures,
and C1 dec improves 47.0 -> 53.0 (the C1 dec >= ctl clause PASSes).  Nothing in the failing set involves it.

**canary 4/5 on the candidate is a consequence of lever 2, not a corruption.**  BULK_TAIL moves the
prompt's last cell from the window tail into the bulk pass, so the FULL posture's token stream is not the
banked one by construction - which is why parity clause (d) was pre-registered as NaN-only (0 NaN, 5/5
DONE, both postures, PASS) and (a)/(b) carry the identity burden.  The clause as written is still binding,
so it is reported as FAIL with this attribution rather than re-scored.

**What this packet does not claim.**  No merge: 8 of 38 binding clauses fail.  The three levers are
independent env_bool switches, all default ON in this binary, and each is individually switchable, so an
adjudication can keep 1, fix 2, and hold or retire 3 without touching the other two.  Adjudication is the
Architect's call, not mine.

## 5. Gate table (mechanical, from `gate336c2.py`)

```
GATE TABLE §336-C2 cand=c2-a1 ctl=c2ctl
clause                                                                                            result observed  [spec]
BUILD clean (ninja FULL-RC=0, both targets)                                                       PASS   ('0', 'b5b689c46e8dfc5ff6f106c43f7268f9', 'f0ad5489fad9537d47963baf1b0bfadf')  [FULL-RC=0]
UNITS ctest 337/339 with failing set exactly {#142, #338}                                         PASS   total=['339'] failing=[142, 338] passed=('99', '2')  [339 tests, failing exactly {142 ple_parity, 338 cuda_spill_guard}]
UNITS direct hydragen_v2_core_test --unit rc=0 and prints [vram_pool release_free]                PASS   ('0', '1')  [rc=0 and marker present (direct run, not ctest stdout)]
PARITY (a) OFF-identity pinned                                                                    PASS   cand=0da7cce73aabbb08 ctl=0da7cce73aabbb08 nan=0  [sha256_T equal, 0 NaN]
PARITY (a) OFF-identity unset                                                                     PASS   cand=beb2313ae991a18a ctl=beb2313ae991a18a nan=0  [sha256_T equal, 0 NaN]
PARITY (b) SKIP_PROMPT_LOGITS=1 pinned                                                            PASS   cand=0da7cce73aabbb08 ctl=0da7cce73aabbb08 nan=0  [sha256_T equal, 0 NaN]
PARITY (b) SKIP_PROMPT_LOGITS=1 unset                                                             PASS   cand=beb2313ae991a18a ctl=beb2313ae991a18a nan=0  [sha256_T equal, 0 NaN]
PARITY (c) mid-chunk snapshot == shipped save_state at the same boundary                          PASS   A=bulk-end-slot0-pos16704.bin (66314312 B) 1b8b5dea68b11294b560 | B=bulk-tail-snap-slot0-pos16704.bin (66314312 B) 1b8b5dea68b11294b560  [cmp==0 and identical SHA-256]
PARITY (d) full candidate pinned: 0 NaN on the 5-prompt set                                       PASS   nan=0 prompts=5 sha256_T=a4c8e83200d33d88  [0 NaN, 5/5 DONE]
PARITY (d) full candidate unset: 0 NaN on the 5-prompt set                                        PASS   nan=0 prompts=5 sha256_T=b58c96e8e4b6dc65  [0 NaN, 5/5 DONE]
INTEGRITY c2-a1: canary 5/5                                                                       FAIL   4/5  [5/5]
INTEGRITY c2-a1: c1_fill 1.00 and c4_fill 1.00                                                    PASS   c1 1.00 c4 1.00  [1.00 / 1.00]
INTEGRITY c2-a1: verify_mismatch 0                                                                PASS   checked=207 mismatch=0  [0]
INTEGRITY c2-a1: oom 0 warn_2065 0 leaks 0 cross_leaks 0 double_gives 0 plan_rejects 0 refused 0  PASS   {'oom_lines': 0, 'warn_2065': 0, 'leaks': 0, 'cross_leaks': 0, 'plan_rejects': 0, 'refused': 0, 'double_gives': 0}  [all zero]
INTEGRITY c2-a1: live_slots_min >= 3250                                                           PASS   3318 [returned-tier-tail-min(n=16)]  [>=3250]
INTEGRITY c2-a1: elasticity grow-back intact (releases>0, tier grows back)                        PASS   releases=121 grow_n=2 grown=[]  [releases>0 and grow-back fires]
INTEGRITY c2-a1: p_hits >= 21 (the 16,704 mid-chunk snapshot preserves full prefix adoption)      PASS   p_hits=21 saves=186 entries=36  [>=21]
INTEGRITY c2ctl: canary 5/5                                                                       PASS   5/5  [5/5]
INTEGRITY c2ctl: c1_fill 1.00 and c4_fill 1.00                                                    PASS   c1 1.00 c4 1.00  [1.00 / 1.00]
INTEGRITY c2ctl: verify_mismatch 0                                                                PASS   checked=244 mismatch=0  [0]
INTEGRITY c2ctl: oom 0 warn_2065 0 leaks 0 cross_leaks 0 double_gives 0 plan_rejects 0 refused 0  PASS   {'oom_lines': 0, 'warn_2065': 0, 'leaks': 0, 'cross_leaks': 0, 'plan_rejects': 0, 'refused': 0, 'double_gives': 0}  [all zero]
INTEGRITY c2ctl: live_slots_min >= 3250                                                           PASS   3345 [returned-tier-tail-min(n=16)]  [>=3250]
INTEGRITY c2ctl: elasticity grow-back intact (releases>0, tier grows back)                        PASS   releases=120 grow_n=2 grown=[]  [releases>0 and grow-back fires]
INTEGRITY c2ctl: p_hits >= 21 (the 16,704 mid-chunk snapshot preserves full prefix adoption)      PASS   p_hits=21 saves=186 entries=36  [>=21]
MECHANISM prime-breakdown prints ONCE per bulk-prefilled request                                  PASS   cand requests=16 max-lines-per-request=1 (lines=16); ctl lines=7685 max-per-request=512 [the shipped re-print storm]  [max lines per request == 1]
MECHANISM PRIME tail_tok == 1                                                                     PASS   tok=16763 bulk_tok=16762 tail_tok=1 (ctl tail_tok=59)  [==1 (the last prompt cell rides the bulk pass)]
MECHANISM PRIME tail_win <= 100 ms (from 743.5)                                                   FAIL   cand tok=16763 [tok==16763] tail_win=106.4 ms (ctl tok=16763 tail_win=735.2 ms)  [<=100]
MECHANISM T16_n <= 48 AND <= ctl - 15 (from 66)                                                   PASS   cand 43 ctl 74  [<=48 and <= ctl-15]
MECHANISM T16_host < ctl                                                                          PASS   cand 159.05 ms ctl 159.96 ms  [< ctl]
MECHANISM RES_ASYNC async_commits > 0                                                             PASS   commits=3374 deferred=407 drains=0  [>0]
MECHANISM RES_ASYNC T=4 host <= ctl - 1.0 ms                                                      FAIL   cand 49.50 ms ctl 47.31 ms (delta 2.19)  [<= ctl-1.0]
MECHANISM RES_ASYNC T=1 host <= ctl - 0.8 ms                                                      PASS   cand 18.28 ms ctl 19.85 ms (delta -1.57)  [<= ctl-0.8]
SPEED PRIME >= 2,000 tok/s                                                                        FAIL   cand 1686.5 ctl 1867.5  [>=2000]
SPEED C4 wall <= 122.0 s                                                                          FAIL   cand 149.7 s ctl 132.1 s  [<=122.0]
SPEED C4 dec >= 62.0                                                                              FAIL   cand 47.1 ctl 55.6  [>=62.0]
SPEED C4 fleet >= 66.5                                                                            FAIL   cand 54.7 ctl 62.0  [>=66.5]
SPEED g4_perreq <= 12.0%                                                                          FAIL   cand 22.13 pct ctl 13.85 pct  [<=12.0]
SPEED C1 dec >= ctl                                                                               PASS   cand 53.0 ctl 47.0  [>= ctl]

FAILS=8 / 38 BINDING clauses

-- scoreboard (cand vs paired dc5b2a0e ctl) --
field               c2-a1           c2ctl           
prime_toks          16763           16763           
prime_tps           1686.5          1867.5          
prime_ttft          9939.0          8976.0          
c1_dec              53.0            47.0            
c1_fleet            40.8            40.2            
c1_wall             50.1            50.9            
c4_dec              47.1            55.6            
c4_fleet            54.7            62.0            
c4_wall             149.7           132.1           
c4_ttftT1           4417.0          4914.0          
c4_ttftT1_p95       6066.0          6687.0          
g4_perreq           22.13           13.85           
g4_gap_ms           119907          67055           
expert_rate         90.02           89.46           
churn_mib           99113.0         108589.0        
swaps               58500           64527           
epochs              4177            4185            
bulk_tps            854.6           1399.7          
bulk_rows           47207           42304           
bulk_wall           55241.9         30222.7         
chunks              34              18              
windows             4159            4167            
mean_win            33.57           34.53           
restore_slots_min   None            None            
slots               3792            3792            
canary              4/5             5/5             
c1_fill             1.00            1.00            
c4_fill             1.00            1.00            
p_hits              21              21              
p_saves             186             186             
p_cells             393024          395200          
p_entries           36              36              
verify_checked      207             244             
verify_mismatch     0               0               
leaks               0               0               
cross_leaks         0               0               
spin                0               0               
refused             0               0               
plan_rejects        0               0               
oom_lines           0               0               
warn_2065           0               0               
async_commits       3374            None            
async_deferred      407             None            
drain_n             0               0               
prime_n             16              7685            
prime_tok           16763           16763           
prime_bulk_tok      16762           16704           
prime_tail_tok      1               59              
prime_tail_win      106.4           735.2           
prime_total_ms      9912.2          8947.6          
ck_saves_ms         1472            1788            
ck_per              7.9             9.6             
ck_loads_ms         61              61              
ck_loads_per        2.6             2.6             
double_gives        0               0               
releases            121             120             
grow_n              2               2               
hist                {1: 2064, 4: 2005, 7: 1, 16: 43, 2: 14, 3: 25, 5: 3, 10: 2, 15: 2}{1: 2058, 4: 1978, 7: 4, 11: 2, 16: 74, 5: 4, 8: 2, 2: 7, 3: 27, 10: 3, 15: 4, 6: 1, 13: 1, 9: 2}
hist_ms             {1: 18.28, 4: 49.5, 7: 81.04, 16: 159.05, 2: 29.73, 3: 37.18, 5: 50.24, 10: 104.24, 15: 142.63}{1: 19.85, 4: 47.31, 7: 73.88, 11: 97.25, 16: 159.96, 5: 55.14, 8: 73.37, 2: 31.51, 3: 37.82, 10: 101.61, 15: 147.33, 6: 76.51, 13: 128.83, 9: 97.79}
hist_pool           {1: 2.77, 4: 18.64, 7: 18.82, 16: 65.98, 2: 8.89, 3: 12.41, 5: 15.18, 10: 39.09, 15: 57.79}{1: 4.54, 4: 17.3, 7: 28.91, 11: 31.31, 16: 69.2, 5: 20.67, 8: 27.17, 2: 10.8, 3: 12.65, 10: 37.16, 15: 62.2, 6: 31.98, 13: 50.99, 9: 38.7}
hist_gpu            {1: 18.09, 4: 48.26, 7: 54.55, 16: 150.98, 2: 29.18, 3: 36.54, 5: 47.81, 10: 97.63, 15: 135.27}{1: 20.31, 4: 46.95, 7: 80.77, 11: 98.82, 16: 166.06, 5: 59.12, 8: 82.74, 2: 31.34, 3: 37.53, 10: 98.83, 15: 145.21, 6: 74.7, 13: 128.89, 9: 107.55}

-- verbatim diagnostic lines --
  c2-a1    c2sw    hydragen v2 composition: 336-C2 switches - SKIP_PROMPT_LOGITS 1 BULK_TAIL 1 RES_ASYNC 1 (0 = the dc5b2a0e path)
           c1sw    hydragen v2 composition: 336-C1 switches - DEC_FAST 1 HIT_TIMING 0 PCIE_STAGED 1 CKPT_STREAM 1 (0 = the 10e9ab46 path)
           expert  v2 serve expert: hit 4382479 look 4868470 rate 90.02% hit_layers 199632 started 199628 overlapped 187110 | pool 46621.9 ms over 525456 calls (0.089 ms/call) gpu_hit 1605.2 ms | residency epochs 4177 swaps 58500 copy 99113.1 MiB counts window 240 bulk 0 (rank window) async 3374/407 | pcie entries 386090 groups 373792
           pool    v2 serve vram pool: chunk 2.00 MiB budget 3206 minted 343 free 7 kv 336 state 0 cache 0 takes 1072 gives 736 double_gives 0 refused_floor 0 refused_budget 0 releases 121
           ckpt    v2 tele ckpt: saves 1472 ms 7.9 | loads 61 ms 2.6
           tele-T1 v2 tele T=1 n=2064 host 18.28 gpu 18.09 pool 2.77 ms/window
           tele-T4 v2 tele T=4 n=2005 host 49.50 gpu 48.26 pool 18.64 ms/window
           tele-T16 v2 tele T=16 n=43 host 159.05 gpu 150.98 pool 65.98 ms/window
  c2ctl    c2sw    None
           c1sw    hydragen v2 composition: 336-C1 switches - DEC_FAST 1 HIT_TIMING 0 PCIE_STAGED 1 CKPT_STREAM 1 (0 = the 10e9ab46 path)
           expert  v2 serve expert: hit 4556899 look 5093864 rate 89.46% hit_layers 200016 started 200013 overlapped 178948 | pool 49931.4 ms over 550176 calls (0.091 ms/call) gpu_hit 2698.5 ms | residency epochs 4185 swaps 64527 copy 108589.4 MiB counts window 240 bulk 0 (rank window) | pcie entries 407896 groups 386176
           pool    v2 serve vram pool: chunk 2.00 MiB budget 3206 minted 344 free 8 kv 336 state 0 cache 0 takes 1072 gives 736 double_gives 0 refused_floor 0 refused_budget 0 releases 120
           ckpt    v2 tele ckpt: saves 1788 ms 9.6 | loads 61 ms 2.6
           tele-T1 v2 tele T=1 n=2058 host 19.85 gpu 20.31 pool 4.54 ms/window
           tele-T4 v2 tele T=4 n=1978 host 47.31 gpu 46.95 pool 17.30 ms/window
           tele-T16 v2 tele T=16 n=74 host 159.96 gpu 166.06 pool 69.20 ms/window
-- prime-breakdown lines (cand, all) --
  v2 tele prime-breakdown: tok=16763 bulk_tok=16762 tail_tok=1 | open=43.5 chunks=9644.7 ck_save=63.6 close=116.9 tail_win=106.4 head_emit=0.7 total=9912.2
  v2 tele prime-breakdown: tok=19013 bulk_tok=1668 tail_tok=1 | open=11.2 chunks=3122.7 ck_save=0.3 close=16.5 tail_win=94.3 head_emit=0.5 total=3245.2
  v2 tele prime-breakdown: tok=22375 bulk_tok=3366 tail_tok=1 | open=18.6 chunks=3336.9 ck_save=0.2 close=38.2 tail_win=93.0 head_emit=0.6 total=3487.3
  v2 tele prime-breakdown: tok=24746 bulk_tok=2409 tail_tok=1 | open=16.8 chunks=3138.3 ck_save=0.3 close=21.9 tail_win=93.9 head_emit=0.5 total=3271.5
  v2 tele prime-breakdown: tok=18820 bulk_tok=1539 tail_tok=1 | open=10.0 chunks=3109.9 ck_save=0.3 close=6.3 tail_win=138.8 head_emit=0.5 total=3265.5
  v2 tele prime-breakdown: tok=18985 bulk_tok=1640 tail_tok=1 | open=9.5 chunks=3127.9 ck_save=0.3 close=6.9 tail_win=141.2 head_emit=0.6 total=3286.0
  v2 tele prime-breakdown: tok=18930 bulk_tok=1585 tail_tok=1 | open=10.2 chunks=3104.2 ck_save=0.3 close=7.9 tail_win=144.0 head_emit=0.6 total=3266.9
  v2 tele prime-breakdown: tok=18843 bulk_tok=1562 tail_tok=1 | open=9.0 chunks=3109.4 ck_save=0.3 close=5.9 tail_win=122.7 head_emit=0.6 total=3247.6
  v2 tele prime-breakdown: tok=21702 bulk_tok=2373 tail_tok=1 | open=14.0 chunks=3149.5 ck_save=0.3 close=22.7 tail_win=128.8 head_emit=0.5 total=3315.5
  v2 tele prime-breakdown: tok=21994 bulk_tok=3049 tail_tok=1 | open=17.8 chunks=3257.3 ck_save=11.0 close=36.8 tail_win=134.0 head_emit=0.5 total=3446.4
  v2 tele prime-breakdown: tok=21949 bulk_tok=3068 tail_tok=1 | open=18.1 chunks=3269.3 ck_save=0.4 close=37.4 tail_win=132.0 head_emit=0.5 total=3457.2
  v2 tele prime-breakdown: tok=21725 bulk_tok=2396 tail_tok=1 | open=12.7 chunks=3173.6 ck_save=21.4 close=23.6 tail_win=131.5 head_emit=0.6 total=3342.1
  v2 tele prime-breakdown: tok=23209 bulk_tok=1000 tail_tok=1 | open=7.3 chunks=3115.9 ck_save=10.9 close=4.5 tail_win=112.4 head_emit=0.5 total=3240.6
  v2 tele prime-breakdown: tok=23555 bulk_tok=1090 tail_tok=1 | open=6.7 chunks=3090.9 ck_save=0.3 close=4.8 tail_win=123.4 head_emit=0.5 total=3226.3
  v2 tele prime-breakdown: tok=23496 bulk_tok=1607 tail_tok=1 | open=10.4 chunks=3132.2 ck_save=20.3 close=15.9 tail_win=123.1 head_emit=0.5 total=3282.1
  v2 tele prime-breakdown: tok=23790 bulk_tok=2093 tail_tok=1 | open=11.8 chunks=3163.0 ck_save=0.4 close=18.4 tail_win=113.9 head_emit=0.5 total=3307.6
-- prime-breakdown lines (ctl): 7685 lines, 16 distinct tok values [the shipped re-print storm: one line per DECODED token, not per request] --
  v2 tele prime-breakdown: tok=16763 bulk_tok=16704 tail_tok=59 | open=44.4 chunks=8059.6 ck_save=95.6 close=108.2 tail_win=735.2 head_emit=0.3 total=8947.6
  v2 tele prime-breakdown: tok=16763 bulk_tok=16704 tail_tok=59 | open=44.4 chunks=8059.6 ck_save=95.6 close=108.2 tail_win=755.3 head_emit=0.6 total=8968.1
  v2 tele prime-breakdown: tok=16763 bulk_tok=16704 tail_tok=59 | open=44.4 chunks=8059.6 ck_save=95.6 close=108.2 tail_win=776.0 head_emit=0.9 total=8989.1
  v2 tele prime-breakdown: tok=16763 bulk_tok=16704 tail_tok=59 | open=44.4 chunks=8059.6 ck_save=95.6 close=108.2 tail_win=795.1 head_emit=1.2 total=9008.5
  v2 tele prime-breakdown: tok=16763 bulk_tok=16704 tail_tok=59 | open=44.4 chunks=8059.6 ck_save=95.6 close=108.2 tail_win=814.0 head_emit=1.5 total=9027.7
  v2 tele prime-breakdown: tok=19013 bulk_tok=1664 tail_tok=5 | open=10.3 chunks=1586.0 ck_save=2.8 close=16.6 tail_win=151.1 head_emit=0.3 total=1764.2
  ... 7679 more (suppressed; the count is the evidence)
  ctl PRIME row: tok=16763 bulk_tok=16704 tail_tok=59 tail_win=735.2 total=8947.6
```

## 6. Board harness record

```

```

## 7. Chain status lines

```
[336c2] BUILD cand=0 2026-12-09T05:09:29Z ctl=0 2026-12-09T05:09:30Z serve=2c8228bb0cb89b6636c856131a7a2410 ctl_serve= coretest=5770bd8a00a2c0be7a4689da6bcff51e ctl_coretest= 2026-12-09T05:09:30Z
[336c2] BUILD-FAIL -> hard stop 2026-12-09T05:09:30Z
[336c2] SENTINEL FAIL-CHAIN-336C2-BUILD 2026-12-09T05:09:30Z
[336c2] DONE-CHAIN FAIL-CHAIN-336C2-BUILD 2026-12-09T05:09:30Z
[336c2] BUILD cand=0 ctl=0 serve=2c8228bb0cb89b6636c856131a7a2410 ctl_serve=a9e64636bde3a54fe58df64d3be5f23a coretest=5770bd8a00a2c0be7a4689da6bcff51e ctl_coretest=b0857366ed35f67fad873585d8a2ad3c 2026-12-09T05:14:39Z
[336c2] lock-taken 336c2-units serve=2c8228bb0cb89b6636c856131a7a2410 coretest=5770bd8a00a2c0be7a4689da6bcff51e 2026-12-09T05:14:39Z
[336c2] UNITS-RC=8 99% tests passed, 2 tests failed out of 339  2026-12-09T05:36:24Z
[336c2] failing=Test #142: Test #338:  2026-12-09T05:36:24Z
[336c2] core_unit=0 2026-12-09T05:36:24Z
[336c2] UNIT-DIRECT-RC=0 release_free=1 nan=0 tail=[step_executor]|== unit: PASS (0 failures) ==| 2026-12-09T05:36:24Z
[336c2] lock-released 336c2-units 2026-12-09T05:36:24Z
[336c2] UNITS-STEP-RC=8 [336c2] UNITS-RC=8 99% tests passed, 2 tests failed out of 339  2026-12-09T05:36:24Z [336c2] UNIT-DIRECT-RC=0 release_free=1 nan=0 tail=[step_executor]|== unit: PASS (0 failures) ==| 2026-12-09T05:36:24Z 2026-12-09T05:36:24Z
[336c2] LOCK-TAKE 336c2-parity 2026-12-09T05:36:24Z
[336c2] PARITY-FAIL (a/b/d) -> hard stop before the board 2026-12-09T05:43:34Z
[336c2] SENTINEL FAIL-CHAIN-336C2-PARITY 2026-12-09T05:43:34Z
[336c2] DONE-CHAIN FAIL-CHAIN-336C2-PARITY 2026-12-09T05:43:34Z
[336c2] BUILD cand=0 ctl=0 serve=2c8228bb0cb89b6636c856131a7a2410 ctl_serve=a9e64636bde3a54fe58df64d3be5f23a coretest=5770bd8a00a2c0be7a4689da6bcff51e ctl_coretest=b0857366ed35f67fad873585d8a2ad3c 2026-12-09T05:43:48Z
[336c2] lock-taken 336c2-units serve=2c8228bb0cb89b6636c856131a7a2410 coretest=5770bd8a00a2c0be7a4689da6bcff51e 2026-12-09T05:43:48Z
[336c2] UNITS-RC=8 99% tests passed, 2 tests failed out of 339  2026-12-09T06:05:34Z
[336c2] failing=Test #142: Test #338:  2026-12-09T06:05:34Z
[336c2] core_unit=0 2026-12-09T06:05:34Z
[336c2] UNIT-DIRECT-RC=0 release_free=1 nan=0 tail=[step_executor]|== unit: PASS (0 failures) ==| 2026-12-09T06:05:34Z
[336c2] lock-released 336c2-units 2026-12-09T06:05:34Z
[336c2] UNITS-STEP-RC=8 [336c2] UNITS-RC=8 99% tests passed, 2 tests failed out of 339  2026-12-09T06:05:34Z [336c2] UNIT-DIRECT-RC=0 release_free=1 nan=0 tail=[step_executor]|== unit: PASS (0 failures) ==| 2026-12-09T06:05:34Z 2026-12-09T06:05:34Z
[336c2] PARITY-RC=1 PARITY-OVERALL FAIL 2026-12-09T06:11:46Z
[336c2] PARITY-FAIL (a/b/d) -> hard stop before the board 2026-12-09T06:11:46Z
[336c2] SENTINEL FAIL-CHAIN-336C2-PARITY 2026-12-09T06:11:46Z
[336c2] DONE-CHAIN FAIL-CHAIN-336C2-PARITY 2026-12-09T06:11:46Z
[336c2] BUILD cand=0 ctl=0 serve=a57abb1c901dd3f349b4d20a9f49ad7f ctl_serve=a9e64636bde3a54fe58df64d3be5f23a coretest=50f6c2a37bbddaf30f99a8a061b1afcc ctl_coretest=b0857366ed35f67fad873585d8a2ad3c 2026-12-09T06:42:43Z
[336c2] lock-taken 336c2-units serve=a57abb1c901dd3f349b4d20a9f49ad7f coretest=50f6c2a37bbddaf30f99a8a061b1afcc 2026-12-09T06:42:44Z
[336c2] UNITS-RC=8 99% tests passed, 2 tests failed out of 339  2026-12-09T07:04:28Z
[336c2] failing=Test #142: Test #338:  2026-12-09T07:04:28Z
[336c2] core_unit=1 2026-12-09T07:04:28Z
[336c2] UNIT-DIRECT-RC=0 release_free=1 nan=0 tail=[step_executor]|== unit: PASS (0 failures) ==| 2026-12-09T07:04:28Z
[336c2] lock-released 336c2-units 2026-12-09T07:04:28Z
[336c2] UNITS-STEP-RC=8 [336c2] UNITS-RC=8 99% tests passed, 2 tests failed out of 339  2026-12-09T07:04:28Z [336c2] UNIT-DIRECT-RC=0 release_free=1 nan=0 tail=[step_executor]|== unit: PASS (0 failures) ==| 2026-12-09T07:04:28Z 2026-12-09T07:04:28Z
[336c2] PARITY-RC=1 PARITY-OVERALL FAIL 2026-12-09T07:10:01Z
[336c2] PARITY-FAIL (a/b/d) -> hard stop before the board 2026-12-09T07:10:01Z
[336c2] SENTINEL FAIL-CHAIN-336C2-PARITY 2026-12-09T07:10:01Z
[336c2] DONE-CHAIN FAIL-CHAIN-336C2-PARITY 2026-12-09T07:10:01Z
[336c2] BUILD cand=0 ctl=0 serve=b5b689c46e8dfc5ff6f106c43f7268f9 ctl_serve=a9e64636bde3a54fe58df64d3be5f23a coretest=f0ad5489fad9537d47963baf1b0bfadf ctl_coretest=b0857366ed35f67fad873585d8a2ad3c 2026-12-09T07:23:54Z
[336c2] lock-taken 336c2-units serve=b5b689c46e8dfc5ff6f106c43f7268f9 coretest=f0ad5489fad9537d47963baf1b0bfadf 2026-12-09T07:23:55Z
[336c2] UNITS-RC=8 99% tests passed, 2 tests failed out of 339  2026-12-09T07:45:37Z
[336c2] failing=Test #142: Test #338:  2026-12-09T07:45:37Z
[336c2] core_unit=1 2026-12-09T07:45:37Z
[336c2] UNIT-DIRECT-RC=0 release_free=1 nan=0 tail=[step_executor]|== unit: PASS (0 failures) ==| 2026-12-09T07:45:37Z
[336c2] lock-released 336c2-units 2026-12-09T07:45:37Z
[336c2] UNITS-STEP-RC=8 [336c2] UNITS-RC=8 99% tests passed, 2 tests failed out of 339  2026-12-09T07:45:37Z [336c2] UNIT-DIRECT-RC=0 release_free=1 nan=0 tail=[step_executor]|== unit: PASS (0 failures) ==| 2026-12-09T07:45:37Z 2026-12-09T07:45:37Z
[336c2] PARITY-RC=1 PARITY-OVERALL FAIL 2026-12-09T07:52:34Z
[336c2] PARITY-FAIL (a/b/d) -> hard stop before the board 2026-12-09T07:52:34Z
[336c2] SENTINEL FAIL-CHAIN-336C2-PARITY 2026-12-09T07:52:34Z
[336c2] DONE-CHAIN FAIL-CHAIN-336C2-PARITY 2026-12-09T07:52:34Z
[336c2] PARITY-VERDICT-RC=0 BANKED-FAMILY pinned: ctl sha256_T=0da7cce73aabbb08 banked=8c14097c925655ef match=False  [informational: the family was banked at 10e9ab46; this ctl is dc5b2a0e, which ships the 336-C1 default-ON levers, so a delta is expected by design.  The binding identity is candidate-all-off == ctl in this harness, clause (a).] BANKED-FAMILY unset: ctl sha256_T=beb2313ae991a18a banked=5994c3dc0af604fc match=F 2026-12-09T08:03:09Z
[336c2] SNAP-RC=0 GATE-C-OVERALL PASS 2026-12-09T08:04:13Z
[336c2] BOARD-RC=0 DONE-BOARD-336C2 2026-12-09T08:14:15Z
[336c2] GATE-RC=0 FAILS=12 / 38 BINDING clauses 2026-12-09T08:14:15Z
[336c2] GATE-FAIL-PRESENT -> hard stop, no merge (report carries the table) 2026-12-09T08:14:15Z
[336c2] SENTINEL DONE-CHAIN-336C2-GATEFAIL 2026-12-09T08:14:15Z
[336c2] DONE-CHAIN DONE-CHAIN-336C2-GATEFAIL 2026-12-09T08:14:15Z
```

## 8. Harness mutations (disclosed verbatim)

New files in the 336c2 tree only; the `/var/tmp/hydragen-336c1` templates were read, never written:

```

```

Two chain-script bugs were fixed mid-run and are disclosed verbatim: the build-rc extraction `sed 's/.*rc=//'` kept the timestamp and produced a false BUILD-FAIL, and the ctl binary md5 paths pointed at `$T/build-c2ctl` instead of `/var/tmp/hydragen-336c2ctl/build-c2ctl`. Both fixed in `chain336c2.sh` before the parity leg; no measurement was taken under the buggy version.

