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

PENDING (chain2: gate1-status.txt).

## Gate 2 — default-unset parity vs 76a2d5ac

PENDING (parity-m3b.out: 2/2 byte-identical, refused/refused_sla/refused_vram 0).

## Gate 3 — needle battery (g348-needle)

PENDING (needles-g348-needle.json: 12/12 recall, 128k leg prompt_tokens >= 120000, zero
OOM/IMA/CUDA/restarts/leaks/NaN).

## Gate 4A — C1..C8 scaling (g348-scale)

PENDING (curve table).

## Gate 4B — overload proof (g348-ovl-calib / -sla / -vram / -q429)

PENDING (flood tables).

## Gate 4C — C4 non-regression (g348-coal, Arm A = frozen g347r5-ctl)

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
- Harness clones (ms01, not repo): m3b_gate1.sh, m3b_build2.sh, m3b_parity.py, m3b_board1.sh,
  m3b_board2.sh, m3b_run.sh, m3b_mkcfg.py, table-m3b.py, m3b_clauses.py, m3b_flood.py,
  m3b_payload_{needle,flood}.sh — each carries its named-change header; the 347 artifacts
  (/var/tmp/hydragen-m3a, /var/tmp/m3a-logs, /var/tmp/opt347*) were read-only.
- m3b_flood.py (scratch tool, not in the authorized 5): closed-loop NON-streaming poster so an
  engine refusal lands as a real HTTP 503 + Retry-After (the rig bench always streams, and the
  wrapper sends SSE headers before the first token, so a streaming refusal cannot show the
  header shape).
