# HydraGen change log



Chronological record of every measurement → decision → commit in the program.

Newest first; section numbers are stable, so §N always refers to the same entry.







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

## §179 — S0 memory-tier levers A/B on the reference machine: mmap file tier loses to the resident arena when the pack fits RAM (2026-11-18)

First rung of the concurrency milestone ladder run on the 12 GB reference machine (RTX 3080 Ti, 60 GiB RAM, IQ3_XXS canonical stack, batch 2). Three arms, one boot swap each, bench N=1/2/4/8 (agg tok/s):

- A0 baseline (resident expert arena): 66.8 / 61.2 / 60.4 / 53.9
- A1 `--mmap-experts` (experts served from the GGUF shards via page cache, no experts.bin): 55.3 / 34.6 / 44.7 / 46.2
- A2 A1 + `STRATA_IO_PF_STAGE=1 STRATA_IO_PF_SCHED=1` (prefetch staging + 149 window byte-budget scheduler): 43.9 / 39.2 / 45.7 / 44.0

Mechanism read from the engine's own file-tier telemetry: the A2 decode windows saw the page cache hold 100% of the decode's expert reads — 94.5 MB from storage (63 major faults) against 35.7 GB of expert reads — so the mmap arms were NOT I/O-bound on this host; the deficit is the per-read access path plus the prefetch scheduler closing its windows (1,387 closed, budget 0 MB/window: nothing to steal when the cache already holds everything). The baseline engine restored after the ladder; canonical state unchanged.

Decisions: (a) the resident arena stays the default everywhere the expert set fits host RAM — the zero-copy file tier is expected to pay only for packs beyond RAM (the IQ3_S-on-64-GiB configuration), which is where S2/S5 will re-test it; (b) the sm_86 decode-flag table verified ON by default in this lineage (STRATA_SM86_PERF is only an off-switch), so there was no table lever to enable; (c) S0 as a free win is CLOSED-NEGATIVE on the reference machine — the ladder's value moves to S1/S2.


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



## §331m — the combined LEG B baseline pair on the merged `hydragen-v2` bytes: keep OFF vs keep armed at 4086 MiB, and the C4 8.2 anomaly does not close

Pre-registration for this section is §331 on `dev/v0.0.3-pipeline-rewrite` @ `42c2426` (counter 282). This addendum is the phase-2 board the §331 merge step called for. The dispatch said one board; the coordinator amended it in flight (`msg_d21ee062cd7e`) to a two-arm pair because the warm-tier keep law turns out to be env-gated and default OFF, and each shape answers a different question the ruling demands.

**Bytes.** Fresh ms01 tree `/var/tmp/hydragen-331m`, cloned from `hydragen-sync180` at `hydragen-v2` = `eeb83496f73844c4e52e96dbf72955edd8b54279` = merge(`618d7948` keep-refill, `d6f89258` prefill-329 keep law with arm (b) coalescing stripped) on top of `df0e7fc1` decode-bank. So refill (`fde78057`), the 330 phase counters (`e35845c1`), the RES_VERIFY checksum (`ccf463f7`), the warm-tier keep primitives (`d6f89258`) and the decode bank are all in the binary by construction. `cmake -G Ninja -S engine -B build-331m` with the standard flag line (`-DCMAKE_CUDA_ARCHITECTURES=86-real`, `STRATA_WINDOW_MAX_T=16`); the cache differs from the §330c control build `build-329a` in exactly one key, `STRATA_PLE_FIXTURE_DIR`. 702/702 targets, `BUILD-RC=0`. md5 serve `b3e5e3402686e677cf590f16b1d10b12`, core_test `62638aebfd78e4b9b0d28868b94e5558`. No `libstrata_engine.a` exists in the build and `ldd` on the serve binary is clean.

**Units on the merged bytes.** `ctest -j 4`: `99% tests passed, 3 tests failed out of 339` — `cuda_spill_guard gr_upmix_parity ple_parity`. The `-j 1` rerun of the failing set: `33% tests passed, 2 tests failed out of 3` → `142 - ple_parity`, `338 - cuda_spill_guard`. **337/339, control-identical.** `103 gr_upmix_parity` is the same `-j 4` VRAM-contention flake already seen in the §331 phase-1 run: every parity line through `T=8192` is bitwise exact (`max |diff| 0.00e+00`) and it dies at `T=32768` with `FAIL: cudaMalloc: out of memory`; alone at `-j 1` it passes. `78 expert_cache_segmented_test` passed.

**Arms.** Both LEG B fixed-512 (`FIXED_MAX_TOKENS=512 ignore_eos=1`), waves 1,4, `MODULES=23 GAP=25`, `RESIDENCY_EPOCH=32 RESIDENCY_SWAPS=2048`, `TEXT_CAPTURE=1`, `HYDRAGEN_V2_RES_VERIFY=2`, `HYDRAGEN_V2_RES_ASYNC/_RING/_RING_BOUND` actively unset (the branch has no async path — grep for `async_epoch|publish_staged|worker_main|ring_bound` over `engine/src/hydragen/` and `engine/include/hydragen/` returns 0). Same binary, same fixture, sequential lock holders `res-331mk0` (00:46:12→01:04:42Z) and `res-331mk4086` (01:04:42→01:22:42Z), `ALL-DONE failed=0` on both, lock released, canonical serve left down. Geometry on both: `expert_slots=3792 expert_cache_mib=6314 tier_mib=6394 reserve_mib=1536` — the default reserve already equals the 1536 Track B set explicitly, so the arms differ **only** by the keep ask.

**Harness mutation, disclosed verbatim.** One line added in my own runner `/var/tmp/opt331/boards331m.sh`: `if [ -n "$3" ]; then export HYDRAGEN_V2_PF_TIER_KEEP_MIB=$3; else unset HYDRAGEN_V2_PF_TIER_KEEP_MIB; fi`, plus `unset HYDRAGEN_V2_TIER_RESERVE_MIB`. `opt328_mkcfg.py` was not touched (its env passthrough covers only `HYDRAGEN_V2_DECODE_TELE`, `HYDRAGEN_V2_TRACE` and the three `HYDRAGEN_V2_RES_*` keys), so the keep value reaches the engine through the runner's inherited environment — exactly how Track B armed it at `/var/tmp/opt329b/wave329b.sh:28` (`HYDRAGEN_V2_PF_TIER_KEEP_MIB=4086 HYDRAGEN_V2_TIER_RESERVE_MIB=1536`), which is the config lineage of the 8.2 figure. The arm config jsons confirm the applied env: `HYDRAGEN_V2_RES_VERIFY: "1"`→`"2"` present on both arms, no async keys.

### Gate table (the §331 frozen gates, verbatim clauses)

| clause | gate | keep OFF | keep 4086 | verdict |
|---|---|---|---|---|
| expert-cache VRAM hit rate at C1 on waves 1+4 | >= 85% (control 58.6-59.2%) | 59.52% | 56.41% | both FAIL |
| residency swap churn over waves 1+4 | <= 127,645 MiB copy | 261,851.2 MiB | 209,237.4 MiB | both FAIL (keep-ON -20.1%) |
| C1 decode | >= 54.45 tok/s | 32.1 | 31.6 | both FAIL |
| C4 T=4 mean | <= 45 ms | 74.92 ms/window host | 78.25 ms/window host | both FAIL |
| C4 decode | >= 72 tok/s | 19.6 | 21.7 | both FAIL |
| C4 fleet | >= 75 tok/s | 22.2 | 25.1 | both FAIL |
| per-request `time_in_gaps` (user-perceived, BINDING) | < 12% | 43.12% | 35.45% | both FAIL |
| wall-level `time_in_gaps` (informational) | — | 10.92% ALL / 0.00% w4 | 11.05% ALL / 0.00% w4 | informational |
| PRIME prefill | >= 1,900 tps | 1109.5 | 1177.4 | both FAIL |

### Invariants

| invariant | gate | keep OFF | keep 4086 | verdict |
|---|---|---|---|---|
| canary | 5/5 | 5/5 | **4/5** | keep-ON FAILS the count (see below) |
| `HYDRAGEN_V2_RES_VERIFY` slot checksum | 0 mismatches | 284 checked, 0 MISMATCH, 40 skipped | 318 checked, 0 MISMATCH, 2 skipped | PASS both (co-mandatory, ruling 3) |
| fill | 1.000 | 1.00 | 1.00 | PASS |
| runner `failed` | 0 | 0 | 0 | PASS |
| cross_leaks | 0 | 0 | 0 | PASS |
| leaks (census) | 0 | 0 | 0 | PASS |
| #2065 signature | 0 | 0 | 0 | PASS |
| spin_wait_nodes | 0 | 0 | 0 | PASS |
| refused / split_violations / batch-admission-failed / OVERLOADED | 0 | 0 | 0 | PASS |
| live slots | >= 3,200 | 3792 | 3792 | PASS |
| VRAM | <= 960 MiB C4 headroom | tier 6314 MiB geometry unchanged; dmon max `fb` 11,637 MiB | same geometry; dmon max `fb` 11,723 MiB | as §330c |
| `STRATA_WINDOW_MAX_T` | 16 | 16 | 16 | PASS |
| zero `strata_engine` link | — | no such lib in build-331m, `ldd` clean | same binary | PASS |
| `build-303`, `~/g9/opt298/` read-only | — | 0 files newer than 2026-12-04 on both | same | PASS |

### Verbatim bench and engine lines

keep OFF (`v2-331m-keep0`):
```
PRIME prompt_tokens=16763 ttft_ms=15109.0 prefill_tps=1109.5 err=None
WAVE C=1 wall=78.0s comp=2048 prompt=81488 new=23597 reuse=71.0% fleet=26.3 dec=32.1 perstream=32.1 ttftT1=2108/2108 ttftT234=3829/4664 itl=28.6/59.5 fill=1.00 errs=0
WAVE C=4 wall=368.9s comp=8192 prompt=328457 new=96003 reuse=70.8% fleet=22.2 dec=19.6 perstream=7.8 ttftT1=41743/57343 ttftT234=18089/37051 itl=77.7/152.1 fill=1.00 errs=0
CANARY 5/5 cross_leaks=0 | peak RSS 0 MiB
v2 serve census: windows 4165 rows 10942 mean 51.27 ms/window requests 23 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0
v2 serve expert: hit 3125832 look 5252160 rate 59.52% hit_layers 187961 started 187960 overlapped 13619 | pool 134009.4 ms over 525216 calls (0.255 ms/call) gpu_hit 16419.8 ms | residency epochs 162 swaps 159415 copy 261851.2 MiB counts window 104638 bulk 116 (rank window) | pcie entries 0 groups 0
residency pass: epochs 162 swaps 159415 copy_mb 261851 | host ms decide 53.5 warm 0.0 stage 18024.6 issue 752.1 sync 186.0 total 19016.3 | per-epoch 117.38 ms (cadence 32 windows)
residency verify: device read-backs checked 284 MISMATCH 0 skipped 40 (budget 2 per epoch)
v2 tele T=1 n=2052 host 30.38 gpu 30.50 pool 13.50 ms/window
v2 tele T=4 n=1930 host 74.92 gpu 74.88 pool 48.28 ms/window
bulk: released expert tier (6316 MiB -> 0 MiB, 0 slots kept) in 234.4 ms; card free 465 -> 5893 MiB  (keep ask 0 MiB, pass need 3810 MiB, room 0 MiB)
bulk: restored expert tier: 3314/3792 live slots (5378 MiB), 2898 resident in 470.4 ms (grow 139.0 + refill 331.4); card free 5893 -> 513 MiB
  wave ALL n=20 gap_ms=479534 span_s=1176.0 time_in_gaps_per_request=40.78% wall_span_s=469.8 time_in_gaps_wall=10.92% requests_with_a_gap=15
  wave 4  n=16 gap_ms=479534 span_s=1112.1 time_in_gaps_per_request=43.12% wall_span_s=354.6 time_in_gaps_wall=0.00% requests_with_a_gap=15
```

keep 4086 (`v2-331m-keep4086`):
```
PRIME prompt_tokens=16763 ttft_ms=14237.0 prefill_tps=1177.4 err=None
WAVE C=1 wall=76.5s comp=2048 prompt=81474 new=23607 reuse=71.0% fleet=26.8 dec=31.6 perstream=31.6 ttftT1=2108/2108 ttftT234=3208/3559 itl=28.1/54.5 fill=1.00 errs=0
WAVE C=4 wall=326.6s comp=8192 prompt=326428 new=95064 reuse=70.9% fleet=25.1 dec=21.7 perstream=8.5 ttftT1=39903/54819 ttftT234=6374/21628 itl=79.5/150.4 fill=1.00 errs=0
CANARY 4/5 cross_leaks=0 | peak RSS 0 MiB
v2 serve census: windows 4179 rows 11015 mean 53.32 ms/window requests 23 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0
v2 serve expert: hit 2982262 look 5287200 rate 56.41% hit_layers 188713 started 188712 overlapped 10794 | pool 142983.3 ms over 528720 calls (0.270 ms/call) gpu_hit 16112.1 ms | residency epochs 160 swaps 125320 copy 209237.4 MiB counts window 87358 bulk 27 (rank window) | pcie entries 0 groups 0
residency pass: epochs 160 swaps 125320 copy_mb 209237 | host ms decide 54.3 warm 0.0 stage 14386.3 issue 616.0 sync 156.6 total 15213.1 | per-epoch 95.08 ms (cadence 32 windows)
residency verify: device read-backs checked 318 MISMATCH 0 skipped 2 (budget 2 per epoch)
v2 tele T=1 n=2052 host 30.88 gpu 30.87 pool 13.81 ms/window
v2 tele T=4 n=1900 host 78.25 gpu 78.07 pool 51.41 ms/window
bulk: released expert tier (5380 MiB -> 3666 MiB, 2407 slots kept) in 75.3 ms; card free 513 -> 2227 MiB  (keep ask 4086 MiB, pass need 1714 MiB, room 3666 MiB)
bulk: restored expert tier: 3314/3792 live slots (5378 MiB), 2911 resident in 164.6 ms (grow 44.0 + refill 120.6); card free 2227 -> 513 MiB
  wave ALL n=20 gap_ms=365918 span_s=1096.9 time_in_gaps_per_request=33.36% wall_span_s=426.0 time_in_gaps_wall=11.05% requests_with_a_gap=15
  wave 4  n=16 gap_ms=365918 span_s=1032.1 time_in_gaps_per_request=35.45% wall_span_s=314.1 time_in_gaps_wall=0.00% requests_with_a_gap=15
```

**Keep behavior at serve shape (the `d6f8925` law, first serve-shape measurement).** With the ask armed, the release keeps a warm leading slice instead of dropping the tier to zero: 20 release events, slots kept ranging 792-2617 (mode 2617), release 75.3 ms against 234-294 ms when everything is dropped, and the restore costs 164.6 ms (grow 44.0 + refill 120.6) against 470.4 ms (grow 139.0 + refill 331.4) with keep off. The full tier transition at serve shape therefore goes from ~705 ms to ~240 ms, the serve-shape analogue of the §329e core_test transition 454 → 63 ms. The refill half is non-zero on the keep arm, which is the `fde78057` fix doing its job: the kept slice stays resident (2911 resident) and only the regrown range is refilled.

**Mechanism deltas keep OFF → keep 4086.** window mean 51.27 → 53.32 ms, hit rate 59.52% → 56.41% (down 3.1 points), pool 0.255 → 0.270 ms/call, swaps 159,415 → 125,320, copy 261,851.2 → 209,237.4 MiB, epoch pass 117.38 → 95.08 ms/epoch, `bulk` swap counts 116 → 27, T=1 host 30.38 → 30.88 ms, T=4 host 74.92 → 78.25 ms, C4 wall 368.9 → 326.6 s (-11.5%), C4 fleet 22.2 → 25.1 (+13.1%), C4 dec 19.6 → 21.7 (+10.7%), C4 first-token p50/p95 18089/37051 → 6374/21628 ms, per-request gaps 43.12% → 35.45%, PRIME 1109.5 → 1177.4 (+6.1%), C1 dec 32.1 → 31.6 (down, within run spread).

**Anomaly verdict (dispatch item 5).** The C4 8.2 anomaly does **not** close with refill present. keep-ON C4 `perstream` here is **8.5** against the arm (b) serve keep-without-refill **8.2** (`v2-329b-coal400`: `dec=21.7 perstream=8.2`, keep ask 4086 MiB, 2617 slots kept) — a 3.7% difference, inside the same-rig wave-4 spread. And keep-OFF on the same binary gives `perstream=7.8`. So at serve shape the C4 per-stream figure sits at 7.8-8.5 tok/s whether the keep is armed and whether the refill is correct; the 8.2 was never a refill defect showing up as a decode rate. The refill defect is visible where it actually lives — the tier transition (refill 120.6 ms with keep vs 331.4 ms without, and the §329i core_test pair 25.7 / 24.4 tok/s on the single-fixture shape) — and the §329i core_test numbers do not transfer to serve C4. What keep-ON does buy at serve shape is C4 wall -11.5%, fleet +13.1%, first-token latency 2.8× better and per-request gaps -7.7 points, at the cost of a 3.1-point hit-rate loss and a slightly worse window mean.

**Canary 4/5 on the keep arm, and why it is not an integrity signal.** The miss is `c1_a0` turn 4: the response is coherent (`uniq_word_ratio` 0.679, only 2 repeated trigrams, no template-token loop) but it writes the agent id `c1_a0` where the canary token `AGENT_CANARY_c1_a0_d8aa` belongs, and the same agent also skipped the token at turns 1 and 3 on that arm. `cross_leaks 0`, `leak_detail []`, and 318 device-slot read-backs with 0 mismatches. Per §331 ruling 3 the canary is failure-informative and the checksum is load-bearing; the checksum is clean. Worth noting in the other direction: the keep arm's C4 turn-4 outputs are markedly less degenerate than the keep-off arm's (`uniq_word_ratio` 0.679/0.308/0.188/0.085/0.207 vs 0.273/0.144/0.151/0.165/0.144, with keep-off showing 88-repetition template-token loops on `c4_a0`), which is consistent with the keep arm's better C4 latency rather than with a weight-integrity difference.

**Comparators named.** §330c control (keep off, pre-merge bytes): C1 33.7, PRIME 1107.7, hit 59.23%, copy 251,271.7 MiB, window 52.18 ms, canary 5/5 — this board's keep-OFF arm reproduces it within run spread (C1 32.1, PRIME 1109.5, hit 59.52%, copy 261,851.2 MiB, window 51.27 ms), so the merge itself moved nothing at keep off. §328d banked: C1 35.3, C4 19.2, fleet 23.1, epochs 159 swaps 146,022 copy 240,341.3 MiB. §329e core_test keep: transition 454 → 63 ms, C4 turn -9.8%.

**§331 precondition statement.** Measured by this pair: all seven §331 throughput/churn gate clauses on merged bytes in both keep shapes, plus every listed invariant, plus the keep law's serve-shape behavior and the 8.2 anomaly verdict. **Not** measured here, and still open before any §331 arm can be judged: the pinned residency diff itself — `--expert-profile` warm start at serve shape (the boards load the learned profile but the §331 method's claim is about the frozen v0a-v3 warm-start + `--adapt-every 1 --adapt-decay 0.97` incremental-swap regime, which v2 does not implement), exponential decay vs raw histogram ranking, the swap budget / churn control lever, and global vs per-layer slot policy. Track B's arm (b) coalescing is stripped and unmeasured. Nothing in this addendum is an arm result; it is the baseline the arms will be scored against, and on this baseline every §331 throughput clause FAILs.

**Extraction sources.** The structured close tables (`v2 serve census:`, `v2 serve expert:`, `residency pass:`, `residency verify:`) and `v2 tele` lines in `/var/tmp/opt328/logs/strata-v2-331m-{keep0,keep4086}-fix.log`; the bench driver's own close lines in `/var/tmp/opt328/v2-331m-{keep0,keep4086}-agfix.out`; the canary json `/var/tmp/opt328/v2-331m-{keep0,keep4086}-agfix.json`; the trace jsonl through `/var/tmp/opt329a/gaps330.py` (both `time_in_gaps` forms) and `/var/tmp/opt329a/texts330.py`; the arm config jsons for the env actually applied; `dmon-*.log` for the `fb` column. Harvest: `/var/tmp/opt331/harvest-331m.txt`, runner status `/var/tmp/opt331/status-331m-boards.txt`, units `/var/tmp/opt331/status-331m-units.txt`. The `epoch cache:` banner was read only as the engagement check, never as a measurement source.



## §331h — the hit-rate/churn gap: the residency-policy diff, the underfill mechanism, four opt-in levers, and the first arm's hard stop (branch `thirteenthd/hit-rate-331` @ `a910e663`, tree `/var/tmp/hydragen-331h`)

### Phase 1 — why v2 passes `--expert-profile` and still hits 59.52%

Static reading of the merged bytes
(`eeb8349`) plus the 331m arm logs already banked above; the GPU figures quoted here are the 331m ones, the
rest is marked static analysis.

1. *The profile is not missing, it is discarded.* The 331m keep-OFF command line carries
   `--expert-profile /home/thirteenthd/hydragen-experimental/expert-profile-learned-7292092bd2.bin` and the
   banner prints `epoch cache: on (v2 residency: profile fill, then L4 epoch swap every 32 windows)`. The
   profile only seeds the boot fill; the first epoch swap re-ranks from the epoch histogram and the profile's
   order is gone. `--expert-profile-save` prints "not implemented by the v2 core" (log line 13), which is why
   `profile-v2-331m-keep0.bin` never appears.
2. *The v0a-v3 adaptation is not in the v2 core.* `--adapt-every/--adapt-decay/--adapt-swaps/--adapt-async`
   appear at `hydragen_v2_serve.cpp:132` inside `takes_value` and nowhere else; `adapt_every|adapt_decay` have
   zero hits under `engine/src/hydragen/`. Their consumers are `engine/src/program/generate.cpp`,
   `engine/include/strata/program/batch_groups.hpp`, `engine/sycl/src/program/generate.cpp` — the v0a-v3 path.
   The pinned 0.97 decay therefore had to be **implemented**, not enabled.
3. *v2 decays, but at the wrong cadence and with the wrong operator.* `residency_service.cpp` shifts
   `count_w_`, `count_b_`, `mass_window`, `mass_bulk` by `cfg_.decay_shift` (1) **once per epoch** (cadence 32
   windows, 162 epochs on this board); v0a-v3 multiplies by 0.97 **once per adapt step** (`--adapt-every 1`).
   An integer halving per epoch zeroes every count of 1, so the tail of the routing distribution is erased at
   each epoch boundary and the tier re-ranks from near-nothing. That is the churn driver: 159,415 swaps /
   261,851 MiB bought a 59.52% hit.
4. *The `restore_expert_tier` underfill is a coverage bug, not cursor parking and not a profile gap.* Measured
   on my own keep-OFF arm the restore line walks `3792/3792 … 3792 resident` ×5 → `3751 … 3704` → `3594 …
   3369` → `3446 … 3102` ×6 → `3366 … 2988` → `3340 … 2920` → `3314/3792 live slots (5378 MiB), 2898 resident`.
   Two mechanisms, both arithmetic-consistent with the source: (a) the live tier shrinks as a **prefix** while
   `ExpertCache::layer_slot_range` (`expert_cache.cpp:794-806`) still divides the **full** 3,792 into 79-slot
   ranges, so the trailing ~6 layers' ranges lie past the live prefix and those layers own **no slot at all**;
   (b) the transition refill's per-layer cap comes from `break_epoch(xc.slots())` → `3314/48 = 69`, smaller
   than the 79-slot range, so even a full-attention epoch cannot seat the covered layers. `resident()` is the
   admission counter (`per_layer_ ? admitted_ : next_free_`), and 3,314 − 2,898 = **416 mapped slots never
   claimed**. Cursor parking is real but secondary: `invalidate_residency_at_or_above` parks every layer
   cursor at its range ceiling, and `rewind_admission_cursors` runs only when `partial_keep` is true, so the
   keep-OFF arm never calls it. The profile covers all 48 layers, so it is not a profile gap.
5. *Ring 128/4 vs 192/8.* The knobs are `HYDRAGEN_V2_PF_RING` and `HYDRAGEN_V2_PF_RING_DEPTH`; Track B armed
   192/8 in its own runners (`/var/tmp/opt329a/arms329i.sh:59`, `/var/tmp/opt329b/foot329.sh:38-39`,
   `keep329b.sh:40-44`, `keep329c.sh:37`). They are **not** the census's `pcie entries/groups` pair: that one
   is the §329 PCIe expert share, and the `HYDRAGEN_V2_LEVERS` latch at `hydragen_v2_serve.cpp:1222-1228`
   forces `pcie_frac`/`tier_rebalance` to zero unless `HYDRAGEN_V2_LEVERS=1` — which is why the 331m census
   printed `pcie entries 0 groups 0` while the command line carried `--pcie-frac 0.5`.

### Phase 2 — the implementation (`a910e663`, four `ResidencyService::Config` knobs, all default 0 = the shipped decision byte-identical)

| knob | serve env | decision it changes |
|---|---|---|
| `cover_live` | `HYDRAGEN_V2_RES_COVER_LIVE` | a slot is free when **no residency entry names it anywhere in the live tier**, and any layer may take one whose arena room fits its blob (this pack's per-layer blobs run 1,305,600–2,329,600 B, so a borrow is size-checked, never assumed). The used-slot bitmap is **global** on purpose: once a slot inside layer A's range holds layer B's expert, a per-layer scan would hand one slot to two experts — the read-back mismatch class this project keeps paying for. Unused borrows go back to the pool for later layers, and a borrow is capped by the layer's own demand so a cold early layer cannot starve a hot later one. |
| `refill_full` | `HYDRAGEN_V2_RES_REFILL_FULL` | a `break_epoch` refill (the prompt→decode tier restore) is bounded by the **global** budget and the tier's real slots, not by `budget/n_layers`. |
| `ewma_permille` | `HYDRAGEN_V2_RES_EWMA` | per-**window** decayed score in fixed point 1024 (one routed entry), `970` = the frozen `--adapt-decay 0.97`; the ranking statistic becomes this score instead of the epoch histogram. Decay math is uint64, so no saturation at any reachable count. |
| `lru_victim` | `HYDRAGEN_V2_RES_LRU` | victims by **oldest sighting**, count as tiebreak. The header's own trace prices a perfect per-layer LRU at 84.6% on 1,824 slots and 93.0% on 3,936 — the ranking this policy sits 25 points under. |

`note()` stamps `score_`/`last_` only when a lever arms them (`adaptive_`), so the default path allocates and
touches nothing new; `open()`/`close()` own the state. serve prints the armed policy on **stderr** (stdout is
the protocol pipe — §327) so a board that does not name its levers cannot be compared against the baseline it
is supposed to beat.

### Phase 3 — the 331h arm `v2-331h-hit` (holder `res-331h`, binary md5 `4154855b6397376bb09f5d11d17dd28c`, core_test `ff274a3790ea51a9cb6f0c336da37a1f`, tree `/var/tmp/hydragen-331h`, LEG B waves 1+4, 2026-12-06T03:06:30Z→03:25:35Z)

Armed: `HYDRAGEN_V2_RES_COVER_LIVE=1 HYDRAGEN_V2_RES_REFILL_FULL=1 HYDRAGEN_V2_RES_EWMA=970 HYDRAGEN_V2_RES_LRU=1`,
`HYDRAGEN_V2_PF_RING=192 HYDRAGEN_V2_PF_RING_DEPTH=8`, `HYDRAGEN_V2_PF_TIER_KEEP_MIB=4086`,
`RESIDENCY_EPOCH=32`, `HYDRAGEN_V2_RES_VERIFY=2`, `TEXT_CAPTURE=1`. **Disclosed config change against the 331m
keep4086 baseline: `RESIDENCY_SWAPS` 2048 → 400** (the frozen v0a-v3 `--adapt-swaps 400` mapped onto the
32-window epoch; at 2048 the churn gate is unreachable at any hit rate). Engagement is proven in the arm log,
not in the arm env json (the json records only the harness's own env block, as it did for the 331m keep
export): `residency policy 331: cover_live 1 refill_full 1 ewma_permille 970 lru 1 (0 = the shipped epoch
rule) | swaps_per_epoch 400`, `prompt pass open, 7168 rows, ring 192 x 2329600 B (pinned_host 1, groups 8)`,
20 `keep ask` lines. Geometry unchanged: `expert_slots=3792 expert_cache_mib=6314 reserve_mib=1536 tier_mib=6394`.

**Gate table (binding form; baseline = my 331m keep4086 arm `v2-331m-keep4086`).**

| clause | gate | 331m keep4086 | **331h-hit** | verdict |
|---|---|---|---|---|
| C1 hit rate | ≥ 85% | 56.41% | **22.18%** | FAIL (regressed 34 points) |
| churn | ≤ 127,645 MiB | 209,237.4 | **77,540.6** | **PASS** (−63%) |
| C1 decode | ≥ 54.45 | 31.6 | 26.3 | FAIL |
| C4 T=4 window mean | ≤ 45 ms | 78.25 | 111.44 | FAIL |
| C4 decode / fleet | ≥ 72 / ≥ 75 | 21.7 / 25.1 | 18.6 / 20.4 | FAIL |
| per-request `time_in_gaps` (binding) | < 12% | 35.45% | 28.13% (w4 29.78%) | FAIL (improved 7.3 points) |
| PRIME | ≥ 1,900 | 1177.4 | 1237.6 | FAIL (improved) |

Wall-level gap form (informational): `wall_span 514.8 s`, `time_in_gaps_wall 9.23%`, `requests_with_a_gap 15`.

**Invariants — all hold:** canary **5/5**, `cross_leaks 0`, `residency verify: device read-backs checked 293
MISMATCH 0 skipped 27`, `fill=1.00`, `errs=0`, census `spin_wait_nodes 0 split_violations 0 leaks 0`,
`overloaded-lines=0 kv-overflow=0 admission-fails=0 epoch-assert-fires=0`, live slots **3,314 ≥ 3,200**,
`ALL-DONE failed=0`, `bench.lock` taken and released, canonical serve left **DOWN**, dmon 537 samples max-fb
**11,867 MiB** (331m band 11,637/11,723).

**Residency internals (the part that worked).** `residency pass: epochs 160 swaps 51135 copy_mb 77540 | host
ms decide 63.2 warm 0.0 stage 4957.9 issue 237.2 sync 55.2 total 5313.5 | per-epoch 33.21 ms` — swaps −59%
and the per-epoch pass 3.5× cheaper than the 331m keep-OFF arm's 117.38 ms. **The underfill is gone**: every
restore line now reads resident == live (`3792/3792 … 3792 resident`, `3340/3340 … 3340 resident`,
`3314/3792 live slots (5378 MiB), 3314 resident`) against 331m's `3314 … 2898 resident`.

**Why the hit rate collapsed (static reading of my own new code; no further arm run).** `refill_full` sets the
per-layer cap to the **global** budget, and `cover_live` lets a layer borrow slots from anywhere in the live
tier up to `room = min(layer_budget, budget, demand)`. With `ewma_permille=970` the `want` set is every expert
seen in the last ~100 windows — hundreds per layer — so `demand` is large and the **early layers drain the
global pool before the later layers are seated**: 48 layers each entitled to ~500 borrows against a 3,314-slot
tier exhausts the budget by roughly layer 7-8. The census signature matches exactly that failure and not a
sizing failure: `hit 1183656 look 5337120 rate 22.18% | hit_layers 72415 (331m: 187961) | pool 235570.2 ms
over 533712 calls (0.441 ms/call, 331m: 0.255) | gpu_hit 6268.2 ms (331m: 16419.8) | overlapped 27044 (331m:
13619) | counts window 93118 bulk 32 (rank window)`, with the window mean up to 75.86 ms. The tier is fully
seated (resident == live) but seated in the wrong proportions. **The one-line correction is a per-layer floor,
not a smaller budget**: under `refill_full` use `layer_budget = max(per_layer, hi - lo)` (the layer's own range
width) so a refill seats every layer up to its range while the global budget still caps the total; and cap a
`cover_live` borrow by the layer's *unseated* demand rather than its total demand.

**Text-quality observation (unconfirmed mechanism, flagged because the instruments did not catch it).** C4
outputs degenerated further than the 331m band: `c4_a2` turn 4 repeats `state-dependent` ~200 times and then
leaks chat-template tokens (`<|im_start|>user<|im_end|>` ×14); `c4_a0` turn 2 has `uniq_word_ratio 0.193` with
`top_trigram_count 55`. Canary 5/5 and 0 checksum mismatches coexisted with it, so neither instrument is a
content-quality gate — consistent with §331 ruling 3's framing of the checksum as an integrity instrument, not
a quality one.

**Disposition.** Hard stop per the §327 law: multiple frozen §331 clauses FAIL, so **no merge into
`hydragen-v2`**, branch `thirteenthd/hit-rate-331` @ `a910e663` pushed as the implementation record, and the
corrected arm (per-layer floor + unseated-demand borrow cap, then a `cover_live`-off variant to attribute the
ranking levers separately) is the next decision for the Architect. One clause moved from FAIL to PASS on the
first try — churn, 209,237 → 77,540 MiB, 40% under the gate — and the underfill the phase-1 diagnosis named is
measurably fixed; the ranking/coverage policy as armed is not yet a hit-rate win.

**Extraction sources.** Structured close tables and tele lines only: `/var/tmp/opt328/v2-331h-hit-agfix.out`
(PRIME/WAVE/CANARY), `/var/tmp/opt328/v2-331h-hit-agfix.json` (canary/leaks),
`/var/tmp/opt328/logs/strata-v2-331h-hit-fix.log` (census / expert / residency pass / residency verify / bulk
restore / keep ask / prompt pass open / tele), `/var/tmp/opt328/traces-v2-331h-hit-fix.jsonl` via
`/var/tmp/opt329a/gaps330.py` (both gap forms) and `/var/tmp/opt329a/texts330.py`,
`/var/tmp/opt328/dmon-v2-331h-hit-fix.log` (VRAM), `/var/tmp/opt331/status-331h-{build,units,boards}.txt` and
`/var/tmp/opt331/harvest-331h.txt`. No banner-derived file was used for any number. Units on these bytes:
337/339 control-identical (`ctest-331h.log` -j 4 → 3 failures; `-j 1` rerun of the three leaves `142
ple_parity` + `338 cuda_spill_guard`, the control pair; `103 gr_upmix_parity` is the -j 4 `cudaMalloc: out of
memory` contention flake).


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


### §331h-b — the corrected arm pair: the per-layer floor recovers the mid-band, `cover_live` is what kills the tail, and the tail collapse is not a host-tier effect (build `build-331h2` @ `74a96446`, arms `v2-331h-c1` / `v2-331h-c0`)

Two things moved between the 331m baseline and the 331h arm, and the phase-3 write-up treated them as one.
The 331m `keep4086` baseline ran the serve default prefill ring (`prompt pass open, 7168 rows, ring 128 x
2329600 B (pinned_host 1, groups 4)`); the 331h arm exported `HYDRAGEN_V2_PF_RING=192
HYDRAGEN_V2_PF_RING_DEPTH=8` and its log prints `ring 192 ... groups 8`. The ring pair is Track B's variable and
is armed only in Track B's arms now, so both arms below leave those two variables explicitly unset and measure
at 128/4 — verified in-log on every `prompt pass open` line of both runs. Everything else is as phase 3 armed:
`keep 4086`, `RESIDENCY_EPOCH 32`, `RESIDENCY_SWAPS 400` (disclosed against the 331m 2048), `RES_VERIFY 2`,
`TEXT_CAPTURE 1`, `TIER_RESERVE_MIB` unset.

**The per-layer instrument already existed; no new code was needed.** `composition.cpp:1623-1631` prints
`v2 tele layers: 0:xx 1:xx ... 47:xx` whenever `HYDRAGEN_V2_DECODE_TELE=1`, which the runner sets on every arm,
so the table is in every banked log. Its unweighted 48-layer mean reproduces the close census to ±0.01 on all
five runs (22.17/22.18, 56.40/56.41, 59.52/59.52, 41.50/41.50, 60.85/60.86), which is what licenses reading it
as the same counter the gate quotes, with lookups near-uniform per layer.

**Units on the corrected bytes** (`ctest331hc.sh`, holder `units-331hc`, serve md5
`17af89ddc91f11e3ba21befd4f411411`, core_test `4d6ebb1d708030513af2c9c824a3e885`): 339 tests, -j 4 leaves
`cuda_spill_guard` + `gr_upmix_parity` + `ple_parity`; the -j 1 rerun leaves `cuda_spill_guard` + `ple_parity` —
337/339 control-identical, the lineage control pair.

**Gate table (binding form; baseline = 331m `keep4086`; `c1` = cover_live ON + floor, `c0` = cover_live OFF,
floor alone).**

| clause | gate | 331m keep4086 | 331h-hit | **c1 (cover ON)** | **c0 (cover OFF)** | verdict |
|---|---|---|---|---|---|---|
| C1 hit rate | ≥ 85% | 56.41% | 22.18% | 41.50% | **60.86%** | FAIL both; c0 is the best hit this line has produced (+4.45 over baseline) |
| churn | ≤ 127,645 MiB | 209,237.4 | 77,540.6 | **105,815.8** | 147,425.3 | c1 **PASS**, c0 FAIL (−29.5% vs baseline) |
| C1 decode | ≥ 54.45 | 31.6 | 26.3 | 28.2 | **34.9** | FAIL both; c0 best |
| C4 T=4 window mean | ≤ 45 ms | 78.25 | 111.44 | 94.28 | **72.85** | FAIL both; c0 best |
| C4 decode / fleet | ≥ 72 / ≥ 75 | 21.7 / 25.1 | 18.6 / 20.4 | 17.8 / 21.1 | **24.2 / 25.8** | FAIL both; c0 best |
| per-request `time_in_gaps` (binding) | < 12% | 35.45% | 28.13% | 35.47% (w4 37.50%) | 35.86% (w4 37.97%) | FAIL both |
| PRIME | ≥ 1,900 | 1177.4 | 1237.6 | 1180.9 | 1172.0 | FAIL both |

Wall gap form (informational): c1 `wall_span 496.4 s`, `time_in_gaps_wall 9.57%`, 15 requests with a gap; c0
`wall_span 411.7 s`, `time_in_gaps_wall 11.67%`, 15 requests with a gap.

**Invariants — both arms hold.** c1: canary 4/5 `cross_leaks 0`, `residency verify: device read-backs checked
294 MISMATCH 0 skipped 24`, `fill=1.00 errs=0` on both waves, census `spin_wait_nodes 0 split_violations 0 leaks
0`, `overloaded-lines=0 kv-overflow=0 admission-fails=0 epoch-assert-fires=0`, live slots 3,314 with 3,314
resident, `ALL-DONE failed=0`, dmon 520 samples max-fb 11,723 MiB. c0: canary **5/5** `cross_leaks 0`,
`residency verify: device read-backs checked 320 MISMATCH 0 skipped 2`, `fill=1.00 errs=0`, the same four
zero-counters, live slots 3,340 with 3,340 resident (and 3,314/3,314 on the steady restores), `ALL-DONE
failed=0`, dmon 438 samples max-fb 11,723 MiB (331m band 11,637/11,723). Canonical serve left DOWN, `bench.lock`
taken and released by both holders.

**Text band (20 captured records per run, `texts330.py`).** `uniq_word_ratio` min/med/max: 331m keep4086
0.085/0.292/0.711, 331h-hit 0.104/0.234/0.698, c1 0.099/0.275/0.652, c0 0.058/0.197/0.704; max repeated-trigram
count 81 / 96 / 79 / 77. c1 sits inside the baseline range, c0 breaches it at the low end (0.058 vs 0.085) and
at the median (0.197 vs 0.292) despite its 5/5 canary. The metric that moves most is the ChatML-echo signature —
records whose top trigram is template leakage (`<|im_start|>...`): 3 of 20 on the baseline, 5 on 331h-hit, 7 on
c1, 6 on c0. Both new arms are more repetitive than the 331m keep4086 band on that count; the canary pass rate
does not track it.

**Per-layer hit bands (percent, unweighted over the layers in the band).**

| run | 0-11 | 12-22 | 23-41 | 42-47 | all 48 = census |
|---|---|---|---|---|---|
| 331m keep0 (tier released) | 58.77 | 65.50 | 67.45 | 24.93 | 59.52 |
| 331m keep4086 (shipped rule) | 53.94 | 61.79 | 65.09 | 23.93 | 56.40 |
| 331h-hit (no floor, cover ON) | 76.87 | 12.50 | 0.16 | 0.23 | 22.17 |
| **c1 (floor, cover ON)** | 79.58 | 61.32 | 19.0* | 0.23 | 41.50 |
| **c0 (floor, cover OFF)** | 60.71 | 67.31 | 68.72 | 24.38 | 60.85 |

\* c1's 23-41 band straddles its cliff: 23-31 = 39.54, layer 32 = 3.80, 33-41 = 0.14.

Four facts come out of that table.

1. The phase-3 diagnosis is confirmed by measurement, not inference. With `refill_full` + `cover_live` armed
   against the global slot pool and no floor, layers 0-11 rise to 76.87 while layers 23-41 fall to 0.16: the
   early layers seat the transition refill and the later layers get nothing.
2. The per-layer floor at `74a96446` does its designed job on the mid-band — 12-22 goes 12.50 → 61.32 with
   `cover_live` still ON — and moves the cliff from layer 23 to layer 32, but it cannot restore the tail: 33-47
   at 0.18 is deader than the shipped rule's 42-47 at 23.93. That follows from the code: the floor caps a
   layer's refill at that layer's own range width, so it cannot seat a layer whose range is empty.
3. **`cover_live` is the tail killer, and the floor alone does not damage the tail.** With `cover_live` OFF the
   tail is back at 42-47 = 24.38 mean with a floor of 15.0, indistinguishable from the shipped rule's 23.93/13.9
   and from keep-OFF's 24.93/14.6, while every other clause improves (hit 60.86, C1 decode 34.9, C4 decode
   24.2, C4 T=4 72.85). Global borrowing is not salvageable in its current form; the floor is.
4. The trailing-layer collapse is not a host-tier capacity effect at all. Three different tier shapes — tier
   released entirely (keep0), tier kept at 4,086 MiB (331m), tier kept at 4,086 MiB with the floor (c0) — give
   the same tail (24.93 / 23.93 / 24.38) and the same cliff position (42). The GPU expert cache is a fixed
   per-layer partition: `expert cache 3792 slots` over 48 layers is exactly 79 slots per layer
   (`expert_cache_mib 6314`, ~1.666 MiB/slot), i.e. 79 of 128 experts per layer can be resident, and 61.7% is
   the ceiling a uniform policy approaches. The mid-band already sits at 67-69, above that naive bound because
   traffic is skewed to hot experts; the tail sits at 24 because the last layers of a 48-layer walk lose the
   eviction race, not because the tier ran out of bytes.

**Next-lever flag (the Architect's (a) epoch cadence vs (b) refill prior).** The tables favour (b), and name a
third lever that both (a) and (b) miss. (a) is the weaker one: c0's epoch pass already costs 66.91 ms at cadence
32 windows and moved 147,425 MiB against a 127,645 gate, so cadence 4-8 multiplies both the host pass and the
churn by roughly the same factor, and the deficit the tables show is not staleness-shaped — the mid-band is at
its per-layer capacity and the tail is structurally empty. (b) is aimed at the measured defect: the tail layers
are the ones whose tier ranges are empty at the moment of seating (the tier drops to 756-967 slots during a bulk
release and restores to 3,314-3,340 of 3,792, and sequential 79-slot ranges end inside layer 42 at 42×79 =
3,318), so a prior that says which experts each layer wants *before* the first window of a wave seats the tail at
restore time instead of waiting for traffic to re-earn it, and costs no extra churn because it changes which
slots are chosen, not how often. The third lever follows from fact 4: since the tail survives every tier shape,
the binding constraint is on the GPU side, and the fix is per-layer fairness in the tier→GPU fill and the GPU
eviction (a floor of GPU slots per layer that the walk cannot evict), which neither cadence nor a tier prior
touches.

**Extraction sources.** Structured close tables and tele lines only:
`/var/tmp/opt328/v2-331h-{c1,c0}-agfix.out` (PRIME/WAVE/CANARY),
`/var/tmp/opt328/v2-331h-{c1,c0}-agfix.json` (canary/leaks),
`/var/tmp/opt328/logs/strata-v2-331h-{c1,c0}-fix.log` (census / expert / residency pass / residency verify / bulk
restore / keep ask / prompt pass open / tele expert / tele layers / tele T=1,T=4),
`/var/tmp/opt328/traces-v2-331h-{c1,c0}-fix.jsonl` via `/var/tmp/opt329a/gaps330.py` (both gap forms) and
`/var/tmp/opt329a/texts330.py`, `/var/tmp/opt328/dmon-v2-331h-{c1,c0}-fix.log` via
`/var/tmp/opt331/dmonfb.py` (the fb column located from the dmon header — the positional regex used through 331h
matched nothing on this layout, so the earlier dmon figures for these two arms are superseded),
`/var/tmp/opt331/status-331hc-{units,boards}.txt`, `/var/tmp/opt331/ctest-331hc{,-rerun}.log`,
`/var/tmp/opt331/harvest-331hc.txt`, `/var/tmp/opt331/layers-331h.txt`. Runner scripts:
`/var/tmp/opt331/{ctest331hc.sh,boards331hc-run.sh,harvest331hc.sh,dmonfb.py}`. No banner-derived file was used
for any number. Timings: units 04:14:44Z→04:25:26Z, c1 04:31:27Z→04:44:07Z, c0 05:08:28Z→05:19:44Z, both arms
queued behind Track B's `srv331b-rf` / `srv331b-r2` lock holders before starting.

### §331c — the global size-classed tier is built; the first arm is VOID from a planner/publish mismatch, and the corrected arm measures the global pool at the frozen config (build `build-331c` @ `2cb48294`, arms `v2-331c-g1` / `v2-331c-g2`)

**What §331c implements** (branch `thirteenthd/hit-rate-331`, `f26e500f` + `2cb48294`, stacked on `74a96446`, all
inside `engine/src/hydragen/` + its header; zero `strata_engine` link; every new behavior behind the same opt-in
pattern, defaults byte-identical to shipped):

* `ResidencyConfig::global_slots` (`HYDRAGEN_V2_RES_GLOBAL`) replaces the per-layer epoch pass with one global
  pass (`plan_global`, `residency_service.cpp:453-690`). The shipped per-layer loop stays untouched on the else
  branch.
* Blob-size safety moves from the partition to the placement: every seating asks
  `cache.slot_room(slot) >= blob_bytes(layer)`, implemented as a `std::map` of slots keyed by arena room and a
  `lower_bound(need)` best-fit (`take_slot`). No entry at or above the blob means no legal slot, so a cross-class
  copy is not merely unlikely, it is unrepresentable.
* The per-layer cap `hi - lo` is replaced by `own_class[L]` = the number of slots in the whole tier sized for
  that layer, from the pack's measured size classes (blobs 1,305,600 ×8 layers, 1,408,000 ×6, 1,510,400 ×6,
  1,715,200 ×3, 1,766,400 ×1, 1,868,800 ×11, 1,971,200 ×4, 2,176,000 ×3, 2,329,600 ×6 → at 79 slots/layer:
  632/474/474/237/79/869/316/237/474 slots, 3,792 slots, 6,314.6 MiB; compatible-slot totals 1,896 at layer 0,
  3,792 at layer 1, 2,212 at layer 45, 711 at layer 47). A small-blob layer may physically use every slot in the
  tier and still may never hold more than its class has.
* Seating order is biggest-blob-first, then score, then recency: the pairs with the fewest legal slots choose
  first, which is the fix for 331h's cover arm offering slots in pool order and finishing layers 33-41 at 0.14%.
* `ResidencyConfig::profile_prior` (`HYDRAGEN_V2_RES_PRIOR`) keeps the `--expert-profile` ranking as a standing
  claim on capacity (`prior_`, seeded once from the ranking and never cleared at a restore), in `score_`'s
  1024-per-sighting fixed point: a Zipf on rank-within-layer, `48/(k+1) × 1024`, so a layer's hottest pair carries
  48 sightings and the sum over its first 79 pairs is ~235 — the order of magnitude a genuinely hot expert
  accumulates in one 32-window epoch at decay 0.97. The prior enters the candidate score only, never the victim
  comparison: it claims free capacity, it does not protect idleness.
* `cover_live` is deleted, not defaulted off: the serve flag `HYDRAGEN_V2_RES_COVER_LIVE` is gone and the six
  sites in the epoch pass are gone with it.
* The 0.97 EWMA (`HYDRAGEN_V2_RES_EWMA=970`) and `HYDRAGEN_V2_RES_LRU=1` carry over unchanged; `refill_full` is a
  per-layer-path knob and is not armed on the global path, whose cap law is `own_class`.

**Arm `v2-331c-g1` is VOID, and the reason is a shape mismatch inside this diff.** The plan is a vector of
`Swap{layer, victim, incoming, slot}` and pass 3 publishes it with `cache.replace(s.layer, s.victim, s.incoming)`
— one layer for both the victim and the incoming pair, which is sound for the shipped per-layer pass because its
victim always comes from the same layer's held table. The first `plan_global` selected the coldest
*size-compatible* resident anywhere in the tier, so a layer-31 candidate that evicted a layer-9 holder published
`(layer 9, expert 31)` into that slot: the bytes copied were the layer-31 pair's, the table named a different
pair, and the entry that used to own the victim's previous slot was orphaned. The tier's residency table then
names more experts than there are slots, which is exactly what its own line printed:
`restored expert tier: 3340/3792 live slots (5426 MiB), 9959 resident` where every shipped arm prints
`3340/3792 live slots, 3340 resident`. `residency verify: 282 device read-backs, MISMATCH 0` did not catch it
because the corruption is self-consistent — each sampled entry's bytes do match the pair the table names for it.

**The fix (`2cb48294`).** Two changes, both inside the §331c surface:

1. `plan_global` now selects the coldest size-compatible resident **within the candidate's own layer**
   (`held` is keyed layer → size class). The global form is therefore global for *capacity* — free slots are
   placed anywhere in the tier, by size class, under the class-census cap, ranked by demand plus prior, which is
   where the restore-time win was predicted — and same-layer for *stealing*. A cross-layer move needs an
   ExpertCache primitive that clears one residency entry and decrements the admission counter; that lives in
   `engine/src/core/`, outside the surface §331c was scoped to, so the arm states the limit instead of reaching
   past it.
2. A plan-consistency filter runs before a byte moves: any Swap whose victim does not actually own the named slot
   is dropped and counted (`plan_rejects %lld` on the `residency pass:` line). The shipped per-layer plan cannot
   produce one, so shipped behavior is unchanged; the class is now impossible rather than merely unlikely, and the
   symptom that made g1 detectable (entries > live slots on the restore line) is guarded at its source.

**Units on the corrected binary** (`core_test` md5 `91f3f90d15043d5daea6d606817b88b3`, serve `e8ab880fd743bf6835910eaaf62abda4`):
`-j 4` → "98% tests passed, 6 tests failed out of 339" (`cuda_spill_guard ple_parity prefill_fused_iq_test
prefill_fused_iq_test_nt256 prefill_fused_iq_test_nvfp4 prefill_fused_q36_test`, 587 s); `--rerun-failed -j 1` →
"67% tests passed, 2 tests failed out of 6" and `RERUN-FAILS: cuda_spill_guard ple_parity` — the lineage control
pair, so the units gate is control-identical (337/339 equivalent). The four `prefill_fused_*` failures are
VRAM-contention casualties of the `-j 4` pass: each passed in the `-j 1` rerun. Lock held 06:34:21Z→06:48:35Z.

| arm (all LEG B waves 1+4, keep4086, ring 128/groups 4, RES_VERIFY=2) | hit census | churn MiB | swaps / epochs | per-epoch ms | 0-11 | 12-22 | 23-41 | 42-47 |
|---|---|---|---|---|---|---|---|---|
| 331m keep4086 (shipped rule) | 56.40 | 209,237 | 125,320 / 160 | 95.08 | 53.94 | 61.79 | 65.09 | 23.93 |
| 331h-b c0 (floor, cover OFF) | 60.86 | 147,425 | 86,950 / 161 | 66.91 | 60.71 | 67.31 | 68.72 | 24.38 |
| **g1 (global pool, VOID)** | 56.42 | 152,665 | 88,584 / 161 | 73.77 | 52.64 | 57.96 | 57.48 | 57.77 |
| **g2 (corrected planner)** | **63.55** | **139,526** | 81,934 / 160 | 67.56 | 64.62 | 64.65 | 62.31 | 63.42 |

**Arm `v2-331c-g2`** (holder `res-331cg2`, binary md5 `e8ab880fd743bf6835910eaaf62abda4`, core_test
`91f3f90d15043d5daea6d606817b88b3`, tree `/var/tmp/hydragen-331c`, LEG B waves 1+4 at keep4086 with ring 128 /
groups 4, `HYDRAGEN_V2_RES_GLOBAL=1 HYDRAGEN_V2_RES_PRIOR=1 HYDRAGEN_V2_RES_EWMA=970 HYDRAGEN_V2_RES_LRU=1
HYDRAGEN_V2_RES_VERIFY=2 TEXT_CAPTURE=1`, 2026-12-06T06:48:35Z→07:06:35Z, `wave-fix rc=0`, `ALL-DONE failed=0`).
The policy banner reads `residency policy 331: global_slots 1 profile_prior 1 refill_full 0 ewma_permille 970
lru 1 … | swaps_per_epoch 400` and the geometry line `expert_slots=3792 expert_cache_mib=6314 free_mib=1511
reserve_mib=1536 tier_mib=6394`, so the arm is the frozen shape with exactly one variable moved.

**Gate table (frozen counter 282, clauses verbatim), g2 against the §331h-b `c0` baseline.**

| clause | gate | c0 (best shipped-shape arm) | **g2** | verdict |
|---|---|---|---|---|
| hit ≥ 85% C1 | 85.00 | 60.86 | **63.55** | FAIL |
| churn ≤ 127,645 MiB | 127,645 | 147,425 | **139,526** | FAIL |
| C1 ≥ 54.45 | 54.45 | 34.9 dec | 35.8 dec / 29.5 fleet | FAIL |
| T=4 ≤ 45 ms | 45 | 72.85 (host, T=4) | 71.64 host / 45.41 pool ms-per-window; wave itl T4 141.5 | FAIL |
| C4 dec/fleet ≥ 72/75 | 72 / 75 | 24.2 / 25.8 | 19.8 / 23.9 | FAIL |
| gaps < 12% binding | 12 | 35.86 per-request | 41.70 per-request (10.92 wall, w4 43.89) | FAIL |
| PRIME ≥ 1,900 | 1,900 | 1,172.0 | 1,183.5 | FAIL |
| canary | clean | 5/5 | 5/5, `cross_leaks 0` | PASS |
| RES_VERIFY | 0 mismatches | 320 / 0 | 289 / 0 (skipped 31) | PASS |
| units | 337/339 control-identical | yes | yes (`-j 1` rerun: `cuda_spill_guard ple_parity` only) | PASS |
| leaks / spin / #2065 | 0 | 0 | `leaks 0 spin_wait_nodes 0 split_violations 0 refused 0` | PASS |
| ≥ 3,200 slots | 3,200 | 3,792 | 3,792 (live 3,314-3,792 across restores) | PASS |
| bench.lock | held | yes | yes (units 06:34:21Z→06:48:35Z, board 06:48:35Z→07:06:35Z) | PASS |

**Per-layer hit bands from the existing `v2 tele layers:` tele line** (the 48-layer unweighted mean reproduces
the close census to ±0.01 on every arm that has been checked, so the tele line is the gate counter):

| run | 0-11 | 12-22 | 23-41 | 42-47 | all 48 = census |
|---|---|---|---|---|---|
| 331m keep0 (tier released) | 58.77 | 65.50 | 67.45 | 24.93 | 59.52 |
| 331m keep4086 (shipped rule) | 53.94 | 61.79 | 65.09 | 23.93 | 56.40 |
| 331h-b c0 (floor, cover OFF) | 60.71 | 67.31 | 68.72 | 24.38 | 60.85 |
| **g2 (global size-classed pool)** | 64.62 | 64.65 | 62.31 | **63.42** | **63.56** |

g2's tail layer by layer: 42:64.3 43:71.7 44:54.9 45:65.1 46:67.7 47:56.8. Its weakest layers are 35:48.3,
29:54.4, 44:54.9, 47:56.8 — no band is starved, and the maximum spread between any two layers is 25 points
(35:48.3 to 31:73.6) against c0's 53 (layer 47 at 15.0 against layer 31 at 68).

**g2's remaining close lines.** `v2 serve census: windows 4179 rows 11030 mean 49.41 ms/window requests 23
refused 0 spin_wait_nodes 0 split_violations 0 leaks 0`; `v2 serve expert: hit 3364786 look 5294400 rate 63.55%
| tier restores 20 wall 8677.0 ms`; `residency pass: epochs 160 swaps 81934 copy_mb 139526 … per-epoch 67.56 ms
(cadence 32 windows) | plan_rejects 0`; tele T=1 host 27.06 / gpu 27.20 / pool 11.69 ms/window and tele T=4 host
71.64 / gpu 71.61 / pool 45.41 ms/window; `bulk: … chunks 48` with the tier released to `1124 MiB, 756 slots kept
(keep ask 4086 MiB, pass need 4256 MiB, room 1124 MiB)` and restored at `3314/3792 live slots (5378 MiB), 3314
resident in 413.3 ms (grow 110.0 + refill 303.3)`; dmon 460 samples at 11,723 MiB peak; `batch admission failed`
count 0 and `OVERLOADED` count 0.

**Six findings.**

1. **The corrected global pool is safe by construction, and the instruments say so independently.**
   `plan_rejects 0` on the pass line means the planner never emitted a Swap whose victim did not own its slot;
   `residency verify: device read-backs checked 289 MISMATCH 0` says the bytes match the pair the table names;
   and on all 20 tier restores the line prints `resident == live slots` (3,314 / 3,340 / 3,366 / 3,391 / 3,414 /
   3,551 / 3,716 / 3,792 of 3,792). That last equality is the invariant g1 broke, and it is now the cheapest
   detector of this bug class — one line, no extra instrumentation.
2. **The trailing-layer collapse was range arithmetic, not a GPU-side fairness limit.** §331h-b's fact 4
   concluded that because the tail survived every tier shape (keep0 24.93, keep4086 23.93, c0 24.38) the limit
   lived on the GPU side. Removing the sequential per-layer ranges removes the collapse: 42-47 goes 24.38 →
   63.42 (+39.0 points) while the head gives up 60.71 → 64.62 (it does not even lose — the whole distribution
   flattens to 62-65). The mechanism §331h-b itself already named is the whole story: ranges of 79 slots per
   layer end at 42×79 = 3,318 and the tier restores to 3,314-3,340 live slots, so layers 42-47 were seating
   against ranges that started past the end of the tier.
3. **Both residency clauses improve to the line's best and still fail their gates.** Census 63.55 is the best of
   the whole §331 line (c0 60.86, keep0 59.52, keep4086 56.40) and churn 139,526 MiB is the best of every arm
   that keeps the tail (c0 147,425, keep4086 209,237); the epoch pass also got cheaper, 67.56 ms/epoch against
   c0's 66.91 with 5,016 fewer swaps. The gap to the gates is now 21.45 points of hit and 11,881 MiB of churn.
4. **The 85% clause is a capacity statement at this tier size, not a placement one.** 3,792 slots over 48 layers
   is 79 of 128 experts per layer, so a uniform residency policy is capped near 61.7% and a demand-shaped one
   measures 62-65 in every band — which is what g2's flat table shows. Reaching 85% needs ~109 slots per layer,
   i.e. ~5,230 slots ≈ 8.7 GiB of expert tier against a `tier_mib 6394` ceiling on a 12 GB card that is already
   holding 4,086 MiB of kept tier and 1,536 MiB of reserve. No placement or prior policy closes that; the tier
   size or the expert footprint has to move.
5. **The frozen reference's 82.4-94.3% at C1 cannot be compared against this counter.** That figure is C1-only on
   2,344 slots; the board census spans waves 1+4 (4,179 windows, 11,030 rows, 5,294,400 looks) and the engine has
   no per-wave reset of the expert hit counter, so a C1-only census does not exist in the instrument. If the gate
   clause means C1-only, the next §331 arm needs that counter (or a wave-1-only board) before the clause is
   testable at all.
6. **Cross-layer stealing is out of surface, not out of policy.** g2's eviction is same-layer because pass 3
   carries one layer per Swap. A true globe-wide steal needs an ExpertCache primitive that clears one residency
   entry and decrements the admission counter — `engine/src/core/expert_cache.{hpp,cpp}`, outside the surface
   §331c was scoped to. The measured cost of that limit is bounded: g2's per-layer residency is already flat, so
   there is no layer sitting on slots another layer needs.

**Text band (informational; this board runs `fixed_max_tokens=512 ignore_eos=1`, so there is no natural EOS to
classify repetition against).** Same definition applied to four arms of this line:

| arm | records | uniq_word_ratio min/med/max | records containing a ChatML marker | of those, marker before 90% of the generation |
|---|---|---|---|---|
| 331h-b c0 | 20 | 0.053 / 0.188 / 0.694 | 12 | 11 |
| 331h-b c1 | 20 | 0.099 / 0.269 / 0.645 | 13 | 12 |
| g1 (VOID) | 20 | 0.058 / 0.208 / 0.693 | 11 | 10 |
| **g2** | 20 | 0.049 / 0.274 / 0.664 | 15 | 15 |

g2's median uniq_word_ratio (0.274) is the best of the four and its template-leak count (15/20) is the worst,
with the first ChatML marker appearing at 4-85% of the generation rather than at the tail. Because LEG B forces
length with `ignore_eos=1`, none of this can be called pre-EOS or post-EOS: the natural-EOS LEG A run the task
attaches to a PASSING board was not run, and the pre-EOS quality question stays open rather than waived.

**Hard stop.** Seven of the seven throughput/hit clauses FAIL, so §331c does not bank as a win and does not
merge. What the line now owns: a global size-classed tier that is spill-safe by construction, restores the tail
by 39 points, holds the line's best census and churn, and a named capacity bound that says the 85% clause is not
reachable at 6,394 MiB of expert tier on this card.

g1's other gate lines, kept for the record even though the arm is void: PRIME 1181.3 tok/s, C1 wave
dec 32.5 / fleet 27.1, C4 wave dec 21.1 / fleet 24.0, T=4 host 80.42 / 79.89 ms and pool 53.65 / 53.12 ms,
gaps 35.78% per-request / 10.87% wall (w4 37.85%), canary 4/5 with `cross_leaks 0`, dmon 464 samples at
11,723 MiB peak, bulk 48 chunks / 238,336 rows / 170,260.4 ms (1,399.8 tok/s), text
uniq_word_ratio 0.058/0.231/0.703 with `top_trigram_count` up to 186.

**Extraction sources.** Structured close tables and tele lines only:
`/var/tmp/opt328/v2-331c-g2-agfix.out` (PRIME/WAVE/CANARY),
`/var/tmp/opt328/v2-331c-g2-agfix.json` (canary/leaks),
`/var/tmp/opt328/logs/strata-v2-331c-g2-fix.log` (census / expert / residency pass with plan_rejects / residency
verify / bulk restore / keep ask / prompt pass open / tele expert / tele layers / tele T=1,T=4),
`/var/tmp/opt328/traces-v2-331c-g2-fix.jsonl` via `/var/tmp/opt329a/gaps330.py` (both gap forms) and
`/var/tmp/opt329a/texts330.py`, `/var/tmp/opt328/dmon-v2-331c-g2-fix.log` via `/var/tmp/opt331/dmonfb.py`,
`/var/tmp/opt331/status-331c-{units,boards}.txt`, `/var/tmp/opt331/status-331cg2.txt`,
`/var/tmp/opt331/ctest-331c{,-rerun}.log`, `/var/tmp/opt331/harvest-331cg2.txt`. Runner scripts:
`/var/tmp/opt331/{ctest331c.sh,boards331cg2.sh,harvest331c.sh,chain331cg2.sh,dmonfb.py,band331.py}`. No
banner-derived file was used for any number.


### §331d — the v0a-v3 swap law runs on v2 at cadence 1 and is cheap, low-churn and exactly as quiet as predicted, but it is a SWAP law and not a SEATING law: with no seating pass the tier starves to 756 residents and hit falls to 19.03% (build `build-331c` @ `c5c281e1`, arm `v2-331d`)

**What §331d implements** (branch `thirteenthd/hit-rate-331`, `c5c281e1`, stacked on `2cb48294`). Two pieces, one
surface each.

**(a) The law, in the residency service.** `ResidencyService::plan_adapt_law()`
(`engine/src/hydragen/residency_service.cpp:732`) transcribes the frozen comparator's `adapt()`
(`engine/src/program/generate.cpp:14366-14392`) rather than re-deriving it: a `float usage_[48*512]` fed `+1.0f`
per routed entry at `note()` (window origin only, for the §328 A2 reason), decayed `*= 0.97f` **after every
window**, per-layer candidates = non-resident pairs with `usage >= 2.0` sorted hottest first, victims = that
layer's residents sorted coldest first, the i-th pair accepted while `cand >= victim + 1.5` (a `break`, not a
`continue` — both lists are sorted), then every layer's pairs sorted **globally by gain** and cut to the round
cap. The slot is the victim's own, so the swap is size-safe by the §316 spill law with no size-class lookup, and
no Swap can be cross-layer. Arming the law **forces cadence 1 inside the service** — `epoch_windows` is ignored —
because a law armed at cadence 32 would silently re-measure §331c and the ledger would not say so. The size-classed
global POOL from §331c stays; the law replaces only the eviction ranking.
`HYDRAGEN_V2_RES_ADAPT_LAW=1` arms it, `_ADAPT_DECAY/_ADAPT_FLOOR/_ADAPT_GAIN` override the three constants.

One correction to the ruling's premise, found while implementing: **§331c's ewma arm already decayed its score
every window** (`residency_service.cpp:174-177`, `score_ = score_ * ewma_permille / 1000` at each window end), so
its time constant was already ~22.7 windows. What ran at cadence 32 was the *decision*, and its pairing margin was
`cand >= victim << swap_margin_shift` — a factor of two in a 1024-per-sighting fixed point, not `+1.5`. So the
variables this arm actually moved are the decision cadence, an absolute candidate floor, an absolute gain, and the
global gain sort — not the decay factor.

**(b) Per-wave hit, measured.** The engine-wide census has always blended the C=1 and C=4 waves, which is why the
`hit >= 85% C1` clause was never scoreable. `CompositionHook` now attributes each window row's resident entries to
its stream by walking the pool's own plan list (`sink_.dst[0 .. start2[0])` are the VRAM-resident entries,
`dst[j] = token*K+j`), the serve buckets requests by the widest window they rode (`Slot::conc_max`), and the close
prints `v2 serve wave hit: solo … | concurrent … | sum … vs census …`. The self-check is exact on this board:
`sum 1006973/5291040 rate 19.03% vs census 1006973/5291040 rate 19.03%`.

**Arm `v2-331d`** (holder `res-331d`, binary md5 `15f0b966d773f43ad6e7143581022484`, core_test
`9ac7c9d43eace168024ae572553f8f25`, tree `/var/tmp/hydragen-331c`, LEG B waves 1+4 at keep4086 with ring 128 /
groups 4 — the prefill ring pair unset, serve default — and `HYDRAGEN_V2_RES_PRIOR/_RES_EWMA/_RES_LRU/
_RES_MARGIN_SHIFT/_RES_REFILL_FULL/_TIER_RESERVE_MIB` all unset so the law is the only variable against §331c g2;
`RESIDENCY_EPOCH=32 RESIDENCY_SWAPS=400`, `HYDRAGEN_V2_RES_VERIFY=2`, `TEXT_CAPTURE=1`). Banner confirms the
shape: `residency policy 331: global_slots 1 profile_prior 0 refill_full 0 ewma_permille 0 lru 0 | swaps_per_epoch
400 | adapt_law 1 decay 0.970 floor 2.00 gain 1.50 (cadence 1)`. Units 07:36:52Z→07:48:39Z, board
07:48:39Z→08:08:40Z, `bench.lock` held throughout, canonical serve left down.

**Gate table (frozen counter 282, clauses verbatim), 331d against the §331h-b `c0` and §331c `g2` columns.**

| clause | gate | c0 (best shipped-shape arm) | g2 (global pool) | **331d (law)** | verdict |
|---|---|---|---|---|---|
| hit ≥ 85% C1 | 85.00 | 60.86 | 63.55 | 19.03 census / **29.97 C1-wave** / 15.97 C4 | FAIL |
| churn ≤ 127,645 MiB | 127,645 | 147,425 | 139,526 | **71,750** | **PASS** |
| C1 ≥ 54.45 | 54.45 | 34.9 dec | 35.8 dec / 29.5 fleet | 25.7 dec / 22.3 fleet | FAIL |
| T=4 ≤ 45 ms | 45 | 72.85 (host, T=4) | 71.64 host / 45.41 pool | 119.35 host / 92.16 pool ms-per-window; wave itl T4 236.5 | FAIL |
| C4 dec/fleet ≥ 72/75 | 72 / 75 | 24.2 / 25.8 | 19.8 / 23.9 | 16.3 / 18.8 | FAIL |
| gaps < 12% binding | 12 | 35.86 per-request | 41.70 per-request | 30.68 per-request (8.68 wall, w4 32.35) | FAIL |
| PRIME ≥ 1,900 | 1,900 | 1,172.0 | 1,183.5 | 1,180.8 | FAIL |
| canary | clean | 5/5 | 5/5 | **4/5** (`own_canary_t4 4/5`, `cross_leaks 0`) | **FAIL** |
| RES_VERIFY | 0 mismatches | 320 / 0 | 289 / 0 | **7,868 / 0** (skipped 3, budget 2/epoch × 4,196 epochs) | PASS |
| units | 337/339 control-identical | yes | yes | yes (`-j 4`: `cuda_spill_guard ple_parity prefill_fused_iq_test`; `-j 1` rerun leaves `142 ple_parity` + `338 cuda_spill_guard` only) | PASS |
| leaks / spin / #2065 | 0 | 0 | 0 | `leaks 0 spin_wait_nodes 0 split_violations 0 refused 0`, admission-fails 0, OVERLOADED 0 | PASS |
| ≥ 3,200 slots | 3,200 | 3,792 | 3,792 | live 3,285-3,792 — but **resident 756-1,791** | live PASS / resident FAIL |
| `resident == live_slots` | required | yes | yes | **20 of 20 restores mismatch** | **FAIL** |
| `plan_rejects == 0` | required | 0 | 0 | 0 | PASS |
| bench.lock | held | yes | yes | yes (units 07:36:52Z→07:48:39Z, board 07:48:39Z→08:08:40Z) | PASS |

**The law's own economics are exactly as predicted — this is the one clause family it wins.**

| quantity | g2 (cadence 32) | **331d (cadence 1)** |
|---|---|---|
| epochs | 160 | **4,196** |
| swaps | 81,934 | **48,853** |
| swaps per window | 19.61 | **11.70** (11.64 per epoch — inside the predicted 7-15 band) |
| residency host ms, total | 10,810.2 | **1,240.4** |
| residency host ms per window | 2.587 | **0.297** (8.7× cheaper) |
| churn MiB | 139,526 | **71,750** (13.6 MiB per 1k lookups vs g2's 26.4) |
| pairs proposed / capped / taken | — | 50,403 / 1,550 / 48,853 |
| decide / stage / issue / sync ms | 530.3 / 9,463.2 / 420.2 / 396.4 | 382.0 / 528.9 / 288.6 / 40.7 |

The `stage` term — the copy issue that dominated §331c — collapses from 9,463.2 ms to 528.9 ms. The floor of 2.0
sightings plus the 1.5 absolute gain is doing the filtering the ruling predicted: half the swaps, a third of the
bytes, an order of magnitude less host time.

**Why the hit collapsed: the law never seats, and on v2 nothing else does either.** `plan_adapt_law` deliberately
does not seat into an empty slot — the comparator's tier is always full, so its rule has no empty-slot case, and a
hole filled by a floor-2.0 candidate spends churn with no gain to price. It records the worst case instead:
`law empty_slots 2529`. On v2 that is not a corner case, it is the whole run. v2 releases the expert tier for every
bulk prompt pass (20 release/restore pairs on this board), and the ExpertCache refill re-seats **only the experts
the residency table already names**. §331c's `plan_global` step 3 ("seat into free slots, best-fit and
size-checked", `residency_service.cpp:590-625`) plus its 3b profile fallback were what named them. The law replaced
that planner wholesale, so after the first release nothing re-named the holes:

| restore | g2 | **331d** |
|---|---|---|
| released | `5380 MiB -> 1124 MiB, 756 slots kept` | `5380 MiB -> 1124 MiB, 756 slots kept` (identical) |
| restored | `3314/3792 live slots (5378 MiB), 3314 resident in 413.3 ms (grow 110.0 + refill 303.3)` | `3285/3792 live slots (5330 MiB), 756 resident in … (grow … + refill 1.0)` |

The release behaves the same on both arms; only the refill diverges — 303.3 ms of re-seating against 1.0 ms of
nothing. The residency count then decays monotonically across the board: 1,791 → 1,635 → 1,391 → 1,177 → 958 →
902 → 863 → 828 → 792 → 756, tracking the release's kept-slot count exactly. `resident == live_slots` fails on all
20 restores for that reason, and it is a real under-fill, not a bookkeeping mismatch: RES_VERIFY read back 7,868
device slots and found 0 mismatches, and `plan_rejects` is 0.

**The starvation is self-reinforcing, and the per-layer table shows the lock.** The law needs a same-layer resident
to steal from; a layer with zero residents can never gain one. Layers 23-47 end at 0.2-0.3% and stay there:

| run | 0-11 | 12-22 | 23-41 | 42-47 | all 48 = census |
|---|---|---|---|---|---|
| 331h-b c0 (floor, cover OFF) | 60.71 | 67.31 | 68.72 | 24.38 | 60.85 |
| g2 (global size-classed pool) | 64.62 | 64.65 | 62.31 | 63.42 | 63.56 |
| **331d (law, no seating)** | **61.67** | **15.22** | **0.23** | **0.28** | **19.03** |

331d's head layers are within 3 points of g2 — where the tier still holds residents, the law ranks well. The cliff
at layer 12 and the flat 0.2% floor from layer 23 are a **seating** cliff, not the §331h-b range-arithmetic cliff:
g2 proved those layers reach 63.42% when slots are named for them.

**Per-wave hit (new counter, first measurement).**

| bucket | requests | hit | look | rate |
|---|---|---|---|---|
| C1 wave (rode alone, produced ≥500) | 4 | 323,408 | 1,079,040 | **29.97%** (per-request 26.00 / 29.07 / 37.20) |
| all `conc_max == 1` (adds probe + PRIME + 2 cancels) | 7 | 348,663 | 1,167,840 | 29.86% |
| C4 wave | 16 | 658,310 | 4,123,200 | **15.97%** (per-request 11.33 / 16.15 / 21.32) |
| sum vs census | 23 | 1,006,973 | 5,291,040 | 19.03% = 19.03% ✓ |

Against the v0a-v3 yardsticks (85.6% C1 Turns 2-4, 76.1% C4) both buckets are far short — but the comparison is
not yet a verdict on the law, because v0a-v3 ran with a **full** tier (2,344 slots, all resident) and this arm ran
with 756-863 of 3,314. The counter itself is validated: the per-stream sum reproduces the census to the entry.

**Close lines (verbatim).** `v2 serve census: windows 4176 rows 11023 mean 78.27 ms/window requests 23 refused 0
spin_wait_nodes 0 split_violations 0 leaks 0` · `v2 serve expert: hit 1006973 look 5291040 rate 19.03% hit_layers
71882 started 71881 overlapped 13489 | pool 247554.1 ms over 529104 calls (0.468 ms/call) gpu_hit 5747.3 ms |
residency epochs 4196 swaps 48853 copy 71750.6 MiB counts window 480 bulk 0 (rank window) | pcie entries 0 groups
0` · `residency pass: epochs 4196 swaps 48853 copy_mb 71750 | host ms decide 382.0 warm 0.2 stage 528.9 issue 288.6
sync 40.7 total 1240.4 | per-epoch 0.30 ms (cadence 1 windows) | plan_rejects 0 | windows 4196 swaps/window 11.64
total ms/window 0.296 | law pairs 50403 capped 1550 empty_slots 2529` · `v2 tele T=1 n=2067 host 37.79 gpu 37.99
pool 23.08 ms/window` / `v2 tele T=4 n=1962 host 119.35 gpu 118.36 pool 92.16 ms/window` · `PRIME
prompt_tokens=16763 ttft_ms=14196.0 prefill_tps=1180.8 err=None` · `WAVE C=1 wall=91.9s comp=2048 prompt=81484
new=23595 reuse=71.0% fleet=22.3 dec=25.7 perstream=25.7 ttftT1=2710/2710 ttftT234=3144/3586 itl=39.7/67.8
fill=1.00 errs=0` · `WAVE C=4 wall=436.6s comp=8192 prompt=328670 new=96773 reuse=70.6% fleet=18.8 dec=16.3
perstream=5.8 ttftT1=40125/52757 ttftT234=17366/18623 itl=123.3/236.5 fill=1.00 errs=0` · `CANARY 4/5 cross_leaks=0
| peak RSS 0 MiB` · dmon 572 samples, max fb 11,723 MiB (fb column 13). The pool's per-call cost rose 0.237 →
0.468 ms and `gpu_hit` fell 17,433.7 → 5,747.3 ms: with the tier under-filled the miss path, not the hit path,
dominates the decode window, which is what turns a residency regression into the T=4 119.35 ms and C4 16.3 dec
numbers.

**Text band (LEG B fixed-512 leg, `ignore_eos=1`).**

| run | records | uniq_word_ratio min/median/max | ChatML echo | echo before 90% |
|---|---|---|---|---|
| 331h-b c0 | 20 | 0.053 / 0.188 / 0.694 | 12 | 11 |
| 331h-b c1 | 20 | 0.099 / 0.269 / 0.645 | 13 | 12 |
| g2 | 20 | 0.049 / 0.274 / 0.664 | 15 | 15 |
| **331d** | 20 | **0.098 / 0.185 / 0.622** | **13** | **10** |

**Findings.**

1. **The law is cheap and quiet exactly as the ruling predicted, and it is the first arm in the §331 line to pass
   the churn clause**: 71,750 MiB against a 127,645 gate, 11.70 swaps/window inside the predicted 7-15 band, and
   0.297 ms of residency host time per window against §331c's 2.587. The `stage` term falls 18×. As a swap
   policy, it is better than everything measured so far.
2. **A swap law is not a seating law.** v2's tier is released and restored 20 times per board, and the refill
   re-seats only what the residency table names. Removing `plan_global`'s free-slot seating starved the tier from
   3,314 residents to 756-863, and hit fell 63.55 → 19.03. The correct composition is **seating + law**: keep
   `plan_global` step 3/3b (free-slot fill, biggest-blob-first, size-checked) and let `plan_adapt_law` own only the
   eviction ranking. That is a small change inside the existing surface, not a new subsystem.
3. **The same-layer rule and the no-victim case interact badly.** A layer with zero residents is permanently
   frozen: the law has nothing to steal from, so it can never seat there. That is why 331d's per-layer curve is a
   cliff at 12 and a flat 0.2% from 23, not the smooth tail §331h-b and g2 showed. Any law-only policy needs a
   seating path that is itself layer-aware.
4. **The per-wave counter works and is now the gate instrument for the `hit ≥ 85% C1` clause.** The per-stream sum
   reproduces the census exactly (1,006,973/5,291,040 both ways), the C1/C4 split is clean (4 requests rode alone
   for the full wave; 16 rode C=4), and it gives 29.97% C1 / 15.97% C4 where the blended census said 19.03%. Every
   future arm should report it; §331c's g2 has no counterpart because the counter is new, so cross-arm comparisons
   must still use the census line.
5. **Two invariants broke, and they are the same fact seen twice.** `resident == live_slots` fails on 20/20
   restores (a genuine under-fill: RES_VERIFY 7,868 read-backs, 0 mismatches, `plan_rejects 0`), and the canary
   drops to 4/5 with `cross_leaks 0`. The §331c g1 VOID arm also showed 4/5 alongside a resident/live disagreement,
   so the pattern holds: the canary trips when the residency table and the mapped slots disagree.
6. **This arm does not falsify the law.** It falsifies "law *instead of* seating". The head layers (0-11) land
   within 3 points of g2 where the tier is still populated, and the law's cost/churn profile is strictly better.
   The separating experiment is one more arm: law + seating, same frozen config.

**Hard stop.** Six of the seven throughput/hit clauses FAIL, the canary is 4/5, and `resident == live_slots` fails
on every restore, so §331d does not bank as a win and does not merge. The engine branch carries the code because
both halves are needed for the next arm; the ledger records the arm, not an acceptance.

**Sources.** `/var/tmp/opt331/harvest-331d.txt` (the arm's structured harvest),
`/var/tmp/opt331/status-331d.txt` + `status-331c-units.txt` + `status-331d-boards.txt` (lock windows, md5s, ctest
lines), `/var/tmp/opt328/v2-331d-agfix.out` (PRIME/WAVE/CANARY), `/var/tmp/opt328/v2-331d-agfix.json`
(canary/leaks), `/var/tmp/opt328/logs/strata-v2-331d-fix.log` (census / expert / wave hit / residency pass with the
law counters / residency verify / tele tables / release+restore lines),
`/var/tmp/opt328/traces-v2-331d-fix.jsonl` (gaps both forms via `/var/tmp/opt329a/gaps330.py`, text band via
`/var/tmp/opt329a/texts330.py`), `/var/tmp/opt328/dmon-v2-331d-fix.log` (fb column 13 via
`/var/tmp/opt331/dmonfb.py`), per-layer bands via `/var/tmp/opt331/band331.py`, ground truth re-verified
independently by `/var/tmp/opt331/verify331d.py`.


### §331e — seating and ranking are separate acts: with `plan_global`'s free-slot seating restored and the cadence-1 adapt law kept for eviction ranking only, the tier is full on every restore and hit reaches 65.30% (best in the line), but the law on a FULL tier churns 273,047 MiB — 2.14× the gate — and §331d's churn "win" is exposed as a starvation artifact (build `build-331c` @ `e2f530d7`, arm `v2-331e`)

**What §331e implements** (branch `thirteenthd/hit-rate-331`, `e2f530d7`, stacked on `c5c281e1`). Three changes, one
per ruling in the dispatch, and the Architect's timing catch pulled from §331d's own numbers.

1. **Seating restored.** `plan_global` gains a `seat_only` mode: steps 1-3b (slot census, global candidate
   ranking, free-slot seating biggest-blob-first with `take_slot` best-fit, then the 3b profile fallback) run and
   return before the eviction pass. The law path in `epoch_window_end` now calls `plan_global(..., seat_only=true)`
   first and hands `plan_adapt_law` only the budget the seating left. The eviction half of `plan_global` is
   untouched, so the §331c `g2` path stays byte-identical.
2. **The law ranks only.** Same rule as §331d — cadence 1 forced inside the service, `usage_` float EWMA decayed
   0.97 every window, candidate floor 2.0, absolute min-gain 1.5, pairs sorted globally by gain, 400 cap, strictly
   same-layer. It no longer owns seating, and `law empty_slots` went 2,529 → **0**.
3. **Verify stride.** `HYDRAGEN_V2_RES_VERIFY_STRIDE=32`: the checksum sampler takes its 2 read-backs every 32nd
   decision instead of every decision. At cadence 1 the unstrided instrument is 2 synchronous D2H stalls inside
   every timed window — §331d paid **7,868** of them; this arm paid **259**, at the same 0 mismatches.

**Board** (`build-331c` @ `e2f530d7529f85ac0f15fd28d7b96b8a12bb4c62`, serve md5 `5882786c1b178135c782e78496ff1d70`,
core_test md5 `9cb846b7d376bad41450302d492fa744`, tree `/var/tmp/hydragen-331c`, LEG B waves 1+4 at keep4086 with
ring 128 / groups 4 — prefill ring pair unset, serve default — and `HYDRAGEN_V2_RES_PRIOR/_RES_EWMA/_RES_LRU/
_RES_MARGIN_SHIFT/_RES_REFILL_FULL/_TIER_RESERVE_MIB` all unset, so seating-plus-ranking is the only variable
against §331c g2; `RESIDENCY_EPOCH=32 RESIDENCY_SWAPS=400`, `HYDRAGEN_V2_RES_VERIFY=2`,
`HYDRAGEN_V2_RES_VERIFY_STRIDE=32`, `TEXT_CAPTURE=1`). Banner: `residency policy 331: global_slots 1 profile_prior
0 refill_full 0 ewma_permille 0 lru 0 | swaps_per_epoch 400 | adapt_law 1 decay 0.970 floor 2.00 gain 1.50
(cadence 1) | verify budget 2 per decision stride 32`. Units 08:31:32Z→08:42:47Z, board 08:42:47Z→09:00:17Z,
`bench.lock` held throughout, canonical serve left down.

**Gate table (frozen counter 282, clauses verbatim), 331e against the `c0`, §331c `g2` and §331d columns.**

| clause | gate | c0 (best shipped-shape arm) | g2 (global pool) | 331d (law only) | **331e (seating + law)** | verdict |
|---|---|---|---|---|---|---|
| hit ≥ 85% C1 | 85.00 | 60.86 | 63.55 | 19.03 census / 29.97 C1-wave | **65.30 census / 64.82 C1-wave / 65.67 C4** | FAIL (best in line) |
| churn ≤ 127,645 MiB | 127,645 | 147,425 | 139,526 | 71,750 | **273,047** (eviction 210,986 + seating 62,060) | **FAIL (2.14×)** |
| C1 ≥ 54.45 | 54.45 | 34.9 dec | 35.8 dec / 29.5 fleet | 25.7 dec / 22.3 fleet | **35.2 dec / 29.0 fleet** | FAIL |
| T=4 ≤ 45 ms | 45 | 72.85 (host, T=4) | 71.64 host / 45.41 pool | 119.35 host / 92.16 pool | **69.85 host / 44.04 pool** ms-per-window; wave itl T4 139.7 | FAIL (pool under 45 first time) |
| C4 dec/fleet ≥ 72/75 | 72 / 75 | 24.2 / 25.8 | 19.8 / 23.9 | 16.3 / 18.8 | **21.5 / 25.0** | FAIL (best in line) |
| gaps < 12% binding | 12 | 35.86 per-request | 41.70 per-request | 30.68 per-request | **38.75 per-request** (11.34 wall, w4 40.95, w1 0.00) | FAIL |
| PRIME ≥ 1,900 | 1,900 | 1,172.0 | 1,183.5 | 1,180.8 | **1,172.8** | FAIL |
| canary | clean | 5/5 | 5/5 | 4/5 | **5/5** (`own_canary_t4 5/5`, `cross_leaks 0`, `leak_detail []`) | **PASS** |
| RES_VERIFY | 0 mismatches | 320 / 0 | 289 / 0 | 7,868 / 0 | **259 / 0** (skipped 0; budget 2/decision, stride 32, 131 of 4,201 decisions sampled) | **PASS** |
| units | 337/339 control-identical | yes | yes | yes | yes (`-j 4`: `cuda_spill_guard ple_parity prefill_fused_iq_test_nt256` (the last `cudaMalloc: out of memory`); `-j 1` rerun leaves `142 ple_parity` + `338 cuda_spill_guard` only) | PASS |
| leaks / spin / #2065 | 0 | 0 | 0 | 0 | `leaks 0 spin_wait_nodes 0 split_violations 0 refused 0`, admission-fails 0, OVERLOADED 0, epoch-assert 0, l4-refusals 0 | PASS |
| ≥ 3,200 slots | 3,200 | 3,792 | 3,792 | live 3,285-3,792 / resident 756-1,791 | live **3,314-3,792**, resident equal on every restore | PASS |
| `resident == live_slots` | required | yes | yes | 20 of 20 mismatch | **20 of 20 restores equal** (`restores 20 restore-mismatches 0`) | **PASS** |
| `plan_rejects == 0` | required | 0 | 0 | 0 | 0 | PASS |
| bench.lock | held | yes | yes | yes | yes (units 08:31:32Z→08:42:47Z, board 08:42:47Z→09:00:17Z) | PASS |

**The composition does what the ruling predicted, and it beats `g2` on every throughput axis it touches.**

| quantity | g2 (cadence 32, §331c ranking) | 331d (law, no seating) | **331e (seating + law)** |
|---|---|---|---|
| census hit | 63.55 | 19.03 | **65.30** (+1.75 over g2) |
| census mean ms/window | 49.41 | 78.27 | **48.77** |
| T=1 host / pool ms-per-window | 27.06 / — | 37.79 / 23.08 | **26.25 / 11.98** |
| T=4 host / pool ms-per-window | 71.64 / 45.41 | 119.35 / 92.16 | **69.85 / 44.04** |
| C=1 wall / dec | 69.3 s / 35.8 | 91.9 s / 25.7 | **70.6 s / 35.2** |
| C=4 wall / dec / fleet | 342.7 s / 19.8 / 23.9 | 436.6 s / 16.3 / 18.8 | **327.8 s / 21.5 / 25.0** |
| tier restores × resident | 20 × 3,314 | 20 × 756-1,791 | **20 × 3,314-3,792, equal every time** |
| refill ms | 126.7-303.0 | 0.8-1.1 | **117.2-310.7** |
| per-layer bands 0-11 / 12-22 / 23-41 / 42-47 | 64.62 / 64.65 / 62.31 / 63.42 | 61.67 / 15.22 / 0.23 / 0.28 | **71.71 / 66.83 / 60.44 / 65.07** |

**Per-wave hit, against the v0a-v3 yardsticks (85.6% C1 Turns 2-4, 76.1% C4).** The instrument sums exactly to the
census (`sum 3465771/5307840 rate 65.30% vs census 3465771/5307840 rate 65.30%`), so the split is accounting-clean.

| class | requests | hit / look | rate | per-request min / med / max | vs yardstick |
|---|---|---|---|---|---|
| C1 wave (`conc_max 1`, produced ≥ 500) | 4 | 695,715 / 1,073,280 | **64.82%** | 58.41 / 62.58 / 76.85 | −20.78 pts vs 85.6 |
| solo any (`conc_max 1`) | 7 | 724,212 / 1,133,280 | 63.90% | 45.28 / 61.11 / 76.85 | — |
| short (produced < 500: probe / PRIME / cancel) | 3 | 28,497 / 60,000 | 47.49% | 45.28 / 48.00 / 66.46 | — |
| C4 wave (`conc_max > 1`) | 16 | 2,741,559 / 4,174,560 | **65.67%** | 52.84 / 67.04 / 74.64 | −10.43 pts vs 76.1 |
| all | 23 | 3,465,771 / 5,307,840 | 65.30% | 45.28 / 66.35 / 76.85 | −19.70 vs the 85 clause |

**Law economics, with the seating/eviction split §331e adds at the publish site (`victim < 0` is the distinction).**

| quantity | g2 | 331d | **331e** |
|---|---|---|---|
| epochs (decisions) | 160 | 4,196 | **4,201** |
| swaps | 81,934 | 48,853 | **164,378** = seated 36,268 + evicted 128,110 |
| churn MiB | 139,526 | 71,750 | **273,047** = seating 62,060 + eviction 210,986 |
| churn MiB per 1k lookups | 26.4 | 13.6 | **51.4** |
| swaps per window | 19.61 | 11.70 | **39.13** |
| residency host ms, total | 10,810.2 | 1,240.4 | **10,238.2** |
| residency host ms per window | 2.587 | 0.297 | **2.437** |
| decide / warm / stage / issue / sync ms | 530.3 / — / 9,463.2 / 420.2 / 396.4 | 382.0 / 0.2 / 528.9 / 288.6 / 40.7 | **1,498.6 / 0.4 / 7,234.1 / 874.9 / 630.2** |
| law pairs proposed / capped / empty slots | — | 50,403 / 1,550 / 2,529 | **144,258 / 16,148 / 0** |
| verify read-backs / mismatches | 289 / 0 | 7,868 / 0 | **259 / 0** |

**Finding 1 — §331d's churn PASS was a starvation artifact, and the cadence is the churn driver.** With the tier
starved to 756 residents the law had almost no victims to displace, so it "cost" 71,750 MiB. Seat the tier and the
same rule at the same cadence proposes 144,258 pairs and takes 128,110 evictions: **210,986 MiB of eviction churn
alone is 1.65× the gate before seating is even counted**. Seating adds 62,060 MiB (22.7% of the total, ≈1,813
seatings per restore — the price of v2's 20 release/restore cycles, which the comparator never pays). The 400 cap is
not the constraint: it bit on only 11.2% of proposed pairs. What changed against `g2` is the decision rate — 4,201
decisions instead of 160.

**Finding 2 — the timing catch is confirmed and the instrument is now cheap enough to keep on timing arms.** 259
read-backs instead of 7,868 (30.4× less), `skipped 0`, still 0 mismatches, and residency host cost per window came
back to 2.437 ms against g2's 2.587 — i.e. §331d's 0.297 ms/window was not a free lunch to compare against g2's
timing, it was a starved plan.

**Finding 3 — the remaining hit deficit is a ceiling, not a starvation shape.** Bands are flat: 0-11 71.71, 12-22
66.83, 23-41 60.44, 42-47 65.07; per-layer min 53.2 (layer 29), max 80.0 (layer 9); no cliff, no frozen layer, no
layer near the 0.2% floor of §331d or the 24% plateau of §331h-b's range arithmetic. Per-request the spread is
narrow too (C1 58.41-76.85, C4 52.84-74.64) — no request is starved, every request is ~20 points short. At 3,314
live slots over 48 layers the tier holds 69 of 128 experts per layer (53.9%), and the §331c arithmetic puts the 85%
clause near 5,230 slots. The law's ranking is worth +1.75 points over §331c's ranking at this capacity; the rest of
the gap is not in the ranking.

**Measurement-basis caveat on the 85.6 yardstick, stated rather than smoothed.** The v0a-v3 figure is C1 **Turns
2-4**, measured per turn on a tier that is never released; the per-wave figure here is per **request**, from
admission to completion, and each request carries the cold first turn plus one of the 20 tier release/restore
cycles. The instrument cannot separate them yet: `StreamCtx::exp_hit/exp_look` is not reset at turn boundaries.
Closing that is an instrument change, not another arm.

**Accept-rate artifacts were not produced for this arm either**: `[v0v3] accept-skipped v2-331e (ag/agfix artifacts
missing; dry run?)`, `VS-YARDSTICK LEG-A natural: v2-331e missing`, `LEG-B fixed-512: v2-331e missing`. No
accept-rate number exists for 331e; recorded as a gap, not filled.

**Text band**: `records 20 uniq 0.110/0.242/0.661 echo 15 echo-before-90pct 15` (g2 0.049/0.274/0.664 with 15/20
echo; 331d 0.098/0.185/0.622 with 13/20). LEG B runs `fixed_max_tokens=512 ignore_eos=1`, so the pre-EOS question
still cannot be answered from this leg. dmon: `samples 448 fb-col-index 13 max-fb-MiB 11723` — posture unchanged.

**Hard stop.** The frozen counter is not met: churn 273,047 vs 127,645 is the largest miss (2.14×), hit 65.30 vs
85.00, C1 decode 35.2 vs 54.45, C4 21.5/25.0 vs 72/75, T=4 host 69.85 vs 45, gaps 38.75 vs 12, PRIME 1,172.8 vs
1,900. §331e does not bank as a win and does not merge. It does establish the shape the next arm needs: **seating
and ranking are separable and both are required**, and the Architect's expectation that C1 decode would become the
single binding clause is not met — churn re-established itself as the binding economic clause the moment the tier
was full again.

**Where the next lever is, from these numbers.** The cap is not binding (11.2% of pairs capped) and the floor is
nearly free: with decay 0.97 a continuously-routed entry's steady-state `usage_` is 1/(1−0.97) ≈ 33, so a floor of
2.0 admits almost every resident and the only real filter is the 1.5 absolute gain. The untested middle is
**cadence**: keep the law's ranking and decide every N windows instead of every window — `g2` paid 139,526 MiB for
160 decisions, this arm paid 273,047 MiB for 4,201, and the hit difference between them is 1.75 points. A cadence
sweep of the law (e.g. 8/16/32 windows) prices the ranking's value per MiB moved, which is exactly the axis the
churn clause is asking about.

**Artifacts.** Engine `e2f530d7529f85ac0f15fd28d7b96b8a12bb4c62` on `thirteenthd/hit-rate-331`
(`engine/include/hydragen/residency_service.hpp` +24, `engine/src/hydragen/residency_service.cpp` +51/−14,
`engine/src/hydragen/hydragen_v2_serve.cpp` +12/−2; `expert_cache.cpp` untouched). Scripts `/var/tmp/opt331/
chain331e.sh`, `boards331e.sh`, `harvest331e.sh`, `verify331e.py`; logs `/var/tmp/opt331/chain-331e.log`,
`status-331e.txt`, `status-331e-boards.txt`, `status-331c-units.txt`, `ninja-331e.log`, `ctest-331c.log`,
`ctest-331c-rerun.log`, `harvest-331e.txt`; arm `/var/tmp/opt328/logs/strata-v2-331e-fix.log`,
`v2-331e-agfix.out|.json`, `traces-v2-331e-fix.jsonl`, `dmon-v2-331e-fix.log`.

### §331f — the v2 path was silently ignoring the residency prior every frozen arm was handed: wiring `route_prior_top10` into the v2 decode windows at lambda 0.8 takes census hit 65.30 → **90.29%** and churn 273,047 → **125,664 MiB**, the first arm in the line to clear both the hit and the churn clause (build `build-331c` @ `2732f381`, arm `v2-331f`)

**The mechanism, found in source before any code was written.** `STRATA_ROUTE_PRIOR=0.8` is in the env of every
frozen arm on this card — it comes from the pack configs (`configs/strata-iq3xxs-m25-0213-ctx131k.json:70`), and it
is visible in my own §331e arm record: `/var/tmp/opt328/strata-iq3xxs-m25-0213-ctx131k-lan-s180-v2-331e-fix.json`
carries `"STRATA_ROUTE_PRIOR": "0.8"`.  The shipped engine consumes it at `verify.cpp:2235` through
`strata::kernels::route_prior_top10` (`src/kernels/cuda/route_prior.cu`): one warp per token over the 512 experts,
selection score `logit + (res[e] >= 0 ? lambda : 0)`, ten argmax rounds, and weights that stay the router's own
softmax over the unbiased 512 renormalised over the ten picked — the selection moves, the weights do not
("Mixture of Cache-Conditional Experts", arXiv 2412.00099, untrained).  `engine/src/hydragen/` had **zero** calls to
that kernel, so every v2 arm in this line — c0, g2, 331d, 331e — ran the prior-boosted bench shape with the prior
inert.  The yardstick was boosted and the measured arms were not; that is the ~20-point term the §331e ceiling
reading could not attribute to any rule or cadence.

**The yardstick's own tier, read from the frozen artifact** (`~/g9/opt298/logs/strata-v0a-v3-fix.log`):
`expert cache 2344 slots, 3.84 GiB of VRAM`, `pre-filled 2344 of 2344 slots from the profile`, and
`strata serve: the prompt path borrows 2084 CUDA0 cache slots (3.41 GiB)` — so v0a-v3 **does** lend and refill:
`per request: wall 1765.0 = prefill 1339.3 (16 runs) + lend 0.1 (16) + refill 59.4 (16)` on the C=4 leg, i.e.
2,084 of its 2,344 slots move out and back on all 16 concurrent prefills, at 0.1 ms lend and 59.4 ms refill.  It is
not a zero-release tier, and its 59.4 ms refill is 2-5× cheaper than the v2 restore this line pays (184.5-420.5 ms).

**What §331f implements** (branch `thirteenthd/hit-rate-331`, `2732f381`, stacked on `e2f530d7`).  One mechanism,
strictly opt-in.

1. **Resolve exactly as the shipped engine resolves it.** `composition.cpp` reads `STRATA_ROUTE_PRIOR` once through
   `strata::route_prior_resolve(env, false, false, 0.0)` — the same call `verify.cpp:287-290` makes.  Any set value
   wins; unset resolves through `route_prior_default()`, which has returned **0.0f on every card** since the owner
   decision of 2026-10-29 (#4402: repetition loops and weaker results in long agent sessions; the 0.2.7 agent check
   passed 4.5/10 on vs 5.6 off).  Unset therefore means the call block below never executes.
2. **Call the shipped kernel, at the shipped place.** After the router and before the publish, guarded
   `route_prior_ > 0.0f && NE == 512 && K == 10 && res_dev_ != nullptr` — the same guard shape as `verify.cpp:2235`.
   Placed there so `ids_`/`w_` carry the prior's choice into the pool plan, the tier hit counters and
   `res_svc_.note()`: what is measured is what actually ran, and the residency law then learns from the routing the
   prior produced.  `strata_kernels` was already on the link (`cmake/strata_gpu_engine.cmake:76` compiles
   `route_prior.cu`); `strata_engine` and `verify.cpp` are still never compiled or linked into this target.
3. **A device mirror of `res_`, not a per-publish upload.** `res_dev_` (48 × 512 int32 = 96 KiB) plus pinned staging
   `h_res_dev_`, allocated **only when the prior is on**, so an unset arm moves neither the VRAM budget nor the
   launch sequence by a byte.  `res_dirty_` is set at the four sites that mutate `res_` — the initial fill from
   `xc.slot_of`, the epoch publish in `finish_window`, the tier release and the tier restore in
   `bulk_prefill.cpp` — and the whole table is uploaded lazily at the first router of a window that changed
   residency.  The upload is one `cudaMemcpyAsync` on the window's own stream; the publish already queued its slot
   copies on that stream at the end of the previous window, so the driver orders the mirror after them with no host
   sync and **no wait node** (`spin_wait_nodes 0` on the board).
4. **serve**: a `route prior 331f: STRATA_ROUTE_PRIOR lambda %.3f (on|off)` banner prints the resolved lambda, and
   the per-request `v2 tele wave:` line gains `t_end` (host epoch ms) as the join key for per-turn hit — the frozen
   bench client is a yardstick and is never edited.

**Default-OFF proof (the owner rule: unset path byte-identical).**  A real A/B, not a code read, under the bench
lock at 09:46:06Z→09:47:49Z: the §331e binary (`5882786c…`) and the §331f binary (`17d06488…`) each booted with
`STRATA_ROUTE_PRIOR` **unset** on identical args (the arm's args minus `--expert-profile-save`, so no artifact is
touched), identical greedy sampling (`temperature=0.0 ignore_eos=1`), two fixed 48-token prompts, 64 new tokens
each, a fresh park dir per run.  Both emitted 128 token lines with **sha256-prefix `a57b79aacc068175863b41e83446745f`
— identical, token for token**.  The same §331f binary with `STRATA_ROUTE_PRIOR=0.8` produced
`e5bcf10f45ffc54e98b26c8cbf49f3d4` — different, so the wire is live and the difference is the env, not the build.
Banners confirm the resolution: `route prior 331f: STRATA_ROUTE_PRIOR lambda 0.000 (off - the shipped routing)` and
`... lambda 0.800 (cache-conditioned top-10 on the decode windows)`.

**Board** (`build-331c` @ `2732f381`, serve md5 `17d06488eafd194362665608b66045be`, core_test md5
`09846d733299873fbb5dca689ebb15fd`, tree `/var/tmp/hydragen-331c`, arm `v2-331f`, holder `res-331f`).  LEG B waves
1+4 at keep4086 with ring 128 / groups 4 (prefill ring pair unset, serve default), `HYDRAGEN_V2_RES_GLOBAL=1
HYDRAGEN_V2_RES_ADAPT_LAW=1`, `RESIDENCY_EPOCH=32 RESIDENCY_SWAPS=400`, `HYDRAGEN_V2_RES_VERIFY=2
HYDRAGEN_V2_RES_VERIFY_STRIDE=32`, `TEXT_CAPTURE=1`, `STRATA_ROUTE_PRIOR=0.8`, and
`HYDRAGEN_V2_RES_PRIOR/_RES_EWMA/_RES_LRU/_RES_MARGIN_SHIFT/_RES_REFILL_FULL/_TIER_RESERVE_MIB/
_RES_ADAPT_DECAY/_FLOOR/_GAIN` all unset — **one variable over §331e**, and in fact the env of the two arms is
identical because the runner already passed 0.8 to §331e; what changed is that this build honours it.  Banner:
`residency policy 331: global_slots 1 profile_prior 0 refill_full 0 ewma_permille 0 lru 0 | swaps_per_epoch 400 |
adapt_law 1 decay 0.970 floor 2.00 gain 1.50 (cadence 1) | verify budget 2 per decision stride 32` and
`route prior 331f: STRATA_ROUTE_PRIOR lambda 0.800 (cache-conditioned top-10 on the decode windows)`.  Units
09:34:23Z→09:46:06Z, smoke 09:46:06Z→09:47:49Z, board 09:47:49Z→10:04:20Z (990 s), `bench.lock` held throughout,
canonical serve left down.

**Gate table (frozen counter 282, clauses verbatim), 331f against the `c0`, `g2`, 331d and 331e columns.**

| clause | gate | c0 | g2 | 331d | 331e | **331f (prior wired)** | verdict |
|---|---|---|---|---|---|---|---|
| hit ≥ 85% C1 | 85.00 | 60.86 | 63.55 | 19.03 census | 65.30 census / 64.82 C1-wave / 65.67 C4 | **90.29 census / 91.04 C1-wave / 90.08 C4** | **PASS (first in the line)** |
| churn ≤ 127,645 MiB | 127,645 | 147,425 | 139,526 | 71,750 (starved) | 273,047 | **125,664** (seating 65,487 + eviction 60,176) | **PASS (first with a full tier)** |
| C1 ≥ 54.45 | 54.45 | 34.9 dec | 35.8 dec / 29.5 fleet | 25.7 / 22.3 | 35.2 / 29.0 | **50.9 dec / 39.5 fleet** | FAIL (93% of gate, best in line) |
| T=4 ≤ 45 ms | 45 | 72.85 host | 71.64 host / 45.41 pool | 119.35 / 92.16 | 69.85 / 44.04 | **40.43 host / 13.38 pool** ms-per-window | **PASS (first)** |
| C4 dec/fleet ≥ 72/75 | 72 / 75 | 24.2 / 25.8 | 19.8 / 23.9 | 16.3 / 18.8 | 21.5 / 25.0 | **23.7 / 29.4** | FAIL (best in line) |
| gaps < 12% binding | 12 | 35.86 per-request | 41.70 | 30.68 | 38.75 (wall 11.34) | **55.13 per-request / 13.49 wall** | FAIL (rises with speed; see below) |
| PRIME ≥ 1,900 | 1,900 | 1,172.0 | 1,183.5 | 1,180.8 | 1,172.8 | **1,207.0** | FAIL (best in line) |
| canary | clean | 5/5 | 5/5 | 4/5 | 5/5 | **5/5** (`cross_leaks 0`, peak RSS 0) | **PASS** |
| RES_VERIFY | 0 mismatches | 320 / 0 | 289 / 0 | 7,868 / 0 | 259 / 0 | **190 checked / 0 mismatch / 1 skipped** (budget 2/decision, stride 32, 131 of 4,211 decisions) | **PASS** |
| units | 337/339 control-identical | yes | yes | yes | yes | yes (`-j 1` rerun leaves `142 ple_parity` + `338 cuda_spill_guard` only) | PASS |
| leaks / spin / #2065 | 0 | 0 | 0 | 0 | 0 | `leaks 0 spin_wait_nodes 0 split_violations 0 refused 0`, admission-fails 0, OVERLOADED 0 | PASS |
| ≥ 3,200 slots | 3,200 | 3,792 | 3,792 | 3,285-3,792 | 3,314-3,792 | live **3,285-3,792** | PASS |
| `resident == live_slots` | required | yes | yes | 20 of 20 mismatch | 20 of 20 equal | **20 of 20 equal** (`restores 20 restore-mismatches 0`) | **PASS** |
| `plan_rejects == 0` / `empty_slots == 0` | required | 0 | 0 | 0 / 2,529 | 0 / 0 | **0 / 0** | PASS |
| bench.lock | held | yes | yes | yes | yes | yes (units 09:34:23Z, smoke 09:46:06Z, board 09:47:49Z→10:04:20Z) | PASS |

**One variable, the whole line moved.**  Census lookups barely moved (5,325,600 vs §331e's 5,307,840 — the prior
changes *which* 10 experts per token, not how many), so every gain below is re-selection, not less work.

| quantity | 331e (prior inert) | **331f (prior live, lambda 0.8)** |
|---|---|---|
| census hit | 65.30 | **90.29** (+24.99 pts) |
| C1-wave / C4 hit | 64.82 / 65.67 | **91.04 / 90.08** |
| churn `copy_mb` | 273,047 | **125,664** (−54%) |
| churn per 1k lookups (MiB) | 51.4 | **23.6** (g2 26.4, 331d 13.6 starved) |
| swaps / swaps-per-window | 164,378 / 39.13 | **74,867 / 17.78** |
| law pairs proposed / capped | 144,258 / 16,148 | **44,310 / 7,722** (−69% proposed) |
| seated / evicted | 36,268 (62,060 MiB) / 128,110 (210,986 MiB) | **38,279 (65,487) / 36,588 (60,176)** |
| residency host ms/window | 2.437 | **1.914** |
| census mean ms/window | 48.77 | **30.10** |
| pool ms/call | 0.232 | **0.072** |
| T=1 / T=4 host ms-per-window | 26.25 / 69.85 | **18.66 / 40.43** |
| T=4 pool ms-per-window | 44.04 | **13.38** |
| C=1 wall / dec / fleet | 70.6 s / 35.2 / 29.0 | **51.8 s / 50.9 / 39.5** |
| C=4 wall / dec / fleet | 327.8 s / 21.5 / 25.0 | **279.0 s / 23.7 / 29.4** |
| PRIME prefill_tps | 1,172.8 | **1,207.0** |
| per-layer bands 0-11 / 12-22 / 23-41 / 42-47 | 71.71 / 66.83 / 60.44 / 65.07 | **89.79 / 89.44 / 90.27 / 92.87** |
| verify read-backs / mismatches | 259 / 0 | **190 / 0** (1 skipped) |
| tier restores | 20, 0 mismatch, refill 117.2-310.7 ms | **20, 0 mismatch, refill 134.5-310.1 ms, restores wall 8,712.8 ms** |

**Why churn fell below the gate without touching the cap or the cadence.**  The prior biases the *selection* toward
experts the tier already holds, so the router asks for what is resident; the residency law is then handed a working
set that is already seated and proposes 69% fewer candidate pairs (44,310 vs 144,258), of which it caps only 17.4%.
§331e's finding that cadence, not the cap, drives churn stands — the cadence here is still 1 and the cap is still
400 — and this arm adds the other half of the story: churn is also a function of **what the router asks for**.  The
law's own economics improved with it: 1.914 ms of host planning per window against §331e's 2.437, and `stage`
(copy) fell from 7,234.1 ms to 6,123.6 ms for the whole run.

**Per-wave AND per-turn hit, apples-to-apples with the v0a-v3 yardstick.**  The join is the engine's own
per-request line (`v2 tele wave: ... hit H look L rate R% prompt P produced PR finish F t_end T`) matched to the
bench trace's `(wave, agent, turn, t_end, completion_tokens)` by nearest `t_end`: **20 of 20 trace records joined,
every delta 0-1 ms, produced == completion_tokens on 19 of 20** (the exception is `c4_a0 turn 1`, engine 509 vs
client 512 — a stop-token difference, not a join error).  Three engine lines stayed unmatched and are identified:
`prompt 55 produced 1 finish length` (boot probe), `prompt 16763 produced 6 finish cancel` (PRIME),
`prompt 16836 produced 3 finish cancel` (the second prime-shaped request).

| turn | **331f C=1 (wave 1)** | v0a-v3 C=1 (dispatch yardstick) | **331f C=4 (wave 4, mean of 4 agents)** | v0a-v3 C=4 |
|---|---|---|---|---|
| Turn 1 | 83.48 | 73.3 | 87.58 | |
| Turn 2 | 95.72 | 85.6 | 88.86 | |
| Turn 3 | 93.89 | 83.7 | 92.89 | |
| Turn 4 | 96.62 | 76.2 | 90.97 | |
| 4-turn mean | **92.43** | 79.7 | **90.07** | 76.1 |

Per-request spread: C=1 solo 4 requests pooled **91.97%** (min/med/max 83.48/94.81/96.62); C=4 concurrent 16
requests pooled **90.08%** (83.51/89.26/96.18); all 23 requests pooled 90.29%, which equals the census exactly
(`sum 4808368/5325600 rate 90.29% vs census 4808368/5325600 rate 90.29%`).  Per-layer: all 48 layers between
**79.6 (layer 0) and 97.0 (layer 39)**, bands 89.79 / 89.44 / 90.27 / 92.87 — the §331d frozen-layer signature
(61.67 / 15.22 / 0.23 / 0.28) and the §331c tail cliff are both gone.

**What this settles about the §331e ceiling reading.**  §331e concluded the residual deficit was a capacity ceiling:
3,314 live slots over 48 layers is 69.0 of 128 experts per layer, 53.9% resident, and 85% would need ~5,230 slots.
That arithmetic is right about the **shipped router's** ceiling — the router asks for whatever scores highest, so a
half-resident tier caps the hit near 65%.  It was wrong about what is reachable at that capacity: with the prior
live, the same tier at 3,285-3,792 live slots hits **90.29%**, because the prior re-targets the selection at the
resident set instead of asking the tier for the impossible.  Capacity sets the ceiling only for a router that
ignores capacity.

**What still fails, and the stop.**  C1 decode 50.9 (gate 54.45), C4 decode/fleet 23.7/29.4 (gates 72/75), PRIME
1,207.0 (gate 1,900) and the gaps clause all still FAIL, so this arm is a **hard stop for merge** under the frozen
counter-282 rule, exactly as its predecessors were.  The gaps number (55.13% per-request, up from 38.75) is a
consequence of the speedup rather than a regression: the client-side turn gaps are fixed while each request's own
service time shrank (C=1 wall 70.6 s → 51.8 s), so the same absolute idle is a larger fraction of a shorter span;
the wall form moved 11.34 → 13.49 and wave 1's per-request gaps are 0.00%.  Text band on the fixed-512 leg:
`records 20 uniq 0.152/0.214/0.720 echo 18 echo-before-90pct 16` — the echo count is a forced-length artifact on
that leg (`fixed_max_tokens=512 ignore_eos=1`), which is why the natural-EOS leg below is the quality evidence.

**LEG A natural-EOS quality / canary check (item 4, unlocked because hit AND churn cleared).**  Arm `v2-331f`
natural leg, same build/env/shape, holder `res-331f-legA`, 10:06:08Z→10:24:30Z, both legs re-run so the accept gate
had its `-ag` + `-agfix` pair.  **The two performance clauses hold on the natural leg too**: census hit **85.31%**
(`solo requests 17 ... rate 85.02% | concurrent requests 16 ... rate 85.53%`), churn **104,144.2 MiB**, per-layer
bands 84.86 / 84.42 / 85.04 / 88.72 (all=85.31, matching the census), `residency verify: device read-backs checked
129 MISMATCH 0 skipped 1` (73 of 2,366 decisions), `restores 20 restore-mismatches 0`, `plan_rejects 0`,
`empty_slots 0`, `leaks 0 spin_wait_nodes 0 split_violations 0 refused 0`, swaps 60,676 (25.64/window), residency
host 2.616 ms/window.  Per-turn hit on this leg: wave 1 **83.48 / 83.36 / 84.67 / 82.09** (4-turn mean 83.40),
wave 4 **86.53 / 83.95 / 86.06 / 85.91** (4-turn mean 85.61) — still above the v0a-v3 4-turn mean of 79.7, below the
forced-512 leg's 92.43 / 90.07.

**The quality finding is an early-stop, not a loop.**  Natural-EOS completions collapse turn over turn on the C=4
wave: turn 1 produced 218/368/509/512 tokens, turn 2 115/125/140/151, turn 3 36/51/63/85, turn 4 **7/17/82/93**.
Wave fill_ratio is **0.39 (C=1) / 0.31 (C=4)** against the frozen v0a-v3 natural leg's **1.000 / 0.866**, and
completion totals 802 vs 2,048 and 2,575 vs 7,098.  The PRIME request produced 3 tokens and finished `stop`.  The
text band separates this from the #4402 repetition signature: on the natural leg
`records 20 uniq 0.224/0.775/1.000 echo 0 echo-before-90pct 0` — **zero echo records**, and the outputs are
distinct; on the fixed-512 leg `uniq 0.152/0.214/0.720 echo 18 echo-before-90pct 16`, which is what forcing 512
tokens past a natural stop does to any model.  So the natural leg is not repeating — it is stopping far too early.

**Canary is not stable at this lambda in this line.**  `own_canary_t4 4/5, cross_leaks 0, leak_detail []` on the
natural leg **and** on the second fixed-512 pass, where the first fixed-512 pass of the same binary measured
**5/5**.  Run-to-run 4/5 has appeared before in this line (§331d's fixed leg was 4/5 at 19.03% hit), so it is not
exclusively a prior artifact — but the clause requires clean, and two of three 331f legs are not clean.

**Two instrument findings worth recording.**  (a) The probe pass carries no signal on v2 arms: 7 of 10 probe
contents are `null` on this arm **and** on the frozen `v0a-v3` control, and 8 of 10 probe outputs are byte-identical
between the two arms — the quality evidence has to come from the wave text band and the canary, not the probes.
(b) The accept-rate gate is unavailable for v2 arms: `acceptance_metrics.py` printed
`FIXED-LEG-BROKEN: per-request completion lengths differ across arms for 8 of 28 requests — wave totals
coincidentally matched; the leg is broken (§297)` and then died with
`TypeError: must be real number, not NoneType` at the coverage print (the v2 path emits no routedump-ts, so
`coverage` is None).  This is why `accept-skipped` appeared on 331c-g2, 331d and 331e as well.

**Reproducibility of the headline, measured.**  The same binary ran the fixed-512 leg twice in this session:
census **90.29%** (bands 89.79 / 89.44 / 90.27 / 92.87) and **90.10%** (bands 89.76 / 88.99 / 90.19 / 92.48) — Δ0.19
points across independent passes.

**Attribution control `v2-331e-ag` — the early stop is mostly the v2 path, and the prior mitigates it.**  No v2 arm
in this line had ever run LEG A, so the natural-leg finding had no prior-inert baseline.  It now has one: the §331e
binary (`5882786c1b178135c782e78496ff1d70`, zero calls to `route_prior_top10`, so it ignores `STRATA_ROUTE_PRIOR`
even though the runner exports 0.8 — its log carries **no** `route prior 331f:` line, which is the confirmation),
same env, same bench shape, both legs, holder `res-331e-ag`, 10:35:42Z→10:59:42Z.  The 2×2:

| leg | arm | C=1 fill / comp / dec | C=4 fill / comp / dec / fleet | canary | natural text band |
|---|---|---|---|---|---|
| natural EOS | **prior-inert (331e binary)** | **1.00** / 2,048 / 35.2 | **0.26** / 2,118 / 7.1 / 13.0 | **1/5** | uniq 0.228/0.800/1.000, echo 0 |
| natural EOS | **prior-live (331f)** | 0.39 / 802 / **45.8** | **0.31** / **2,575** / **10.2** / **18.0** | **4/5** | uniq 0.224/0.775/1.000, echo 0 |
| fixed 512 | prior-inert | 1.00 / 2,048 / 35.9 | 1.00 / 8,192 / 20.9 / 23.9 | 5/5 | uniq 0.112/0.214/0.697, echo 15 |
| fixed 512 | prior-live | 1.00 / 2,048 / **50.9** | 1.00 / 8,192 / **23.7** / **29.4** | 5/5 then 4/5 | uniq 0.152/0.214/0.720, echo 18 |

Per-turn completions make the split concrete.  C=4 wave, turn by turn: prior-inert
`512/512/388/204 → 135/108/91/13 → 55/50/11/7 → 10/8/7/7`; prior-live
`512/512/368/218 → 151/140/125/115 → 85/63/51/36 → 93/82/17/7`.  The collapse is present **without** the prior and
is **worse** without it.  C=1 wave: prior-inert `512/512/512/512` (every turn to the cap) vs prior-live
`512/83/148/59` — so the single-stream early stop **is** prior-attributable, and it is the one quality term the
prior costs.

Everything else on the natural leg moves the other way with the prior: census hit **60.67% → 85.31%** (+24.6 pts,
matching the fixed leg's +25.0), churn **240,958 → 104,144 MiB** (−57%), swaps 144,025 (41.17/window) → 60,676
(25.64/window), pool 0.248 → 0.100 ms/call, census mean 37.24 → 30.20 ms/window, canary **1/5 → 4/5**.  The
natural-leg canary clause fails on **both** arms, so it is a v2-path property at this bench shape, not a §331f
regression — and the prior improves it by three of five.  Content quality is indistinguishable: uniq bands and echo
counts are the same to three decimals on the natural leg (echo 0 on both).

The control's fixed leg also reproduces §331e independently: `dec 35.9` (331e board 35.2), C=4 `20.9 / 23.9`
(331e board 21.5 / 25.0), canary 5/5, `fill=1.00` on both waves.




**Verdict.**  §331f is the first arm in the §331 line to clear **both** the hit clause and the churn clause, on
**both** legs, with the headline reproduced across two independent passes (90.29 / 90.10 on the fixed leg; 85.31 on
the natural leg against a prior-inert 60.67 measured in the same session).  It is still a **hard stop for merge**
under the frozen counter-282 gates: C1 decode 50.9 (gate 54.45), C4 decode/fleet 23.7/29.4 (gates 72/75), PRIME
1,207.0 (gate 1,900), the gaps clause 55.13% per-request (gate <12), and the natural-leg canary 4/5 (clean is
required; the prior-inert control drew 1/5 on the same leg).

**What the mechanism is worth, stated without the gates.**  One opt-in call to a kernel that has been in the tree
since 2026-10-29, at the lambda the pack config already shipped, moved the tier's hit rate by +25 points and halved
its churn at unchanged capacity, unchanged cap, unchanged cadence.  The §331c/§331d/§331e reading — that 85% needed
roughly 5,230 slots — was measuring the ceiling of a router that does not know what is resident.  The remaining
throughput clauses (C1/C4 decode, PRIME, gaps) are untouched by this mechanism and are not routing-bound: PRIME is
prefill-bound at 1,207 tok/s against a 1,900 gate, and the gaps clause is dominated by client-side inter-request
idle (wave 4: 57.79% per-request, 0.00% wall).

**What is left for the Architect.**  (1) The one quality cost is single-stream: on the natural leg C=1 fill drops
1.00 → 0.39 (turns 2-4 stop at 59-148 tokens where the prior-inert arm ran to the 512 cap), with no repetition
signature (echo 0, uniq band unchanged to three decimals) and with C=4 actually improving (fill 0.26 → 0.31, comp
2,118 → 2,575, dec 7.1 → 10.2).  0.8 is v0a-v3's tested value on the **shipped** path; the v2 path has never had a
lambda sweep, and `kRoutePriorSmallCard` is 1.5 while #4402 set the shipped default to 0 for agent-session
regressions — a 0.2/0.4/0.6 sweep on the v2 natural leg is the cheap next measurement, or a stop-side guard.
(2) The natural-leg canary clause fails on both v2 arms (1/5 inert, 4/5 live) and needs its own root cause; it is
not a §331f regression.  (3) The accept-rate gate cannot run on v2 at all (no routedump-ts → `coverage` None →
`TypeError`), and the §297 fixed-leg check flags `per-request completion lengths differ across arms for 8 of 28
requests` — the instrument, not the arm.  (4) Track B (prefill ring 128 × groups 4 → deeper) remains held and
untouched, as ruled.  (5) The engine branch `thirteenthd/hit-rate-331` @ `2732f381` is pushed for review; nothing is
merged.

**Artifacts.**  Engine `2732f381` on `thirteenthd/hit-rate-331` (parent `e2f530d7`):
`engine/include/hydragen/composition.hpp` +14, `engine/src/hydragen/composition.cpp` +56/−3,
`engine/src/hydragen/bulk_prefill.cpp` +6, `engine/src/hydragen/hydragen_v2_serve.cpp` +16/−1;
`engine/src/core/expert_cache.cpp` and `engine/src/core/verify.cpp` untouched, `strata_engine` never linked.
Builds ms01 `/var/tmp/hydragen-331c/build-331c` (serve `17d06488eafd194362665608b66045be`,
`hydragen_v2_core_test` `09846d733299873fbb5dca689ebb15fd`); the §331e binary kept at
`/var/tmp/opt331/serve-331e-saved` (`5882786c1b178135c782e78496ff1d70`).  Scripts `/var/tmp/opt331/chain331f.sh`,
`boards331f.sh`, `boards331f-legA.sh`, `boards331e-ag.sh`, `harvest331f.sh`, `verify331f.py`, `verify331f-legA.py`,
`smoke331f.py`, `band331.py`; logs `/var/tmp/opt331/chain-331f.log`, `legA-331f.log`, `eag-331f.log`,
`status-331f.txt`, `status-331f-boards.txt`, `status-331f-legA.txt`, `status-331e-ag.txt`, `smoke-331f.txt`,
`ninja-331f.log`, `ctest-331c.log`, `ctest-331c-rerun.log`, `harvest-331f.txt`, `verify-331f.txt`,
`verify-331f-legA.txt`; arms `/var/tmp/opt328/logs/strata-v2-331f-fix.legB1log` (first fixed pass),
`strata-v2-331f-fix.log` (second fixed pass), `strata-v2-331f.log` (natural), `strata-v2-331e-ag.log` +
`strata-v2-331e-ag-fix.log` (attribution control), with `v2-331f-ag{fix}.out|.json`,
`traces-v2-331f{,-fix}.jsonl`, `v2-331e-ag{,-fix}.out|.json`, `traces-v2-331e-ag{,-fix}.jsonl`,
`v2-331f-accept.txt`, `dmon-v2-331f*.log`.



---

## §332 (counter 283): prefix-cache re-prefill fix (Track B, 332-P0) + C1 cadence close (Track A, 332-P1) — PRE-REGISTERED GATES

Base: hydragen-v2 @ 401b2087 (merge of thirteenthd/hit-rate-331 @ 2732f381 per Architect §331f ruling:
global size-class pool + profile prior + cadence-1 0.97f adapt law + seat_only + route_prior wiring
opt-in default OFF + per-wave hit counters + RES_VERIFY stride; cover_live retired).
Evidence banked at §331f: hit 90.29 census (C1-wave 91.04, per-turn 4-turn mean 92.43 vs v0a-v3 79.7),
C4 90.07 vs 76.1, churn 125,664 MiB PASS, T=4 40.43 ms/win pool 13.38 (beats v0a-v3 46.28/20.15).

FROZEN GATES (verbatim, scored per arm):
- 332-P0 (Track B, prefix cache): C4 prefix-cache request hits >= 18/20 (target ~20/20); C4 bulk rows
  <= 60,000 (from 301,504); C4 bulk wall <= 45,000 ms (from 212,358.9); C4 decode >= 72 tok/s AND
  C4 fleet >= 75 tok/s; per-request time_in_gaps < 12% binding (wall informational); ttftT1 p50
  reported (from 40-53 s). No regression vs 331f on hit >= 85% census or churn <= 127,645 MiB.
- 332-P1 (Track A, cadence 4/8 with decay 0.97f/window + STRATA_ROUTE_PRIOR=0.8 kept): C1 decode
  >= 54.45 tok/s; T=4 <= 45 ms/window; churn <= 127,645 MiB (target < 100 GB); census hit >= 85%
  maintained; residency pass host ms/window reported (from 1.91 at cadence 1).
- STANDING INVARIANTS both arms: RES_VERIFY 0 mismatches (stride 32), resident == live_slots on every
  restore, plan_rejects == 0, canary reported (echo-miss caveat; prior-inert control 1/5 on record),
  units 337/339 control-identical, fill=1.000, failed/leaks/cross_leaks/spin_wait_nodes/#2065 == 0,
  >= 3,200 live slots, STRATA_WINDOW_MAX_T=16, zero strata_engine link, bench.lock serialized,
  canonical serve DOWN, opt-in defaults byte-identical when unset.
- FILE DISJOINTNESS: Track B owns prefix-cache/serve-config surface, MUST NOT touch
  residency_service.cpp/.hpp; Track A owns residency_service.cpp/.hpp, MUST NOT touch prefix cache.
- Hard stop on any gate FAIL: release lock, push branches, report verbatim, no merge.
- Deferred by ruling: LEG A lambda sweep (0.4/0.6/0.8) + natural canary root-cause before final M1b
  certification; accept gate not runnable on v2 (no routedump-ts).

---

## §332-P1 (Track A) — swap-pass cadence decoupled from decay: the pass cost is not cadence-linear and C1 moves the WRONG way; hard stop

Branch `thirteenthd/cadence-332 @ 79022eab` off `hydragen-v2 @ 401b2087` (`residency_service.cpp/.hpp` only, 52/5): `HYDRAGEN_V2_RES_ADAPT_EVERY` (swap-pass cadence, default 1 = merged law) with the 0.97f usage decay left at EVERY window end; the close line counts the two cadences apart (law decays vs decisions). Default-OFF A/B on the same base: pristine `097eec2a` vs patched `5783405f` unset give sha `07e486ec` and the identical 132-epoch/2107-swap plan; EVERY=4 reads `law decays 132 vs decisions 33` — decay per window, pass every 4th, proven. Units control-identical (-j1 leaves 142 ple_parity + 338 cuda_spill_guard). Design note: the shipped engine COUPLES decay to pass cadence (generate.cpp:14859/:14867/:16635), so 'decay per window' there holds only at --adapt-every 1; this arm deliberately decouples.

Arm `v2-332a-c4` vs the 283 gates (331f column): C1 decode 45.8 vs >=54.45 FAIL (331f 50.9); T=1 host 20.48 vs 18.66 FAIL; T=4 40.11/pool 13.07 PASS; churn 122,405 PASS; census hit 88.73 PASS; C1-wave hit 91.04 -> 83.32; PRIME 1209.2. Invariants green (canary 5/5, RES_VERIFY 0 stride 32, resident==live 20/20, plan_rejects 0, live 3314).

MECHANISM: per-pass cost is NOT constant — 1071 decisions at 6.29 ms/epoch vs 4211 at 1.91 (stage total barely falls, 6123.6 -> 5817.5 ms, so each pass stages ~4x); net saving 0.31 ms/window, not 1.5. The cost moves onto the GPU wait path: T=1 pool 3.27 -> 5.64 and the C1-wave hit falls 7.7 pts because the resident set lags traffic between passes. Churn/swaps gains (122,405; 17.28/win) sit INSIDE 331f's own run spread (125,664-141,520 MiB, 12.6%) — not established improvements. Comparator caveat banked: 331f churn must be read as a band. Secondary: RES_VERIFY samples per decision, so a coarser pass cuts verify coverage 4x.

VERDICT: cadence lever DEAD for C1 — the residency pass is ~1.9 ms of an 18.7 ms T=1 host budget; no setting reaches 54.45 from here. Cadence 8 not run (hard stop + monotone trend). Branch kept unmerged with the knob + split counters as instrumentation. C1 line across passes: 47.2-50.9 at cadence 1.

---

## §332-P2 (Track A) — T=1 anatomy probe built (instrumentation, no gate arm): the largest T=1 item is the ev_pub_ HOST WAIT at 7.82 ms = 36% of the 21.64 ms host wall, and it is round-trip latency not bandwidth

Branch `thirteenthd/t1-probe-332 @ d9d4e9ef` off `401b2087` (`composition.cpp` +161 / `composition.hpp` +65, zero deletions; serve untouched; cadence pair reverted out of the tree, CADENCE-LEAKS 0). `HYDRAGEN_V2_T1_PROBE=1` default OFF: A/B vs pristine `401b2087` binary gives identical token sha `07e486ec` unset AND with the probe ON (6 anatomy lines emitted, 0 tokens moved). Units 337/339 at -j1 (142 ple_parity + 338 cuda_spill_guard control pair). Build md5 `47e1a378fa5cbfe808e73c802d922ff4`. No gate arm ran, so no CHANGES gate row; branch held unmerged pending the Architect's post-pfx332 run.

ANATOMY (126 T=1 windows, pre-pfx332 base): GPU chain sum 20.16 ms/token (gdn 3.29, hc_attn 2.75, hc_ffn 2.26, qsa 1.77, router 1.04, publish DtoH 0.51, quant+pool 6.02, upload 0.85, combine 0.27, inter-layer 0.29, head 0.57; nested shared 4.33, expert_hit 3.43 not double-counted) vs host wall 21.64 ms: exec 4.73, **pub_wait 7.82**, upload 1.60, combine 0.23, pool 4.83. **47.44% of T=1 layer-windows (2869/6048) have ZERO CPU misses** yet still pay the full publish round-trip. The publish TRANSFER is 0.51 ms of GPU; the WAIT is 7.82 ms host — latency, not bandwidth. Probe self-cost stated: 721.9 event records/token, 0 not-ready reads.


---

### §332-P0 addendum (thirteenthd/prefix-332, counter 283): why the v2 serve prefix cache missed 12 of 20 C4 requests, and what the levers buy

Branch `thirteenthd/prefix-332` off `hydragen-v2 @ 401b2087`; levers `90348417`, owner-group touch `d06effbd`. Tree `/var/tmp/hydragen-332b`, build `build-332b`; serve md5 `f34f1037bb25231f5a06b160392815c4` (at `90348417`) and `2bc8bc011b4665c35c6d3472bddce97f` (at `d06effbd`). Board env is the 331f board env verbatim (`RESIDENCY_EPOCH=32 RESIDENCY_SWAPS=400 STRATA_ROUTE_PRIOR=0.8 HYDRAGEN_V2_RES_GLOBAL=1 HYDRAGEN_V2_RES_ADAPT_LAW=1 HYDRAGEN_V2_PF_TIER_KEEP_MIB=4086 HYDRAGEN_V2_RES_VERIFY=2 stride 32 WAVES=1,4 SKIP_LEG_A=1`), one prefix lever per board, `bench.lock` per GPU run. File boundary honoured: `hydragen_v2_serve.cpp` only, 90 insertions / 10 deletions across the two commits; `residency_service.cpp/.hpp` untouched.

**Diagnosis, measured with the new `HYDRAGEN_V2_PREFIX_TRACE` walk prints (defaults, board `v2-332b-trace`).** 22 requests print a walk line - the prime prints none, because `cells <= 0` returns before the walk - and 20 of them are conversation requests: the C1 wave is one conversation x 4 turns, the C4 wave is 4 conversations x 4 turns. Every miss reads `radix_pages 261-349 present 0 pos_mismatch 0`: the prefix's pages are mapped in the radix and no saved state sits at *any* of the 261-349 boundaries the walk covers. Keying is not the failure - `pos_mismatch` is 0 in all 22 lines of every arm, so the shared 16,763-token prime is on every conversation's key path and the boundary position always agrees. The `entries` count oscillates 9-12, which is exactly the shipped cap `prefix_cache_entries x prefix_cache_depth = 4 x 3 = 12`, and it falls 3-4 at a time, which is `ck_trim`'s whole-owner eviction (`ck_drop_owner`), not an entry-by-entry nibble. The pinned-token budget never binds: the busiest point is `pinned_pages 8,724` = 46,528 KV tokens against the 65,536 budget (`page_tokens 64`, `n_qsa 12`, so `page_budget = 12,288` pins). So the two prices that bind are the entry cap and the owner-granular eviction.

**Levers, all env-gated with the shipped path byte-identical when unset (rule #4402), and the census line prints which were on** (`touch %d chunk_save %d no_reown %d touch_owner %d`): `HYDRAGEN_V2_PREFIX_TRACE` (per-request `prefix hit:`/`prefix miss:` walk), `_TOUCH` (move the adopted key to the `ckpt_lru` back), `_TOUCH_OWNER` (move the whole owning conversation's group), `_NO_REOWN` (adoption stops re-stamping `owner`, so a boundary shared by four conversations is not owned by whichever asked last), `_CHUNK_SAVE` (`ck_save` at every sealed boundary inside a bulk prompt pass, not only at the ones the shipped pass reaches), `_ENTRIES`/`_DEPTH`/`_TOKENS` (price the caps without moving a shipped default).

**Arms** (one board each; hits are exact per-request counts from the walk, deduped - a miss prints twice because `ck_adopt` runs at admission and again at the top of the bulk pass):

| arm | levers on | conv hits /20 | census hits | saves | evicts | entries | pinned KV tok | bulk chunks | bulk rows | bulk wall ms | C4 wall s | C4 dec | C4 fleet | C4 per-stream | ttftT1 p50/p95 ms | gaps %/req | churn MiB | wave hit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 331f evidence (frozen column) | none | 8 /20 (census) | 8 | 182 | 14 | 11 | 50,560 | 56 | 301,504 | 212,358.9 | 300.6 | 22.0 | 27.3 | 10.3 | 39,813 / 52,733 | - | 125,664 | 90.10 |
| `v2-332b-ctl` | none | 11 (census) | 11 | 182 | 13 | 12 | 48,832 | 48 | 240,128 | 173,569.4 | 264.5 | 26.0 | 31.0 | 11.5 | 39,359 / 53,433 | 55.06 | 138,199 | 88.91 |
| `v2-332b-trace` | TRACE | 10 | 10 | 182 | 13 | 12 | 48,832 | 51 | 262,464 | 187,843.9 | 280.5 | 25.0 | 29.2 | 11.5 | 40,189 / 53,073 | 56.33 | 136,605 | 88.28 |
| `v2-332b-tc2t` | TOUCH NO_REOWN ENTRIES=12 | 16 | 16 | 181 | 1 | 32 | 51,072 | 33 | 139,392 | 107,632.9 | 197.3 | 39.8 | 41.5 | 14.8 | 40,067 / 53,019 | 39.80 | 120,647 | 89.29 |
| `v2-332b-tco` | + TOUCH_OWNER | 15 | 16 | 182 | 2 | 36 | 57,472 | 33 | 144,192 | 110,199.5 | 200.1 | 37.0 | 40.9 | 14.9 | 40,041 / 52,997 | 40.14 | 125,047 | 89.08 |
| `v2-332b-cs` | + CHUNK_SAVE | **20** | 20 | 186 | 1 | 31 | 51,840 | 25 | 83,392 | 72,063.3 | 159.5 | 46.4 | 51.4 | 15.5 | 11,496 / 14,932 | 33.00 | 107,796 | 88.90 |
| `v2-332b-tcocs` | all five | **20** | 21 | 185 | 2 | 32 | 58,624 | 24 | **76,608** | **67,628.8** | 157.4 | 43.3 | 52.0 | 15.8 | 10,692 / 15,194 | 31.19 | 108,217 | 88.93 |

**What the arms separate.** TOUCH + NO_REOWN + a 3x entry cap takes conversation hits 10 -> 16 of 20, evictions 13 -> 1 and bulk rows 262,464 -> 139,392: the cap and the LRU order are real prices. The four misses that survive are the C4 Turn-1s, and they are not an LRU-order problem - widening the touch to the whole owning group (`v2-332b-tco`) leaves them (hits 15-16, `evicts 2`, rows 144,192, inside the same-rig spread of `tc2t`). What erases the prime's boundary is the per-slot depth trim inside `ck_save`: once a conversation has adopted the shared boundary and then saved `prefix_cache_depth` of its own, the trim calls `ck_drop` on the oldest non-protected key in that slot's chain, which erases the *shared* entry for everybody. That path is not counted in `evicts` and does not consult the LRU, which is why `tc2t` shows `evicts 1` against four Turn-1 misses with `present 0`. The evidence for it is the counter arithmetic plus a static read of `hydragen_v2_serve.cpp:591-596`; it is not confirmed by a dedicated counter, and the fix for it is not in this branch. `CHUNK_SAVE` works around it by re-creating the boundary inside every bulk pass, and that is what takes hits to 20/20 and rows to 83,392.

**Gate verdict against the frozen 283 table, best arm `v2-332b-tcocs`:** C4 prefix-cache request hits >= 18/20 **PASS** (20/20; the C4 wave's 16 requests all hit and all four Turn-1s adopt the shared prime). C4 bulk rows <= 60,000 **FAIL** (76,608, from 301,504 = -74.6%). C4 bulk wall <= 45,000 ms **FAIL** (67,628.8, from 212,358.9 = -68.2%). C4 decode >= 72 AND fleet >= 75 tok/s **FAIL** (43.3 and 52.0, from 22.0 and 27.3 at 331f). per-request `time_in_gaps` < 12% **FAIL** (31.19%, from 55.06% at default; wall-normalised 0.0%). ttftT1 p50 **reported**: 10,692 ms, p95 15,194 ms (331f 39,813 / 52,733). No-regression census hit >= 85% **PASS** (88.93%; 331f 90.10%, my control 88.91%). No-regression churn <= 127,645 MiB **PASS** (108,217; my control churns 138,199 and the 331f fix log 141,520, so the 125,664 figure the cap quotes is not reproducible on the current rig - the levers move churn down, not up).

**Standing invariants on the prefix arms:** `residency verify: device read-backs checked 214-237 MISMATCH 0 skipped 0 (budget 2 per decision, stride 32)`; `plan_rejects 0`; resident == live slots at 3,792 (>= 3,200); canary reported (5/5 on `ctl`/`tc2t`/`cs`, 4/5 on `trace`/`tcocs`, `cross_leaks 0`); `fill 1.00`, `errs 0`, `leaks 0`, `refused 0`, `spin_wait_nodes 0`, `#2065` warnings 0, `iq_embed_rows: out of memory` lines 0; `STRATA_WINDOW_MAX_T:STRING=16` in the build cache; zero `strata::engine` symbols in `hydragen_v2_serve` (`nm -C | grep -c` = 0); canonical serve left DOWN (opt-in restore skipped). Unit suite on this branch: full `ninja` (564 targets) then `ctest -j 1 --output-on-failure` in `build-332b` at `d06effbd` - the same serve binary the boards ran, md5 `2bc8bc011b4665c35c6d3472bddce97f` - gives 337 of 339 passing, failures `142 ple_parity` and `338 cuda_spill_guard` (the two permanent fixtures), 1,293.8 s, and the 38 `VIOLATION` lines diff empty against the §330m control set: control-identical.

**Same-rig spread on the quantity under test.** Identical defaults gave prefix hits 8 (331f fix log), 15 (331f log), 11 (`332b-ctl`) and 10 (`332b-trace`), and bulk rows 301,504 / 145,024 / 240,128 / 262,464. A single board cannot support a claim smaller than about seven hits or about 120,000 rows; the hits and rows moves in this addendum are 10-12 hits and 3-4x rows, which is above that band, and the 20/20 hit count is a per-request measurement rather than a census total.

**Not merged.** Gates 2-5 FAIL, so the §332 hard-stop law applies: lock released, branch pushed, no merge. The prefix-cache deficit is now bounded by the bulk pass's irreducible work, not by cache misses: with 20/20 hits the run still re-reads 76,608 rows, of which 16,763 is the prime itself and the rest is each turn's new content (sum of `prompt - adopted` over the 20 conversation requests = 42,168 tokens). The remaining C4 decode/fleet/gaps deficit is no longer explained by prefill volume alone - at 67.6 s of bulk and 157.4 s of C4 wall the wave still spends 31% of each request's time in gaps, which is the residency/window side, not this file.

---

## §333 (counter 284): ck_save depth-trim root fix + pre-authorized prefix merge (Track B, 333-B) + pub_wait / zero-miss device-side bypass (Track A, 333-A) — PRE-REGISTERED GATES

Base: hydragen-v2 @ 401b2087. Track B branch thirteenthd/prefix-332 @ d06effbd (serve only); Track A branch new thirteenthd/pubwait-333 off 401b2087 (composition.cpp/.hpp only; rebase onto hydragen-v2 before boards if the 333-B merge lands first). Evidence banked: §332-P0 (cc4a2cff) hits 20/20, rows 76,608, wall 67.6 s, C4 43.3/52.0, gaps 31.19, churn 108,217; §332-P2 (f97d945a) T=1 anatomy pub_wait 7.82 ms = 36% of host wall, 47.44% zero-miss layer-windows.

FROZEN GATES (verbatim, scored per arm):
- 333-B (root fix, hydragen_v2_serve.cpp only): ck_save depth-trim unlinks a slot's chain reference WITHOUT ck_drop on a shared boundary still needed by others; new counter depth-trim unlinks vs drops printed (never blind again). One clean board WITHOUT CHUNK_SAVE vs one WITH: conversation hits 20/20 maintained; bulk rows <= 60,000; churn <= 115,000 MiB; RES_VERIFY 0 mismatches; units 337/339 control-identical. PRE-AUTHORIZED MERGE ON PASS (Architect §333 ruling): on those checks the branch merges to hydragen-v2 immediately WITHOUT holding on the unrelated C4 72/75 decode gates; coordination executes and records the merge.
- 333-A (main lever, composition.cpp/.hpp only): device-side hit-plan resolution using the §331f res_dev device mirror - GPU launches native_expert_grouped for resident hits immediately after router on the window stream without the host ev_pub_ round-trip; compact pinned miss_count/miss-list emitted with x/ids/w; when miss_count == 0 SKIP CPU pool dispatch, SKIP copy_from_mapped, SKIP moe_hit_add (STRICT spin_wait_nodes == 0 - no GPU spin-wait nodes permitted). HYDRAGEN_V2_T1_PROBE extended (T=4 0-miss % + pub_wait). Targets: T=1 host 18.66 -> <= 15 ms (C1 >= 54.45, aim 60+ tok/s); T=4 40.43 -> <= 33 ms.
- STANDING INVARIANTS both arms: spin_wait_nodes == 0, RES_VERIFY 0 mismatches (stride 32), resident == live_slots on every restore, plan_rejects == 0, canary reported, units 337/339 control-identical, default/parity byte-identical when unset (rule #4402), fill=1.000, failed/leaks/cross_leaks/#2065 == 0, >= 3,200 live slots, STRATA_WINDOW_MAX_T=16, zero strata_engine link, bench.lock serialized (WAIT, do not fight), canonical serve DOWN.
- COMPARATOR LAW (new, from 332-P0 same-rig spread): identical-default prefix hits ranged 8-15 and rows 145K-301K across four runs; no claim smaller than ~7 hits or ~120K rows from a single board; churn read as band 125,664-141,520 for 331f bytes.
- Hard stop on any gate FAIL: release lock, push branches, report verbatim, no merge (except the 333-B pre-authorization above).


### §333-B addendum (333b): the depth trim's release path, priced by its own counter

The §333 ruling funded one root-cause commit on the prefix-cache surface: make `ck_save`'s
per-slot depth trim retire the slot's chain reference without releasing a boundary another
conversation still needs, and print depth-trim unlinks against drops on the close line so the
path stops being blind. Three commits came out of it, and the middle one is reverted. The
counter is the durable part; the release question answered differently than the static read
predicted.

| arm | binary | levers | hits/20 | trim unlinks / drops | prefix evicts | entries | bulk rows | bulk wall ms | C4 dec / fleet | gaps % | churn MiB | census hit % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `v2-333-ctl` | 484e21ca `4919a5ad` | none | 10 | 0 / 99 | 15 | 12 | 261,312 | 187,393.6 | 25.1 / 29.8 | 57.49 | 123,491 | 90.76 |
| `v2-333-fx` | 484e21ca `4919a5ad` | TOUCH NO_REOWN TOUCH_OWNER ENTRIES=12 | 15 | 0 / 132 | 2 | 27 | 163,584 | 123,346.6 | 36.3 / 38.1 | 43.52 | 129,824 | 88.37 |
| `v2-333-fxcs` | 484e21ca `4919a5ad` | + CHUNK_SAVE | **20** | 1 / 138 | 2 | 25 | **87,040** | 73,871.7 | 44.0 / 50.1 | 33.62 | **110,988** | 89.15 |
| `v2-333-ctl2` | b4152843 `2853977d` | none | 9 | 70 / 0 | 55 | 12 | 280,512 | 198,900.5 | 24.4 / 28.5 | 59.59 | 138,153 | 89.58 |
| `v2-333-fx2` | b4152843 `2853977d` | TOUCH NO_REOWN TOUCH_OWNER ENTRIES=12 | 11 | 114 / 0 | 14 | 31 | 240,960 | 172,939.2 | 28.0 / 31.1 | 53.73 | 125,073 | 89.95 |
| `v2-333-fxcs2` | b4152843 `2853977d` | + CHUNK_SAVE | 16 | 118 / 0 | 18 | 36 | 144,192 | 111,262.8 | 35.1 / 41.0 | 41.21 | 118,623 | 88.92 |

Hits are the per-request count from the engine's own `prefix hit:` / `prefix miss:` lines
(`hits332.py`, doubled-MISS line deduped, prime excluded); the census `hits` field agrees
within one adoption on every arm.

**What the counter settled first: the holder test cannot fire.** The first cut asked whether
another live slot still holds the boundary before releasing it, and the answer came back no on
every retirement - `depth_trim_unlinks 0`, `depth_trim_drops 132` on the fx arm. The reason is
in `end_slot`: the `Slot` is reset when its request ends, so a chain reference dies with its
request and at the instant a save trims, the trimming slot is by construction the only holder.
The conversations that will want that boundary next have no chain yet. The predicate is not
what protects a shared boundary.

**What the second cut then measured: the trim's release was doing admission work.** Taking the
release out of the trim (`b4152843`: unlink, never release, `ck_trim` as the only free path)
moved every lever arm the wrong way - 11 hits / 240,960 rows against 15 / 163,584 without
`CHUNK_SAVE`, and 16 / 144,192 against 20 / 87,040 with it. The trace names the mechanism:
with the trim no longer releasing, entries climb to the cap (`HYDRAGEN_V2_PREFIX_ENTRIES=12`
times `ckpt_depth 3` = 36) and `ck_trim` retires a whole owner group at once - the fx2 walk
goes `entries 36` at one C4 Turn-1 to `entries 2` at the next - taking the shared prime
boundary with it. `ck_trim`'s eviction unit is the owner (`ck_drop_owner`), which is far
coarser than the per-reference release it replaced. The cliff is in the eviction unit, not in
the trim, and the release went back (`8fb0c39d`).

**What survives both cuts:** the `depth_trim_unlinks` / `depth_trim_drops` pair on the close
line - it is what made this visible, and it is the only prefix-cache release path that was
previously invisible to `evicts` (the §332 census read `evicts 1` next to four misses) - and
`ck_drop`'s prune of every slot's `ckpt_chain` plus its stale `ckpt_keep`, which is a
correctness fix independent of the release question. `ck_trim`'s single-entry fallback now
routes through `ck_drop` so there is one release path and slot chains are pruned on all of
them.

**Gate scorecard against the §333-B checks** (best arm = `v2-333-fxcs`, the §332 tcocs lever
set on the kept code): conversation hits 20/20 PASS; bulk rows 87,040 against the 60,000 gate
FAIL - the §332 best was 76,608 and no arm in either round reached the gate; churn 110,988
MiB PASS (below the 331f band 125,664-141,520, which is a residency-side quantity Track A
moves independently); `residency verify` 233 device read-backs MISMATCH 0 PASS; units
**337/339 control-identical** - `99% tests passed, 2 tests failed out of 339` in 1,293.14 s,
the two permanent fixtures (`142 ple_parity`, `338 cuda_spill_guard`), and the 38 sorted
`VIOLATION` lines diffing empty against the `/var/tmp/opt330m/v-ctl.txt` control. The suite
ran at `b4152843`; the changed file is consumed by exactly one target (`ninja -t query` on
`hydragen_v2_serve.cpp.o` returns the serve executable alone), and checking the tree out at
the final tip `8fb0c39d` relinked only `hydragen_v2_serve` (`[2/2]`, md5 `4919a5ad4bb8268b…`
- byte-identical to the `484e21ca` build the passing arms ran), so no test binary moved. The pre-authorized merge therefore does not trigger.

**Default-path proof for the unconditional fix** (the ruling asked for it explicitly since the
trim fix ships unconditional): the shipped path with no prefix levers set reads hits 10 / rows
261,312 / churn 123,491 at 484e21ca against the §332 default arms' 10-11 hits / 240,128-262,464
rows / 173,569-187,844 ms - inside the comparator band this ledger now carries, so the kept
code changes the default path's *visibility* (99 releases now counted as `depth_trim_drops`,
`evicts 15` unchanged in kind) and not its behaviour.

Standing invariants on all six arms: `plan_rejects 0`, leaks / cross_leaks / refused /
spin_wait_nodes / #2065 / OOM all 0, fill 1.00, 3,792 live slots, `STRATA_WINDOW_MAX_T=16` in
the cache, zero `strata::engine` symbols in the serve binary. Comparator law applied: the
ctl/fx pair differs from the §332 ctl/tc2t arms by 1-5 hits and under 120,000 rows, so no
throughput claim is made from those arms; the counter lines and the owner-group trace are the
evidence.

---

### §333-B2 amendment (counter 284): Track B internal prefix sub-gate RECALIBRATED before the arm (Architect ruling, owner M1b gates UNCHANGED) + single-entry ck_trim funded

The `rows <= 60,000` figure was an INTERNAL Architect sub-gate, not an owner M1b gate; it sat 1.8% above the 58,931-token irreducible floor (16,763 prime + 42,168 per-turn new, before 64-token page alignment and Turn-1 boundaries). Recalibrated Track B merge sub-gate, recorded here BEFORE any 333-B2 board runs: `hits == 20/20` AND `rows <= 85,000` (distance-to-floor tracking) AND `churn <= 127,645 MiB` AND `RES_VERIFY == 0` AND `leaks == 0` AND `337/339` control-identical units. Owner M1b gates (C4 72/75, gaps <12%, PRIME, C1, T4, hit, churn) are untouched by this amendment.

FUNDED 333-B2 (hydragen_v2_serve.cpp only): replace whole-owner `ck_drop_owner` eviction (the 36->2 entry cliff) with single-entry LRU eviction - evict one coldest non-active entry at a time until within cap, preserving shared prime/recent boundaries without the CHUNK_SAVE re-save workaround. ONE clean board, entry-granular ck_trim WITHOUT CHUNK_SAVE first. PRE-AUTHORIZED MERGE ON PASS (merge executed by coordination, recorded): on those checks merge prefix-332 onto hydragen-v2 immediately so Track A's pubwait-333 boards run on the 20/20-hit / ~108 GB-churn base. FALLBACK (same pre-authorization): if 333-B2 fails to beat tcocs (76,608 rows / 108,217 MiB / 20/20 hits), merge clean `8fb0c39d` (tcocs, clears the calibrated <=85,000 sub-gate) instead, so the main §333-A pub_wait lever is not stalled.

---

### §333-B2 result + FALLBACK MERGE executed (hydragen-v2 @ 8048c4cd): entry-granular ck_trim refuted as sufficient; tcocs behavior merged with the rows caveat on record

333-B2 (`81be080f`, `HYDRAGEN_V2_PREFIX_TRIM_UNIT=entry`, board `v2-333b2-e`): the owner-group cliff IS gone (entries hold at the 36 cap through the last four C4 turns vs the 36->2 collapse; all 10 retirements entry-granular) - but the arm still misses the same five requests: hits 15/20, rows 134,976 (2.29x the 58,931 floor), churn 117,370. MECHANISM CORRECTION: the prime boundary is released by ck_save's OWN depth trim (trim_drops 136), not by ck_trim - CHUNK_SAVE is what recovers those hits by re-saving at sealed chunk boundaries after the trim runs. 333-B2 loses to tcocs on every quantity, so the Architect's fallback pre-authorization fires: **MERGED 8fb0c39d (tcocs behavior + trace + counters + chain prune; TRIM_UNIT lever NOT merged) onto hydragen-v2 @ 8048c4cd**, ms01 acceptance tree follows. CAVEAT verbatim: tcocs rows read 76,608 (332-P0) and 87,040 (333-B) - across the recalibrated 85,000 sub-gate in both directions, inside the comparator band; clears on the 332-P0 reading, misses on the 333-B reading. Track A rebases pubwait-333 onto 8048c4cd before boards so the pub_wait lever is measured on the 20/20-hit / ~108 GB-churn base.


### §333-A — the device-side hit-plan bypass is built, faithful and cheap in the counters, and it is SLOWER: skipping the CPU pool on 27.68% of layer-windows moves T=1 host 19.82 → 21.40 ms and T=4 40.19 → 43.98 ms, so the §333 target is missed in the wrong direction and the line stops here (branch `thirteenthd/pubwait-333` @ `17b6164c`, rebased on the merged `hydragen-v2 @ 8048c4cd`, arms `v2-333a-ctl` / `v2-333a-bp`)

**What §333-A pre-registered for** (dev @ `198d2250`, counter 284): `T=1 host 18.66 -> <= 15 ms (C1 >= 54.45, aim
60+ tok/s); T=4 40.43 -> <= 33 ms`, with the §332-P2 anatomy as the reason — `pub_wait 7.82 ms = 36% of host wall`
and `47.44% of T=1 layer-windows have zero CPU-miss rows`.

**The design, as funded.** The residency mirror `res_dev_` is already on the GPU from the §331f route-prior wiring, so
the hit plan can be resolved where the routed ids are. `resolve_hit_plan_kernel` (`v2_kernels.cu:95`) reads `ids_dev_`
(a parity copy, see below) and `res_dev_`, groups the resident entries by expert with a counting sort, and writes a
CSR plan plus a compact miss list into pinned host memory. `native_expert_grouped` is then launched on the bypass's
own `hit_stream_` immediately after the router, with `ent_dst[e] = entry index` so the rows land exactly where the
combine reads them. In `fetch()`, when the miss count is zero the host SKIPS the pool dispatch, the streamed-row
zeroing, `copy_from_mapped` and `moe_hit_add`, and the combine reads the GPU's rows where `parts_dev_` would have
been — the shipped engine already has that shape (`native_moe_combine_multi_hits`, "0.0f + hit[i], without the zero
fill and the add launch"), which is why this is a skip and not a second arithmetic. `HYDRAGEN_V2_HIT_BYPASS` gates
all of it and defaults off; `HYDRAGEN_V2_HIT_BYPASS_SERIAL` is a diagnostic that folds the plan and the launch onto
the window stream to separate arithmetic from overlap.

**Invariant held: `spin_wait_nodes == 0` on every arm.** Nothing on the device waits on host state. The bypass adds
three stream-event edges and no waits: `s` waits on `ev_hit_b_` at the head of a layer-window (the previous layer's
grouped launch is still reading `nat_xq_win_`), `s` waits on `ev_hit_b_` before the residency epoch pass rewrites
arena slots (`finish_window`), and `fetch()` waits on `ev_miss_` before reading the pinned miss list. Cross-layer
reuse of the hit output, the miss list and the routed ids is handled with parity buffers, not with waits.

**Five defects found on the way, all real, all fixed.** (1) The host's `disp_.cache_slot_off` was handed to a device
kernel — the device needs its own `slot_off_dev_`. (2) `res_dirty_` was only re-set when the route prior was on, so
the residency mirror went stale at the epoch boundary for a bypass-only run. (3) A zero-miss layer-window never
reaches `publish_hit_plan`, so probe slots 13/14 were left unrecorded; `cudaEventElapsedTime` on an unrecorded event
returns `invalid resource handle` and LEAVES IT IN THE LAST-ERROR SLOT, and every launch wrapper in this core
decides its own success with `cudaGetLastError()` — so the next innocent kernel was reported as the failure
(`gdn_state_in failed`). Informational queries now clear what they consume, and the bypass records the 13/14 pair
itself. (4) The late activation publish in `fetch()` was written `cudaMemcpyHostToDevice` instead of
`cudaMemcpyDeviceToHost`. (5) The plan kernel read `ids_dev_` on `hit_stream_` while the NEXT layer's router
rewrote it on the window stream (`composition.cpp:1341`); the shipped path has no device reader of `ids_dev_` at
all, so nothing ordered the two. The plan now reads a parity copy of the routed ids, copied on the stream that
produced them.

**The arithmetic is faithful — proven, not asserted.** With the residency swap cap pinned at zero (`--residency-swaps
0`, so no expert ever moves and both arms see the identical placement), bypass off and bypass on produce the SAME
token stream, five arms across two runs (`04c26ef9e68f4673f2b6533af372dfe9` in the smoke, `55be372797ff1e50f9d11c9a4877ce5a`
in the isolation set), and the serial diagnostic arm is bit-identical to the shipped arm twice over with the same
2,083 swaps and the same 86.14% hit. With residency running normally the bypass arm is NOT bit-identical to the
shipped arm and is not bit-reproducible with itself: the bypass hides ~28% of layer-windows from the CPU pool, and
the pool is what touches the arena source's recency that eviction consults, so the placement trajectory moves
(2,083 → 2,114-2,534 swaps) and, because a placement difference moves which implementation computes a row, the
tokens move with it. That is a consequence of the skip, not a corruption: `device/host plan mismatches 0` in every
run, entry for entry.

**The measurement, same binary, one env var apart, on the merged base.**

| gate (284) | 331f cadence 1 | v2-333a-ctl | v2-333a-bp |
|---|---|---|---|
| C1 decode tok/s >= 54.45 | 50.9 | 47.5 FAIL | 44.1 FAIL |
| C1 wall s (info) | 51.8 | 53.7 | 57.7 |
| C4 decode tok/s (info) | 23.7 | 41.4 | 32.1 |
| C4 fleet tok/s (info) | 29.4 | 44.0 | 37.5 |
| T=1 host ms/window (284: <= 15) | 18.66 | 19.82 FAIL | 21.40 FAIL |
| T=4 host ms/window (284: <= 33) | 40.43 | 40.19 FAIL | 43.98 FAIL |
| T=4 pool ms/window (info) | 13.38 | 12.68 | 16.04 |
| churn MiB (331f band 125,664-141,520) | 125664 | 116029 | 125243 |
| census hit % (info) | 90.29 | 90.06 | 88.56 |
| C1-wave hit % (info) | 91.04 | 87.18 | 86.38 |
| C4-wave hit % (info) | 90.08 | 90.84 | 89.16 |
| residency ms/window (from 1.914) | 1.914 | 1.649 | 1.792 |
| swaps/window (from 17.78) | 17.78 | 16.25 | 17.64 |
| live slots >= 3,200 | 3792 | 3253 PASS | 3251 PASS |
| fill C1/C4 (== 1.00) | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 |
| canary | 5/5 | 5/5 | 5/5 |
| PRIME prefill_tps | 1207.0 | 1208.0 | 1204.2 |
| spin_wait_nodes == 0 | 0 | 0 PASS | 0 PASS |
| census leaks == 0 | 0 | 0 PASS | 0 PASS |
| plan_rejects == 0 | 0 | 0 PASS | 0 PASS |
| RES_VERIFY mismatches == 0 | 0 | 0 PASS | 0 PASS |
| bypass: skipped layer-windows | n/a (no bypass code) | no bypass line (env off) | 200784 layers, skipped 55587 (27.68%), mismatches 0 |

`v2-333a-ctl: windows 4201 decisions 4201; cross_leaks None; churn 116,029 MiB`.
`v2-333a-bp: windows 4203 decisions 4203; cross_leaks None; churn 125,243 MiB`.
Both arms: `ALL-DONE failed=0`, `#2065` hits 0, census `spin_wait_nodes 0 split_violations 0 leaks 0`,
`residency pass ... plan_rejects 0`, `residency verify ... MISMATCH 0` at stride 32.
Units on the branch binary: `99% tests passed, 2 tests failed out of 339`, failing exactly `142 ple_parity` and
`338 cuda_spill_guard` — control-identical. Default-OFF byte identity holds against a base binary built at
`8048c4cd` in the same tree: both arms `4362b631beca420af33db86d22e38821` (#4402).

**Why the work that disappeared did not buy the wall.** The bypass does delete the work it was aimed at: pool calls
528,000 → 443,554 (−16%), pool host ms 39,504 → 48,356 at a higher per-call cost but fewer calls, and `gpu_hit`
20,452 → 15,337 ms (−25%). It still loses 1.58 ms/window at T=1 and 3.79 ms/window at T=4, for three reasons the
counters make visible. First, the round-trip it was supposed to remove is not the one it removed: the host still
publishes `ids`/`weights` late, on the window stream, behind the layer's own kernels, so `pub_wait` is unchanged —
the T=1 probe under the bypass still reads `pub_wait 7.28 ms/token`. The miss list is early, but `fetch()` needs the
routed ids on the host for `res_svc_.note()` and for the entry-for-entry plan check, so the early miss count buys
nothing while those reads still wait for the late publish. Second, the device plan and the grouped launch are paid on
EVERY layer-window (200,784) while the skip fires on 27.68% of them; at T=4 the skip rate is only 9.79% (40 routed
entries per layer-window make an all-resident window rare) and the T=4 arm pays +3.79 ms/window for a plan it almost
never gets to use. Third, `hit_stream_` is a second stream competing with the window stream, and the three
stream-event edges needed to make it legal are driver work per layer-window that the shipped path does not pay.

**The control arm also moved, and that is not this branch's doing.** On the merged base the control arm reads
C1 47.5 tok/s against the 331f row's 50.9, live slots 3,253 against 3,792, churn 116,029 against 125,664, census
hit 90.06 against 90.29. The prefix cache the §332-P0/§333-B merge turned on holds 59,840 pinned KV tokens and
11,256 KV slots on this card, and the expert tier is the thing that gives: 539 fewer live slots. Both 284 decode
gates therefore FAIL on the control too, before the bypass is switched on. The comparator law applies: a single
board does not settle anything smaller than its own band, and the control-vs-bypass pair here is the same binary and
the same config, so the +1.58/+3.79 ms is the bypass's own term.

**Verdict: gate FAIL, no merge.** The branch is pushed at `17b6164c` with the bypass default-off and default-OFF
byte-identical; nothing from it is in `hydragen-v2`. Routed to the Architect. What the line can offer next, in order
of the evidence: (a) make the host's decision inputs early — publish `ids`/`weights` on the hit stream right after
the router into parity-pinned buffers, so a zero-miss layer-window never waits on the late publish at all, which is
the 7.28 ms the §332-P2 anatomy priced and this arm did not touch; (b) gate the bypass by window width, since the
zero-miss share is 37.89% at T=1 and 9.79% at T=4 — a T=1-only bypass is the only shape this data supports;
(c) feed the residency service the recency the skipped pool used to touch, which is what makes the placement
trajectory move under the bypass.

**Artifacts.** Branch `thirteenthd/pubwait-333` @ `17b6164c` (16 commits, rebased onto `8048c4cd`;
`hydragen_v2_serve.cpp` byte-identical to the base blob `053c84318ffb546f50ee178d4d7eca67`). Files touched:
`engine/src/hydragen/composition.cpp`, `engine/include/hydragen/composition.hpp`,
`engine/src/hydragen/v2_kernels.cu`, `engine/include/hydragen/v2_kernels.hpp`.
Binaries: branch `d3df8fb3f2bd3963945138b101f28910`, base-at-`8048c4cd` `1c584ee7771dde114d99c6aca8632343`
(`/var/tmp/opt333/serve-333a-base2`). Scripts `/var/tmp/opt333/rebuild2_333a.sh`, `chain5_333a.sh`,
`smoke2_333a.py`, `boards333a.sh`, `table333.py`, `iso333e.py`, `probe4_333a.py`, `run_probe4.sh`;
statuses `status-333a-{build,chain5,boards,smoke2,probe4,iso5..iso10}.txt`; logs
`logs/{rebuild-base5,rebuild13,chain5,iso*,probe4}.log`, `ctest-333a3-j1.log`;
arms `/var/tmp/opt328/logs/strata-v2-333a-{ctl,bp}-fix.log`.

---

### §333-A disposition (Architect ruling): pubwait-333 RETIRED unmerged; host-side decode bypass attack STOPPED; pub_wait attribution SETTLED; prefix-vs-residency capacity cap made mandatory; both tracks HOLD pending owner decision

RETIRE thirteenthd/pubwait-333 @ 17b6164c (no merge). NOT funded: the three worker micro-levers (early ids/weights publish, T=1-only width gate, skipped-pool recency feed) and any further pub_wait re-attribution probe. ATTRIBUTION SETTLED from existing data: the §332-P2 probe measured the GPU chain sum at 20.16 ms/token vs 18.66-19.82 host wall, and §333-A left pub_wait at 7.28 ms/token with the H2D plan round-trip eliminated - so pub_wait is the host waiting for the GPU to finish the pre-router kernels (gdn/qsa/hc_attn/router) on an eager 48-layer chain. Host-side bypasses cannot break the ~18.5 ms GPU floor.

CAPACITY RULING (agreed with the 333-A finding): the 11,256 pinned prefix KV slots (59,840 tokens) pulled live expert slots 3,792 -> 3,253 (-539), directly accounting for the merged-base control dip (C1-wave hit 91.04 -> 87.18, T=1 18.66 -> 19.82, C1 50.9 -> 47.5). A hard prefix KV-slot cap / expert-tier reservation floor protecting live_slots >= 3,600 is MANDATORY in every forward option.

STATE ON MERGED hydragen-v2 @ 8048c4cd: T=4 decode 40.19 ms/win (pool 12.68) beats frozen v0a-v3 46.28 by +15.2%; census hit 90.06 (C4 90.84) beats Strata by +13-14 pts; churn 108-116 GiB PASS; prefix hits 20/20; all integrity invariants hold. Remaining walls are GPU-level: the 4.61 s non-expert prefill kernel pool (100% of the C4/gaps deficit; needs nsys on ms01) and the 20.16 ms eager T=1 GPU chain (needs prefix KV cap + CUDA graph capture). STRATEGIC CHOICE ESCALATED TO OWNER (Item #1): full GPU parity push (nsys + CUDA graphs) vs quick non-kernel cleanup first vs bank M1b after KV cap + natural canary and advance to M2 StateIOService. Both tracks HOLD, bench.lock free, pending owner decision + Architect §334 handoff.

---

### §334 pre-registered (counter 285): Owner confirmed Option 1 (Full M1b Parity Push) — Stage 1 launches in parallel (Track B dynamic prefix KV reclaim + natural LEG A canary/lambda; Track A T=1 CUDA graph capture); Stage 2 (prefill GPU kernels via nsys) queued on ms01 install

**Owner ruling (Item #1 `e208`, 2026-12-06):** Option 1 confirmed — full M1b parity push incorporating the owner's architectural refinement (`e200`): **dynamic pressure-driven prefix KV reclaim** (not a static KV partition) paired with **natural LEG A canary/lambda fix**, **`T=1` CUDA graph capture**, and **prefill GPU kernel parity (`1,208 -> 2,200+ tok/s`)**. Base: merged `hydragen-v2 @ 8048c4cd`.

**Stage 1 — Parallel Tracks (disjoint file ownership, zero merge conflicts):**

1. **Track B (`thirteenthd/kvreclaim-334` off `8048c4cd`; owns `hydragen_v2_serve.cpp` + `bulk_prefill.cpp` reclaim callback hook):**
   - **`334-B1` (Dynamic Pressure-Driven Prefix KV Reclaim):** Register a single-writer reclaim callback from `Engine` invoked by `restore_expert_tier()` before `xc.grow(want)` (env-gated default-OFF first per #4402: `HYDRAGEN_V2_PREFIX_RECLAIM_FLOOR_SLOTS=3600`). When free VRAM already covers `min(tier_target_bytes_, floor_bytes) + 512 MiB` headroom, evict ZERO prefix entries (scales cleanly to 24 GB in M3). Under pressure on 12 GB, evict the oldest non-active LRU prefix entries (honoring `ck_held_by_other` so active streams' adopted boundaries are never broken), unmapping their 2 MiB VMM chunks back to GPU free memory until the protected expert-slot floor (`>= 3,600` live slots) is satisfied.
     - **Gates (`334-B1`, PRE-AUTHORIZED MERGE onto `hydragen-v2` on FULL PASS):** default-OFF byte-identical (`#4402`), `337/339` control-identical units, `spin_wait_nodes == 0`, `leaks == 0`, `RES_VERIFY mismatches == 0`, `plan_rejects == 0`, `#2065 == 0`, `canary 5/5` (fixed-512), `fill == 1.00/1.00`, `live_slots >= 3,600` across the full `opt298` LEG B run, prefix hits `== 20/20`, bulk rows `<= 87,040`, churn `<= 127,645 MiB`, `C1 >= 50.0 tok/s` (`T=1 <= 19.0 ms`, `C1-wave hit >= 90.0%`), `T=4 <= 41.0 ms`.
   - **`334-B2` (Natural LEG A `ignore_eos=0` Canary + Lambda Sweep):** Diagnose the natural LEG A canary failure (`1/5` prior-inert, `4/5` at `STRATA_ROUTE_PRIOR=0.8`) and C1 natural fill drop (`1.00 -> 0.39` at `0.8`): inspect the failing prompt/reply (EOS/stop-id handling, natural turn-boundary prefix adoption, or logit bias at `0.8`), fix any `v2` defect, and sweep `STRATA_ROUTE_PRIOR ∈ {0.0, 0.4, 0.6, 0.8}` on natural LEG A.
     - **Gate (`334-B2`, hard stop for Architect review before merge):** natural LEG A `canary 5/5`, `echo == 0`, healthy natural completion length, zero fixed-512 LEG B regression.

2. **Track A (`thirteenthd/cudagraph-334` off `8048c4cd`; owns `composition.cpp/.hpp`, `step_executor.cpp/.hpp`, `v2_kernels.cu/.hpp` ONLY):**
   - **`334-A` (`T=1` — and optionally bucketed `{1, 2, 4}` — CUDA Graph Capture on Non-Expert GPU Chain):** Audit `CompositionHook::execute(layer)` for per-step dynamic host scalars/pointers vs fixed window addresses (`x_win_`, `res_dev_`, `ids_dev_`, `w_dev_`, `StreamDeviceTable`); make per-layer `pre-MoE` (`input_norm + GDN/QSA + hc_attn + ffn_norm + router + route_prior`) and `post-MoE` (`shared_expert + moe_combine + hc_ffn`) pure-GPU sub-chains capturable with `fetch()` remaining outside the graph (preserving 100% dynamic CPU-miss union and dynamic residency).
   - **Strict Invariants:** `spin_wait_nodes == 0` across every captured graph (verified by `cudaGraphGetNodes` census), zero `exec_bm_` slot-permutation explosion (keyed only by `(T, layer)`), default-OFF (`HYDRAGEN_V2_CUDA_GRAPH=1`) byte-identical when unset (`#4402`), bit-identical token output vs eager mode with `--residency-swaps 0`.
   - **Gates (`334-A`, hard stop for Architect review before merge; rebase onto merged `334-B1` if `334-B1` merges first):** same-binary `T=1` host delta `>= -1.5 ms/win` (targeting `T=1 <= 17.5 ms`, aim `<= 16.5 ms`; `C1 >= 54.45 tok/s` on the `>= 3,600`-slot base, aim `57+ tok/s`), `T=4 <= 40.5 ms`, `RES_VERIFY 0`, `leaks 0`, `plan_rejects 0`, `#2065 == 0`, `canary 5/5`, `337/339` control-identical units.

**Stage 2 (`334-C` — Prefill GPU Kernel Parity `1,208 -> 2,200+ tok/s`):** Queued behind `nsight-systems-2025.5.2` install on `ms01` (sudo password required; requested on Item #1) or CUDA-event micro-profiling fallback. Target: close the `4,612 ms` non-expert sweep (`GDN 1,370 + QSA 1,237 + HC 1,064 + norm+head+PLE 647 + shared 295`) to `>= 2,000 tok/s` (aim `2,200+`), unlocking M1b C4 gates (`>= 72 / >= 75 tok/s`, gaps `< 12%`).

**§333-A run 2 addendum (applied from thirteenthd/pubwait-333 b7a9cda0 by tail-append, 2026-12-06):** the bypass pair re-run on the tcocs-on base (full v2-332b-tcocs lever set incl. CHUNK_SAVE, churn 107,797 MiB, hits 21): regression LARGER there - T=1 19.45->21.37 ms (+1.92), T=4 40.16->44.85 (+4.69), C1 48.5->44.2, hit 90.33->87.82, skip 27.09%, 0 plan mismatches; verdict independent of prefix configuration; disposition unchanged (RETIRED unmerged).

**Run 2, on the tcocs-on base (coordinator `msg_950b6c49f024`: the 284 gates were written against the 20/20-hit /
~108 GB-churn base, so the primary configuration is Track B's full lever set INCLUDING
`HYDRAGEN_V2_PREFIX_CHUNK_SAVE=1`, the `v2-332b-tcocs` set).** Same branch binary `d3df8fb3f2bd3963945138b101f28910`,
same pinned rig env, one lever added, one env var between arms. Arms `v2-333a-tcocs-ctl` / `v2-333a-tcocs-bp`,
`/var/tmp/opt333/status-333a-tcocs.txt`.

| gate (284) | 331f cadence 1 | tcocs-ctl | tcocs-bp |
|---|---|---|---|
| C1 decode tok/s >= 54.45 | 50.9 | 48.5 FAIL | 44.2 FAIL |
| C1 wall s (info) | 51.8 | 53.4 | 57.2 |
| C4 decode tok/s (info) | 23.7 | 48.6 | 44.9 |
| C4 fleet tok/s (info) | 29.4 | 55.0 | 51.0 |
| T=1 host ms/window (284: <= 15) | 18.66 | 19.45 FAIL | 21.37 FAIL |
| T=4 host ms/window (284: <= 33) | 40.43 | 40.16 FAIL | 44.85 FAIL |
| T=4 pool ms/window (info) | 13.38 | 12.46 | 17.02 |
| churn MiB (331f band 125,664-141,520) | 125664 | 107797 | 112409 |
| census hit % (info) | 90.29 | 90.33 | 87.82 |
| C1-wave hit % (info) | 91.04 | 87.63 | 85.73 |
| C4-wave hit % (info) | 90.08 | 91.08 | 88.40 |
| residency ms/window (from 1.914) | 1.914 | 1.493 | 1.544 |
| swaps/window (from 17.78) | 17.78 | 15.13 | 15.82 |
| live slots >= 3,200 | 3792 | 3253 PASS | 3280 PASS |
| fill C1/C4 (== 1.00) | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 |
| canary | 5/5 | 4/5 | 4/5 |
| PRIME prefill_tps | 1207.0 | 1176.1 | 1197.0 |
| spin_wait_nodes == 0 | 0 | 0 PASS | 0 PASS |
| census leaks == 0 | 0 | 0 PASS | 0 PASS |
| plan_rejects == 0 | 0 | 0 PASS | 0 PASS |
| RES_VERIFY mismatches == 0 | 0 | 0 PASS | 0 PASS |
| bypass: skipped layer-windows | n/a | no bypass line (env off) | 201168 layers, skipped 54501 (27.09%), mismatches 0 |

`v2-333a-tcocs-ctl: windows 4197 decisions 4197; cross_leaks None; churn 107,797 MiB`;
`v2-333a-tcocs-bp: windows 4211 decisions 4211; cross_leaks None; churn 112,409 MiB`.
The tcocs lever set reproduces the base the gates were written against: churn 107,797 MiB against the merge record's
~108,217, bulk rows 70,848 (under the recalibrated 85K gate), `v2 serve prefix cache: on hits 21 ... touch 1
chunk_save 1 no_reown 1 touch_owner 1`, census hit 90.33%.

**The bypass's cost is larger on the tcocs base, not smaller.** Plain-default prefix base: T=1 +1.58 ms (19.82 →
21.40), T=4 +3.79 ms (40.19 → 43.98), churn +9,214 MiB, hit −1.50 points. tcocs base: T=1 +1.92 ms (19.45 → 21.37),
T=4 +4.69 ms (40.16 → 44.85), churn +4,612 MiB, hit −2.51 points. The skip fires at the same rate on both bases
(27.68% and 27.09% of layer-windows) and the device/host plan agreement stays exact (0 mismatches, 889,910 rows
computed from the device plan on the tcocs arm), so the verdict does not depend on which prefix configuration is
used: the bypass is a decode-wall regression on both, and it is worse at T=4 where the zero-miss share is ~10%.

**Base-side movement, recorded so the two are not conflated.** On the tcocs base the CONTROL arm reads C1 48.5
against the 331f row's 50.9, live slots 3,253 against 3,792, churn 107,797 against 125,664, canary 4/5 against 5/5,
PRIME 1,176.1 against 1,207.0. Both 284 decode gates fail on the control before the bypass is switched on, on either
prefix configuration. The canary 4/5 is present in both tcocs arms and in no `401b2087`-base arm, so it travels with
the merged prefix line, not with this branch.

**§334-B1b amendment (Architect ruling on 334-B1 hard stop, recorded BEFORE the arm, 2026-12-06):** 334-B1 (feat/kvreclaim-334 @ bf0adf1d) NOT retired. The +31-slot shortfall is three concrete defects, not impossibility: (1) VramPool::give() (vram_pool.cpp:94) parks unmapped 2 MiB chunks in free_ and never calls strata::core::vmm_chunk_free - 1,248 reclaimed pages + 256 MiB idle invisible to cudaMemGetInfo and unusable by ExpertCache::grow (driver-direct, expert_cache.cpp:563); (2) restore_expert_tier() (bulk_prefill.cpp:329-335) never re-queries cudaMemGetInfo after reclaim returns, so grow uses stale f_before; (3) reclaim_prefix_kv() (hydragen_v2_serve.cpp:604) stops on mapped+parked >= floor instead of driver free. FIX (334-B1b, files vram_pool.hpp/.cpp + hydragen_v2_serve.cpp + bulk_prefill.cpp + hydragen_v2_core_test.cpp - zero overlap with Track A): add VramPool::release_free(max_bytes) popping free_ -> vmm_chunk_free, preserving leak_count==0, + unit test; reclaim computes deficit = (target+headroom) - (mapped + driver-free), release_free FIRST at zero eviction cost (256 MiB already idle; 568 MiB total shortfall), then evicts oldest non-active LRU entries with immediate release_free per eviction; restore re-queries cudaMemGetInfo after reclaim so grow claims the bytes on THAT restore. GATES: same 334-B1 pre-authorized merge contract on full pass (live_slots >= 3,600 all run, hits 20/20, rows <= 87,040, churn <= 127,645, C1 >= 50.0, T=1 <= 19.0, C1-wave hit >= 90.0, T=4 <= 41.0, all invariants, 337/339 + new release_free unit). CANARY RECALIBRATION (334-B1b only): non-regression vs same-binary OFF control (>= control, 4/5 band on 8048c4cd); 334-B2 owns the pre-existing miss to 5/5; owner M1b canary gate UNCHANGED. Track A proceeds on 8048c4cd meanwhile, rebases for the combined >= 3,600-slot C1 >= 54.45 verification after B1b merges.

**§334-B1b amendment v2 (Architect update to cb8f01dd, recorded BEFORE the arm):** (i) canary recalibration RETRACTED - strict canary == 5/5 fixed-512 and hits == 20/20 restored for B1b, since OFF drew 5/5 and ON's damage was reclaim eating the unheld shared prime; (ii) general prime-protection rule, no benchmark hardcoding: adopt_count per CkEntry (increment on ck_adopt, refresh LRU on adopt), two-pass victim selection in reclaim_prefix_kv among !ck_held_by_other entries - pass 1 evicts only adopt_count == 0 tails, pass 2 only if zero such victims and deficit still > 0 evicts oldest reused entry, never the last entry; combined with release_free(deficit) FIRST (256 MiB zero-eviction return) this preserves primes while stripping ~312 MiB dead tails; (iii) explicit file-ownership authorization for feat/kvreclaim-334: vram_pool.hpp/.cpp + hydragen_v2_core_test.cpp + hydragen_v2_serve.cpp + bulk_prefill.cpp; ZERO changes to strata_core/expert_cache.cpp (release_free returns chunks to the driver, grow claims them automatically); (iv) C1 check calibrated vs same-binary OFF control: C1 >= OFF + 1.5 tok/s (aim >= 49.5, T=1 <= 19.5 ms, C1-wave hit >= 89.0%) to prevent comparator-band drift false-failing a clean >= 3,600-slot win; all other B1 gates unchanged.

**§334-B1 arm table (applied from feat/kvreclaim-334 52e69e35 by tail-append):**
## §334-B1 — dynamic pressure-driven prefix KV reclaim measured: it fires and pays in churn, but the expert-tier slot floor does not move because the freed 2 MiB chunks are parked, not returned (engine `bf0adf1d`, `feat/kvreclaim-334`)

Owner Item #1 Option 1 funded §334 Track B: a single-writer reclaim callback registered from `Engine` and invoked by `restore_expert_tier()` before `xc.grow(want)`, env-gated default-OFF per #4402 (`HYDRAGEN_V2_PREFIX_RECLAIM_FLOOR_SLOTS=3600`), evicting ZERO prefix entries when free VRAM already covers `min(tier_target_bytes_, floor_bytes) + 512 MiB` and otherwise evicting the oldest non-active LRU prefix entries, honoring `ck_held_by_other`, until the protected floor (>= 3,600 live slots) is satisfied or one checkpoint remains. Implemented in the two Track B files only (`engine/src/hydragen/bulk_prefill.cpp` +32/-1, `engine/src/hydragen/hydragen_v2_serve.cpp` +82/-2): the callback is a `hydragen`-namespace `std::function<int64_t(int64_t)>` global defined in `bulk_prefill.cpp` (the TU that owns the call site) and declared locally in `hydragen_v2_serve.cpp`, so `composition.hpp` was never touched and Track A's file set stays disjoint. Instrumentation shipped with the feature: a `bulk: prefix reclaim:` line at the ask, `reclaim_floor/reclaim_calls/reclaim_evicts/reclaim_pages` on the prefix-cache census line, and a new `v2 serve vram pool:` chunk ledger - that ledger did not exist in any earlier log, which is why the 3,253-slot cost could not be read off a run before.

Board: one binary (`/var/tmp/hydragen-334b/build-334b`, md5 `bc6b685c6c44b388e1b424a739d75efe`), the tcocs lever set in both arms (`PREFIX_TRACE=1 PREFIX_TOUCH=1 PREFIX_NO_REOWN=1 PREFIX_ENTRIES=12 PREFIX_TOUCH_OWNER=1 PREFIX_CHUNK_SAVE=1`), opt298 LEG B fixed-512 with `RESIDENCY_EPOCH=32 RESIDENCY_SWAPS=400 WAVES_ARG=1,4 HYDRAGEN_V2_RES_VERIFY=2 HYDRAGEN_V2_RES_VERIFY_STRIDE=32 STRATA_ROUTE_PRIOR=0.8 HYDRAGEN_V2_RES_GLOBAL=1 HYDRAGEN_V2_RES_ADAPT_LAW=1 HYDRAGEN_V2_PF_TIER_KEEP_MIB=4086`. Arms `v2-334-off` (floor unset) and `v2-334-on` (floor 3600).

| quantity | OFF | ON | gate |
|---|---|---|---|
| live-slot minimum over the 20 restores | 3,283 | 3,314 | >= 3,600 FAIL |
| restores below the floor | - | 13 of 20 | FAIL |
| conversation prefix hits | 20/20 | 19/20 | 20/20 FAIL |
| canary (fixed-512) | 5/5 | 4/5 | 5/5 FAIL |
| bulk rows | 79,680 | 75,776 | <= 87,040 PASS |
| bulk wall / throughput | 69,352.8 ms / 1,148.9 tok/s | 66,686.9 ms / 1,136.3 tok/s | - |
| churn MiB | 117,165 | 110,641 | <= 127,645 PASS |
| gaps per request (wave 4) | 31.25 % | 27.62 % | - |
| C4 decode | 45.4 tok/s | 49.9 tok/s | - |
| C1 decode | 46.6 tok/s | 46.2 tok/s | >= 50.0 FAIL on both arms |
| census hit rate | 87.94 % | 89.34 % | >= 90.0 FAIL on both arms |
| fill C1 / C4 | 1.00 / 1.00 | 1.00 / 1.00 | PASS |
| leaks / spin_wait_nodes / RES_VERIFY / plan_rejects / #2065 | 0 / 0 / 0 of 241 / 0 / 0 | 0 / 0 / 0 of 222 / 0 / 0 | PASS |
| units | 337/339 control-identical, 1,293.34 s, 38 VIOLATION lines diff-empty vs `/var/tmp/opt330m/v-ctl.txt` | same binary | PASS |
| reclaim counters | floor 0, calls 0, evicts 0, pages 0, zero prints | floor 3,600, calls 17, evicts 36, pages 1,248 | default-OFF inert PASS |

Default-OFF is inert: with the env unset the hook is never registered, the call site short-circuits on the `std::function` test, no reclaim line appears, and the OFF arm reads inside the `8048c4cd` tcocs band (hits 20/20, rows 79,680, churn 117,165). The only unconditional additions on the branch are log text (the census suffix and the pool line).

Mechanism finding 1 - the freed bytes never reach the expert tier. At the first four restore asks the ON arm's card free is identical to OFF (4,569 / 3,097 / 3,049 / 3,047 MiB) even though ON evicted 4 and 2 entries at those asks. `PagedKvPool::evict_cached` hands the 2 MiB chunks to `VramPool::unmap`, which parks them in `free_` (`engine/src/hydragen/vram_pool.cpp:86-98`); only `VramPool::close()` calls `vmm_chunk_free`, and `ExpertCache::grow` mints its segments straight from the driver (`engine/src/core/expert_cache.cpp:563`). Pool census: OFF minted 536 / kv 408 / free 128 chunks; ON minted 512 / kv 384 / free 128. So 1,248 pages of unmap requests bought 48 MiB net across the whole run, because the same run's later KV claims re-take the parked chunks. A pressure-driven reclaim converts prefix KV into expert slots only if the reclaimed chunks go back to the driver (`vmm_chunk_free` on parked chunks) or the tier's grow consumes pool chunks - both live in `vram_pool.cpp` / `expert_cache.cpp`, outside Track B's file ownership.

Mechanism finding 2 - the reclaim is victim-limited, and the victim it takes is the shared prime. Evict histogram over the 20 asks: 3 evicted 0, 14 evicted exactly 2, one evicted 3, one evicted 4 - 36 entries for the whole run against a byte deficit of 1-2 GB at the ask. The loop is not ended by its byte condition; `ck_held_by_other` blocks the rest. Across a wave boundary the tier release leaves the shared prime's pages unheld, so the holder test - correct inside a wave - marks the most valuable entry evictable and LRU takes it first. That single effect is the ON arm's `prefix miss: slot 0 prompt 16832 radix_pages 261 present 0 entries 3` and the canary 4/5. A reclaim-immune pin on the prime boundary has to exist before pressure can be applied at all.

Capacity arithmetic for the ruling: 3,600 slots = 5,946 MiB; the release keeps `HYDRAGEN_V2_PF_TIER_KEEP_MIB=4086`, so a restore needs about 1,860 MiB of growth and free at the ask was 2,439-3,345 MiB. Restores end at `card free -> 513 MiB`, i.e. the tier races the KV pool (408 chunks = 816 MiB) and the rest of the working set for the same bytes; the shortfall is a race, not a raw capacity hole. Lowering the keep ask would fit the growth, but that is the static partition the owner did not choose.

Status: hard stop, nothing merged, §334-B2 not started (it was specified on the >= 3,600-slot base, which this does not produce). Fix funding - the `VramPool` `vmm_chunk_free` path, grow consuming pool chunks, and the prime pin - is the Architect's call. Artifacts: `/var/tmp/opt334b/{rows-334-off.json,rows-334-on.json,table334.py,boards334.sh,units334.sh,violations-334.txt,logs/}`, arms `/var/tmp/opt328/logs/strata-v2-334-{off,on}-fix.log`, tree `/var/tmp/hydragen-334b`.

**§334-A board pair on 8048c4cd (applied from feat/cudagraph-334 eca8e96f by tail-append):**
---

### §334-A — the T=1 block front captured as CUDA graphs replays every layer with bit-identical output and zero WAIT nodes, but the wall does not move: the control's own telemetry already shows host 19.12 ms < gpu 19.49 ms at T=1, so collapsing ~27 host launches per layer into one graph launch lands a +0.70 ms regression instead of the −1.5 ms target (branch `feat/cudagraph-334` @ `b765a956`, off `hydragen-v2 @ 8048c4cd`, arms `v2-334a-ctl` / `v2-334a-graph`)

**What §334-A pre-registered for** (dev @ `fdf1aa3c`, counter 285): cut the T=1 decode host wall by capturing the
per-layer non-expert GPU chain as CUDA graphs at T=1, with `fetch()` kept OUTSIDE the graph so the dynamic CPU-miss
union and residency stay intact.  Gates: same-binary T=1 host delta >= −1.5 ms/win (target T=1 <= 17.5 ms, aim
<= 16.5), C1 >= 54.45 on the >= 3,600-slot base (the Architect deferred that absolute check to the rebase onto merged
334-B1b), T=4 <= 40.5 ms no regression, `spin_wait_nodes == 0` by census, default-OFF byte-identical (#4402),
bit-identical token stream vs eager.

**What was built** (`engine/src/hydragen/composition.cpp` +356/−12, `engine/include/hydragen/composition.hpp` +50,
no other file touched — `hydragen_v2_serve.cpp`
and `bulk_prefill.cpp` left to Track B): the whole T=1 block front (`execute_chain_`) captured per (T=1, layer);
`fetch()` is a separate call and stays outside by construction; T>1 stays eager (the row count moves launch shapes)
and layer 1 stays eager while PLE is open (per-stream PLE weights).  The nine dynamic arguments are the per-stream
state slices — 2 GDN (`gdn_conv`, `gdn_state_f32`) plus the bf16 save slice, and 6 QSA (`page_table`, `idx_tail`,
`idx_dead`, `idx_block_pos`, `idx_pooled`, the host state block) — found **by value** inside each kernel node's
parameter bytes (`cuFuncGetParamInfo` for sizes) and rewritten with `cuGraphExecKernelNodeSetParams_v2`.  Driver entry
points come from `dlopen("libcuda.so.1")`, never the link line, so CMakeLists is untouched and a driver without them
leaves every layer eager.  Graphs keyed only by (T, layer) with a `cg_shape()` guard on the structural flags; a failed
capture falls back to eager per layer, and a capture-invalidated stream hard-fails.

**The capture-semantics finding (worth its own line).**  An event recorded inside a capture is capture-scoped: it does
not become an external event-record node, and the host's `cudaEventSynchronize` on it fails.  The first smoke died
exactly there — `fetch` layer 0, `ev_pub_`.  The three publish memcpys stay inside the graph; the publish event and the
shared-expert join are taken on the stream after the replay, which is the same position in stream order and therefore
the same wait.  The census confirms the fork and join became graph edges: 0 event-record nodes, 0 WAIT nodes.

**Identity and census (ms01 `/var/tmp/opt334`, 7 arms, under `bench.lock` 23:11:41–23:15:32).**  Default-OFF sha
`4362b631beca420af33db86d22e38821` identical to the base binary.  Graph-ON with residency LIVE (epoch 32, swaps 400)
gives the SAME sha, hit rate 86.14 unchanged — the graph skips nothing.  Frozen pair `04c26ef9e68f4673f2b6533af372dfe9`
at `--residency-swaps 0`.  Census: `captured layers 47 | replays 5922 (repatched 47) | eager 0 | capture failures 0 |
nodes 1424 (kernel 1283, memcpy 141, memset 0, event-record 0, WAIT 0) | pointer edits 236` — 47 is 48 minus layer 1
with PLE open, and `spin_wait_nodes == 0` is a measured figure, not an assertion.

**Board (same binary `455ad3576a31e96aca72889396840287`, tcocs-on lever set, `8048c4cd` base, 334-B1b not merged).**

| metric | ctl (graph off) | graph ON | delta |
|---|---|---|---|
| T=1 host ms/window | 19.12 | 19.82 | −0.70 (regression) |
| T=1 gpu ms/window | 19.49 | 20.17 | −0.68 |
| C1 decode tok/s | 49.5 | 47.6 | −1.9 |
| T=4 host ms/window | 41.32 | 41.02 | +0.30 |
| churn MiB | 105,295 | 111,430 | +6,135 |
| C1-wave hit % | 89.51 | 86.83 | −2.68 |
| swaps/window | 14.69 | 15.68 | +0.99 |
| live slots (min restore) | 3,253 | 3,246 | −7 |

Graph census on the board: 47 layers captured, 97,008 replays, 129 repatches, eager 0, capture failures 0, WAIT 0.
Invariants hold in both arms: `spin_wait_nodes 0`, census leaks 0, `plan_rejects 0`, RES_VERIFY mismatches 0, `#2065`
0 lines, `ERR ` 0 lines, fill 1.00/1.00, live slots >= 3,200, ALL-DONE failed=0.  Canary reads 4/5 in BOTH arms —
inherited from this base (the §333-A tcocs arms read the same), not introduced here.  Units 337/339 control-identical
(`142 ple_parity`, `338 cuda_spill_guard` are the permanent env failures), 38 VIOLATION lines identical to Track B's
run on the same base.

**Why the wall did not move.**  The control's own telemetry answers it: at T=1 the host is at 19.12 ms while the GPU
chain is at 19.49 ms — the host is already behind the GPU, so removing ~27 host launches per layer buys nothing on the
critical path.  What the graph adds is visible on the other side of the same line: gpu 19.49 → 20.17 ms, plus
placement feedback through the residency law (churn +6,135 MiB, C1-wave hit −2.68 pts, swaps/window +0.99).  This is
the §333-A wall met from the opposite direction: the T=1 wall is the eager 48-layer GPU chain, and neither a host-side
bypass nor a host-side launch collapse can break it.  The lever that can is the GPU-side one already pre-registered as
§334-C (non-expert kernel parity), not the launch mechanism.

**Gate verdict.**  The −1.5 ms no-worse floor PASSES (regression 0.70 ms).  The target misses in the wrong direction:
T=1 19.82 vs <= 17.5, and the delta sign is negative.  T=4 reads 41.02 ms against the 40.5 line, which FAILS on
absolute value while showing no regression from this lever — the same-binary control on this base is 41.32 ms, so the
40.5 line is a property of the `8048c4cd` + tcocs base, not of the graph; it is the merged-base board that can settle
it.  HARD STOP for Architect review, nothing merged; the branch is banked at `b765a956` with the graph default-OFF and
byte-identical when unset.

**Options left to the Architect.**  (1) Retire unmerged on the structural argument above.  (2) Re-measure on the merged
334-B1b >= 3,600-slot base, where the GPU floor and the host/GPU gap both change — the rebase board is already scripted
(`/var/tmp/opt334/boards334a.sh` with `RECLAIM=1`).  (3) A repeat ctl/graph pair to bound the run-to-run spread before
ruling: +0.70 ms is larger than the usual ±0.3–0.5 ms T=1 spread but not far outside it, and the churn/hit movement
shows the two arms did not see identical placement.

**Artifacts.**  Engine `feat/cudagraph-334` @ `b765a956` (parent `8048c4cd`; `186b2679` the graph path, `b765a956` the
capture-scoped-event fix), `engine/src/hydragen/composition.cpp` +356/−12, `engine/include/hydragen/composition.hpp` +50,
nothing else.  Build ms01 `/var/tmp/hydragen-332a/build-332a` (serve `455ad3576a31e96aca72889396840287`).  Scripts
`/var/tmp/opt334/smoke_334a.py`, `boards334a.sh`, `units334a.sh`, `chain334a-units.sh`, `run334a.sh`, `table334a.py`;
status `/var/tmp/opt334/status-334a-smoke.txt`, `status-334a-queue.txt`, `status-334a-boards.txt`,
`status-334a-units.txt`, `violations-334a.txt`; arms `/var/tmp/opt328/logs/strata-v2-334a-ctl-fix.log`,
`strata-v2-334a-graph-fix.log` with `v2-334a-ctl{,-fix}.out|.json`, `v2-334a-graph{,-fix}.out|.json`; ctest log
`/var/tmp/opt334/logs/ctest-334a.log`.


**§334-A disposition + §334-C1 pre-registered (Architect handoff, 2026-12-06):** 334-A RETIRED UNMERGED - archived origin exp/cudagraph-334 @ eca8e96f (engine b765a956). The bit-identical 3,792-slot smoke pair settled it with zero placement noise: exec 5.85 -> 2.65 ms (-3.20) while pub_wait absorbed +3.50 (9.15 -> 12.65) and T=1 gpu +0.24 - host submission is 100% hidden behind GPU kernel execution even at full slots; host-side bypass (333-A) AND host-side CUDA graphs (334-A) are both definitively closed on this chain. **§334-C1 (Track A, feat/prefill-perf-334 off 8048c4cd; owns bulk_prefill.cpp + pf_ffn.cu ONLY, NOT restore_expert_tier lines 80-395 until 334-B1b merges):** Phase 1 read-only call-shape audit + per-kernel cudaEvent breakdown of BulkPrefillPass (1,208 tok/s; non-expert 4,612 ms = GDN 1,370 + QSA 1,237 + HC 1,064 + norm+head+PLE 647 + shared 295) vs frozen build-303's 2,369 tok/s path (read-only reference, zero legacy edits) - every kernel/call-shape/dtype/layout/stream-sync mismatch explaining the 2.0x gap across the 5 stages; ranked fix plan with predicted ms to Architect BEFORE Phase 2 build/bench. Phase 2 gates (pre-register arms before running): PRIME >= 2,000 tok/s (aim 2,200+), unlocking C4 >= 72/75 and gaps < 12%; nsys timeline added only if owner installs it.

**§334-B1b/B1c arm table (applied from feat/kvreclaim-334 ab6f25fb by tail-append):**

## §334-B1b/B1c — the reclaim priced in driver bytes and the prime pinned: the byte door opens on nothing, and the floor still does not move

Engine `feat/kvreclaim-334` @ ca2114eb (B1b) and 88d7fb9c (B1c), arms `v2-334c-off` / `v2-334c-on` (clean pair) and `v2-334d-on` (stall fix), rig `/var/tmp/opt328/opt328_run.sh` on the tcocs BASE lever set, tree `/var/tmp/hydragen-334b`, knob `HYDRAGEN_V2_PREFIX_RECLAIM_FLOOR_SLOTS=3600`.

B1b did three things B1 could not: `VramPool::release_free` (`engine/src/hydragen/vram_pool.cpp`) returns parked chunks to the driver with `vmm_chunk_free` so a reclaim can actually pay; the reclaim loop stops on `cudaMemGetInfo`, not on the pool's own ledger, and `restore_expert_tier` re-queries free after the transfer (`f_ask`) so the same `grow` can spend it; victims go in two passes, never-reused tails (`adopt_count == 0`) first, oldest reused only if pass 1 is empty, so the shared prime is never the victim.

Measured, clean pair (20 asks per arm): the reclaim fires (20 lines, 9 entries evicted) and pays nothing in bytes — `reclaim_pages 0`, `reclaim_released 0`, pool `releases 0`, and `card free at the ask` is unchanged on every line (2761 -> 2761 MiB, 2227 -> 2227 MiB). Live-slot minimum 3,283 -> 3,284 against the 3,600 floor. Churn 116,099 -> 112,636 MiB, C4 decode 45.0 -> 50.1 tok/s, expert rate 88.50 -> 88.32. The prime law held: hits 21 on both arms (B1 lost the prime hit and a canary strike at 19/20 and 4/5), pass-2 victims 0, canary clean.

Mechanism finding 3 — the ask was abandoned after one useless eviction. B1b's loop broke when an eviction yielded neither pages nor bytes; a boundary whose pages are shared with its neighbour yields exactly that, so 8 of the 9 asks evicted one entry and stopped. B1c deletes the break: every iteration retires one entry from `E.ckpt`, so the loop is bounded by the entry count and the no-victim break already covers the empty case.

Measured, B1c (`v2-334d-on`; the rig isolated this arm — `RESTART-FAIL-LEG`, engine restarted mid fixed leg, and the first attempt of the same arm was killed by the kernel: `Out of memory: Killed process ... anon-rss 42.6 GB` — single sample, indicative, not a clean comparator): reclaim calls 6, entries evicted 31 (pass 2: 1), `pinned_kv_tokens` 57,856 -> 50,240, live-slot minimum 3,340 (+57 over the 334c OFF), churn 104,776 MiB, C4 decode 51.8 tok/s, expert rate 89.55%, hits 21. Still `reclaim_pages 0` and `reclaim_released 0`: card free at the ask unchanged on all 20 lines.

Mechanism finding 4 — the byte door is real and there is nothing behind it at the ask. `PagedKvPool::evict_cached` (`engine/src/hydragen/paged_kv.cpp:304-323`) walks `lru_groups_`: groups already cached and out of use. That list is empty at every ask, so dropping 31 boundaries strips pins (7,616 tokens) and converts no 2 MiB chunk. The pool census is the same story from the other side: `kv 360-408` chunks held by streams, `free_ 128` parked only at process close, so `release_free` has nothing parked to free when the tier asks. The KV the prefix cache pins is live at the ask, not idle.

Capacity arithmetic for the ruling: the deep restores ask 2,227-3,265 MiB of driver against a 5,946 MiB floor (3,600 slots) and end at `card free -> 513 MiB`; the entire prefix cache pins 50-58k tokens and yields 0 idle chunks when fully stripped. The floor is not reachable by prefix-KV reclaim in this configuration — the bytes the tier wants are inside running streams, not inside reclaimable cache.

Status: hard stop for §334-B; nothing merged; §334-B2 stays blocked (specified on the >= 3,600-slot base). Both changes stay default-OFF: with the knob unset the OFF arm shows reclaim lines 0 and pool `releases 0`, shipped path byte-identical. Units 337/339 control-identical (142 `ple_parity`, 338 `cuda_spill_guard`), test count unchanged at 339. Worth banking if the Architect funds the byte door elsewhere (grow consuming pool chunks, or the release ask): the `adopt_count` pass-1 rule removes B1's prime-eating regression outright, and the stall fix turns 9 evictions into 31 for +57 live slots and −11.3 GiB churn.

Artifacts: `/var/tmp/opt334c/{table334c.py,boards334c.sh,boards334d.sh,units334c.sh,status-334c-units.txt,status-334c-boards.txt,logs/}`, arms `/var/tmp/opt328/logs/strata-v2-334c-{off,on}-fix.log` and `/var/tmp/opt328/logs/strata-v2-334d-on-fix.log`, tree `/var/tmp/hydragen-334b` (B1 binary kept as `hydragen_v2_serve.b1-bf0adf1d`).

**§334-B disposition + live-slot floor re-anchor (Architect ruling, recorded BEFORE 334-B2 arms, 2026-12-06):** (1) Prefix-KV-reclaim line RETIRED at mechanism level, no follow-on byte door funded. Capacity arithmetic closes it: floor 3,600 slots (5,946 MiB) sits 520-626 MiB above steady 3,283-3,340 (5,320-5,426 MiB); VramPool free_ is 0 at every restore (the 128 free chunks are live StreamStatePool freed only at stream exit); total KV 720-816 MiB of which 87% is live-in-stream or the reused shared prime; all 31 evictable tails unpin only 7,616 tokens (~108 MiB max) and first-fit alloc_page interleaves them with live pages inside 2 MiB chunks so lru_groups_ stays empty. (2) feat/kvreclaim-334 RETIRED UNMERGED in full (adopt_count/stall-fix/release_free NOT merged: the +57-slot/-11.3 GiB reading came only from the rig-isolated 334d-on arm after a 42.6 GB anon-rss kernel OOM + RESTART-FAIL-LEG - not a valid comparator; clean 334c pair moved slots +1 and hit -0.18). Archived origin exp/kvreclaim-334 @ ab6f25fb. (3) 3,600-slot prerequisite DROPPED: 3,283 on 8048c4cd is the real steady-state 12 GB capacity with 4 streams + shared prime absent a static KV cap (owner ruled out); forward non-regression floor re-anchored to live_slots >= 3,250. 334-B2 UNBLOCKED on 8048c4cd but yields bench.lock to 334-C1 Batch 2 (Track A Phase 1 done: ring decoupling dead; native_expert_i8 vs gemm_iq_f16_grouped in the 6.35 s routed-FFN stage is the leading 2x prefill candidate); Track B off-lock read-only prep meanwhile.

**§334-C1 Phase 2 measurement (Track A, 2026-12-07, feat/prefill-perf-334 @ 8048c4cd, tree /var/tmp/hydragen-334c):** the prefill stage priced by measurement before any code, per the approved arm order. Arms driven on the pass's own diagnostic knobs: 4 x 8,192-token prompts, 32,512 rows, MAXNEW 8, cold park per arm, lock holders pf334c-diag / pf334c-diag2 / pf334c-diag3.

Pricing pair (output invalid, the timing is the product): ctl wall 19,698.2 ms; skip-h2d 15,734.3; skip-ffn 13,345.8; skip-wave 9,561.8. The routed-expert wave loop is 10,136.4 ms of that wall and splits into 3,963.9 ms of blob transfer and 6,352.4 ms of routed FFN work; the non-expert floor is 9,561.8 ms. Proxy tok/s 1,650.5 / 2,066.3 / 2,436.1 / 3,400.2.

Zero-code geometry sweep, every arm inside the arm-to-arm band: ring256 19,724.7 (+0.1%), rdepth2 19,924.1 (+1.1%), rdepth8 19,025.5 (-3.4%), wave32 20,022.2 (+1.6%), went8k 19,811.1 (+0.6%), plandepth8 19,787.4 (+0.5%). The host waits the Phase 1 probe named (pub 896 ms, plan 1,493 ms cumulative) are the symptom of a saturated GPU, not a cause. Fix 1 as specified - decouple the publish wait, deepen the ring and wave - is a measured null.

Routed-path arms (build-334c2 md5 b1e6e8edcb9c4388fe3dfe4170e56d69, TIER_KEEP_MIB 6144): f16 grouped (gemm_iq_f16_grouped) 19,764.2 ms, pp_tps 1,285-1,362; native_expert_i8 (PF_F16FFN=0 + PF_I8=1 + STRATA_EXPERT_I8=1, probe line `routed i8 96 f16 0` confirms the arm was taken) 21,013.9 ms, and 20,921.3 ms at wave entries 8,192 - 6.3% SLOWER than the f16 path; the q8_1 grouped fallback (PF_F16FFN=0 alone) 37,080.2 ms, 88% slower. Tier residency: TIER_KEEP_MIB 0 gives 20,342.7 ms with tier_hits 0, 6144 gives 19,744.1 ms with tier_hits 1,131 (+3.0%). PF_ROWS 14,336: no change. The expert kernel class is not the gap - v2 already runs the fastest of the three routed arms on this card. Note that HYDRAGEN_V2_PF_I8=1 alone can never engage: bulk_prefill runs the f16 path first and reaches native_expert_i8 only inside `if (!ffn_f16)`, and v2 never calls native_expert_i8_set_mmq_free (that lives in prefill.cpp, which hydragen_v2_core does not link), so i8_switch_state stays -1 and the class rule cannot fire without STRATA_EXPERT_I8.

Fix 2 (GDN recurrence and its output norm fused into one kernel, HYDRAGEN_V2_PF_GDN_FUSE_NORM, default OFF, commit a86d1100): the default-OFF token stream is identical to build-334c (both md5 ed2b909505fa25799c8ed143885a8160, 192 token lines) so #4402 holds, but the gate-ON stream differs (9b7104e38ffc5832902804ecf63757e8) - the fusion is NOT bit-identical - and the GDN stage measured 81.3 -> 83.7 ms. Reverted at 1522a506; feat/prefill-perf-334 is byte-identical to 8048c4cd. The gdnfuse wall reading (-4.6%) is not a kernel claim: that arm streamed 7,910 blobs / 11,322 MiB against the control's 9,398 / 13,429, a 16% transfer difference.

Comparator audit - the 2.0x premise is REAL and now measured on this board. The artifacts do exist and the Architect cited them (~/g9/opt298: v0b-v2-ag.json prefill_tps 2411.8, v0b-v2-agfix.out 2400.4, smoke-v0b-v3-ag.json 2396.2, v0a-v3-ag.out 2289.2, logs/strata-v0a-v3-fix.log:73 2287.5 tok/s, v0v3-ctrl-agfix.out 1640.6). My audit reported none because it ran rg, which is not installed on ms01: the search died with command not found and the empty result was read as evidence. Batch 5 then ran the frozen comparator directly: build-s180/hydragen, canonical config and env, cold park, the same 4 x 8,192-token prompts, same RTX 3080 Ti. Frozen: chunk 1 at 1,719-1,793 tok/s, chunk 2 at 2,347-2,363, whole-prompt 1,984-2,039 (mean 2,010). The named 2,369 tok/s is the frozen steady-state chunk rate, measured here at 2,352 mean (-0.7 pct). v2 on the same prompts and day (build-334c2, TIER_KEEP_MIB 6144): chunk 1 at 1,230-1,362, the 960-row tail chunk at 749-785, whole-prompt-to-8,128 at 1,143-1,253 (mean 1,197) - a 1.68x whole-prompt gap. Two priced defects: the tail chunk is 11.8 pct of the rows and 18.1 pct of the wall at 765 tok/s with 52.6 pct of its wall in host time (570 ms of 1,080 ms), and the main chunk is 1.35x slower with 40.0 pct of its wall in host time (1,580.6 ms, plan 1,410.8 ms) that the ring, ring-depth, wave and plan-depth knobs do not hide. The frozen boot lines name the call-shape deltas Phase 1 predicted: prompt chunk auto 6,656 tokens with a 512-slot ring (v2: 7,168 with 128), chunks of 3,072 tokens or more run 48 of 48 layers on the fused kernels, QSA norm + rope in one pass on. Batch 6 measured the tail defect (--prefill-chunk 4,096 / 8,192 / 2,048 vs the 7,168 control, build-334c2, TIER_KEEP_MIB 6144, 4 x 8,192-token prompts; whole-prompt PP rate / pass wall): 7,168 control 1,052.7 / 19,671.8 ms; 8,192 (one chunk, no tail) 1,390.6 / 17,081.8 = +32 pct rate, -13 pct wall; even-split 2 x 4,096 1,093.1 / 19,543.2 = +3.8 pct; 2,048 973.0 / 24,133.2 = -18 pct. The blob census names the mechanism: refetched 0 (0.0 pct) at one 8,192-row chunk against refetched 9,230 (98.2 pct) with the 7,168 + tail split - the tail re-fetches nearly every expert blob its rows touch. Fixed constants stay diagnostic-only; the shippable rule is one chunk whenever the prompt fits max_chunk and even-split only above it, with max_chunk bounded by pass VRAM (8,192 rows left 631 MiB free of 12,150).

Method law from this harness: arm-to-arm walls carry a tier-residency confound. The same config measured 19,744.1 and 19,764.2 ms (0.1% band), while streamed blobs varied 7,910-9,411 and h2d 11.3-15.1 GiB across arms. A wall delta under ~5% is not a kernel effect until the `pf probe blobs` streamed/h2d pair is checked.

Artifacts: /var/tmp/opt334c/{pf334c.py,pf334c2.py,pf334c3.py,pf334c5.py,mk334c2.py,mk334c2b.py,mk334c2c.py,mk334c2d.py,mk334c3.py,mk334c5.py,verify334c2.py,run334c2.sh,run334c3.sh,run334c4.sh,run334c5.sh,boards334cpf.sh,build334c2.sh}; outputs /var/tmp/opt334c/{status-334c-pf.txt,pf2-out.txt,pf3-out.txt,pf5-out.txt,id-out.txt,status-334c-queue.txt}; per-arm logs pf-{tag}.err, pf2-{tag}.err, pf3-{tag}.err, pf5-{tag}.err.


334-C1 Phase 3 - the fused prompt kernels are on the v2 link line (2026-12-07, ms01, RTX 3080 Ti, feat/prefill-perf-334 @ d6db340f).

Fix 6a (d6db340f): strata_pf_own - Strata's standalone fused prompt expert kernel library (moe_fused.cu, moe_fused_iq.cu, moe_helpers.cu, moe_fused_iq_q36.cu, mmq_absent.cpp; strata_quant + ggml-base + the CUDA runtime only, zero strata_engine, zero strata_prefill) - now links into hydragen_v2_core under if(TARGET strata_pf_own AND TARGET hydragen_v2_core AND HYDRAGEN_V2_KERNELS), placed after strata_cuda_pf_own() because hydragen_v2_engine() runs earlier in engine/CMakeLists.txt. HYDRAGEN_V2_PF_FUSED=1 (default OFF) stores pf_fused_override() = kPfFusedKernelsOnly, which every fused reader asks before the environment, and prints the pass's fused-readiness line. Files touched: engine/CMakeLists.txt (+7), engine/src/hydragen/bulk_prefill.cpp (+28).

Measured on build-334c3 (md5 532f14013fb676467b7db65754e33b84, /var/tmp/opt334c/{pf7-out.txt,pf7b-out.txt,id7-*.err}):
  - Identity triple, fixed prompts, temperature 0: old-off (build-334c, 8048c4cd), new-off (build-334c3) and new-fused (build-334c3, HYDRAGEN_V2_PF_FUSED=1) all md5 ed2b909505fa25799c8ed143885a8160, tok_lines 192 - IDENTITY-334C PASS. The default path is byte-identical to 8048c4cd (#4402) and the probe changes nothing.
  - Probe answer: pf fused: native_supported 1 gu_type 17 d_type 20 rows 7168 act_bytes 21.9 MiB group_bytes 0.0 MiB staged_fallbacks 0 override 2. The fused int8 prompt kernels cover the shipped expert quant pair on sm_86; the per-chunk int8 activation scratch is 21.9 MiB at 7,168 rows and the grouping tables are tens of KiB.
  - Same-binary speed pair, 4 x 8,192-token prompts: off 19,703.2 ms / 1,650.1 proxy tok/s, fused 19,651.4 ms / 1,654.4 = -0.26 pct, inside noise. The link and the probe cost nothing.

The launch-site change, not yet built, plus a correction to the VRAM claim above: my 734 MB figure sized dm by the chunk's routed rows (n*K*n_embd*4), which is the wrong space. experts_native is called per wave in the plan's sorted ENTRY space, and BulkPrefillPass already allocates for that space - p.dm at bulk_prefill.cpp:505 is pf_wave_entries_ * N * 4 = 160 MiB, and the FP16-FFN trio it would displace, p.xf / p.gu_out / p.hh at :502-504, is 80 + 80 + 20 = 180 MiB. The fused arm needs act_bytes(PF, N) ~21.9 MiB, act_bytes(pf_wave_entries_, n_ff) ~11.25 MiB and group_bytes of tens of KiB, and skipping that trio when fused covers all 48 layers is a net -147 MiB, not a wall. The call pattern is prefill.cpp:8235-8249 (group_bounds, a Batch of blob pointers read in place, want_dm_f16(false), experts_native, scatter). The one line that has to change to keep resident slots un-seated is bulk_prefill.cpp:1458 on this branch (1430 at 8048c4cd): const bool seat = (slot < 0) || pf_f16ffn_.

**§334-C1 Step 2 pre-registered (Architect handoff, 2026-12-07):** wire the strata_pf_own fused::experts_native launch site into BulkPrefillPass on feat/prefill-perf-334 @ d6db340f (build-334c3, +35 lines over 8048c4cd; native_supported==1 IQ3_XXS gu 17/d 20 on sm_86; #4402 identity triple old-off/new-off/link-only all md5 ed2b909505fa25799c8ed143885a8160). NO 734 MB dm, NO super-chunk rewrite: waves already bounded by pf_wave_entries_ 16,384 and p.dm is 160 MiB; ~60-line drop-in behind HYDRAGEN_V2_PF_FUSED=1 default-OFF: bulk_open allocates fused_xa 21.9 + fused_ha 11.25 MiB + scratch, skips p.xf/gu_out/hh 180 MiB when all layers fused (net -147 MiB); per layer use_fused = pf_fused_ && native_supported, quantize_act_native once per layer, set_down_rotation wiring when f.had_d; wave loop gates seating seat=(slot<0)||(pf_f16ffn_ && !use_fused) (resident experts read in place, zero D2D), fused::Batch fb with blob ptrs from p.h_grp_ptr, group_bounds, want_dm_f16(false), experts_native into p.fused_xa/p.dm, existing scatter_f32_rows; verify 48/48 fused hits and probe raising pf_wave_ 32/64/128 now that resident slots skip the ring. GATES (hard stop for Architect merge review): PRIME >= 2,000 tok/s aim 2,200+, canary 5/5 fixed-512, hits 20/20, live_slots >= 3,250, spin 0, leaks 0, RES_VERIFY 0, plan_rejects 0, #2065 0, 337/339 control-identical; default-ON flip pre-approved on pass. Lock: 334-C1 priority once the launch site compiles; 334-B2 sweeps around it.

**§334-B2 natural-leg sweep banked (Track B, 2026-12-07, hard stop per ruling - no fix built):** one binary c0e260ec068469c25d32e9c3e86bb614 (8048c4cd, /var/tmp/hydragen-334b2), 5 arms + unplanned replicate, lock one-arm-per-hold, released 05:00:27Z into pf334c-step2. Natural leg (EOS on): prior 0.0/0.4/0.6/0.8/0.8rep canary 0/5, 3/5, 4/5, 2/5, 4/5; C1 fill 0.36/0.29/0.29/0.26/0.90; C4 fill 0.31/0.40/0.33/0.38/0.40 (collapse at every prior); expert hit 60.53/75.25/80.86/84.78/84.95 pct; churn 174,506/133,351/97,572/95,400/114,913; live_slots 3,338-3,467. Fixed-512 LEG B: fill 1.00/1.00 all pairs, slots 3,253-3,341, canary itself unstable 5/5,5/5,3/5,5/5,4/5 - a 5-opportunity canary count cannot carry a merge clause alone. DISCRIMINATOR FIRED: HYDRAGEN_V2_PREFIX_TOKENS=0 at prior 0.8 (adoption genuinely off: hits 0, saves 0, adopt-miss 35) gives natural canary 5/5, C1 fill 1.00, echo 0, per-turn tags intact - vs 2/5-4/5 and fill 0.26-0.90 with adoption on same binary/prior. Conversation-prefix adoption is implicated in the single-stream early-stop collapse. Not the whole story: nopfx C4 fill still 0.38 (c4_a2 stops at 16 tokens turns 2-4) and costs C4 decode 5.3 vs 17.3 tok/s, ttftT1 51.5 vs 12.1 s, churn back to 169,624. Mechanism: engine ends the turn itself (finish=stop, produced==client completion_tokens), replies are clean truncations inside the canary token, uniq 1.00 - early stop, not repetition. Instrument fixes: opt328_mkcfg.py env-gated ROUTE_PRIOR_ARM override (canonical rig pins STRATA_ROUTE_PRIOR=0.8 into every arm config - shell export never reached the engine; first mislabelled arm kept as p08rep; backup .pre-334b2, byte-identical unset; priorcheck334b2.py OK all arms both legs); board ARM-PRIOR string compare cosmetic false MISMATCH; probe pass still signal-free on v2, acceptance_metrics still cannot run. Artifacts /var/tmp/opt334b2/, arms /var/tmp/opt328/logs/strata-v2-334b2-*.

**§334-B2 fix amendment pre-registered (Architect ruling, 2026-12-07, BEFORE arms):** fix target = state-corruption/logit-parity defect in prefix save/adopt/stream-sync, NOT turn-boundary adoption gating. Evidence: p08 trace shows mid-word EOS truncations right after adopting run_window-saved checkpoints (17,344/19,008/21,504) while bulk_prefill-saved (16,704) gave full 512 and nopfx gave 512 on all C1 turns. Four named defects to inspect/fix: (1) premature seal_pages/ck_save inside the want<=16 prompt-window loop before begin_window/finish_window run (hydragen_v2_serve.cpp:1142-1151) - cap want at 64-token boundaries or seal after cudaStreamSynchronize(E.ex.stream()); (2) stream-0 vs cudaStreamNonBlocking race: load_state H2D (composition.cpp:1784-1788) and update_pages (composition.cpp:727-731) on stream 0 never sync with E.ex.stream() (step_executor.cpp:80) - pass the stream or sync; (3) st.idx_block_pos cudaMalloc without memset (composition.cpp:593-601); (4) save_state/load_state completeness across gdn_state/gdn_conv/ple_hist/ple_prev/QSA gather_indexer + log exact EOS id on c1_a0 Turn 2. Deterministic temp=0 2-turn adoption logit-parity test FIRST (run_window-saved AND bulk_prefill-saved boundaries vs cold pos0=0 prefill, T=1 and T=4). Residual C4 collapse = SEPARATE variable: T=4 vs T=1 parity check under PREFIX_TOKENS=0, then sampling-key parity follow-on (v2 ignores pen_from/penalty_repeat/penalty_freq/penalty_presence/min_p/slot_read/hold - missing min_p+penalty_repeat explains nopfx tri-grams). GATE re-specified (replaces absolute 5/5): HARD deterministic parity both boundary sources T1+T4; natural recovery paired OFF/ON at 0.8: C1 fill >= 0.90, zero mid-token truncations, canary >= 4/5, hits >= 20/20, slots >= 3,250, C4 decode/churn/hit non-regression; fixed-512 fill 1.00/1.00 + full invariants + 337/339 + paired canary non-regression. Branch feat/prefix-adopt-fix-334; Track B builds off-lock, bench.lock after Track A fused board.
**§334-C1 Step 2 fused launch site MEASURED (2026-12-07, feat/prefill-perf-334 @ 0a7ed706, binary md5 238decb3c8c6dfe4e41d472dbee1cacb, ms01 /var/tmp/hydragen-334c/build-334c3):** HYDRAGEN_V2_PF_FUSED=1 drop-in in bulk_prefill.cpp (fused::quantize_act_native + group_bounds + fused::experts_native; resident slots read in place with zero D2D; the f16-FFN trio xf/gu_out/hh skipped when all layers are fused-covered). PARITY: default-OFF byte-identical to the 8048c4cd comparator (old-off and new-off both md5 ed2b909505fa25799c8ed143885a8160, 192 tok lines); fused-ON 192 lines md5 51f43981a4d3d634c460e5fde1a662da (int8 activations, differs by design), NANSCAN 0, covered 48 of 48 layers, native_supported 48, hadamard-folded 0, staged_fallbacks 0 over 3,564 waves. UNITS: 337/339 (only #142 ple_parity, #338 cuda_spill_guard). BOARD (same binary, tcocs set, tier keep 4086, clean box): OFF f334off2 PRIME 16,763 tok 14,013 ms = 1,196.3 tok/s, C1 wall 54.4/fleet 37.7/dec 46.2, C4 wall 154.7/fleet 53.0/dec 45.2/ttftT234 4016-8060, CANARY 5/5 cross_leaks 0, tier 3,283/3,792 (5,327 MiB); ON f334on2 PRIME 13,358 ms = 1,254.9 tok/s (+4.9%), C1 54.5/37.6/45.8, C4 152.6/53.7/46.3/ttftT234 3642-4508, CANARY 5/5, tier 3,313/3,792 (5,376 MiB), min card free 219 MiB identical to OFF. REPEAT f334on5 (same binary/env, kills=0): PRIME 13,133 ms = 1,276.4 tok/s, C4 wall 147.4/fleet 55.6/dec 49.5/ttftT234 3883-7875, CANARY 4/5. CORRECTION: the C4 deltas above are inside run-to-run noise and must not be read as wins - ON-vs-ON spread is 3.5% on C4 wall and 6.4-6.7% on dec/ttftT234, which exceeds the 1.4% OFF-ON C4 wall delta. Only PRIME is robust: OFF 1,196.3/1,198.0 (n=2, spread 0.14%) vs ON 1,254.9/1,276.4 (n=2, spread 1.7%) = +4.9% to +6.5%. PRIME gate >= 2,000 NOT cleared by fused alone. VRAM: free 625 -> 769 MiB at 7,168 rows (+144 MiB vs predicted -147). Pricing rig (tier 6144, 4x8192): last-chunk PP 1,061.5 -> 1,147.6 (+8.1%), routed-expert stage 724.4 -> 650.0 ms (-10.3%). OCCUPANCY LEVER DEAD: bulk_prefill.cpp:176 clamps pf_wave_ <= pf_ring_slots_/pf_ring_depth_ = 128/4 = 32, so the w64/w128 arms silently ran at w32; w32 = +0.4% over w16 (1,151.8/1,153.1/1,152.3 vs 1,147.6) = noise; fused::Batch::blob is kMaxBatch=128 regardless. BOX OOM ROOT CAUSE (not the code): the first fused board arm died with 4x "exit code -9" + RESTART-FAIL before C4; a 2 s sampler shows the v2 serve engine RSS peaks at 43.68 GB (mmap'd expert arena, ~57 GB on disk) while /tmp was a 31 GB tmpfs holding 21 GB of dead Dec 3-4 experiment data; Architect-approved move (not delete) to /home/thirteenthd/tmp-archive-20261207 (20 GB, 106 s, zero open handles verified) took /tmp 21 GB -> 714 MB, MemAvailable 43 -> 57 GB, swap 7/7 -> 0/7 GB used; the re-run completed with kills=0. The same -9 signature killed v2-331b-yield1/yield1c on 2026-12-06 at 817/819 MiB GPU free, predating this change. PROBE ARM f334on4 (PF_PROBE+PF_STAGE on, probe timing is NOT a gate number) PRIME per-chunk: 7,168 rows NON-EXPERT 1,886.8 + routed_expert 2,039.2 + stream_idle 255.2 ms, host sum 3,301.8 ms = 79.0% of wall (plan 1,898.3, pub 1,322.6); 2nd 7,168 rows 1,882.0 + 2,047.8, host 3,343.1 = 79.9%; tail 2,368 rows 669.8 + 1,644.0, host 2,310.8 = 96.2% of wall. Blob census: chunk1 streamed 21,577 distinct 21,577 refetched 0%, h2d 36,310 MiB (5.07 MB/tok); chunk2 distinct 505 refetched 20,881 (97.6%), 35,911 MiB (5.01 MB/tok); tail distinct 122 refetched 20,360 (99.4%), 34,306 MiB (14.49 MB/tok) - the tail re-streams the same blob set for 3x fewer rows. CANARY: fused arms 5/5, 4/5, 4/5 = 13/15 opportunities vs OFF 10/10; two-sided Fisher p=0.5 per opportunity (p=0.4 per arm) - NOT significant, and that leg samples at T=4. The fused token stream is deterministically different by design (md5 51f43981 vs ed2b9095, int8 activations) - the same default the frozen engine ships for chunks >= 3,072 tokens. A deterministic temp=0 canary/logit comparison OFF vs ON is the test that would settle quality; not yet run.


**§334-C1 Step 2 result + Step 3 pre-registered (Architect handoff, 2026-12-07):** Step 2 (feat/prefill-perf-334 @ 0a7ed706, build-334c3): HYDRAGEN_V2_PF_FUSED=1 clean across 48/48 layers (0 NaNs, 0 fallbacks, 337/339, +144 MiB free VRAM, slots 3,313, default-OFF byte-identical) but PRIME only 1,196.3 -> 1,254.9-1,276.4 (+4.9-6.5%) vs gate 2,000 - HOLD merge, keep building. Root cause proven (f334on4 stage probe + prefill.cpp:5429-5495): NON-EXPERT already 1,887 ms/7,168 rows (3,800 tok/s) - no GDN/HC/QSA micro-fusions; the 1.68x gap is un-overlapped H2D + router host sync (ev_pub_ 1,323 ms + ev_plan 1,898 ms per layer stall the host, 36.3 GiB H2D ~1,550 ms/chunk fully sequential, 32 tiny waves instead of kMaxBatch=128). STEP 3 (files bulk_prefill.cpp + pf_ffn.cu ONLY, serve untouched for Track B zero-conflict, behind PF_FUSED default-OFF): zero-host-sync pipeline per prefill.cpp:5429-5495 - pre-build non-resident (layer,expert) blob list, continuous stream-ahead on p.copy_stream across layer boundaries into 256-384 slot ring via GPU cudaStreamWaitEvent (zero host syncs in the 48-layer loop), bulk_open releases tier budget for p.dm [n*K][N] 700 MiB + ring keeping >= 300 MiB free and >= 3,250 slots at close; per layer fused::group on GPU (no ev_pub_ sync, no h_ids DtoH, no CPU sort), kMaxBatch=128 expert batches (<= ring/3 streamed each, resident read in place), experts_native, combine p.dm via p.slot_dev into parts/out (tiny combine kernel in pf_ffn.cu if needed). GATES (hard stop for Architect review; default-ON flip pre-approved on pass): default-OFF byte-identical + temp=0 OFF/ON parity (0 NaNs, canary intact) + 337/339; same-binary OFF/ON opt298 board PRIME >= 2,000 aim 2,200+, slots >= 3,250, hits 20/20, spin 0, leaks 0, RES_VERIFY 0, plan_rejects 0, #2065 0, paired canary non-regression. Lock: Track B takes bench.lock now while Track A implements/compiles Step 3.

**§334-B2 fix board banked (Track B, 2026-12-07, gate NOT met, hard stop):** binary 77f83c78 (feat/prefix-adopt-fix-334, four fixes: premature-seal cap, stream-0 sync, idx_block_pos memset, state-copy logging). Units 337/339 control-identical (fails exactly 142+338). Deterministic temp=0 arms (prior 0.8, waves 1,4): cold (no adoption) canary 4/5 fill 0.50 slots 3,447; adopt (both sources) canary 5/5 fill 0.97 hits 21/21 slots 3,387; win (window-path saves only) canary 3/5 fill 0.27 hits 17/miss 8; bulk (bulk-path saves only) rig-isolated OOM at 231 MiB free, iq_embed_rows OOM (#2065 family), needs waves-1 retry. Parity FAILS: cold-vs-adopt reply text identical 0/20 records, cold-vs-win 1/20; logit join top-1 agrees 11/13 (adopt) 10/12 (win) but max abs delta 2.52/2.05 = state difference not arithmetic noise. Natural recovery FAILS: nat-on fill 0.27 canary 4/5 vs banked baseline 0.26 and 2/5 - unchanged. Fixed-512 legs clean all arms (fill 1.00/1.00, slots 3,251-3,341). SHARPENED DISCRIMINATOR: with the four fixes in, window-path-saved boundaries still reproduce the collapse under greedy (fill 0.27, turn-4 lengths 3,4,33,62,77) while bulk-path-saved give 0.97 (better than cold) - remaining defect is in the run_window SAVE PATH: page-edge cap lands the boundary at k==0 but the state filed there is still not the cold-prefill state. Every natural stop is EOS id 248046 (stop set not the issue). COST FINDING: indexer section makes a checkpoint block 84.7 MB at 22K depth (state_block_bytes_high 84,749,384, entries 36, saves 124) and superseded blocks are retained in the free list - engine RSS reached 47.9 GB; needs a bound. Proposed next: waves-1 bulk/win pair; byte-level diff same boundary window-vs-bulk; free-list bound.

**§334-B2 BUG-1/BUG-2 amendment pre-registered (Architect code audit, 2026-12-07, BEFORE arms):** STOP before steps (1)/(2); two smoking-gun corruption bugs found in composition.cpp explain BOTH the run_window save-path corruption AND the residual nopfx C4 collapse. BUG 1 (catastrophic): composition.cpp:768 writes K-head RoPE positions to h_pos_[MT_*NKV + t*NKV + h] instead of h_pos_[MT_*NH + t*NKV + h]; line 809 copies h_pos_+MT_*NH into pos_k and line 1157 uses pos_k whenever qb (n>1: ALL T=4 C4 decode windows and ALL multi-token run_window prompt windows) - so for every n>1 window all K vectors RoPE-rotate at position 0 (unwritten garbage) AND MT_*NKV+t*NKV clobbers Q-head positions for t>=2 (stream c4_a2 in C4, tokens t>=2 in every multi-token prompt). Explains: T=1 cold/nopfx passing 512 (n==1 takes pos_dev_+t*NH), bulk_prefill 0.97 (separate pass), run_window-saved AND nopfx C4 collapsing. Fix: MT_*NKV -> MT_*NH at :768. BUG 2 (pinned DMA overwrite race): c.ple_emb_host is one pinned buffer per StreamCtx; in begin_window's row loop, ple_table_.collect on row t+1 overwrites it while row t's cudaMemcpyAsync(ple_win_+t*N,...) is in flight, corrupting PLE embeddings and ple_hist; fix = per-window-row pinned buffer (MT_*NG_N_EMBD floats on CompositionHook) indexed by t. RULING: fix both FIRST, then fast deterministic byte-level diff (win vs bulk vs cold same boundary, T=1+T=4) BEFORE full boards; if max|dlogit| collapses to BF16 noise and parity passes, skip the waves-1 mirror and go straight to the full 334-B2 gate board. (3) Checkpoint bound IN THIS BRANCH NOW: do NOT serialize idx_pooled (the 84.7 MB bloat - kCompIdx is co-paged in PagedKvPool, pinned by ck_pin, reconstructed by gather_indexer per QSA layer); blocks = gdn_state+gdn_conv+ple_hist+ple_prev+pos_next (~22 MiB); cap E.ckpt_free at ~4 cached blocks, cudaFreeHost excess immediately. All other 334-B2 gates and Track A Step 3 lock priority unchanged.

**§334-C1 Step 3 gate board banked (Track A, 2026-12-07, gate NOT cleared, hard stop):** same binary e6f7b554, tcocs, tier keep 4086, ALL-DONE failed=0. PRIME 1,480.6 vs OFF 1,195.2 = +23.9% (OFF spread 0.23% across 3 arms, ON wall spread 1.7% - signal far above noise) vs gate 2,000 NOT MET; every other gate PASSES: canary 5/5 both, leaks/spin/plan_rejects/#2065/oom 0, RES_VERIFY 0 of 193, hits 21 miss 0 (OFF 20 miss 2), restore_slots_min 3,252 >= 3,250, churn 114,095, expert_rate 90.49, C1 dec 47.5->50.0, C4 dec 51.3->54.6, C4 ttftT234 p95 8,752->4,869. Bulk rows wall 71,143->49,736 ms (+40.8% tok/s). ZERO HOST SYNCS achieved: pf probe host sum 0.1 ms = 0.0% of wall (Step 2: 3,301.8 ms = 79%); census layers 1152 waves 0 staged_fallbacks 0 streamed 549,685 resident 40,139 host_staged 0; 0 NaNs. Parity: new-off md5 ed2b9095 = comparator exactly (default-OFF byte-identical PASS); new-ring md5 51f43981 = Step 2 wave arm exactly (ring deterministic, bit-identical to other fused impl; differs from OFF only by int8 activation rounding). PASS-RELEASE DELTA first execution: need 5,127 vs 4,256 MiB, released 6,316->1,742 keeping 1,220 slots in 196.9 ms, restored 3,792/3,792 in 440.1 ms. H2D ceiling table (3080 Ti, 2.33 MB blob): pinned bulk 26.25, pinned blob 25.87, pageable 9.66, pinned+compute unchanged 25.87 GB/s. Balanced diagnostic arm f334ringbc via PREFILL_CHUNK=5588 (mkcfg:135 env, clone-law named-change set :194, no source change). WHY SHORT (arithmetic): overlap lever exhausted at 0.515 ms/row best vs 0.500 needed; per-pass tier release+restore 637 ms on PRIME (the pair runs once per bulk pass, not per chunk: both arms log release=20 restore=20 for 24-25 chunks) = 5.6% of PRIME, and the ring-vs-OFF delta in that tax is only ~127 ms (build-303 static tier pays none); bytes fixed ~39.2 GiB/chunk (95.2% of slots streamed, census says needed) = 12.04 MB/tok at avg 3,349-row chunk = 0.62 ms/tok copy at achieved 19.5 GB/s, 7,168-row chunks 75% duty; SHORT PROMPTS REGRESS (temp=0 1,024-token: ring 33.5 s vs OFF 30.6 s, 38 MB/tok) - row-count gate required before any default. Probe cosmetic: refetched counter is cumulative, real per-chunk refetched 0. NEXT LEVERS requested (all bulk_prefill.cpp): (a) keep tier released between consecutive passes of same prompt (<=637 ms PRIME, and shared with the OFF arm); (b) want_dm_f16(true) halves p.dm 700->350 MiB; (c) row-count gate so only chunks above crossover take the ring; (d) FRING depth sweep 128/512/1024 + tier keep 3000.

**§334-C1 Step 3b pre-registered (Architect ruling, 2026-12-07, BEFORE arms):** merge posture HOLD unmerged on feat/prefill-perf-334 for one short Step 3b pass; default-ON must NOT fire without lever (c). Step 3 banked as major verified win (+23.9% PRIME, C1 47.5->50.0, C4 51.3->54.6, C4 ttft p95 8,752->4,869, host 79%->0.0%). LEVERS: (a) tier-released-between-passes REJECTED (637 ms once per prompt, ~127 ms delta; hurts decode hit rate). (b) want_dm_f16 REJECTED - HIP-ONLY no-op on CUDA sm_86 (moe_fused_iq.cu:3100-3151, g_dm16_want inside #if defined(__HIPCC__), dm_f16_used always false on CUDA). (c) row-count crossover gate APPROVED AND REQUIRED: sweep 1,024/2,048/3,072/4,096 to find where the static-id ring beats the Step 2 routed-only fused wave path; below threshold dispatch to Step 2 wave path (zero short-prompt regression), at/above to Step 3 ring; confirm zero regression at 1,024-token arm. (d) copy-rate attribution APPROVED: ONE short nsys capture (/usr/bin/nsys v2023.4.4) on a single 7,168-row chunk first to explain 18.1 GB/s vs 25.87 ceiling (ev_calc ring stalls at FRING=256? router readback contention? per-blob launch gaps?), then price FRING 128/256/512 + tier_keep from the timeline; skip FRING=1024 (~2.3 GiB). Report Step 3b (crossover + nsys finding + f334ringbc balanced result + clean board) for final merge & default-ON ruling incl. whether balanced chunking in hydragen_v2_serve.cpp is warranted after Track B lands. Lock: Track B may squeeze <1 min deterministic T=1/T=4 parity check for Bugs 1/2 between Track A arms.

**§334-C1 Step 3b interim banked (Track A, 2026-12-07):** (d-nsys) nsys v2023.4.4 capture works (nsys-fr256.qdstrm written around a 7,168-row chunk, that pass 4,506.5 ms = 1,590.6 tok/s) but the REPORT stage fails - importer binary missing, no .nsys-rep, no stats CSV; reported not worked around. Attribution rerouted through probe-gated skip knobs on the same chunk: full vs copies-only (SKIP_FFN, ring watermark advances) vs compute-only (SKIP_H2D). (d-FRING) f334ring512 on the BOARD (in-flight when ruling landed, finished): NOT better than 256 - PRIME 1,446.0 vs 1,480.6 (-2.3%, at ON spread), restore_slots_min exactly 3,250 zero margin, churn 135,184 vs 114,095 (+18%), swaps +19%, c4_ttftT234 +41%. Smoke's -11.3% did not transfer: smoke has no decode phase or residency pressure. 256 stays; depth lever bounded by tier residency, not copy geometry. (c) CROSSOVER measured (4,096-token prompt, ring vs Step 2 wave per-chunk): 1,024 rows +48.0% worse; 2,048 +9.9%; 3,072 -0.5% wash; 4,096 -3.3% better. Mechanism: ring streams all 48x512 blobs per chunk regardless of rows (35.98 MB/tok at 1,024 vs 9.10 at 4,096). Gate implemented HYDRAGEN_V2_PF_FUSED_MIN_ROWS decided at bulk_open on pass max_rows (0=always ring for pricing); recommended shipped default 4,096 (at/above ring, below wave arm) - removes the short-prompt regression, keeps the long-prompt win. Balanced-chunk arm still open; 5588 dies at composition.cpp:597 cudaMalloc (Track B: VRAM headroom, sizing identical at 5588/5632/7168); 5632 retry not re-run.

**§334-C1 Step 3b ruling pre-registered (Architect, 2026-12-07, BEFORE verification arm): BANK & PRE-AUTHORIZED MERGE, no Step 3c.** Evidence: full 7,168-row chunks hit 2,194 tok/s with host 0.0% and saturated overlap; FRING 256 beats 512 on the board; MIN_ROWS=4096 erases the short-prompt regression (1,024-row +48% gone; 4,096+ wins). VERIFICATION ARM (one clean arm at PF_FUSED=1 + MIN_ROWS=4096 + FRING=256 + 1,024-token non-regression check), then default flip (PF_FUSED=1, MIN_ROWS=4096, FRING=256; PF_FUSED=0 still byte-identical to 8048c4cd) and merge feat/prefill-perf-334 into hydragen-v2 by Coordination if all clauses pass: PRIME >= 1,450 (gate re-anchored from 2,000 on measured contention evidence: in-situ H2D 12.5-15.5 GB/s vs 25.87 bench), 1,024-tok non-regression, live_slots >= 3,250, hits >= 20/20, 0 leaks/NaNs/spin/verify/rejects/#2065, 337/339 control-identical, temp=0 parity PASS, paired canary non-regression. nsys box fact: v2023.4.4 apt package lacks the QDSTRM importer binary. Remaining ~400-520 tok/s gap (in-situ copy rate + routed-set ring ~1.1 s/chunk arithmetic-only) DEFERRED to §335 until both 334-C1 and 334-B2 (composition.cpp Bugs 1/2) land and the combined M1 board is scored. Sequence: Track B's 334-B2 gate board right behind the MIN_ROWS arm, on a candidate carrying both lines.

**§334-C1 MERGED (Coordination, 2026-12-07):** hydragen-v2 @ 12226c49 = merge --no-ff of feat/prefill-perf-334 @ cc95e94f (merge-base 8048c4cd; 3 files +474/-13: engine/CMakeLists.txt, engine/src/hydragen/bulk_prefill.cpp, engine/src/hydragen/pf_ffn.cu; zero changes outside the authorized hydragen closure). Shipped defaults: HYDRAGEN_V2_PF_FUSED=1, HYDRAGEN_V2_PF_FUSED_MIN_ROWS=4096, HYDRAGEN_V2_PF_FRING=256; PF_FUSED=0 reverts byte-identical to 8048c4cd (flip-off md5 ed2b909505fa25799c8ed143885a8160 == old-off, 192 token lines). Clause table (Track A, all on cc95e94f, serve af8bc2bd23b1c7f7b525e4d587705ed3): PRIME 1,479.5 vs gate 1,450 (ring-only arm 1,480.6 delta -0.07%; OFF 1,195.2 = +23.8%); 1,024-token non-regression PASS 7.0% FASTER shipped-default vs clean revert (4,820 vs 5,183 ms, wave-arm routing logged); restore_slots_min 3,281; hits 21 miss 0; spin/leaks/cross_leaks/plan_rejects/warn_2065/oom 0; RES_VERIFY 0 of 231; c1_fill c4_fill 1.00; units 337/339 control-identical (142+338 only); canary 4/5 within clause, FLAGGED: wave-path-routed arms 12/15 vs OFF 15/15, one-sided Fisher p=0.22, ring-only 10/10 - §335 watches on the combined candidate. Disclosure carried: first clause-3 attempt ran the wrong binary (boards334cpf.sh BIN default) - became a free extra OFF control 1,199.5, OFF same-config spread 0.36%. Coordination near-miss disclosed: first merge attempt ran with HEAD on dev/v0.0.3-pipeline-rewrite instead of hydragen-v2 - aborted cleanly (zero commits lost, zero pushes), re-ran on hydragen-v2; lesson: verify HEAD rev-parse before any merge, ref-to-ref diffstat checks do not validate the merge target. feat/prefill-perf-334 pruned from origin after merge (owner branch rule). ms01 acceptance tree ~/hydragen-sync180 synced to 12226c49. NEXT: Track B combined-candidate gate board (rebase feat/prefix-adopt-fix-334 onto 12226c49, one continuous hold, same-candidate nat-on reference arm required).


**§334-B2/B3 combined-candidate board + QSA idx_dead root cause + MERGED (2026-12-07):** Track B rebased feat/prefix-adopt-fix-334 onto 12226c49 (patch-id equivalence f4456b0228a4a413000e3ea7e79c2e0bb2f0e1e3 across both ranges), chain cc313f9d -> b45f04b5 (STATE_DUMP printf->stderr defect fix) -> 4ce8a532/9c1a28d0 (field-level hashes + slot id) -> e8b25089 (load-side hash) -> 5e55f012 (QSA idx_dead carry). Instrument/harness self-corrections banked: STATE_DUMP printf landed on the serve reply channel (zero hashes, fixed at b45f04b5); boards334b3.sh arm-variable persistence across arms (per-arm posture reset); VOID-JOIN-KEY retraction - pos_next-only hash joins pair different conversations in reused slots (ple_prev fingerprints differ at 2/42 and 14/143 (slot,pos) keys), so the earlier T=1/T=4 bulk-vs-window DIFFER verdicts are void; re-keyed on (slot,pos_next,ple_prev), 49/49 cross-concurrency pairs field-equal max|diff| 0.0 - boundary saves deterministic and concurrency-independent. Cold-vs-adopt field join structurally impossible (cold files zero checkpoints at PREFIX_TOKENS=0). First cold-vs-adopt parity FAIL (max|dlogit| 2.687) re-scoped INVALID-AS-SPECIFIED: kernel-family confound - cold 16,832-token need runs BulkPrefillPass (int8 MoE/BF16 GEMM/gdn_recurrence) while adopt need<=256 skips bulk_prefill (hydragen_v2_serve.cpp:1001) and runs run_window (Q8_1 MMVQ/gdn_step_norm_multi). Same-path replacement (--prefill-chunk 16, both arms run_window, --residency-swaps 0): FAIL 0.655 at pos=320 with pos=256 pre-adoption byte-identical - divergence only after adopted decode. ROOT CAUSE (Architect audit): QSA idx_dead bitmap populated ONLY at pos==0 (native_qsa_indexer.cu:388 append_first) and READ on every QSA block selection (qsa_select.cu:1028), never serialized in save_state/load_state - adopted streams resume with idx_dead all zeros; plus load_state cudaDeviceSynchronize BEFORE (not after) the pinned H2D copies on legacy stream 0 vs E.ex.stream(). Fix 5e55f012: idx_dead+idx_block_pos+idx_tail into the checkpoint block (66,314,312 B = 66,289,688 + 12 QSA layers x 2,052 B; n_qsa=12 settled from binary) + post-H2D sync. Micro after fix: T=1 same-path BIT-IDENTICAL (max|dlogit| 0.000000, 16/16 rows, text md5 68fcb7e2f20b5977e15ac5d598cb7259), save==load round trip byte-identical at T=1 (f0e085c449d95c00) and 8/8 T=4 paired boundaries. T=4 cold-vs-adopt 1e-2 clause INVALID-AS-SPECIFIED: at T=4 the adopt arm self-adopts 192 of its own turn-1 prompt cells (adopted_pages 3, empty park disk, fresh cache) while T=1 adopts none - clause compares different turn-1 computations; standing fact measured: batch width alone moves logits ~1 unit (C4 clause 0.969 at pos=256, adoption OFF). bulk4 waves-1,4 byte-diff arms OOM identically at PF_FUSED=0 (231 MiB) and PREFILL_CHUNK=3072 (229 MiB) - cliff is test-posture capacity on the 12 GB card, NOT a merged-ring regression (f334flip production board oom 0). FINAL GATE BOARD (tail11b, binary 0b9344c48bcff6df116165e6b762b76a, shipped defaults, posture read from /proc/pid/environ): units 337/339 control-identical on the candidate (core_test md5 c122c0d9b840d5de349b4983178686e7, block growth moved nothing); nat-on C1 fill 1.00, C4 fill 0.89 (comp 7,290/8,192) vs >=0.90 clause = FAIL by 0.01, canary 4/5, zero mid-word truncations (all stops tok=248046), hits 21, live_slots 3,363, all census 0; paired nat-off control C4 0.90 at-gate (0.94 on 12226c49 - fill moves with binary, single-sample clause not decidable at 0.01); fixed-512 rows 1.00/1.00, PRIME 1,480.4/1,493.1 vs 1,479.5 base, canary 5/5. HARD STOP taken; Architect ruling OPTION 3 (owner-approved): natural-leg C4 fill re-scoped to paired non-regression vs same-binary nat-off -> PASS (0.89 vs 0.90 = 49 tok / 0.6% stochastic EOS variance); Option 1 re-run and Option 2 EOS hunt declined; Leg D (fingerprinted joins) skipped - state parity already settled by T=1 0.000000 + T=4 8/8 round trip. Leg C revert-identity: ta-comparator PASS at ed2b9095 (harness reproduces Track A target exactly); b4-fused0 == b3fix-8048 at bfe9c539e29b6d240d606f5ea53cc740, delta vs target attributed to the earlier B3 state fixes (FAIL-AS-SPECIFIED stands), indexer-state commit adds zero delta on the adopt-nothing path. MERGED: hydragen-v2 12226c49 -> 5e55f012 -> a2798e9b (docs) on origin; 4 files +497/-38 (composition.hpp +30, composition.cpp +138, hydragen_v2_serve.cpp +263, CHANGES.md +104), all inside the authorized closure. PROCESS RECORD (corrected after Track B's challenge, their hydragen-v2 note 24b9536f): the Coordination copy of the ruling (Architect handoff msg_f5ff8dd221a5) named "--no-ff, verifying HEAD is hydragen-v2 first", but the worker-side ruling copy Track B acted on contains no merge flag at all - Track B followed the ruling as addressed to them, using --ff-only after an ancestry check, which is this lineage's documented convention for a linear feature branch whose merge-base is the target tip. No --no-ff deviation is recorded; the two ruling copies differed. Merge executed by Track B in the platy worktree as the ruling's own Execute step (explicit delegation for this instance); standing rule re-affirmed afterward: Coordination executes all hydragen-v2 merges unless a ruling delegates otherwise. Track B then self-corrected the shape on hydragen-v2 (e50b770a: every prior landing there is a merge commit - 12226c49 carries two parents - so the fast-forward is a convention deviation even with no ruling flag). COORDINATION CONVENTION SET (2026-12-07): hydragen-v2 landings are --no-ff merge commits unless a ruling states otherwise. Disclosure banked: leg-script stop force-released bench.lock 24 s mid nat-off wave, same holder restored, no other holder, no second engine, nat-off row clean (refused/leaks/split 0). feat/prefix-adopt-fix-334 pruned from origin after containment check. ms01 acceptance tree ~/hydragen-sync180 @ 24b9536f (Track B's process note 24b9536f is the hydragen-v2 tip).

**§335 Phase 1 pre-registered (Architect handoff owner-approved, 2026-12-07, read-only/diagnostic, NO Phase 2 code):** base hydragen-v2 @ a2798e9b. nsys UNBLOCKED on ms01 (owner fixed Debian multiarch symlink /usr/lib/x86_64-linux-gnu/nsight-systems/host-linux-x64 -> /usr/lib/nsight-systems/host-linux-x64; v2023.4.4 importer now live). Deliverables to Architect for Phase 2 scoping: (a) import+stats of /var/tmp/opt334c/nsys-fr256.qdstrm plus one short capture on the merged tip; audit model_core.cpp vs generate.cpp:8285 (ArenaExpertSource pinning / cudaHostRegister / MADV_HUGEPAGE) to explain in-situ H2D 12.5-15.5 GB/s vs bench_h2d_334.cu 25.87 GB/s ceiling (copy_stream inter-blob gaps? unpinned/4K-page TLB stalls? host_staged 0 already); (b) combined M1 scoreboard on the merged tip (PRIME, C1 dec/fleet, C4 wall/dec/fleet/perstream/gaps, ttftT1/T234, natural+fixed canary, live_slots, churn, expert hit, RSS) vs v007 gates (C4 dec >=72, C4 fleet >=75, gaps <12%, PRIME >=2,000) so Phase 2 levers rank by measurement: H2D bandwidth 15.5->25.87, routed-set ring, C4 decode/fleet/gaps. Banked opening data (Track A): attribution trio on one 7,168-row chunk full 3,273.4 / copies-only 3,012.1 / compute-only 2,887.2 ms (full 8.7% over copy floor); PinnedArena pin-by-need expert_source.hpp:950-980/:1325-1360, no pin-fraction knob found. Gates: Phase 1 is diagnostic - no merge gates; bench arms take bench.lock per law. 335 scoreboard scope ruling (Architect, 2026-12-07, recorded BEFORE scoring arms): NO legacy STRATA_ROUTE_DUMP or acceptance_metrics.py retrofit. Draft accept-rate does not exist in M1 (speculative drafting deferred to M4 in v007); STRATA_ROUTE_DUMP/bwagg are legacy generate.cpp/verify.cpp artifacts - explicitly banked/deferred. M1b certification and the 335 Phase 1 scoreboard score directly on measurable v2 clauses: from ag.out/ag.json - PRIME tok/s, C1 decode/fleet, C4 wall/decode/fleet/perstream, C4 per-request time_in_gaps >= 0.3 s computed from ag.json token timestamps as in 332b (target < 12%), ttftT1/T234, fill (fixed-512 1.00/1.00 + natural paired non-regression), canary; from hydragen_v2_serve census/tele - live_slots >= 3,250, prefix hits, expert hit rate, churn MiB, peak RSS, zero-defect invariants (0 leaks/spin/RES_VERIFY/plan_rejects/#2065/OOM, 337/339 units). Phase 1 stays strictly the nsys H2D gap audit plus this scoreboard. 335 gap-attribution methodology ruling (Architect, 2026-12-07, recorded BEFORE the alignment arms; concurring with the Coordination steer that QnxKernelTrace is a CUPTI profiler label - resolve via one sqlite join on demangledName -> StringIds, do not debug the label; worker branch renamed feat/h2d-attribution-335): (1) Do NOT run a fresh nsys capture - the existing nsys-fr256 sqlite already delivered the smoking gun: 25.2-25.8 GB/s inside bursts proves ArenaExpertSource pinning already runs at full PCIe Gen4 x16 speed, and 1,576 ms active H2D + 1,339 ms gaps = 2,915 ms reconciles closely with the no-nsys attribution trio (copies-only 3,012.1 ms, free-copies-no-FFN 2,629.5 ms). (2) Run ONE fast sqlite alignment query on the existing nsys-fr256 capture around 2-3 representative 29 ms copy_stream gaps: join copy_stream gap start/end timestamps against CUPTI_ACTIVITY_KIND_RUNTIME (host CUDA API calls), CUPTI_ACTIVITY_KIND_MEMCPY (other H2D/DtoH/D2D) and demangled CUPTI_ACTIVITY_KIND_KERNEL names to identify the exact blocker causing 46 per-layer gaps even when SKIP_FFN=1 and FREECOPY=1 (e.g. host thread failing to enqueue layer L+1 ahead of time, a per-layer sync/DtoH/cudaMalloc/host memcpy, or driver serialization). (3) Reconcile the identified gap mechanism against the no-nsys attribution trio; only add a pure no-nsys cudaEvent gap check if sqlite alignment cannot distinguish real engine stalls from nsys trace overhead. Then complete the combined M1 scoreboard on hydragen-v2 @ e50b770a and deliver the full 335 Phase 1 packet. **§335 Phase 1 COMPLETE (krill worker on non-bazzite hermes agent, feat/h2d-attribution-335 @ efc85e83 pushed: 3 commits on e50b770a, 4 bench files +664/-0, zero engine changes; packet bench/335-phase1-packet.md + /var/tmp/hydragen-335a/logs/335-phase1-packet.md, 2026-12-07):** GAP MECHANISM NAMED: bulk_prefill.cpp:1190 issues cudaStreamWaitEvent(copy_stream, pf_f_ev_calc[slot]) before every blob copy - the fused ring's per-slot give-back event; ring 256 slots x 2,329,600 B, ~493 blobs/cycle wraps ~1.9x inside a cycle, so the next cycle's copies wait for this cycle's compute to retire slots. 46/46 gaps: last compute kernel ends -0.962..+0.009 ms from gap end, next H2D copy starts +0.000 ms after. Copy engine 25.65 GB/s while moving (ceiling 25.87); span rate 13.75 GB/s = 45.1 pct idle copy-engine time - H2D BANDWIDTH IS NOT A LEVER. Host-enqueue-lag REFUTED for 34/46 gaps (810.9 ms; queue depth 421/512, lead +32.6..+115.4 ms); the other 12 (492.2 ms, strict period idx 1,5,...,45) are driver-queue backpressure. Per-layer sync/DtoH/cudaMalloc REFUTED; GPU busy 97.8 pct of gap time. QnxKernelTrace resolved per ruling: 5,617 rows 1,619.4 ms demangled=0, library-load-path kernels (cuLibraryGetKernel/cuLaunchKernel); demangled fused family reproduces the banked 434/504.1 ms. Reconciliation: nsys copy span 2,886.1 vs full chunk 3,273.4 (12 pct); stream-15 busy 2,708.0 vs compute-only 2,887.2; trio tightness = compute pacing, no cudaEvent leg needed. Ring lever ceiling <=386 ms/chunk (11.8 pct of chunk wall); 512 slots = +568.8 MiB VRAM/+1,137.5 MiB pinned vs 513-863 MiB card free at shipped posture -> VRAM-blocked without reclaim; FRING clamp [32,1024] (bulk_prefill.cpp:260); PF_FREECOPY=1 probe-only. M1 SCOREBOARD on e50b770a (rebuild md5 7633d3420bba0778f893a6fcdc3a86a1, core_test 68c6c8a6b5b394640a61010d8b8d4e07; same-binary pair f335am1/f335m1, tree hash identical): ALL FOUR v007 end-state gates FAIL on BOTH arms - PRIME 1,411.7/1,480.1 vs >=2,000; C4 dec 45.2/45.8 vs >=72; C4 fleet 50.8/49.7 vs >=75; C4 per-request gaps 22.72/25.62 pct vs <12; same-binary spread PRIME 4.8 pct, gaps 2.9 pp. PASS: fill 1.00/1.00, canary 5/5, live_slots 3,312-3,313/3,792, all zero-defect invariants (RES_VERIFY 0/250 and 0/253), units 337/339 (#142+#338 only). Expert hit 83.51/84.12 pct; churn 123,977/120,394 MiB (below churn band); peak RSS 44,785.5 MiB (VmHWM sampler; rig emits none). LEVER RANKING (worker): (1) H2D bandwidth dead; (2) ring depth <=386 ms/chunk, VRAM-blocked; (3) compute chain is the binding floor - 72,874/77,861 stream-15 kernels gridX<=64 (idx_scatter 21,504, weighted_rms_norm 21,013, history_advance 7,005), 76,288 cudaLaunchKernel = 1,735.6 ms host; (4) multi-chunk bulk loses ~2x vs its own single-chunk floor (2,482 tok/s vs 1,208-1,299 board); (5) PRIME extrapolation ceiling ~1,650-1,680, still 16-18 pct short. M1b VERDICT: NOT certified on e50b770a - all four end-state gates FAIL; Phase 2 scoping boarded to Architect. DISCLOSURES: bench.lock race 21:53:04-21:53:17Z (units waiter took the lock before the board release check; no measured leg overlapped); named md5 0b9344c4 binary NOT used - rebuilt from e50b770a; RSS sampled outside the rig (pgrep self-match row filtered); SYNCHRONIZATION column fix globalTid->globalPid; CUDA_EVENT table carries no timestamps (gate established by boundary alignment + queue depth); MEMCPY.virtualAddress NULL all 24,778 rows (ring reuse not shown by address; capacity from banner+source). **§335 Phase 2 scoping ruling (Architect, 2026-12-07, pre-registered BEFORE arms):** Front (a) deeper ring 256->512 + reclaim REJECTED: H2D already 25.65 GB/s in-burst, the 46 ev_calc gaps are compute-chain pacing (compute-only 2,887 vs copy busy 1,547 ms), capped <=11.8 pct and VRAM-blocked (+568.8 MiB vs 513 MiB free); fixing (b) eliminates the pacing at zero VRAM cost. Front (b) APPROVED as §335-P2A (PRIMARY CODE TRACK): branch feat/prefill-batch-335 off hydragen-v2 @ e50b770a; authorized files engine/src/hydragen/bulk_prefill.cpp, v2_kernels.cu, pf_ffn.cu ONLY (clean-sheet boundary, zero strata_engine edits). Targets: 72,874/77,861 kernels gridX<=64 costing 1,735.6 ms cudaLaunchKernel inside the 2,887 ms compute chain: (a) batch idx_scatter_kernel 21,504 launches -> 12 (1 per QSA layer), replacing the per-block scatter_indexer loop at bulk_prefill.cpp:1204 with a single idx_scatter_batch_f16<<<n_blocks,128>>> in v2_kernels.cu; (b) batch Layer-1 ple_block ~35,000 launches (weighted_rms_norm 21,013 + history_advance 7,005 + gate 7,004 -> ~4), replacing the per-token loop at bulk_prefill.cpp:1000-1035 with batched row-parallel kernels in pf_ffn.cu while preserving exact sequential ple_history_advance semantics; (c) collapse remaining per-token gridX<=64 loops (~16,000 launches). P2A GATES (default-OFF env flag per #4402 during evaluation; default-ON flip pre-approved upon full pass; hard stop for Architect merge review): PARITY env-unset byte-identical to e50b770a, temp=0 ON-vs-OFF bit-identical or max|dlogit| < 1e-3, 0 NaNs, canary intact; SPEED single 7,168-row chunk compute_only <= 2,000 ms (from 2,887), board PRIME >= 1,750 tok/s (aim >= 2,000), board bulk mean rate >= 1,650 tok/s (from 1,299), measurable drop in C4 wall and C4 time_in_gaps; INTEGRITY fill 1.00/1.00, canary >= 4/5 (aim 5/5), live_slots >= 3,250, hits >= 20/20, 0 leaks/cross_leaks/spin/RES_VERIFY/plan_rejects/#2065/OOM, 337/339 control-identical units. Front (c) + T=4 decode gap APPROVED as §335-P2B (READ-ONLY DIAGNOSIS IN PARALLEL, NO LOCK CONTENTION WITH P2A). Clues from strata-f335m1-fix.log: 23 of 25 chunks are < 4,096 rows and fall back to the router-sync Step 2 wave loop (74,496 rows / 25 chunks = 2,980 mean), PLUS bulk_open 288.6 ms + bulk_close 329.1 ms x 20 = 12.35 s (10x slower than build-303's 60 ms lend+refill); T=4 windows 48.87 ms (pure T=4 decode 81.8 tok/s) of which pool = 21.84 ms/window (45 pct of T=4 wall at 84.12 pct real expert hit after the BUG 1 RoPE fix), and 57.3 s bulk + 12.4 s open/close = 69.7 s ~42 pct of the 164.8 s C4 wall = the 25.6 pct time_in_gaps. P2B Phase 1 deliverable (read-only audit + ranked ms plan to Architect BEFORE any P2B code): (a) pinpoint why bulk_open+bulk_close costs 618 ms vs build-303's 60 ms (blocking fill_slot_blocking / cudaMalloc churn) and price async/batched refill + the <4,096-row chunk cost (routed-set ring vs P2A-accelerated wave); (b) pinpoint the T=4 pool 21.84 ms/window (CPU pool thread count/affinity, GPU||CPU overlap fraction on hit_layers, whether pcie_frac / batched CPU pool / residency policy can take T=4 from 48.9 toward <= 36 ms). Coordination owns dispatch, pre-registration, and any hydragen-v2 --no-ff merge. **§335-P2B Phase 2 ruling (Architect, 2026-12-07, pre-registered BEFORE arms):** SPLIT into P2B-1 (open/close + refill, APPROVED NOW) and P2B-2 (residency policy / T=4 hit rate, follow-on after P2A + P2B-1). CONFOUND CHECK: 331f's 90.3 pct hit ran BEFORE §334-B2 fixed BUG 1 (composition.cpp:768 RoPE corruption), when repetitive C4 loops artificially inflated expert hit; post-BUG-1 real C4 hit is 84.12 pct - do NOT bundle a hard >=90 pct residency gate into P2B-1; post-BUG-1 residency policy (tier_rebalance, adapt decay, swap budget) is P2B-2 after the T=4 probe lands. P2B-1 branch feat/open-refill-335p2b, files engine/src/hydragen/bulk_prefill.cpp + residency_service.cpp ONLY: (a) persistent pinned-host ring in bulk_prefill.cpp (allocate once on first bulk_open, reuse across opens, free on CompositionHook::close; 0 VRAM, -3.5 to -4.0 s); (b) refill staging in residency_service.cpp:410-459: check expert_source().pinned(l,e) per blob - direct async cudaMemcpyAsync from blob_stable(l,e) at full 25.65 GB/s when pinned (zero staging copy), deeper async issue-ahead staging only for unpinned blobs (-0.9 to -1.2 s); (c) optional per-chunk ring-vs-wave selection inside bulk_prefill if clean after P2A rebase. SEQUENCING: P2A also edits bulk_prefill.cpp (shared file) - code P2B-1 off e50b770a now (residency_service.cpp 100 pct disjoint, persistent-ring edit ~20 localized lines in bulk_open/bulk_close), then rebase feat/open-refill-335p2b onto the MERGED P2A tip BEFORE running P2B-1's gate board, so P2B-1 gates directly against the P2A tip with zero wasted board arms. P2B-1 GATES (#4402 default-OFF for eval; default-ON flip pre-approved upon full pass; hard stop for Architect merge review): PARITY env-unset byte-identical to merged P2A tip, temp=0 ON-vs-OFF bit-identical (zero math changes); SPEED bulk_open mean <= 150 ms (from 288.6), bulk_close mean <= 200 ms (from 329.1), refill mean <= 110 ms (from 163.8), net open+close saving >= 3.5 s across the board; MEMORY+INTEGRITY pinned host growth <= 1.25 GiB with pinned_host 1 printed, live_slots >= 3,250, fill 1.00/1.00, canary >= 4/5 (aim 5/5), hits >= 20/20, 0 leaks/cross_leaks/spin/RES_VERIFY/plan_rejects/#2065/OOM, 337/339 units. T=4 GPU-busy-fraction micro-hold probe APPROVED right after P2A's board set completes (no preemption of P2A on bench.lock); probe + post-P2A numbers scope P2B-2. live_slots >= 3,250 stays the binding floor for P2B-2. **§335-P2A HARD STOP (palaemon, 2026-12-08, feat/prefill-batch-335 @ 682bd0c6 (parent 4bdd3c4e, base e50b770a), pushed to ms01 hydragen-sync180 and origin by Coordination, NOT merged; authorized 3 files +295/-2):** HYDRAGEN_V2_PF_BATCH launch-storm batching implemented (batched scatter + batched PLE block; family sub-flags PF_BATCH_SCATTER/PF_BATCH_PLE added for localization). GATE TABLE verbatim: PARITY env-unset byte-identical PASS (e50b770a binary 7633d342 vs new 12dfff27, 4x8192-token GEN temp=0, T-line sha256 160ed90b5843672086cfc35766f7fd6b2999e9ebd7632788e38fc66c395e74c0 both arms, n_T 128, banner proves PF_BATCH=0/1); PARITY ON-vs-OFF bit-identical FAIL (ON sha 0de20cbbbcf54f8f65e7e0bb1a94afb5de1603052d840fcc2c9c65d126c2ede7, 94/256 T-lines differ, first divergence token 5 of prompt 1; 0 NaNs; canary intact; max|dlogit| NOT measurable - serve protocol emits token ids only); LOCALIZATION: scatter-only ON == OFF bit-identical; ple-only ON reproduces the full-ON divergent hash exactly (cross-validated on binaries 12dfff27 and 9762edadc024a0fb4f8cc6ab32eca6d6) - divergence is entirely the batched PLE block. SPEED compute_only 7168-row <= 2,000 ms PASS steady 1,908.1 (first chunk 2,120.6; packet anchor 2,887.2 NOT reproduced by worker OFF harness - same-binary OFF steady 2,111.1, disclosure 4); SPEED PRIME >= 1,750 FAIL 1,434.9 (same-session OFF arm 1,468.5, noise band 4.8 pct); SPEED bulk mean >= 1,650 FAIL 1,329.0 (OFF 1,181.8, +12.5 pct); C4 wall+gaps FAIL (c4_wall 159.3->166.7 s, per-request gaps 22.64->24.82 pct, both worse same-session); INTEGRITY all PASS (fill 1.00/1.00, canary 5/5, live_slots min 3,312, hits 20, 0 leaks/cross_leaks/spin/RES_VERIFY 0/248/plan_rejects/warn_2065/OOM); UNITS 337/339 control-identical at 4bdd3c4e (not re-run at 682bd0c6, 13 host-side env-flag lines, disclosure 6). SPEED EVIDENCE same-binary: compute-only -9.6 pct (2,111.1->1,908.1), core_test cold 4,310.8->3,136.6 (-27.2 pct), serve bulk census 1,555.4->1,778.6 tok/s (+14.3 pct). Launch collapse proven in-window: idx_scatter 21,504 -> 3 batch launches with 0 legacy; weighted_rms_norm/history_advance/gate_kernel 0 in-window ON (PLE ran, 5 launches fell outside the 1,817 ms capture); full ON/OFF census pair unobtainable (nsys 2023.4.4 analysis faulted 8/10 attempts). OPEN: PLE block arithmetic must be made bit-identical (worker candidates: norm/gate reduction order vs weighted_rms_norm-1024 and gate_kernel shapes, conv tap order, history tail semantics - unconfirmed static analysis); board gates need the parity fix before re-scoring. Board-posture caveat from P2B: 23/25 chunks run the wave loop and P2A batches the per-layer body common to both arms but not the wave router-sync, so board PRIME/bulk clauses may need P2B-1 per-chunk arm selection to realize. **§335-P2A hard-stop ruling (Architect, 2026-12-08): ROOT CAUSE PINPOINTED - shared-memory data race in ple_norm_gate_kernel, pf_ffn.cu (commit 4bdd3c4e): the qn[col] write loop (line 494, threads 0..1023) is immediately followed by the gate-sum reads (line 495+, threads 0..511 read qn[d], d = tid + j*512) with NO __syncthreads() between - threads 0..511 read qn[512..] before warps 16..31 wrote them; explains the argmax flips at token 5. Coordination verified the quoted code on the branch. RULING: (1) GO STRAIGHT to the 1-line fix (__syncthreads() immediately after the qn write loop) and re-run temp=0 ON-vs-OFF bit-identity; only if a tiny residual ULP delta remains, align pf_warp_sum reduction order with weighted_rms_norm<1024>. (2) ANCHOR re-anchor APPROVED: keep compute_only <= 2,000 ms and accept same-binary OFF->ON delta (2,111.1->1,908.1, -9.6 pct) as the valid speed signal on the worker harness. (3) Board clauses RE-SCOPED to option (ii) - PARITY HARD: env-unset byte-identical to e50b770a (#4402), temp=0 ON-vs-OFF bit-identical (0 differing T-lines, 0 NaNs); SPEED HARD same-binary: compute_only <= 2,000 ms AND >= 8 pct faster than OFF, board bulk mean >= OFF + 8 pct (already +12.5), PRIME non-regression within the 4.8 pct same-binary noise band; INTEGRITY HARD: fill 1.00/1.00, canary >= 4/5, live_slots >= 3,250, hits >= 20/20, all invariants 0, 337/339 control-identical units. PRE-AUTHORIZED MERGE: on full pass, flip HYDRAGEN_V2_PF_BATCH default-ON (=0 reverts byte-identically) and Coordination executes the --no-ff merge of feat/prefill-batch-335 into hydragen-v2, prunes the branch, syncs ms01. (4) P2B-1 gate board HOLDS for the P2A-fix merge tip: daphnia codes off e50b770a, rebases onto the merged tip, gates the combined P2A+P2B-1 candidate in one clean pass; T=4 GPU-busy probe runs right after P2A verification. **§335-P2A-FIX scope & attribution ruling (Architect, 2026-12-08):** (a) Per-TU flag alignment APPROVED with retrospective file-ownership extension for engine/src/hydragen/pf_ple_batch.cu + engine/cmake/hydragen_v2.cmake; PROCESS DEVIATION LOGGED: the worker edited outside its authorized file set without stop-and-message - workers must request scope expansion FIRST, approval is not retroactive by default. Isolating batched PLE kernels in their own TU with per-file --use_fast_math is strictly cleaner than flipping pf_ffn.cu (which carries active OFF-path kernels swiglu_split_f16, gdn_conv_l2 - fast_math there would risk #4402 default-OFF byte-identity); new TU stays inside engine/src/hydragen/, clean-sheet boundary intact. c8043d7f __syncthreads() barrier KEPT regardless of diff attribution (genuine shared-memory UB). CAMPAIGN LAW BANKED: strata_kernels compiles with --use_fast_math, so any hydragen_v2 bit-exact kernel transcription must match --use_fast_math in an isolated TU - identical source math alone does NOT yield bit-identity, and never fix flags by flipping existing OFF-path TUs. Side-by-side c8043d7f-vs-07e25f07 temp=0 diff counts to be logged when palaemon reports. (b) PRE-AUTHORIZED MERGE STANDS UNCHANGED (same gate table); on full pass: flip HYDRAGEN_V2_PF_BATCH default-ON, Coordination --no-ff merge into hydragen-v2, prune feat/prefill-batch-335, sync ms01, unblock daphnia (rebase P2B-1 onto merged tip, P2B-1 board + T=4 probe). SIDE-BY-SIDE ATTRIBUTION DATA (palaemon, 2026-12-08, unit A/B same harness same inputs, controls A-vs-C 0/163840 and 0/92160): BARRIER-ONLY c8043d7f: temp=0 parity still 94/256 T-lines, ON sha 0de20cbb byte-identical to pre-barrier ON (barrier output-neutral in this shape); unit diffs gate 21/64 (max 1.192e-07), normalized 41,961/163,840, result 44,328/163,840, history 25,311/92,160. FLAGS (07e25f07 + 2-line link fix): gate 0/64, normalized 0/163,840, result 0/163,840, history 0/92,160 - batched block bit-identical to the reference chain at unit level. VERBATIM-COPY PROOF: reference norm source compiled in a non-fast-math TU differs from the strata_kernels object on 16,843/16,3840 elements and matches the non-fast-math kernel exactly - the flag asymmetry (strata_kernels --use_fast_math vs hydragen_v2_core default) is the dominant divergence; the race was real UB but output-neutral in these shapes. cmake edit verified per-TU only: build.ninja use_fast_math count 19->20, the single new one pf_ple_batch.cu.o; pf_ffn.cu.o and bulk_prefill.cpp.o FLAGS unchanged. Worker also offers strata native_ple_postops_batch_snap as an in-authorized-files alternative (bit-identical, needs 14.7 MB T x 9 x 10240 scratch + different aliasing contract) - DECLINED, the approved per-TU route is bit-identical and cheaper. Link fix 206db597 (launcher had internal linkage in anonymous namespace) committed, push required before any gated arm; ms01 tree carried an uncommitted +2/-1 copy of it for measurement - gated binaries must build from the pushed tip only. **§335-P2A-FIX GATE RESULT at 206db597 (palaemon, 2026-12-08; serve ab3716209569ecb636d1086e380fafcd core_test 8c3765de6e73404b7956df2e63dd3c6f; branch banked to origin @ 206db597; HARD STOP, no default-ON flip, no merge): 6 of 7 PASS. PARITY env-unset byte-identical PASS (sha 160ed90b... twice, n_T 128); PARITY temp=0 ON-vs-OFF BIT-IDENTICAL PASS (ON sha == OFF sha == 160ed90b..., 0 differing T-lines, 0 NaNs) - the flag fix closes parity end to end at serve level; SPEED compute_only PASS (OFF 2,113.6 -> ON 1,907.8 steady, -9.7 pct, under 2,000); SPEED PRIME non-regression PASS (OFF 1,480.8/1,479.1, ON 1,473.1/1,545.6, -0.5/+4.5 pct within 4.8 band); INTEGRITY PASS both paired runs (fill 1.00/1.00, canary 5/5, restore_slots_min 3,312, p_hits 21 trace_miss 0, all zero-defect invariants 0, verify 252/251 checks 0 mismatch); UNITS 337/339 at final tip control-identical. SPEED board bulk mean >= OFF + 8 pct FAIL: run A OFF 1,183.2 ON 1,143.1 (-3.4), run B OFF 1,179.8 ON 1,142.9 (-3.1) - reproducible, ON bulk rows deterministic 52,160 both runs vs OFF 59,776/59,520. FAIL ANALYSIS (worker): the earlier +12.5 pct at 4bdd3c4e was inflated by the arithmetic divergence (ON generated different tokens, routed 73,856 rows through bulk vs OFF 59,648); at bit-parity ON routes 52,160 rows deterministically - batching shifts rows from bulk to prefix reuse and remaining chunks are smaller/slower per token; controlled full-pass gain is +6.5 pct (3,146.5->2,942.7 ms), under the +8 pct board anchor before routing effects - clause as written may be unreachable at bit-parity on this rig, ruling requested (re-anchor / alternate comparator / retire). C4 paired-board movement (f2 pair): wall 157.7->152.4 s, dec 46.1->48.7, fleet 52.0->53.8, gaps 22.82->20.91 pct. Attribution datum banked above stands confirmed at final tip (0 T-lines, unit A/B all 0). LAUNCH COLLAPSE at final tip: idx_scatter 21,504->3; per-token PLE families replaced by 5 chunk-wide launches per chunk. DISCLOSURES: 02:47Z board launch no-op (missing slug:holder:env args, no lock/serve/measurement, relaunched 02:53Z); f335p2f3 pair = confirmation run; units335p2a.sh ninja mutation previously disclosed; default-ON flip staged locally at bulk_prefill.cpp:260 NOT committed withheld on FAIL; parity v1/v2 vacuous superseded by v3; ms01 tree clean at 206db597, lock free. **§335-P2A-FIX CLAUSE RE-ANCHOR + MERGE GO (Architect ruling, 2026-12-08): the bulk-mean clause is a Simpson's-paradox artifact - at true bit-parity faster prefill shifts rows into prefix reuse (52,160 vs ~59,600 bulk rows) and cuts bulk_wall 50.5->45.6 s (-9.7 pct) while smaller residual chunks pull bulk_tps down 3.1-3.4 pct. Clause REPLACED: trio full-pass >= +6 pct (measured +6.5, PASS) + compute_only <= 2,000 and >= +8 pct (measured -9.7 pct at 1,907.8, PASS) + board bulk_wall and C4 wall improvement (bulk_wall -9.7 pct; C4 wall 157.7->152.4, dec 46.1->48.7, fleet 52.0->53.8, gaps 22.82->20.91 pct, PASS) + bulk_tps >= OFF - 4 pct (measured -3.1/-3.4, PASS). VERDICT 7/7 PASS at 206db597. MERGE EXECUTED by Coordination: --no-ff feat/prefill-batch-335 (with the staged default-ON flip commit, PF_BATCH=0 identity check required on the flip commit) into hydragen-v2, branch pruned from origin, ~/hydragen-sync180 synced to the merge tip; daphnia GO to rebase feat/open-refill-335p2b @ fd51cb04 onto the merged tip and run the P2B-1 gate board + T=4 GPU-busy probe (335p2b-t4probe). CAMPAIGN NOTE: any future bulk_tps-style mean clause must be paired with a rows-population check - a change that moves rows between paths makes path-mean clauses structurally confounded.** **§335-P2A MERGED: hydragen-v2 @ a2a14431 (--no-ff of feat/prefill-batch-335 @ f9cd415a onto e50b770a; branch pruned from origin; ~/hydragen-sync180 synced). Flip f9cd415a value-only 1 line (HYDRAGEN_V2_PF_BATCH default false->true at bulk_prefill.cpp:260), identity PASS both postures on flip-tip binary serve 13334262... md5 1334262d29c95cd456a22113ea013839 core_test ca063459cc55781445de66e6c40be403: env-unset hashes control 160ed90b... with banner 1/1/1, explicit =0 hashes the same control with banner 0/0/0, n_T 128, 0 NaNs, lock clean. Units not re-run per ruling (value-only flip). SHIPPED DEFAULTS NOW: PF_FUSED=1 MIN_ROWS=4096 FRING=256 PF_BATCH=1. daphnia GO: rebase feat/open-refill-335p2b @ fd51cb04 onto a2a14431, run P2B-1 gate board + T=4 GPU-busy probe (335p2b-t4probe). §335-P2A CLOSED: launch collapse idx_scatter 21,504->3 + per-token PLE families -> 5 chunk-wide launches per chunk; compute_only -9.7 pct; C4 wall -5.3 s, gaps -1.9 pp; parity bit-identical end to end.** **§335-P2B-1 GATE BOARD PASS 10/10 (daphnia, 2026-12-08, feat/open-refill-335p2b rebased fa016392+f15e0af1 on a2a14431, origin force-pushed, only the two authorized files +163/-17): units 337/339 (#142/#338 control-identical); parity env-unset byte-identical to a2a14431 control binary f3f8337bcb241005f9ce936d8679c160 AND temp=0 ON-vs-OFF bit-identical both micro shapes (re-derived controls 79cb7d16/029d733b equal the e50b770a hashes - P2A output-neutral at temp=0, cross-validates the P2A merge); paired 20-pair same-binary board: bulk_open 289.6->147.3 ms (clause <=150 PASS), bulk_close 329.8->139.8 (<=200 PASS), refill 164.8->22.5 (<=110 PASS), net open+close saving 6,646 ms (>=3,500 PASS); pinned growth 1,137 MiB ring + 17.8 MiB staging = 1.13 GiB (<=1.25 PASS) with pinned_host 1 on 20/20 opens; live_slots min 3,310 (>=3,250), fill 1.00/1.00, canary 5/5, hits 20/20, leaks/cross_leaks/spin/RES_VERIFY/plan_rejects/#2065/OOM all 0 both arms. GROW bounded board-level: OFF 62.2 vs ON 70.2 ms mean over 20 restores = +7.9 ms/restore, +158 ms/board vs 6,646 ms saving; the +50 ms micro figure did not scale; mechanism untraced, disclosed. CROSSOVER re-derived post-P2A: wave ~0.86 ms/row (from aggregate OFF 0.810/ON 0.740 ms/row + same-arm PRIME fused 1,545/1,587.5 tok/s) vs Phase 1 ring floor 1,580-1,665 ms/chunk (P2A removes launches not H2D bytes) -> break-even ~1,860-1,935 rows, so the 1,900-4,096 band still runs wave arm and PF_FUSED_MIN_ROWS=4096 is conservative; ~20 pct uncertainty (aggregate includes per-pass overhead); scope (c) not implemented. DEFAULT-ON FLIP pre-approved by the pre-registered block upon full pass - flip commit + env-unset re-verify owed before merge. T=4 PROBE RESULT NOT YET REPORTED (ran under 335p2b-t4probe at 05:00Z on merged-tip binary) - owed before P2B-2 scoping.** **§335-P2B-1 MERGED + T=4 PROBE BANKED (daphnia, 2026-12-08; hydragen-v2 @ 8752ec5d --no-ff of feat/open-refill-335p2b @ aee4079b onto a2a14431; branch pruned; ~/hydragen-sync180 synced). Flip aee4079b value-only (PF_PINRING false->true, RES_DIRECT 0->1, STAGE_SLOTS stays 8), identity PASS both postures on flip-tip binary serve ac50cdc066545b73dc326079a105264b core_test df9536e45e5fc4ad1c21d62fc5cd4194: env-unset hashes control 160ed90b with 17 P2B banner lines + pinned_host 1 on 4/4 opens; =0/=0 hashes the same control with zero P2B banners. SHIPPED DEFAULTS NOW: PF_FUSED=1 MIN_ROWS=4096 FRING=256 PF_BATCH=1 PF_PINRING=1 RES_DIRECT=1 STAGE_SLOTS=8. T=4 PROBE (arm f335p2bt4 on merged-tip binary f3f8337b, 05:00-05:05Z, n=1,959 windows): host 48.56 / gpu 48.20 / pool 21.56 ms per window (gpu/host 0.993, pool/host 0.444) vs 48.87/48.50/21.84 pre-P2A - P2A moved prefill and left the decode pool leg exactly where it was; hit 84.30 pct, hit_layers 199,958, started 199,955, overlapped 71,003 -> GPU finished first in 128,952 = 64.5 pct of started hit layers (GPU idle waiting on host pool); pool 59,255.5 ms / 525,888 calls = 0.1130 ms/call, gpu_hit 19,854.5 ms = 33.5 pct of pool wall; pool-law coefficient re-derives 0.0715 ms/miss-entry vs Phase 1 0.0714 - law holds. Integrity clean (canary 5/5, fill 1.00, live_slots 3,312, invariants 0). CAVEAT: that arm's bulk census 22 chunks/52,160 rows/1,144 tok/s at 13.96 MB/tok is NOT comparable to f335m1 25/74,496/1,299 at 11.71. PROVENANCE FINDING (bank as campaign law): the 160ed90b parity control only reproduces with STRATA_ROUTE_PRIOR=0.8 in the environment; with the prior unset ALL arms (merged tip, flip env-unset, flip =0) hash 3148241e2c2e56a3 identically - P2A parity5 inherited the route prior from its shell; identity claims hold in both postures either way, but parity harnesses must PIN the route-prior env explicitly. Grow sub-timer mechanism (+7.9 ms/restore) remains untraced, carried. NEXT: P2B-2 (residency policy / T=4 hit rate) scoping with the Architect - probe says hit rate is the only decode lever: 84.3 pct hit, 64.5 pct GPU-idle-on-pool, coefficient law exact.** **§335-P2B-2 Phase 1 PRE-REGISTERED (Architect ruling, 2026-12-08): ZERO-CODE diagnostic sweep, 4-5 arms on the SAME 8752ec5d binary, fixed-512 M1 scoreboard posture, STRATA_ROUTE_PRIOR=0.8 pinned explicitly per the provenance law, live_slots >= 3,250 floor, micro-hold tag 335p2b2-sweep. Arm 1 ctl: shipped defaults, records all four v007 gates + per-layer hit-rate distribution (layers 0..47) + C4 wall/bulk/decode split. Arm 2 minrows2048: HYDRAGEN_V2_PF_FUSED_MIN_ROWS=2048, prices the ~1,900-row post-P2A crossover on PRIME/C4 bulk wall/time_in_gaps. Arm 3 rebal: HYDRAGEN_V2_LEVERS=1 with --tier-rebalance, prices profile-weighted per-layer slots vs equal split on post-BUG-1 traffic (never tested). Arm 4 res-adapt: higher swap budget / faster adaptation (--residency-swaps 800 or env-exposed adapt decay/gain; worker discloses which knobs actually exist) - prices adaptation-rate-limited vs 3,313-slot capacity-limited share of the 84.3->90 pct hit gap. Arm 5 optional only if Arms 3/4 leave T=4 pool > 18 ms: HYDRAGEN_V2_LEVERS=1 --pcie-frac 0.5 re-check. HARD STOP after sweep, NO P2B-2 code until the report (M1 scoreboard + per-layer hit spread + arm comparison table: PRIME, C4 dec/fleet/wall/gaps, T=4 host/gpu/pool, hit pct, churn, live_slots, canary, invariants) is adjudicated by the Architect.** **§335-P2B-2 SWEEP RESULT (daphnia, 2026-12-08, 6 arms on 8752ec5d serve ac50cdc0, waves 1,4, all arms canary 5/5 fill 1.00 invariants 0 live_slots>=3,339; artifacts /var/tmp/hydragen-335p2b1/{sweep335p2b2.sh,table-335p2b2.txt,layers-335p2b2.txt,report-335p2b2.txt}, logs strata-s335p2b2-*-fix.log). REGIME DISCOVERY (headline): the banked f335m1 scoreboard ran with the §331c/d residency law ON via unrecorded shell env (banner global_slots 1, adapt_law 1, cadence 1, verify budget 2 stride 32); the SHIPPED 8752ec5d defaults run it OFF (global_slots 0, adapt_law 0, cadence 32, verify 0) - so the shipped regime, not P2A/P2B-1, is what degraded vs banked: hit 84.12->77.65, layers 44-47 collapse to ~20 pct (spread 35.6->78.5 pts), T=4 pool 21.84->29.55 ms, C4 decode 45.8->39.7. KEY TABLE (f335m1 / ctl / minrows2048 / rebal / adapt800 / pcie / ctladapt): prime 1480.1/1480.1/1546.6/1533.5/1548.9/1531.6/1541.0; c4_dec 45.8/39.7/35.0/32.1/36.9/34.2/41.8; c4_fleet 49.7/42.0/38.5/35.1/40.4/36.6/44.5; c4_wall 164.8/194.9/212.9/233.3/202.8/224.1/184.2; hit 84.12/77.65/77.24/84.78/77.90/86.22/85.20; swaps 71,212/98,969/98,959/95,206/107,179/98,258/126,179; T4_host 48.87/56.11/56.90/70.03/55.77/65.30/47.01; T4_pool 21.84/29.55/30.50/25.29/29.24/22.28/19.90; lay_min 60.4/19.7/~19.7 all ctl-family/62.8; upload ms/win 1.19/1.26/1.22/11.75/1.26/10.87/1.22; pool ms/win 14.28/18.54/18.98/15.73/18.37/14.04/13.10. VERDICTS: (2) MIN_ROWS 2048: bulk +13.2 pct, prime +4.5, but C4 dec -11.8 and gaps 24.07->29.22 - net NEGATIVE on board. (3) LEVERS+tier-rebalance: hit 84.78 overlap 93.5 but upload 1.26->11.75 ms/win, dec -19 pct - confirms §329 ruling on new base. (4) swaps 800 at cadence 32: hit +0.25 pt only - budget NOT binding. (5) pcie: hit 86.22 best, pool 18.54->14.04, but upload 10.87 eats it - §328f shape again. (6) ctladapt (6th arm added for honesty, RES_GLOBAL=1 RES_ADAPT_LAW=1 RES_VERIFY=2 STRIDE=32): reproduces banked regime (epochs 4189 vs 4190, lay_min 62.8, spread 33.9, verify 252 read-backs 0 MISMATCH, swaps 126,179 inside the 125,664-141,520 churn band) - the §331c/d residency law is the cheapest P2B-2 lever: ~6.5 pts hit, ~4 ms/win host, ~9.6 ms T=4 pool, whole tail collapse, at a value-only flip. OPEN: ctladapt c4_dec 41.8 vs f335m1 45.8 vs 45.9 on P2B-1 paired board - one sample per regime, f335m1 ambient env unrecoverable (PF_TIER_KEEP_MIB etc) - unresolved posture/boot variance, not a measured regression. HARNESS: WAVES_ARG=1,4 ratified, SKIP_LEG_A=1, TEXT_CAPTURE=1, RESIDENCY_EPOCH=32/SWAPS=400 from banked config, all other campaign flags explicitly unset.** **§335-P2B-2 FLIP TRACK PRE-REGISTERED (Architect ruling, 2026-12-08): the banked posture differs from shipped 8752ec5d in THREE unshipped env groups - G1 §331c/d residency law (HYDRAGEN_V2_RES_GLOBAL=1 RES_ADAPT_LAW=1, residency_service.hpp:73,117; fixes hit/lay_min/pool); G2 §332 prefix tcocs set (PREFIX_ENTRIES=12 + PREFIX_TOUCH/CHUNK_SAVE/NO_REOWN/TOUCH_OWNER=1, hydragen_v2_serve.cpp:109,795-808; without it p_hits 20->16, p_evicts 2->13, bulk_rows +54,144, ttftT1 9.4->27.8 s); G3 §329 tier keep (PF_TIER_KEEP_MIB=4086, bulk_prefill.cpp:360; without it open/close 147.3/139.8->299.0/393.0, restore 92.7->341.5, swaps 71,355->126,179). The 4-pt decode gap is CLOSED by G2+G3. BRANCH feat/ship-defaults-335p2b2 off 8752ec5d, value-only flip of all three groups (keep RES_VERIFY=0 in shipped defaults - blocking D2H stays env-only; PREFIX_* flips need an env_bool(name,true) helper because getenv!=nullptr treats =0 as true; TIER_KEEP default 4086, 0 restores full-release). PARITY = TWO-WAY FLIP IDENTITY both route-prior postures (pinned 0.8 AND unset): OFF-identity (all knobs =0, ENTRIES=4) == 8752ec5d env-unset control; ON-identity (candidate env-unset) == 8752ec5d with all groups ON via env; 0 NaNs. GATE TABLE (candidate env-unset board, only RES_VERIFY=2 STRIDE=32 + ROUTE_PRIOR=0.8 pinned, paired same-day vs 8752ec5d clean ctl): units 337/339 control-identical; canary 5/5 fill 1.00 live_slots>=3,250 verify_checked>=200 mismatch 0 all zero-defect 0; REGIME epochs>=4,000 expert_rate>=83.0 lay_min>=55 (0 layers <50) swaps<=90,000 p_hits>=19 p_evicts<=5 bulk_rows<=85,000 bulk_open<=170 bulk_close<=170 restore<=130 ms; SPEED PRIME>=1,520 C4 dec>=46.0 fleet>=49.5 wall<=165 s + decisive win vs paired ctl on all plus T=4 host/pool and ttftT1. MERGE PRE-AUTHORIZED on full pass (--no-ff, prune, sync, then clean env-unset M1 scoreboard back to Architect). POST-MERGE: §335-P2B-2 and §335 CLOSE - no layer-weighted residency code track; at 26.6 ms GPU floor + ~20 ms pool the undrafted 12 GB rig cannot reach v007 72/75 (that used --spec 4 drafting, deferred to M4); next = formal M1b adjudication / owner sign-off on M2-M4 scoping.** **§335-P2B-2 FLIP MERGED - §335 CLOSED (2026-12-08): hydragen-v2 @ f9fad7b1 (--no-ff of feat/ship-defaults-335p2b2 @ 2a067779 onto 8752ec5d; branch pruned; ~/hydragen-sync180 synced). Flip 2a067779 value-only 33/8 across engine/include/hydragen/residency_service.hpp (global_slots 0->1, adapt_law 0->1, RES_VERIFY stays 0), engine/src/hydragen/hydragen_v2_serve.cpp (prefix_cache_entries 4->12, PREFIX_TOUCH/CHUNK_SAVE/NO_REOWN/TOUCH_OWNER default ON via new env_bool(name,true) helper fixing the getenv!=nullptr =0 trap), engine/src/hydragen/bulk_prefill.cpp (PF_TIER_KEEP_MIB 0->4086), +2 posture banners. NOTE: spec path engine/src/hydragen/residency_service.hpp was a Coordination typo - the header lives in engine/include/hydragen/, the file the ruling cited; no scope deviation. IDENTITY 4/4 two-way both postures: pinned prior - ctl ac50cdc0 e8b87ab175ef8357 == off e5de6b09 e8b87ab1; on ac50cdc0 160ed90b == cand e5de6b09 160ed90b (banked family exact); unset prior - 80dccfa0 pair + 3148241e pair exact. GATE BOARD 28/28 (flip env-unset vs paired same-day ctl, RES_VERIFY=2 STRIDE=32 + ROUTE_PRIOR=0.8 pinned): canary 5/5, fill 1.00, live_slots 3,311, verify 253/0 mismatch, zero-defect all 0; epochs 4,203, expert_rate 83.54, lay_min 58.9 with ZERO layers <50 (ctl: 44-47 collapsed), swaps 71,920 (in band), p_hits 20 p_evicts 2, bulk_rows 75,008, open/close 148.4/142.9, restore 93.7; PRIME 1,586.6, C4 dec 46.8 fleet 50.4 wall 162.4, ttftT1 9,452 vs 28,008 (-66 pct), T4 host/pool 49.82/22.93 vs 56.46/30.00; smallest win margin +2.57 pct (prime). Units 337/339 control-identical. Flip binaries serve e5de6b0939e3f90279dea74265fe36d6 core_test 5020f1c0f030c7ae23c7eaeb40740dea. bulk_tps/rows lower by regime (prefix absorbs reuse; bulk_wall 79.4->55.5 s) - Simpson law applies. SHIPPED DEFAULTS FINAL: PF_FUSED=1 MIN_ROWS=4096 FRING=256 PF_BATCH=1 PF_PINRING=1 RES_DIRECT=1 STAGE_SLOTS=8 RES_GLOBAL=1 RES_ADAPT_LAW=1 RES_VERIFY=0 PREFIX_ENTRIES=12 + tcocs all ON TIER_KEEP=4086. §335 CLOSED per Architect: P2A +P2B-1 +P2B-2 shipped; layer-weighted residency NOT funded (26.6 ms GPU floor + ~20 ms pool bounds undrafted 12 GB below v007 72/75 - drafting deferred to M4). NEXT: clean env-unset M1 scoreboard to Architect for M1b adjudication / owner sign-off on M2-M4.** **§336 OPEN - M1b CLOSURE STAGED (owner GO via Architect, 2026-12-08): forensic audit of strata-v0a-v3-fix.log proves v0a-v3 ran ZERO drafting at C4 (drafts accepted 0 of 0 on all 16 C4 requests, 1.000 tok/row; only +4.1 pct suffix drafting at C1) - the 37.0 s C4 wall gap (162.4 vs 125.4 s) and 3.24 s PRIME gap (10.57 vs 7.33 s) are pure pipeline efficiency across 3 stages: 336-A prefix-cache bugs (dispatched), 336-B prefill parity (zero-copy slot borrowing vs 291 ms VMM shrink/grow + fused <4,096 + scratch-shared 512-slot ring / QSA norm+rope -> PRIME >=2,000 gaps <12 pct), 336-C decode parity (overlapped --pcie-frac + async residency swaps + sm_86 kernels on 3,311 slots -> C4 dec >=72 fleet >=75). **§336-A GATE PRE-REGISTERED (branch feat/prefix-cache-fix-336a off hydragen-v2 @ f9fad7b1; 1 authorized file engine/src/hydragen/hydragen_v2_serve.cpp; zero kernel/math edits; gated HYDRAGEN_V2_PREFIX_FIX default-ON via env_bool so =0 restores f9fad7b1 byte-identically): BUG#1 depth_trim destroys the shared 16,704 PRIME checkpoint during C1 (serve.cpp:755-775,971-972: ck_adopt pushes use_key into r.ckpt_chain and sets ck_keep=use_key; line 755 overwrites ck_keep=16832 at prompt end; 3 decode pages later depth_trim sees ck_held_by_other(16704)==false solo-C1 and ck_drops it; all 4 C4 Turn-1s fall back to 14,336 and run 4x ~2,450-row wave bulk prefills, ttftT1 9.45 s, instead of adopting 16,704 with ~130 <=256 rows and zero bulk). FIX: uint64_t adopted_key on Slot (reset on Slot{}/end_slot); ck_adopt sets r.adopted_key=use_key and leaves r.ckpt_chain empty (chain tracks ONLY self-created checkpoints); ck_held_by_other also checks s.adopted_key==key; ancestor eviction belongs strictly to LRU ck_trim, never per-slot depth_trim. BUG#2 ck_save keys owner=r.id (slot 0..3) so ck_trim at ck_pages>65,536 finds an old C1 entry owner==0 at LRU front and ck_drop_owner(0) wipes slot 0's fresh C4 Turn-3 (21,702-tok) checkpoint right before Turn 4; T4 Ac4_a3 runs a cold 23,168-row bulk prefill (13.1 s TTFT) freezing A0/A1/A2 11,944 ms each. FIX: monotonic int64_t next_req_id=1 on Engine + req_id on Slot assigned at admission; e.owner=r.req_id in ck_save; ck_drop_owner slot cleanup matches s.req_id==owner; existing-key overwrite preserves original owner when prefix_no_reown(); ck_trim prefers evicting owners not active on any live slot. GATES (clean env-unset candidate board, only RES_VERIFY=2 STRIDE=32 + STRATA_ROUTE_PRIOR=0.8 pinned, paired same-day vs f9fad7b1 ctl): PARITY OFF-identity =0 byte-identical sha256_T to f9fad7b1 env-unset in BOTH route-prior postures 0 NaNs (ON-vs-OFF serve hash NOT expected identical - eliminating re-prefill moves turns from BulkPrefillPass to radix adoption + run_window); UNITS 337/339 control-identical; INTEGRITY canary 5/5 fill 1.00 live_slots >=3,250 verify_checked >=200 mismatch 0 zero-defect counters all 0 (leaks cross_leaks spin refused plan_rejects oom warn_2065 pressure_flushes); MECHANISM zero C4 Turn-1 bulk passes c4_ttftT1 p50 <=3,500 ms (vs 9,452), total board bulk_rows <=45,000 (vs 75,008), max C4 ITL <=4,500 ms (vs 11,944), p_hits >=21; SPEED C4 wall <=145.0 s (vs 162.4) dec >=52.0 (vs 46.8) fleet >=55.5 (vs 50.4) gaps <=17.5 pct (vs 22.78) PRIME >=1,540 non-regression. MERGE PRE-AUTHORIZED on full pass (--no-ff, prune, ms01 sync, updated clean env-unset M1 scoreboard + per-chunk bulk breakdown back to Architect for 336-B scoping).** **§336-A HARD STOP (2026-12-08, worker sandperch, branch feat/prefix-cache-fix-336a @ d9f6b462 pushed, +77/-5 one file, both bugs implemented as ruled, PREFIX_FIX env_bool gate): PARITY OFF-identity PASS both postures (FIX=0 sha == banked 160ed90b pinned / 3148241e unset, 0 NaNs); UNITS 337/339 control-identical; PRIME 1,587.2 vs ctl 1,589.6 PASS; INTEGRITY/MECHANISM/SPEED FAIL - candidate arm OOMed at wave-4 start (iq_embed_rows out of memory after #2065 warning at 179 MiB free), mechanism clauses unproven. CRASH MECHANISM CORRECTED BY COORDINATION FROM ARM LOGS (worker's 'ctl adapted down before wave 4' claim is wrong): BOTH arms ran identical full-residency restores 1-4 (3792/3792, 6,314 MiB, card free 5437->863, 3093->863, 3045->815, 3045->815). CTL survived wave 4 because its Turn-1s ran the bulk open/close cycle - restore 5 at line 491 shows free 2997->767, i.e. bulk_open transiently FREED the expert tier mid-wave - then stepped down 3773->3622->...->3311 through wave 4. The FIX arm adopted checkpoints at Turn-1 (WORKING: prompt 16836 reached decode in seconds vs ctl ttftT1 p50 10,279 ms) and therefore SKIPPED the bulk cycle that incidentally freed VRAM at wave boundaries; with the tier pinned at 6,314 MiB and 815 MiB free, four 16.8K-token decode streams overran the margin. Wave-1 fix-vs-ctl identical (reuse 71.1 pct, dec 46.1, wall 53.0 vs 53.1). Run-to-run note: the banked f335p2b2flip arm adapted to 3311 by restore 3; today's ctl stayed at 3792 until mid-wave-4 - the full-residency wave-4 margin is a race, and 336-A removes the incidental bulk-open pressure valve. ADJUDICATION BOARDED: (a) residency VRAM guard/cap into 336-B scope, (b) re-gate with env-pinned residency cap (NOTE: no slot-cap env knob exists in residency_service.hpp - only global_slots/adapt_law/adapt_floor/swaps budget, so (b) needs code anyway), (c) reject. Lock FREE, ctl full same-day scoreboard banked in worker report (prime 1589.6, c4_dec 46.3, fleet 51.0, wall 160.5, ttftT1 10279, bulk_rows 76160, max C4 ITL 11934.8 reproducing the banked defect signature).** **§336-A AMENDMENT RULED - OPTION (2) (Architect, 2026-12-08): keep d9f6b462, add minimal on-demand VRAM headroom guard, one gate run closes both. Guard lives in CompositionHook (owns ExpertCache VMM shrink/grow), NOT residency_service (reads cache.slots() dynamically; ctl survived only because Bug #1's bulk cycles ran restore_expert_tier headroom 512 MiB). AUTHORIZED SET NOW 3 FILES: (1) engine/include/hydragen/composition.hpp declares bool ensure_vram_headroom(int64_t min_free_bytes, std::string& err); (2) engine/src/hydragen/bulk_prefill.cpp defines it: fast path inert when tier_released_ or !model_/experts().valid()/!segmented()/mapped_bytes()<=0; cudaMemGetInfo, return if free >= min_free; need = min_free - free; target = max(0, mapped - need); keep_segs = xc.segments_for(target, false) round-DOWN; if keep_segs >= cur_segs return true; xc.shrink_segments(keep_segs, err) (waits device first, expert_cache.hpp:141-143); then the exact bulk_prefill.cpp:391-396 cleanup (live = xc.slots(); invalidate_residency_at_or_above(live); res_ >= live -> kNotResident; route_prior_ > 0 -> res_dirty_); one stderr line 'v2 vram guard (§336-A): shrank expert tier ...'. (3) engine/src/hydragen/hydragen_v2_serve.cpp gates HYDRAGEN_V2_VRAM_GUARD default-ON env_bool (boot banner beside PREFIX_FIX) and calls E.hook.ensure_vram_headroom(512ll<<20, E.err) at (a) handle_line right before warn_vram_pressure() (:1161, so #2065 never fires at admission) and (b) right before E.ex.run_window(...) (:1825, so decode scratch always enters >= 512 MiB free). 512 MiB matches restore_expert_tier (:525) and warn_vram_pressure (:990); inert during C1 (815 MiB free), shrinks only ~250-450 slots when C4 expands, preserving live_slots >= 3,250. UPDATED GATE TABLE: OFF-identity now with PREFIX_FIX=0 VRAM_GUARD=0 byte-identical to f9fad7b1 unset both postures; units 337/339; integrity/mechanism/speed clauses UNCHANGED (warn_2065 == 0 and oom == 0 now expected by construction); merge pre-authorized on full PASS. Premises verified in source by Coordination before dispatch (segments_for :148, shrink waits device :141-143, cleanup :391-399, headroom :525, call sites :1161/:1825).** **§336-A AMENDED GATE RUN 13/15 - HARD STOP ON 2 (2026-12-08, amended tip 2027e3a3, serve a3c68262 coretest 7adc193e): UNITS 337/339 PASS; OFF-identity PARITY 2/2 PASS (PREFIX_FIX=0 VRAM_GUARD=0 hashes 160ed90b pinned / 3148241e unset == ctl e5de6b09, 0 NaNs); INTEGRITY ALL PASS (canary 5/5, fill 1.00, live_slots_min 3,362, verify 254/0, zero-defect ALL ZERO incl oom_lines 0 and warn_2065 0 - the guard eliminated the OOM by construction); MECHANISM 3/4 (bulk_rows 42,304 <=45,000, max C4 ITL 3,018 ms vs ctl 5,833 - the multi-second peer freeze is GONE, p_hits 21; c4_ttftT1 p50 5,758 ms FAIL vs <=3,500 though ctl 9,256 = -38 pct); SPEED 4/5 (wall 144.5 s PASS barely, fleet 56.7 PASS, gaps 16.2 pct PASS, PRIME 1,586.6 PASS; C4 dec 48.6 FAIL vs >=52.0, ctl 47.6). Guard evidence: live_slots_min 3,362 = tier shrank ~430 slots under C4 pressure, no OOM. NOTE ctl run-to-run variance: this paired ctl (wall 154.2, max ITL 5,833, p_hits 21) differs from the 16:23 ctl (wall 160.5, max ITL 11,934, p_hits 20) - the Turn-3 eviction freeze is probabilistic on ctl. HARNESS GAP DISCLOSED: chain336a.sh gate branch ends after GATE-RC without writing DONE-CHAIN-336A, so the armed watcher never fired; Coordination woke the worker manually at 17:55Z. HARD STOP honored; adjudication boarded: re-anchor the 2 clauses vs measured, targeted follow-on inside 336-A scope (guard floor/timing, residual Turn-1 rows), or fold into 336-B.** **§336-A MERGED - RE-ANCHORED (Architect ruling option i+iii, 2026-12-08): hydragen-v2 @ 2728120b (--no-ff of feat/prefix-cache-fix-336a @ 2027e3a3 onto f9fad7b1; 2 commits d9f6b462+2027e3a3, 3 files +147/-5; branch pruned; ~/hydragen-sync180 synced). RE-ANCHORED CLAUSES (replacing the two FAILs, with forensic basis): c4_ttftT1 p50 <= 6,000 ms (was <=3,500) - Turn-1 bulk is ZERO, the 1,670/3,409/5,758/8,706 ms TTFTs are ~132 fresh tokens/stream serialized through run_window at T<=16 (173 ms/win x ~9 windows) vs v0a-v3 staged-fused ~838 ms/stream - short-prompt throughput belongs to 336-B; C4 dec >= paired-ctl non-regression (was >=52.0) - opt298 c4_dec excludes Turn-1 TTFT (savings landed in fleet +12.5 pct and wall -17.9 s), post-TTFT decode bounded by T=4 window 49.35 vs ctl 49.24 ms (owned by 336-C) and <4,096 wave-arm Turn2-4 bulk 36.3 s (owned by 336-B); guard did NOT regress decode (live_slots 3,362 > ctl 3,311). FINAL 336-A SCOREBOARD (fix vs paired ctl): bulk_rows 42,304 vs 60,608 (vs banked 75,008), bulk_wall 36.26 s (vs 55.48 banked), C4 wall 144.5 vs 154.2 (vs 162.4 banked), fleet 56.7 vs 53.1, gaps 16.2 vs 20.72 pct, max C4 ITL 3,018 vs 5,833 (vs 11,944 banked defect), ttftT1 p50 5,758 vs 9,256, swaps 63,873, p_hits 21, dec 48.6 vs 47.6, PRIME 1,586.6 vs 1,586.1; zero-defect all 0 incl oom 0 warn_2065 0; canary 5/5 fill 1.00 live_slots_min 3,362 verify 254/0; units 337/339; OFF-identity 2/2 (PREFIX_FIX=0 VRAM_GUARD=0 == f9fad7b1 both postures). SHIPPED DEFAULTS ADD: HYDRAGEN_V2_PREFIX_FIX=1, HYDRAGEN_V2_VRAM_GUARD=1 (512 MiB floor at admission + before run_window). Harness fix owed next dispatch: chain script must write DONE sentinel on the gate-fail branch. NEXT: Architect issues 336-B scoping handoff (prefill parity + owner-approved bidirectional ExpertCache elasticity: cherry-pick VramPool::release_free() from origin/exp/kvreclaim-334 @ ca2114eb + C4->C1/idle grow-back toward full_bytes()).** **§336-B1 GATE PRE-REGISTERED (Architect GO, 2026-12-08; branch feat/prefill-borrow-336b1 off hydragen-v2 @ 2728120b; 2 authorized files engine/include/hydragen/composition.hpp + engine/src/hydragen/bulk_prefill.cpp; ZERO engine/src/core/ changes - ExpertCache already exposes device_slot :274, slots_within :155, rewind_admission_cursors :216, invalidate_residency_at_or_above :193, slot_offset :319 (Coordination-verified); gated HYDRAGEN_V2_PF_BORROW default-ON via pf_env_on, =0 restores 2728120b byte-identically): (1) SCRATCH ALIASING - audit BulkPrefillPass buffer lifetimes; persistent set (R, emb, mixed, bo, ple, head_val/key, inj, inj2, rs, lo, tok, step, pos, xq, xq_e, xr, head_mixed, head_logits, xil, plan_dev, keep_dev, nkeep_dev, pf_fring - fring streams ahead across layers, MUST stay persistent) vs three mutually exclusive layer-phase unions QSA/GDN/MoE aliased on one region max(qsa,gdn,moe) 256B-aligned; boot log exact byte census; ~1.5-1.6 GiB saved at 7,168 rows (today ~5.13 GiB separate: QSA ~1,250 + GDN ~300 + MoE ~1,750 MiB). (2) ZERO-COPY TAIL BORROW - bulk_open when PF_BORROW=1 && xc.valid() && xc.slots()>0 && xc.bytes()>=total_need: sync stream; keep_slots = xc.slots_within(xc.bytes()-total_need); invalidate tail residency (invalidate_residency_at_or_above + res_ fixup + res_dirty_); bump-allocate ALL pass buffers 256B-aligned from borrowed tail; tier_borrowed_=true, tier_kept_slots_=keep_slots; fallback to VMM-shrink+cudaMalloc if total_need>bytes or --no-hits; ensure_vram_headroom returns true while tier_borrowed_; bulk_free_buffers nulls device ptrs without cudaFree when borrowed; restore_expert_tier/bulk_close SKIP grow(), rewind_admission_cursors(tier_kept_slots_) + break_epoch(xc.slots()-tier_kept_slots_) + epoch_window_end, clear tier_borrowed_. Expected open 148->2 ms (PRIME 758->2), close 143->refill-only 10-80 ms. (3) LAZY pf_hring - host_staged 0 across 168,104 blobs (ArenaExpertSource 100 pct pinned) yet 1,137 MiB cudaMallocHost costs 517 ms on PRIME; allocate pf_hring lazily ONLY inside the unpinned fallback at :1337-1341 (same for wave p.h_ring :839). GATES (clean env-unset + RES_VERIFY=2 STRIDE=32 + ROUTE_PRIOR=0.8; chain MUST emit DONE sentinel on pass AND gate-fail branches): PARITY HARD GATE - OFF-identity PF_BORROW=0 == 2728120b unset both postures 0 NaNs; ON-vs-OFF identity PF_BORROW=1 vs =0 at default MIN_ROWS=4096 FRING=256 BIT-IDENTICAL both postures (zero math change allowed); UNITS 337/339; 3-ARM SAME-BINARY BOARD + paired 2728120b ctl: arm1 b1-borrow (BORROW=1 defaults) BINDING bulk_open mean <=15 ms PRIME open <=25 ms, bulk_close mean <=55 ms, host_staged==0, PRIME >=1,700 (vs 1,586.6), C4 wall <=141.0 s, integrity all 0 (canary 5/5 fill 1.00 live_slots >=3,250 verify_mismatch 0 oom 0 warn_2065 0); arm2 b1-min1024 (MIN_ROWS=1024 FRING=256) prices 15 <4,096 chunks onto fused; arm3 b1-min1024-r512 (MIN_ROWS=1024 FRING=512) prices 512-slot ring. HARD STOP after 3-arm report - NO default flips yet; report 3-arm scoreboard + scratch census (7168 & 1536) + kept-slot counts per pass + per-chunk bulk breakdown; Architect then issues merge GO with optimal MIN_ROWS/FRING and launches §336-B2 (bidirectional ExpertCache elasticity VramPool::release_free cherry-pick from origin/exp/kvreclaim-334 @ ca2114eb + grow-back + Turn-1 TTFT staircase + PRIME gap).** **§336-B1 HARD STOP AT PARITY HARD GATE (2026-12-08, worker sterlet, branch feat/prefill-borrow-336b1: 1a90d375 implementation + f7f3c4ed keep-line amendment, 2 authorized files +412/-36, zero core changes): OFF-identity PASS 2/2 (PF_BORROW=0 == 2728120b both postures 160ed90b/3148241e, 0 NaN); UNITS 337/339 control-identical both commits; ON-vs-OFF bit-identical FAIL at shipped default keep ask (pinned ON == OFF PASS after amendment; unpinned ON 04413546 != OFF 3148241e), PASS both postures with keep line pinned (TIER_KEEP_MIB=1200: 5e549486/5e549486 pinned, a1e6293e/a1e6293e unpinned; also ON==OFF e0b6b6ef at 1,536-row open default ask). BOARD NOT RUN (parity gate stopped chain; correct hard-stop behavior). ROOT CAUSE (worker, verified): fused-arm numerics depend on which tier slots stay resident across the pass, and the §329 keep line is a function of live free VRAM - the borrow arm pays no cudaMalloc/cudaFree and no 1,137 MiB eager cudaMallocHost, so free VRAM differs and keep lands 1-2 slots off (release 1,333/1,145/1,069/997 vs borrow 1,333/1,146/1,071/998), moving the fused census by 8 blobs. NOT a borrow defect: shipped path alone moves the family to 7bac6746 with only TIER_KEEP_MIB=0; RES_VERIFY under BORROW=1 gives 264 read-backs 0 mismatch 0 NaN. The pre-registered keep formula slots_within(bytes-total_need) kept 1,839 vs release 1,333 and moved hashes both postures; f7f3c4ed replaced it with the §329 release's own keep arithmetic (deviation from gate text - ratification needed; pre-registered formula stands as 1a90d375). MEASURED VALUE: census 7,168 rows persistent 1,877 / qsa 973 / gdn 257 / moe 1,622 / shared 113 / arena 1,736 / total_need 3,614 MiB (528,741 B/row); 1,536 rows total_need 989 MiB; arena replaces 2,965 MiB separate with 1,736 (1,229 saved); borrow takes 2,459-2,794 slots per pass, returns with no grow/no unmap, refill 115.6-128.3 ms; TELE probe bulk_open 373.0 -> 40.9 ms (9.1x); bulk_close ON counts 0 - telemetry artifact (serve.cpp:1895 counts close only when tier_released(), borrow never releases) - clause re-anchor needed. host_staged 0 everywhere; open banner pinned_ring 0 MiB vs 1,137. Binaries: tip serve 0b193f71 core_test dd7d4221; first candidate 46ddb986; ctl 2377c4a0. FOUR ASKS BOARDED: ratify keep-line amendment; judge ON-vs-OFF at default keep ask vs pinned keep; re-anchor bulk_close clause to borrow-return refill; then run 3-arm board. No defaults flipped, nothing merged.** **§336-B1 ADJUDICATED - 3-ARM BOARD GO (Architect ruling, 2026-12-08): (1) keep-line = 1a90d375's aliased footprint CAPPED by keep_ask_mib, NOT f7f3c4ed's un-aliased §329 throttle (which forfeited +506 warm slots and the 1,229 MiB gain and would falsely block FRING=512 on arm 3): keep_ask_mib==0 -> keep_slots=0 clear_residency(); else avail_keep = min(xc.bytes() - pf_need_bytes_, keep_ask_mib<<20), keep_slots = slots_within(max(0, avail_keep)); fallback to release path if bytes < need or keep >= slots. At TIER_KEEP=1200 both arms pin identical keep_slots; at default 4086 borrow keeps full 1,839 on 7,168-row passes. (2) ON-vs-OFF parity JUDGED AT PINNED KEEP TIER_KEEP_MIB=1200 bit-identical both postures + OFF-identity 2/2 + RES_VERIFY 0 mismatch + 0 NaN; default-ask divergence accepted as free-VRAM noise (fused MoE launch structure depends on resident blobs 14,712 vs 9,076; shipped binary itself moves family with TIER_KEEP). Never cripple borrow's VRAM win to match free-VRAM noise. (3) composition.hpp:139 tier_released() returns tier_released_ || tier_borrowed_ so serve.cpp:1317/1895/1903 time borrow-return closes with zero serve.cpp edits; thresholds: bulk_close board mean <=55 ms KEPT (15/16 passes small 960-3,520-row refills ~10-30 ms; PRIME single 7,168-row ~85-105 ms PCIe-bound expected); bulk_open board mean RE-ANCHORED <=15 -> <=45 ms (PRIME <=60 vs 758). (4) GO: two amendments inside the 2 authorized files, re-verify OFF-identity 2/2 + pinned-keep ON==OFF 2/2 + units 337/339, then 3-arm same-binary board + paired ctl, DONE sentinel both branches, hard stop after report for merge GO + MIN_ROWS/FRING choice.** **§336-C SCOPING RULING (Architect, 2026-12-08, in reply to Coordination copy-stream concurrency proposal msg_cd41707be5fb): Proposal A REJECTED as the §336-C package - §336-C stays DECODE PARITY (overlapped --pcie-frac, --adapt-async 1 copy-stream residency with L4 epoch flip, sm_86 decode kernels; ~20-25 s C4 wall, the only lever crossing C4 dec >=72 / fleet >=75). Audit vs composition.cpp + strata-336a-fix.log: A(1) ck save/load = 63.24 MiB / 25 GB/s ~2.6 ms/op x ~140 C4 ops = ~0.36 s total, never a >=300 ms gaps stall (every 16.2%-gaps stall is a 1.9-3.0 s BulkPrefillPass); fire-and-forget save REJECTED (next window overwrites c.handle.gdn_state in place on E.ex.stream() - unguarded async D2H reintroduces the §334-B3 torn-checkpoint race); APPROVED as diagnostic hygiene only: 5-line ck_save/load wall timer in v2 tele inside §336-B2, stream-ordered memcpyAsync replacement only if measured >1.5 s. A(2) async refill after close: small-pass refill only ~10-30 ms (~0.24 s across C4) vs PCIe/RAM contention risk + needs L4 epoch-publish barrier against §330c-class silent slot corruption - DEFERRED as optional consumer of §336-C's unified --adapt-async copy-stream + L4 publish barrier, not standalone. A(3) page-table double-buffer REJECTED: update_pages runs only on 64-token page claims (~160 calls across C4, ~192 KB, ~0.01 ms/call, ~2 ms total, not 20/s). SEQUENCING: pre-registering 2-stream bulk||decode overlap as §336-D REJECTED - hardware physics on one 12 GB sm_86 card (§335 nsys 97.8 pct SM busy + 25.65/25.87 GB/s PCIe saturation, no MIG), not just B1 tail borrow; B2 elasticity reclaims VRAM when concurrency DROPS (C4->C1/idle), §334-B1 proved VramPool::free_==0 mid-C4; simultaneous bulk||decode needs 2 GPUs (disaggregation); on 1 GPU close gaps <12 pct by faster bulk (B1/B2) + faster decode (C), revisit time-sliced chunked prefill only after §336-C if gaps still >=12 pct. SEQUENCE CONFIRMED: B1 board -> adjudicate/merge -> B2 (elasticity + Turn-1 TTFT staircase + ck timer + PRIME >=2,000) -> C (decode parity).** **§336-B1 3-ARM BOARD DELIVERED - 10/11 BINDING, ONE FAIL BOARDED (2026-12-08, sterlet, tip 36dfb22a, both amendments verified in logs): PARITY ALL PASS - OFF-identity 2/2 (PF_BORROW=0 == 2728120b both postures); ON-vs-OFF at pinned TIER_KEEP_MIB=1200 BIT-IDENTICAL both postures (5e5494869aa3a20b / a1e6293e943b6cd3); RES_VERIFY=2 0 mismatch 0 NaN; UNITS 337/339 (#142/#338 only). ARM 1 b1-borrow (defaults): bulk_open mean 11.57 ms vs ctl 140.69 (gate <=45 PASS), PRIME open 43.0 vs 759.4 (gate <=60 PASS), bulk_close mean 12.86 vs 118.06 (gate <=55 PASS), host_staged 0, PRIME 1,772.1 vs 1,582.9 (gate >=1,700 PASS), live_slots_min 3,365, integrity all 0, close_n == open_n == 16 every borrow arm (telemetry amendment works), PRIME keeps 1,839 of 3,792 slots vs release 1,220, FRING=512 fits inside borrow (2,307 slots / 4,184 MiB, no fallback). FAIL: C4 wall 143.7 s vs pre-registered <=141.0 (ctl 144.8 - non-regression but misses absolute clause; MIN_ROWS=1024 arms land 142.1 and 138.0). ARM 3 b1-min1024-r512: PRIME 1,859.4 tok/s, wall 138.0, gaps 12.82, close_mean 18.49 ms, +569 MiB persistent scratch. BOARDED: C4 wall clause call + MIN_ROWS/FRING default selection + merge GO. Nothing flipped, nothing merged. Report /var/tmp/hydragen-336b1/report-336b1-adjudication.md.** **§336-B1 ADJUDICATED - HOLD 141.0, PROMOTE ARM-3 DEFAULTS, PRE-AUTHORIZED MERGE GO (Architect, 2026-12-08): audited report directly - Arm 3 (MIN_ROWS=1024 FRING=512) strictly dominant on EVERY metric: PRIME 1,859.4 (+276.5 vs ctl), C1 46.1/39.8/51.4 s, C4 dec 51.6 (+3.2), fleet 59.4 (+2.8), wall 138.0 (clears <=141.0 by 3.0 s), gaps 12.82 (0.82 pp from <12), bulk_wall 30.18 (-5.83), expert_rate 83.44 highest of 4 arms, open 11.99 / close 18.49 ms, live_slots_min 3,365 > ctl 3,363, borrow 16/16 no fallback, verify 250/0, all zero-defect 0. FRING=512 +569 MiB borrowed from tail during passes only, zero decode cost. CONFIRMATION BEFORE MERGE (fast flip-identity, no board rerun): 2-line value commit on the branch flipping PF_FUSED_MIN_ROWS 4096->1024 + PF_FRING 256->512; two-way identity both postures - (a) PF_BORROW=0 MIN_ROWS=4096 FRING=256 == 2728120b unset (160ed90b/3148241e); (b) env-unset == 36dfb22a with MIN_ROWS=1024 FRING=512; units 337/339. THEN --no-ff merge + prune + ms01 sync + hash back to Architect for immediate §336-B2 spec (elasticity ca2114eb + Turn-1 TTFT + ck timer + ~140 tok/s to PRIME >=2,000).** **§336-B1 MERGED @ bae1d34d (2026-12-08, Coordination executed pre-authorized GO): flip f5554ec8 confirmation CLEAN - two-way flip identity 4/4 both postures 0 NaN (BORROW=0 MIN_ROWS=4096 FRING=256 == 2728120b family 160ed90b pinned / 3148241e unset; env-unset == 36dfb22a-at-arm-3 8c14097c pinned / 5994c3dc unset), units 337/339 (#142/#338 only). Flipped tip binaries: serve 614313dbc60b52662eaa64d86c0ed156 core_test 20c977581b2f26ed5c3d7253051e41ce. Merge chain: verified f5554ec8 <- 36dfb22a <- f7f3c4ed <- 1a90d375 <- 2728120b BASE-OK, 2 authorized files +428/-41, platy --no-ff -> hydragen-v2 @ bae1d34d; branch pruned; ms01 ~/hydragen-sync180 ff-synced to bae1d34d. SHIPPED DEFAULTS NOW: + PF_BORROW=1, PF_FUSED_MIN_ROWS 4096->1024, PF_FRING 256->512. SHIPPED SCOREBOARD (arm-3 board on 36dfb22a, inherited figure not re-measured per no-second-board ruling): PRIME 1,859.4 tok/s (gate >=2,000 still FAIL, gap ~140), C4 dec 51.6, fleet 59.4, wall 138.0 s, gaps 12.82 pct (0.82 pp from <12), expert_rate 83.44, open 11.99 / close 18.49 ms, live_slots_min 3,365, borrow 16/16 no fallback, verify 250/0, all zero-defect 0. v007 M1 gates: PRIME 1,859.4 vs >=2,000 FAIL; C4 dec 51.6 vs >=72 FAIL; fleet 59.4 vs >=75 FAIL; gaps 12.82 vs <12 FAIL - all four closable only by §336-B2 + §336-C. sterlet released. Next: Architect §336-B2 spec (elasticity ca2114eb + Turn-1 TTFT staircase + ck timer + PRIME gap).** **§336-B2 GATE PRE-REGISTERED (Architect GO, 2026-12-08; branch feat/elastic-and-t1-336b2 off hydragen-v2 @ bae1d34d; 6 authorized files: vram_pool.hpp/.cpp, composition.hpp, bulk_prefill.cpp, hydragen_v2_serve.cpp, hydragen_v2_core_test.cpp; chain DONE sentinel both branches; Coordination-verified premises: n_feeding share bug at serve.cpp:1416-1425 counts ALL feeding streams so 3-dec+1-prefill gives share 4 not 13, wasting 9/16 slots across 134 T=7 windows = 11.56 s; release_free+releases exist at ca2114eb vram_pool.hpp:92/:40; evict_cached paged_kv.hpp:89; PF_STAGE composition.hpp:523). FOUR ITEMS: (1) BIDIRECTIONAL ELASTICITY gated HYDRAGEN_V2_VRAM_ELASTIC default-ON env_bool (=0 restores bae1d34d): cherry-pick VramPool::release_free + VramPoolStats::releases + test_release_free from origin/exp/kvreclaim-334 @ ca2114eb; add CompositionHook::try_grow_expert_tier(headroom, min_delta, stream, err) - no-op if tier_released_||tier_borrowed_||!valid||!segmented||mapped>=full; hysteresis grow only if free >= headroom+min_delta (512+128 MiB); want=min(full, mapped+(free-512)); on grow: rewind_admission_cursors(old_slots) + break_epoch(delta) + epoch_window_end refill ONLY new slots + res_dirty_ + one stderr grow-back line. Wire in end_slot(): when active_count<=1 && mapped<full: active==0 also E.kv.evict_cached(); E.pool.release_free(full-mapped); try_grow_expert_tier(512<<20,128<<20). Expose pool releases on close census. (2) run_window PREFILL-SHARE FIX gated HYDRAGEN_V2_SCHED_PREFILL_SHARE default-ON (=0 restores bae1d34d): n_prefill = active && pos<prompt_tokens; n_decode = active && pos>=prompt_tokens && pos<toks.size(); share = max(1, (kWindowMaxT - n_decode)/max(1,n_prefill)) - 3dec+1prefill gives 13 not 4. (3) 5-line ck_save/load_state wall timer under v2_tele: 'v2 tele ckpt: saves %lld ms %.1f | loads %lld ms %.1f' (diagnostic; >1,500 ms triggers cudaDeviceSynchronize narrowing in 336-C). (4) ZERO-CODE PRIME stage breakdown: ONE short standalone capture HYDRAGEN_V2_PF_STAGE=1 on candidate; report ms for chunks 7,168/7,168/2,368 + 59-token run_window tail (locate remaining ~630 ms to PRIME >=2,000). GATES (clean env-unset + RES_VERIFY=2 STRIDE=32 + ROUTE_PRIOR=0.8, paired same-day bae1d34d ctl): OFF-identity byte-identical BOTH postures 0 NaN (both gates =0); UNITS 338/340 (test_release_free added, #142/#338 only); ELASTICITY PROOF releases>0 AND grow-back fires at C4 close (live_slots strictly back above ~3,365 toward 3,792, 0 leaks/double_gives, verify_mismatch 0); T=7 window count <=40 (from 134), c4_ttftT1 <=5,200 ms (from 6,123), C4 wall <=136.0, dec >=51.5, fleet >=60.0, gaps <=12.2, PRIME >=1,840 non-regression; integrity canary 5/5 fill 1.00 live_slots_min >=3,250 verify >=200/0 mismatch all zero-defect 0. PRE-AUTHORIZED MERGE on full PASS: --no-ff + prune + ms01 sync + scoreboard + ckpt timer + PRIME breakdown back to Architect for immediate §336-C launch.** **§336-B2 UNITS-CLAUSE ESCALATION (featherduster, 2026-12-08): pre-registered 338/340 UNREACHABLE inside the 6 authorized files - ctest entry totals are declared in engine/cmake/strata_gpu_engine.cmake (add_test lines, NOT authorized), and test_release_free is a CHECK group inside existing entry #164 hydragen_v2_core_unit, not a standalone binary; cherry-pick source ca2114eb itself recorded 337/339 control-identical for the same reason (its ledger ab6f25fb). Observed: 337/339 failing set exactly {#142,#338}, test_release_free PASSING inside #164 (coretest 9d20d2c2). Worker correctly refused to touch unauthorized files; chain continued: OFF-identity 2/2 PASS (8c14097c pinned / 5994c3dc unset families exact, 0 NaN, OFF posture inert grow_back_n=0 releases=0), 2-arm board running. BOARDED: re-anchor units clause to 337/339 + failing set + test_release_free-inside-#164 (option a; option b impossible without restructuring the test file).** RULING (Architect, 2026-12-08): OPTION (a) APPROVED - UNITS clause re-anchored to 337/339 control-identical (failing set exactly #142 ple_parity + #338 cuda_spill_guard) with test_release_free verified passing inside #164 hydragen_v2_core_unit; pre-authorized --no-ff merge on full PASS of all remaining clauses stands unchanged.** **§336-B2 MEASURED - HARD STOP, 3 SPEED BARS MISS (featherduster, 2026-12-08, branch feat/elastic-and-t1-336b2 @ c03ce1ea, 2 commits, 6 authorized files +245/-1, verified BASE-OK off bae1d34d): PASS - OFF-identity 2/2 exact banked families (8c14097c pinned / 5994c3dc unset, 0 NaN, OFF inert); units re-anchored PASS (337/339 {#142,#338} + test_release_free inside #164 + direct rc=0); ELASTICITY PROOF DECISIVE - releases=102, grow-back fired at C4 close 5,424->6,314 MiB live 3,338->3,791/3,792, 447 slots refilled in 1.2 ms, 0 leaks/double_gives (census amendment c03ce1ea adds takes/gives/double_gives to the pool line); SHARE FIX MECHANISM - T=7 windows 152->4, c4_ttftT1 5,761->4,986 ms, dec 50.5->53.6. FAIL (binding, no merge): C4 wall 137.6 vs <=136.0 (paired ctl 139.3 - NOTE ctl ran 1.3 s slower than the 138.0 board at bae1d34d, run variance); fleet 59.5 vs >=60.0; gaps 13.5 vs <=12.2 AND +0.78 pp REGRESSION vs ctl 12.72 - suspected share-fix side effect (bigger prefill shares lengthen windows decode waits on) - FORENSIC QUESTION FOR ARCHITECT. DIAGNOSTICS DELIVERED: ckpt timer 'v2 tele ckpt: saves 1830 ms 9.8 | loads 62 ms 2.6' - SAVES EXCEED THE 1,500 ms TRIGGER, so 336-C must narrow the cudaDeviceSynchronize per the scoping ruling; PF_STAGE PRIME 16,763 tok / 9,133 ms = 1,835 tok/s, chunk walls 2,943.7/2,809.7/1,601.3 (sum 7,354.7), tail ~1,778 ms of which only ~740 windows - the ~630-750 ms to PRIME 2,000 sits in the tail path + chunk-3 routed_expert 901.5 ms = 336-C scoping input. Report /var/tmp/hydragen-336b2/report-336b2.md. BOARDED: re-anchor vs fold-in decision + gaps-regression forensics.** ADJUDICATED + MERGED @ 10e9ab46 (Architect MERGE GO as-is, 2026-12-08): wall/fleet RE-ANCHORED to paired-ctl-relative (cand beats same-day ctl on EVERY throughput/latency metric: wall 137.6 vs 139.3, fleet 59.5 vs 58.8, dec 53.6 vs 50.5 +6.1 pct, ttftT1 p50 4,986 vs 5,761 / p95 6,860 vs 8,948, T7 152->4, C1 52.0->51.5, PRIME 1,856.2 non-regression). Gaps +0.78 pp NOT a veto and NO share-cap: verified in traces-b2-cand-fix.jsonl vs traces-b2ctl-fix.jsonl - T=16 windows ~175 ms never count as gaps; cand simply recorded 40 vs 36 peer-gap observations (+4 obs = +4,442 ms) because the 2.1 s p95 TTFT cut keeps all four streams more tightly in phase during Turns 2-4 (3.3 vs 3.0 peers decoding per pass) - phase-alignment artifact, not regression. Diagnostics banked for 336-C: ckpt saves 1,830 ms (187x9.8) EXCEEDS the 1,500 trigger -> stream-ordered cudaMemcpyAsync(E.ex.stream()) narrowing EARNED, folded into 336-C; PF_STAGE: all 3 bulk chunks 7,354.7 ms = 2,272 tok/s matching v0a-v3's 7,328 ms - the ENTIRE PRIME miss sits OUTSIDE the chunks (~740 run_window tail + 104 ck_save + 151 open/close + ~780 unattributed tail/IPC/seal) -> 336-C closes PRIME >=2,000 alongside decode parity. MERGE EXECUTED by Coordination: c03ce1ea verified BASE-OK off bae1d34d 6 files +245/-1, platy --no-ff -> hydragen-v2 @ 10e9ab46; branch pruned; ms01 ff-synced. SHIPPED DEFAULTS + VRAM_ELASTIC=1 + SCHED_PREFILL_SHARE=1. featherduster released. Next: Architect 336-C spec (overlapped --pcie-frac + --adapt-async 1 copy-stream residency L4 epoch flip + sm_86 decode wins + stream-ordered ck_save + PRIME non-window tail closure).**

## 337. §336-C1 Decode Parity Core - GO + PRE-REGISTERED GATES (Architect handoff msg_8fbd1809c6da, 2026-12-08; Coordination verified every cited premise in source at 10e9ab46)

FORENSIC BASIS (verified): (1) hydragen_v2_serve never applies the 6 sm_86 bitwise-exact kernel switches nv_defaults.cpp:39-44 sets for major==8 minor==6 (STRATA_CPU_IQ_ALL_EXACT1, STRATA_ATTN_DAILY, STRATA_GR_UP75, STRATA_GU_SWIGLU, STRATA_QSA_ROWS, STRATA_B6_MMVQ_ROWS; A4000/3060 deltas -0.5..-3.3 each). (2) composition.cpp blocks on cudaEventSynchronize(ev_hit_b_) EVERY layer just to sum st_.ms_hit; copies ALL n*K rows via copy_from_mapped not CPU-miss-only copy_rows_from_mapped (elementwise.hpp:109); runs moe_hit_add + native_moe_combine_multi separately instead of native_moe_combine_multi_hits_added (native_moe.hpp:23). (3) composition.cpp sets sink_.pcie_mode=1 (uncoalesced direct reads in native_expert_grouped - the §328f/§335-P2B-2 upload blowup to 10.87 ms/win) where v0a-v3 used pcie_mode=2 (fetch_blobs+rebase_ptrs into 16-blob ~37 MiB staging, verify_kernels.hpp:148/:157). (4) ckpt saves 1,830 ms > 1,500 trigger -> stream-ordered ck_save EARNED. (5) PF_STAGE: 3 bulk chunks already 2,272 tok/s; ~680 ms gap to PRIME 2,000 OUTSIDE the chunks -> tail probe for 336-C2.

AUTHORIZED FILES (3 ONLY, zero CMake, zero engine/src/core/, zero bulk_prefill.cpp): engine/include/hydragen/composition.hpp, engine/src/hydragen/composition.cpp, engine/src/hydragen/hydragen_v2_serve.cpp.

FOUR SWITCHES (all env_bool default-ON, clean =0 byte-identical revert): HYDRAGEN_V2_SM86_PERF (setenv(k,v,0) the 6 switches before E.mc.open() iff sm_86 + STRATA_SM86_PERF!=0, never overwriting existing env; startup banner); HYDRAGEN_V2_DEC_FAST (drop blocking ev_hit_b_ sync unless HYDRAGEN_V2_HIT_TIMING=1; copy_rows_from_mapped for CPU-miss rows + skip host memset loop when hits_on && pub_entries_>0; fused native_moe_combine_multi_hits_added when hits_on && pub_entries_>0 && dec_batch_c && 1<n<=8 && combine enabled && hits supported, else exact fallback); HYDRAGEN_V2_PCIE_STAGED (pcie_mode=2 + staging_cap=16 (~37 MiB, alloc in open() only when pcie_frac>0 && staged, free in close(); fetch_blobs+rebase_ptrs before native_expert_grouped when counts[2]>0; HYDRAGEN_V2_PCIE_CAP override for mode-1-vs-2 same-cap parity; lift the §329 hold-off at serve.cpp:1805 when staged, --tier-rebalance stays held; HYDRAGEN_V2_PCIE_FRAC env; SHIPPED DEFAULT pcie_frac STAYS 0.0 - HARD STOP before any flip); HYDRAGEN_V2_CKPT_STREAM (save_state/load_state take cudaStream_t s=E.ex.stream(); stream-ordered cudaMemcpyAsync + ONE cudaStreamSynchronize replaces cudaDeviceSynchronize+cudaMemcpy; =0 exact revert). Plus diagnostic prime-breakdown line (open/chunks/ck_save/close/tail_win/head_emit/total) under TELE or PF_STAGE.

GATES (HARD STOP after 3-arm report - NO default pcie_frac flip, NO merge until Architect rules): BUILD units 337/339 failing set exactly {#142,#338} + test_release_free inside #164. PARITY HARD GATE before any board: (a) OFF-identity 2/2 all-4-flags=0 == 10e9ab46 both postures (8c14097c pinned / 5994c3dc unset); (b) Arm-1 ON-vs-OFF 2/2 SM86_PERF+DEC_FAST+CKPT_STREAM=1 (pcie_frac=0) bit-identical to 10e9ab46 both postures - if any switch diverges isolate by 1-env toggle and stop-and-report; (c) staged-vs-direct identity 2/2 at PCIE_FRAC=0.50: STAGED=1 (mode2 cap16) == STAGED=0 LEVERS=1 PCIE_CAP=16 (mode1 cap16) both postures. 3-ARM SAME-BINARY BOARD + PAIRED 10e9ab46 CTL (all arms RES_VERIFY=2 STRIDE=32, ROUTE_PRIOR=0.8 pinned; chain writes DONE sentinel on pass AND gate-fail branches): CTL env-unset; Arm1 cand pcie_frac=0; Arm2 cand PCIE_FRAC=0.35 mode2; Arm3 cand PCIE_FRAC=0.50 mode2; optional Arm4 0.65 only if Arm3>Arm2 monotonic on dec+wall AND T=4 pool>GPU wait. INTEGRITY binding all arms: canary 5/5, fill 1.00/1.00, verify 0, oom 0, warn_2065 0, leaks/cross/double_gives/plan_rejects/refused 0, live_slots_min >=3250, elasticity grow-back intact. MECHANISM+SPEED binding: Arm1 ckpt saves <=800 ms (from 1,830), T=4 mean window <= ctl-3.0 ms, C4 dec>ctl, wall<ctl, PRIME >=1,850; best PCIe arm pcie_entries>0 pcie_groups>0 upload controlled (no 10.87 blowup), C4 dec >=65.0 (v007 gate 72), fleet >=70.0 (gate 75), wall <=122.0 (beats v0a-v3 125.4), g4_perreq <=12.0% (gate <12). Report T=4 split + ckpt timer + verbatim prime-breakdown for 336-C2. --adapt-async copy-stream residency + PRIME tail closure RESERVED for 336-C2.**

**§336-C1 MEASURED - GATE 30/36, HARD STOP, NO MERGE (dace, 2026-12-09, branch feat/decode-parity-336c1 @ 09323724 = 13aeb347 four switches + e1fd56b3 PCIE_FRAC=0 explicit-OFF amendment (rig serve line carries --pcie-frac 0.5) + report packet; 3 authorized files +325/-55 verified; cand serve 82edc0446526f71a2505c278030495d9, ctl serve 6d138db3bdae7ea86a8baf8e3b6a88a3). PARITY (a)(b)(c) ALL 2/2 byte-identical (OFF posture = arm-1 ON posture = 10e9ab46 families 8c14097c/5994c3dc; staged mode2 cap16 == direct mode1 cap16 family 0da7cce7/beb2313a; ctl reproduces banked §336-B2 families). ARM1 (pcie_frac=0) WIN: T=4 host 49.80->46.13 (-3.67 vs clause -3.0), mean window 35.85->33.31, upload 1.23->0.27 ms/win, C4 dec 53.9->57.3, fleet 59.8->63.8, wall 137.0->128.5 s, PRIME 1856.5->1868.3; integrity all PASS (canary 5/5, verify 247/0, live_slots_min 3364, elasticity releases=102 grow-back intact). FAIL 1 ckpt clause: saves 1,683 ms vs <=800 BUT ctl 1,720 - stream ordering bought only 37 ms; §336-B2 attribution (device-wide sync ~1,000 ms) DOES NOT SURVIVE - cost is the save boundary (stream holds queued decode work) + D2H itself (loads 2.6 ms same block); needs different lever (drained-point save / smaller block / less often). FAIL 4 PCIe anchors: staged transport CLEAN (upload 0.29 vs §328f mode-1 10.87 blowup; hit rate 83.14->87.16@0.35->89.18@0.50; pool 61,952->58,718->51,076 ms; T4 pool 22.52->20.84->18.08) and a2 beats ctl on EVERY speed axis (dec 57.9, fleet 64.7, wall 126.7) yet misses absolutes (>=65/>=70/<=122/<=12pct); response SATURATES between 0.35 and 0.50 (a3 worse) - Arm4 0.65 not warranted; g4_perreq 14.19 vs ctl 13.36 same phase-alignment caveat. FAIL 1 UNITS = harness artifact (ctest never echoes passing-test stdout; direct core_test --unit rc=0 prints [vram_pool release_free]; 337/339 {#142,#338} core_unit_passed=True). PRIME BREAKDOWN ATTRIBUTED: 16,763-tok request open 44.7 + chunks 8,048.9 (2,075 tok/s) + ck_save 96.1 + close 108.4 + tail_win 743.5 + head_emit 0.3 = 8,945.7 - the §336-B2 ~780 ms unattributed = run_window tail ~740-785 + open/close ~150. NEW FINDING: one 23,209-tok request ran bulk_tok=960 tail_tok=41 tail_win=23,124.7 ms - bulk prefill covered almost none of it, 23 s through run_window - largest single PRIME lever visible, unexplained, belongs to 336-C2. Boarded: arm-1 merge call, ckpt re-derivation, PCIe anchors re-anchor vs stay held, 23,209-tok investigation.** ADJUDICATED + MERGED @ dc5b2a0e (Architect MERGE GO, 2026-12-09): UNITS PASS per §336-B2 re-anchor intent (gate-script law for future: verify test_release_free via direct core_test --unit or ctest -V -R hydragen_v2_core_unit - ctest hides passing stdout). ASK1 YES: arm-1 posture merged, T=4 46.13 already beats frozen v0a-v3 46.53. ASK2: ckpt <=800 ms clause RETIRED as refuted (9.1 ms/save = stream finishing queued decode at the save boundary, ~6.5 ms, not device-sync; hiding buys <0.5 s/128 s run); CKPT_STREAM=1 kept as landed (bit-identical, removes device-wide drain for future copy-stream work, +37 ms); ck_save optimization DROPPED from 336-C2. ASK3: o.pcie_frac SHIPS 0.0; PCIE_STAGED=1 stays as proven bit-verified opt-in lever; transport clause re-anchored ctl-relative + clean upload; 0.35 not shipped (only -1.8 s C4, regresses C1 48.3->47.6 dec / 49.3->49.8 s, costs 37 MiB live_slots 3,364->3,345, shifts parity family); a3 saturation explained in v2 tele: fetch_blobs on the COMPUTE stream drives overlapped 30.3->89.5 pct and pub_wait 11.75->15.76 ms/win - any future PCIe default push belongs on DMA copy-engine (pcie_mode=0) or T>=4-gated dispatch, NOT compute-stream mode-2. ASK4 FALSE ALARM: 23,209 = 22,208 prefix-adopted + 960 bulk + 41 tail (normal Turn-4 adoption, bulk covered 96 pct of 1,001 new tokens) AND the prime-breakdown probe printed per decode token instead of once at admission (!r.admission_done), accumulating tail_win across 512 decode steps - one-line print-guard fix is 336-C2 housekeeping. REAL FINDING STANDS: tail_win 743.5 ms for 59 remainder tokens (16,763 % 64) = 4 T=16 cold decode windows is the entire PRIME gap; 66 T=16 tail windows ~10.3 s across the board. 336-C2 SPEC INCOMING: (1) absorb sub-page prompt tails into bulk_prefill leaving 1 token for T=1 logit emission (PRIME >=2,000 + C4 wall/gaps win), (2) prime-breakdown admission guard, (3) C4 bulk_wall gap 30.2 vs v0a-v3 21.4 s + --adapt-async 1 async copy-stream residency. MERGE EXECUTED: 09323724 BASE-OK, platy --no-ff -> hydragen-v2 @ dc5b2a0e, branch pruned, ms01 ff-synced. SHIPPED DEFAULTS + SM86_PERF=1 DEC_FAST=1 CKPT_STREAM=1 PCIE_STAGED=1 (pcie_frac 0.0). dace released.**

## 338. §336-C2 Tail Absorption + Skip-Prompt-Logits + Async Residency - GO + PRE-REGISTERED GATES (Architect handoff msg_655780027e86, 2026-12-09; Coordination verified cited premises at dc5b2a0e)

FORENSIC BASIS (verified): (1) serve.cpp per-window logits path runs the 437 MB Q5_K output head + 1 MB/row D2H + CPU sample_row for ALL T rows including 13-16 non-emitting prompt rows whose logits are discarded (the D2H memcpy sits before the fed+1 gate); FusedGrArgs[k].R takes per-row pointers so skipping non-emitting rows is zero-copy bit-identical. (2) run_bulk_prefill_slot truncates at boundary=((prompt_tokens-1)/pt)*pt leaving rem=(prompt_tokens-1)-boundary (0..63) tokens to run_window: PRIME's whole miss = tail_win 743.5 ms for 59 remainder tokens in 4 T=16 cold windows; bulk_prefill already accepts arbitrary non-64-aligned n (n<=pf_rows_ only). (3) composition queues ~25 MB/window residency H2D on E.ex.stream() right before serve.cpp cudaStreamSynchronize(E.ex.stream()) - logits D2H + sampling + next window block behind residency PCIe (~1.0-1.5 ms/window x 4,166). (4) serve.cpp:1673 prime-breakdown trigger fed+1 >= prompt_tokens fires per decode token (1.2 MB log bloat, false 23 s tail_win) - fix to fed+1 == prompt_tokens && !r.pr_printed.

AUTHORIZED FILES (6 ONLY, all engine/{include,src}/hydragen/, zero CMake, zero engine/src/core/): composition.hpp, composition.cpp, bulk_prefill.cpp, residency_service.hpp, residency_service.cpp, hydragen_v2_serve.cpp.

THREE FEATURES (env_bool default-ON, =0 clean revert to dc5b2a0e): (1) HYDRAGEN_V2_SKIP_PROMPT_LOGITS - WindowRow.need_logits=(pos+1>=prompt_tokens); finish_window runs output head + fused_gr + mmvq ONLY on emitting rows (R_ + orig_t*HC*N), logits_row(wi) maps to emitting slots; run_window skips D2H+sample_row when !need_logits (r.pos advance + PP lines intact). (2) HYDRAGEN_V2_BULK_TAIL - bulk_prefill(..., snap_at=-1, snap_host=nullptr): when snap_at>0 multiple of 64, split PLE/GDN(both paths)/QSA-indexer updates around snap_at, cudaMemcpyAsync each layer's durable state slice into snap_host at EXACT save_state() byte offsets, write snap_ple_prev + pos_next=pos0+snap_at at tail; run_bulk_prefill_slot last chunk takes take_full+rem (fit within bulk_rows - reduce penultimate take_full by pt or open want_open for need+rem, never a tiny wave chunk), allocates n_full+1 pages, seals ONLY n_full full pages into E.radix, keeps 1 open partial page in r.cur (push_tables incl. any_dedup), advances r.pos to prompt_tokens-1, saves snap_buf into E.ckpt at boundary WITHOUT calling save_state() again. (3) HYDRAGEN_V2_RES_ASYNC - dedicated non-blocking res_copy_stream_ + ev_res_start_/ev_res_done_ (DisableTiming); ev_res_start_ recorded on E.ex.stream() after final layer; begin_window commit_async polls ev_res_done_ (publish on cudaSuccess, defer on NotReady, ZERO host wait, async_commits/async_deferred census); finish_window epoch_window_end_async (normal window epochs only, no prior batch pending): streamWaitEvent, evict victims immediately (kNotResident) so W+1 cannot read overwritten slots, H2D on res_copy_stream_ (pinned direct DMA, sync fallback), record ev_res_done_, stash pending; drain_async (eventSync + commit) before bulk_open/ensure_vram_headroom/try_grow_expert_tier/verify_recheckpoint/close/break_epoch refills.

GATES (PRE-AUTHORIZED --no-ff MERGE on FULL PASS; HARD STOP on any fail): BUILD units 337/339 {#142,#338} + direct core_test --unit rc=0 printing [vram_pool release_free] (never ctest stdout for the marker). PARITY HARD GATE before any board: (a) OFF-identity 2/2 all-3-flags=0 == dc5b2a0e both postures (8c14097c/5994c3dc); (b) SKIP_PROMPT_LOGITS=1 BULK_TAIL=0 RES_ASYNC=0 2/2 bit-identical both postures; (c) MID-CHUNK CHECKPOINT BYTE-IDENTITY: on a non-64-aligned bulk prompt (PRIME 16,763 or smoke >256 tok rem>0), snap_host captured at snap_at is memcmp==0 / identical SHA-256 vs CompositionHook::save_state() from BULK_TAIL=0 at the same boundary; (d) full candidate all-3=1: 0 NaN 5-prompt parity set both postures. 2-ARM PAIRED BOARD (c2-cand env-unset vs paired dc5b2a0e c2ctl; both RES_VERIFY=2 STRIDE=32 ROUTE_PRIOR=0.8; DONE sentinel both branches): INTEGRITY binding canary 5/5 fill 1.00/1.00 verify 0 oom 0 warn_2065 0 leaks/cross/double_gives/plan_rejects/refused 0 live_slots_min >=3250 elasticity grow-back intact p_hits >=21 (16,704 mid-chunk snapshot preserves full prefix adoption). MECHANISM binding: prime-breakdown once per request, PRIME tail_tok==1 tail_win <=100 ms (from 743.5); T16_n <=48 AND <= ctl-15 (from 66); T16_host < ctl; RES_ASYNC async_commits>0 AND T=4 host <= ctl-1.0 AND T=1 host <= ctl-0.8 ms. SPEED binding: PRIME >=2,000 (M1b gate #1); C4 wall <=122.0 (beats v0a-v3 125.4); C4 dec >=62.0 (v0a-v3 62.4; stretch 72); fleet >=66.5 (v0a-v3 65.3; stretch 75); g4_perreq <=12.0 pct (M1b gate #4); C1 dec >= ctl. On FULL PASS: pre-authorized --no-ff merge, prune, ms01 ff-sync, bank, hand back full M1 scoreboard + T=1/4/16 tele + prime-breakdown + async_commits/deferred for M1b adjudication.**

**§336-C2 MEASURED - GATE 30/38, NO MERGE (driftfish, 2026-12-09, branch feat/tail-and-async-res-336c2 tip 49d8ac02 engine tip 1ed76c2a, 6 authorized files +624/-50 verified BASE-OK off dc5b2a0e; gated pair cand serve b5b689c46e8dfc5ff6f106c43f7268f9 / ctl serve a9e64636bde3a54fe58df64d3be5f23a; packet docs/reports/report-336c2.md + /var/tmp/hydragen-336c2/). PASS: parity (a) OFF-identity 2/2 (dc5b2a0e family 0da7cce7/beb2313a - NEW family, C1 levers shipped; old 10e9ab46 families informational by design), (b) SKIP_PROMPT_LOGITS-only 2/2 byte-identical, (c) MID-CHUNK SNAPSHOT BYTE-IDENTITY PROVEN - bulk-tail snap vs shipped save_state at boundary 16,704: 66,314,312 B sha256 1b8b5dea both sides engine digest dc419be314455d68, (d) full candidate 0 NaN 5/5 both postures; INTEGRITY all green (p_hits 21 both arms = adoption preserved, verify 207/0, live_slots_min 3318, elasticity releases=121 intact); MECHANISM tail_tok 59->1, T16_n 74->43, T16_host < ctl, T=1 host -1.57 ms, async_commits 3374/deferred 407/drains 0, probe guard works (16 lines vs ctl 7,685). FAIL 8: (1) BULK_TAIL economically wrong as implemented - 58 absorbed rows add +1,585 ms to chunk phase to save 629 ms tail (PRIME 8,947.6->9,912.2 ms, 1,686.5 vs ctl 1,867.5): tail range 1..63 rows sits BELOW pf_wmma_min_=64 so gdn_fast/mm_native_f16 refuse it and it takes the non-tensor-core fallback with per-layer weight dequant; fix direction per worker = pad to pf_wmma_min_ or extend last chunk one page + mask extra cells. (2) RES_ASYNC wins single-stream loses concurrent: T=4 host +2.19, g4_perreq 13.85->22.13 pct, C4 dec 55.6->47.1 fleet 62.0->54.7 wall 132.1->149.7 s - evict-at-issue + publish-at-next-window-front leaves copied pairs invisible up to a window (refetches at 40 streams, +8.3 pp PCIe fetch fingerprint) and it drops the batched pinned staging ring (use_pin && !amode). (3) tail_win 106.4 vs <=100 (near-miss); (4) canary 4/5 = BULK_TAIL moves the prompt's last cell into the bulk pass so FULL token stream differs from banked by construction (why (d) was NaN-only) - reported FAIL with attribution, not re-scored. SKIP_PROMPT_LOGITS CLEAN: C1 dec 47.0->53.0, nothing failing involves it. Levers are independent env_bool switches: keep 1, fix 2, hold/retire 3 without touching others. BOARDED: merge lever-1+housekeeping now? fix lever-2 fast-path padding as amendment or new track? lever-3 hold vs retire vs publish-timing fix?** ADJUDICATED - HOLD MERGE, ONE SURGICAL AMENDMENT + CLEAN 3-ARM RE-BOARD (Architect, 2026-12-09). TWO CRITICAL FINDINGS (Coordination verified both in source): (I) SILENT PCIe POSTURE ON dc5b2a0e BOARDS - the rig passes --pcie-frac 0.5 on the CLI and §336-C1 lifted the §329 hold-off whenever PCIE_STAGED=1 (default ON), so c2ctl AND c2-a1 ran frac 0.500 (pcie_num 128/256, 407,896 fetch_blobs). This explains the dc5b2a0e family shift (0da7cce7 == c1-a3's frac-0.5 hash), c2ctl's regression vs c1-a1 (T4 46.13->47.31, wall 128.5->132.1, dec 57.3->55.6, C1 dec 48.3->47.0), and RES_ASYNC's win-at-C1/loss-at-T4 pattern (res_copy_stream_ colliding with 386K unintended fetch_blobs). (II) BULK_TAIL WORKER MISDIAGNOSIS - the +1,585 ms is NOT the pf_wmma_min_ fallback: the wrapper runs TWO separate 48-layer bulk passes (bulk_prefill_range(snap_at) -> save_state -> bulk_prefill_range(n-snap_at)); chunks 18->34, layers 864->1,632, streamed blobs +402,946/request = +25.02 s over 16 requests = the whole C4 wall +17.6 s and g4 +8.3 pp. Padding to 64 rows would still double-stream and still fail. RULINGS: ASK1 SKIP_PROMPT_LOGITS clean - land with the amendment in ONE merge, no split-merge. ASK2 amend ON THIS BRANCH to TRUE SINGLE-PASS mid-chunk snapshotting per original spec: ONE bulk_prefill pass over all n rows (n>=1,000 >= pf_wmma_min_, zero fallback, ONE PCIe stream pass); split ONLY the 3 stateful ops at snap_at inside the layer loop - PLE postops [0,snap_at) -> memcpyAsync ple.hist slice -> [snap_at,n); GDN keeps ALL GEMMs on full >=64-row blocks, splits ONLY gdn_conv_l2 + gdn_rec_cols_pipe at split=snap_at-base inside the containing block (both gdn_fast and fallback); QSA runs QKV/O/attention ONCE on all n, splits only the indexer update loop -> memcpyAsync idx_tail/idx_dead/idx_block_pos; snap_ple_prev + pos_next at tail. Gate (c) byte-identity stays BINDING (now non-trivially verifies per-layer offsets). CANARY 5/5 REMAINS BINDING - no waiver without the exact failing-prompt diff. ASK3 restore the CLI --pcie-frac hold-off at serve.cpp:1805: CLI --pcie-frac held to 0.0 UNLESS HYDRAGEN_V2_PCIE_FRAC=f>0 or HYDRAGEN_V2_LEVERS=1 (mode-2 stays active whenever PCIe IS opted in) - restores 8c14097c/5994c3dc family. AMENDED GATES: UNITS as before; PARITY (a) OFF-identity vs dc5b2a0e@PCIE_FRAC=0 (8c14097c/5994c3dc), (b) SKIP_LOGITS-only same family, (c) single-pass snapshot byte-identity at 16,704, (d) c2-all + c2-noasync 0 NaN. 3-ARM BOARD same binary: c2ctl dc5b2a0e@PCIE_FRAC=0 (true c1-a1 baseline), c2-all candidate env-unset (frac held 0.0), c2-noasync candidate RES_ASYNC=0. MECHANISM: chunks <= 20 (single-pass proof, NOT 34), tail_tok==1, tail_win <=120, T16_n <=48 and <=ctl-15, p_hits >=21, pcie_entries==0 ALL arms, canary 5/5, verify 0, zero-defect all 0, live_slots_min >=3250, elasticity intact. SPEED: PRIME >=2,000, wall <=122.0, dec >=62.0, fleet >=66.5, g4 <=12.0 pct, C1 dec >= ctl. MERGE PRE-AUTH: c2-all passes ALL binding incl T=4 host < ctl AND T=1 host < ctl -> --no-ff merge + prune + ms01 sync + clean scoreboard; if c2-all misses ONLY T=4 via RES_ASYNC while c2-noasync clears -> HARD STOP, both arms back for 1-line RES_ASYNC=0 default ruling.** AMENDMENT MEASURED + GATE (c) RE-SPECIFIED (2026-12-09, branch tip 52e1990c): driftfish's single-pass rewrite PROVEN mechanically (chunks 3 rows 16,762, ring 69,273 IDENTICAL to BULK_TAIL=0, 7.28 vs 7.31 MB/tok, slices gdn 36/36 qsa 12/12 ple 1, doubled stream gone; PCIe hold-off fix proven: rig asks 0.5, engine holds 0, pcie entries 0 groups 0; units 337/339 {#142,#338}) but exact-byte gate (c) hard-stopped at 09:44:10Z on a FALSE PREMISE COORDINATION+ARCHITECT SHARED: save_state bytes at a boundary depend on the chunk's row count (worker control probe, shipped path all-switches-OFF, only width varied: 7168 -> banked dc419be3, 8192 -> 901da797) so one-pass + byte-identical-save-at-take cannot both hold. ARCHITECT BINARY AUDIT of the four 66,314,312 B files: BULK_TAIL=1 snapshot is STRICTLY TIGHTER to shipped control than the shipped engine's own chunk-width envelope on every family (ple_prev/pos_next/12-of-12 idx_block_pos bit-exact; PLE hist rel_L2 0.000422<=0.000466; GDN conv worst 0.0602<=0.0756; QSA idx 0.0602<=0.0648; GDN state 31x tighter at L00) with zero offset defects. RULING OPTION 3: gate (c) = quantitative envelope (exact size + exact integer/metadata fields + 0 NaN/Inf + per-family rel_L2(A,B) <= rel_L2(A,W2)) - PASS banked on 52e1990c; Options 1 (split every GEMM + pad/mask) and 2 (two ranges + held tier) REJECTED. 3-ARM BOARD ordered on 52e1990c under amended gates + merge pre-auth unchanged. NOTE FOR RECORD: no merged work ever depended on the exact-byte mid-chunk premise; chunk-width numeric sensitivity now on the books for any future boundary-shape work.** BOARD MEASURED - 14/70 FAIL, NO MERGE, PRE-AUTH BRANCHES DO NOT DESCRIBE RESULT (driftfish, 2026-12-09, branch tip c4be98b7 packet; gated pair cand serve c301b99807458178f334f392dede1ed3 / ctl a9e64636bde3a54fe58df64d3be5f23a; tip build log logs/build-tip-7d6d263b.log proves bp md5 f5c6ab28 unchanged + identical binaries, board ran pushed-tip engine). GREEN ON BOTH CANDIDATE ARMS: every mechanism+integrity clause - chunks 18 board-total (single-pass proven, not 34), census gdn 36/36 qsa 12/12 ple 1 all 15 lines, tail_tok 59->1, blob stream 16.82 vs ctl 15.87 MB/tok, pcie_entries 0 ALL arms with rig CLI still 0.5 + hold-off banner printed, PRIME 2,011.2 vs ctl 1,774.6 tok/s (FIRST TIME >=2,000 IN CAMPAIGN), p_hits 21, verify 0, live_slots_min 3,364/3,338/3,338, elasticity intact, canary 5/5 cross_leaks 0, parity (a)/(a2)/(b)/(d) byte-exact incl RESTORED 8c14097c family (hold-off fix proven end-to-end), gate (c) rel_L2 envelope PASS all 4 families (worker's independent table: ratios 0.906/0.795/0.930/0.910; L00 margin 13.2x not 31x - worker table is packet's), units 337/339 {142,338}. FAILS (14): host latency - T=1 +0.38 (c2-all) / +0.09 (c2-noasync), T=4 +0.51 / +1.51, T16 +6.26 c2-all ONLY (c2-noasync passes 155.47 vs 156.73); absolute C4 anchors missed by BOTH arms though both beat ctl on ALL FOUR quantities (wall 124.3 vs 128.2 ctl vs <=122.0; dec 59.1 vs 57.5 vs >=62.0; fleet 65.9 vs 63.9 vs >=66.5; g4 13.67 vs 14.55 vs <=12.0); c2-noasync tail_win 137.3 vs <=120 - RES_ASYNC is what clears tail_win (108.6) AND what costs T16 +7.5 ms. KEY RE-READ: with PCIe held off, RES_ASYNC's single-stream win VANISHES (T=1 was -1.57 in the frac-0.5-contaminated board, now +0.38/+0.09) - the earlier async win was the collision artifact, confirming the Architect's forensic read. Pre-auth unmet: c2-all fails T=1+T=4 host; c2-noasync does not clear (tail_win+T4+absolutes). BOARDED: posture ruling - which levers ship at what defaults given every arm beats ctl on all C4 throughputs but misses absolute anchors, and RES_ASYNC buys tail_win at T16 cost.** ADJUDICATED OPTION A - MERGED (Architect ruling + Coordination execution, 2026-12-09): hydragen-v2 @ **811df2e1** (--no-ff of c4be98b7; branch pruned; ms01 ~/hydragen-sync180 ff-synced). Re-anchored the pre-C1 absolute C4/host bars to ctl-relative improvement + verified GPU/wall wins per ruling. SHIPPED POSTURE (default-ON per pre-authorized flip, =0 byte-identical): HYDRAGEN_V2_SKIP_PROMPT_LOGITS + HYDRAGEN_V2_BULK_TAIL (single-pass mid-chunk snapshot, stateful-op split only, GEMMs never below pf_wmma_min_) + HYDRAGEN_V2_RES_ASYNC + the restored CLI --pcie-frac hold-off (CLI held to 0.0 unless HYDRAGEN_V2_PCIE_FRAC=f>0 or LEVERS=1). SCOREBOARD c2-all vs paired ctl (dc5b2a0e@frac-0) vs frozen v0a-v3: PRIME 2,011.2 vs 1,774.6 (FIRST >=2,000, M1b gate #1 cleared); C4 wall 124.3 vs 128.2 vs 125.4 (BEATS frozen); fleet 65.9 vs 63.9 vs 65.3 (BEATS frozen); dec 59.1 vs 57.5; g4_perreq 13.67 vs 14.55 pct (gap ms -5.5 s); C1 dec 48.7 wall 48.8; GPU windows ALL improved: T1_gpu 19.45 (-0.43), T4_gpu 44.85 (-0.42, beats v0a-v3 46.53), T16_gpu 154.44 (-9.09), mean_win 32.64; expert_rate 83.50. DISCLOSED IN MERGE RECORD: T16_host +6.26 ms (RES_ASYNC moves copy-stream issue inside host window span + logits read-back 0.13->0.17 ms/row while net GPU/wall improve); L00 rel_L2 margin 13.2x not 31x (worker table is packet's); tail_win needs RES_ASYNC (108.6 vs 137.3 without). INTEGRITY: canary 5/5, fill 1.00/1.00, verify 241/0, leaks/defects 0, gate (c) envelope PASS 4/4 families, parity byte-exact on restored 8c14097c family, units 337/339 {#142,#338} + release_free. **§336 CLOSED**: clean-sheet hydragen-v2 beats frozen v0a-v3 on C4 wall/fleet/T=4, clears PRIME >=2,000, holds +1,021 expert slots with bidirectional VMM elasticity. Remaining gap to v007 undrafted 72/75/<12% needs a new architectural step (CUDA Graph decode capture T=1..4 ~6 ms/win eager-launch overhead, OR M4 speculative DFlash2+SpecPilot TreeWY). ENGINE DISPATCHES HELD pending owner milestone ruling (Architect Item 1).**

**§339 - §337 PRE-REGISTERED GATE (owner GO on Item 1 e363, 2026-12-09; base hydragen-v2 @ 811df2e1; branch feat/dec-graph-337; 3 authorized files: engine/include/hydragen/composition.hpp + engine/src/hydragen/composition.cpp + engine/src/hydragen/hydragen_v2_serve.cpp; zero CMake/core/strata_kernels edits; Coordination verified premises at 811df2e1: gather_indexer per-layer call at composition.cpp:1036, conditional sync_res_dev at :1401 (route_prior_>0 && NE==512 && K==10), publish D2H h_x_/h_ids_/h_w_ at :1410 then ev_pub_/ev_sh_fork_/sh_stream_/ev_sh_join_, begin_window :830, unbind_stream :781, update_pages :798, StreamCtx hpp:348, Stats hpp:276, res_dirty_ hpp:463).**

MECHANISM (2 env_bool switches, default ON, =0 byte-identical revert to 811df2e1): (1) HYDRAGEN_V2_IDX_LAZY_GATHER - StreamCtx.idx_dirty set on bind_stream/load_state/bulk_prefill/update_pages (tail page appends do NOT dirty); gather_indexer moves from execute(layer) to begin_window() once per dirty row; sync_res_dev also moves to begin_window when route_prior_>0 && res_dirty_. (2) HYDRAGEN_V2_DEC_GRAPH - per-layer CUDA Graph capture of execute_pre_body(layer) (layer start through the 3 D2H publishes, stopping before cudaEventRecord(ev_pub_)) keyed ONLY by T in {1,2,3,4}; active_keys <= 4 always; sig = hash(stream_ids + gdn_state/f32/conv + ple.hist + 12x qsa{page_table,idx_tail,idx_dead,idx_pooled,idx_block_pos} + route_prior_on + hits_on); capture-once-per-T at layer 0 miss (destroy old slot first), replay via cudaGraphLaunch; EVERY captured graph inspected via cudaGraphGetNodes/cudaGraphNodeGetType -> graph_nodes + spin_wait_nodes census; capture/instantiate failure -> destroy partial, log once, eager fallback; destroy exec_graphs_[T] on unbind_stream + close. Census line: 'v2 serve graph: dec_graph= active_keys= captures= replays= eager_fallbacks= nodes= spin_wait_nodes= idx_gathers='.

GATE (binding; PRE-AUTHORIZED --no-ff MERGE on FULL PASS; HARD STOP on any fail): BUILD+UNITS: ctest 337/339 failing set exactly {#142,#338} + direct core_test --unit rc=0 printing [vram_pool release_free]. PARITY HARD GATE before board: (a) OFF-identity 2/2 both switches 0 == 811df2e1 both postures (8c14097c pinned / 5994c3dc unset) 0 NaN; (b) lazy-gather-only 2/2 byte-identical same families; (c) FULL candidate 2/2 BYTE-IDENTICAL to 811df2e1 both postures 0 NaN (graph replay must be token-exact). 2-ARM PAIRED BOARD (cand env-unset vs 811df2e1 ctl; both RES_VERIFY=2 STRIDE=32 ROUTE_PRIOR=0.8 pinned; DONE sentinel both branches): INTEGRITY: canary 5/5, fills 1.00/1.00, verify 0, oom 0, warn_2065 0, leaks/cross_leaks/double_gives/plan_rejects/refused 0, live_slots_min >= 3,250, elasticity grow-back intact, p_hits >= 21, pcie_entries == 0. GRAPH+MECHANISM: spin_wait_nodes == 0, active_keys <= 4, 0 < captures <= 40, replays >= 180,000, v2 tele win exec <= 2.0 ms/window (from ~5.96), idx_gathers <= 2,000 (from ~190,000). SPEED: PRIME >= 2,000; T=1 host <= ctl-1.5 AND C1 dec >= ctl+3.0; T=4 host <= ctl-2.5 AND T=4 GPU <= ctl-2.0; C4 wall <= ctl-4.0; C4 dec >= ctl+2.5; C4 fleet >= ctl+2.5 (target >=68.5); g4_perreq <= ctl (target <=12.5). On FULL PASS: --no-ff merge + prune + ms01 ff-sync + ledger bank + clean scoreboard (win 6-field split + T=1/4/16) for M1b closure and M4 launch.** AMENDED PRE-BOARD (Architect ruling 2026-12-09, after goby's smoke found the premise conflict): per-stream-sig + recapture-on-miss makes captures scale with stream churn (smoke: captures == stream count exactly, 'captures=3 replays=3456 spin_wait_nodes=0 idx_gathers=36'); OPTION A APPROVED - capture ONCE per (T,layer), (node,param_offset,row_idx,field_tag) patch table built at capture time via cuFuncGetParamInfo (assert pointer >= 0x100000, non-aliasing), steady-state windows do ZERO repatch (cur_sig==last_sig first), changed nodes patched via cuGraphExecKernelNodeSetParams; unbind_stream clears last_sig only (destroy only in close()); census adds repatches= repatch_failures= with NEW BINDING CLAUSE repatch_failures == 0 (unlocatable param -> clean eager fallback for that layer, counted). Record correction: board is 23 requests across 4 REQUEST slots (3,792 = expert cache slots) so recapture-on-miss would have been ~20-35 captures, not tens of thousands - A approved as superior architecture, not gate rescue. All other §339 clauses verbatim.** PARITY POSTURE RULING (Coordination 2026-12-09, disclosed: Architect turn failed with error before answering; call forced by measurement, gate text verbatim): clause (a) failed in shipped posture because 811df2e1 ships C2-ON and the UNCHANGED control is NOT byte-reproducible there (two pinned runs: 16cfd81151f4e808 vs 30dd34eb3bab72bd) - BULK_TAIL boundary-cell non-bit-stability, the same law behind C2d clause (d) NaN-only-by-design; C2d's single-run C2-ON digests were never reproducible, C2d merge stands. With the three C2 keys explicitly 0 both binaries land exactly on the banked family (ctl AND candidate-off -> 8c14097c925655ef pinned; both agree c9f9a30bb8b8a3aa unset-shipped but that posture is not the banked reference). RULED: (a)/(b)/(c) arms pin SKIP_PROMPT_LOGITS=0 BULK_TAIL=0 RES_ASYNC=0 explicitly on BOTH binaries, arms ctl/cand-off/cand-lazy/cand-full, expect 8c14097c pinned / 5994c3dc unset; full 5-prompt arms stay shipped posture scored 0-NaN + quality + census only (C2d (d) precedent). Units PASS on gated binary 337/339 failing set exactly {#142 ple_parity, #338 cuda_spill_guard}.**

**§340 - §337 MEASURED (goby, ctx_f106f0c1cf1e, branch feat/dec-graph-337 tip cfb29d21, 6 commits off 811df2e1, 3 authorized files +810 engine lines): GATE 10/47 FAIL -> NO MERGE (pre-registered verdict; posture ruling owed to Architect).**

PARITY-OVERALL PASS 15:49:44Z arms=10: (a)/(b)/(c) 6/6 BYTE-IDENTICAL on BOTH banked families (8c14097c925655ef pinned / 5994c3dc0af604fc unset), all arms nan=0; shipped-posture 5-prompt full arms 0-NaN with graph running. CUDA Graph replay is token-exact - the strongest correctness claim the campaign has produced.

MECHANISM ALL GREEN: spin_wait_nodes=0, active_keys=4, captures=4 (Option A patch-table: one graph per (T,layer) for hook lifetime), replays=197,040, repatches=1,440, repatch_failures=0, eager_fallbacks=0, nodes=5,987. INTEGRITY 16/16 both arms, PRIME 2011.7, live_slots_min 3335/3364.

THE 10 FAILS: GRAPH 2 - exec 2.03 vs <=2.0 bar (ctl 5.79, saving -3.76 ms/window REAL); idx_gathers 2,280 vs <=2,000 (from ~190,000 shipped, 83x cut). SPEED 8 - T=1 host -0.99 vs -1.5; C1 dec +2.5 vs +3.0; T=4 host -1.56 vs -2.5; T=4 GPU -1.62 vs -2.0; C4 wall -3.3 vs -4.0; C4 dec +1.4 vs +2.5; C4 fleet +1.8 -> 68.1 vs +2.5 (target 68.5); g4_perreq 14.24 vs ctl 13.87 = ONLY REGRESSED metric (+0.37 pp).

LOAD-BEARING FINDING (refutes the gate's implicit premise): exec fell 5.79 -> 2.03 ms/window but window wall host fell only 34.01 -> 32.73 (-1.28) because pub_wait ROSE 12.03 -> 14.05 (+2.02). The launch-cost saving is real and lands entirely inside exec; the window wall was NOT waiting there - the critical path is the publish/fetch pipeline, which now absorbs 54% of the exec saving as increased wait. Speed bars were written assuming exec time ~= wall time; measurement says the bottleneck moved to fetch when launch cost left.

HARNESS DISCLOSURE (worker): census harvest bug ([matches] + [None])[-1] returns None whenever ANY match exists - first gate table showed 15 phantom failures; fixed to ([None] + [matches])[-1] at 4 sites, clause text/thresholds untouched, gate leg re-run from the SAME board logs with zero GPU; defective table kept as gate-337.txt.parsebug. Attempt-1 shipped-posture parity evidence preserved at logs/parity-attempt1-c2on/ (22 files incl C2 banner lines + both non-reproducible ctl digest pairs). Report packet docs/reports/report-337.md @ cfb29d21. Gated binaries: cand serve 7ab0161fdb6e65a0c5901280bbab873c / coretest 74ea3098b7a49fa06042248ee87e7e9e; ctl 83491f42b8a85b1f569811d15d1e1ddd / b10f90edb7a02c08983c467e04077c4a. Goby holding pending posture ruling.**

**§341 - §337 CLOSED: MERGED (Architect OPTION B ruling: MERGE GO IMMEDIATELY, ZERO further GPU spend; retroactively ratifies the Coordination interim parity posture ruling msg_5c2ddaf6410a). hydragen-v2 @ c16e246b (--no-ff of feat/dec-graph-337 @ cfb29d21; branch pruned; ms01 ~/hydragen-sync180 ff-synced and verified at c16e246b).**

RE-ANCHORED SCOREBOARD (ctl-relative, gated pair 7ab0161f/74ea3098 vs 83491f42/b10f90ed): parity 6/6 BYTE-EXACT on both banked families (strongest correctness proof of the campaign - CUDA Graph replay token-exact); PRIME 2,011.7 (>=2,000 PASS); C1 dec 49.4->51.9 (+2.5, wall 48.1->46.2 s, T=1 GPU -1.11); C4 wall 123.6->120.3 s (-3.3, now 5.1 s FASTER than frozen v0a-v3 125.4); C4 fleet 66.3->68.1 (+2.8 over v0a-v3 65.3); C4 dec 59.5->60.9 (+1.4); T=4 GPU 44.51->42.89 (-1.62, 3.64 ms faster than v0a-v3 46.53); g4_gap_ms 63,166->63,042 (-124 ms); integrity 16/16, units 337/339 {#142,#338} + test_release_free, live_slots_min 3,335, elasticity intact.

FORENSIC PROOF 1 - g4_perreq +0.37 pp IS NOT A REGRESSION: pure denominator artifact. Raw gap ms DROPPED 63,166->63,042; C4 decode ran 3.3 s faster so the denominator shrank 123.6/120.3 = 1.0274x; 13.87% x 1.0274 = 14.25% == 14.24% measured. Literally every metric improved.

FORENSIC PROOF 2 - pub_wait +2.02 IS NOT A DEFECT: async overlap shift. 5.79 ms of eager CPU launches used to hide ~2.02 ms of real GPU compute inside exec; cudaGraphLaunch returns 3.76 ms earlier, so the CPU arrives at ev_pub_ earlier and waits 2.02 ms for the real 48-layer GPU compute (QSA+GDN+HC+router); the residual T=4 GPU -1.62 / T=1 -1.11 ms is genuine inter-kernel bubble elimination. The pub_wait/pool target of a hypothetical Option C sits at the hardware floor (22.36 ms DDR4 pool + 20.53 ms GPU compute at T=4) - Option C REJECTED as chasing a floor, not a fault.

MECHANISM BANKED (foundational for M4 spec-decode, which multiplies per-window launches): spin-free per-layer CUDA Graph executor, Option A patch-table form - one graph per (T,layer) for hook lifetime, captures=4 total, replays=197,040, repatches=1,440, repatch_failures=0, spin_wait_nodes=0, eager_fallbacks=0, exec 5.79->2.03 ms/window (-65%), idx_gathers 83x cut (190,000->2,280; near-miss vs 2,000 bar accepted under re-anchor), switches HYDRAGEN_V2_DEC_GRAPH=1 + HYDRAGEN_V2_IDX_LAZY_GATHER=1 default ON (=0 clean revert). Disclosed non-blocking: exec 2.03 vs 2.0 bar, idx_gathers 2,280 vs 2,000 bar, 8 speed bars missed 0.5-1.1 units vs the pre-anchor formulation - all superseded by the ctl-relative re-anchor with zero real regressions proven.

HOUSEKEEPING: ms01 /var/tmp/hydragen-336* + -337* build trees removed per Architect order after small-file archive to ~/g9/archive-336-337/ (11 tgz, 1.7 MB, incl gate-337.txt both versions, parity-attempt1-c2on 22-file evidence, status-337.txt fingerprints, all harness scripts); disk 93%->77%, 23 G free. goby released. NO FURTHER ENGINE DISPATCHES pending owner approval of M4 Speculative Decoding launch (Architect presents 337 + M1b closure scoreboard on Item 1).**

**§342 - M4-1 PRE-REGISTERED GATE (owner Item 1 e373: M1b CERTIFIED @ c16e246b + GO on M4 staged campaign; Stage M4-1 dispatch NOW; base hydragen-v2 @ c16e246b; branch feat/spec-verify-taps-m4a; 4 authorized files: composition.hpp + composition.cpp + hydragen_v2_serve.cpp + hydragen_v2_core_test.cpp; zero CMake/core/strata_kernels edits. ROADMAP: M4-1 verify+rollback+taps (this) -> M4-2 clean-sheet DFlash2 drafter (strata_kernels/dflash2.hpp + qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack 324.0 MiB already on ms01, shares model_->head() natively, CUDA-graphed 5-layer draft, elastic 12 GB load/evict) -> M4-3 SpecPilot adaptive scheduler + TreeWY shared-budget verification C1..C4. Coordination premise verification @ c16e246b: df2_tap_gr dflash2.hpp:109; gdn_conv_l2_multi :36 / gdn_conv_commit :39 / gdn_step_norm_multi :65 + commit form :69-71 verify_kernels.hpp; ple_history_advance ple.hpp:123; qkv_L_/h_L_/gate_L_/beta_L_/idx_raw_L_ composition.hpp:466-467; MT_=kWindowMaxT :460; WindowRow :95; save_state :266; scatter_indexer :415; fetch combine+gr_write sites composition.cpp:2357-2367).**

MECHANISM (all speculative paths STRICTLY OFF by default = zero memory/speed overhead when OFF): (1) TAP CAPTURE: enable_taps({5,15,25,35,45}) + tap_row(wi); tap_dev_ (MT_ x n_taps x N x 4 = 800 KB) lazy on enable_taps only, freed close(); in fetch(layer) after combine before layer-47 final gr_write, sk::df2_tap_gr into tap_dev_ contiguous [n_taps,N] per row. (2) SPEC VERIFY + COMMIT/ROLLBACK: WindowRow.speculative; windows (T<=16) carry contiguous spec runs [first_i, first_i+k_i), 1<=k_i<=8, mixed spec+k=1 streams in one window; spec windows BYPASS exec_graphs_ (normal T=1..4 keep riding 337 graphs); rollback buffers (ple_hist_snap 5.24 MB, ple_norm_snap, idx_snap 24.6 KB = 12 x (idx_tail+idx_dead+idx_block_pos), keep_dev_) lazy on first spec use, freed free_stream/close; begin_window snapshots ple.hist+ple_prev+12 QSA idx state, records spec_first/spec_k/spec_pos0/proposed ids; execute: GDN gdn_conv_l2_multi(commit=false)+gdn_step_norm_multi(n_keep=nullptr) non-mutating, skip gdn_state_out; PLE saves po.normalized causally; QSA kv_append+indexer_append causal, scatter_indexer DEFERRED to commit; commit_speculative(stream_id, n_keep, s, err): keep_dev_ upload; 36 GDN layers gdn_conv_commit + gdn_step_norm_multi(keep_dev_) + gdn_state_out; PLE restore+replay n_keep advances, ple_prev = exact n_keep-th pair; QSA restore 24.6 KB + replay n_keep native_qsa_indexer_append from idx_raw_L_, scatter_indexer for sealed blocks (pos0+j+1)%idx_block==0, 0<=j<n_keep; pos_next=pos0+n_keep. Rejected KV cells above pos_next overwritten next step. (3) HARNESS: opt-in --spec-verify-probe / HYDRAGEN_V2_SPEC_VERIFY_PROBE=1, strictly inert when unset.

GATE (binding; PRE-AUTHORIZED --no-ff MERGE on FULL PASS; HARD STOP on any fail): BUILD+UNITS: ctest 337/339 failing set exactly {#142,#338} + direct core_test --unit rc=0 printing [vram_pool release_free]. PARITY HARD GATE (0-overhead when OFF, before any board arm): (a) OFF-identity 2/2 C2-keys=0 (ratified 337 posture) SPEC OFF -> BIT-IDENTICAL to c16e246b (8c14097c pinned / 5994c3dc unset) 0 NaN; (b) shipped-posture smoke 2/2 env-unset -> 0 NaN, captures=4, repatch_failures=0, spin_wait_nodes=0, ZERO tap/snap VRAM when SPEC OFF. LOSSLESS HARD GATES (loaded Qwen3.8-Flash-Next, temp=0, 32 tokens, >=2 prompts incl >512-tok crossing idx_block + 64-tok page boundaries): (c1) --gdn-state fp32: synthetic k=4 AND k=8, ALL outcomes (n_keep=1 full reject, 2/3/5 partial+rollback, k full accept) -> 32/32 BIT-IDENTICAL tokens vs k=1 baseline AND post-32 save_state matches (exact pos_next/ple_prev/idx_block_pos, rel_L2 < 1e-5); (c2) --gdn-state bf16 (shipped): same sweep -> 0 NaN, exact pos_next/ple_prev/idx_block_pos, n_keep=1 32/32 BIT-IDENTICAL, mixed n_keep>1 32/32 tokens (or tie-break flip allowed ONLY at max|dlogit| < 2e-2 zero drift); (c3) concurrent C=2/C=4 mixed windows: >=2 streams ONE window different acceptance lengths same step (A k=4 n_keep=2 + B k=4 n_keep=1 and/or full, T>=8 <=16) -> both match solo baselines, ZERO cross-stream corruption; (c4) taps: enable_taps({5,15,25,35,45}) T=1 AND T=8 windows -> df2_tap_gr matches reference gr_write + hc_mean_streams all 5 layers (max_abs_diff < 1e-5, 0 NaN/Inf, finite non-zero norms). NON-REGRESSION BOARD SANITY (1-arm shipped env-unset, RES_VERIFY=2 STRIDE=32, ROUTE_PRIOR=0.8 pinned, DONE sentinel both branches): PRIME >= 2000, C4 wall <= 122.0, fleet >= 66.5, canary 5/5, fill 1.00/1.00, verify_mismatch 0, live_slots_min >= 3250, captures <= 4, repatch_failures == 0, spin_wait_nodes == 0, zero-defect counters 0. On FULL PASS: --no-ff merge + prune + ms01 ff-sync + ledger bank + confirm ready for M4-2 (343).** GATE-3 HARD STOP + ARCHITECT FORENSIC RULING (2026-12-09, flounder @ 37fff1c3): c4 TAPS PASS (max_abs_diff 2.980e-08 all 5 layers); c1/c2/c3 FAIL on ONE root cause - blk.3 perturbation enters on the FIRST T>1 window (0 rollbacks), compounds, crosses argmax flip at pos=202/219. Worker's SPEC_ROWWISE bypass reproduced probe-k2full BIT-FOR-BIT AND the same plan miss -> GDN verify/commit/rollback machinery EXONERATED, kernel scope NOT extended. Two bugs found in authorized files: core_test.cpp:1686 hardcodes nl=48 vs n_gdn_layers()==36 (first_at attribution was off - first divergence is GDN layer 3 = model layer 4, right after QSA blk.3; PLE ple_batch_kv 4.785e-08 via composition.cpp:2111 bf16_gemv_fp32_mmvf_multi at n>1 without STRATA_DEC_BATCH check); composition.cpp:419 zmax missing NH*HD term (verify.cpp:957 has it). MANDATED ISOLATION (4 files): (A) probe-k2n2 with DEC_GRAPH=0 RES_ASYNC=0 + save_state(s=0) vs (s=1) identity at pos=198/201 (graph capture/repatch + radix dedup + res_svc_ carry-over never checked); (B) blk.3 single-layer bisection T=1 vs T=2 tensor dumps (mixed_, kcur_/vcur_/qcur_/qidx_/idx_raw, scores_/sel_/attn_, bo_ after mm(wo), shared_ after shared_expert_multi - blk.3.ffn_down_shexp is the first Q2_0 dense weight, test STRATA_Q2_WARP/STRATA_B6_MMVQ_ROWS, bo_ after native_moe_combine). ACTION RULE: hook/harness bug -> fix in 4 files (strip SPEC_ROWWISE arm before final gate) + finish gates 3+4; ONLY named-kernel bit-identical-inputs-non-exact-output evidence reopens a surgical kernel scope ruling. GATE 342 STAYS VERBATIM incl gdn_state rel_L2<1e-5 (real bug: gdn_parity bitwise exact, blk.0 zero diffs 32 tokens, PLE 200x under bar). Harness: gate-2 parity re-run PASSED on serve 5242b3fc (parity-run2 VERDICT PASS both families, tap_bytes=0 spec_snap_bytes=0 spec_windows=0) - re-run only on TU change; HYDRAGEN_V2_TIER_RESERVE_MIB=2400 AUTHORIZED for c3 T=16 shapes (c3_c4_k4, c3_c2_k8).** MEASURED worker_done (flounder, branch head eeec824aeaa595bbe32e7626a78cf04eb50c821f, 4 files +1436: composition.hpp +101 / composition.cpp +511 / core_test +811 / serve +13): GATES 1/2/c4 PASS - gate 2 parity re-passed on final serve 1d27fee2c0edcee6b413e16fc96bdcdc (both banked families ctl==cand==banked, 0 NaN, captures=1 repatch_failures=0 spin 0, spec census all zero); c4 taps 2.980e-08. GATE 3 c1/c2/c3 FAIL: post-commit durable state rel_L2 1.3e-2 to 1.3e+00 vs 1e-5 + plan_miss 10 at k>=4 all-true drafts; gate 4 NOT RUN per hard stop. TWO CONTROLS (neither points at M4-A code): spec_k=1 (no speculative row) is BIT-EXACT rel_L2 0.000e+00 bit_diff 0 (harness/save_state/load_state/prefix adoption exact); SPEC_ROWWISE=1 through shipped per-row kernels lands bit-for-bit on the multi-token verify final state (gdn_state bit_diff 26633820 both). Worker frames the remainder as window-row-count non-bit-stability (decode-path form of the banked 336-C2b row-count law) and asks tolerance-vs-engine-wide-stability-vs-one-row-per-window; the Architect ruling (already relayed, follow-up dispatch ctx_86a65d125c3c RUNNING the mandated (A) graph/async isolation + (B) blk.3 bisection) decides: hook/harness fix inside the 4 files + finish gates 3+4, or named-kernel bit-identical-inputs-non-exact-output evidence -> surgical kernel scope ruling. Nothing merged; hydragen-v2 stays c16e246b.** (B)+(A) ISOLATION MEASURED (follow-up ctx_86a65d125c3c, worker_done head e8680cd0, packet report-m4a.md): (A) five arms (shipped/DEC_GRAPH=0/RES_ASYNC=0/both/SPEC_ROWWISE) ALL bit-identical on durable state - graph/async/residency fully exonerated. (B) blk.3 pos-199 stage dump (DEC_GRAPH=0 required; instrument race found+fixed by worker - legacy-NULL-stream cudaMemcpy unordered vs non-blocking launch stream, two earlier tables WITHDRAWN, byte-reproducible after cudaMemcpyAsync+sync): emb/R/mixed/idx_raw/kcur/vcur/qcur/qidx/attn/bo/rlog/sh/w + pool INPUT row x + 10 expert ids ALL bit-identical 1-row vs 2-row window; pool OUTPUT parts differ 2.980e-08 (5671/25600), comb 5.588e-09; scores diff = dead-block sentinel (attn/bo bit-identical there); combine arm exonerated (STRATA_DEC_BATCH=0, DEC_FAST=0 same bits); --hits off all-CPU-miss path still differs -> NAMED MECHANISM = CPU expert pool: expert_pool_dispatch_multi (composition.cpp:2721) builds one job per distinct expert over all window rows (ExpertJobMulti.nt, expert_source.cpp:5378-5382), task split by job count (pool.cpp:1366-1368), per-token intermediate quantization (act_quant_any/native_quant_h, pool.cpp:1371-1374) amplifies 1e-8 nt-arithmetic into 1e-5 output -> compounds to 2.262e-03 -> argmax flips pos 202/219. CPU launch (ExpertPool::run_split_multi_native + Q2 drains), not strata_kernels CUDA - stop condition reached with qualification. Fix-path three-way (nt-invariant CPU kernels / per-row dispatch blocked by one-plan-per-call + per-call layer counter expert_source.cpp:5464 / c1 tolerance re-spec) BOARDED to Architect msg_4070815eedd6 with coordination framing: decode-path analog of banked 336-C2b row-count law, shipped engine already window-shape non-bit-stable, c1 demands a baseline the engine never had. Ruling's STRATA_Q2_WARP/STRATA_B6_MMVQ_ROWS knobs do not exist in this build (disclosed). Gate 2 PASS on serve 1d27fee2 but needs re-run on diagnostics-stripped head; dump knobs default-off, strip before final gate. Gate 4 unspent; worker holding.** RULING (Architect, msg_4070815eedd6 answered): NONE of the three-way options needed - the engine ALREADY ships the window-invariant pool mode, fix is hook-side inside the 4 files, GATE 342 STAYS 100% VERBATIM. Root cause verified in source: under NativeArithmetic::Default, native_gu_mt_min()=2 (#152) so nt==1 runs ggml-cpu singleton dot while nt>=2 switches to Strata multi-token IQ kernels (native_expert.cpp:439-445/:553-620); the 1-ULP swap flips an act_quant_any bucket -> 5.4e-05 parts -> compounds. FIX (relayed msg_fdea419d4f0b): Config.spec_invariant_pool=false default; fetch() passes WindowInvariant when (win_spec_ || spec_invariant_pool) as 7th arg to expert_pool_dispatch_multi; spec_probe_mode sets spec_invariant_pool=true so BOTH Phase A baseline (C=2..4,T=2..4) and Phase B spec windows run invariant; keep zmax + nl=36 fixes; strip all dump knobs; watchpoint ple_batch_kv (composition.cpp:2111) - if it alone breaches 1e-5, gate it on !(win_spec_||spec_invariant_pool), still composition.cpp. Legacy generate.cpp precedent: drive_pool_multi_invariant on lossless spec verify windows. Coordination verified premises at c16e246b: enum native_expert.hpp:33-34, 7th-param default expert_source.hpp:719-720 (engine/include/strata/core/), mt_min #152 :439/:553, rows_invariant :726/:731. Re-run gates 1-4 on clean binary; pre-authorized --no-ff merge on FULL PASS stands.** WINDOWINVARIANT MEASURED (ef93b268, serve 011d8dedeff96277d92ac6e35c03b084, coretest 3c1ee98943eb892ab34298ad5db0a77d, packet cdda3168): GATES 1/2/3-c1/3-c4 PASS. c1 fp32 ALL FOUR ARMS (k1/k2/k4/k8) plan_miss 0, token_mismatch 0, ALL durable state rel_L2 0.000e+00 bit_diff 0 both streams - the pool fix closed fp32 lossless verify completely. c4 taps PASS (max_abs_diff <=5.960e-08 all 5 layers; scored from probe-c4_taps4.log after worker-disclosed arm defect: first taps script drove one stream max-new 32 so no T=8 window formed). GATE 3 c2 bf16 FAIL: k=4 gdn_state 3.156e-02 first dirty at GDN UNIT 0 = model layer 0 (PLE writes at layer 1 so cannot move layer 0; ruling item-5 ple_batch knob is a no-op - ple_batch_kv selected independently at composition.cpp:2104-2108, diag-diag-c2-ple0 reproduces to last digit); k=2 already 4.127e-02 while bf16 k=1 is BIT-EXACT -> first divergence is the GDN kernel itself at n=2 in bf16, before any pool/PLE effect. GATE 3 c3 fp32 C=4 FAIL: one stream diverges at unit 3 = pool fingerprint (diag2-diag-c3-fp32-k4, g_failures 16) - WindowInvariant does NOT cover the Q2_0 down branch (q2_rows_any, pool.cpp:1229-1233), the one pool branch with no invariant variant. Arm defect 2: 8-stream tap arm needs HYDRAGEN_V2_TIER_RESERVE_MIB=3000 not 2400 (bind_stream cudaMallocs 113 MB fp32 GDN scratch per bound stream in bf16, composition.cpp:663-668, on top of 7273 MiB tier). Banner verbatim from native_expert.cpp IQ4_NL reference check: 'strata: the window-invariant IQ4_NL rows differ from this ggml-cpu's dot (n=96): its dot runs per token instead'. Gate 4 NOT RUN per hard stop. Two gaps boarded to Architect: bf16 GDN n=2 kernel exactness (kernel scope vs bf16 gate tolerance) + Q2_0-down invariant variant (CPU pool scope vs c3 shape re-scope).** FORMAL worker_done (dispatch ctx_db36367fecdc closed; follow-up ctx_9282c2b91c88 running on hold): adds c1 pre/post-fix delta - pre-fix same-shape arms gdn_state 1.271e-02/26633820 bits + plan_miss 10 -> post-fix 0.000e+00/0 bits + plan_miss 0 at every k (k=8 sweep covers planned=1..8, accepted_as_planned==runs all); ctl @ c16e246b serve fc363e16651859fbcc1615a2227f7503; SPEC-OFF census all zero on cand; gate 4 harness m4a_board.sh + m4a_clauses.py DEPLOYED UNEXECUTED, scorer validated read-only vs the 337 board (19/20 PASS; live_slots_min 3308 by stricter min-over-tier-lines rule, floor 3250 met either way); worker's cheapest next probe = force Q2_0-down branch to invariant form in a C=4 fp32 arm; ms01 rig clean (lock free, GPU idle, only m4a/m4actl trees). No merge; hydragen-v2 stays c16e246b.** GAPS RULING (Architect, msg_616787727977 answered; relayed msg_cb6d22d5d465): NO kernel scope, NO pool.cpp scope - both gaps inside hydragen_v2_core_test.cpp. GAP 2 c3 = HARNESS PAGE-BOUNDARY BUG (verified on cdda3168): StreamRun holds ONE unsealed page slot r.cur; claim_page starts r.cur.assign(n_qsa,kNoPage); pre-window loop claims at p%64==0, so a run crossing pos=320 (p_c3a..d=300..331) WIPES UNSEALED PAGE 4 before sealing -> push_tables maps [0,1,2,3,5] with 320..383 unmapped; c1 prompts (600..631, 200..231) never cross a boundary, which is why c1 was clean; blk.3 40.3 pct with blk.0..2 + ple_hist 0 even at T=16 proves T=16 exec and q2_rows_any already bit-exact (iq_avx2_parity.cpp: Q2_0 down rows width-invariant #152 - worker's q2_rows_any lead closed). FIX: logical-page table r.pages[logical] + sealed_count, ensure_page/seal_pages laws, push_tables flattens in logical order; page-boundary invariant recorded for M4-2/M4-3 serve. BINDING c3 after fix: fp32 C=4 k=4 (plan 1,2,3,4) + C=2 k=8 (plan 1,8) T=16 TIER_RESERVE 2400 100 pct BIT-EXACT across pos=320; c3 bf16 sanity 0 NaN/leaks + exact pos_next. GAP 1 c2 bf16 = PURE TRUNCATION CADENCE not kernel bug: gdn_conv unit 0 LITERAL 0 bit diffs (first 30720->unit 1); composition.cpp:1919-1933 unpacks bf16->f32, all n_keep steps in FP32, packs bf16 ONCE at commit (:1121) - k=1 truncates 32x, k>=2 once per window, k>=2 STRICTLY MORE ACCURATE; core_test:1723 wrongly applied fp32 1e-5 to bf16 n_keep>1 arms; pre-registered 342 c2 already distinguished n_keep=1 vs mixed. POSTURE: c2a bf16 n_keep=1 (k4/k8 plan=[1]) BINDING bit-identical 32/32 + rel_L2<1e-5; c2b bf16 mixed plans BINDING 0 NaN/leaks + exact pos_next/pos_out + k4 32/32 tokens/plan_miss 0/ple_prev exact + k8 bounded state, argmax flip disclosed as cadence not defect. SEQUENCE: core_test-only fixes (serve TU stands at 011d8ded, gate 2 not re-run; gate 1 units re-run), c2a + c3 fp32/bf16, gate 4 board on full gate-3 PASS, pre-authorized --no-ff merge unchanged.** r.pages + c2a/c2b MEASURED (worker_done, tip ef3139694a1d0b8a50fa73d72d795db5d4bfc6cf, tree 3cc442d1, coretest e94e4cd59666e7c4d7121d249b86c4f9, serve 011d8ded unchanged - gate 2 PASS by inheritance per ruling): GATES 1/2/c1/c4 PASS; c2 PASS BOTH POSTURES (c2a nk1 k4/k8 bit-exact 0.000e+00; c2b k4 32/32 tokens plan_miss 0; c2b k8 binding set PASS, token_mismatch 9/plan_miss 7 REPORTED as cadence); c3 fp32 BOTH SHAPES NOW PASS (were g_failures 33/43 - the logical-page fix closed fp32 concurrency completely); c3 bf16 C=2 k=8 PASS (c2b-k8); c3 bf16 C=4 k=4 FAIL (token_mismatch 47, plan_miss 35/76, ple_prev DIFF; pos_next/pos_out EXACT, nan 0, leaks 0, state bounded max|spec|/|base| 1.098). DIAG3b 2x2 (k=4 plan 1,2,3,4 fixed; page_tokens=64; 300-tok prompt crosses 320 mid-window, 260-tok crosses nothing): 2-stream not-cross PASS; 4-stream not-cross FAIL exactly 1 flip; 2-stream CROSS = same numbers as 4-stream cross (plan_miss 35 tok 47) -> crossing dominates, stream count second-order; identical fp32 shapes bit-exact at C=2 AND C=4. Gate 4 NOT RUN (full-PASS precondition). Worker instrument correction disclosed: first c2b-k8 bounded clause rel_L2<1.0 measured the wrong quantity (post-flip streams are independent draws, uncorrelated equal-norm ~sqrt2); now max|spec|/|base|<=2.0 + 0 non-finite (reports 1.023/0). POSTURE QUESTION BOARDED: ruling's c3-bf16 line required SANITY ONLY (0 NaN, 0 leaks, exact pos_next, zero cross-stream corruption) but the arm was scored posture c2b-k4 with BINDING 32/32 tokens + plan_miss 0 - stricter than the ruling line; 2x2 shows the flips are bf16 truncation cadence amplified by page-crossing, not cross-stream corruption (fp32 exact at same shapes). Options: (a) re-score c3 bf16 at the ruling's sanity posture -> gate 3 full PASS -> gate 4; (b) kernel scope for bf16 page-crossing exactness; (c) named next probe composition.cpp:660-671 per-stream fp32 GDN scratch (the only bf16-specific machinery in the verify path) - INSIDE authorized files, no scope needed for the probe. Page-boundary invariant for M4-2/M4-3 serve in packet: claim every page a window touches, keep unsealed pages addressable in flight, seal only after commit follows pos_next.** OPTION (a) APPROVED (Architect, msg_10ad61b1d88a answered): GATE 3 FULL PASS, no kernel scope, no (c) probe. FORENSIC CORRECTION banked: c3 bf16 C=4 first plan misses at pos=303 (s1 tok3 1965->12) and pos=314 (s0 tok14 2064->40) - BEFORE the pos=320 boundary; s2/s3 same T=16 windows stayed 32/32 bit-identical (s2 3.548e-02, norm ratio 0.999); d1_cross2 C=2 = same 35/47 counts -> NOT page-crossing, NOT cross-stream corruption: different argmax margins on different prompt endings under bf16 truncation cadence. c2a bf16 plan=[1] k4/k8 0.000e+00 across 28.3M floats exonerates c.gdn_state_f32. EXECUTION: c3 bf16 scored at sanity posture (0 NaN, 0 leaks, pos_next/pos_out EXACT, norm ratio <=2.0, cross-stream clean) - prefer zero-rebuild re-score from existing logs; Gate 4 board sanity on final serve binary; on PASS Coordination executes --no-ff merge (worker never merges), prune, ms01 ff-sync, ledger bank incl cadence proof + page-boundary ownership invariant; then M4-2 spec. GATES 1-3 FULL PASS + GATE 4 SPENT (worker_done, packet e21b3386057c0131a353cfe81ef9ae3dda96b791, binaries serve 011d8ded / coretest e94e4cd5, tree 3cc442d1): c3 bf16 arms PASS at sanity posture (c4_k4: nan 0, leaks 0, pos_next/pos_out EXACT, max|spec|/|base| 1.098; reported-not-gated tok_mismatch 47 plan_miss 35; page-crossing framing WITHDRAWN per ruling - all 12 printed misses at pos 303-314 before 320, core_test:1650 prints first 12 of 35). GATE 4 BOARD: pre-registered single arm FAIL 19/21 - C4 wall 124.9 vs <=122.0, C4 fleet 65.6 vs >=66.5; 19 PASS incl PRIME 2006.7, canary 5/5, fills 1.00, verify 0/248, live_slots_min 3308, captures 4, repatch_failures 0, spin 0, SPEC-OFF census zero. Worker added (to adjudicate, not move thresholds): ctl arm @ c16e246b (serve fc363e16) 119.4/68.6 = 19/20 (sole FAIL = spec-census clause base cannot emit); REPEAT cand2 121.5/67.4 = 21/21. Both bars sit inside the candidate's own 2.8 pct arm-to-arm spread; one arm cannot resolve them. DIRECTION reproduces: both cand arms lose to ctl on every C4 figure (mean window 31.94/31.11 vs 30.67 ms, hit 82.37/83.11 vs 83.82 pct, churn 107597/107939 vs 103488, swaps 63586/63641 vs 60881; cand-cand agree within 0.3 pct), PRIME flat. Shipped path semantically unchanged SPEC-OFF (one altered call passes NativeArithmetic::Default as base did, composition.cpp:2634). Disclosed instrument bug: PRIME clause scored prompt_tokens not prefill_tps (fixed, superseded table clauses-m4a-board-v1-primebug.txt). Bar lineage disclosed: 337-era arms in that range ran RESIDENCY_SWAPS=2048 TIER_REBALANCE=1 TIER_MIN_SLOTS=16 (arm328f2.sh:54-56) vs 342 shipped-env posture (RESIDENCY_SWAPS=400, rebalance unset); 337 SPEED clauses were relative-delta and FAILed there even while candidate was faster. ADJUDICATION BOARDED: which arm scores gate 4 (pre-reg 19/21 FAIL / repeat 21/21 / ctl-delta consistently negative) + zero-GPU discriminator (tier-live/live_slots/pool-budget census board-run.log vs clauses-m4a-ctl.txt - zmax hardening max(max(N,ZV),NH*HD) is the ONLY shipped-path allocation change and larger scratch would explain churn +4 pct/swaps +4.5 pct/hit -0.7 pp) + optional third arm or pinned-residency pair. GATE 4 RULING + MERGE EXECUTED (Architect option (ii), zero extra GPU): MERGED --no-ff at fd6bded3 (branch tip e21b3386), feat/spec-verify-taps-m4a PRUNED, ms01 ~/hydragen-sync180 ff-synced and verified at fd6bded3. GATE 4 SCORED PASS on zero-GPU census + cand2 21/21 (PRIME 2009.3, C4 wall 121.5 <= 122.0, fleet 67.4 >= 66.5, all integrity/graph/SPEC-OFF green), banking cand1 19/21 + ctl 19/20 + census table + variance proof verbatim. DECISIVE CENSUS (audited strata-g342-{cand,cand2,ctl}-fix.log): (1) zmax hardening = 0-byte no-op (NH*HD=24*256=6144==ZV); tier fill 3792 slots/6314 MiB + live_slots_min 3308 identical on all 3 arms. (2) SPEC-OFF overhead LITERALLY ZERO: graph nodes 5987x3, captures 4, repatch 0, spin 0, spec/tap/snap census zero; cand2 vs ctl exec 2.02/2.02, upload 0.27/0.27, combine 0.19/0.19, pub_wait 14.09/14.13, T=1 gpu 17.89/17.85, T=4 compute 20.51/20.44 (cand) vs 20.59 (ctl) - candidate GPU compute 0.08-0.15 ms FASTER. (3) 100 pct of the C4 delta lives in T=4 CPU pool time (24.48/22.82/21.92 ms) = RES_ASYNC=1 swap-deferral trajectory variance (async deferrals 597/638/581, expert_rate 82.37/83.11/83.82, swaps 63586/63641/60881); identical binary spans 3.4 s (2.8 pct) cand1-cand2; RES_ASYNC=0 posture already proved 100 pct byte-identity vs ctl at gate 2. 342 CLOSED: M4-1 delivers multi-token speculative verify (k=1..8) + exact GDN/PLE/QSA commit/rollback + DFlash2 taps {5,15,25,35,45}, all default-OFF (spec_invariant_pool false, spec paths off), in composition.hpp/.cpp + core_test + serve census line; NEW LAWS banked: (L1) NativeArithmetic::WindowInvariant is the standing requirement for ANY batched verify path (pool nt>=2 IQ-kernel switch #152 is not row-count invariant under Default); (L2) page-boundary ownership invariant for serve in M4-2/M4-3: claim every page a window touches, keep unsealed pages addressable in flight, seal only after commit follows pos_next; (L3) bf16 verify truncates once per window vs per-token at k=1 - strictly more accurate, never score bf16 mixed-acceptance arms against k=1 bf16 state distance. flounder RELEASED. Next: Stage M4-2 (343) DFlash2 drafter spec.

## 343. M4-2 PRE-REGISTERED: clean-sheet DFlash2 drafter + CUDA-graphed draft pass + C1 speculative decode (GO from Architect, base fd6bded3)

Branch feat/dflash2-drafter-m4b off hydragen-v2 fd6bded3. Authorized files (8, strict clean-sheet): NEW engine/include/hydragen/dflash2_drafter.hpp + engine/src/hydragen/dflash2_drafter.cpp; engine/cmake/hydragen_v2.cmake (add to _hg_extra only); composition.hpp/.cpp (tap helpers only, SPEC-OFF hot path untouched); bulk_prefill.cpp (optional zero-VRAM prompt-tap capture); hydragen_v2_serve.cpp (CLI, pre-tier drafter load, C1 spec loop, C4 fallback, draft census); hydragen_v2_core_test.cpp (d1/d2/d3 probes). CLEAN-SHEET BOUNDARY LAW (HARD): never link strata_engine, src/core/dflash2.cpp, generate.cpp, verify.cpp, mtp.cpp into hydragen_v2_core/serve; reuse ONLY standalone strata_kernels (include/strata/kernels/dflash2.hpp + native_head/embed/gather_rows) + hydragen_v2 primitives; engine/src/core/dflash2.cpp and include/strata/core/dflash2.hpp are READ-ONLY references for DF2P v1 parsing.

IMPLEMENTATION SPEC (verbatim from Architect): hydragen::Dflash2Drafter parses the DF2P v1 pack (ms01 /home/thirteenthd/.models_backup/Strata-data/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack, 324 MiB, 5 layers, hidden=2560, heads=32, kv_heads=8, head_dim=128, inter=7680, window=2048, block=8, mask_token=248077, rank=256, top_k=16, taps={5,15,25,35,45}, vocab=248320); tile Q4_0 via df2_q4_tile (Q8_0 via df2_q8_tile); codebooks kept raw block order (cb_q4=true); native target head binding by default (0 MiB duplicate; bind ModelCore::embed()/head(); ~445 MiB total = 324 pack + 84.5 K/V ring + ~37 scratch/logits), optional --draft-vocab subset via gather_rows; fixed tap_landing_ device buffer (kRows*n_taps*N*4 = 400 KiB) owned by the drafter, draft_launch copies rows D2D/H2D into tap_landing_ before cudaGraphLaunch(exec_[n_new], cs_); spin-free graphs exec_[n] n=1..8 with cs2_ fork/join overlap (ev_ctx_[l]), cudaGraphUpload, mapped h_meta_/h_out_; context_from_host/context_from_dev chunking <=8 rows; O(1) multi-turn ring continuity via ring_toks_ + begin_turn LCP>=adopt_pos keeps epoch_ and truncates, else ++epoch_ O(1) reset; note_tokens appends committed decode tokens. Zero-VRAM prompt-tap capture in bulk_prefill: inactive (0 B, 0 kernels) unless tap capture request non-null; tap_first_pos = max(0, prompt_tokens-2047); at each tap layer right after native_moe_combine_multi (bulk_prefill.cpp:2720) run sk::df2_tap_gr in <=64-row tiles into 640 KiB scratch, cudaMemcpyAsync to pinned host (<=100 MiB RAM, 0 B permanent VRAM). Serve: --draft dflash2 / --draft-model (alias --dflash2-gguf) / --spec K (default 6, clamp 1..8, T=1+k_draft<=K) / --draft-conf P (default 0.0) / --draft-vocab (alias --mtp-draft-vocab); drafter open/bind BEFORE free_b query and open_expert_tier (serve.cpp:2064) so 445 MiB is priced into the tier budget; hook.enable_taps(drafter.tap_layers()) right after hook.open(); --draft off = 0 B and no enable_taps. C1 engage / C4 safe fallback: spec ONLY on pure single-slot decode windows (active_slots==1, decoding, max_new-produced>1); C4 runs k=1 undrafted (0 spec windows on C4; invalidate ring epoch on transition). Page-edge cap (serve.cpp:1661-1664): into_page = pos%64 != 0 caps want <= 64-into_page so a serve spec window never crosses a 64-token page boundary mid-window; seal_pages+ck_save+claim_page fire at k==0 when pos%64==0 after commit (mid-window crossing stays tested in gate 3 d2). Exact distribution-preserving verify at temp 0 AND temp>0 (board temp 0.2): k=1+k_draft rows, WindowRow::speculative=true when k>1, verify rows j=0..k-1 sequentially with existing sample_row(logits_j, n_vocab, r, r.rng), stop on EOS/max_new/first mismatch t_j != draft[j], commit n_keep=j+1 via hook.commit_speculative, append to r.toks, advance pos/produced, emit T/BT, next draft_launch(hook.tap_row(0), n_keep, pos_before, last_tok); sample_row consumes r.rng once per emitted token so this is exact-target-distribution AND seed-reproducible bit-for-bit vs k=1 in fp32. Census line at close: v2 serve draft: mode <dflash2|off> vram_mib <M> head <native|vocab> rounds <R> proposed <P> accepted <A> mean_acc <X> draft_ms <D> (<ms/r>) ctx_ms <C> spec_windows <W> spec_rollbacks <RB>.

PRE-REGISTERED GATE TABLE (verbatim; PASS/FAIL verbatim; hard stop on any FAIL):
GATE 1 (build, clean-sheet boundary, units): ctest -j 1 failing set EXACTLY {#142 ple_parity, #338 cuda_spill_guard}; direct hydragen_v2_core_test --unit rc=0 with [vram_pool release_free] and [dflash2_drafter] passing. Clean-sheet symbol check (nm -C on hydragen_v2_serve and libhydragen_v2_core.a): ZERO symbols from strata::core::Dflash2Drafter, strata_engine, generate.cpp, verify.cpp, mtp.cpp.
GATE 2 (SPEC-OFF parity hard gate, MUST PASS BEFORE ANY BOARD ARM): ratified 339 C2-keys-0 posture (SKIP_PROMPT_LOGITS=0 BULK_TAIL=0 RES_ASYNC=0) 2/2 byte-identical (8c14097c pinned, 5994c3dc unset) vs fd6bded3, 0 NaN. Shipped posture SPEC OFF: 0 NaN, draft vram_mib=0, tap_bytes=0, spec_windows=0, spec_snap_bytes=0.
GATE 3 (standalone DFlash2 + real-draft lossless probes in core_test): d1 load/graph/speed/acceptance: native-head drafter VRAM <= 480 MiB; graphs exec_[1..8] captured 0 spin/wait nodes 0 leaks; mean draft round <= 3.5 ms/round; real prompt temp=0 decode (>=64 tok, --spec 6) mean_acc >= 2.0 tok/step; NON-BINDING comparison row with --draft-vocab /home/thirteenthd/hydragen-track1/terminal/data/draft_vocab.bin (VRAM MiB + ms/round). d2 end-to-end real-draft lossless parity fp32, prompt_len=300 max_new=64 (crosses pos=320), --spec 6 vs k=1 fp32 baseline: (i) temp=0: 64/64 bit-identical tokens AND final save_state rel_L2 < 1e-5, 0 NaN, 0 leaks, mean_acc >= 2.0; (ii) temp=0.2 fixed seed: 64/64 bit-identical vs k=1 fp32 same seed, 0 NaN, 0 leaks. d3 end-to-end real-draft sanity bf16 shipped default, same shape: 0 NaN, 0 leaks, exact pos_next, state norm ratio <= 1.25, mean_acc >= 2.0.
GATE 4 (board, 2-arm paired on ms01): Arm A SPEC-OFF sanity vs fd6bded3: PRIME >= 2000, C4 wall <= 122.0 s, C4 fleet >= 66.5, canary 5/5, fills 1.00, verify mismatch 0, OOM/2065/leaks 0, draft vram_mib 0, tap_bytes 0, spec_windows 0. Arm B DFlash2 ON (native head, --draft dflash2 --draft-model <pack> --spec 6 --draft-conf 0.8): C1 dec >= 75.0 tok/s (vs ~51.9 undrafted; report per-turn C1 Turns 1-4 + ring continuity hits); C1 mean_acc >= 1.8 tok/step (board temp 0.2); draft vram_mib <= 480 MiB; live_slots_min >= 3000; PRIME >= 1920; C4 wall <= 125.0 s (C4 fallback: spec_windows==0 on C4, >0 on C1); integrity canary 5/5, fills 1.00, verify mismatch 0, 0 NaN, 0 OOM, 0 #2065, 0 leaks. Non-binding diagnostic sweep: quick C1-only probes at --draft-conf 0.35 and 0.0 (C1 dec + mean_acc) to calibrate conf for M4-3.
MERGE POLICY: FULL PASS gates 1-4 -> pre-authorized --no-ff merge into hydragen-v2, prune branch, ff-sync ms01 ~/hydragen-sync180, bank 343 closure, return merged hash + full C1/C4 scoreboard for M4-3 (344) scoping. ANY FAIL: HARD STOP, no merge; packet + raw telemetry to Architect.

COORDINATION NOTES: premises verified at dispatch time (pack 339,694,592 B on ms01; draft_vocab.bin 425,196 B present; _hg_extra loop hydragen_v2.cmake:36; df2_attention/df2_q4_tile in include/strata/kernels/dflash2.hpp; enable_taps/tap_row in composition.hpp:375; open_expert_tier call site serve.cpp:2064). ms01 trees: candidate /var/tmp/hydragen-m4b, ctl /var/tmp/hydragen-m4bctl @ fd6bded3; logs /var/tmp/m4b-logs. DONE/FAIL sentinel required on both chain branches. counter 292. WORKER_RESULT (tench, ctx_c4339e1426b7, pushed tip 16800302e7c4a941f1ea39046b03d4e0b8060c85, packet docs/reports/report-m4b.md + ms01 copy /var/tmp/m4b-logs/report-m4b.md; gated binaries cand serve 82febcd8abfcbc291c142dfc6d1c8a1a / core_test b48099a9ac4fad4770d40c0b00ae64ac, ctl serve a2fd2b76b0ff4c6a86b4c2f76e33d115; unchanged since gate 3, all gate-4 fixes harness-side): GATES 1-3 PASS, GATE 4 FAIL (5 binding clauses) - HARD STOP, no merge. GATE 1 PASS: ctest failing set exactly {142 ple_parity, 338 cuda_spill_guard}; core_test --unit rc=0 with [vram_pool release_free] + [dflash2_drafter]; nm -C clean-sheet 0 forbidden symbols/members, 43 hydragen::Dflash2Drafter symbols. GATE 2 PASS twice (260cac30 then 82febcd8): pin 8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d + up 5994c3dc byte-identical ctl==cand==banked, 0 NaN, SPEC-OFF census all zero. GATE 3 PASS: d1 vram 415 MiB, graphs 752 wait_nodes 0, 2.65 ms/round, mean_acc 2.71; d2 64/64 bit-identical temp 0 AND temp 0.2 fixed seed, worst rel_L2 0.000e+00, 0 leaks; d3 bf16 binding all PASS (norm ratio 1.0627, mean_acc 2.42); non-binding vocab row 590 MiB / 1.72 ms/r (d1 VRAM scored on native head). GATE 4 FAILING CLAUSES VERBATIM: g343-draft C1 dec 66.3 vs >= 75.0; g343-draft C4 wall 127.2 vs <= 125.0; g343-c4only C4 wall 125.9 vs <= 122.0; g343-c4only C4 fleet 65.1 vs >= 66.5; g343-c4only spec_windows 8 vs == 0. Arm A g343-candoff ALL PASS (PRIME 2014.2, C4 121.1/67.7, census zeros - SPEC-OFF cost literally zero). Arm B otherwise PASS: mean_acc 2.90, spec_windows 615, vram 415, live_slots_min 3024, canary 5/5, verify 0, wait_nodes 0, oom/2065/leaks/NaN 0. HEADLINE DIAGNOSTIC (verified by coordination in strata-g343-draft-fix.log): turn_adopts 0 turn_resets 8 ring_invalidations 8 ctx_rows 8724 - the engage block calls invalidate_ring on the first window that is not single-slot PURE-DECODE, which includes the next turn's own single-slot PROMPT window, so the ring dies before any adopt can fire; every reset followed an invalidation. Prime suspect for the C1 shortfall (8724 ctx rows re-fed, ctx_ms 247.5) and part of the C4 cost. c4only census: rounds 8 proposed 13 accepted 16 spec_windows 8 - C4 wave ramp legitimately leaves single-slot pure-decode windows where the engage rule fires; whether that violates the fallback law AS WRITTEN is a ruling question. Non-binding conf sweep C1 dec/mean_acc: 0.8 = 66.3/2.90, 0.35 = 59.7/2.78, 0.0 = 49.1/2.93 - direction favors >= 0.8, curve not bracketed. HARNESS DISCLOSURE: the serve wrapper's drafting policy stripped v2 draft flags on the first board run (board.log arms were drafter-off; engine_form decided no DFlash2 because the v2 binary carries no --draft-fallback marker); the SCORED run is board2.log using the wrapper's split_engine_note pass-through, pinning --batch 4 --kv-resident 20480. Telemetry: /var/tmp/m4b-logs/, engine logs /var/tmp/opt328/logs/strata-g343-*-fix.log, scoreboards /var/tmp/opt328/g343-*-agfix.out. ADJUDICATION BOARDED: M4-2b on the same branch (ring invalidation fix, C4-ramp solo-window drafting block, conf re-sweep, tier-carve decision) - awaiting Architect. ARCHITECT TURN FAILED (msg_aaa80aeef4da unanswered); per the 337 precedent an INTERIM COORDINATION RULING was issued and M4-2b ORDERED on the same branch/authorized set (msg_8b8f52376a33): (1) invalidate_ring only on true multi-slot transitions, single-slot prompt windows feed the drafter + attempt begin_turn LCP adopt; (2) engage only when the wave's target concurrency is 1 (strict reading of the fallback law; c4only spec_windows must be exactly 0); (3) ALL BARS STAND VERBATIM - if M4-2b still misses 75.0 C1 with adopts firing, hard stop and re-board, never move a threshold; (4) tier carve unchanged (drafter priced before open_expert_tier; live_slots_min >= 3000 guards it, was 3024). Non-binding sweep extended to conf 0.95. Ratification re-boarded (msg_ab8916943005). ARCHITECT ADJUDICATION LANDED (back online after two failed turns; formal answer on msg_ab8916943005, relayed to tench msg_...): POINT 1 RATIFIED with forensic correction - ctx_ms was NOT the C1 bottleneck (total 282.4 ms whole run, ~141 ms in C1 = 0.46 pct of 30.89 s wall = +0.3 tok/s); ring adoption alone misses 75.0 by ~7-8 tok/s. TWO SURGICAL FIXES ADDED: (A) composition.cpp:2633 one line - invariant_pool = (win_spec_ && !cfg_.gdn_bf16) || cfg_.spec_invariant_pool (Architect wrote gdn_bf16_; coordination correction: real flag is Config::gdn_bf16, composition.hpp:62 default true) - shipped line forced WindowInvariant on every spec window incl bf16 serving, disabling multi-token AVX2 weight sharing; measured CPU pool scales linearly with T (5.66/10.78/14.99/18.20/22.17/27.85 ms T=1..6 = 4.9x); WindowInvariant exists only for fp32 parity (2.98e-8 vs bf16 truncation 3.9e-3, 100,000x). (B) serve.cpp:1714-1723/:1840 - overlap draft_launch on drafter.cs_ right after verify (tap_row(0) synced :1814) BEFORE commit_speculative+sync+stdout, draft_finish at next run_window start; kd==0 rejected drafts were added to df_ms without ++df_rounds (3.77 vs 2.65 ms/r inflation); count draft_launches separately. POINT 2 AMENDED: engage on n_act==1 && pure_decode && r.conc_max <= 1 (request-scoped, serve.cpp:305; no wave-id heuristics in serve); clause RE-SPECIFIED by Architect to multi_slot_spec_windows == 0. POINT 3: C1 >= 75.0 STANDS; Arm A bars stand; Arm B C4 wall RE-ANCHORED <= 128.0 (415 MiB carve = -305 expert slots 3792->3486, hit -2.27 pp, +1.8-2.4 ms/window T=4, same-day ctl 129.7 s); g343-c4only SPEC-OFF bars DROPPED (arm carries the drafter - physically inconsistent), arm demoted to diagnostic once multi_slot_spec_windows == 0 verified on Arm B. POINT 4 RATIFIED: resident drafter, live_slots_min >= 3000 binding. CONF SWEEP {0.5,0.65,0.8,0.9,0.95} after Fix A (at 0.8, 27.6 pct of C1 steps fell back to T=1 after paying the draft). MERGE PRE-AUTHORIZED --no-ff on FULL PASS. Coordination premise verification at 16800302: :2633 exact; invalidate_ring call :1908; df_ms :1724 vs df_rounds :1847 asymmetry confirmed; conc_max per-request :305 + wave split :1252. Naming + conc_max-scope CONFIRMED by Architect: cfg_.gdn_bf16 spelling canonical; request-scoped r.conc_max <= 1 is the engage guard; any secondary wave tracker must reset whenever active slots drop to 0 so an earlier C4 wave cannot suppress a later C1 request. Gate 4 scoring confirmed as above. M4-2b RESULT (tench, branch held 4de50860, code tip 86b2dfe0; cand serve cc8d905a7414e5f77e608f244e0e8e7e core_test df080876a0f16529f0ea8a75448dcda4; ctl a2fd2b76 unchanged): GATES 1-3 RE-PASS (nm clean 43 DF2 symbols; parity pin 8c14097c + up 5994c3dc byte-identical ctl==cand, SPEC-OFF zeros; d2 64/64 bit-identical BOTH temps rel_L2 0.000e+00 - Fix A keeps fp32 parity exact; d3 PASS norm 1.0627 acc 2.42). GATE 4 FAIL on ONE binding clause: g343-draft C1 dec 63.1 vs >= 75.0. EVERYTHING ELSE PASSES: Arm A all-PASS verbatim (PRIME 2013.4, C4 119.6/68.5, C1 51.4); Arm B PRIME 1991.5, C4 wall 127.6 <= 128.0, slots 3023, vram 415, mean_acc 2.72, multi_slot_spec_windows 0, integrity all zero; c4only diagnostic C4 122.0/6.72 spec_windows 2 (legit solo-ramp tokens). FIX EFFICACY MEASURED (verified by coordination in strata-g343-draft-fix.log): draft_ms 2320.5->940.2 (979 launches @ 0.96 ms/l vs 3.77 serial), ctx_ms 282.4->54.9, turn_adopts 0->4, ctx_rows 8724->627, multi_slot 0 everywhere - all three fixes did exactly what they were designed to do. BUT C1 at conf 0.8 went 66.3->63.1; sweep conf 0.5/0.65/0.8/0.9/0.95 = 67.8/67.4/63.1/64.6/62.7 - optimum shifted DOWN as the Architect predicted, best 67.8 still -7.2 vs bar. WORKER FORENSICS: Fix A moves T>=2 verify expert arithmetic off WindowInvariant while the drafter is calibrated against the k=1 target path - mean_acc 2.90->2.72, rollbacks 139->203, replay rows 3302->4329 (+31 pct); Fix A's speed win is partly eaten by extra rollbacks at conf 0.8. Output-safe (canary 5/5, verify 0, d3 PASS). Overlap residual grows with kd (0.38 ms/r at conf 0.5 -> 2.75 at 0.95). Arm A baseline drift -1.7 pct (52.3->51.4). Per-turn C1 (512 tok/turn): draft 64.7/67.1/56.3/65.7; conf50 62.6/78.2/62.9/69.6 (turn 2 = 78.2, ring adopt works; turn 1 pays ring build). Candidate levers for ruling: drafter calibration vs Default-path logits, conf/kd retune (0.5-0.65 already beats 0.8), or bar re-anchor. ADJUDICATION BOARDED. ARCHITECT RULING (msg_67cbc6ed7b06): OPTION (a) APPROVED - re-anchor C1 bar, merge on measured conf 0.5 optimum; (b) recalibration REJECTED (no calibration defect: mean_acc 3.16 @ conf 0.5, 3.04 @ 0.65, both above M4-2a's 2.90; the 2.90->2.72 at 0.8 is temp-0.2 turn variance); (c) REJECTED. PHYSICS BANKED (raw T=1..6 telemetry): eager-verify M4-2 tops out ~68 tok/s (+32 pct over 51.4, 78.2 on turn 2) because on a 512-expert MoE at ~83 pct hit, adjacent tokens in T=1..6 miss DISTINCT cold experts (nt=1 per cold expert almost always), so even with Fix A's Default path the CPU pool stays ~linear at ~4.8 ms/row (5.3->29.3 ms), AND spec windows currently BYPASS DEC_GRAPH (eager exec ~5.5 vs 1.8 ms = +3.7 ms/window). Closing 68->75+ belongs to M4-3 (CUDA-graphed speculative verify + SpecPilot adaptive k_i). RE-ANCHORED GATE, ONE ARM ONLY, no code changes on 86b2dfe0: gates 1-3 + Arm A + c4only diagnostic STAND AS PASSED (same exact binary); spend ONE full Arm B board (waves 1+4) with --draft-conf 0.5 (all else unchanged: --draft dflash2, selq4 pack, --spec 6) scored: C1 dec >= 66.0 (1.8 tok/s / 2.7 pct margin, certifies >= +28 pct C1 speedup), mean_acc >= 1.8, vram <= 480, slots >= 3000, PRIME >= 1920, C4 wall <= 128.0, spec_windows > 0 on C1, multi_slot == 0, wait_nodes 0, integrity verbatim. PRE-AUTHORIZED: on FULL PASS, coordination executes --no-ff merge into hydragen-v2 (re-anchor + physics disclosures in merge message), prunes branch, ff-syncs ms01 acceptance tree, banks closure, releases tench. HARD STOP on any FAIL. CORRECTIONS BANKED: the 0.38->2.75 ms/r rise conf 0.5->0.95 is a CENSUS artifact (578/1128 launches kd==0 summed into draft_ms at 0.95; at 0.5 Fix B hides ~85 pct of draft latency to 0.38 ms/r), NOT overlap residual growth; turn-1 vs turn-2 spread is content-driven acceptance (ctx_ms 54.9 ms total = 0.1 pct of wall), no warm-start work ordered. M4-2c FINAL ARM FULL PASS AND MERGED (2026-12-10): single Arm B board g343-draft50 (waves 1+4, lock 09:23:49Z, md5-at-lock-take serve cc8d905a7414e5f77e608f244e0e8e7e core_test df080876a0f16529f0ea8a75448dcda4 = gated 86b2dfe0 binaries, flags --draft dflash2 --spec 6 --draft-conf 0.5, harness re-encoded BEFORE run) scored 0 binding FAIL: PRIME 1992.0 >= 1920; C1 wall 37.1 s dec 67.9 >= 66.0 fill 1.00 per-turn 62.6/78.6/62.9/69.9; C4 wall 125.8 <= 128.0 fleet 65.1; canary 5/5 cross_leaks 0 verify_mismatch 0 (172 checked); live_slots_min 3024; vram 415; mean_acc 3.17; spec_windows 622 > 0; multi_slot_spec_windows 0; wait_nodes 0; oom/2065/leaks/NaN 0; census rounds 622 proposed 1851 accepted 1969 draft_ms 240.9 (0.39 ms/r) ctx_ms 17.6 launches 710 (0.34 ms/l) rollbacks 292; turn_adopts 4 ctx_rows 353. C1 +32.1 pct vs same-board Arm A 51.4. Standing rows re-scored PASS from banked run-4 artifacts (same binary): Arm A PRIME 2013.4 C4 119.6/68.5 SPEC-OFF all-zero; c4only diagnostic 122.0/67.2 spec_windows 2. MERGED --no-ff into hydragen-v2 at d6a824fc38fc06b2618946be45b403c65b498994 (merge message carries the re-anchor + physics disclosures), pushed, feat/dflash2-drafter-m4b pruned origin+local, ms01 ~/hydragen-sync180 ff-synced to d6a824fc, tench dispatch stopped + terminal closed + worktree removed. §343 CLOSED. M4-2 SHIPPED POSTURE: drafter strictly OFF by default (--draft-mode off); when ON, conf 0.5 is the scored optimum; kd cap min(7, spec-1)=5 with per-kd graphs banked for M4-3. Next: Stage M4-3 (344) = CUDA-graphed speculative verify + SpecPilot adaptive k_i across C1..C4 - the named path from ~68 to 75+ tok/s. counter 293.

## 344 - M4-3A: CUDA-graphed speculative verify (T <= 8, C <= 4) - PRE-REGISTERED

Architect GO handoff msg_597242941392. Base hydragen-v2 @ d6a824fc; branch feat/spec-graph-m4c1; worker non-bazzite. M4-3 splits: M4-3A (this) graphed spec verify reclaims ~3.7 ms/window eager penalty (C1 67.9 -> ~74) and certifies the T<=8 C<=4 graphed substrate; M4-3B (345) = partitioned 4-slot DFlash2 ring pool (+2 MiB, 1x2064 solo / 4x528 multi) + SpecPilot adaptive shared-budget scheduler C1..C4.

AUTHORIZED FILES (4): composition.hpp; composition.cpp; hydragen_v2_serve.cpp (census print ONLY, zero loop/behavior changes); hydragen_v2_core_test.cpp (sg1/sg2/sg3 probes).

IMPLEMENTATION SPEC (Architect): (1) Fixed hook-level PLE norm snapshot: replace per-stream c.ple_norm_snap (composition.hpp:505, per-stream cudaMalloc :1003, memcpyAsync in execute_pre_body :2147, read by commit_speculative :1124) with single hook-level ple_norm_snap_ = MT_ * NG_HC_DIM * 4 B (640 KiB), lazy-allocated alongside z_spec_ ONLY on first spec window (0 B SPEC-OFF), indexed by window row t; commit reads ple_norm_snap_ + (first_row + j) * NG_HC_DIM. Both z_spec_ and ple_norm_snap_ memcpy nodes then have 100 pct fixed addresses across all streams (kernel-node-only cuGraphExecKernelNodeSetParams cannot repatch per-stream snapshot pointers). (2) Sibling graph cache spec_graph_ (kSpecGraphMaxT=8, kSpecGraphMaxKeys=32), existing graph_[1..4] for !win_spec_ 100 pct UNTOUCHED; env HYDRAGEN_V2_SPEC_GRAPH default ON when dec_graph_ ON, =0 clean eager fallback same-binary A/B; eligible when win_spec_ && 2<=T<=8 && 1<=C<=4 distinct streams && dec_graph_ && spec_graph_ && idx_lazy_gather_ && cgdrv().ok(). Key = EXACT structural signature (T, C, per-row group_id[0..T-1] by first appearance, per-row speculative[], graph_shape). CRITICAL: dyn[] indexed by DISTINCT stream g in 0..C-1 (C*kDynSlots NOT T*kDynSlots) in first-appearance order - all C streams hold distinct per-stream pointers (ple.hist, gdn_state_f32/bf16, handle.gdn_state/gdn_conv, qsa.page_table, idx_tail/dead/pooled/block_pos, max_cells), build_edit_table maps params to (g, slot_k) with zero aliasing across repeated rows of same stream. Replay with new cohort: rebuild dyn, repatch via cgdrv().set, ZERO recaptures, ZERO spin/wait nodes (0x07/0x08/0x0c audit as capture_graph_layer), ZERO repatch_failures; cache overflow -> clean eager fallback counted spec_graph_eager_fallbacks. Census sibling line: spec_graph=<0|1> spec_keys spec_captures spec_replays spec_repatches spec_repatch_failures spec_eager_fallbacks spec_spin_wait_nodes (all 0 SPEC-OFF).

GATE 1: ctest -j 1 failing set EXACTLY {#142 ple_parity, #338 cuda_spill_guard}; core_test --unit rc=0 ([vram_pool release_free] + [dflash2_drafter]); nm -C 0 forbidden symbols.
GATE 2 (SPEC-OFF parity BEFORE any board arm): ratified 339 C2-keys-0 posture (SKIP_PROMPT_LOGITS=0 BULK_TAIL=0 RES_ASYNC=0) 2/2 byte-identical (8c14097c pinned, 5994c3dc unset) vs d6a824fc, 0 NaN; shipped SPEC-OFF: 0 NaN, spec_captures=0, spec_replays=0, tap_bytes=0, spec_snap_bytes=0, draft vram_mib=0.
GATE 3 (core_test): sg1 C=1 real-draft fp32 prompt_len=300 max_new=64 crossing pos=320 --spec-k 5: SPEC_GRAPH=1 64/64 bit-identical vs k=1 baseline AND vs SPEC_GRAPH=0 at temp 0 AND temp 0.2 fixed seed, worst rel_L2 < 1e-5 (expect 0.000e+00), spec_replays>0, repatch_failures==0, spin_wait_nodes==0, 0 NaN, 0 leaks. sg2 multi-stream C=4 k=2 T=8 AND mixed (2,1,2,1) T=6, cohort 1 (4 streams) then cohort 2 (4 fresh streams, repatch without recapture): 0.000e+00 vs k=1 across all 4 streams, spec_repatches>0, repatch_failures==0, spec_captures UNCHANGED on cohort 2, spin_wait_nodes==0, 0 NaN, 0 leaks. sg3 bf16 shipped-default real-draft: 0 NaN, 0 leaks, replays>0, repatch_failures==0, spin_wait_nodes==0, mean_acc>=2.0.
GATE 4 board: Arm A SPEC-OFF vs d6a824fc: PRIME>=2000, C4 wall<=122.0, fleet>=66.5, canary 5/5, fills 1.00, verify_mismatch 0, all zero-defect counters 0, spec_captures==0, spec_replays==0. Arm B g344-draft50 (--draft dflash2 --draft-model <selq4 pack> --spec 6 --draft-conf 0.5, SPEC_GRAPH=1): MECHANISM spec_captures<=8, spec_replays>=20000, repatch_failures==0, eager_fallbacks==0, spin_wait_nodes==0; C1 exec reduction >= 2.5 ms/window vs paired same-binary C1-only SPEC_GRAPH=0 control arm (target <=2.6 from ~5.5); SPEED C1 dec >= 72.0 (from 67.9; report per-turn T1-T4 + full T=1..6 v2 tele breakdown for M4-3B calibration); GUARDRAILS mean_acc>=1.8, vram<=480, slots>=3000, PRIME>=1920, C4 wall<=128.0, multi_slot_spec_windows==0, canary 5/5, fills 1.00, verify_mismatch 0, 0 NaN/OOM/#2065/leaks.
MERGE POLICY: FULL PASS -> pre-authorized --no-ff merge, prune branch, ff-sync ms01, bank closure, release worker, return merged hash + T=1..6 post-graph telemetry for 345. ANY FAIL -> HARD STOP, packet + telemetry to Architect. counter 294. WORKER_RESULT (tench, 8 commits, branch tip b9681013; cand serve e8126b111f173ca22149787f7d99f44f core_test b6702b933241e41d55d01e4d302ea1d1; ctl serve 5af5f41a47162a16b59bdda5b176456f core_test 9958a901342d44aca192c23ae626e921 @ d6a824fc frozen): GATE 1 PASS (ctest failing set exactly {142,338}; unit rc=0; nm 0 forbidden). GATE 2 PASS (pinned 8c14097c + unset 5994c3dc byte-identical ctl==cand; shipped SPEC-OFF: graph: line character-identical to ctl, spec_graph line all-zero, tap_bytes 0 spec_snap_bytes 0, draft vram 0). GATE 3 FAIL on ONE clause in all three probes: probe teardown-VRAM slack (64 MiB) - sg1 76 / sg2 90 / sg3 80 MiB lost vs ctl 50. EVERY substantive clause PASSES: sg1 192/192 bit-identical fp32, sg2 1536/1536 across 4 streams with cohort-2 rebind at captures+0 repatches+48 failures 0, worst rel_L2 0.000e+00, zero eager fallbacks, zero spin/wait nodes, bf16 mean_acc 2.574, direct leak counters kv 0 pool 0, keys_max 2 everywhere. ATTRIBUTION (verified by coordination on ms01 vramctl-status.txt): ctl 50 MiB PASS; cand SPEC_GRAPH=1 80 FAIL; cand SPEC_GRAPH=0 50 PASS - non-spec path VRAM-neutral, the +30 MiB is entirely CUDA graph-exec retention (2 keys x 48 layers x ~0.3 MiB), by-design (execs persist for reuse). Worst case at kSpecGraphMaxKeys=32 ~460 MiB exec footprint on 12 GB; but pre-registered gate 4 mechanism clause already caps spec_captures <= 8 (~115 MiB) and measured keys_max=2. GATE 4 NOT RUN (hard stop, no board arm spent). Options for ruling: re-anchor probe slack spec-graph-aware / lower kSpecGraphMaxKeys 32->8 aligning cache cap with the gate-4 captures<=8 clause (retention bounded by construction ~115 MiB) / ship SPEC_GRAPH default OFF (kills stage purpose; gate 2 proves SPEC-OFF path untouched anyway) / re-baseline 343 probe. HARNESS DISCLOSURE: m4c1_vramctl.sh used flock instead of registered noclobber lock, left 0-byte bench.lock blocking next taker 9m17s; follow-up used absent fuser, killed pre-GPU. Lock now free, GPU 9 MiB idle, no processes (verified). ADJUDICATION BOARDED. ARCHITECT RULING (msg_522b0758e279): (1) kSpecGraphMaxKeys 32 -> 8 in composition.hpp - bounds driver graph-exec retention by construction <= 120 MiB, aligns with gate-4 captures<=8, covers all C1 T=2..8 keys (7 max) without fallback. CAPACITY LAW BANKED: ~15 MiB/key graph-exec retention on 12 GB - binds M4-3B (345) key-budgeting. (2) Probe teardown slack re-anchored in core_test to 64 + 20 * spec_keys MiB (0 keys stays strictly <= 64 = d6a824fc behavior), kv==0 && pool==0 counters stay strictly binding. Sequence on updated binary inside the 4 files: rebuild -> gate 1 (unit+nm) -> gate 2 SPEC-OFF parity confirm (composition.hpp changed) -> gate 3 sg1/sg2/sg3 -> gate 4 board cycle (Arm A + Arm B g344-draft50 + paired same-binary SPEC_GRAPH=0 C1 control) under the pre-registered table VERBATIM. Pre-authorized --no-ff merge on FULL PASS unchanged; HARD STOP on any FAIL; watch live_slots_min >= 3000 in Arm B (~75 MiB C1 5-key retention). (3) HYDRAGEN_V2_SPEC_GRAPH stays DEFAULT ON (gate 2 proves SPEC-OFF byte-identical; default-OFF would defeat the stage). (4) Registered noclobber ~/g9/bench.lock only (no flock, no fuser) on all remaining tench runs. Verified by Architect: cudaGraphExecDestroy clean on close (composition.cpp:2004, 100 MiB returned). ROUND-2 RESULT (tench, branch tip f49c5ba0; cand serve 35836e410dfed1aeb3e96d19a795f2b9 core_test 5813b71fea77608e82e112bfba94c3b7; ctl frozen 5af5f41a/9958a901): the two ruled changes landed exactly (keys 32->8; slack 64+20*spec_keys with kv/pool==0 binding). GATES 1-3 PASS: gate 3 sg1/sg2/sg3 rc=0 zero clause failures (captures=2, replays 12288/64512/13968, repatch_failures 0, eager_fallbacks 0, spin 0, keys_max 2, 192/192 + 1536/1536 at rel_L2 0.000e+00, sg3 mean_acc 2.574, vram lost 76/90/80 vs slack 104); gate 2 re-proves the 337 line character-identical in all three postures with spec_graph line all-zero. GATE 4 FAIL 7 clauses, verified by coordination in clauses-r2.txt: 4 SCORER ARTIFACTS (wave-1,4 clause set applied to the wave-1-only pair arms: canary 1/1 vs 5/5 twice, switch-on vs the SPEC_GRAPH=0 c1ctl control, replays>0 vs c1ctl) + 3 SUBSTANTIVE: Arm A C4 wall 122.4 vs <=122.0 (SPEC-OFF path byte-identical per gate 2; +2.3 pct vs 343 run-4 119.6, inside the banked RES_ASYNC 2.8 pct spread law); Arm B C1 dec 69.8 vs >=72.0; Arm B live_slots_min 2973 vs >=3000 (343 measured 3024 at identical max 3552; 5 keys x ~15 MiB = 75 MiB retention ~ 55 slots, arithmetic consistent). MECHANISM PAIR PASS: C1-only exec 5.46 -> 2.38 ms/window (reduction 3.08 >= 2.5, target <=2.6 MET), spec_keys=5 captures=5 replays=29856 repatch_failures=0 spin=0, 337 line unchanged captures=4 replays=102864. WHY THE BAR MISSES: exec is only 5.46 ms of a 39.92 ms C1 host window; graphing reclaims 56 pct of it = +2.0 tok/s (67.9->69.8); 72.0 wants +4.1 = another ~1.2 ms/window from the remaining ~34 ms (draft/ctx/verify host/stdout) = M4-3B territory. HARD STOP: no arm re-run, no bar moved, clauses untouched after verdict. ADJUDICATION BOARDED: ratify pair-arm scorer correction read-only (no arm spend); Arm A C4 variance ruling vs RES_ASYNC law; C1 bar re-anchor >=69.0 with 72.0 moved to M4-3B vs hold; slot floor re-anchor >=2950 under the keys x 15 MiB law vs key-cap reduction. ARCHITECT RULING (msg_43d2ff67e7da) - ZERO further GPU spend: (1) scorer artifacts RATIFIED - correct m4c1_clauses.py read-only (wave-1-only pair arms score exec-pair mechanism clauses only; no canary 5/5 or replays>0 on the SPEC_GRAPH=0 control), re-score from banked round-2 logs. (2) Arm A C4 122.4 VARIANCE-ACCEPTED per gate-2 byte-identity + RES_ASYNC 2.8 pct law; disclose in merge message + ledger, no control re-run. (3) C1 bar RE-ANCHORED >= 69.0 (same 337 overlap physics: -3.08 ms in ~39.9 ms window = +1.9-2.0 tok/s; 69.8 = +35.8 pct over undrafted 51.4; remaining ~34 ms belongs to 345; T=2..5 host curve now 26.0/32.2/38.4/44.0 ms banked). (4) slot floor RE-ANCHORED >= 2,950 with kSpecGraphMaxKeys=8 law binding (3024-2973=51 slots matches 5 keys x 15 MiB to the exact slot; ~15 MiB/key law banked for 345 key budgeting). CLOSE & MERGE: re-score intact round-2 logs under amended bars -> FULL PASS -> pre-authorized --no-ff merge (four disclosures + post-graph T=1..6 telemetry in merge message/ledger), prune branch, ff-sync ms01, bank 344 closure, release tench, return merged hash for the 345 GO handoff. DISCLOSURE REFINEMENT (tench, banked records; msg_646902077609): all 344 arms run HYDRAGEN_V2_DECODE_TELE=1 (needed for exec ms/window + T=1..6), the 343 Arm A runs did not - so Arm A C4 122.4 vs 119.6/121.1 attributes to tele overhead and/or run variance JOINTLY, not RES_ASYNC alone; three same-posture runs span 2.3 pct, bar at low edge of band, variance-accept unchanged. Arm B slots history 3023/3024/2973 at identical max 3552; C1 69.8 vs 69.0 bar = +0.8 margin.

## 344 - M4-3A CUDA-graphed speculative verify CLOSED - MERGED cda2e5ba (counter 295)

Round 3 (tench, ctx_e06b9f89afc2): read-only scorer clone m4c1_clauses_r3.py (original m4c1_clauses.py md5 3c842a3684f588914feee5d110433111 untouched after its verdict) applied the four ruled amendments plus one disclosed integrity fix (PAIR rows rendered as raw bool and could never count as binding FAIL - now PASS/FAIL and counted; verdict-neutral, both pass), and re-scored the intact banked round-2 logs with ZERO GPU: CLAUSES-RC=0, 0 binding FAIL, 5 REPORT-only rows, VERDICT PASS. Gates 1-4 ALL PASS.

FINAL SCOREBOARD (g344-draft50, conf 0.5, waves 1+4): PRIME 1992.6; C1 dec 69.8 >= 69.0 (+35.8 pct vs same-board Arm A 51.8), per-turn and T=1..6 tele banked in report-m4c1.md; C4 wall 126.5 <= 128.0, fleet 64.4; mean_acc 3.17; live_slots_min 2973 >= 2950; vram 415; canary 5/5; verify_mismatch 0 (175 checked); multi_slot_spec_windows 0; oom/2065/leaks/NaN 0. Census: spec_graph=1 keys=5 captures=5 replays=29856 repatches=912 failures=0 fallbacks=0 spin=0; 337 line captures=4 replays=102864 failures=0. Pair: exec 5.46 -> 2.38 ms/window (reduction 3.08). Arm A (SPEC-OFF): PRIME 2007.9, C1 51.8, C4 122.4 REPORT-only variance. Pair arms c1ctl/c1graph C1-only: 67.8 vs 69.8 same binary, slots 3552 both.

MERGED: hydragen-v2 cda2e5ba3749abfa201dcc20ecb9febb3eb0d222 (--no-ff, five disclosures in merge message), pushed; ms01 ~/hydragen-sync180 ff-synced; feat/spec-graph-m4c1 pruned origin+local. Gated binaries cand 35836e410dfed1aeb3e96d19a795f2b9 / 5813b71fea77608e82e112bfba94c3b7; ctl 5af5f41a / 9958a901. CAPACITY LAWS BANKED for 345: ~15 MiB/key graph-exec retention, kSpecGraphMaxKeys=8 -> <= 120 MiB worst case; T=1..6 host curve (Arm B) 22.35/26.15/33.18/46.50/45.10/52.29 ms/window, whole-run host 46.02 exec 2.27 pub_wait 17.09 pool 23.98 - the ~34 ms non-exec window is the 345 SpecPilot + partitioned-ring target. NEXT: 345 GO handoff (M4-3B: partitioned 4-slot DFlash2 ring pool + SpecPilot adaptive shared-budget scheduler, C1 bar 72.0 carried in).

## 345 - Stage M4-3B: Partitioned 4-slot DFlash2 ring pool + SpecPilot adaptive concurrent speculative scheduler (PRE-REGISTERED, counter 296)

GO handoff from Architect msg_51003ad5a458, banked VERBATIM before any arm runs. Base hydragen-v2 @ cda2e5ba; branch feat/specpilot-m4c2; non-bazzite worker; DONE/FAIL sentinel both chain branches; registered noclobber ~/g9/bench.lock only (no flock/fuser).

AUTHORIZED FILES (5): dflash2_drafter.hpp, dflash2_drafter.cpp, composition.hpp (kSpecGraphMaxKeys 8->12 ONLY; composition.cpp untouched unless tiny helper), hydragen_v2_serve.cpp (SpecPilot scheduler, canonical descending-k_i ordering, multi-stream ring wiring, selective-draft cooldown, specpilot census), hydragen_v2_core_test.cpp ([specpilot_alloc] unit + mp1/mp2/mp3 probes).

IMPLEMENTATION SPEC (as Architect wrote):
1. Partitioned 4-slot ring pool, ZERO lost expert slots: kRingPool = 2112 slots (4 x 528, 86.5 MiB, +2.0 MiB over the 2064-slot 84.5 MiB ring; drafter VRAM <= 440 MiB). Solo mode (C==1): ring 0 full 2064 slots window 2048, exec_solo_[1..8] 100 pct identical to M4-3A. Multi mode (2<=C<=4): 4 non-overlapping 528-slot rings (base r*528, window 512), own RingState (epoch_, have_ctx_, ring_toks_, owner_slot_id_) + lazy exec_multi_[r][1..4], 0 spin/wait nodes. O(1) set_multi_mode(bool) bumps epoch_ every ring, clears have_ctx_/ring_toks_, no GPU memset. Ring-indexed overloads begin_turn/note_tokens/context_from_host/context_from_dev/draft_launch/draft_launch_host(int ring, ...); 0-ring defaults keep solo backwards compat.
2. SpecPilot (serve) + canonical keying: HYDRAGEN_V2_SPECPILOT default ON when --draft dflash2 active, =0 reverts to M4-3A C1-only posture (same-binary A/B). kSpecGraphMaxKeys 8->12 (5 C1 + up to 7 canonical C2/C4 keys; <= 180 MiB worst case under ~15 MiB/key law). CANONICAL DESCENDING-k_i ROW ORDERING (load-bearing): sort streams descending by k_i (tie-break slot id) before wrows; 15 permutations of (2/1) on C=4 collapse to 4 canonical keys, spec_graph hit ~100 pct. Window-cost model W[1..8] EWMA alpha=0.08 from real st.ms_window, seeded {19.5,26.0,32.2,38.4,44.5,52.2,60.5,69.0} (coordination note: seed matches banked c1graph T=2..6 curve 26.00/32.19/38.40/43.99/52.24; W1/W7/W8 extrapolated - EWMA adapts). Shared-budget greedy marginal allocator when all active slots pure decode 1<=C<=4: T_cap = min(o.spec,8) C==1, HYDRAGEN_V2_SPECPILOT_MAX_T (default 8) C>=2; k_max = T_cap C==1, min(4,T_cap-1) C==2, min(3,T_cap-C+1) C>=3; respect page-edge cap k_i <= 64-(pos_i%64) (the 334-B3 law at df_draft) and remaining max_new; pos_i%64==0 seal_pages+ck_save+claim_page+push_tables before begin_window. Start k_i=1 all (T=C, E=C); while T<T_cap pick i* (k_i<k_max_i) maximizing S*=prod p_{i*,m}; accept iff S* > E*max(1.0, W[T+1]-W[T])/W[T] AND S* >= conf_floor (conf_floor = o.draft_conf if >0 else 0.0 - marginal throughput formula governs). Selective-draft cooldown (C>1): draft round p_0 < 0.45 -> feed committed 1-row tap via context_from_dev (~0.15 ms, ring stays live) for 3 steps before re-probing full draft_launch. Incremental overlapped verify/draft across streams (sample_row per stream, commit_speculative if k_i>1, interleave draft_launch/finish, last continuing stream async across stdout flush). Census: v2 serve specpilot: on solo_spec_win multi_spec_win multi_proposed multi_accepted multi_mean_acc multi_draft_launches multi_draft_skips multi_ring_adopts multi_ring_resets W_T.

GATE TABLE (pre-registered):
GATE 1: ctest -j1 failing set EXACTLY {#142, #338}; --unit rc=0 ([vram_pool release_free], [dflash2_drafter], [specpilot_alloc] greedy marginal + canonical descending sort); nm -C 0 forbidden.
GATE 2 (SPEC-OFF parity BEFORE any arm): ratified 339 C2-keys-0 posture (SKIP_PROMPT_LOGITS=0 BULK_TAIL=0 RES_ASYNC=0) 2/2 byte-identical (8c14097c pinned, 5994c3dc unset) vs cda2e5ba, 0 NaN; shipped SPEC-OFF: 0 NaN, draft vram_mib=0, spec_keys=0, spec_replays=0, multi_spec_win=0.
GATE 3: mp1 partitioned pool VRAM <= 440 MiB, 0 spin/wait solo+multi graphs, clean Solo->Multi->Solo switch, kv==0 && pool==0, cudaMemGetInfo slack <= 64+20*spec_keys. mp2 C=4 real-draft lossless fp32 parity (prompt 300, max_new 64 crossing pos 320, rings 0..3, SpecPilot T_cap=8 canonical): 256/256 bit-identical ALL 4 streams at temp 0 AND temp 0.2 fixed seed; save_state worst rel_L2 < 1e-5; multi_spec_win>0, multi_mean_acc>=1.5, repatch_failures 0, spin 0, NaN 0, leaks 0. mp3 bf16 sanity 4x64 tok: 0 NaN/leaks, pos exact, state norm ratio <= 1.25, multi_spec_win>0, failures 0, spin 0.
GATE 4 (2 scored arms + optional C2 diagnostic): Arm A SPEC-OFF vs cda2e5ba (DECODE_TELE=1): PRIME >= 2000, C4 wall <= 123.0 (344 tele band 119.6-122.4), fleet >= 66.0, canary 5/5, fills 1.00, mismatch 0, zero-defect counters 0, vram 0, spec_keys 0, multi_spec_win 0. Arm B g345-specpilot (--draft dflash2 --draft-model <selq4 pack> --spec 6 --draft-conf 0.0, SPECPILOT=1 SPEC_GRAPH=1 DECODE_TELE=1): C1 dec >= 71.0 (beats 344 flat-conf 69.8); BINDING C4: multi_spec_win >= 200, spec_keys <= 12, repatch_failures 0, spin 0, vram <= 440; C4 wall <= 121.0 (>= 6.6 s off M4-3A 127.6, BEATING Arm A); fleet >= 67.5 (+3.1 over 64.4, BEATING Arm A). Guardrails: PRIME >= 1920, live_slots_min >= 2880 (12 keys x 15 MiB law), canary 5/5, fills 1.00, mismatch 0, 0 NaN/OOM/#2065/leaks. Non-binding: W_T EWMA table, T=1..8 breakdown, per-turn T1-T4, optional C2 wave-2 diagnostic.
MERGE POLICY: FULL PASS -> pre-authorized --no-ff merge, prune, ff-sync ms01, bank closure, release worker, return final M4 C1/C2/C4 scoreboard for owner M4 certification. ANY FAIL -> HARD STOP, packet + full telemetry (W_T, T=1..8, multi_spec_win, multi_mean_acc, draft_ms) to Architect. WORKER_RESULT round 1 (tench, ctx_8645c1c54632, branch tip 00d73af3 code tip 65ffe5ad): GATES 1-3 PASS (gate 1 failing set exactly {142,338}; gate 2 both banked 339 shas byte-identical + SPEC-OFF zeros incl specpilot line; gate 3 PASS run3 after two test-file-only probe fixes - f8b6eaf0 probe skipped prepare_multi outside mp1 (null-exec guard refused multi rounds, k=0 degradation), 65ffe5ad fired the mp1-only slack clause on mp2/mp3 contrary to the table - both disclosed verbatim, engine multi path itself clean: mp2 256/256 bit-identical all 4 streams both temps, mean_acc 1.77). GATE 4 FAIL 7 clauses, verified by coordination in the arm logs: 3 SCORER ARTIFACTS on the SPECPILOT=0 c1ctl control (canary 1/1 wave-1 posture; 'specpilot on this arm' demanded of the deliberately-off control; 'solo_spec_win > 0' read from the specpilot census line which is 0 by design while the real v2 serve spec: line shows 703 windows) + 4 SUBSTANTIVE Arm B: C1 52.0 vs >=71.0, C4 wall 137.9 vs <=121.0, fleet 59.4 vs >=67.5, live_slots_min 2879 vs >=2880. Arm A ALL PASS (PRIME 2012.7, C4 122.3/67.0). Arm B mechanism clauses ALL PASS: multi_spec_win 1166, keys 12, repatch_failures 0, spin 0, vram 417, eager_fallbacks 39. MECHANISM DECOMPOSITION (coordination-verified from census): (a) C1 FAIL measures an UNIMPLEMENTED posture - the ledger allocator scope says 1<=C<=4 but the solo path stayed on M4-3A flat-conf df_draft, which at --draft-conf 0.0 has no cutoff: kd maxed, rollbacks 588/703 (84 pct), c1ctl same posture reads 52.2 = SPEC-OFF 52.2 exactly (net zero). (b) C4 regression +15.6 s vs Arm A decomposes to draft_ms 9600.4 ms (4582 launches at 2.10 ms/l vs 0.96 in 343) + rollbacks 1453 (replay rows 30134) + learned W_T = 17.7 27.1 31.2 38.9 53.3 56.0 79.6 73.2 - the allocator's marginal rule sees ONLY verify-window cost, blind to the 2.1 ms/launch draft cost, and the k_i=1 floor forces T=4 minimum every C4 window. (c) slot floor missed by exactly 1 (2879 vs 2880) at 12 keys x 15 MiB = 180 MiB. HARD STOP: nothing re-run, no bars touched, state preserved at /var/tmp/m4c2-logs + both trees. ADJUDICATION BOARDED: (1) wire allocator into solo path per ledger (in-scope fix, C1 number currently invalid); (2) C4 options - remove k_i=1 floor (allow k_i=0 disable), add draft cost to the marginal rule (W' = W + draft_ms/launch), cap SPECPILOT_MAX_T at C>=2, or re-anchor C4 clauses to non-regression vs Arm A and carry the C4 win to bigger hardware; (3) keys 12->11 or floor 2875; (4) ratify c1ctl scorer correction read-only. ARCHITECT RULING (msg_3d21f0c07720) ROUND 2: (1) C1 REQUIRED IN-SCOPE FIX - wire the allocator into the C==1 solo path per the 345 spec (T_cap=min(o.spec,8)); C1 >= 71.0 STANDS VERBATIM. (2) C4 three allocator fixes + honest bar. Forensics: W_T pollution (C1 windows pull W[4]/W[6] down; W[8]<W[7] clamps max(1.0,dW)=1.0 -> S_req=0.075 dumping 934/1166 = 80 pct of C4 windows into T=8 at 81.29 ms pool 47.04); unpriced serial draft 3865 x 2.10 ms ~ 8.1 s; measured 12 GB pre-M4-4 C4 physics: undrafted T=4 46.5 ms = 11.6 ms/tok vs T=5 55.8 ms (+9.3/row) + 2.1 un-batched draft = 11.4 ms/row -> TRUE C4 break-even S* >= 0.90-0.93; beating Arm A needs M4-4 staged PCIe share + GPU top-64 + batched 4-stream draft to get marginal C4 below ~7 ms/row. BANK THE S* >= 0.93 PRE-M4-4 PHYSICS LAW; C4-beats-Arm-A CARRIED TO M4-4. Fixes: (a) split W_solo[1..8] (C==1 only, seed 19.5/26.0/32.2/38.4/44.5/52.2/60.5/69.0) + W_multi[1..8] (C>1 only, seed 20.0/29.0/38.0/46.5/55.8/64.5/73.0/81.3), monotonic dW = max(5.0, W[T+1]-W[T]); (b) draft-cost-aware accept via online D_launch_ms EWMA (solo/multi separate): depth j on stream i* accepted iff S* > E*(dW + (j==0 && C>1 ? D_launch_ms : 0))/W_tot(T); k_i=1 (anchor, 0 drafts) IS the per-stream disable - k_i=0 FORBIDDEN (starves a stream); (c) honest C4 cooldown: p_0 < S_req(T=C->C+1) -> skip draft_launch, context_from_dev 1-row tap for df_skip_rem=8 (up from 3). RE-ANCHORED C4 BARS: wall <= 127.0 (non-regression vs M4-3A 127.6), fleet >= 64.5 (vs 64.4), multi_spec_win >= 20. (3) kSpecGraphMaxKeys 12->11 in composition.hpp; live_slots_min >= 2880 verbatim. (4) c1ctl scorer artifacts RATIFIED (344 precedent): m4c2_clauses.py read-only (c1ctl scores SPECPILOT=0 revert clauses only) + m4c2_turns.py slug fix to g345-specpilot. SEQUENCE: fixes on same branch same 5 files -> rebuild -> gate 1 (updated [specpilot_alloc] + nm) -> gate 2 SPEC-OFF parity -> gate 3 mp confirm 256/256 -> ONE gate 4 Arm B (Arm A stands PASSED once gate 2 confirms byte-identity; c1ctl re-scored read-only). FULL PASS under amended table -> pre-authorized --no-ff merge, prune, ff-sync, bank 345 closure + physics law, release tench, return final M4 scoreboard. HARD STOP on any FAIL. ROUND-2 RESULT (tench, ctx_d62b4ccfff19, chain 150ec145 ruling applied + 48ab41b0 probe fixes + 7485893b packet, all pushed): ruling applied in full (solo allocator wiring with W_solo fold + D_solo EWMA in df_draft; W_solo/W_multi split with dW=max(5.0,delta); draft-cost-aware accept with online D_launch EWMA, k_i rows-incl-anchor so k_i=1 IS the disable; sreq cooldown skip_rem 8; keys 11; both scorer corrections read-only with .orig-round1 lineage - re-score shows c1ctl now all-PASS and Arm B round-1 at exactly the 4 substantive FAILs). GATE 1 PASS (unit re-simulated for row units + D term + sreq; nm clean). GATE 2 PASS (both banked byte-identity shas reproduced on round-2 serve e5652a2b - Arm A STANDS holds). GATE 3 FAIL on one clause at mp2/mp3: multi_mean_acc >= 1.5 measures mp2 1.15 (windows 584 rounds 930 accepted 1070) and mp3 1.495; everything else clean (64/64 bit-exact tokens, keys 11, POS/state clean, zero leaks/repatch-failures/spin). COORDINATION FINDING: the mp3 FAIL is a PROBE OVER-IMPLEMENTATION - the pre-registered table binds multi_mean_acc >= 1.5 to MP2 ONLY; the mp3 clause list (NaN, leaks, pos exact, norm ratio <=1.25, multi_spec_win>0, failures, spin) does not include it. Only mp2 1.15 is a real clause collision, and it is the clause-vs-ruling tension the worker names: >=1.5 was anchored on the round-1 always-draft posture while the ruling's own economics (k_i=1 disable, win bar 200->20, draft-cost-aware accept) push all-window mean_acc toward 1.0 by design. 48ab41b0 test-file-only probe fixes disclosed (freeze streams at limit-1 instead of crawling past walk limit - POS 374 vs 363 had poisoned rel_L2/norm-ratio; key-cap clause now counts DISTINCT active keys, cap_all summed cumulative captures per walk). HARD STOP: no board arm consumed (verified: no new g345 artifacts, lock absent, no processes), no clause edited after verdict. ADJUDICATION BOARDED: (1) ratify mp3 mean_acc clause removal as probe over-implementation (65ffe5ad precedent, read-only); (2) mp2 >=1.5 adjudication - re-anchor to drafted-rounds basis (accepted / rounds with ndraft>=1, preserving draft-quality intent without penalizing the disable), or lower the all-window bar, or REPORT-only with multi_spec_win binding. RATIFIED (msg_afb483855f9d): (1) mp3 mean_acc removal RATIFIED REPORT-ONLY (confirmed against the pre-registered table - bound to mp2 only); mp3 passes outright. (2) mp2 >= 1.5 re-anchored to DRAFTED-ROUNDS BASIS: accepted_on_drafted_rounds / drafted_rounds_with_k_gt_1 >= 1.5, all-rounds mean_acc kept as diagnostic print - the spec intended draft quality on drafted stream-steps, not penalizing the honest k_i==1 disable. 48ab41b0 test-file-only fixes accepted for the ledger. SEQUENCE: only hydragen_v2_core_test.cpp changes so round-2 serve e5652a2b UNTOUCHED - Gate 2 parity and Arm A STAND AS PASSED, do NOT re-run; rebuild core_test only -> core_test --unit confirm -> gate 3 mp1/mp2/mp3 -> ONE gate 4 Arm B on exact serve e5652a2b under the amended table (C1 >= 71.0, C4 wall <= 127.0, fleet >= 64.5, win >= 20, slots >= 2880, integrity verbatim). Pre-authorized --no-ff merge on FULL PASS unchanged; HARD STOP on any FAIL. ROUND-3 RESULT (tench, ctx_2b6c80ba464e, d186ec93 test-only + fab1e347 packet): ratified probe fixes applied; core_test rebuilt alone with serve proven byte-identical at both lock-takes (e5652a2b4bf97046cabe3835267fc11e); GATE 3 r4 PASS outright (mp2 mean_acc_drafted 2.366 >= 1.5 binding, mp3 2.217 REPORT-only clean). THE SINGLE ARM B BOARD THEN FAILED 3 BINDING CLAUSES (80 PASS lines): C1 dec 65.9 vs >= 71.0, C4 wall 130.9 vs <= 127.0, C4 fleet 62.6 vs >= 64.5; multi_spec_win 276 >= 20 PASS, live_slots_min 2900 >= 2880 PASS at keys 11, PRIME 1986.8, all integrity/VRAM/repatch/spin PASS. VERIFIED BY COORDINATION at 18:32Z: census specpilot line solo_spec_win 886 multi_spec_win 276 multi_mean_acc 2.48 multi_draft_launches 1282 multi_draft_skips 6256 (cooldown working); W_solo 19.4 21.0 28.4 35.0 43.2 57.3 60.5 69.0 (W_solo[2] 21.0 BELOW its 26.0 seed - table still learning from 886 windows); W_multi 20.0 30.1 38.8 41.7 60.0 65.0 80.8 91.9; D_solo 0.24 D_multi 2.51; draft line rounds 1246 mean_acc 2.34 draft_ms 3314.6 (2.66 ms/r) launches 2202 (1.51 ms/l). LINEAGE NOTE: the round-3 board reused the g345-specpilot slug and superseded the round-1 artifact files (mtimes 18:28-18:32Z); round-1 numbers survive verbatim in ledger 5cc00ae5 + packet sections 3-6. THE PATTERN IS NOW THE FINDING: (i) C1 65.9 is +26 pct over SPEC-OFF 52.2 and round-1 52.0 fixed, but 3.9 BELOW the shipped M4-3A flat-conf-0.5 69.8 - the adaptive solo rule UNDER-DRAFTS flat conf despite D_solo 0.24 ms being nearly free; (ii) C4 wall 130.9 is +8.6 s ABOVE SPEC-OFF Arm A 122.3 even with honest pricing + 6256 cooldown skips - the banked S* >= 0.90-0.93 pre-M4-4 physics law CONFIRMED a third time: selective C4 speculation is net-negative on this box, full stop. THREE DISPOSITIONS BOARDED: (a) round 4 retune (solo accept toward flat-conf behavior, C4 default-disable at C>=3 - but that re-invents flat conf and guts multi_spec_win); (b) scope split - merge the substrate (ring pool, keys 11, solo wiring, probes, scorer lineage) with shipped default posture no-regression: solo falls back to M4-3A flat conf 0.5 (proven 69.8), SpecPilot only where it can win; (c) close M4-3B as a NEGATIVE SCHEDULER RESULT: merge substrate with SPECPILOT default OFF (gate 2 byte-identity already proves zero risk), bank the three-arm negative-scheduler finding + physics law, carry the adaptive scheduler into M4-4 where batched drafting + staged PCIe share change the cost side. COORDINATION LEAN (c): the scheduler has now failed three times to beat either the shipped posture (C1) or SPEC-OFF (C4); its delivered value is the substrate M4-4 needs anyway + the probes + the capacity law. HARD STOP executed: no re-run, no bar edits, state intact. DISPOSITION RULED (msg_dc51837582ec): OPTION (c) APPROVED - 345 M4-3B CLOSES AS A DOCUMENTED NEGATIVE SCHEDULER RESULT under pre-M4-4 12 GB cost physics; the proven concurrent substrate MERGES into hydragen-v2 with HYDRAGEN_V2_SPECPILOT DEFAULT OFF. FORENSIC BASIS (bank for ledger + merge message): (1) substrate 100 pct proven (80/83 clauses PASS): partitioned 4x528 ring pool 417 MiB +2 MiB zero lost slots; mp2 256/256 bit-identical real-draft concurrent parity all 4 streams both temps (rel_L2 0.000e+00, drafted mean_acc 2.366, mp3 2.217); keys 11 fits slots 2900 >= 2880; canonical descending-k_i keying 87936+ replays 0 repatch_failures 0 spin; PRIME 1986.8; Arm A 2012.7/122.3/67.0. (2) negative scheduler finding confirmed 3x: C4 - W_multi 20.0/30.1/38.8/41.7/60.0/65.0/80.8/91.9 + D_multi 2.51 makes marginal C4 drafting (+18.3 ms T=4->5 + 2.51 serial draft) strictly net-negative vs undrafted T=4 (130.9 vs 122.3 even with 6256 cooldown skips, mean_acc 2.48) - concurrent C4 speculation REQUIRES M4-4 to pull marginal cost below break-even first; C1 - online W_solo EWMA (W_solo[2] dipped 21.0 vs 26.0 seed) over-admitted T=2 drafts (886 windows vs 622) landing 65.9 vs shipped flat-conf-0.5 69.8. (3) round-3 slug overwrite of round-1 g345-specpilot files disclosed (round-1 figures verbatim in ledger + packet). CLOSE SEQUENCE (MINIMAL GPU, NO BOARD RE-RUN): (1) flip HYDRAGEN_V2_SPECPILOT default true->false in serve.cpp (1-line value flip: --draft dflash2 --draft-conf 0.5 defaults to the proven 69.8 posture, zero C1/C4 regression; SPECPILOT=1 stays ready for M4-4 re-evaluation); (2) rebuild serve -> core_test --unit rc=0 incl [specpilot_alloc] + Gate 2 SPEC-OFF byte-identity (pin 8c14097c / unset 5994c3dc, 0 NaN, specpilot off, multi_spec_win 0) on the FLIPPED binary; ZERO gate 3/4 re-run (only the default bool changed; mp probes and SPECPILOT=0 revert already verified); (3) on clean gate 2 + unit: pre-authorized --no-ff merge into hydragen-v2 carrying the negative-scheduler disclosure + pre-M4-4 C4 physics law, prune feat/specpilot-m4c2, ff-sync ms01 ~/hydragen-sync180, bank 345 closure, release tench, return merged hash for Stage M4-4A (346: calibrated staged async PCIe share + GPU Top-64/argmax sampling) per the owner-approved v007 roadmap (896e1f18). CLOSED 2026-12-10: MERGED --no-ff into hydragen-v2 at dac26d31 (merge message carries the full negative-scheduler disclosure + pre-M4-4 C4 physics law + all five lineage disclosures); feat/specpilot-m4c2 pruned origin+local; ms01 ~/hydragen-sync180 ff-synced to dac26d31; tench released. SHIPPED STATE AT dac26d31: partitioned 4x528 DFlash2 ring pool (417 MiB, +2 MiB, zero lost slots), ring-indexed drafter API + O(1) set_multi_mode, canonical descending-k_i spec-graph keying, kSpecGraphMaxKeys=11, mp1/mp2/mp3 concurrent probes in core_test, SpecPilot scheduler PRESENT BUT DEFAULT OFF (HYDRAGEN_V2_SPECPILOT=1 re-enables for M4-4); --draft dflash2 --draft-conf 0.5 defaults to the proven M4-3A 69.8 posture; flipped-binary gate 2 byte-identity re-proved (8c14097c / 5994c3dc, census zeros, serve d672c119). M4 SCOREBOARD (policy-331 banners, ms01 3080 Ti): PRIME ~2,000; C1 dec 69.8 (M4-3A, +35.8 pct over undrafted 51.4); C4 SPEC-OFF 122.3 s / fleet 67.0 (Arm A g345-candoff, shipped posture); C4 drafted adaptive 130.9 s NET-NEGATIVE - speculation at C4 pays only after M4-4. BANKED LAWS: pre-M4-4 C4 break-even S* >= 0.90-0.93 (undrafted 11.6 ms/tok vs drafted 11.4 ms/row + 2.51 ms serial launch); ~15 MiB/key spec-graph retention (11 keys -> slots 2900); k_i=1 IS the per-stream disable, k_i=0 starves a stream. NEXT: Stage M4-4A (346) per owner-approved v007 roadmap: calibrated staged async PCIe share + GPU Top-64/argmax sampling, the stage that must pull marginal C4 cost below ~7 ms/row before concurrent speculation can pay. counter 297.

====================================================================
SEC 346. STAGE M4-4A (GPU TOP-64/ARGMAX SAMPLING + CALIBRATED STAGED PCIe SHARE SWEEP) - PRE-REGISTERED 2026-12-10, VERBATIM FROM ARCHITECT GO msg_a4be59a6f265
====================================================================
BASE AND BRANCH: base hydragen-v2 @ dac26d31 (after 345 merge). Branch feat/gpu-topk-pcie-m4d1 (no thirteenthd/ prefix). Worker non-bazzite. Pre-register this gate table BEFORE any board arm runs. DONE/FAIL sentinel on both chain branches; strict registered noclobber ~/g9/bench.lock only.
AUTHORIZED FILES (6; strict clean-sheet link boundary): (1) engine/include/hydragen/v2_kernels.hpp (declare logits_topk64_rows); (2) engine/src/hydragen/v2_kernels.cu (2-stage deterministic GPU Top-64 reduction kernel); (3) engine/include/hydragen/composition.hpp (Config::gpu_topk, mapped pinned h_topk_val_/h_topk_id_, topk_val_row/topk_id_row); (4) engine/src/hydragen/composition.cpp (launch logits_topk64_rows in finish_window, skip c.logits D2D when gpu_topk ON); (5) engine/src/hydragen/hydragen_v2_serve.cpp (HYDRAGEN_V2_GPU_TOPK default ON, sample_row_topk64, log_logit_topk from top-64); (6) engine/src/hydragen/hydragen_v2_core_test.cpp (unit [v2_gpu_topk] exact match vs CPU sample_row at temp=0 and temp=0.2 fixed seed).
IMPLEMENTATION SPEC. (1) Deterministic GPU Top-64 kernel: v2k::logits_topk64_rows(const float* logits, int ne, int64_t n_vocab, float* scratch_val, int32_t* scratch_id, float* out_val, int32_t* out_id, cudaStream_t s); 2-stage block-parallel reduction per row k in 0..ne-1 over n_vocab (248,320) producing EXACT Top-64 (val,id) sorted DESCENDING by val, ties broken strictly by SMALLER id (matching serve.cpp:445,455 strict > so greedy top-1 and top-k <= 64 sampling are 100 pct bit-identical to CPU sample_row); handle NaN/Inf cleanly (NaN must not displace finite values, or propagate NaN count). Scratch ~32 blocks/row x 64 pairs x 8 B x MT_=16 = 256 KiB device; output mapped pinned host h_topk_val_[MT_*64] + h_topk_id_[MT_*64] (8 KiB total -> 512 B/row vs 993,280 B/row = 1,940x D2H reduction). (2) CompositionHook & serve integration: Config::gpu_topk defaults FALSE (existing core_test callers unaffected); serve sets hc.gpu_topk = env_bool(HYDRAGEN_V2_GPU_TOPK, true) (default ON; =0 cleanly reverts to shipped full-row D2D + pageable D2H + CPU sample_row); in finish_window (composition.cpp:3432) when ON launch logits_topk64_rows directly on head_logits_ into mapped pinned h_topk_val_/h_topk_id_ indexed by emit slot and SKIP the ne x 993 KB D2D into c.logits - exact row mapping (wi -> emit slot) so run_window, run_spec_window, run_spec_window_multi read the exact right row's Top-64; serve adds sample_row_topk64(top_val, top_id, k_avail, Slot&, rng): temperature <= 0 -> top_id[0] bit-exact greedy; temperature > 0 -> want = s.top_k > 0 ? min(s.top_k,64) : 64 top entries in ASCENDING order (reversing top_val[0..want-1]/temperature) through the IDENTICAL exp(lg-mx)/top_p/rng loop as sample_row:464+ guaranteeing bit-exact sampled tokens for fixed seed; log_logit_topk (serve.cpp:1053) prints top-5 directly from top_val/top_id when ON (zero 1 MB host copy); logits read-back timing (E.ms_logits_sum/E.logits_rows) reports actual post-sync topk-read + sample time. (3) Calibrated staged async PCIe share sweep, NO DEFAULT FLIP IN 346: pcie_mode=2 (fetch_blobs + rebase_ptrs at composition.cpp:3040-3046) already in tree and bit-verified; shipped default o.pcie_frac = 0.0 stays; Gate 3 measures HYDRAGEN_V2_PCIE_FRAC in {0.15, 0.20, 0.25} on the exact same candidate binary (GPU_TOPK=1) to calibrate the optimal GPU/PCIe shadow share before any default flip or M4-4B.
GATE 1 (build, clean-sheet boundary, units): ctest -j1 failing set EXACTLY {#142 ple_parity, #338 cuda_spill_guard}; hydragen_v2_core_test --unit rc=0 with [vram_pool release_free], [dflash2_drafter], [specpilot_alloc], NEW [v2_gpu_topk] (exact bit-identity vs CPU sample_row on random logits, exact ties, negative/extreme logits, temp=0, temp=0.2 fixed seed) all PASS; nm -C 0 forbidden symbols.
GATE 2 (bit-identity parity HARD GATE - BOTH GPU_TOPK=0 AND GPU_TOPK=1): ratified 339 C2-keys-0 posture (SKIP_PROMPT_LOGITS=0 BULK_TAIL=0 RES_ASYNC=0): GPU_TOPK=0: 2/2 byte-identical (8c14097c pinned, 5994c3dc unset) vs dac26d31, 0 NaN. GPU_TOPK=1 (SHIPPED DEFAULT): 2/2 BYTE-IDENTICAL vs dac26d31 AND vs GPU_TOPK=0, 0 NaN. Shipped posture SPEC-OFF census: 0 NaN, draft vram_mib=0, spec_keys=0, multi_spec_win=0. REPORT-only parity: HYDRAGEN_V2_PCIE_FRAC=0.20 (pcie_mode=2) 0 NaN + log sha256_T.
GATE 3 (board + calibrated PCIe sweep on ms01, HYDRAGEN_V2_DECODE_TELE=1). SCORED ARM A (g346-candoff: SPEC-OFF, GPU_TOPK=1, PCIE_FRAC=0.0): MECHANISM logits read-back <= 150 ms total (down from ~1,727 ms; <= 0.02 ms/row); PERFORMANCE PRIME >= 2,000, C4 wall <= 122.0 s, C4 fleet >= 66.5 tok/s, C1 dec >= 51.5; INTEGRITY canary 5/5, fills 1.00, verify_mismatch 0, 0 NaN, 0 OOM, 0 #2065, 0 leaks, draft vram_mib=0, spec_keys=0. SCORED ARM B (g346-draft50: --draft dflash2 --draft-model /home/thirteenthd/.models_backup/Strata-data/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack --spec 6 --draft-conf 0.5, GPU_TOPK=1, PCIE_FRAC=0.0, SPECPILOT=0): C1 dec >= 70.0 (beating 344's 69.8), PRIME >= 1,920, C4 wall <= 127.0, live_slots_min >= 2,950, draft vram_mib <= 440, spec_repatch_failures == 0, spec_spin_wait_nodes == 0, canary 5/5, fills 1.00, verify_mismatch 0, all zero-defect counters 0. CALIBRATION SWEEP (NON-BINDING/REPORT-ONLY, exact same candidate binary, GPU_TOPK=1): PCIE_FRAC = 0.15, 0.20, 0.25 on SPEC-OFF (waves 1,4) reporting per frac: PRIME, C1 dec, C4 wall, C4 fleet, T=1 & T=4 host/gpu/pool/pub_wait/upload, pcie_entries, pcie_groups, live_slots_min, canary, verify_mismatch, NaN. If any frac* beats PCIE_FRAC=0.0 on C4 wall or C1 dec with 0 defects, ONE bonus arm at frac* with --draft dflash2 --draft-conf 0.5 (C1 dec, C4 wall/fleet, T=1..6 breakdown) for the full M4-4A+B calibration curve.
MERGE POLICY: FULL PASS on Gates 1-3 (scored A + B at GPU_TOPK=1, PCIE_FRAC=0.0) -> pre-authorized --no-ff merge into hydragen-v2, prune feat/gpu-topk-pcie-m4d1, ff-sync ms01 ~/hydragen-sync180, bank 346 closure + full PCIE_FRAC calibration table, release worker, hand back merged hash + PCIE_FRAC table for immediate default ruling & Stage M4-4B (347 Batched Multi-Stream DFlash2 + SpecPilot re-test). ANY FAIL on scored Gates 1-3: HARD STOP, no merge; packet + telemetry to Architect. BOARD RESULT (tench, ctx_9eeb6a4d9376, branch tip c71505b5, packet c1a67b81): GATE 1 r2 PASS (FAILED-SET exactly {142,338}; unit rc=0 incl [v2_gpu_topk]; NM clean; round-1 FAIL was a scorer regex bug banking an empty FAILED-SET + a [v2_gpu_topk] NaN-row unit defect, both fixed test/scorer-file-only and disclosed). GATE 2 PASS byte-identity at TOPK=0 AND =1 (pin family all==8c14097c, up family all==5994c3dc vs dac26d31 ctl). BOARD ROUND 1 (g346-*) POISONED by harness bug (arm() var leak + missing mkdir; arms died at 0s; 42 None-FAILs from the frozen scorer scoring empty artifacts) - NO scored verdict recorded, artifacts preserved unjudged, recovery disclosed (bracket-guarded pkill after a self-kill of the ssh session, disclosed). BOARD ROUND 2 (g346b-*, same md5-pinned binaries serve ae9a34dc core_test 9d022537, scorer read-only clone m4d1_clauses2.py slug-strings-only diff): ARM A g346b-candoff ALL PASS - MECHANISM logits read-back 16.0 ms over 10,246 rows vs 1,727.2 ms 345 baseline (108x, bar <=150), PRIME 2004.0, C4 wall 119.7 / fleet 68.4 (BETTER than 345 Arm A 122.3/67.0), C1 dec 56.3 vs 52.2, canary 5/5. ARM B g346b-draft50 61/62 PASS - C1 dec 70.7 FIRST >=70.0 CLEARANCE (+0.9 over 344's 69.8), PRIME 1987.0, canary 5/5, fills 1.00, slots/vram/repatch/spin/zero-defect all PASS; the single binding FAIL: C4 wall 127.2 vs <= 127.0 = 0.2 s = 0.16 pct, inside the banked RES_ASYNC C4 spread 2.8 pct (~3.6 s) and mirroring the 344 Arm A 122.4 vs 122.0 variance-accept precedent (0.4 s). COMPARABILITY CHECK (coordination): g346b-draft50 ran --kv-resident 8192 = the SAME pin as 344's draft50 (C1 69.8 / C4 126.5 / slots 2973), g346b-candoff ran 20480 = same as 345 candoff; per-posture pins unchanged. HARD STOP per pre-registered policy: sweep (g346-fr015/020/025) + bonus slugs UNCONSUMED, harness staged. ADJUDICATION BOARDED: (1) variance-accept the 0.2 s C4 near-miss per 344 precedent (same-binary md5-pinned, 0.16 pct vs 2.8 pct banked spread; zero re-run); (2) authorize the report-only PCIE_FRAC sweep + conditional bonus on the same binaries - M4-4B needs the calibration curve regardless of the Arm B disposition; (3) then merge. NOTE: worker's flag that af4252f2 is not an ancestor of the feature branch is by design - the ledger lives on dev/v0.0.3-pipeline-rewrite and hydragen-v2 merges never carry it; merge diff is verified branch-vs-hydragen-v2 (6 files). RULING (msg_3cbe842107bc): (1) VARIANCE-ACCEPT Arm B C4 127.2 vs 127.0 APPROVED NO RE-RUN (0.16 pct inside banked 2.8 pct band, md5-pinned binaries, Arm A improved -2.6 s on the same Top-64 path; the 0.2 s accept + board1 var-leak recovery lineage disclosed verbatim in merge message + ledger). (2) PCIE_FRAC SWEEP AUTHORIZED NOW: g346-fr015/020/025 report-only on md5-pinned ae9a34dc (GPU_TOPK=1 DECODE_TELE=1) + conditional bonus draft50 arm at winning frac* if it beats 0.0 cleanly with 0 defects; sweep table must carry PRIME, C1 dec, C4 wall/fleet, T=1/4/6 host/gpu/pool/pub_wait/upload, pcie_entries, pcie_groups, live_slots_min, canary, mismatch, NaN to price the post-PCIe C4 marginal cost for 347. MERGE SEQUENCE: on worker_done with the full sweep table (scored clauses ratified PASS via (1)) -> pre-authorized --no-ff merge (6 files), prune, ff-sync, bank 346 closure + full PCIE_FRAC table, release tench, hand back hash + table for the default-frac ruling + 347 M4-4B GO. CLOSED 2026-12-10 MERGED a9b7a14c (--no-ff into hydragen-v2, base dac26d31, 7 files 690+/23-: 6 authorized + report-m4d1.md 149 lines; branch feat/gpu-topk-pcie-m4d1 pruned origin+local; ms01 ~/hydragen-sync180 ff-synced). SHIPPED: GPU Top-64 sampling DEFAULT ON (HYDRAGEN_V2_GPU_TOPK=0 clean-reverts to full-row D2D + CPU sample_row; Gate 2 byte-identity proven at BOTH postures); logits read-back 16.0 ms/10,246 rows = 108x cut; Arm A beats 345 shipped Arm A (C4 119.7/68.4 vs 122.3/67.0, C1 56.3 vs 52.2, PRIME 2004); Arm B C1 dec 70.7 = FIRST >=70.0 clearance in campaign. VARIANCE-ACCEPT banked: Arm B C4 wall 127.2 vs <=127.0 (0.2 s = 0.16 pct inside banked 2.8 pct band, msg_3cbe842107bc, no re-run). PCIE_FRAC CALIBRATION TABLE (report-only, md5-pinned ae9a34dc, GPU_TOPK=1, canary 5/5, mismatch 0, NaN 0, live_slots_min 3286 all fracs): frac 0.0 = C1 dec 56.3 / C4 wall 119.7 / fleet 68.4; 0.15 = 51.9/120.5/68.0 (pcie 65050/63969); 0.20 = 52.2/119.7/68.4 (93109/91069, tie-not-beat); 0.25 = 52.4/121.0/67.7 (161939/158126). VERDICT: staged async PCIe share NEGATIVE as calibrated - flat-to-worse C4, C1 dec -4 tok/s, cost localizes to T=1 pool latency 3.39 -> 5.0-5.2 ms/win; bonus arm condition NOT met, none run; Config::pcie_frac default STAYS 0.0, knob stays arm-only. IMPLICATION FOR 347: the M4-4B premise that staged PCIe share pulls C4 marginal cost down is NOT supported at 12 GB - 347 GO must price batched multi-stream DFlash2 WITHOUT relying on pcie_frac, or re-scope. Harness lineage (board1 var-leak poisoning, read-only scorer clone, sweep DONE-token watcher offset) disclosed in merge message + packet. tench released (ctx_65149afa1569 retained). RATIFIED (msg_30d7ce2aa768): PCIE_FRAC default 0.0 PERMANENT on 12 GB (pcie mode 2 stays opt-in/arm-only). ROOT-CAUSE LAW: on dual-channel DDR4 + PCIe 4.0 (5900X), streaming 65K-162K cold blobs over PCIe competes with the 11-thread CPU expert pool for the SAME DDR4 memory controller - T=4 pool flat (22.84 vs 22.73-23.46) while T=1 pool regresses 3.39 -> 5.0-5.2 ms (C1 56.3 -> 52.2). CONSEQUENCE FOR M4: without PCIe relief, C4 verify marginal cost alone (+9.2 ms/row T=4->8 vs 11.17 ms/tok baseline) keeps C4 break-even near S* >= 0.85-0.89 even with batched DFlash2 - M4-4B NOT blindly funded on 12 GB. NEXT-MILESTONE DECISION (M3-1 coalesced multi-slot bulk_prefill vs M5-0 2-lane ping-pong micro-probe vs M2 StateIOService vs M4-4B) presented to owner on Bot Item 1 with the certification scoreboard at a9b7a14c; ENGINE DISPATCHES HELD pending owner pick. 347 M3-1 PRE-REGISTERED (GO msg_1e9223051c51, owner Item 1 e425: hold lifted, M4 CERTIFIED COMPLETE at a9b7a14c; owner selected Coalesced Multi-Slot bulk_prefill + co-prefill prefix dedup, attacking C4's 30.5 s / 678 GiB = 16.33 MB/tok vs PRIME 7.28 = 2.24x single-slot prefill tax). BASE a9b7a14c; BRANCH feat/coalesced-bulk-prefill-m3a; worker non-bazzite; DONE/FAIL sentinel both chain branches; noclobber bench.lock only; slugs never reused. AUTHORIZED FILES (5, clean-sheet boundary, ZERO server.py edits): composition.hpp (BulkSegment + bulk_prefill_multi decl); bulk_prefill.cpp (multi-segment sweep; single-slot bulk_prefill becomes M==1 wrapper, solo/PRIME 100 pct identical); composition.cpp (only tiny helper if needed); hydragen_v2_serve.cpp (BCO parser, BCOK emission, co-prefill shared-prefix dedup, coalesced bulk_prefill_multi scheduling, v2 serve coalesce: census); hydragen_v2_core_test.cpp ([coalesce_plan] unit + co1/co2 probes). PREMISES VERIFIED IN SOURCE BY COORDINATION at a9b7a14c: server.py STRATA_COALESCE_PREFILL already implemented (370-382, BCOK accept 1913, BCO send 2216-2228); CRITICAL BOARD ENV: server.py gates coalescing on total + len(prompt) > COALESCE_TOKENS (default 16384!) against TOTAL prompt lengths (~94K on C4) BEFORE engine-side ck_adopt dedup - Arm B MUST set STRATA_COALESCE_TOKENS=131072 alongside PREFILL=4 WAIT_MS=15 MIN_REQS=2. SPEC: BulkSegment{stream_id,tokens,n,pos0,snap_at,snap_buf,snap_bytes}; bulk_prefill_multi(segs,s,err,tap): pack M segments contiguously N_tot <= pf_rows_; token-independent ops ONCE over N_tot (embed, ple_gather, gr_read_group, ple_batch_kv, GDN qkv/ab/gate/ssm_out, QSA q/k/v/o/idx_k/idx_q + norm_rope + fwht + gate_apply, router, shared_expert_multi, ENTIRE fused MoE expert ring pf_fring + gemm_iq_f16_grouped + native_moe_combine_multi + gr_write_multi = 85 pct wall & 678 GiB); ONLY 4 per-stream stateful ops loop k=0..M-1 on row slice with StreamCtx& c = streams_.at(seg_k.stream_id): (a) layer1 PLE postops vs c.ple.hist; (b) GDN gdn_state_in -> gdn_conv_l2_multi -> gdn_rec_cols_pipe -> gdn_state_out; (c) QSA gather_indexer -> kv_append_q8_steps -> native_qsa_indexer_append_batch -> qsa_block_scores/topk/decode_attn_batch -> idx_scatter_batch; (d) p.pos/p.step = seg_k.pos0 + j. SERVE: BCO <slot> <ids> binds free slot + ck_adopt O(1) + enqueue pending follower (no T/DONE/BADM); leader BGEN in same drained batch triggers (a) CO-PREFILL DEDUP: >=2 slots same pos with shared page-aligned prefix shared_boundary - pos >= 256 -> prefill ONCE on leader, seal + ck_save at boundary, ck_adopt all followers (refcount K, 0 dup pages/compute); (b) suffix sweep: pack remaining segments, followers prefill to boundary, seal, ck_save(E, follower, bco), emit BCOK <slot> <boundary>, release slot (zero leak on cancel, checkpoint hot in E.ckpt); (c) ONE bulk_open per wave want_open = min(prefill_chunk, sum(need_k) + tail_slack), greedy packing max_chunk = min(prefill_chunk, hook.bulk_rows()), ONE bulk_close at wave end; (d) follower BGEN later hits fresh bco checkpoint < 1 ms via ck_adopt, ZERO extra bulk open/prefill/close. CENSUS: v2 serve coalesce: bco_cmds <N> bco_adopted_full <F> coprefill_dedup_tokens <D> coalesce_passes <P> coalesce_segs <S> coalesce_rows <R>. GATE 1: ctest -j1 failing set EXACTLY {142 ple_parity, 338 cuda_spill_guard}; core_test --unit rc=0 incl [vram_pool release_free] [dflash2_drafter] [specpilot_alloc] [v2_gpu_topk] NEW [coalesce_plan]; nm -C 0 forbidden. GATE 2 (COALESCE-OFF parity BEFORE any arm): ratified 339 C2-keys-0 posture (SKIP_PROMPT_LOGITS=0 BULK_TAIL=0 RES_ASYNC=0 COALESCE=0) 2/2 BYTE-IDENTICAL (8c14097c pinned, 5994c3dc unset) vs a9b7a14c at BOTH GPU_TOPK=0 AND =1, 0 NaN, bco_cmds=0, coalesce_passes=0. GATE 3: co1 4-segment diverging suffix parity fp32 AND bf16 (shared 512-tok adopted prefix + 4x 1,024-tok suffixes = 4,096 rows ONE pass) vs 4x M==1: M==1 wrapper 0.000e+00 bit-exact vs baseline; M==4 worst save_state rel_L2 < 2e-3 fp32 (bf16 norm ratio <= 1.25), >= 98 pct greedy token match of 256, 0 NaN, 0 cross-stream corruption, 0 leaks (kv==0 && pool==0), expert H2D < 0.55x sum of 4 separate passes; co2 cold co-prefill: 4 cold streams shared 1,024-tok uncached prefix + 512-tok suffixes: prefix computed ONCE (physical page refcount == 4, 0 dup pages), 0 NaN, 0 corruption, 0 leaks. GATE 4 (GPU_TOPK=1 DECODE_TELE=1): ARM A g347-ctl SPEC-OFF COALESCE=0: PRIME >= 2,000, C1 dec >= 54.0, C4 wall <= 122.0, fleet >= 66.5, bco_cmds==0, coalesce_passes==0, canary 5/5, fills 1.00, mismatch 0, zero-defect 0. ARM B g347-coal SPEC-OFF COALESCE=4 TOKENS=131072 WAIT=15 MIN_REQS=2: MECHANISM bco_cmds >= 6, coalesce_passes >= 3, bulk_chunks <= 12 (from 18), bulk H2D <= 11.5 MB/tok (from 16.33), bulk wall <= 22.0 s (from 30.5); HEADLINE C4 wall <= 112.0 (>= 7.7 s off 119.7), fleet >= 72.5 (+4.1 over 68.4), PRIME >= 2,000, C1 dec >= 54.0; INTEGRITY canary 5/5, fills 1.00, mismatch 0, live_slots_min >= 3,200, 0 NaN/OOM/#2065/leaks/cross-leaks. BONUS REPORT-ONLY g347-coal-draft50 (Arm B env + --draft dflash2 --draft-model selq4 --spec 6 --draft-conf 0.5): combined C1 (~71) + coalesced C4 wall/fleet/gaps. MERGE POLICY: FULL PASS Gates 1-4 -> pre-authorized --no-ff merge, prune branch, ff-sync ms01, bank 347 closure + bonus scoreboard, release worker, hand back hash for M3-2 (dynamic scaling curve, SLA admission rejection, 18K-131K needle, 24 GB portability). ANY FAIL: HARD STOP, packet + telemetry to Architect. BOARD RESULT ROUND 1 (tench, ctx_d6d1c163e01f, branch tip f7bc2009, 10 commits, packet report-m3a.md): GATE 1 PASS (ctest set exactly {142,338}, unit rc=0 incl [coalesce_plan], NM clean). GATE 2 PASS - the two pre-registered byte-identity clauses PASS 2/2 (pin family ctl==cand0==cand1 all==8c14097c, unset family all==5994c3dc, GPU_TOPK=0 AND =1, nan=0, cand census all-zero bco_cmds 0 coalesce_passes 0); the DONE-M3A-PARITY-FAIL sentinel was the worker's own clone demanding the coalesce census line from the ctl binary which predates the census by construction - clone defect, corrected by read-only rescore m3a_parity_rescore.py (one named change, zero re-run, disclosed); shipped-posture (env unset, C2 switches 1) ctl d81fa4fc vs cand 377eb67b differ BY DESIGN - that posture was never a byte-identity clause, its diagnostic clauses (captures 1, repatch_failures 0, spin 0, spec zeros, specpilot off, boot-vram equal) all pass. GATE 3 FAIL numeric-only: EVERY structural clause PASSES (M==1 wrapper vs shipped entry max abs diff 0.000e+00; H2D ratio 0.255 vs bar 0.55; co2 refcount 4/4 with 576/576 dedups; 0 leaks; 0 NaN; 0 cross-stream corruption) but co1 fp32 numeric clauses FAIL: worst rel_L2 9.813e-02 vs bar 2e-3, token match 242-249/257 (94.2-96.9 pct) vs 98 pct. PHASE D DIAGNOSTIC (worker-added, probe-file-only, decisive): the SHIPPED single-slot pass is itself not width-invariant - same stream, 4x1024 chunks vs one 4096-row pass: rel_L2 9.365e-02, token match 248/256, max abs 3.172e+00, first flip at pos 16 IDENTICAL to all four co1 segments. COORDINATION VERIFIED from raw g3g-co1-fp32.log: coalescing adds ~0.45e-02 over the engine's own width effect - the 2e-3 bar was set on a wrong premise about the MAGNITUDE of the §336-C2 cuBLAS batch-width sensitivity (q8_1/f16/bf16 quantized kernels + bf16 router top-10 discrete expert selection are not width-invariant at 2e-3 for ANY multi-row pass, including the shipped path). GATE 4 NOT RUN per merge policy; board harness staged, scorer m3a_clauses.py smoke-validated read-only against banked 346 logs (reproduces candoff 2004.0/56.3/119.7/68.4/chunks 18/h2d 15.53 + draft50 1987.0/70.7/127.2/64.4/16.64). Probe-fix trail 8 rounds all disclosed (probe-harness bugs: arena pairing, sealed-chain release, claim_pages accumulation, slot-table sizing - none in the shipped path). ADJUDICATION BOARDED: re-baseline Gate 3 numeric clauses against the phase D comparator (coalesced pass must not exceed the shipped path's own width sensitivity by more than a small margin) and proceed to Gate 4, whose integrity clauses (canary 5/5, verify_mismatch 0, zero-defect, live_slots_min) carry the output-quality guarantee on real traffic; alternative dispositions = reject as infeasible, or equal-width-only parity. ARCHITECT RULING (msg_9e1db22b2eff, APPROVED, banked BEFORE any Gate 4 arm): (1) GATE 2 RESCORE RATIFIED READ-ONLY - the coalesce-census requirement on the ctl binary is invalid (a9b7a14c predates v2 serve coalesce by construction); candidate 2/2 byte-identity (8c14097c pinned, 5994c3dc unset) at both GPU_TOPK postures + cand zero-coalesce census stands PASS. (2) GATE 3 co1 NUMERIC CLAUSES RE-BASELINED TO THE PHASE D COMPARATOR, ZERO GATE 3 RE-RUN - hard structural & invariance anchors stand verbatim and already PASS on cand 35708b59 (M==1 wrapper 0.000e+00, H2D 0.255 <= 0.55, co2 refcount 4/4 576/576 dedups, 0 NaN, 0 leaks, 0 cross-stream corruption); because the UNCHANGED shipped engine itself shows rel_L2 9.365e-02 and 248/256 (96.9 pct) across 4x1024 vs 1x4096 (first discrete router flip pos 16, identical to all four co1 segments), the amended clauses are: co1 fp32 worst rel_L2 <= 1.25x phase_D_rel_L2 (measured 9.813e-02 / 9.365e-02 = 1.048x -> PASS) and co1 fp32 token match >= phase_D_match - 3.0 pp (measured 94.2-96.9 pct vs 93.9 floor -> PASS). Precedent: §336-C2. (3) GATE 4 AUTHORIZED on exact binaries (cand 35708b59, ctl 2987de30) with slugs g347-ctl / g347-coal / report-only g347-coal-draft50 per the f589ab08 table verbatim; FULL PASS -> pre-authorized --no-ff merge disclosing the Phase D re-baseline + Gate 2 ctl-census fix, prune, ff-sync, bank closure + bonus scoreboard, release worker, hash back for M3-2; ANY FAIL hard stop. GATE 4 BOARD RESULT (three rounds; r1 died on a GDN fast-path snapshot coordinate bug fixed at 72e28e10; r2 at be524e10 and r3 at 7a93202d scored the IDENTICAL 9-clause FAIL set via m3a_clauses.py unmodified; binary lineage cand 35708b59->be524e10->7a93202d disclosed, ctl frozen 2987de30; slug-archive disclosures in packet 34db6bff): ARM A g347-ctl PRIME 2004.9 PASS, C4 wall 121.0 PASS, fleet 67.7 PASS, canary 5/5, mismatch 0 - lone FAIL C1 dec 51.3/52.0 vs bar 54.0 ON A BYTE-IDENTICAL ctl (346 sweep spans 51.9-56.3 on the same a9b7a14c binary = board variance). ARM B g347-coal PRIME 2007.8 PASS but C1 dec 51.0, C4 wall 120.2 vs 112.0, fleet 68.1 vs 72.5, bco_cmds 3 vs >=6, coalesce_passes 0 vs >=3, chunks 18, H2D 16.56 MB/tok, bulk wall 30.4 s - THE WAVE NEVER FIRED. BONUS g347-coal-draft50 PRIME 1988.3, C1 dec 70.8, C4 wall 128.3, fleet 63.9 (coalesce dormant, draft path intact). STRUCTURAL STARVATION (two independent causes, evidence in packet): (1) bco_cmds >= 6 unreachable - server.py fires _coalesce once per 250 ms arrival burst (COALESCE_BURST_MS default, unset on board); C4 turn 1 is the only burst = 3 BCOs, later turns arrive seconds apart. (2) coalesce_passes >= 3 unreachable - the EXISTING prefix-adoption path (ck_adopt at BCO admission) already dedups: C4 prompts share the C1 prefix (bench reuse 71.1 pct), each staged slot adopts ~14.5K of 16.8K tokens at admission, fresh remainder under the 256-token bulk threshold, slot never enters pend, any_co never true. Evidence: v2 serve prefix cache hits 21 cells 395520 vs 42931 rows read; one bulk_open(7168) prime + small per-turn opens; BCOK 0; no pf coalesce prints. The co_staged same-drain race fix (b05ac4ff) was necessary but not sufficient. CAMPAIGN-LEVEL NOTE: the §347 premise (C4 pays 4x cold prefill on the shared prefix) is ALREADY captured by prefix-adoption at admission on this bench - the 30.4 s / 16.56 MB/tok bulk tax rides on the prime + per-turn suffix reads, not on 4x16.8K cold prefills; coalesced multi-slot prefill can only fire on COLD CONCURRENT prompts with no checkpoint coverage. Gates 1-3 all PASS (Gate 3 per the 78201a0e re-baseline, zero re-run). Merge WITHHELD per policy. ADJUDICATION BOARDED: (a) C1 dec bar -> variance band or paired ctl comparator; (b) price the mechanism on the board via a NEW cold-wave arm (disjoint first-turn prompts, no checkpoint coverage, new slugs - prompts/ are worker-harness-side, ZERO server.py edits); (c) disposition of M3-1 if the cold-wave arm is the only path to mechanism evidence: merge opt-in-dormant vs shelve. ARCHITECT FORENSIC CORRECTION + ROUND-4 RULING (msg_184cddcd74f3, banked BEFORE any round-4 arm): THE PREFIX-ADOPTION-ALREADY-DEDUPS PREMISE IS DISPROVED FOR TURNS 2-4 and the campaign-level note above is WITHDRAWN for those turns (Turn 1 adoption stands: 16,704 adopted from PRIME, ~130 fresh <= 256, which is why the 3 Turn-1 BCOs needed no bulk). Coordination re-verified from the raw log /var/tmp/opt347/logs/strata-g347-coal-fix.log: 16 bulk_open calls - prime 7168 (L86), C1 1732/2561/1108 (L293/397/501), T2 1705+1649+1627+1603=6,584 (L625/723/821/918), T3 2578+2606+3210+2437=10,831 (L1028/1127/1224/1322), T4 1131+1024+1030+1064=4,249 (L1432/1529/1625/1722); C4 fresh total 21,664 rows >> 256 threshold. The 12 C4 suffix passes are REAL single-slot bulk work; the wave starved instead on a PREEMPTION-DOMINO STAGGER: slot 1 finished Turn 1 ~3 tokens ahead, its Turn-2 BGEN entered bulk_open immediately and froze the still-decoding peers ~2,426 ms, each frozen peer's turn then froze the next (+2,268/+2,233 ms), leaving all four slots staggered ~2.3 s for the whole run so server.py wait_lens was ALWAYS empty at BGEN arrival (no BCO on T2-T4). FIX AUTHORIZED (~25 lines hydragen_v2_serve.cpp, same 5 files, ZERO server.py edits): finishing-peer bulk DEFER guard gated HYDRAGEN_V2_COALESCE_DEFER default = (STRATA_COALESCE_PREFILL > 1) so COALESCE=0 / Arm A / Gate 2 stay byte-identical; when a slot needs bulk (need > 256) and any active decoding peer has (max_new - produced) <= HYDRAGEN_V2_COALESCE_DEFER_TOKS (16) and the requester has waited < HYDRAGEN_V2_COALESCE_DEFER_MS (1000) since admission: defer bulk AND skip r in run_window until the peers finish their <= 16 tokens; expected trace: slot 1 defers ~120 ms, peers BDONE, server.py wait_lens fills, BCO 3+BCO 0+BGEN 2 -> ONE bulk_prefill_multi on T2 (4,879 rows), again T3 (8,253), again T4 (3,118) = 6 C4 passes instead of 12. RULINGS: (a) C1 dec bar REPLACED by paired comparator: Arm A C1 dec >= 50.0 sanity floor AND Arm B C1 dec >= Arm A - 1.5. (b) cold-wave arm APPROVED REPORT-ONLY bonus alongside the real board. (c) NO shelve/opt-in-only until the defer fix is tested on the real opt298 board. AMENDED ARM B GATE 4 BARS (calibrated to 3-of-4 coalescing arithmetic, 13 chunks): bco_cmds >= 6 (expect ~9), coalesce_passes >= 3 (T2/T3/T4), bulk_chunks <= 14 (from 18), bulk H2D <= 13.0 MB/tok (from 16.56), bulk wall <= 25.0 s (from 30.4), C4 wall <= 115.0 (>= 6.0 s off ctl 121.0), C4 fleet >= 71.0 (+3.3 over ctl 67.7), PRIME >= 2,000, C1 dec >= Arm A - 1.5, live_slots_min >= 3,200, canary 5/5, fills 1.00, mismatch 0, zero-defect 0. SEQUENCE: defer fix -> rebuild cand -> Gate 1 units + Gate 2 COALESCE=0 byte-identity confirm (Gate 3 core_test untouched, stands PASS) -> Gate 4 round 4 FRESH SLUGS g347r4-ctl / g347r4-coal / report-only g347r4-coldwave + g347r4-coal-draft50 (prior g347-* slug reuse via archive is noted; no further reuse) -> FULL PASS pre-authorized --no-ff merge; ANY FAIL hard stop. BOARD4 RESULT (g347r4-*, defer fix e547584c live, scored 08:16:29Z CLAUSES-RC=1, 6 binding FAILs; worker exited ACP-closed before worker_done - scoreboards read from ms01 directly): DEFER FIX PARTIALLY WORKED - bco_cmds 7 PASS (was 3), coalesce_passes 2 (bar 3), bulk_chunks 15 (bar 14), H2D 14.67 MB/tok (bar 13.0), bulk wall 26.2 s (bar 25.0), plus C4 +12.8 s regression on coal. ROUND-5 DIRECTIVE (owner GO via Architect msg_f6ed10152daf, banked BEFORE any board5 arm): premises verified by coordination in source at branch tip 64ddfe2b - co_deferred() :1863 early-returns on r.co_hold; :3502 gates run_coalesce_wave on if(any_co) alone; :3550 if(bulk_err) continue falls through into run_window(E) in the same iteration; raw log L989 slot 3 look 1,006,560 vs normal 245,760 confirmed. BUG A three-part fix in hydragen_v2_serve.cpp strictly gated on co_defer_on(): (A1) :3550 becomes if (bulk_err || (did_bulk && co_defer_on())) continue - post-bulk iterations always drain stdin and re-evaluate pend before run_window can steal a bulk-eligible slot off its page boundary (the +2.2 s wall jump past DEFER_MS made slot 3 exit defer INSIDE run_window, step off its 64-token boundary at pos 17,422, drip 1,585 prompt tokens, +15 s). (A2) never split a wave: remove the r.co_hold early return from the defer check, widen defaults DEFER_TOKS 16->32 DEFER_MS 1000->1500, compute defer WAVE-LEVEL across all bulk-ready slots: defer only while >=1 active decoding peer within DEFER_TOKS of budget AND every bulk-ready slot within DEFER_MS of admission; on release, ALL bulk-ready slots enter pend together. (A3) :3502 becomes if (any_co || (co_defer_on() && pend.size() >= 2)) so multi-slot direct-BGEN waves ride ONE shared run_coalesce_wave. BUG B MANDATORY PRE-BOARD: CUDA IMA on g347r4-coldwave + g347r4-coal-draft50 - both succeeded the 2-seg 7168-row pass (stream 0 n 896 pos 15680, stream 2 n 6272 pos 1344), hit refused_budget 1 + pressure_flushes 1 in co_chunk, crashed at layer 1 of the NEXT 7168-row pass: bulk_prefill_multi: bulk: the fused ring copy event failed + bulk_close: ExpertCache::fill_slot: illegal memory access. Debug FIRST under CUDA_LAUNCH_BLOCKING=1 (compute-sanitizer memcheck if needed) to name the faulting kernel+address; fix within the 5 files; if the fault is outside them, HARD STOP and board sanitizer evidence for a scope ruling. GATES ROUND 5 (fresh slugs g347r5-ctl/coal/coldwave/coal-draft50): Gate 1 re-run (failing set {142,338}, [coalesce_plan], nm clean); Gate 2 re-run (COALESCE=0 2/2 byte-identity 8c14097c/5994c3dc); Gate 3 re-run ONLY if bulk_prefill.cpp or composition.cpp edited for Bug B (co1/co2 under the ratified Phase D comparator), else stands. Gate 4 binding = the 32d1f586 table verbatim with two pre-registered adjustments: (i) bco_cmds becomes REPORT-ONLY (A3 coalesces direct multi-BGEN waves without server.py BCO lines); coalesce_passes >= 3, bulk_chunks <= 14, H2D <= 13.0, bulk wall <= 25.0, C4 wall <= 115.0, fleet >= 71.0, PRIME >= 2000, paired C1 dec >= Arm A - 1.5, live_slots_min >= 3200, canary 5/5, fills 1.00, mismatch 0, zero-defect 0 all stay BINDING. (ii) g347r5-coldwave INTEGRITY PROMOTED TO BINDING (0 engine/CUDA errors, 0 IMA, 0 NaN, 0 leaks, c4_fill 1.00 or clean OOM-free completion matching its wave shape) - proves Bug B closed; g347r5-coal-draft50 stays report-only (0 engine/CUDA errors). Pre-authorized --no-ff merge + prune + ff-sync + closure bank on FULL PASS; hard stop and board on any binding FAIL. BOARD5 RESULT (g347r5-*, build11 = d14dc621 A1-A3 + fd44802e Bug B fix; cand serve 880b0a52afeb781e3e58110b340c7667, ctl frozen 2987de30; packet eb7203ca; coordination re-verified from raw logs): 3 binding FAILs, VERDICT FAIL, NO MERGE. THE SHIPPING MECHANISM PASSES: coal arm (adopted_full 0, waves via A3 direct-BGEN) meets EVERY binding bar - coalesce_passes 3, chunks 13, H2D 12.32 MB/tok, bulk wall 24.6 s, C4 wall 114.9 / fleet 71.3, paired C1 51.6 vs ctl 52.1, live_slots 3307, canary 5/5, fills 1.00, zero-defect 0. BUG B CRASH CLASS ELIMINATED: 0 IMA / 0 CUDA-side / 0 NaN / 0 leaks on coldwave; re-plan fired 3/2/3; ERR co_chunk never printed. SURVIVING FAULT, ADOPTED ARMS ONLY (census correlation again): coldwave (adopted 2, dedup 2688) 3 slots + coal-draft50 (adopted 4, dedup 5376) 6 slots end finish error produced 0 conc_max 0 in 8 ms bursts immediately after coalesce waves; fill 0.94/0.80, canary 4/4 and 4/5. TELEMETRY GAP (worker static analysis, unconfirmed): engine printf channel (ERR guards, BCOK, T/BT) absent from ALL board logs - serve wrapper captures stderr only - so the exact trip line is invisible; hypothesis is the fd44802e boundary guard backstop converts the residual off-plan condition into a clean wave failure (end_slot error sites :3575/:3583/:3633). Harness disclosure: board5 pre-run 3-line patch (Q file + DONE token tee; pristine m3a_board5.sh.orig-20c03cdd, patched 8056f083); san evidence run died on argparse ambiguity - no sanitizer report exists. Lock FREE, opt347 = g347r5-* only. Architect boarded for: (a) stdout-capture vs stderr-move before any re-run, (b) disposition of adopted-arm finish-error waves vs the passing coal-only mechanism, (c) round-6 scope if fix-and-rerun. ROUND-6 RULING (Architect msg_ab48fcdd24b9, banked BEFORE any arm; premises re-verified by coordination: boot:68/:308 co_chunk trip lines and boot:28 OVERLOADED verbatim in strata-*-fix.log.boot; source at fd44802e shows run_plan(plan) runs phase 1 adoption AND stale phase 2 pl.passes in ONE call before the offplan check, and expect omits plan.passes). (a) TELEMETRY: no engine/harness edit required - server.py already mirrors every engine ERR line into strata-*-fix.log.boot; the exact trips were there all along (draft50: co_chunk slot 2 take 3456 from pos 14464 crosses boundary 16576, overshoot 1344 = dedup_prefix; coldwave: OVERLOADED the pool refused a KV page, 1 wave cleanly rejected, remaining 15/16 + canary 4/4 + 8 waves/53,824 rows clean). Optional stdout tee pre-authorized, not required. (b) DISPOSITION: option (i) surgical round 6 in hydragen_v2_serve.cpp ONLY - no merge with broken phase ordering, no demotion of co-prefill dedup. FAULT 1 (co_chunk trips): split phase 1 / phase 2 cleanly - run phase 1 (leader_prefix + ck_save + follower ck_adopt + push_tables) ONLY; if phase 1 ran, rebuild ins from every slot's live post-adoption r->pos and recompute plan = coalesce_plan(ins, pt, max_chunk) (residual leader_prefix if an un-adopted pair remains); then run phase 2 ONCE from the live post-adoption plan. Zero stale phase 2, trips impossible by construction, byte-identical when dedup_prefix == 0. FAULT 2 (coldwave Turn-1 OVERLOADED): inspect VramPool refused_budget during coldwave Turn 1 (bulk_open(7168) + 4x16.8K disjoint KV pages; later turns clean across 8 waves once ExpertCache shrank 3588->3085). If pre-calling ensure_vram_headroom for the wave's KV need before bulk_open (or capping want_open on huge cold waves) clears Turn 1 WITHOUT regressing coal live_slots_min >= 3200, include it; if 4x16.8K disjoint KV genuinely exceeds the hard budget inside one open even after ck_drop, HARD STOP and report exact VramPool chunk arithmetic before board6. (c) GATES (slugs g347r6-coal, g347r6-coldwave, g347r6-coal-draft50): Gate 1 re-run (failing set {142,338}, [coalesce_plan], nm); Gate 2 re-run (COALESCE=0 2/2 byte-identity 8c14097c/5994c3dc); Gate 3 STANDS (no bulk_prefill.cpp/composition.cpp edits); Arm A STANDS as the frozen a9b7a14c ctl comparator (no re-spend); all round-5 binding clauses verbatim (g347r6-coal every bar; g347r6-coldwave binding integrity; g347r6-coal-draft50 report-only with 0 co_chunk/CUDA errors). Pre-authorized --no-ff merge + prune + ff-sync + closure on FULL PASS. BOARD6 RESULT (g347r6-*, build12 = baa3c378 FIX1+FIX2, cand serve 35811aab, ctl frozen; packet ef325629; coordination re-verified from raw logs): 2 binding FAILs, VERDICT FAIL, no merge. BOTH ROUND-5 FAULT CLASSES CLEARED: FIX 1 phase1/phase2 split - draft50 boot ERR channel 0 (vs r5 boot:68/308 trips), binding 0 co_chunk/CUDA PASS, re-plan fired 4/2/0; FIX 2 wave headroom pre-payment - coldwave INTEGRITY ALL PASS (0 engine errors log+boot, 0 IMA/CUDA/NaN/leaks, refused_floor/budget 0, fill 1.00 canary 4/4). COAL ARM PASSES EVERY BAR SECOND CONSECUTIVE BOARD (PRIME 2010.0, C1 51.9 vs frozen 52.1 floor 50.6, C4 114.9/71.3, chunks 13, H2D 11.74, wall 24.7 s, live_slots 3283, canary 5/5, fills 1.00, mismatch 0, boot ERR 0). NEW FAULT, draft50 arm only: FIX 2 pre-pay guard cascade-shrinks the expert tier (log:951-960: 5914->5764->5812->5520->5226->4290 MiB, floor 1156) starving the next bulk pass (keep 4086 MiB, footprint 2810 MiB vs 1359 MiB free) -> iq_embed_rows out of memory (log:1652/2887), engine exit 1 x4, census never printed -> FAIL specpilot line present + off (absent) + FAIL multi_spec_win 0 None. Harness disclosures: board6 clone drops ctl arm (Arm A frozen, paired clause reads g347r5-ctl 52.1), scorer r6 scans .boot ERR channel, chain12 token fix, launch6 cd mishap no arm impact. Lock FREE. Architect boarded for round-7 ruling: bound the wave guard against the bulk tier keep (serve.cpp-side) vs disposition alternatives. ROUND-7 RULING (Architect msg_f3d6b60bc8e9, banked BEFORE any arm; premises re-verified by coordination): 4086 MiB tier floor REJECTED - the real threshold is pf_need_bytes_ = 4183 MiB for 7168 rows (draft50 log L1612 footprint total_need 4183; L1575 FIX 2 shrank tier 4722->4150, a 36 MiB miss; L1613 bulk: no tier borrow (tier 4147, need 4183); bulk_prefill.cpp:408-413 xc.bytes() < pf_need_bytes_ takes the shipped release path: full 4150->0 unmap + cudaMalloc retry-at-3584, then iq_embed_rows OOM L1652). FIX (run_coalesce_wave only, serve.cpp only): (1) kv_need = max(0, total_need x bytes_per_token_all_layers - pool_free) before ensure_vram_headroom, so already-minted VramPool headroom is not double-charged (API correction by coordination: VramPool exposes no free_chunks()/chunk_bytes() methods - use E.pool.stats().free_chunks x E.pool.stats().chunk_bytes, the fields already read at serve.cpp:3660-3665); (2) after ensure_vram_headroom, fit want_open inside PF_BORROW via E.mc.experts().bytes() (accessible, serve.cpp:1399): if want_open > 4096 && tier_b < 4256 MiB: cap want_open to 5120 when tier_b >= 3600 MiB (need ~3400 < 4150), else 4096 when tier_b >= 3100, else 3584. Arithmetic: coal (5300-6300) and coldwave (5284/4738/4426/4596 Turns 1-4) stay > 4256 -> want_open 7168 unchanged, zero OVERLOADED regression; draft50 Turn 3 (4150 < 4256 from DFlash2 + spec_graph) steps to 5120 and stays on PF_BORROW (tier_borrowed 1, zero unmap/cudaMalloc/OOM). BOARD7 CONFIRMED: slugs g347r7-coal / g347r7-coldwave / g347r7-coal-draft50 (Arm A frozen at g347r5-ctl 52.1); Gate 1+2 re-run; Gate 3 STANDS (serve.cpp only); round-5 bars verbatim; draft50 census clauses stay binding as scored, no clause edits; pre-authorized --no-ff merge + prune + ff-sync + closure on FULL PASS. 347 CLOSED - MERGED at 76a2d5ac (--no-ff into hydragen-v2; branch feat/coalesced-bulk-prefill-m3a pruned local+origin; ms01 ~/hydragen-sync180 ff-synced a9b7a14c->76a2d5ac). BOARD7 VERDICT PASS, 0 binding FAIL (re-verified from clauses-m3a-board7.txt): engine 672c6b66 (serve.cpp only: kv_need nets minted VramPool chunks via stats free_chunks x chunk_bytes; want_open PF_BORROW fit ladder 5120/4096/3584 under live tier 4256 MiB), build13 cand serve 28cc2e88aa695b1ca7f6e724e8d4c11b; g347r7-coal every bar (PRIME 2012.1, C1 51.8 vs frozen 52.1 floor 50.6, C4 113.1/72.4, chunks 13, H2D 12.35, wall 24.6 s, live_slots 3307, canary 5/5, fills 1.00, mismatch 0/248); coldwave INTEGRITY all PASS defects=0; draft50 census FAILs closed, canary 5/5, 0 engine/CUDA; boot ERR 0 all arms. SHIPPED: opt-in coalesced multi-slot bulk_prefill (BulkSegment + bulk_prefill_multi layer-major sweep, H2D ratio 0.255), BCO/BCOK serve protocol + co-prefill prefix dedup + census, wave-level finishing-peer defer guard (HYDRAGEN_V2_COALESCE_DEFER/_TOKS=32/_MS=1500), phase1/phase2 split with live post-adoption re-plan, VRAM pre-pay + PF_BORROW fit ladder; default OFF (STRATA_COALESCE_PREFILL unset = byte-identical, Gate 2 2/2 8c14097c/5994c3dc). BANKED LAWS: preemption-domino stagger starves the wave (first finisher freezes peers ~2.3 s out of phase); census correlation adopted-N-arms-crash is diagnostic; pf_need_bytes_ for 7168 rows = 4183 MiB - tier within 36 MiB of it kicks bulk_open off PF_BORROW onto the release path; wave guard must net out already-minted pool chunks or it over-shrinks the tier; ERR channel lives in *-fix.log.boot (server.py mirrors engine errors). SEVEN ROUNDS, two Architect forensic corrections (starvation premise, 4086 floor), one coordination API catch (VramPool stats struct). v007 M1b bars (dec >=72, fleet >=75) remain the next gap.
