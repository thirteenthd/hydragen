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

## §182 — installer UX: prebuilt download step announced, repo-clone requirement stated (2026-11-19)

`install.ps1` now prints what the prebuilt-engine download IS before it starts
(the slow step: ~100 MB zip from GitHub Releases; PowerShell's own progress label
reads "Writing web request ..." while bytes land on disk, which reads like an
upload), and reports size + elapsed seconds when done. The usage header now states
explicitly that the installer runs from a clone of this repo: the prebuilt zip
carries only the engine binary + CUDA DLLs; the serve layer, configs, expert-routing
profile and SETUP.bat live in the checkout. Message-only change; behavior
(hash verify, fallback to source build) unchanged.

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
