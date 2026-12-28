# HydraGen Change Log

Chronological engineering record of every measurement, decision, gate, and release in the clean-sheet `hydragen_v2` rewrite.

> **Latest change:** **[§588 — Jump to latest change](changes/newest/page-01.md#entry-588)**  
> **Ordering & views:** [Newest first (Page 1)](changes/newest/page-01.md) · [Oldest first (Page 1)](changes/chronological/page-01.md) · [Interactive viewer (dynamic sort & search)](changes/index.html)  
> **Totals:** 291 clean-sheet entries (`§331m` → `§588`), paginated at **25 per page** (12 pages).

*(GitHub renders Markdown statically without JavaScript, so use the one-click **Newest first / Oldest first** links above in GitHub, or open [`docs/changes/index.html`](changes/index.html) in a browser for live dynamic sort toggling and instant search.)*

---

## Latest 5 Changes

| Section | Summary | Newest View | Chronological View |
|---|---|---|---|
| `§588` | HYDRAGEN v0.3.6 STATEIO UNIFIED RAM BUDGET, COHERENT PARK-DISK EVICTION, MONITOR CACHE TELEMETRY, PS 5.1 INST… | [Open](changes/newest/page-01.md#entry-588) | [Page 12](changes/chronological/page-12.md#entry-588) |
| `§587` | HYDRAGEN v0.3.5 MULTIMODAL VISION (V1–V5) WITH AN UNCONDITIONAL CPU-DEFAULT VISION ENCODER — FROZEN AT dcce4a… | [Open](changes/newest/page-01.md#entry-587) | [Page 12](changes/chronological/page-12.md#entry-587) |
| `§586` | HYDRAGEN v0.3.4 BUG-FIX RELEASE (C1–C10) FROZEN AT 9e9f342f AND CERTIFIED ON A LINUX RTX 3080 Ti 12 GB @ 260 … | [Open](changes/newest/page-01.md#entry-586) | [Page 12](changes/chronological/page-12.md#entry-586) |
| `§585` | HYDRAGEN v0.3.3 STAGE B ROUND 5 CERTIFIED LIVE ON ms01 (MTP TRANSCRIPT/RING + RUNPATH) AND STAGE C CUT BUILT … | [Open](changes/newest/page-01.md#entry-585) | [Page 12](changes/chronological/page-12.md#entry-585) |
| `§584` | HYDRAGEN v0.2.2 RELEASED, TAGGED, AND DEPLOYED LIVE ON ms01:8080 VIA ./update.sh DOGFOOD (Architect Phase 2 G… | [Open](changes/newest/page-01.md#entry-584) | [Page 12](changes/chronological/page-12.md#entry-584) |

---

## Paginated Index (25 Entries per Page)

| Page | Newest-First View | Oldest-First (Chronological) View |
|---:|---|---|
| 1 | [Page 1 (`§588` → `§564`, 25)](changes/newest/page-01.md) | [Page 1 (`§331m` → `§357`, 25)](changes/chronological/page-01.md) |
| 2 | [Page 2 (`§563` → `§539`, 25)](changes/newest/page-02.md) | [Page 2 (`§358` → `§382`, 25)](changes/chronological/page-02.md) |
| 3 | [Page 3 (`§538` → `§514`, 25)](changes/newest/page-03.md) | [Page 3 (`§383` → `§371`, 25)](changes/chronological/page-03.md) |
| 4 | [Page 4 (`§513` → `§488`, 25)](changes/newest/page-04.md) | [Page 4 (`§372` → `§396`, 25)](changes/chronological/page-04.md) |
| 5 | [Page 5 (`§487` → `§463`, 25)](changes/newest/page-05.md) | [Page 5 (`§397` → `§421`, 25)](changes/chronological/page-05.md) |
| 6 | [Page 6 (`§462` → `§438`, 25)](changes/newest/page-06.md) | [Page 6 (`§422` → `§446`, 25)](changes/chronological/page-06.md) |
| 7 | [Page 7 (`§437` → `§413`, 25)](changes/newest/page-07.md) | [Page 7 (`§447` → `§471`, 25)](changes/chronological/page-07.md) |
| 8 | [Page 8 (`§412` → `§388`, 25)](changes/newest/page-08.md) | [Page 8 (`§472` → `§497`, 25)](changes/chronological/page-08.md) |
| 9 | [Page 9 (`§387` → `§363`, 25)](changes/newest/page-09.md) | [Page 9 (`§498` → `§522`, 25)](changes/chronological/page-09.md) |
| 10 | [Page 10 (`§362` → `§374`, 25)](changes/newest/page-10.md) | [Page 10 (`§523` → `§547`, 25)](changes/chronological/page-10.md) |
| 11 | [Page 11 (`§373` → `§345`, 25)](changes/newest/page-11.md) | [Page 11 (`§548` → `§572`, 25)](changes/chronological/page-11.md) |
| 12 | [Page 12 (`§344` → `§331m`, 16)](changes/newest/page-12.md) | [Page 12 (`§573` → `§588`, 16)](changes/chronological/page-12.md) |

---

## Pre-Rewrite Archive

- **[docs/archive/CHANGES-pre-rewrite.md](archive/CHANGES-pre-rewrite.md)** — Archived `v0.0.2` Strata-fork sections (`§163`–`§179`, Nov 2026) preserved verbatim prior to the clean-sheet `hydragen_v2` rewrite.

## Adding a New Entry

Append a new entry and automatically regenerate both paginated Markdown views, `entries.js`, and this index:

```bash
python tools/build_changes.py --append "§585 [TITLE]: summary... Counter 434."
# Or edit the latest docs/changes/chronological/page-NN.md and run:
python tools/build_changes.py
```
