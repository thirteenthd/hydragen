# HydraGen Change Log

Chronological engineering record of every measurement, decision, gate, and release in the clean-sheet `hydragen_v2` rewrite.

> **Latest change:** **[§597 — Jump to latest change](changes/newest/page-01.md#entry-597)**  
> **Ordering & views:** [Newest first (Page 1)](changes/newest/page-01.md) · [Oldest first (Page 1)](changes/chronological/page-01.md) · [Interactive viewer (dynamic sort & search)](changes/index.html)  
> **Totals:** 300 clean-sheet entries (`§331m` → `§597`), paginated at **25 per page** (12 pages).

*(GitHub renders Markdown statically without JavaScript, so use the one-click **Newest first / Oldest first** links above in GitHub, or open [`docs/changes/index.html`](changes/index.html) in a browser for live dynamic sort toggling and instant search.)*

---

## Latest 5 Changes

| Section | Summary | Newest View | Chronological View |
|---|---|---|---|
| `§597` | HYDRAGEN v0.4.0 M19-2 3-LEVEL STRUCTURAL TUNING PROFILES, CAPABILITY-GATED CONFIGURE ENGINE, AND STRICT TWO-T… | [Open](changes/newest/page-01.md#entry-597) | [Page 12](changes/chronological/page-12.md#entry-597) |
| `§596` | HYDRAGEN v0.4.0 M19-1 SIX ZERO-RECAPTURE CLOSED-LOOP RUNTIME AUTO-TUNERS, CERTIFIED ON DUAL-PLATFORM GPUS WIT… | [Open](changes/newest/page-01.md#entry-596) | [Page 12](changes/chronological/page-12.md#entry-596) |
| `§595` | HYDRAGEN v0.4.0 M18 ASYNC HGTD v1 TAP FLIGHT RECORDER, ZERO-RECAPTURE ZERO-CUDAMALLOC DF2P HOT-RELOAD, AND LO… | [Open](changes/newest/page-01.md#entry-595) | [Page 12](changes/chronological/page-12.md#entry-595) |
| `§594` | HYDRAGEN v0.4.0 M17-2 AUTOMATIC CLOSED-LOOP CONCURRENCY-GATED PCIE EXPERT SHARE, 3-WAY MONITOR POPOVER, 12-PR… | [Open](changes/newest/page-01.md#entry-594) | [Page 12](changes/chronological/page-12.md#entry-594) |
| `§593` | HYDRAGEN v0.4.0 M17-1 INSTANT-BOOT SLICED WARMUP, PERSISTED HGUS v1 EXPERT-USAGE SELF-PROFILING, AND CONCURRE… | [Open](changes/newest/page-01.md#entry-593) | [Page 12](changes/chronological/page-12.md#entry-593) |

---

## Paginated Index (25 Entries per Page)

| Page | Newest-First View | Oldest-First (Chronological) View |
|---:|---|---|
| 1 | [Page 1 (`§597` → `§573`, 25)](changes/newest/page-01.md) | [Page 1 (`§331m` → `§357`, 25)](changes/chronological/page-01.md) |
| 2 | [Page 2 (`§572` → `§548`, 25)](changes/newest/page-02.md) | [Page 2 (`§358` → `§382`, 25)](changes/chronological/page-02.md) |
| 3 | [Page 3 (`§547` → `§523`, 25)](changes/newest/page-03.md) | [Page 3 (`§383` → `§371`, 25)](changes/chronological/page-03.md) |
| 4 | [Page 4 (`§522` → `§498`, 25)](changes/newest/page-04.md) | [Page 4 (`§372` → `§396`, 25)](changes/chronological/page-04.md) |
| 5 | [Page 5 (`§497` → `§472`, 25)](changes/newest/page-05.md) | [Page 5 (`§397` → `§421`, 25)](changes/chronological/page-05.md) |
| 6 | [Page 6 (`§471` → `§447`, 25)](changes/newest/page-06.md) | [Page 6 (`§422` → `§446`, 25)](changes/chronological/page-06.md) |
| 7 | [Page 7 (`§446` → `§422`, 25)](changes/newest/page-07.md) | [Page 7 (`§447` → `§471`, 25)](changes/chronological/page-07.md) |
| 8 | [Page 8 (`§421` → `§397`, 25)](changes/newest/page-08.md) | [Page 8 (`§472` → `§497`, 25)](changes/chronological/page-08.md) |
| 9 | [Page 9 (`§396` → `§372`, 25)](changes/newest/page-09.md) | [Page 9 (`§498` → `§522`, 25)](changes/chronological/page-09.md) |
| 10 | [Page 10 (`§371` → `§383`, 25)](changes/newest/page-10.md) | [Page 10 (`§523` → `§547`, 25)](changes/chronological/page-10.md) |
| 11 | [Page 11 (`§382` → `§358`, 25)](changes/newest/page-11.md) | [Page 11 (`§548` → `§572`, 25)](changes/chronological/page-11.md) |
| 12 | [Page 12 (`§357` → `§331m`, 25)](changes/newest/page-12.md) | [Page 12 (`§573` → `§597`, 25)](changes/chronological/page-12.md) |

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
