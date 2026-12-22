# HydraGen Change Log

Chronological engineering record of every measurement, decision, gate, and release in the clean-sheet `hydragen_v2` rewrite.

> **Latest change:** **[§584 — Jump to latest change](changes/newest/page-01.md#entry-584)**  
> **Ordering & views:** [Newest first (Page 1)](changes/newest/page-01.md) · [Oldest first (Page 1)](changes/chronological/page-01.md) · [Interactive viewer (dynamic sort & search)](changes/index.html)  
> **Totals:** 287 clean-sheet entries (`§331m` → `§584`), paginated at **25 per page** (12 pages).

*(GitHub renders Markdown statically without JavaScript, so use the one-click **Newest first / Oldest first** links above in GitHub, or open [`docs/changes/index.html`](changes/index.html) in a browser for live dynamic sort toggling and instant search.)*

---

## Latest 5 Changes

| Section | Summary | Newest View | Chronological View |
|---|---|---|---|
| `§584` | HYDRAGEN v0.2.2 RELEASED, TAGGED, AND DEPLOYED LIVE ON ms01:8080 VIA ./update.sh DOGFOOD (Architect Phase 2 G… | [Open](changes/newest/page-01.md#entry-584) | [Page 12](changes/chronological/page-12.md#entry-584) |
| `§583` | v0.2.2 PHASE 1b COMPLETE & GATED OFFLINE ON WINDOWS (U1 sharded-pages fix + I1-I3 install/update/configs/READ… | [Open](changes/newest/page-01.md#entry-583) | [Page 12](changes/chronological/page-12.md#entry-583) |
| `§582` | v0.2.2 PHASE 1 OFFLINE IMPL COMPLETE & GATED ON WINDOWS (U1-U3 Monitor UI & /metrics fixes, ZERO ms01 touch; … | [Open](changes/newest/page-01.md#entry-582) | [Page 12](changes/chronological/page-12.md#entry-582) |
| `§581` | v0.3.0 M10-A ROADMAP ADDITION BANKED ON dev/campaign-ledger (Architect handoff msg_9ad7de661a0c, docs-only) | [Open](changes/newest/page-01.md#entry-581) | [Page 12](changes/chronological/page-12.md#entry-581) |
| `§580` | HYDRAGEN v0.2.1 PRODUCTION SERVICE DEPLOYED & VERIFIED ON ms01 (:8080, hydragen.service; Architect handoff ms… | [Open](changes/newest/page-01.md#entry-580) | [Page 12](changes/chronological/page-12.md#entry-580) |

---

## Paginated Index (25 Entries per Page)

| Page | Newest-First View | Oldest-First (Chronological) View |
|---:|---|---|
| 1 | [Page 1 (`§584` → `§560`, 25)](changes/newest/page-01.md) | [Page 1 (`§331m` → `§357`, 25)](changes/chronological/page-01.md) |
| 2 | [Page 2 (`§559` → `§535`, 25)](changes/newest/page-02.md) | [Page 2 (`§358` → `§382`, 25)](changes/chronological/page-02.md) |
| 3 | [Page 3 (`§534` → `§510`, 25)](changes/newest/page-03.md) | [Page 3 (`§383` → `§371`, 25)](changes/chronological/page-03.md) |
| 4 | [Page 4 (`§509` → `§484`, 25)](changes/newest/page-04.md) | [Page 4 (`§372` → `§396`, 25)](changes/chronological/page-04.md) |
| 5 | [Page 5 (`§483` → `§459`, 25)](changes/newest/page-05.md) | [Page 5 (`§397` → `§421`, 25)](changes/chronological/page-05.md) |
| 6 | [Page 6 (`§458` → `§434`, 25)](changes/newest/page-06.md) | [Page 6 (`§422` → `§446`, 25)](changes/chronological/page-06.md) |
| 7 | [Page 7 (`§433` → `§409`, 25)](changes/newest/page-07.md) | [Page 7 (`§447` → `§471`, 25)](changes/chronological/page-07.md) |
| 8 | [Page 8 (`§408` → `§384`, 25)](changes/newest/page-08.md) | [Page 8 (`§472` → `§497`, 25)](changes/chronological/page-08.md) |
| 9 | [Page 9 (`§383` → `§359`, 25)](changes/newest/page-09.md) | [Page 9 (`§498` → `§522`, 25)](changes/chronological/page-09.md) |
| 10 | [Page 10 (`§358` → `§370`, 25)](changes/newest/page-10.md) | [Page 10 (`§523` → `§547`, 25)](changes/chronological/page-10.md) |
| 11 | [Page 11 (`§369` → `§338`, 25)](changes/newest/page-11.md) | [Page 11 (`§548` → `§572`, 25)](changes/chronological/page-11.md) |
| 12 | [Page 12 (`§337` → `§331m`, 12)](changes/newest/page-12.md) | [Page 12 (`§573` → `§584`, 12)](changes/chronological/page-12.md) |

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
