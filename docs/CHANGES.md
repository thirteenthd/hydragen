# HydraGen Change Log

Chronological engineering record of every measurement, decision, gate, and release in the clean-sheet `hydragen_v2` rewrite.

> **Latest change:** **[§598 — Jump to latest change](changes/newest/page-01.md#entry-598)**  
> **Ordering & views:** [Newest first (Page 1)](changes/newest/page-01.md) · [Oldest first (Page 1)](changes/chronological/page-01.md) · [Interactive viewer (dynamic sort & search)](changes/index.html)  
> **Totals:** 301 clean-sheet entries (`§331m` → `§598`), paginated at **25 per page** (13 pages).

*(GitHub renders Markdown statically without JavaScript, so use the one-click **Newest first / Oldest first** links above in GitHub, or open [`docs/changes/index.html`](changes/index.html) in a browser for live dynamic sort toggling and instant search.)*

---

## Latest 5 Changes

| Section | Summary | Newest View | Chronological View |
|---|---|---|---|
| `§598` | 2026-12-23, HYDRAGEN v0.3.0 RELEASED, TAGGED & DEPLOYED LIVE ON ms01:8080: M10->M12 modular adapters + M11-C … | [Open](changes/newest/page-01.md#entry-598) | [Page 13](changes/chronological/page-13.md#entry-598) |
| `§597` | 2026-12-23, v0.3.0 RC PHASE 1 COMPLETE & GATED OFFLINE ON WINDOWS: M11-C HybridDrafterAdapter (--drafter hybr… | [Open](changes/newest/page-01.md#entry-597) | [Page 12](changes/chronological/page-12.md#entry-597) |
| `§596` | 2026-12-23, MILESTONE M12 COMPLETE: Stage M12 merged --no-ff to main (55d30d40), lane pruned, and final v0.3.… | [Open](changes/newest/page-01.md#entry-596) | [Page 12](changes/chronological/page-12.md#entry-596) |
| `§595` | 2026-12-23, MILESTONE M12 PHASE 2B CERTIFIED ON ms01 T=16: 100% bit-exact base row (incl. shexp), Gate 1/2/St… | [Open](changes/newest/page-01.md#entry-595) | [Page 12](changes/chronological/page-12.md#entry-595) |
| `§594` | 2026-12-23, MILESTONE M12 PHASE 1 COMPLETE & GATED OFFLINE ON WINDOWS: M12-A (ILayerSchedule) + M12-B (ILoraA… | [Open](changes/newest/page-01.md#entry-594) | [Page 12](changes/chronological/page-12.md#entry-594) |

---

## Paginated Index (25 Entries per Page)

| Page | Newest-First View | Oldest-First (Chronological) View |
|---:|---|---|
| 1 | [Page 1 (`§598` → `§574`, 25)](changes/newest/page-01.md) | [Page 1 (`§331m` → `§357`, 25)](changes/chronological/page-01.md) |
| 2 | [Page 2 (`§573` → `§549`, 25)](changes/newest/page-02.md) | [Page 2 (`§358` → `§382`, 25)](changes/chronological/page-02.md) |
| 3 | [Page 3 (`§548` → `§524`, 25)](changes/newest/page-03.md) | [Page 3 (`§383` → `§371`, 25)](changes/chronological/page-03.md) |
| 4 | [Page 4 (`§523` → `§499`, 25)](changes/newest/page-04.md) | [Page 4 (`§372` → `§396`, 25)](changes/chronological/page-04.md) |
| 5 | [Page 5 (`§498` → `§473`, 25)](changes/newest/page-05.md) | [Page 5 (`§397` → `§421`, 25)](changes/chronological/page-05.md) |
| 6 | [Page 6 (`§472` → `§448`, 25)](changes/newest/page-06.md) | [Page 6 (`§422` → `§446`, 25)](changes/chronological/page-06.md) |
| 7 | [Page 7 (`§447` → `§423`, 25)](changes/newest/page-07.md) | [Page 7 (`§447` → `§471`, 25)](changes/chronological/page-07.md) |
| 8 | [Page 8 (`§422` → `§398`, 25)](changes/newest/page-08.md) | [Page 8 (`§472` → `§497`, 25)](changes/chronological/page-08.md) |
| 9 | [Page 9 (`§397` → `§373`, 25)](changes/newest/page-09.md) | [Page 9 (`§498` → `§522`, 25)](changes/chronological/page-09.md) |
| 10 | [Page 10 (`§372` → `§384`, 25)](changes/newest/page-10.md) | [Page 10 (`§523` → `§547`, 25)](changes/chronological/page-10.md) |
| 11 | [Page 11 (`§383` → `§359`, 25)](changes/newest/page-11.md) | [Page 11 (`§548` → `§572`, 25)](changes/chronological/page-11.md) |
| 12 | [Page 12 (`§358` → `§331h`, 25)](changes/newest/page-12.md) | [Page 12 (`§573` → `§597`, 25)](changes/chronological/page-12.md) |
| 13 | [Page 13 (`§331m` → `§331m`, 1)](changes/newest/page-13.md) | [Page 13 (`§598` → `§598`, 1)](changes/chronological/page-13.md) |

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
