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
| `§597` | 2026-12-23, v0.3.0 RC PHASE 1 COMPLETE & GATED OFFLINE ON WINDOWS: M11-C HybridDrafterAdapter (--drafter hybr… | [Open](changes/newest/page-01.md#entry-597) | [Page 12](changes/chronological/page-12.md#entry-597) |
| `§596` | 2026-12-23, MILESTONE M12 COMPLETE: Stage M12 merged --no-ff to main (55d30d40), lane pruned, and final v0.3.… | [Open](changes/newest/page-01.md#entry-596) | [Page 12](changes/chronological/page-12.md#entry-596) |
| `§595` | 2026-12-23, MILESTONE M12 PHASE 2B CERTIFIED ON ms01 T=16: 100% bit-exact base row (incl. shexp), Gate 1/2/St… | [Open](changes/newest/page-01.md#entry-595) | [Page 12](changes/chronological/page-12.md#entry-595) |
| `§594` | 2026-12-23, MILESTONE M12 PHASE 1 COMPLETE & GATED OFFLINE ON WINDOWS: M12-A (ILayerSchedule) + M12-B (ILoraA… | [Open](changes/newest/page-01.md#entry-594) | [Page 12](changes/chronological/page-12.md#entry-594) |
| `§593` | 2026-12-23, MILESTONE M11 COMPLETE: Stage M11 merged --no-ff to main (0bff5e3a), lane pruned, and Milestone M… | [Open](changes/newest/page-01.md#entry-593) | [Page 12](changes/chronological/page-12.md#entry-593) |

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
