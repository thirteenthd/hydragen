# HydraGen Change Log

Chronological engineering record of every measurement, decision, gate, and release in the clean-sheet `hydragen_v2` rewrite.

> **Latest change:** **[§604 — Jump to latest change](changes/newest/page-01.md#entry-604)**  
> **Ordering & views:** [Newest first (Page 1)](changes/newest/page-01.md) · [Oldest first (Page 1)](changes/chronological/page-01.md) · [Interactive viewer (dynamic sort & search)](changes/index.html)  
> **Totals:** 307 clean-sheet entries (`§331m` → `§604`), paginated at **25 per page** (13 pages).

*(GitHub renders Markdown statically without JavaScript, so use the one-click **Newest first / Oldest first** links above in GitHub, or open [`docs/changes/index.html`](changes/index.html) in a browser for live dynamic sort toggling and instant search.)*

---

## Latest 5 Changes

| Section | Summary | Newest View | Chronological View |
|---|---|---|---|
| `§604` | HYDRAGEN v0.3.3 RELEASED, TAGGED AND DEPLOYED LIVE ON ms01:8080 VIA ./update.sh PREBUILT INSTALL + --reconfig… | [Open](changes/newest/page-01.md#entry-604) | [Page 13](changes/chronological/page-13.md#entry-604) |
| `§603` | 2026-12-23, HYDRAGEN v0.3.2 RELEASED, TAGGED & DEPLOYED LIVE ON ms01:8080: Live runtime census & Monitor Conv… | [Open](changes/newest/page-01.md#entry-603) | [Page 13](changes/chronological/page-13.md#entry-603) |
| `§602` | 2026-12-23, HYDRAGEN v0.3.2 PHASE 1 COMPLETE & GATED OFFLINE ON WINDOWS: Throttled zero-sync live runtime cen… | [Open](changes/newest/page-01.md#entry-602) | [Page 13](changes/chronological/page-13.md#entry-602) |
| `§601` | 2026-12-23, HYDRAGEN v0.3.1 RELEASED, TAGGED & DEPLOYED LIVE ON ms01:8080: Published 2-shard Qwen4-35B-A3B Di… | [Open](changes/newest/page-01.md#entry-601) | [Page 13](changes/chronological/page-13.md#entry-601) |
| `§600` | 2026-12-23, HYDRAGEN v0.3.1 PHASE 1 COMPLETE & GATED OFFLINE ON WINDOWS: Direct 2-shard GGUF adaptation for p… | [Open](changes/newest/page-01.md#entry-600) | [Page 13](changes/chronological/page-13.md#entry-600) |

---

## Paginated Index (25 Entries per Page)

| Page | Newest-First View | Oldest-First (Chronological) View |
|---:|---|---|
| 1 | [Page 1 (`§604` → `§580`, 25)](changes/newest/page-01.md) | [Page 1 (`§331m` → `§357`, 25)](changes/chronological/page-01.md) |
| 2 | [Page 2 (`§579` → `§555`, 25)](changes/newest/page-02.md) | [Page 2 (`§358` → `§382`, 25)](changes/chronological/page-02.md) |
| 3 | [Page 3 (`§554` → `§530`, 25)](changes/newest/page-03.md) | [Page 3 (`§383` → `§371`, 25)](changes/chronological/page-03.md) |
| 4 | [Page 4 (`§529` → `§505`, 25)](changes/newest/page-04.md) | [Page 4 (`§372` → `§396`, 25)](changes/chronological/page-04.md) |
| 5 | [Page 5 (`§504` → `§479`, 25)](changes/newest/page-05.md) | [Page 5 (`§397` → `§421`, 25)](changes/chronological/page-05.md) |
| 6 | [Page 6 (`§478` → `§454`, 25)](changes/newest/page-06.md) | [Page 6 (`§422` → `§446`, 25)](changes/chronological/page-06.md) |
| 7 | [Page 7 (`§453` → `§429`, 25)](changes/newest/page-07.md) | [Page 7 (`§447` → `§471`, 25)](changes/chronological/page-07.md) |
| 8 | [Page 8 (`§428` → `§404`, 25)](changes/newest/page-08.md) | [Page 8 (`§472` → `§497`, 25)](changes/chronological/page-08.md) |
| 9 | [Page 9 (`§403` → `§379`, 25)](changes/newest/page-09.md) | [Page 9 (`§498` → `§522`, 25)](changes/chronological/page-09.md) |
| 10 | [Page 10 (`§378` → `§354`, 25)](changes/newest/page-10.md) | [Page 10 (`§523` → `§547`, 25)](changes/chronological/page-10.md) |
| 11 | [Page 11 (`§353` → `§365`, 25)](changes/newest/page-11.md) | [Page 11 (`§548` → `§572`, 25)](changes/chronological/page-11.md) |
| 12 | [Page 12 (`§364` → `§334-B1b/B1c`, 25)](changes/newest/page-12.md) | [Page 12 (`§573` → `§597`, 25)](changes/chronological/page-12.md) |
| 13 | [Page 13 (`§334-B1` → `§331m`, 7)](changes/newest/page-13.md) | [Page 13 (`§598` → `§604`, 7)](changes/chronological/page-13.md) |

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
