# HydraGen Change Log

Chronological engineering record of every measurement, decision, gate, and release in the clean-sheet `hydragen_v2` rewrite.

> **Latest change:** **[§606 — Jump to latest change](changes/newest/page-01.md#entry-606)**  
> **Ordering & views:** [Newest first (Page 1)](changes/newest/page-01.md) · [Oldest first (Page 1)](changes/chronological/page-01.md) · [Interactive viewer (dynamic sort & search)](changes/index.html)  
> **Totals:** 309 clean-sheet entries (`§331m` → `§606`), paginated at **25 per page** (13 pages).

*(GitHub renders Markdown statically without JavaScript, so use the one-click **Newest first / Oldest first** links above in GitHub, or open [`docs/changes/index.html`](changes/index.html) in a browser for live dynamic sort toggling and instant search.)*

---

## Latest 5 Changes

| Section | Summary | Newest View | Chronological View |
|---|---|---|---|
| `§606` | HYDRAGEN v0.4.4 RELEASE CUT AND DUAL-PLATFORM HARDWARE CERTIFICATION ON QWEN3.8-FLASH-NEXT AND 40L QWEN4-35B-… | [Open](changes/newest/page-01.md#entry-606) | [Page 13](changes/chronological/page-13.md#entry-606) |
| `§605` | HYDRAGEN v0.4.4 STAGE M19-R: RANK-MAJOR WATER-FILLED EXPERTCACHE, LIVE EXPERT-USAGE OVERRIDE, ADAPT_LAW=1 SLO… | [Open](changes/newest/page-01.md#entry-605) | [Page 13](changes/chronological/page-13.md#entry-605) |
| `§604` | HYDRAGEN v0.4.3 RELEASE CUT AND DUAL-PLATFORM HARDWARE CERTIFICATION ON QWEN3.8-FLASH-NEXT AND 40L QWEN4-35B-… | [Open](changes/newest/page-01.md#entry-604) | [Page 13](changes/chronological/page-13.md#entry-604) |
| `§603` | HYDRAGEN v0.4.3 STAGE M19-P: RESIDENCY AUTO-CADENCE AND HYSTERESIS, SOLO SPEC-VERIFY PCIE IMC GUARD, TRUE SPE… | [Open](changes/newest/page-01.md#entry-603) | [Page 13](changes/chronological/page-13.md#entry-603) |
| `§602` | HYDRAGEN v0.4.2 RELEASE CUT AND DUAL-PLATFORM HARDWARE CERTIFICATION ON QWEN3.8-FLASH-NEXT AND 40L QWEN4-35B-… | [Open](changes/newest/page-01.md#entry-602) | [Page 13](changes/chronological/page-13.md#entry-602) |

---

## Paginated Index (25 Entries per Page)

| Page | Newest-First View | Oldest-First (Chronological) View |
|---:|---|---|
| 1 | [Page 1 (`§606` → `§582`, 25)](changes/newest/page-01.md) | [Page 1 (`§331m` → `§357`, 25)](changes/chronological/page-01.md) |
| 2 | [Page 2 (`§581` → `§557`, 25)](changes/newest/page-02.md) | [Page 2 (`§358` → `§382`, 25)](changes/chronological/page-02.md) |
| 3 | [Page 3 (`§556` → `§532`, 25)](changes/newest/page-03.md) | [Page 3 (`§383` → `§371`, 25)](changes/chronological/page-03.md) |
| 4 | [Page 4 (`§531` → `§507`, 25)](changes/newest/page-04.md) | [Page 4 (`§372` → `§396`, 25)](changes/chronological/page-04.md) |
| 5 | [Page 5 (`§506` → `§481`, 25)](changes/newest/page-05.md) | [Page 5 (`§397` → `§421`, 25)](changes/chronological/page-05.md) |
| 6 | [Page 6 (`§480` → `§456`, 25)](changes/newest/page-06.md) | [Page 6 (`§422` → `§446`, 25)](changes/chronological/page-06.md) |
| 7 | [Page 7 (`§455` → `§431`, 25)](changes/newest/page-07.md) | [Page 7 (`§447` → `§471`, 25)](changes/chronological/page-07.md) |
| 8 | [Page 8 (`§430` → `§406`, 25)](changes/newest/page-08.md) | [Page 8 (`§472` → `§497`, 25)](changes/chronological/page-08.md) |
| 9 | [Page 9 (`§405` → `§381`, 25)](changes/newest/page-09.md) | [Page 9 (`§498` → `§522`, 25)](changes/chronological/page-09.md) |
| 10 | [Page 10 (`§380` → `§356`, 25)](changes/newest/page-10.md) | [Page 10 (`§523` → `§547`, 25)](changes/chronological/page-10.md) |
| 11 | [Page 11 (`§355` → `§367`, 25)](changes/newest/page-11.md) | [Page 11 (`§548` → `§572`, 25)](changes/chronological/page-11.md) |
| 12 | [Page 12 (`§366` → `§334`, 25)](changes/newest/page-12.md) | [Page 12 (`§573` → `§597`, 25)](changes/chronological/page-12.md) |
| 13 | [Page 13 (`§334-B3` → `§331m`, 9)](changes/newest/page-13.md) | [Page 13 (`§598` → `§606`, 9)](changes/chronological/page-13.md) |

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
