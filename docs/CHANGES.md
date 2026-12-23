# HydraGen Change Log

Chronological engineering record of every measurement, decision, gate, and release in the clean-sheet `hydragen_v2` rewrite.

> **Latest change:** **[§595 — Jump to latest change](changes/newest/page-01.md#entry-595)**  
> **Ordering & views:** [Newest first (Page 1)](changes/newest/page-01.md) · [Oldest first (Page 1)](changes/chronological/page-01.md) · [Interactive viewer (dynamic sort & search)](changes/index.html)  
> **Totals:** 298 clean-sheet entries (`§331m` → `§595`), paginated at **25 per page** (12 pages).

*(GitHub renders Markdown statically without JavaScript, so use the one-click **Newest first / Oldest first** links above in GitHub, or open [`docs/changes/index.html`](changes/index.html) in a browser for live dynamic sort toggling and instant search.)*

---

## Latest 5 Changes

| Section | Summary | Newest View | Chronological View |
|---|---|---|---|
| `§595` | 2026-12-23, MILESTONE M12 PHASE 2B CERTIFIED ON ms01 T=16: 100% bit-exact base row (incl. shexp), Gate 1/2/St… | [Open](changes/newest/page-01.md#entry-595) | [Page 12](changes/chronological/page-12.md#entry-595) |
| `§594` | 2026-12-23, MILESTONE M12 PHASE 1 COMPLETE & GATED OFFLINE ON WINDOWS: M12-A (ILayerSchedule) + M12-B (ILoraA… | [Open](changes/newest/page-01.md#entry-594) | [Page 12](changes/chronological/page-12.md#entry-594) |
| `§593` | 2026-12-23, MILESTONE M11 COMPLETE: Stage M11 merged --no-ff to main (0bff5e3a), lane pruned, and Milestone M… | [Open](changes/newest/page-01.md#entry-593) | [Page 12](changes/chronological/page-12.md#entry-593) |
| `§592` | 2026-12-23, v0.3.0 Stage M11 (M11-A + M11-B) Phase 2 live ms01 T=16 Stages 1-3 FULL PASS — HOLD for Architect… | [Open](changes/newest/page-01.md#entry-592) | [Page 12](changes/chronological/page-12.md#entry-592) |
| `§591` | 2026-12-23, v0.3.0 Stage M11 (M11-A + M11-B) Phase 1 offline implementation & Windows W1-Rel/RTX 3090/Python … | [Open](changes/newest/page-01.md#entry-591) | [Page 12](changes/chronological/page-12.md#entry-591) |

---

## Paginated Index (25 Entries per Page)

| Page | Newest-First View | Oldest-First (Chronological) View |
|---:|---|---|
| 1 | [Page 1 (`§595` → `§571`, 25)](changes/newest/page-01.md) | [Page 1 (`§331m` → `§357`, 25)](changes/chronological/page-01.md) |
| 2 | [Page 2 (`§570` → `§546`, 25)](changes/newest/page-02.md) | [Page 2 (`§358` → `§382`, 25)](changes/chronological/page-02.md) |
| 3 | [Page 3 (`§545` → `§521`, 25)](changes/newest/page-03.md) | [Page 3 (`§383` → `§371`, 25)](changes/chronological/page-03.md) |
| 4 | [Page 4 (`§520` → `§496`, 25)](changes/newest/page-04.md) | [Page 4 (`§372` → `§396`, 25)](changes/chronological/page-04.md) |
| 5 | [Page 5 (`§495` → `§470`, 25)](changes/newest/page-05.md) | [Page 5 (`§397` → `§421`, 25)](changes/chronological/page-05.md) |
| 6 | [Page 6 (`§469` → `§445`, 25)](changes/newest/page-06.md) | [Page 6 (`§422` → `§446`, 25)](changes/chronological/page-06.md) |
| 7 | [Page 7 (`§444` → `§420`, 25)](changes/newest/page-07.md) | [Page 7 (`§447` → `§471`, 25)](changes/chronological/page-07.md) |
| 8 | [Page 8 (`§419` → `§395`, 25)](changes/newest/page-08.md) | [Page 8 (`§472` → `§497`, 25)](changes/chronological/page-08.md) |
| 9 | [Page 9 (`§394` → `§370`, 25)](changes/newest/page-09.md) | [Page 9 (`§498` → `§522`, 25)](changes/chronological/page-09.md) |
| 10 | [Page 10 (`§369` → `§381`, 25)](changes/newest/page-10.md) | [Page 10 (`§523` → `§547`, 25)](changes/chronological/page-10.md) |
| 11 | [Page 11 (`§380` → `§356`, 25)](changes/newest/page-11.md) | [Page 11 (`§548` → `§572`, 25)](changes/chronological/page-11.md) |
| 12 | [Page 12 (`§355` → `§331m`, 23)](changes/newest/page-12.md) | [Page 12 (`§573` → `§595`, 23)](changes/chronological/page-12.md) |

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
