#!/usr/bin/env python3
"""HydraGen changelog paginator and view builder.

Manages the clean-sheet rewrite changelog in docs/changes/:
  - Canonical source pages: docs/changes/chronological/page-01.md .. page-NN.md (oldest first, 25/page)
  - Reverse-sorted view:    docs/changes/newest/page-01.md .. page-NN.md (newest first, 25/page)
  - Interactive data file:  docs/changes/entries.js (consumed by docs/changes/index.html)
  - Landing index:          docs/CHANGES.md (Jump to latest, order switcher, page index, archive link)

Usage:
  python tools/build_changes.py                           # rebuild all views from chronological pages
  python tools/build_changes.py --append "§585 [...]"     # append a new entry and rebuild all views
  python tools/build_changes.py --append-file entry.txt   # append entry from file and rebuild
  python tools/build_changes.py --check                   # verify pagination, links, and zero-loss invariants
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

PER_PAGE = 25
ENTRY_START_RE = re.compile(r"^<!--\s*entry:start\s+id=([^\s]+)\s+label=(.*?)\s*-->$")
ENTRY_END_RE = re.compile(r"^<!--\s*entry:end\s*-->$")


@dataclass
class Entry:
    id: str
    label: str
    title: str
    body: str


def _parse_entry_header(first_line: str, seq_idx: int, seen_ids: set[str]) -> tuple[str, str, str, str]:
    """Extract (id, label, title, inline_body_remainder) from a raw CHANGES.md entry opening line."""
    line = first_line.strip()
    if line.startswith("## "):
        heading = line[3:].strip()
        m_sec = re.match(r"^(§\d+[A-Za-z0-9\-/]*)\b\s*(?:[—\-:]\s*)?(.*)$", heading)
        if m_sec:
            label = m_sec.group(1)
            title = heading
            base_id = "entry-" + re.sub(r"[^a-z0-9]+", "-", label.lstrip("§").lower()).strip("-")
        else:
            m_num = re.match(r"^(\d+)\.\s*(?:(§\d+[A-Za-z0-9\-/]*)\b)?\s*(.*)$", heading)
            if m_num:
                label = f"§{m_num.group(1)}"
                title = heading
                base_id = f"entry-{m_num.group(1)}"
            else:
                m_dash = re.match(r"^(\d+)\s*[-—]\s*(.*)$", heading)
                if m_dash:
                    label = f"§{m_dash.group(1)}"
                    title = heading
                    base_id = f"entry-{m_dash.group(1)}"
                else:
                    label = f"#{seq_idx}"
                    title = heading
                    base_id = f"entry-{seq_idx}"
        remainder = ""
    else:
        # Compact ledger format: "§584 [TITLE]: body..." or "§560 [TITLE + body]" or "§378 — TITLE: body..."
        m_br = re.match(r"^(§\d+[A-Za-z0-9\-/]*)\s+\[(.*)$", line)
        if m_br:
            label = m_br.group(1)
            raw_after = m_br.group(2)
            # Find matching ']' respecting nested brackets
            depth, close_pos = 1, -1
            for idx_c, ch in enumerate(raw_after):
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        close_pos = idx_c
                        break
            if close_pos != -1:
                inside = raw_after[:close_pos].strip()
                after_close = raw_after[close_pos + 1:].lstrip()
                if after_close.startswith(":"):
                    after_close = after_close[1:].lstrip()
                if after_close:
                    title = f"{label} — {inside}"
                    remainder = after_close
                elif len(inside) > 150 and ":" in inside[:150]:
                    head, tail = inside.split(":", 1)
                    title = f"{label} — {head.strip()}"
                    remainder = tail.strip()
                else:
                    title = f"{label} — {inside}"
                    remainder = ""
            else:
                # Unclosed '[' on opening line
                if ":" in raw_after[:150]:
                    head, tail = raw_after.split(":", 1)
                    title = f"{label} — {head.strip()}"
                    remainder = tail.strip()
                else:
                    title = f"{label} — {raw_after[:150].strip()}"
                    remainder = raw_after[150:].strip()
            base_id = "entry-" + re.sub(r"[^a-z0-9]+", "-", label.lstrip("§").lower()).strip("-")
        else:
            m_em = re.match(r"^(§\d+[A-Za-z0-9\-/]*)\s+—\s*(.*)$", line)
            if m_em:
                label = m_em.group(1)
                rest = m_em.group(2).strip()
                if ":" in rest and rest.index(":") <= 140:
                    head, tail = rest.split(":", 1)
                    title = f"{label} — {head.strip()}"
                    remainder = tail.strip()
                else:
                    title = f"{label} — {rest[:140]}"
                    remainder = rest[140:].strip() if len(rest) > 140 else ""
                base_id = "entry-" + re.sub(r"[^a-z0-9]+", "-", label.lstrip("§").lower()).strip("-")
            else:
                m_any = re.match(r"^(§\d+[A-Za-z0-9\-/]*)\b\s*(.*)$", line)
                if m_any:
                    label = m_any.group(1)
                    rest = m_any.group(2).strip()
                    title = f"{label} — {rest[:140]}" if rest else label
                    remainder = rest[140:].strip() if len(rest) > 140 else ""
                    base_id = "entry-" + re.sub(r"[^a-z0-9]+", "-", label.lstrip("§").lower()).strip("-")
                else:
                    label = f"#{seq_idx}"
                    title = line[:140]
                    remainder = line[140:].strip() if len(line) > 140 else ""
                    base_id = f"entry-{seq_idx}"

    eid = base_id
    suffix = 2
    while eid in seen_ids:
        eid = f"{base_id}-{suffix}"
        suffix += 1
    seen_ids.add(eid)
    return eid, label, title, remainder


def parse_raw_entry_block(block_lines: list[str], seq_idx: int, seen_ids: set[str]) -> Entry:
    """Convert raw lines of one entry into a structured Entry without losing any text."""
    while block_lines and not block_lines[0].strip():
        block_lines = block_lines[1:]
    while block_lines and not block_lines[-1].strip():
        block_lines = block_lines[:-1]
    eid, label, title, remainder = _parse_entry_header(block_lines[0], seq_idx, seen_ids)
    tail = block_lines[1:]
    while tail and not tail[0].strip():
        tail = tail[1:]
    body_parts: list[str] = []
    if remainder:
        body_parts.append(remainder)
    if tail:
        body_parts.append("\n".join(tail))
    body = "\n\n".join(body_parts).strip()
    return Entry(id=eid, label=label, title=title, body=body)


def split_raw_rewrite_lines(lines: list[str]) -> list[list[str]]:
    """Split clean-sheet rewrite lines into entry line-blocks."""
    starts: list[int] = []
    for idx, line in enumerate(lines):
        if line.startswith("## ") or re.match(r"^§\d+\s+(?:\[|—)", line):
            starts.append(idx)
    blocks: list[list[str]] = []
    for i, st in enumerate(starts):
        en = starts[i + 1] if i + 1 < len(starts) else len(lines)
        blocks.append(lines[st:en])
    return blocks


def load_entries_from_chronological(chrono_dir: Path) -> list[Entry]:
    """Read all canonical Entry objects from docs/changes/chronological/page-*.md."""
    entries: list[Entry] = []
    for page_file in sorted(chrono_dir.glob("page-*.md")):
        lines = page_file.read_text(encoding="utf-8").splitlines()
        i = 0
        while i < len(lines):
            m = ENTRY_START_RE.match(lines[i].strip())
            if not m:
                i += 1
                continue
            eid, label = m.group(1), m.group(2)
            i += 1
            block: list[str] = []
            while i < len(lines) and not ENTRY_END_RE.match(lines[i].strip()):
                block.append(lines[i])
                i += 1
            # Consume optional <a id="..."></a> and ## Title
            j = 0
            while j < len(block) and not block[j].strip():
                j += 1
            if j < len(block) and block[j].strip().startswith("<a id="):
                j += 1
            while j < len(block) and not block[j].strip():
                j += 1
            title = label
            if j < len(block) and block[j].startswith("## "):
                title = block[j][3:].strip()
                j += 1
            body = "\n".join(block[j:]).strip()
            entries.append(Entry(id=eid, label=label, title=title, body=body))
            i += 1
    return entries


def _page_filename(page_num: int) -> str:
    return f"page-{page_num:02d}.md"


def _render_nav(order: str, page_num: int, total_pages: int, latest: Entry) -> str:
    other_label = "Oldest first" if order == "newest" else "Newest first"
    other_dir = "chronological" if order == "newest" else "newest"
    latest_link = f"../newest/page-01.md#{latest.id}" if order != "newest" else f"page-01.md#{latest.id}"
    nav_links = [
        f"[Jump to latest ({latest.label})]({latest_link})",
        f"[Switch to {other_label}](../{other_dir}/page-01.md)",
        "[Interactive Viewer](../index.html)",
        "[Index](../../CHANGES.md)",
    ]
    pager = []
    if page_num > 1:
        pager.append(f"[« First]({_page_filename(1)})")
        pager.append(f"[‹ Prev]({_page_filename(page_num - 1)})")
    else:
        pager.append("« First")
        pager.append("‹ Prev")
    pager.append(f"**Page {page_num} of {total_pages}**")
    if page_num < total_pages:
        pager.append(f"[Next ›]({_page_filename(page_num + 1)})")
        pager.append(f"[Last »]({_page_filename(total_pages)})")
    else:
        pager.append("Next ›")
        pager.append("Last »")
    return " · ".join(nav_links) + "  \n" + " · ".join(pager)


def _render_page_md(order: str, page_num: int, total_pages: int, slice_entries: list[Entry], latest: Entry) -> str:
    order_title = "Newest First" if order == "newest" else "Oldest First (Chronological)"
    rng = f"{slice_entries[0].label} → {slice_entries[-1].label}" if slice_entries else "empty"
    nav = _render_nav(order, page_num, total_pages, latest)
    parts = [
        f"# HydraGen Change Log — {order_title} (Page {page_num} of {total_pages})",
        "",
        f"> Entries on this page: **{len(slice_entries)}** (`{rng}`)",
        "",
        nav,
        "",
        "---",
        "",
    ]
    for e in slice_entries:
        parts.append(f"<!-- entry:start id={e.id} label={e.label} -->")
        parts.append(f'<a id="{e.id}"></a>')
        parts.append(f"## {e.title}")
        parts.append("")
        if e.body:
            parts.append(e.body)
            parts.append("")
        parts.append("<!-- entry:end -->")
        parts.append("")
        parts.append("---")
        parts.append("")
    parts.append(nav)
    parts.append("")
    return "\n".join(parts)


def _short_summary(e: Entry, limit: int = 110) -> str:
    t = e.title
    # Strip leading duplicate label if present
    for sep in (" — ", " - ", ": "):
        if t.startswith(e.label + sep):
            t = t[len(e.label) + len(sep):]
            break
    t = t.replace("|", "\\|").strip()
    return (t[: limit - 1] + "…") if len(t) > limit else t


def write_all_views(docs_dir: Path, entries: list[Entry]) -> None:
    if not entries:
        raise ValueError("Cannot build changelog views from zero entries")

    changes_dir = docs_dir / "changes"
    chrono_dir = changes_dir / "chronological"
    newest_dir = changes_dir / "newest"
    chrono_dir.mkdir(parents=True, exist_ok=True)
    newest_dir.mkdir(parents=True, exist_ok=True)

    total = len(entries)
    total_pages = math.ceil(total / PER_PAGE)
    latest = entries[-1]
    earliest = entries[0]

    # Remove stale page files above total_pages
    for d in (chrono_dir, newest_dir):
        for old in d.glob("page-*.md"):
            old.unlink()

    # 1. Chronological (oldest first)
    chrono_ranges: list[tuple[int, str, str, int]] = []
    for p in range(1, total_pages + 1):
        sl = entries[(p - 1) * PER_PAGE : p * PER_PAGE]
        chrono_ranges.append((p, sl[0].label, sl[-1].label, len(sl)))
        (chrono_dir / _page_filename(p)).write_text(
            _render_page_md("chronological", p, total_pages, sl, latest),
            encoding="utf-8",
            newline="\n",
        )

    # 2. Newest first
    rev = list(reversed(entries))
    newest_ranges: list[tuple[int, str, str, int]] = []
    for p in range(1, total_pages + 1):
        sl = rev[(p - 1) * PER_PAGE : p * PER_PAGE]
        newest_ranges.append((p, sl[0].label, sl[-1].label, len(sl)))
        (newest_dir / _page_filename(p)).write_text(
            _render_page_md("newest", p, total_pages, sl, latest),
            encoding="utf-8",
            newline="\n",
        )

    # 3. Interactive viewer data (works over file:// and http(s)://)
    payload = {
        "per_page": PER_PAGE,
        "total": total,
        "latest_id": latest.id,
        "latest_label": latest.label,
        "entries": [
            {"id": e.id, "label": e.label, "title": e.title, "body": e.body}
            for e in entries
        ],
    }
    js_text = (
        "// Auto-generated by tools/build_changes.py — do not edit by hand.\n"
        "window.HYDRAGEN_CHANGES = " + json.dumps(payload, ensure_ascii=False) + ";\n"
    )
    (changes_dir / "entries.js").write_text(js_text, encoding="utf-8", newline="\n")

    # 4. Clean landing page: docs/CHANGES.md
    latest_five = list(reversed(entries[-5:]))
    md: list[str] = [
        "# HydraGen Change Log",
        "",
        "Chronological engineering record of every measurement, decision, gate, and release in the clean-sheet `hydragen_v2` rewrite.",
        "",
        f"> **Latest change:** **[{latest.label} — Jump to latest change](changes/newest/page-01.md#{latest.id})**  ",
        f"> **Ordering & views:** [Newest first (Page 1)](changes/newest/page-01.md) · "
        f"[Oldest first (Page 1)](changes/chronological/page-01.md) · "
        f"[Interactive viewer (dynamic sort & search)](changes/index.html)  ",
        f"> **Totals:** {total} clean-sheet entries (`{earliest.label}` → `{latest.label}`), paginated at **{PER_PAGE} per page** ({total_pages} pages).",
        "",
        "*(GitHub renders Markdown statically without JavaScript, so use the one-click **Newest first / Oldest first** links above in GitHub, or open [`docs/changes/index.html`](changes/index.html) in a browser for live dynamic sort toggling and instant search.)*",
        "",
        "---",
        "",
        "## Latest 5 Changes",
        "",
        "| Section | Summary | Newest View | Chronological View |",
        "|---|---|---|---|",
    ]
    for e in latest_five:
        c_idx = next(i for i, x in enumerate(entries) if x.id == e.id)
        c_page = (c_idx // PER_PAGE) + 1
        md.append(
            f"| `{e.label}` | {_short_summary(e)} | "
            f"[Open](changes/newest/page-01.md#{e.id}) | "
            f"[Page {c_page}](changes/chronological/{_page_filename(c_page)}#{e.id}) |"
        )

    md += [
        "",
        "---",
        "",
        f"## Paginated Index ({PER_PAGE} Entries per Page)",
        "",
        "| Page | Newest-First View | Oldest-First (Chronological) View |",
        "|---:|---|---|",
    ]
    for p in range(1, total_pages + 1):
        _, n_a, n_b, n_cnt = newest_ranges[p - 1]
        _, c_a, c_b, c_cnt = chrono_ranges[p - 1]
        md.append(
            f"| {p} | "
            f"[Page {p} (`{n_a}` → `{n_b}`, {n_cnt})](changes/newest/{_page_filename(p)}) | "
            f"[Page {p} (`{c_a}` → `{c_b}`, {c_cnt})](changes/chronological/{_page_filename(p)}) |"
        )

    md += [
        "",
        "---",
        "",
        "## Pre-Rewrite Archive",
        "",
        "- **[docs/archive/CHANGES-pre-rewrite.md](archive/CHANGES-pre-rewrite.md)** — Archived `v0.0.2` Strata-fork sections (`§163`–`§179`, Nov 2026) preserved verbatim prior to the clean-sheet `hydragen_v2` rewrite.",
        "",
        "## Adding a New Entry",
        "",
        "Append a new entry and automatically regenerate both paginated Markdown views, `entries.js`, and this index:",
        "",
        "```bash",
        'python tools/build_changes.py --append "§585 [TITLE]: summary... Counter 434."',
        "# Or edit the latest docs/changes/chronological/page-NN.md and run:",
        "python tools/build_changes.py",
        "```",
        "",
    ]
    (docs_dir / "CHANGES.md").write_text("\n".join(md), encoding="utf-8", newline="\n")


def migrate_from_monolith(docs_dir: Path, main_changes_path: Path | None) -> tuple[int, int]:
    """One-time migration: archive pre-rewrite sections (L15..L412) and paginate rewrite sections."""
    src_path = docs_dir / "CHANGES.md"
    lines = src_path.read_text(encoding="utf-8").splitlines()

    # Locate boundary: first clean-sheet rewrite heading ("## §331m")
    split_idx = next((i for i, l in enumerate(lines) if l.startswith("## §331m")), None)
    if split_idx is None:
        raise RuntimeError("Could not find clean-sheet rewrite boundary '## §331m' in docs/CHANGES.md")

    # Archive pre-rewrite sections verbatim (lines before split_idx, starting at first "## ")
    first_pre = next((i for i, l in enumerate(lines[:split_idx]) if l.startswith("## ")), 0)
    pre_body = "\n".join(lines[first_pre:split_idx]).strip()
    archive_dir = docs_dir / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_md = "\n".join([
        "# HydraGen Change Log — Pre-Rewrite Archive (`v0.0.2` Era, `§163`–`§179`)",
        "",
        "> Archived verbatim from `docs/CHANGES.md` prior to the clean-sheet `hydragen_v2` rewrite (Nov 2026).  ",
        "> Return to the current paginated change log: **[docs/CHANGES.md](../CHANGES.md)**.",
        "",
        "---",
        "",
        pre_body,
        "",
    ])
    (archive_dir / "CHANGES-pre-rewrite.md").write_text(archive_md, encoding="utf-8", newline="\n")
    pre_count = sum(1 for l in lines[first_pre:split_idx] if l.startswith("## "))

    # Parse clean-sheet rewrite entries from dev/campaign-ledger
    blocks = split_raw_rewrite_lines(lines[split_idx:])

    # Optionally fold in §334-B3 entries present on main but missing on dev/campaign-ledger
    if main_changes_path and main_changes_path.is_file():
        main_lines = main_changes_path.read_text(encoding="utf-8").splitlines()
        b3_start = next((i for i, l in enumerate(main_lines) if l.startswith("## §334-B3")), None)
        if b3_start is not None:
            b3_blocks = split_raw_rewrite_lines(main_lines[b3_start:])
            # Insert right after §334-B1b/B1c (before ## 337.)
            ins_at = next(
                (idx for idx, blk in enumerate(blocks) if blk and blk[0].startswith("## 337.")),
                len(blocks),
            )
            blocks = blocks[:ins_at] + b3_blocks + blocks[ins_at:]

    seen_ids: set[str] = set()
    entries = [parse_raw_entry_block(blk, i + 1, seen_ids) for i, blk in enumerate(blocks)]
    write_all_views(docs_dir, entries)
    return pre_count, len(entries)


def check_views(docs_dir: Path) -> None:
    changes_dir = docs_dir / "changes"
    chrono_dir = changes_dir / "chronological"
    newest_dir = changes_dir / "newest"
    entries = load_entries_from_chronological(chrono_dir)
    assert entries, "No entries loaded from chronological pages"
    ids = [e.id for e in entries]
    assert len(ids) == len(set(ids)), "Duplicate entry IDs detected"

    # Check page size limit <= 25 on both views
    for name, d in (("chronological", chrono_dir), ("newest", newest_dir)):
        pages = sorted(d.glob("page-*.md"))
        assert pages, f"No pages in {name}"
        count_total = 0
        for pf in pages:
            text = pf.read_text(encoding="utf-8")
            n = len(re.findall(r"^<!--\s*entry:start\s+", text, re.M))
            assert 1 <= n <= PER_PAGE, f"{pf} has {n} entries (limit {PER_PAGE})"
            count_total += n
            # Verify all local relative .md/.html links exist
            for target in re.findall(r"\]\(([^)#]+\.(?:md|html))(?:#[^)]+)?\)", text):
                if target.startswith(("http://", "https://")):
                    continue
                resolved = (pf.parent / target).resolve()
                assert resolved.is_file(), f"Broken link {target} in {pf}"
        assert count_total == len(entries), f"{name} count {count_total} != {len(entries)}"

    # Check landing CHANGES.md links & archive
    index_text = (docs_dir / "CHANGES.md").read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)#]+\.(?:md|html))(?:#[^)]+)?\)", index_text):
        if target.startswith(("http://", "https://")):
            continue
        resolved = (docs_dir / target).resolve()
        assert resolved.is_file(), f"Broken link {target} in docs/CHANGES.md"

    # Check entries.js JSON payload matches entry count
    js_raw = (changes_dir / "entries.js").read_text(encoding="utf-8")
    m = re.search(r"window\.HYDRAGEN_CHANGES\s*=\s*(\{.*\});\s*$", js_raw, re.S)
    assert m, "Invalid entries.js wrapper"
    data = json.loads(m.group(1))
    assert data["total"] == len(entries) and len(data["entries"]) == len(entries)
    assert data["per_page"] == PER_PAGE
    assert (changes_dir / "index.html").is_file()
    assert (docs_dir / "archive" / "CHANGES-pre-rewrite.md").is_file()
    print(f"CHECK_OK: {len(entries)} entries, {math.ceil(len(entries)/PER_PAGE)} pages x2 views, all links & entries.js valid")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build paginated HydraGen changelog views")
    ap.add_argument("--docs-dir", default=str(Path(__file__).resolve().parents[1] / "docs"))
    ap.add_argument("--migrate", action="store_true", help="One-time migration from monolithic docs/CHANGES.md")
    ap.add_argument("--fold-main", default="", help="Optional path to main's CHANGES.md to fold §334-B3 during migration")
    ap.add_argument("--append", default="", help="Append a new entry string and rebuild views")
    ap.add_argument("--append-file", default="", help="Append a new entry from a UTF-8 text file and rebuild views")
    ap.add_argument("--check", action="store_true", help="Verify generated views, pagination limits, and links")
    args = ap.parse_args()

    docs_dir = Path(args.docs_dir).resolve()
    if args.migrate:
        main_p = Path(args.fold_main).resolve() if args.fold_main else None
        pre_n, cur_n = migrate_from_monolith(docs_dir, main_p)
        print(f"MIGRATED_OK: archived {pre_n} pre-rewrite sections; paginated {cur_n} clean-sheet entries ({math.ceil(cur_n/PER_PAGE)} pages)")
        check_views(docs_dir)
        return 0

    if args.check:
        check_views(docs_dir)
        return 0

    entries = load_entries_from_chronological(docs_dir / "changes" / "chronological")
    if args.append or args.append_file:
        raw = args.append if args.append else Path(args.append_file).read_text(encoding="utf-8")
        seen = {e.id for e in entries}
        new_entry = parse_raw_entry_block(raw.splitlines(), len(entries) + 1, seen)
        entries.append(new_entry)
        print(f"APPENDED: {new_entry.label} ({new_entry.id})")

    write_all_views(docs_dir, entries)
    check_views(docs_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
