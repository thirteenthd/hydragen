"""v0.2.2 U1-U3 Monitor UI & /metrics scraper unit tests (100% offline, no GPU required).

    python -m unittest serve.test_hydragen_monitor_v022 -v
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    ConvCacheLog,
    MockEngine,
    ParkDiskLog,
    Service,
    V2CensusLog,
    conversation_cache_view,
    park_disk_config,
    serve,
)

BOOT_LOG_DISK_ON = (
    "hydragen serve: HydraGen engine=0.2.2 posture batch_auto=1 pingpong=1 state_io=1 basinkv=1 "
    "host_experts=arena coalesce_prefill=4 draft_mode=none spec_pilot=0\n"
    "hydragen serve state_io arm: on=1 host_mib=2048 disk=1 park_min_tokens=1024\n"
    "hydragen serve basinkv arm: on=1 host_mib=2048 hot_tok=16384 spill_after=24576 host_slots=2496 slot_mib=0.820\n"
    "hydragen serve: 351 M5-A2 ping-pong ON - min_t 4, lane cap 16, "
    "hook_b borrows pool/rope/ple/res_svc/streams, hookb_vram_mib 20.0\n"
    "prefix cache: on (16 conversations, 3 boundaries each, 65536 pinned KV tokens; a cached turn starts at "
    "a sealed page boundary with the pages and the stream state adopted)\n"
)

BOOT_LOG_DISK_OFF = BOOT_LOG_DISK_ON.replace(
    "state_io arm: on=1 host_mib=2048 disk=1",
    "state_io arm: on=1 host_mib=2048 disk=0",
)


class ParkDiskAndConvCacheBootTests(unittest.TestCase):
    """U1 + U2 + U3: resident boot-only hydragen-serve.log populates park_disk, conversation_cache, and census."""

    def test_boot_only_log_with_park_dir_and_budget(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            park_dir = root / "park-disk"
            (park_dir / "ckpt").mkdir(parents=True)
            (park_dir / "pages" / "a3").mkdir(parents=True)
            (park_dir / "pages" / "ff").mkdir(parents=True)
            (park_dir / "ckpt" / "a.bin").write_bytes(b"x" * 1024)
            (park_dir / "ckpt" / "b.bin").write_bytes(b"y" * 2048)
            (park_dir / "ckpt" / "ignore.tmp").write_bytes(b"z" * 9999)
            # Real StateIOService::page_file_path writes 2-hex sharded pages/<hh>/<hash>_L<layer>.bin
            (park_dir / "pages" / "a3" / "a300000000000001_L0.bin").write_bytes(b"p" * 4096)
            (park_dir / "pages" / "ff" / "ff00000000000002_L1.bin").write_bytes(b"q" * 8192)
            (park_dir / "pages" / "ff" / "skip.tmp").write_bytes(b"t" * 777)
            # Flat fixture files directly in pages/ are also counted
            (park_dir / "pages" / "p3.bin").write_bytes(b"r" * 4096)

            log = root / "hydragen-serve.log"
            log.write_text(BOOT_LOG_DISK_ON, encoding="utf-8")

            tok = ByteTokenizer()
            engine = MockEngine(tok, "Hello.", max_context=131072)
            engine.log_path = str(log)
            engine.log_start = 0
            engine.spawn = (
                "hydragen_serve",
                ["--park", str(park_dir), "--park-budget", "17179869184"],
                str(root),
                str(log),
                {},
                False,
                None,
            )
            engine.info = {
                "engine": "0.2.2",
                "batch_auto": 1,
                "pingpong": 1,
                "state_io": 1,
                "basinkv": 1,
                "host_experts": "arena",
                "coalesce_prefill": 4,
                "draft_mode": "none",
                "spec_pilot": 0,
            }

            svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
            svc.pd_log.SCAN_TTL_S = 0.0
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                    m = json.loads(r.read())
                pd = m["park_disk"]
                self.assertTrue(pd["enabled"])
                self.assertTrue(pd["v2"])
                self.assertTrue(pd["hydragen"])
                self.assertEqual(pd["dir"], str(park_dir))
                self.assertEqual(pd["budget_mib"], 16384)
                self.assertEqual(pd["entries"], 2)
                self.assertEqual(pd["ckpt_bytes"], 1024 + 2048)
                self.assertEqual(pd["chunks"], 3)
                self.assertEqual(pd["chunk_bytes"], 16384)
                self.assertEqual(pd["bytes"], 1024 + 2048 + 16384)

                # Adding a new sharded page blob shows up on next scan (TTL expired)
                (park_dir / "pages" / "00").mkdir(parents=True)
                (park_dir / "pages" / "00" / "0000000000000004_L2.bin").write_bytes(b"s" * 2048)
                with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                    pd2 = json.loads(r.read())["park_disk"]
                self.assertEqual(pd2["chunks"], 4)
                self.assertEqual(pd2["chunk_bytes"], 18432)
                self.assertEqual(pd2["bytes"], 3072 + 18432)

                # U2: conversation_cache active at boot from prefix cache + state_io arm
                cc = m["conversation_cache"]
                self.assertTrue(cc["enabled"])
                self.assertTrue(cc["hydragen"])
                self.assertEqual(cc["slots"], 16)
                self.assertEqual(cc["budget_mib"], 2048)
                self.assertEqual(cc["pinned_kv_tokens"], 65536)

                # U3: boot-time census seeds basinkv and pingpong immediately
                census = m["hydragen"]["census"]
                self.assertIn("basinkv", census)
                self.assertEqual(census["basinkv"]["on"], 1)
                self.assertIn("pingpong", census)
                self.assertEqual(census["pingpong"]["on"], 1)
                self.assertEqual(census["pingpong"]["min_t"], 4)
                self.assertEqual(census["pingpong"]["windows"], 0)
                self.assertEqual(census["pingpong"]["capture_serial"], 0)
                self.assertAlmostEqual(census["pingpong"]["hookb_vram_mib"], 20.0)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_state_io_disk_off_keeps_park_disk_disabled_and_conv_cache_enabled(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "hydragen-serve.log"
            log.write_text(BOOT_LOG_DISK_OFF, encoding="utf-8")

            pd = ParkDiskLog().poll(str(log), 0, park_dir=td, park_budget_mib=16384)
            self.assertFalse(pd["enabled"])
            self.assertTrue(pd["hydragen"])
            self.assertIsNone(pd["dir"])

            parked = ConvCacheLog().poll(str(log), 0)
            cc = conversation_cache_view({"engine": "0.2.2", "state_io": 1}, [], {}, parked)
            self.assertTrue(cc["enabled"])
            self.assertTrue(cc["hydragen"])
            self.assertEqual(cc["slots"], 16)
            self.assertEqual(cc["budget_mib"], 2048)

    def test_v2state_disk_zero_does_not_mark_park_disk_enabled(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "hydragen-serve.log"
            log.write_text(
                "hydragen serve state_io: on=1 host_mib=2048 disk=0 ck_async_saves=4 spills_host=2 "
                "spills_disk=0 restores_host=1 restores_disk=0 pages_spilled=0 disk_write_mib=0.0 "
                "disk_read_mib=0.0\n",
                encoding="utf-8",
            )
            pd = ParkDiskLog().poll(str(log), 0)
            self.assertFalse(pd["enabled"])
            self.assertTrue(pd["hydragen"])

    def test_v2state_preserves_monotonic_spills_and_scanned_bytes_with_disk_scan(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            park_dir = root / "park-disk"
            (park_dir / "ckpt").mkdir(parents=True)
            (park_dir / "pages").mkdir(parents=True)
            (park_dir / "ckpt" / "c1.bin").write_bytes(b"a" * 4096)
            (park_dir / "pages" / "p1.bin").write_bytes(b"b" * 8192)
            log = root / "hydragen-serve.log"
            log.write_text(
                BOOT_LOG_DISK_ON
                + "hydragen serve state_io: on=1 host_mib=2048 disk=1 ck_async_saves=3 spills_host=2 "
                "spills_disk=5 restores_host=1 restores_disk=2 pages_spilled=10 disk_write_mib=12.0 "
                "disk_read_mib=4.0\n",
                encoding="utf-8",
            )
            pd_log = ParkDiskLog()
            pd = pd_log.poll(str(log), 0, park_dir=str(park_dir), park_budget_mib=16384)
            self.assertTrue(pd["enabled"])
            self.assertEqual((pd["spills"], pd["restores"]), (5, 2))
            self.assertEqual((pd["entries"], pd["chunks"]), (1, 1))
            # v0.3.5 Lane 5 (A2): the bar shows what the park directory really holds (12 KiB scanned), and the
            # engine's cumulative disk_write_mib (12 MiB) reports itself as written_bytes instead of inflating it.
            self.assertEqual(pd["bytes"], 4096 + 8192)
            self.assertEqual(pd["written_bytes"], 12 * (1 << 20))

    def test_park_disk_config_cli_and_env_fallback(self):
        class Stub:
            pass

        e = Stub()
        e.spawn = ("hydragen_serve", ["--park=/tmp/p1", "--park-budget=0"], ".", None, {}, False, None)
        self.assertEqual(park_disk_config(e), ("/tmp/p1", None))

        e.spawn = ("hydragen_serve", ["--park-budget", "17179869184"], ".", None, {"HG_PARK_DISK": "/tmp/env-park"}, False, None)
        self.assertEqual(park_disk_config(e), ("/tmp/env-park", 16384))

    def test_prefix_cache_off_and_state_io_off_branches(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "hydragen-serve.log"
            log.write_text(
                "hydragen serve state_io arm: on=0 host_mib=0 disk=0 park_min_tokens=1024\n"
                "prefix cache: on (16 conversations, 3 boundaries each, 65536 pinned KV tokens)\n",
                encoding="utf-8",
            )
            parked = ConvCacheLog().poll(str(log), 0)
            cc = conversation_cache_view({"engine": "0.2.2"}, [], {}, parked)
            self.assertTrue(cc["enabled"])
            self.assertTrue(cc["hydragen"])
            self.assertEqual(cc["slots"], 16)
            self.assertGreater(cc["budget_mib"], 0)

            log2 = Path(td) / "hydragen-serve-off.log"
            log2.write_text("prefix cache: off (16 conversations, 3 boundaries each, 65536 pinned KV tokens)\n", encoding="utf-8")
            parked2 = ConvCacheLog().poll(str(log2), 0)
            cc2 = conversation_cache_view({"engine": "0.2.2"}, [], {}, parked2)
            self.assertFalse(cc2["enabled"])
            self.assertTrue(cc2["hydragen"])

    def test_pingpong_census_supersedes_boot_seed(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "hydragen-serve.log"
            log.write_text(BOOT_LOG_DISK_ON, encoding="utf-8")
            c = V2CensusLog()
            st1 = c.poll(str(log), 0)
            self.assertEqual(st1["pingpong"]["windows"], 0)
            with open(log, "a", encoding="utf-8") as f:
                f.write("hydragen serve pingpong: on=1 min_t=4 windows=14 capture_serial=3 hookb_vram_mib=20.0\n")
            st2 = c.poll(str(log), 0)
            self.assertEqual(st2["pingpong"]["windows"], 14)
            self.assertEqual(st2["pingpong"]["capture_serial"], 3)


class MonitorWebAssetsV022Tests(unittest.TestCase):
    """U1 + U2 + U3: HTML card headers, HydraGen vs legacy Strata copy, and boot-time 0 counter defaults."""

    def test_hydragen_cards_use_req_head_not_undefined_st_card_head(self):
        html = (Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("st-card__head", html)
        for card_id in (
            "hg-basinkv-card",
            "hg-pingpong-card",
            "hg-coalesce-card",
            "hg-host_experts-card",
            "hg-admit-card",
        ):
            m = re.search(rf'<section class="st-card cc-card" id="{card_id}"[^>]*>\s*<div class="req-head">', html)
            self.assertIsNotNone(m, f"{card_id} must use st-card cc-card and req-head")

    def test_app_js_zero_defaults_and_hydragen_copy(self):
        js = (Path(__file__).parent / "web" / "app.js").read_text(encoding="utf-8")
        # U3: boot-time numeric counter defaults
        for expr in (
            "c.streams_spilled ?? 0",
            "c.pages_spilled ?? 0",
            "c.peak_vram_kv_mib ?? 0",
            "c.peak_host_kv_mib ?? 0",
            "c.windows ?? 0",
            "c.capture_serial ?? 0",
            "c.bco_cmds ?? 0",
            "c.refused_sla ?? 0",
        ):
            self.assertIn(expr, js)
        # U1 & U2: HydraGen copy references docs/TUNING.md, --park, --no-prefix-cache; legacy Strata preserved
        self.assertIn("docs/TUNING.md", js)
        self.assertIn('"--park"', js)
        self.assertIn("--no-prefix-cache", js)
        self.assertIn("STRATA_PARK_DISK", js)
        self.assertIn("--conversation-cache-mib", js)

    def test_app_js_node_syntax_and_dom_render(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        app_js = Path(__file__).parent / "web" / "app.js"
        chk = subprocess.run([node, "--check", str(app_js)], capture_output=True, text=True, timeout=15)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        driver = r"""
const fs = require('fs');
const vm = require('vm');
const src = fs.readFileSync(process.argv[1], 'utf8');
const els = {};
const makeEl = () => ({
  hidden: false, textContent: '', innerHTML: '', style: {}, dataset: {},
  classList: { add() {}, remove() {}, toggle() {} },
  setAttribute() {}, appendChild() {}, append() {}, replaceChildren() {},
  querySelector: () => makeEl(), querySelectorAll: () => [],
});
const $ = (id) => (els[id] || (els[id] = makeEl()));
const factsLog = {};
const facts = (el, rows) => {
  const id = Object.keys(els).find((k) => els[k] === el) || 'unknown';
  factsLog[id] = rows.filter(([, v]) => v != null);
};
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? '–' : Number(n).toLocaleString('en-US', {maximumFractionDigits: d, minimumFractionDigits: d}));
const gb = (b, d = 1) => (b == null ? '–' : fmt(b / 1073741824, d));
const extractFn = (name) => {
  const re = new RegExp(`function ${name}\\([^)]*\\)\\s*\\{`);
  const m = re.exec(src);
  if (!m) throw new Error('missing ' + name);
  let i = m.index + m[0].length, depth = 1;
  while (i < src.length && depth > 0) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}') depth--;
    i++;
  }
  return src.slice(m.index, i);
};
const sandbox = { $, facts, fmt, gb, Date, Math, Number, Object, Array, String };
vm.createContext(sandbox);
for (const fn of ['since', 'fmtStorage', 'renderConvCache', 'renderParkDisk', 'renderHydraGen']) {
  vm.runInContext(extractFn(fn), sandbox);
}
// 1. HydraGen boot-only BasinKV + Ping-Pong
sandbox.renderHydraGen({
  posture: { basinkv: 1, pingpong: 1 },
  census: {
    basinkv: { on: 1, host_mib: 2048, hot_tok: 16384, spill_after: 24576 },
    pingpong: { on: 1, min_t: 4, windows: 0, capture_serial: 0, hookb_vram_mib: 20.0 },
  },
  http_refusals: {},
});
const bkvRows = Object.fromEntries(factsLog['hg-basinkv-facts']);
const ppRows = Object.fromEntries(factsLog['hg-pingpong-facts']);
if (bkvRows.Spilled !== '0 streams · 0 pages') throw new Error('bad bkv Spilled: ' + bkvRows.Spilled);
if (bkvRows.Peaks !== '0 MiB VRAM KV · 0 MiB host KV') throw new Error('bad bkv Peaks: ' + bkvRows.Peaks);
if (ppRows.Windows !== '0 (0 captured serially)') throw new Error('bad pp Windows: ' + ppRows.Windows);

// 2. HydraGen conv cache ON vs OFF vs legacy Strata OFF
sandbox.renderConvCache({
  enabled: true, hydragen: true, slots: 16, parked: 0, bytes: 0, budget_mib: 2048,
  pinned_kv_tokens: 65536, parks: 0, restores: 0, evictions: 0,
  requests: 2, requests_reused: 1, reused_tokens: 704, prompt_tokens: 1453, last_reused: 704, last_prompt: 752,
});
if (els['cc-bars'].hidden !== false) throw new Error('cc-bars should be visible');
if (els['cc-slots-text'].textContent !== '0 / 16') throw new Error('bad cc-slots: ' + els['cc-slots-text'].textContent);
if (!els['cc-note'].textContent.includes('docs/TUNING.md')) throw new Error('bad hg cc-note: ' + els['cc-note'].textContent);

sandbox.renderConvCache({ enabled: false, hydragen: true, requests: 0 });
if (!els['cc-note'].textContent.includes('--no-prefix-cache')) throw new Error('bad hg off cc-note');

sandbox.renderConvCache({ enabled: false, hydragen: false, requests: 0 });
if (!els['cc-note'].textContent.includes('--conversation-cache-mib')) throw new Error('legacy cc-note broken');

// 3. HydraGen park_disk ON vs OFF vs legacy Strata OFF
sandbox.renderParkDisk({
  enabled: true, hydragen: true, v2: true, entries: 2, chunks: 3, chunk_bytes: 16384,
  bytes: 19456, budget_mib: 16384, spills: 0, drops: 0, restores: 0, skips: 0, refuses: 0, fails: 0, saved_mib: 0,
});
if (els['pd-bars'].hidden !== false) throw new Error('pd-bars should be visible');
if (els['pd-sum'].textContent !== '2 conversation images on disk') throw new Error('bad pd-sum: ' + els['pd-sum'].textContent);
if (!els['pd-note'].textContent.includes('--park')) throw new Error('bad hg pd-note');

sandbox.renderParkDisk({ enabled: false, hydragen: true, skips: 0, refuses: 0, fails: 0 });
if (!els['pd-note'].textContent.includes('"--park"') || !els['pd-note'].textContent.includes('docs/TUNING.md')) {
  throw new Error('bad hg off pd-note: ' + els['pd-note'].textContent);
}
sandbox.renderParkDisk({ enabled: false, hydragen: false, skips: 0, refuses: 0, fails: 0 });
if (!els['pd-note'].textContent.includes('STRATA_PARK_DISK')) throw new Error('legacy pd-note broken');
console.log('NODE_RENDER_OK');
"""
        res = subprocess.run([node, "-e", driver, str(app_js)], capture_output=True, text=True, timeout=15)
        self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
        self.assertIn("NODE_RENDER_OK", res.stdout)

    def test_app_js_u7_u8_experts_fallback_and_hydragen_speculation(self):
        """U7 + U8 (v0.3.3): the Experts in VRAM cells fall back to the configured cache size when a boot
        reports 0 slots (no --expert-profile), keeping the old wording when there is no cache at all; the
        Speculation row renders the HydraGen drafter (draft_mode/drafting_note/spec_pilot) with the live
        draft counters, the legacy Strata fields staying the fallback.  The two Monitor cells are inline in
        renderMonitor, so they are pinned as source; the About rows run in node against the real app.js."""
        js = (Path(__file__).parent / "web" / "app.js").read_text(encoding="utf-8")
        # U7: the VRAM card and the Experts in VRAM row fall back to the configured size only when a cache exists
        self.assertIn(": cacheBytes > 0 ? `${gb(cacheBytes)} GB`", js)
        self.assertIn(": (eng.expert_cache_mib || 0) > 0 ? `${gb((eng.expert_cache_mib || 0) * 1048576)} GB` : null],", js)
        # U8: the HydraGen arm and the live counters ride the same display; the legacy fields stay the fallback
        self.assertIn("speculationText(eng, totals)", js)
        self.assertIn("eng.draft_mode != null", js)
        self.assertIn("totals.drafts_offered", js)
        self.assertIn("totals.drafts_accepted", js)

        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        app_js = Path(__file__).parent / "web" / "app.js"
        chk = subprocess.run([node, "--check", str(app_js)], capture_output=True, text=True, timeout=15)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        driver = r"""
const fs = require('fs');
const vm = require('vm');
const src = fs.readFileSync(process.argv[1], 'utf8');
const els = {};
const makeEl = () => ({
  hidden: false, textContent: '', innerHTML: '', style: {}, dataset: {},
  classList: { add() {}, remove() {}, toggle() {} },
  setAttribute() {}, appendChild() {}, append() {}, replaceChildren() {},
  querySelector: () => makeEl(), querySelectorAll: () => [],
});
const $ = (id) => (els[id] || (els[id] = makeEl()));
const factsLog = {};
const facts = (el, rows) => {
  const id = Object.keys(els).find((k) => els[k] === el) || 'unknown';
  factsLog[id] = rows.filter(([, v]) => v != null);
};
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? '–' : Number(n).toLocaleString('en-US', {maximumFractionDigits: d, minimumFractionDigits: d}));
const gb = (b, d = 1) => (b == null ? '–' : fmt(b / 1073741824, d));
const extractFn = (name) => {
  const re = new RegExp(`function ${name}\\([^)]*\\)\\s*\\{`);
  const m = re.exec(src);
  if (!m) throw new Error('missing ' + name);
  let i = m.index + m[0].length, depth = 1;
  while (i < src.length && depth > 0) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}') depth--;
    i++;
  }
  return src.slice(m.index, i);
};
const sandbox = { $, facts, fmt, gb, Date, Math, Number, Object, Array, String, location: {origin: 'http://127.0.0.1'} };
vm.createContext(sandbox);
for (const fn of ['projectionText', 'speculationText', 'renderAbout']) {
  vm.runInContext(extractFn(fn), sandbox);
}

// 1. HydraGen boot without --expert-profile (U7): 0 slots reported, cache configured and resident.
//    A running hybrid drafter with live counters (U8).
sandbox.renderAbout(
  {draft_mode: 'hybrid', drafting_note: 'Drafting: Hybrid', spec_pilot: 0,
   expert_cache_mib: 6144, expert_slots: 0, model: 'q4', kv: 'q4_0'},
  {}, {},
  {drafts_accepted: 45, drafts_offered: 68},
);
const rows = Object.fromEntries(factsLog['facts-engine']);
if (rows['Experts in VRAM'] !== '6.0 GB') throw new Error('U7 experts fallback: ' + rows['Experts in VRAM']);
if (rows['Speculation'] !== 'Drafting: Hybrid · SpecPilot off · 45 / 68 drafts accepted/offered') {
  throw new Error('U8 speculation: ' + rows['Speculation']);
}

// 2. The same server once the engine reports its live slots: the count comes back, the size beside it.
//    Counters that never moved stay quiet (no bare "0 / 0").
sandbox.renderAbout(
  {draft_mode: 'ngram', drafting_note: 'Drafting: ngram', spec_pilot: 0,
   expert_cache_mib: 6144, expert_slots: 4105},
  {}, {}, {drafts_accepted: 0, drafts_offered: 0},
);
const rows2 = Object.fromEntries(factsLog['facts-engine']);
if (rows2['Experts in VRAM'] !== '4,105 (6.0 GB)') throw new Error('slots row: ' + rows2['Experts in VRAM']);
if (rows2['Speculation'] !== 'Drafting: ngram · SpecPilot off') throw new Error('quiet counters: ' + rows2['Speculation']);

// 3. Legacy Strata server: the MTP fields stay the fallback, no HydraGen keys present.
sandbox.renderAbout({spec: 6, mtp_max: 8, lookup: 1, expert_slots: 100, expert_cache_mib: 1024}, {}, {},
                    {drafts_accepted: 12, drafts_offered: 20});
const rows3 = Object.fromEntries(factsLog['facts-engine']);
if (rows3['Speculation'] !== 'MTP drafts up to 7 tokens, prompt lookup on · 12 / 20 drafts accepted/offered') {
  throw new Error('legacy speculation: ' + rows3['Speculation']);
}
if (rows3['Experts in VRAM'] !== '100 (1.0 GB)') throw new Error('legacy experts: ' + rows3['Experts in VRAM']);

// 4. No cache at all and no drafter: both rows stay hidden, exactly as before (the old wording is kept).
sandbox.renderAbout({}, {}, {}, {drafts_accepted: 0, drafts_offered: 0});
const rows4 = Object.fromEntries(factsLog['facts-engine']);
if ('Experts in VRAM' in rows4) throw new Error('no-cache experts row must stay hidden');
if ('Speculation' in rows4) throw new Error('no-drafter speculation row must stay hidden');

// 5. §v0.3.3 Stage B 4b: an active MTP drafter - the engine names it "mtp" in INFO draft_mode, the
//    shipped server mapping renders drafting_note "Drafting: mtp", and the Speculation cell shows it
//    as-is: no app.js change was needed for the MTP state.
sandbox.renderAbout(
  {draft_mode: 'mtp', drafting_note: 'Drafting: mtp', spec_pilot: 0,
   expert_cache_mib: 6144, expert_slots: 0, model: 'q4', kv: 'q4_0'},
  {}, {},
  {drafts_accepted: 12, drafts_offered: 20},
);
const rows5 = Object.fromEntries(factsLog['facts-engine']);
if (rows5['Speculation'] !== 'Drafting: mtp · SpecPilot off · 12 / 20 drafts accepted/offered') {
  throw new Error('mtp speculation: ' + rows5['Speculation']);
}
console.log('U7U8_DOM_OK');
"""
        res = subprocess.run([node, "-e", driver, str(app_js)], capture_output=True, text=True, timeout=15)
        self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
        self.assertIn("U7U8_DOM_OK", res.stdout)

    def test_u4_concurrency_dynamic_slot_tiles_and_css(self):
        css = (Path(__file__).parent / "web" / "app.css").read_text(encoding="utf-8")
        self.assertIn(".slots-bars-grid[hidden]", css)
        self.assertIn(".slot-tile[hidden]", css)
        self.assertIn("display: none !important;", css)
        self.assertIn(".slots-dashboard-card.is-idle-compact .slots-dashboard__head", css)

        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        app_js = Path(__file__).parent / "web" / "app.js"
        chk = subprocess.run([node, "--check", str(app_js)], capture_output=True, text=True, timeout=15)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        driver = r"""
const fs = require('fs');
const vm = require('vm');
const src = fs.readFileSync(process.argv[1], 'utf8');
const els = {};
const makeClassList = () => {
  const s = new Set();
  return {
    add(c) { s.add(c); },
    remove(c) { s.delete(c); },
    contains(c) { return s.has(c); },
    toggle(c, force) {
      if (force === undefined) { if (s.has(c)) s.delete(c); else s.add(c); return s.has(c); }
      if (force) s.add(c); else s.delete(c);
      return Boolean(force);
    },
  };
};
const makeEl = (id = '') => {
  const el = {
    id, hidden: false, textContent: '', _innerHTML: '', style: {}, dataset: {},
    className: '', children: [], classList: makeClassList(),
    appendChild(child) {
      this.children.push(child);
      if (child.id) els[child.id] = child;
      return child;
    },
    get innerHTML() { return this._innerHTML; },
    set innerHTML(v) {
      this._innerHTML = String(v);
      if (this._innerHTML === '') this.children = [];
      for (const m of this._innerHTML.matchAll(/id="([^"]+)"/g)) {
        if (!els[m[1]]) els[m[1]] = makeEl(m[1]);
      }
    },
  };
  if (id) els[id] = el;
  return el;
};
const $ = (id) => (els[id] || makeEl(id));
const document = { createElement: () => makeEl() };
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? '–' : Number(n).toLocaleString('en-US', {maximumFractionDigits: d, minimumFractionDigits: d}));
const extractFn = (name) => {
  const re = new RegExp(`function ${name}\\([^)]*\\)\\s*\\{`);
  const m = re.exec(src);
  if (!m) throw new Error('missing ' + name);
  let i = m.index + m[0].length, depth = 1;
  while (i < src.length && depth > 0) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}') depth--;
    i++;
  }
  return src.slice(m.index, i);
};
const sandbox = { $, document, fmt, Math, Number, Boolean, Object, Array, String };
vm.createContext(sandbox);
for (const fn of ['calcConcurrencyAndQueue', 'renderConcurrency']) {
  vm.runInContext(extractFn(fn), sandbox);
}

const idleSlots = Array.from({ length: 16 }, () => ({ state: 'idle', held_tokens: 0 }));
const eng = { batch_slots: 16, batch_auto: 1, free_mib: 1410 };

// 1. All 16 slots idle (queued=0)
sandbox.renderConcurrency({ state: 'idle', running: 0, queued: 0, waiting: 0, slots: idleSlots }, eng, {});
const grid = $('slots-bars-grid');
const card = $('slots-dashboard-card');
const qTile = $('slot-queue-tile');
if (grid.hidden !== true) throw new Error('idle: grid must be hidden');
if (!card.classList.contains('is-idle-compact')) throw new Error('idle: card must have is-idle-compact');
for (let i = 0; i < 16; i++) {
  if (grid.children[i].hidden !== true) throw new Error('idle: slot ' + i + ' must be hidden');
}
if (qTile.hidden !== true) throw new Error('idle: queue tile must be hidden');
const badge = $('slots-active-badge').textContent;
if (badge !== '0 active · auto (cap 16) · 1,410 MiB headroom') throw new Error('bad idle badge: ' + badge);

// 2. Non-contiguous active slots: Slot 1 reading, Slot 4 generating, queued=0 (Slot 0 must stay hidden!)
const twoActive = idleSlots.map((s, i) => (
  i === 1 ? { state: 'reading', prompt_total: 1000, prompt_read: 400 } :
  i === 4 ? { state: 'generating', generated: 12, tok_s: 42.5 } : { ...s }
));
sandbox.renderConcurrency({ state: 'generating', running: 2, queued: 0, waiting: 0, slots: twoActive }, eng, {});
if (grid.hidden !== false) throw new Error('active: grid must be visible');
if (card.classList.contains('is-idle-compact')) throw new Error('active: card must not have is-idle-compact');
for (let i = 0; i < 16; i++) {
  const wantHidden = !(i === 1 || i === 4);
  if (grid.children[i].hidden !== wantHidden) {
    throw new Error(`active: slot ${i} hidden=${grid.children[i].hidden}, want ${wantHidden}`);
  }
}
if (qTile.hidden !== true) throw new Error('active (queued=0): queue tile must stay hidden');

// 3. Queue active (queued=3 with active slots)
const allBusy = Array.from({ length: 16 }, () => ({ state: 'generating', generated: 5 }));
sandbox.renderConcurrency({ state: 'generating', running: 16, queued: 3, waiting: 0, slots: allBusy }, eng, {});
if (grid.hidden !== false) throw new Error('queued: grid must be visible');
if (qTile.hidden !== false) throw new Error('queued: queue tile must be visible');
if ($('queue-tile-badge').textContent !== '3 Queued') throw new Error('bad queue badge: ' + $('queue-tile-badge').textContent);

// 4. Return to idle -> collapses cleanly
sandbox.renderConcurrency({ state: 'idle', running: 0, queued: 0, waiting: 0, slots: idleSlots }, eng, {});
if (grid.hidden !== true || !card.classList.contains('is-idle-compact') || qTile.hidden !== true) {
  throw new Error('return-to-idle collapse failed');
}
console.log('U4_CONCURRENCY_OK');
"""
        res = subprocess.run([node, "-e", driver, str(app_js)], capture_output=True, text=True, timeout=15)
        self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
        self.assertIn("U4_CONCURRENCY_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
