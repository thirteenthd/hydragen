"""v0.3.2 U5 + U6 live runtime census & Monitor Conversation Cache bar unit + DOM tests (100% offline).

    python -m unittest serve.test_v032_live_census -v
"""
from __future__ import annotations

import json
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
    Service,
    V2CensusLog,
    conversation_cache_view,
    serve,
)

BOOT_LOG_V032 = (
    "hydragen serve: HydraGen engine=0.3.2 posture batch_auto=1 pingpong=1 state_io=1 basinkv=1 "
    "host_experts=arena coalesce_prefill=4 draft_mode=hybrid spec_pilot=0\n"
    "hydragen serve state_io arm: on=1 host_mib=2048 disk=1 park_min_tokens=1024\n"
    "hydragen serve basinkv arm: on=1 host_mib=2048 hot_tok=16384 spill_after=24576 "
    "host_slots=2496 slot_mib=0.820 mode=adaptive\n"
    "hydragen serve: 351 M5-A2 ping-pong ON - min_t 4, lane cap 16, "
    "hook_b borrows pool/rope/ple/res_svc/streams, hookb_vram_mib 20.0\n"
    "prefix cache: on (16 conversations, 3 boundaries each, 65536 pinned KV tokens; a cached turn starts at "
    "a sealed page boundary with the pages and the stream state adopted)\n"
)

LIVE_CENSUS_ACTIVE = (
    "hydragen serve prefix cache: on hits 5 cells 24576 saves 8 evicts 1 entries 6 "
    "pressure_flushes 0 pinned_kv_tokens 12288 kv_slots_held 2304 touch 1 chunk_save 1 no_reown 1 "
    "touch_owner 1 depth_trim_unlinks 0 depth_trim_drops 1 state_block_bytes_high 89128960 "
    "state_free_blocks 1 state_free_bytes 20971520 state_blocks_freed 0 "
    "conversations 2 ckpt_ram_bytes 134217728 pinned_kv_bytes 167772160\n"
    "hydragen serve state_io: on=1 host_mib=2048 disk=1 ck_async_saves=8 ck_save_ms=1.2 "
    "spills_host=1 spills_disk=0 restores_host=1 restores_disk=0 pages_spilled=240 "
    "pages_restored=120 pages_dedup_host=12 bytes_d2h_mib=180.0 bytes_h2d_mib=90.0 "
    "disk_write_mib=0.0 disk_read_mib=0.0 checksum_fails=0 leaks=0 spilled_direct_host=0 "
    "bytes_direct_host_mib=0.0 restored_host_arena=0 bytes_host_arena_mib=0.0 "
    "host_pages_live=240 host_bytes_live=335544320 ram_manifests_live=1 "
    "ram_manifest_bytes_live=67108864\n"
    "hydragen serve basinkv: on=1 host_mib=2048 hot_tok=16384 spill_after=24576 "
    "streams_spilled=2 pages_spilled=140 bytes_d2h_mib=114.8 peak_vram_kv_mib=310.0 "
    "pre_kv_mib=520.0 pool_kv_mib=410.0 peak_host_kv_mib=114.8 ckpt_refused=0 copy_fails=0 "
    "slots_live=64 leaks=0 hits=30 dup_avoided=30 evictions=0 cached_pages=64\n"
    "hydragen serve host_experts: mode=arena pin_budget_mib=0 pinned_mib=0 complement_pinned=0 "
    "gguf_mode=0 ram_reads=1420 file_reads=0 file_read_mib=0.0 peak_rss_mib=24100 "
    "rss_anon_mib=23800 rss_file_mib=120 vm_lck_mib=2048 pages_released_mib=0\n"
    "hydragen serve coalesce: bco_cmds 4 bco_adopted_full 2 coprefill_dedup_tokens 8192 "
    "coalesce_passes 3 coalesce_segs 7 coalesce_rows 14336\n"
    "hydragen serve admit: refused_sla 1 refused_vram 0 dec_ewma_ms 21.40 refused_bulk 0\n"
    "hydragen serve pingpong: on=1 min_t=4 windows=42 capture_serial=2 rows_a=84 rows_b=84 "
    "hookb_vram_mib=20.0 graph_b_captures=1 graph_b_replays=2016 graph_b_eager=0 "
    "graph_b_repatch_fail=0 graph_b_spin=0 res_refreshes=3\n"
)

LIVE_CENSUS_EVICTED = (
    "hydragen serve prefix cache: on hits 5 cells 24576 saves 8 evicts 4 entries 0 "
    "pressure_flushes 1 pinned_kv_tokens 0 kv_slots_held 0 touch 1 chunk_save 1 no_reown 1 "
    "touch_owner 1 depth_trim_unlinks 0 depth_trim_drops 1 state_block_bytes_high 89128960 "
    "state_free_blocks 2 state_free_bytes 41943040 state_blocks_freed 1 "
    "conversations 0 ckpt_ram_bytes 0 pinned_kv_bytes 0\n"
    "hydragen serve state_io: on=1 host_mib=2048 disk=1 ck_async_saves=8 ck_save_ms=1.2 "
    "spills_host=2 spills_disk=1 restores_host=1 restores_disk=0 pages_spilled=240 "
    "pages_restored=120 pages_dedup_host=12 bytes_d2h_mib=180.0 bytes_h2d_mib=90.0 "
    "disk_write_mib=180.0 disk_read_mib=0.0 checksum_fails=0 leaks=0 spilled_direct_host=0 "
    "bytes_direct_host_mib=0.0 restored_host_arena=0 bytes_host_arena_mib=0.0 "
    "host_pages_live=0 host_bytes_live=0 ram_manifests_live=0 ram_manifest_bytes_live=0\n"
)


class LiveCensusScraperTests(unittest.TestCase):
    """v0.3.2 U6: backwards-compatible legacy parsing + live v0.3.2 occupancy, RAM bytes, and census updates."""

    def test_legacy_v011_to_v031_lines_parse_identically(self):
        with tempfile.TemporaryDirectory() as td:
            for prefix in ("hydragen serve ", "v2 serve "):
                log = Path(td) / f"{prefix.strip().replace(' ', '_')}.log"
                log.write_text(
                    f"{prefix}prefix cache: on hits 7 cells 5120 saves 9 evicts 2 entries 4 "
                    "pressure_flushes 0 pinned_kv_tokens 3000\n"
                    f"{prefix}state_io: on=1 host_mib=2048 disk=1 ck_async_saves=4 spills_host=2 "
                    "spills_disk=1 restores_host=1 restores_disk=1 pages_spilled=7 disk_write_mib=12.0 "
                    "disk_read_mib=6.0\n",
                    encoding="utf-8",
                )
                cc = ConvCacheLog().poll(str(log), 0)
                self.assertEqual(cc["parked"], 4)
                self.assertEqual(cc["entries"], 4)
                self.assertEqual(cc["bytes"], 0)
                self.assertEqual((cc["parks"], cc["restores"], cc["evictions"]), (9, 7, 2))
                self.assertEqual(cc["pinned_kv_tokens"], 3000)
                self.assertEqual(cc["pinned_kv_live_tokens"], 3000)

    def test_live_v032_metrics_populate_and_drop_on_eviction(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log = root / "hydragen-serve.log"
            log.write_text(BOOT_LOG_V032, encoding="utf-8")

            tok = ByteTokenizer()
            engine = MockEngine(tok, "Hello.", max_context=131072)
            engine.log_path = str(log)
            engine.log_start = 0
            engine.info = {
                "engine": "0.3.2",
                "batch_auto": 1,
                "pingpong": 1,
                "state_io": 1,
                "basinkv": 1,
                "host_experts": "arena",
                "coalesce_prefill": 4,
                "draft_mode": "hybrid",
                "spec_pilot": 0,
            }

            svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                # 1. Boot only: 0 parked, 0 bytes, budget 65536, adaptive basinkv seeded
                with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                    m0 = json.loads(r.read())
                cc0 = m0["conversation_cache"]
                self.assertTrue(cc0["enabled"])
                self.assertEqual(cc0["slots"], 16)
                self.assertEqual(cc0["budget_mib"], 2048)
                self.assertEqual(cc0["parked"], 0)
                self.assertEqual(cc0["bytes"], 0)
                self.assertEqual(cc0["active_prefix_convs"], 0)
                self.assertEqual(cc0["active_prefix_ram_bytes"], 0)
                self.assertEqual(cc0["pinned_kv_tokens"], 65536)
                self.assertEqual(cc0["pinned_kv_budget_tokens"], 65536)
                self.assertEqual(cc0["pinned_kv_live_tokens"], 0)

                # 2. Live runtime census arrives: 2 active VRAM prefix convs (128 MiB ckpt RAM) tracked separately;
                #    StateIO RAM tier holds 1 manifest (384 MiB = host_bytes_live + ram_manifest_bytes_live)
                with open(log, "a", encoding="utf-8") as f:
                    f.write(LIVE_CENSUS_ACTIVE)
                with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                    m1 = json.loads(r.read())
                cc1 = m1["conversation_cache"]
                self.assertEqual(cc1["parked"], 1)
                self.assertEqual(cc1["entries"], 6)
                self.assertEqual(cc1["bytes"], 335544320 + 67108864)
                self.assertEqual(cc1["active_prefix_convs"], 2)
                self.assertEqual(cc1["active_prefix_ram_bytes"], 134217728)
                self.assertEqual(cc1["parks"], 8)
                self.assertEqual(cc1["restores"], 5)
                self.assertEqual(cc1["evictions"], 1)
                self.assertEqual(cc1["pinned_kv_tokens"], 65536)
                self.assertEqual(cc1["pinned_kv_budget_tokens"], 65536)
                self.assertEqual(cc1["pinned_kv_live_tokens"], 12288)
                self.assertEqual(cc1["state_io_spills_host"], 1)
                self.assertEqual(cc1["state_io_restores_host"], 1)

                census = m1["hydragen"]["census"]
                self.assertEqual(census["basinkv"]["streams_spilled"], 2)
                self.assertEqual(census["basinkv"]["pages_spilled"], 140)
                self.assertEqual(census["basinkv"]["mode"], "adaptive")
                self.assertAlmostEqual(census["basinkv"]["slot_mib"], 0.820)
                self.assertEqual(census["pingpong"]["windows"], 42)
                self.assertEqual(census["coalesce"]["coalesce_passes"], 3)
                self.assertEqual(census["host_experts"]["ram_reads"], 1420)
                self.assertEqual(census["admit"]["refused_sla"], 1)
                self.assertEqual(census["state_io"]["host_pages_live"], 240)
                self.assertEqual(census["state_io"]["ram_manifests_live"], 1)

                # 3. Eviction drops parked, bytes, and live pinned tokens back to 0
                with open(log, "a", encoding="utf-8") as f:
                    f.write(LIVE_CENSUS_EVICTED)
                with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                    m2 = json.loads(r.read())
                cc2 = m2["conversation_cache"]
                self.assertEqual(cc2["parked"], 0)
                self.assertEqual(cc2["entries"], 0)
                self.assertEqual(cc2["bytes"], 0)
                self.assertEqual(cc2["active_prefix_convs"], 0)
                self.assertEqual(cc2["active_prefix_ram_bytes"], 0)
                self.assertEqual(cc2["pinned_kv_live_tokens"], 0)
                self.assertEqual(cc2["pinned_kv_tokens"], 65536)
                self.assertEqual(cc2["evictions"], 4)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_mtp_active_info_keys_reach_the_metrics_engine_block(self):
        """§v0.3.3 Stage B 4b: with an active MTP drafter the engine's INFO line names it (draft_mode=mtp)
        and carries the residency keys with it; /metrics spreads them into the engine block and the
        hydragen posture block reports the resolved draft_mode.  The shipped server.py mapping turns the
        same draft_mode into drafting=mtp / drafting_note "Drafting: mtp" (graded end-to-end by
        test_v033_stageb_hybrid_mtp's fake-engine arm); no server.py or app.js change was needed."""
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "hydragen-serve.log"
            log.write_text(BOOT_LOG_V032, encoding="utf-8")

            tok = ByteTokenizer()
            engine = MockEngine(tok, "Hello.", max_context=131072)
            engine.log_path = str(log)
            engine.log_start = 0
            engine.info = {
                "engine": "0.3.3",
                "batch_auto": 1,
                "pingpong": 1,
                "state_io": 1,
                "basinkv": 1,
                "host_experts": "arena",
                "coalesce_prefill": 4,
                "draft_mode": "mtp",
                "spec_pilot": 0,
                # The residency keys the engine rides in the same INFO line when MTP is active.
                "mtp_active": 1,
                "mtp_backend": "gguf",
                "mtp_experts": "host",
                "mtp_total_vram_mib": 24576,
                "mtp_free_mib": 8192,
                "mtp_experts_mib": 432,
            }

            svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                    m = json.loads(r.read())
                eng = m["engine"]
                self.assertEqual(eng["draft_mode"], "mtp")
                self.assertEqual(eng["mtp_active"], 1)
                self.assertEqual(eng["mtp_backend"], "gguf")
                self.assertEqual(eng["mtp_experts"], "host")
                self.assertEqual(eng["mtp_total_vram_mib"], 24576)
                self.assertEqual(eng["mtp_free_mib"], 8192)
                self.assertEqual(eng["mtp_experts_mib"], 432)
                self.assertEqual(m["hydragen"]["posture"]["draft_mode"], "mtp")
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_state_io_off_uses_pinned_kv_plus_ckpt_ram_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "sio_off.log"
            log.write_text(
                "hydragen serve state_io arm: on=0 host_mib=0 disk=0 park_min_tokens=1024\n"
                "hydragen serve basinkv arm: on=1 host_mib=2048 hot_tok=16384 spill_after=24576 "
                "host_slots=2496 slot_mib=0.820 mode=adaptive\n"
                "prefix cache: on (16 conversations, 3 boundaries each, 65536 pinned KV tokens)\n"
                "hydragen serve prefix cache: on hits 2 cells 8192 saves 3 evicts 0 entries 3 "
                "pressure_flushes 0 pinned_kv_tokens 8192 kv_slots_held 1536 touch 1 chunk_save 1 no_reown 1 "
                "touch_owner 1 depth_trim_unlinks 0 depth_trim_drops 0 state_block_bytes_high 33554432 "
                "state_free_blocks 0 state_free_bytes 0 state_blocks_freed 0 "
                "conversations 1 ckpt_ram_bytes 33554432 pinned_kv_bytes 110100480\n"
                "hydragen serve state_io: on=0 host_mib=0 disk=0 ck_async_saves=0 ck_save_ms=0.0 "
                "spills_host=0 spills_disk=0 restores_host=0 restores_disk=0 pages_spilled=0 "
                "pages_restored=0 pages_dedup_host=0 bytes_d2h_mib=0.0 bytes_h2d_mib=0.0 "
                "disk_write_mib=0.0 disk_read_mib=0.0 checksum_fails=0 leaks=0 spilled_direct_host=0 "
                "bytes_direct_host_mib=0.0 restored_host_arena=0 bytes_host_arena_mib=0.0 "
                "host_pages_live=0 host_bytes_live=0 ram_manifests_live=0 ram_manifest_bytes_live=0\n",
                encoding="utf-8",
            )
            parked = ConvCacheLog().poll(str(log), 0)
            census = V2CensusLog().poll(str(log), 0)
            cc = conversation_cache_view({"engine": "0.3.2"}, [], {}, parked, census=census)
            self.assertTrue(cc["enabled"])
            self.assertEqual(cc["parked"], 1)
            self.assertEqual(cc["bytes"], 110100480 + 33554432)
            self.assertEqual(cc["budget_mib"], round((65536 / 64.0) * 0.820))

    def test_engine_source_has_v032_live_census_and_version(self):
        engine_dir = Path(__file__).resolve().parents[1]
        serve_cpp = (engine_dir / "src" / "hydragen" / "hydragen_serve.cpp").read_text(encoding="utf-8")
        for token in (
            "emit_runtime_census",
            "HG_LIVE_CENSUS_MS",
            "conversations %lld ckpt_ram_bytes %lld pinned_kv_bytes %lld",
            "host_pages_live=%lld host_bytes_live=%lld ram_manifests_live=%lld",
            "ram_manifest_bytes_live=%lld",
            '#define HYDRAGEN_VERSION "0.4.1"',
        ):
            self.assertIn(token, serve_cpp, token)
        cm = (engine_dir / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('set(HYDRAGEN_VERSION "0.4.1")', cm)
        self.assertIn("project(strata VERSION 0.1.60", cm)

    def test_engine_source_expert_census_reports_the_live_tier_u7(self):
        """U7 (v0.3.3): the boot banner, the INFO line and the geometry line report the live tier's slot count
        (E.mc.expert_slots_live()), which is populated with or without --expert-profile.  expert_tier_filled()
        reads the profile fill, so a Qwen4-35B-A3B boot - which cannot take the shipped profile, read_expert_profile
        refusing the artifact mismatch - reported 0 experts and left the Monitor's "Experts in VRAM" cell blank
        even though the expert cache was configured and resident.  The census/telemetry sites must not regress."""
        engine_dir = Path(__file__).resolve().parents[1]
        serve_cpp = (engine_dir / "src" / "hydragen" / "hydragen_serve.cpp").read_text(encoding="utf-8")
        # the boot banner ("expert cache N slots")
        self.assertIn('std::fprintf(stderr, "expert cache %lld slots\\n", (long long) E.mc.expert_slots_live());',
                      serve_cpp)
        # the INFO line (stdout, the protocol pipe) and the geometry line (stderr) both feed expert_slots=
        self.assertEqual(serve_cpp.count("(long long) E.mc.expert_slots_live(),"), 2)
        self.assertIn("expert_slots=%lld", serve_cpp)   # the INFO key the wrapper parses is unchanged
        self.assertNotIn("E.mc.expert_tier_filled()", serve_cpp)

    def test_dom_render_live_conv_cache_bars_and_eviction(self):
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
for (const fn of ['since', 'fmtStorage', 'renderConvCache', 'renderHydraGen']) {
  vm.runInContext(extractFn(fn), sandbox);
}

// 1. Live populated Conversation Cache (3 / 16 parked, 0.5 / 2.0 GB RAM)
sandbox.renderConvCache({
  enabled: true, hydragen: true, slots: 16, parked: 3, bytes: 536870912, budget_mib: 2048,
  pinned_kv_tokens: 65536, pinned_kv_live_tokens: 12288,
  parks: 8, restores: 5, evictions: 1,
  last_event: 'prefix census', last_tokens: 24576, last_at: Date.now() / 1000,
  requests: 4, requests_reused: 3, reused_tokens: 18432, prompt_tokens: 24576, last_reused: 6144, last_prompt: 6400,
});
if (els['cc-slots-text'].textContent !== '3 / 16') throw new Error('bad slots text: ' + els['cc-slots-text'].textContent);
if (els['cc-slots-bar'].style.width !== '18.75%') throw new Error('bad slots bar: ' + els['cc-slots-bar'].style.width);
if (els['cc-mem-text'].textContent !== '0.5 / 2.0 GB') throw new Error('bad mem text: ' + els['cc-mem-text'].textContent);
if (els['cc-mem-bar'].style.width !== '25%') throw new Error('bad mem bar: ' + els['cc-mem-bar'].style.width);
const ccRows = Object.fromEntries(factsLog['cc-facts']);
if (ccRows['Pinned KV budget'] !== '12,288 / 65,536 tokens') {
  throw new Error('bad Pinned KV budget: ' + ccRows['Pinned KV budget']);
}
if (ccRows['Parked / restored'] !== '8 / 5 · 1 evicted') {
  throw new Error('bad Parked / restored: ' + ccRows['Parked / restored']);
}

// 2. Evicted back to 0 -> bars drop cleanly to 0%
sandbox.renderConvCache({
  enabled: true, hydragen: true, slots: 16, parked: 0, bytes: 0, budget_mib: 2048,
  pinned_kv_tokens: 65536, pinned_kv_live_tokens: 0,
  parks: 8, restores: 5, evictions: 4,
  requests: 4, requests_reused: 3, reused_tokens: 18432, prompt_tokens: 24576,
});
if (els['cc-slots-text'].textContent !== '0 / 16') throw new Error('evicted slots text: ' + els['cc-slots-text'].textContent);
if (els['cc-slots-bar'].style.width !== '0%') throw new Error('evicted slots bar: ' + els['cc-slots-bar'].style.width);
if (els['cc-mem-text'].textContent !== '0.0 / 2.0 GB') throw new Error('evicted mem text: ' + els['cc-mem-text'].textContent);
if (els['cc-mem-bar'].style.width !== '0%') throw new Error('evicted mem bar: ' + els['cc-mem-bar'].style.width);
const ccRows2 = Object.fromEntries(factsLog['cc-facts']);
if (ccRows2['Pinned KV budget'] !== '0 / 65,536 tokens') {
  throw new Error('evicted Pinned KV budget: ' + ccRows2['Pinned KV budget']);
}

// 3. Live M-series cards update from live census
sandbox.renderHydraGen({
  posture: { basinkv: 1, pingpong: 1 },
  census: {
    basinkv: { on: 1, host_mib: 2048, hot_tok: 16384, spill_after: 24576, streams_spilled: 2, pages_spilled: 140, peak_vram_kv_mib: 310, peak_host_kv_mib: 114.8 },
    pingpong: { on: 1, min_t: 4, windows: 42, capture_serial: 2, hookb_vram_mib: 20.0 },
    coalesce: { bco_cmds: 4, bco_adopted_full: 2, coalesce_passes: 3, coalesce_segs: 7, coalesce_rows: 14336, coprefill_dedup_tokens: 8192 },
    host_experts: { mode: 'arena', pin_budget_mib: 0, pinned_mib: 0, rss_anon_mib: 23800, ram_reads: 1420, file_reads: 0, file_read_mib: 0.0 },
    admit: { refused_sla: 1, refused_vram: 0, refused_bulk: 0, dec_ewma_ms: 21.4 },
  },
  http_refusals: { '429': 0, '503': 0 },
});
if (Object.fromEntries(factsLog['hg-basinkv-facts']).Spilled !== '2 streams · 140 pages') throw new Error('bad live bkv');
if (Object.fromEntries(factsLog['hg-pingpong-facts']).Windows !== '42 (2 captured serially)') throw new Error('bad live pp');
if (Object.fromEntries(factsLog['hg-host_experts-facts']).Reads !== '1,420 RAM · 0 file (0.0 MiB)') throw new Error('bad live he');
console.log('V032_DOM_OK');
"""
        res = subprocess.run([node, "-e", driver, str(app_js)], capture_output=True, text=True, timeout=15)
        self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
        self.assertIn("V032_DOM_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
