"""v0.3.6 S3 truthful StateIO / Monitor cache cards, disk drops/sweeps, and 0.3.6 stamp tests (100% offline).

    python -m unittest serve.test_v036_stateio_monitor -v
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
    ParkDiskLog,
    Service,
    conversation_cache_view,
    serve,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

BOOT_LOG_V036 = (
    "hydragen serve: HydraGen engine=0.3.6 posture batch_auto=1 pingpong=1 state_io=1 basinkv=1 "
    "host_experts=arena coalesce_prefill=4 draft_mode=hybrid spec_pilot=0\n"
    "hydragen serve state_io arm: on=1 host_mib=2048 disk=1 park_min_tokens=1024\n"
    "hydragen serve basinkv arm: on=1 host_mib=2048 hot_tok=16384 spill_after=24576 "
    "host_slots=2496 slot_mib=0.820 mode=adaptive\n"
    "prefix cache: on (16 conversations, 3 boundaries each, 65536 pinned KV tokens; a cached turn starts at "
    "a sealed page boundary with the pages and the stream state adopted)\n"
)


class StateIOMonitorV036Tests(unittest.TestCase):
    """v0.3.6 S3.1-S3.3: truthful RAM tier bars, active prefix separation, disk drops/swept, and formatting."""

    def test_conv_cache_separates_active_vram_prefix_from_state_io_ram_tier(self):
        # 15 active VRAM prefix convs (3.09 GiB ckpt_ram_bytes) + 16 StateIO RAM convs (47 manifests,
        # 1.35 GiB host_bytes_live + 0.65 GiB ram_manifest_bytes_live = 2.00 GiB total).
        ckpt_ram_bytes = round(3.09 * GIB)
        host_bytes_live = round(1.35 * GIB)
        ram_manifest_bytes_live = 2 * GIB - host_bytes_live
        self.assertEqual(host_bytes_live + ram_manifest_bytes_live, 2 * GIB)

        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "hydragen-serve.log"
            log.write_text(
                BOOT_LOG_V036
                + "hydragen serve prefix cache: on hits 42 cells 122880 saves 60 evicts 14 entries 45 "
                "pressure_flushes 0 pinned_kv_tokens 49152 kv_slots_held 8192 touch 1 chunk_save 1 no_reown 1 "
                "touch_owner 1 depth_trim_unlinks 0 depth_trim_drops 0 state_block_bytes_high 3317862236 "
                "state_free_blocks 0 state_free_bytes 0 state_blocks_freed 0 "
                f"conversations 15 ckpt_ram_bytes {ckpt_ram_bytes} pinned_kv_bytes 536870912\n"
                "hydragen serve state_io: on=1 host_mib=2048 disk=1 ck_async_saves=60 ck_save_ms=1.1 "
                "spills_host=30 spills_disk=12 restores_host=18 restores_disk=4 pages_spilled=1024 "
                "pages_restored=512 pages_dedup_host=64 bytes_d2h_mib=2048.0 bytes_h2d_mib=512.0 "
                "disk_write_mib=480.0 disk_read_mib=96.0 checksum_fails=0 leaks=0 spilled_direct_host=0 "
                "bytes_direct_host_mib=0.0 restored_host_arena=0 bytes_host_arena_mib=0.0 "
                f"host_pages_live=1600 host_bytes_live={host_bytes_live} ram_manifests_live=47 "
                f"ram_manifest_bytes_live={ram_manifest_bytes_live} ram_convs_live=16 drops_disk=3 swept_disk=7\n",
                encoding="utf-8",
            )
            parked = ConvCacheLog().poll(str(log), 0)
            self.assertEqual(parked["parked"], 16)
            self.assertNotIn(parked["parked"], (31, 47, 62))
            self.assertEqual(parked["bytes"], 2 * GIB)
            self.assertEqual(parked["active_prefix_convs"], 15)
            self.assertEqual(parked["active_prefix_ram_bytes"], ckpt_ram_bytes)

            cc = conversation_cache_view({"engine": "0.3.6", "state_io": 1}, [], {}, parked)
            self.assertTrue(cc["enabled"])
            self.assertEqual(cc["slots"], 16)
            self.assertEqual(cc["budget_mib"], 2048)
            self.assertEqual(cc["parked"], 16)
            self.assertEqual(cc["bytes"], 2 * GIB)
            self.assertEqual(cc["active_prefix_convs"], 15)
            self.assertEqual(cc["active_prefix_ram_bytes"], ckpt_ram_bytes)

            # Even if ram_convs_live transiently exceeds slots_cap, parked clamps cleanly to slots (16).
            with open(log, "a", encoding="utf-8") as f:
                f.write(
                    "hydragen serve state_io: on=1 host_mib=2048 disk=1 ck_async_saves=61 ck_save_ms=1.1 "
                    "spills_host=31 spills_disk=12 restores_host=18 restores_disk=4 pages_spilled=1024 "
                    "pages_restored=512 pages_dedup_host=64 bytes_d2h_mib=2048.0 bytes_h2d_mib=512.0 "
                    "disk_write_mib=480.0 disk_read_mib=96.0 checksum_fails=0 leaks=0 spilled_direct_host=0 "
                    "bytes_direct_host_mib=0.0 restored_host_arena=0 bytes_host_arena_mib=0.0 "
                    f"host_pages_live=1600 host_bytes_live={host_bytes_live} ram_manifests_live=48 "
                    f"ram_manifest_bytes_live={ram_manifest_bytes_live} ram_convs_live=20 drops_disk=3 swept_disk=7\n"
                )
            parked_clamped = ConvCacheLog().poll(str(log), 0)
            self.assertEqual(parked_clamped["parked"], 16)

    def test_backward_compat_without_v036_tail_fields(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            park_dir = root / "park-disk"
            (park_dir / "ckpt").mkdir(parents=True)
            (park_dir / "pages" / "ab").mkdir(parents=True)
            (park_dir / "ckpt" / "c1.bin").write_bytes(b"m" * 2048)
            (park_dir / "pages" / "ab" / "ab00000000000001_L0.bin").write_bytes(b"p" * 8192)

            log = root / "legacy-v035.log"
            log.write_text(
                BOOT_LOG_V036
                + "hydragen serve prefix cache: on hits 3 cells 8192 saves 5 evicts 1 entries 4 "
                "pressure_flushes 0 pinned_kv_tokens 8192 kv_slots_held 1024 touch 1 chunk_save 1 no_reown 1 "
                "touch_owner 1 depth_trim_unlinks 0 depth_trim_drops 0 state_block_bytes_high 67108864 "
                "state_free_blocks 0 state_free_bytes 0 state_blocks_freed 0 "
                "conversations 2 ckpt_ram_bytes 67108864 pinned_kv_bytes 134217728\n"
                "hydragen serve state_io: on=1 host_mib=2048 disk=1 ck_async_saves=5 ck_save_ms=1.0 "
                "spills_host=4 spills_disk=2 restores_host=1 restores_disk=1 pages_spilled=100 "
                "pages_restored=20 pages_dedup_host=5 bytes_d2h_mib=64.0 bytes_h2d_mib=16.0 "
                "disk_write_mib=32.0 disk_read_mib=8.0 checksum_fails=0 leaks=0 spilled_direct_host=0 "
                "bytes_direct_host_mib=0.0 restored_host_arena=0 bytes_host_arena_mib=0.0 "
                "host_pages_live=80 host_bytes_live=104857600 ram_manifests_live=3 "
                "ram_manifest_bytes_live=20971520\n",
                encoding="utf-8",
            )
            cc = ConvCacheLog().poll(str(log), 0)
            self.assertEqual(cc["parked"], 3)  # falls back to ram_manifests_live
            self.assertEqual(cc["bytes"], 104857600 + 20971520)  # StateIO RAM only
            self.assertEqual(cc["active_prefix_convs"], 2)
            self.assertEqual(cc["active_prefix_ram_bytes"], 67108864)

            pd = ParkDiskLog().poll(str(log), 0, park_dir=str(park_dir), park_budget_mib=16384)
            self.assertTrue(pd["enabled"])
            self.assertEqual(pd["spills"], 2)
            self.assertEqual(pd["restores"], 1)
            self.assertEqual(pd["drops"], 0)
            self.assertEqual(pd["swept"], 0)
            self.assertEqual(pd["ckpt_bytes"], 2048)
            self.assertEqual(pd["chunk_bytes"], 8192)
            self.assertEqual(pd["bytes"], 2048 + 8192)

    def test_park_disk_parses_drops_swept_and_ckpt_chunk_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            park_dir = root / "park-disk"
            (park_dir / "ckpt").mkdir(parents=True)
            (park_dir / "pages" / "0a").mkdir(parents=True)
            (park_dir / "ckpt" / "m1.bin").write_bytes(b"a" * (512 * 1024))
            (park_dir / "ckpt" / "m2.bin").write_bytes(b"b" * (512 * 1024))
            (park_dir / "pages" / "0a" / "0a00000000000001_L0.bin").write_bytes(b"c" * (2 * MIB))
            (park_dir / "pages" / "0a" / "0a00000000000002_L1.bin").write_bytes(b"d" * (3 * MIB))

            log = root / "hydragen-serve.log"
            log.write_text(
                BOOT_LOG_V036
                + "hydragen serve state_io: on=1 host_mib=2048 disk=1 ck_async_saves=10 ck_save_ms=1.0 "
                "spills_host=8 spills_disk=12 restores_host=4 restores_disk=5 pages_spilled=200 "
                "pages_restored=50 pages_dedup_host=10 bytes_d2h_mib=128.0 bytes_h2d_mib=32.0 "
                "disk_write_mib=64.0 disk_read_mib=16.0 checksum_fails=0 leaks=0 spilled_direct_host=0 "
                "bytes_direct_host_mib=0.0 restored_host_arena=0 bytes_host_arena_mib=0.0 "
                "host_pages_live=40 host_bytes_live=52428800 ram_manifests_live=4 "
                "ram_manifest_bytes_live=10485760 ram_convs_live=2 drops_disk=3 swept_disk=7\n",
                encoding="utf-8",
            )

            tok = ByteTokenizer()
            engine = MockEngine(tok, "OK", max_context=131072)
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
            engine.info = {"engine": "0.3.6", "state_io": 1, "basinkv": 1, "batch_auto": 1}

            svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
            svc.pd_log.SCAN_TTL_S = 0.0
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                    m = json.loads(r.read())
                pd = m["park_disk"]
                self.assertTrue(pd["enabled"])
                self.assertEqual(pd["spills"], 12)
                self.assertEqual(pd["restores"], 5)
                self.assertEqual(pd["drops"], 3)
                self.assertEqual(pd["swept"], 7)
                self.assertEqual(pd["entries"], 2)
                self.assertEqual(pd["chunks"], 2)
                self.assertEqual(pd["ckpt_bytes"], 1 * MIB)
                self.assertEqual(pd["chunk_bytes"], 5 * MIB)
                self.assertEqual(pd["bytes"], 6 * MIB)

                # Monotonic max on drops / swept when a subsequent line has higher counts.
                with open(log, "a", encoding="utf-8") as f:
                    f.write(
                        "hydragen serve state_io: on=1 host_mib=2048 disk=1 ck_async_saves=12 ck_save_ms=1.0 "
                        "spills_host=9 spills_disk=14 restores_host=4 restores_disk=5 pages_spilled=220 "
                        "pages_restored=50 pages_dedup_host=10 bytes_d2h_mib=140.0 bytes_h2d_mib=32.0 "
                        "disk_write_mib=70.0 disk_read_mib=16.0 checksum_fails=0 leaks=0 spilled_direct_host=0 "
                        "bytes_direct_host_mib=0.0 restored_host_arena=0 bytes_host_arena_mib=0.0 "
                        "host_pages_live=40 host_bytes_live=52428800 ram_manifests_live=4 "
                        "ram_manifest_bytes_live=10485760 ram_convs_live=2 drops_disk=5 swept_disk=11\n"
                    )
                with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                    pd2 = json.loads(r.read())["park_disk"]
                self.assertEqual(pd2["drops"], 5)
                self.assertEqual(pd2["swept"], 11)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_app_js_fmt_storage_active_prefix_and_park_disk_rows(self):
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
for (const fn of ['since', 'fmtStorage', 'renderConvCache', 'renderParkDisk']) {
  vm.runInContext(extractFn(fn), sandbox);
}

// 1. fmtStorage unit checks
if (sandbox.fmtStorage(0) !== '0 MB') throw new Error('fmtStorage(0): ' + sandbox.fmtStorage(0));
const mb444 = Math.round(44.4 * 1048576);
if (sandbox.fmtStorage(mb444) !== '44.4 MB') throw new Error('fmtStorage(44.4MB): ' + sandbox.fmtStorage(mb444));
const gb309 = Math.round(3.09 * 1073741824);
if (sandbox.fmtStorage(gb309) !== '3.1 GB') throw new Error('fmtStorage(3.09GB): ' + sandbox.fmtStorage(gb309));

// 2. renderConvCache surfaces Active prefix cache separately from StateIO RAM bars
sandbox.renderConvCache({
  enabled: true, hydragen: true, slots: 16, parked: 16, bytes: 2 * 1073741824, budget_mib: 2048,
  active_prefix_convs: 15, active_prefix_ram_bytes: gb309,
  pinned_kv_tokens: 65536, pinned_kv_live_tokens: 49152,
  parks: 60, restores: 42, evictions: 14,
  requests: 50, requests_reused: 42, reused_tokens: 100000, prompt_tokens: 120000,
});
if (els['cc-slots-text'].textContent !== '16 / 16') throw new Error('bad slots text: ' + els['cc-slots-text'].textContent);
if (els['cc-mem-text'].textContent !== '2.0 / 2.0 GB') throw new Error('bad mem text: ' + els['cc-mem-text'].textContent);
const ccRows = Object.fromEntries(factsLog['cc-facts']);
if (ccRows['Active prefix cache'] !== '15 convs · 3.1 GB state') {
  throw new Error('bad Active prefix cache row: ' + ccRows['Active prefix cache']);
}

// Singular grammar check
sandbox.renderConvCache({
  enabled: true, hydragen: true, slots: 16, parked: 0, bytes: 0, budget_mib: 2048,
  active_prefix_convs: 1, active_prefix_ram_bytes: mb444,
  requests: 1, requests_reused: 0, reused_tokens: 0, prompt_tokens: 512,
});
const ccRowsSingle = Object.fromEntries(factsLog['cc-facts']);
if (ccRowsSingle['Active prefix cache'] !== '1 conv · 44.4 MB state') {
  throw new Error('bad singular Active prefix cache row: ' + ccRowsSingle['Active prefix cache']);
}

// 3. renderParkDisk surfaces swept suffix and MB-level block store + manifests
sandbox.renderParkDisk({
  enabled: true, hydragen: true, v2: true, entries: 12, chunks: 96,
  chunk_bytes: mb444, ckpt_bytes: Math.round(6.2 * 1048576),
  bytes: mb444 + Math.round(6.2 * 1048576), budget_mib: 16384,
  spills: 12, drops: 3, swept: 7, restores: 4, skips: 0, refuses: 0, fails: 0, saved_mib: 0,
});
const pdRows = Object.fromEntries(factsLog['pd-facts']);
if (pdRows['Spilled / dropped'] !== '12 / 3 · 7 swept') {
  throw new Error('bad Spilled / dropped row: ' + pdRows['Spilled / dropped']);
}
if (pdRows['Block store'] !== '96 chunks · 44.4 MB · 6.2 MB manifests') {
  throw new Error('bad Block store row: ' + pdRows['Block store']);
}

// Without swept or ckpt_bytes, optional suffixes stay quiet
sandbox.renderParkDisk({
  enabled: true, hydragen: true, v2: true, entries: 0, chunks: 10,
  chunk_bytes: mb444, ckpt_bytes: 0,
  bytes: mb444, budget_mib: 16384,
  spills: 2, drops: 0, swept: 0, restores: 1, skips: 0, refuses: 0, fails: 0, saved_mib: 0,
});
const pdRowsQuiet = Object.fromEntries(factsLog['pd-facts']);
if (pdRowsQuiet['Spilled / dropped'] !== '2 / 0') {
  throw new Error('bad quiet Spilled / dropped row: ' + pdRowsQuiet['Spilled / dropped']);
}
if (pdRowsQuiet['Block store'] !== '10 chunks · 44.4 MB') {
  throw new Error('bad quiet Block store row: ' + pdRowsQuiet['Block store']);
}
console.log('V036_DOM_OK');
"""
        res = subprocess.run([node, "-e", driver, str(app_js)], capture_output=True, text=True, timeout=15)
        self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
        self.assertIn("V036_DOM_OK", res.stdout)

    def test_v036_version_stamp_and_stateio_tail_fields(self):
        serve_cpp = (REPO_ROOT / "engine" / "src" / "hydragen" / "hydragen_serve.cpp").read_text(encoding="utf-8")
        for tok in (
            "ram_convs_live=%lld drops_disk=%lld",
            "swept_disk=%lld",
            "E.state_io.ram_conversations_held()",
            "sio.drops_disk",
            "sio.swept_disk",
            '#define HYDRAGEN_VERSION "0.4.0"',
        ):
            self.assertIn(tok, serve_cpp, tok)

        cm = (REPO_ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('set(HYDRAGEN_VERSION "0.4.0")', cm)
        self.assertIn("project(strata VERSION 0.1.60", cm)

        self.assertIn('HG_VER="0.4.0"', (REPO_ROOT / "install.sh").read_text(encoding="utf-8"))
        self.assertIn('$hgVer = "0.4.0"', (REPO_ROOT / "install.ps1").read_text(encoding="utf-8"))
        self.assertIn("--tag v0.4.0", (REPO_ROOT / "update.sh").read_text(encoding="utf-8"))
        self.assertIn("-Tag v0.4.0", (REPO_ROOT / "update.ps1").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
