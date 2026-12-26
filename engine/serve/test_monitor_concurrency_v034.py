"""v0.3.4 C6: the Concurrency States card reads the batch slots, and the slot grid keeps its order.

With the batch slots reported, the active count is what the slots say - neither the wrapper's running total
nor the hardware history can inflate it - and every request without a slot is counted once, so the Queue
card shows it instead of being zeroed.  A server that only reads shows the reading tone, not a decoding
pill.  The tiles keep their slot-index order in the DOM: active ones are ordered above the queue tile and a
parked slot (its context held, nothing running) is greyed at the bottom.  100% offline: node against the
real app.js, no server, no GPU.

    python -m unittest serve.test_monitor_concurrency_v034 -v
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"

NODE_DRIVER = r"""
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
const eng4 = { batch_slots: 4 };

// 1. C6a: one reading slot and one waiter outside the slots - 1 active, the reading tone, a visible Queue
sandbox.renderConcurrency({
  state: 'reading', running: 2, queued: 0, waiting: 0, outside_slots: 1,
  slots: [{ state: 'reading', prompt_total: 1000, prompt_read: 400 }, { state: 'idle', held_tokens: 0 },
          { state: 'idle', held_tokens: 0 }, { state: 'idle', held_tokens: 0 }],
}, eng4, { concurrency: 6 });
const grid = $('slots-bars-grid');
const activeBadge = $('slots-active-badge');
const stateBadge = $('slots-state-badge');
const qTile = $('slot-queue-tile');
if (activeBadge.textContent !== '1 / 4 Active') throw new Error('active count inflated: ' + activeBadge.textContent);
if (activeBadge.className !== 'st-badge st-badge--reading') throw new Error('active badge tone: ' + activeBadge.className);
if (stateBadge.className !== 'st-badge st-badge--reading') throw new Error('state badge tone: ' + stateBadge.className);
if (stateBadge.textContent !== 'Reading (1 queued)') throw new Error('state badge text: ' + stateBadge.textContent);
if (qTile.hidden !== false) throw new Error('the Queue card must be visible below the slot cap');
if ($('queue-tile-badge').textContent !== '1 Queued') throw new Error('queue badge: ' + $('queue-tile-badge').textContent);

// 2. C6b: active tiles on top, the queue tile next, the parked slot greyed at the bottom, DOM order kept
sandbox.renderConcurrency({
  state: 'generating', running: 5, queued: 2, waiting: 0, outside_slots: 1,
  slots: [{ state: 'generating', generated: 5, tok_s: 40 }, { state: 'idle', held_tokens: 1200 },
          { state: 'idle', held_tokens: 0 }, { state: 'reading', prompt_total: 100, prompt_read: 50 }],
}, eng4, {});
if (grid.children.length !== 5) throw new Error('grid must hold 4 slots + the queue tile: ' + grid.children.length);
for (let i = 0; i < 4; i++) {
  if (grid.children[i].dataset.slot !== String(i)) throw new Error('slot ' + i + ' moved in the DOM');
}
if (grid.children[4].id !== 'slot-queue-tile') throw new Error('the queue tile must stay last in the DOM');
if (grid.children[0].style.order !== '0' || grid.children[3].style.order !== '0') {
  throw new Error('active tiles must order 0: ' + grid.children[0].style.order + '/' + grid.children[3].style.order);
}
const parked = grid.children[1];
if (parked.hidden !== false) throw new Error('a parked slot must stay visible');
if (!parked.className.includes('is-idle')) throw new Error('a parked slot must keep is-idle: ' + parked.className);
if (parked.style.order !== '2') throw new Error('parked slot order: ' + parked.style.order);
if ($('slot-tokens-1').textContent !== '1,200 held tokens') throw new Error('parked tokens: ' + $('slot-tokens-1').textContent);
if (grid.children[2].hidden !== true) throw new Error('an idle slot with nothing held stays hidden');
if (qTile.style.order !== '1') throw new Error('queue tile order: ' + qTile.style.order);
if (qTile.hidden !== false) throw new Error('queued: the queue tile must be visible');
if ($('queue-tile-badge').textContent !== '3 Queued') throw new Error('queue badge: ' + $('queue-tile-badge').textContent);
if (activeBadge.textContent !== '2 / 4 Active') throw new Error('active count: ' + activeBadge.textContent);
if (activeBadge.className !== 'st-badge st-badge--generating') throw new Error('generating tone: ' + activeBadge.className);
if (stateBadge.className !== 'st-badge st-badge--generating') throw new Error('generating tone: ' + stateBadge.className);

// 3. C6a: the legacy view (no slot reports) keeps the old counts, hardware history included
sandbox.renderConcurrency({ state: 'generating', running: 3, queued: 0, waiting: 0 }, { batch_slots: 2 }, { concurrency: 2 });
if (activeBadge.textContent !== '2 / 2 Active') throw new Error('legacy active count: ' + activeBadge.textContent);
if (activeBadge.className !== 'st-badge st-badge--generating') throw new Error('legacy tone: ' + activeBadge.className);
console.log('C6_CONCURRENCY_OK');
"""


class MonitorConcurrencyV034Tests(unittest.TestCase):
    def _run_node(self) -> str:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        app_js = WEB / "app.js"
        chk = subprocess.run([node, "--check", str(app_js)], capture_output=True, text=True, timeout=15)
        self.assertEqual(chk.returncode, 0, chk.stderr)
        res = subprocess.run([node, "-e", NODE_DRIVER, str(app_js)], capture_output=True, text=True, timeout=20)
        self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
        self.assertIn("C6_CONCURRENCY_OK", res.stdout)
        return res.stdout

    def test_active_count_queue_card_and_badge_tone(self):
        self._run_node()

    def test_parked_slots_are_greyed_and_ordered_at_the_bottom(self):
        css = (WEB / "app.css").read_text(encoding="utf-8")
        idle = re.search(r"\.slot-tile\.is-idle \{([^}]*)\}", css)
        self.assertIsNotNone(idle, ".slot-tile.is-idle must exist")
        self.assertIn("order: 2;", idle.group(1))
        self.assertIn("opacity: 0.48;", idle.group(1))
        self.assertIn("border-style: dashed;", idle.group(1))
        queue = re.search(r"\.slot-tile\.slot-tile--queue \{([^}]*)\}", css)
        self.assertIsNotNone(queue, ".slot-tile.slot-tile--queue must exist")
        self.assertIn("order: 1;", queue.group(1))
        self._run_node()


if __name__ == "__main__":
    unittest.main()
