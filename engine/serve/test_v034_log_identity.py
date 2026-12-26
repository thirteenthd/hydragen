"""serve/test_v034_log_identity.py - v0.3.4 C4.1/C4.2: a log line says which stack is speaking.

serve/server.py serves two stacks out of one file: HydraGen (--engine hydragen, and the mock engine every
test and --script uses) and the Strata product engine (--engine strata).  The name the run chose now decides

  * what /health, /api/health and /v1/status report as "service" (C4.1, also seen in serve/test_lifecycle.py), and
  * the tag on the lines this launcher writes about the engine it started, the request it served and what
    failed (C4.2): "[hydragen] done: 21 tokens ..." on a HydraGen run, "[strata] done: ..." on a Strata run.

The name is settled from --engine in main() *before* "--engine hydragen" is folded onto the same engine
object a few lines later, so that fold cannot decide the name; a --engine strata run keeps the name and the
tag it has always used, byte for byte.

What is proven here, offline, with no model, GPU, build or download:

  * the name comes from the engine choice on the command line, in both spellings (--engine strata and
    --engine=strata), and nothing else on the command line can bring the Strata name in;
  * the tag follows the name: log_prefix() is that name in brackets, and only the Strata engine maps to
    "strata" - "mock", "hydragen" and anything else are HydraGen;
  * which lines were rewritten and which keep the historical tag, counted against the base of this branch:
    215 lines carried "[strata]" before the change, 64 now interpolate {log_prefix()} and 151 keep the
    literal tag, and every rewritten line is a live print/say/SystemExit line - no collected note, no
    engine-log-file write and no comment was touched;
  * the lines a test outside this change pins are still there with the tag those tests quote, together with
    the engine-log-file writes and the two readers that parse that log;
  * the wiring: main() sets the identity before the fold, hands it to the Service, and both status payloads
    read it from the Service;
  * a server started the way a person starts it (--engine mock, a real port, real HTTP) answers "hydragen"
    on all three status routes and prints "[hydragen] done: ...";
  * the same handlers and the same done line report "strata" and print "[strata] done: ..." for a run whose
    identity is the Strata engine.

UNRUN here: a real --engine strata start (it needs a model file and its tokenizer on disk), so the Strata
side of the live proof sets the identity the way main() does with --engine strata instead of parsing that
command line.  Nothing here touches a service, a build tree or a live machine.

    python -m unittest serve.test_v034_log_identity
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = REPO_ROOT / "engine"
SERVER_PY = Path(__file__).resolve().parent / "server.py"

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    HYDRAGEN_SERVICE_NAME, SERVICE_LOG_PREFIX, STRATA_SERVICE_NAME, ByteTokenizer, Service, log_prefix,
    serve, service_identity, service_name_for_argv, set_service_identity)
from serve.test_lifecycle import ResidentEngine  # noqa: E402   (the mock resident engine, unchanged)

SRC = SERVER_PY.read_text(encoding="utf-8").splitlines()
TEXT = "\n".join(SRC)

#: serve/server.py at 1194cfc (the base of this branch) carried "[strata]" on 215 lines: the number the split
#: below is measured against, with Select-String over the same file.
TAGGED_LINES_AT_BASE = 215
CONVERTED_LINES = 64
KEPT_TAGGED_LINES = 151

#: the families whose "[strata]" stays exactly as it was, with the test outside this change that quotes it
#: (or the category it belongs to: a note collected into a list, a line written to the engine's log file,
#: a config-validation text, a shutdown notice).
KEPT_ON_PURPOSE = [
    ("[strata] card roles: ", "serve/test_gpu_roles_server.py:48 compares this line in full"),
    ("[strata] the GPU picture reader did not start", "serve/test_vision_cpu_fallback.py:129 quotes it"),
    ("[strata] Strata's picture reader did not start", "tools/test_vision_reader.py:289 counts this sentence"),
    ("[strata] none of this computer's graphics cards has code in this Strata engine",
     "apps/host/tests/plain-errors.test.mjs:40 quotes the refusal"),
    ("[strata] {too_big}", "serve/test_q36_config.py:53 quotes the 128K conversation-memory warning"),
    ("[strata] layer split: keeping card order", "tests/terminal/test_gpu_plan_main.py:124 compares the line"),
    ("[strata] layer split: card order", "tests/terminal/test_gpu_plan_main.py:129 compares the line"),
    ("[strata] drafting: DFlash2 alone", "tests/terminal/test_drafting_slot_default.py:206 quotes it"),
    ("[strata] {drafting.line(", "tests/terminal/test_drafting_slot_default.py:208 and 212 quote the drafting notice"),
    ("[strata] {hint}", "the drafting hint rides the notice printed right before it"),
    ("[strata] stopped", "the shutdown notice, kept with stopping and draining"),
    ("[strata] config", "config-validation texts (SystemExit and the ignored-value notices) keep their wording"),
]


def _occurrences(needle: str) -> int:
    return sum(line.count(needle) for line in SRC)


def _identity_block() -> tuple[int, int]:
    """First and last line of the C4.1/C4.2 identity block, found by its own two ends."""
    first = next(i for i, line in enumerate(SRC) if line.startswith("HYDRAGEN_SERVICE_NAME = "))
    last = next(i for i, line in enumerate(SRC) if line.startswith("_SERVICE_IDENTITY = service_name_for_argv("))
    return first, last


def _main_body() -> list[str]:
    start = next(i for i, line in enumerate(SRC) if line.startswith("def main("))
    return SRC[start:]


class TheNameComesFromTheEngineChoice(unittest.TestCase):
    """Only --engine decides which stack the run answers as; the fold cannot."""

    def test_the_strata_name_comes_from_the_engine_value(self):
        for argv, want in (
                ([], HYDRAGEN_SERVICE_NAME),                                    # the default is the mock
                (["--engine", "mock"], HYDRAGEN_SERVICE_NAME),
                (["--engine", "hydragen"], HYDRAGEN_SERVICE_NAME),             # the product name stays HydraGen
                (["--engine", "strata"], STRATA_SERVICE_NAME),
                (["--engine=strata"], STRATA_SERVICE_NAME),                    # the joined spelling too
                (["--port", "8095", "--engine", "strata", "--config", "strata-x.json"], STRATA_SERVICE_NAME),
                (["--model-path", "strata.gguf"], HYDRAGEN_SERVICE_NAME),      # the word somewhere else is not a choice
                (["--engine", "strata", "--engine", "hydragen"], HYDRAGEN_SERVICE_NAME),   # the last one wins, as argparse
        ):
            with self.subTest(argv=argv):
                self.assertEqual(service_name_for_argv(argv), want)

    def test_a_process_started_without_engine_is_hydra_gen(self):
        # the import-time seed from sys.argv: how a test run, a --script run and every ordinary start begin
        self.assertEqual(service_identity(), HYDRAGEN_SERVICE_NAME)
        self.assertEqual(log_prefix(), "[hydragen]")

    def test_the_seed_line_reads_the_command_line_once_at_import(self):
        self.assertEqual(_occurrences("_SERVICE_IDENTITY = service_name_for_argv(sys.argv[1:])"), 1)


class TheTagFollowsTheName(unittest.TestCase):
    def tearDown(self):
        set_service_identity(HYDRAGEN_SERVICE_NAME)

    def test_the_two_stacks_are_the_whole_mapping(self):
        self.assertEqual(SERVICE_LOG_PREFIX, {HYDRAGEN_SERVICE_NAME: "[hydragen]", STRATA_SERVICE_NAME: "[strata]"})

    def test_a_strata_run_tags_its_lines_with_strata(self):
        self.assertEqual(set_service_identity(STRATA_SERVICE_NAME), STRATA_SERVICE_NAME)
        self.assertEqual(service_identity(), STRATA_SERVICE_NAME)
        self.assertEqual(log_prefix(), "[strata]")

    def test_everything_that_is_not_the_strata_engine_is_hydra_gen(self):
        for name in (HYDRAGEN_SERVICE_NAME, "mock", "", None, "openai-compatible"):
            with self.subTest(name=name):
                self.assertEqual(set_service_identity(name), HYDRAGEN_SERVICE_NAME)
                self.assertEqual(log_prefix(), "[hydragen]")

    def test_the_identity_survives_being_set_twice(self):
        set_service_identity(STRATA_SERVICE_NAME)
        self.assertEqual(log_prefix(), "[strata]")
        self.assertEqual(set_service_identity("hydragen"), HYDRAGEN_SERVICE_NAME)
        self.assertEqual(log_prefix(), "[hydragen]")


class RewrittenLinesAndKeptLines(unittest.TestCase):
    """The measured split of the 215 tagged lines at the base of this branch."""

    def test_the_counts_add_up_to_what_the_base_of_the_branch_had(self):
        first, last = _identity_block()
        in_the_block = sum(line.count("[strata]") for line in SRC[first:last + 1])
        converted = _occurrences("{log_prefix()}")
        kept = _occurrences("[strata]") - in_the_block
        self.assertEqual(converted, CONVERTED_LINES)
        self.assertEqual(in_the_block, 2)                    # SERVICE_LOG_PREFIX and log_prefix()'s own docstring
        self.assertEqual(kept, KEPT_TAGGED_LINES)
        self.assertEqual(converted + kept, TAGGED_LINES_AT_BASE)

    def test_every_rewritten_line_is_a_live_line(self):
        live = re.compile(r"print\(|say\(|SystemExit\(")
        silent = [i + 1 for i, line in enumerate(SRC) if "{log_prefix()}" in line and not live.search(line)]
        self.assertEqual(silent, [])                        # no collected note or log write was converted

    def test_only_the_identity_block_writes_the_new_tag_as_text(self):
        first, last = _identity_block()
        self.assertEqual(_occurrences("[hydragen]"), 2)                                  # both in the block
        self.assertEqual(sum(line.count("[hydragen]") for line in SRC[first:last + 1]), 2)
        self.assertEqual(sum(line.count("{log_prefix()}") for line in SRC[first:last + 1]), 0)   # it names the tags

    def test_the_lines_other_tests_pin_keep_the_tag_those_tests_quote(self):
        for needle, why in KEPT_ON_PURPOSE:
            with self.subTest(needle=needle):
                self.assertIn(needle, TEXT)                 # the historical tag, unchanged
                self.assertNotIn(needle.replace("[strata]", "{log_prefix()}"), TEXT)

    def test_the_engine_log_file_and_its_readers_are_untouched(self):
        # three lines are written to the engine's own log file, and two readers sort that log by the same tag;
        # they describe the engine's output, not this launcher's, so they keep the historical tag.
        self.assertEqual(sum(1 for line in SRC if "[strata]" in line and ".write(" in line), 3)
        self.assertEqual(sum(1 for line in SRC if "[strata]" in line and "startswith(" in line), 2)


class TheWiringInMain(unittest.TestCase):
    def test_the_identity_is_set_before_the_product_name_is_folded(self):
        body = _main_body()
        settled = next(i for i, line in enumerate(body) if "set_service_identity(a.engine)" in line)
        folded = next(i for i, line in enumerate(body) if line.strip().startswith('a.engine = "strata"'))
        self.assertLess(settled, folded)        # so the fold onto the Strata engine object cannot name the run

    def test_the_service_reports_the_identity_the_run_was_given(self):
        body = "\n".join(_main_body())
        self.assertIn("svc.service_name = service_identity()", body)
        self.assertIn('self.service_name = HYDRAGEN_SERVICE_NAME', TEXT)
        self.assertIn('"service": self.service_name', TEXT)     # /v1/status
        self.assertIn('"service": svc.service_name', TEXT)      # /health and /api/health

    def test_the_identity_block_sits_above_the_service_it_names(self):
        first, _ = _identity_block()
        where = next(i for i, line in enumerate(SRC) if line.startswith("class Service:"))
        self.assertLess(first, where)


class AMockRunAnswersAsHydraGen(unittest.TestCase):
    """serve.server started the way a person starts it, asked over real HTTP on a real port."""

    def test_the_mock_run_names_itself_hydra_gen_and_tags_its_done_line(self):
        with tempfile.TemporaryDirectory() as d:
            ready = Path(d) / "ready.json"
            proc = subprocess.Popen([sys.executable, "-m", "serve.server", "--engine", "mock", "--port", "0",
                                     "--ready-file", str(ready)], cwd=str(ENGINE_DIR),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                began = time.time()
                while time.time() - began < 60 and not ready.exists():
                    self.assertIsNone(proc.poll(), "the mock server ended before it bound a port")
                    time.sleep(0.1)
                self.assertTrue(ready.exists(), "the mock server never wrote its ready record")
                port = json.loads(ready.read_text(encoding="utf-8"))["bound_port"]
                base = f"http://127.0.0.1:{port}"

                status = self._get(base + "/v1/status")
                for path in ("/health", "/api/health", "/v1/status"):
                    with self.subTest(path=path):
                        self.assertEqual(self._get(base + path)["service"], HYDRAGEN_SERVICE_NAME)

                self._post(base + "/v1/chat/completions",
                           {"model": status["model"], "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 5})
            finally:
                proc.terminate()
                printed = proc.stdout.read()
                proc.stdout.close()
                proc.wait(timeout=60)

            done = [line for line in printed.splitlines() if " done: " in line]
            self.assertTrue(done, f"the run printed no request line at all: {printed!r}")
            for line in done:
                self.assertTrue(line.startswith("[hydragen] done:"), line)
            self.assertNotIn("[strata] done:", printed)

    @staticmethod
    def _get(url: str) -> dict:
        with urllib.request.urlopen(url, timeout=20) as response:
            return json.loads(response.read())

    @staticmethod
    def _post(url: str, body: dict) -> dict:
        request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(request, timeout=30)
        except urllib.error.HTTPError as error:              # the answer says what was refused
            response = error
        with response:
            return json.loads(response.read())


class AStrataRunKeepsTheStrataTag(unittest.TestCase):
    """What main() does with --engine strata: settle the identity, hand it to the Service, serve."""

    def setUp(self):
        set_service_identity(STRATA_SERVICE_NAME)
        tok = ByteTokenizer()
        self.engine = ResidentEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate(SERVER_PY.parent / "chat_template.jinja"))
        self.svc.service_name = service_identity()
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        set_service_identity(HYDRAGEN_SERVICE_NAME)

    def request(self, path, body=None):
        request = urllib.request.Request(self.base + path,
                                         data=json.dumps(body).encode() if body is not None else None,
                                         headers={"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(request, timeout=20)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, json.loads(response.read())

    def test_a_strata_run_reports_strata_and_tags_its_lines_with_strata(self):
        answer = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32, "reasoning_effort": "none"}
        printed = io.StringIO()
        with redirect_stdout(printed):
            code, body = self.request("/v1/chat/completions", answer)
            printed = printed.getvalue()
        self.assertEqual(code, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "Hello.")
        self.assertIn("[strata] done:", printed)
        self.assertNotIn("[hydragen] done:", printed)
        for path in ("/health", "/api/health", "/v1/status"):
            with self.subTest(path=path):
                self.assertEqual(self.request(path)[1]["service"], STRATA_SERVICE_NAME)


if __name__ == "__main__":
    unittest.main()
