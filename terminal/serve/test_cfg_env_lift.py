"""serve/test_cfg_env_lift.py - _apply_cfg_env: wrapper-side knobs set in the run config's "env" block arm THIS
process, not only the engine subprocess (§255: STRATA_ADMIT_SHORT_FIRST in the shipped config was inert - the engine
never reads it, and the wrapper had already bound its copy from the launch shell at import).

    python -m unittest serve.test_cfg_env_lift -v
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.server_parts import base  # noqa: E402

_ENV_NAMES = ("STRATA_ADMIT_SHORT_FIRST", "STRATA_ADMIT_MAX_WAIT_S", "STRATA_YIELD_AFTER_S",
              "STRATA_COALESCE_PREFILL", "STRATA_COALESCE_WAIT_MS", "STRATA_CO_DEBUG")
_CONSTS = [(server, "ADMIT_SHORT_FIRST"), (server, "ADMIT_MAX_WAIT_S"), (server, "YIELD_AFTER_S"),
           (server, "COALESCE_PREFILL"), (base, "COALESCE_PREFILL"), (base, "COALESCE_WAIT_MS"),
           (server, "CO_DEBUG"), (base, "CO_DEBUG")]


class CfgEnvLift(unittest.TestCase):
    def setUp(self):
        self._env = {n: os.environ.get(n) for n in _ENV_NAMES}
        self._consts = [(m, c, getattr(m, c)) for m, c in _CONSTS]
        for n in _ENV_NAMES:
            os.environ.pop(n, None)

    def tearDown(self):
        for n, v in self._env.items():
            if v is None:
                os.environ.pop(n, None)
            else:
                os.environ[n] = v
        for m, c, v in self._consts:
            setattr(m, c, v)

    def test_config_env_arms_the_wrapper(self):
        server._apply_cfg_env({"env": {"STRATA_ADMIT_SHORT_FIRST": "8192",
                                       "STRATA_COALESCE_PREFILL": "4",
                                       "STRATA_COALESCE_WAIT_MS": "120",
                                       "STRATA_CO_DEBUG": "1"}})
        self.assertEqual(server.ADMIT_SHORT_FIRST, 8192)
        self.assertEqual(os.environ.get("STRATA_ADMIT_SHORT_FIRST"), "8192")
        self.assertEqual(base.COALESCE_PREFILL, 4)
        self.assertEqual(server.COALESCE_PREFILL, 4)      # the name server.py imported from base follows too
        self.assertEqual(base.COALESCE_WAIT_MS, 120)
        self.assertTrue(base.CO_DEBUG)                    # §267: the diagnostic must ride cfg["env"] too
        self.assertTrue(server.CO_DEBUG)

    def test_shell_value_without_config_env_stands(self):
        os.environ["STRATA_ADMIT_SHORT_FIRST"] = "4096"
        server._apply_cfg_env({"env": {}})
        self.assertEqual(server.ADMIT_SHORT_FIRST, 4096)

    def test_config_env_wins_over_shell(self):
        os.environ["STRATA_ADMIT_SHORT_FIRST"] = "4096"
        server._apply_cfg_env({"env": {"STRATA_ADMIT_SHORT_FIRST": "8192"}})
        self.assertEqual(server.ADMIT_SHORT_FIRST, 8192)

    def test_float_and_wait_knobs_rebind(self):
        server._apply_cfg_env({"env": {"STRATA_YIELD_AFTER_S": "2.5", "STRATA_ADMIT_MAX_WAIT_S": "45"}})
        self.assertEqual(server.YIELD_AFTER_S, 2.5)
        self.assertEqual(server.ADMIT_MAX_WAIT_S, 45.0)

    def test_no_wrapper_key_changes_nothing(self):
        before = tuple(getattr(m, c) for m, c in _CONSTS)
        server._apply_cfg_env({})
        server._apply_cfg_env({"env": {"STRATA_SOME_ENGINE_ONLY_KNOB": "1"}})
        self.assertEqual(tuple(getattr(m, c) for m, c in _CONSTS), before)
        self.assertNotIn("STRATA_SOME_ENGINE_ONLY_KNOB", os.environ)   # engine-only keys are not lifted


if __name__ == "__main__":
    unittest.main()
