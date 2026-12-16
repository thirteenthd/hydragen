# test_hg_env.py - M6 (§436): the unified env surface.  HG_<NAME> is the modern spelling; HYDRAGEN_V2_<NAME>
# and STRATA_<NAME> still resolve (one deprecation line per legacy name, to stderr); an explicit "0" is a
# real override of a default-ON knob, not an unset.  Same rules as engine/include/hydragen/hg_env.hpp.
import io
import os
import unittest
from contextlib import redirect_stderr

from serve import hg_env


class HgEnv(unittest.TestCase):
    def setUp(self):
        hg_env.reset_deprecation_warnings()
        self._saved = {}
        for k in ("HG_SAMPLE", "HYDRAGEN_V2_SAMPLE", "STRATA_SAMPLE", "HG_NUM", "STRATA_NUM",
                  "HG_PINGPONG", "HG_STATE_IO", "HG_BASINKV", "HG_COALESCE_PREFILL", "HG_SPECPILOT"):
            self._saved[k] = os.environ.get(k)
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_modern_name_wins(self):
        os.environ["HG_SAMPLE"] = "modern"
        os.environ["HYDRAGEN_V2_SAMPLE"] = "v2"
        os.environ["STRATA_SAMPLE"] = "legacy"
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(hg_env.env("HG_SAMPLE"), "modern")
        self.assertEqual(err.getvalue(), "")            # the modern name never warns

    def test_v2_fallback_then_strata_fallback(self):
        err = io.StringIO()
        with redirect_stderr(err):
            os.environ["HYDRAGEN_V2_SAMPLE"] = "v2"
            self.assertEqual(hg_env.env("HG_SAMPLE"), "v2")
            os.environ["STRATA_SAMPLE"] = "legacy"
            self.assertEqual(hg_env.env("HG_SAMPLE"), "v2")     # HYDRAGEN_V2_ outranks STRATA_
            del os.environ["HYDRAGEN_V2_SAMPLE"]
            self.assertEqual(hg_env.env("HG_SAMPLE"), "legacy")
        self.assertIn("HYDRAGEN_V2_SAMPLE", err.getvalue())
        self.assertIn("STRATA_SAMPLE", err.getvalue())

    def test_one_deprecation_per_name(self):
        os.environ["STRATA_SAMPLE"] = "legacy"
        err = io.StringIO()
        with redirect_stderr(err):
            for _ in range(5):
                hg_env.env("HG_SAMPLE")
        self.assertEqual(err.getvalue().count("STRATA_SAMPLE"), 1)
        hg_env.reset_deprecation_warnings()
        with redirect_stderr(io.StringIO()) as again:
            hg_env.env("HG_SAMPLE")
        self.assertEqual(again.getvalue().count("STRATA_SAMPLE"), 1)   # the test hook re-arms the notice

    def test_explicit_zero_overrides_default_on(self):
        os.environ["HG_PINGPONG"] = "0"
        self.assertFalse(hg_env.env_bool("HG_PINGPONG", True))
        os.environ["HG_PINGPONG"] = "1"
        self.assertTrue(hg_env.env_bool("HG_PINGPONG", True))
        os.environ["HG_PINGPONG"] = ""
        self.assertTrue(hg_env.env_bool("HG_PINGPONG", True))   # empty is unset, not off

    def test_typed_helpers(self):
        os.environ["HG_NUM"] = "42"
        self.assertEqual(hg_env.env_int("HG_NUM", 7), 42)
        self.assertEqual(hg_env.env_int("HG_ABSENT", 7), 7)
        os.environ["HG_NUM"] = "not a number"
        with self.assertRaises(ValueError):                     # junk raises, like int(os.environ.get(...))
            hg_env.env_int("HG_NUM", 7)
        os.environ["HG_NUM"] = "2.5"
        self.assertEqual(hg_env.env_float("HG_NUM", 1.0), 2.5)

    def test_default_postures(self):
        # the v0.1.0 cut: pingpong/state_io/basinkv/coalesce default ON, spec pilot default OFF, each =0-able
        self.assertTrue(hg_env.env_bool("HG_PINGPONG", True))
        self.assertTrue(hg_env.env_bool("HG_STATE_IO", True))
        self.assertTrue(hg_env.env_bool("HG_BASINKV", True))
        self.assertFalse(hg_env.env_bool("HG_SPECPILOT", False))
        self.assertEqual(hg_env.env_int("HG_COALESCE_PREFILL", 4), 4)


if __name__ == "__main__":
    unittest.main()
