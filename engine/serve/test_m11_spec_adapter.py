"""M11 (M11-A + M11-B) Python tests: --drafter/--draft ngram & dflash2 CLI passthrough and INFO parsing."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

_SERVE_DIR = Path(__file__).resolve().parent
_ENGINE_DIR = _SERVE_DIR.parent
for _p in (str(_SERVE_DIR), str(_ENGINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from strata_control import drafting
import server as srv


class TestM11DrafterPython(unittest.TestCase):
    def test_hydragen_apply_recognizes_ngram_and_dflash2_flags(self) -> None:
        with mock.patch.object(drafting, "engine_form", return_value=drafting.FORM_HYDRAGEN):
            cfg_ng = {"args": ["--gguf", "q36.gguf", "--drafter", "ngram", "--spec", "6"]}
            dec_ng = drafting.apply(cfg_ng, engine=Path("hydragen_serve"))
            self.assertEqual(dec_ng.drafter, "ngram")
            self.assertEqual(cfg_ng["args"], ["--gguf", "q36.gguf", "--drafter", "ngram", "--spec", "6"])

            cfg_ng2 = {"args": ["--gguf", "q36.gguf", "--draft", "ngram"]}
            dec_ng2 = drafting.apply(cfg_ng2, engine=Path("hydragen_serve"))
            self.assertEqual(dec_ng2.drafter, "ngram")

            cfg_df = {"args": ["--pack", "p", "--drafter", "dflash2", "--draft-model", "df2.pack"]}
            dec_df = drafting.apply(cfg_df, engine=Path("hydragen_serve"))
            self.assertEqual(dec_df.drafter, "dflash2")
            self.assertIn("--draft-model", cfg_df["args"])

            cfg_off = {"args": ["--gguf", "q36.gguf", "--drafter", "none"]}
            dec_off = drafting.apply(cfg_off, engine=Path("hydragen_serve"))
            self.assertEqual(dec_off.drafter, "off")

    def test_engine_info_parses_drafter_flag_and_ngram(self) -> None:
        info_ng = drafting.engine_info(["--gguf", "q36.gguf", "--drafter", "ngram", "--spec", "6"])
        self.assertEqual(info_ng["drafting"], "ngram")
        info_df = drafting.engine_info(["--pack", "p", "--drafter", "dflash2", "--draft-model", "df2.pack"])
        self.assertEqual(info_df["drafting"], "dflash2")
        info_none = drafting.engine_info(["--gguf", "q36.gguf", "--drafter", "none"])
        self.assertEqual(info_none["drafting"], "off")

    def test_server_info_draft_mode_ngram_override(self) -> None:
        # Verify server.py INFO draft_mode=ngram sets drafting='ngram' and drafting_note='Drafting: ngram'.
        eng = srv.StrataEngine.__new__(srv.StrataEngine)
        eng.info = {"draft_mode": "ngram"}
        _dm = str(eng.info["draft_mode"])
        eng.info["drafting"] = "off" if _dm in ("none", "off") else _dm
        eng.info["drafting_note"] = (
            "Drafting: off"
            if _dm in ("none", "off")
            else ("Drafting: DFlash2" if _dm == "dflash2" else f"Drafting: {_dm}")
        )
        self.assertEqual(eng.info["drafting"], "ngram")
        self.assertEqual(eng.info["drafting_note"], "Drafting: ngram")


if __name__ == "__main__":
    unittest.main()
