"""v0.3.3 Stage B Task 4b contract tests: the hybrid ngram+mtp pairing (the pure choice function),
defect 2b's using-declaration law, defect 2a's two-name target_shards gate, and the MTP census / INFO
protocol surfaces (100% offline: source contracts + one fake-engine INFO parse, no GPU required).

    python -m unittest serve.test_v033_stageb_hybrid_mtp -v
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from serve.server import StrataEngine  # noqa: E402

_HYBRID_HPP = _ENGINE_DIR / "include" / "hydragen" / "hybrid_drafter_adapter.hpp"
_HYBRID_CPP = _ENGINE_DIR / "src" / "hydragen" / "hybrid_drafter_adapter.cpp"
_DRAFTER_HPP = _ENGINE_DIR / "include" / "hydragen" / "drafter_adapter.hpp"
_MTP_HPP = _ENGINE_DIR / "include" / "hydragen" / "mtp_adapter.hpp"
_MTP_CPP = _ENGINE_DIR / "src" / "hydragen" / "mtp_adapter.cpp"
_SERVE_CPP = _ENGINE_DIR / "src" / "hydragen" / "hydragen_serve.cpp"
_CORE_TEST_CPP = _ENGINE_DIR / "src" / "hydragen" / "hydragen_v2_core_test.cpp"

# The 37 names defect 2b's file-scope using-declarations must carry: 35 functions the two draft passes
# (plus draft_launch) call, and the 2 types they name.  Measured name-by-name against the kernel
# headers; every one is declared in namespace strata::kernels.
USING_DECL_NAMES = [
    "add_streams_broadcast", "argmax_rows", "argmax_rows_wanted", "bf16_gemv_fp32_mmvf",
    "broadcast_streams", "copy_row_to_first", "f32_to_bf16_bulk", "gr_read", "gr_write",
    "kv_append_step", "moe_combine", "moe_group_resident", "moe_grouped_s2", "mtp_select",
    "multi_block_head_ops", "native_expert_grouped", "native_mmvq", "native_norm_rope_usable",
    "native_qsa_gate_apply", "native_qsa_rms_norm_rope", "native_qsa_rms_norm_weighted",
    "native_quantize_q8_1", "native_rope_apply", "native_rope_enabled", "native_router_topk",
    "native_router_topk_supported", "quantize_q8_0_scaled", "qsa_decode_attn_batch", "rope_scaling",
    "router_top10", "row_top_prob", "row_top_prob_split", "sample_tokens", "shared_expert_multi",
    "shared_expert_native_bf16_enabled",
    # the two types
    "QsaAttnPools", "SamplerParams",
]


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


class TestHybridNeuralMemberChoice(unittest.TestCase):
    """Section 1: the hybrid's neural member is one pure, header-inline decision; open() consults it."""

    def test_header_declares_the_pure_choice_function(self) -> None:
        hpp = _HYBRID_HPP.read_text(encoding="utf-8")
        self.assertIn("enum class HybridNeuralMember", hpp)
        for member in ("kNone", "kDflash2", "kMtp"):
            self.assertIn(member, hpp)
        self.assertIn("inline HybridNeuralMember hybrid_neural_choice(", hpp)
        # The precedence order, as written (v0.3.6 L3): (1) injected drafter stays dflash2,
        # (2) standalone Flash-Next MTP rt-dir (--draft-model <rt-dir> with dense.txt) takes mtp when
        # registered else ngram only, (3) any other model_path (DF2P pack) stays dflash2,
        # (4) MTP-layer model with the registry arm takes mtp, (5) everything else ngram only.
        body = hpp[hpp.index("inline HybridNeuralMember hybrid_neural_choice"):]
        i_inj = body.index("if (neural_injected) return HybridNeuralMember::kDflash2;")
        i_rt = body.index("if (model_path_set && model_path_is_mtp_rt)")
        i_df2 = body.index("if (model_path_set) return HybridNeuralMember::kDflash2;")
        i_mtp = body.index("if (n_mtp_layers > 0 && mtp_registered) return HybridNeuralMember::kMtp;")
        i_none = body.index("return HybridNeuralMember::kNone;")
        self.assertLess(i_inj, i_rt)
        self.assertLess(i_rt, i_df2)
        self.assertLess(i_df2, i_mtp)
        self.assertLess(i_mtp, i_none)

    def test_header_stays_cuda_free(self) -> None:
        code = _strip_cpp_comments(_HYBRID_HPP.read_text(encoding="utf-8"))
        self.assertNotIn("cuda_runtime", code)
        self.assertNotIn("<cuda.h>", code)

    def test_open_consults_the_choice_and_keeps_the_dflash2_texts(self) -> None:
        cpp = _HYBRID_CPP.read_text(encoding="utf-8")
        # The one decision is consulted at open (the registry and rt-dir probe are read there, the function stays pure).
        self.assertIn("is_mtp_rt_pack_dir(cfg.model_path)", cpp)
        self.assertRegex(
            cpp,
            r"hybrid_neural_choice\(\s*neural_injected_\s*,\s*!cfg\.model_path\.empty\(\)\s*,\s*n_mtp_layers\s*,\s*mtp_registered\s*,\s*model_path_is_mtp_rt\s*\)",
        )
        self.assertIn('DrafterRegistry::instance().has("mtp")', cpp)
        # The member's registry name parameterizes the create + the err string...
        self.assertIn("member_name", cpp)
        self.assertIn("""std::string("hybrid drafter: secondary '") + member_name + "' drafter is not registered\"""", cpp)
        # ...while the two fallback message texts stay byte-identical to the M11-C ships.
        self.assertIn("hydragen serve hybrid: neural drafter unavailable in registry; ", cpp)
        self.assertIn("falling back to zero-VRAM ngram\\n", cpp)
        self.assertIn("hydragen serve hybrid: neural drafter incompatible/unavailable (%s); ", cpp)
        self.assertIn("falling back to zero-VRAM ngram (0 B VRAM)\\n", cpp)
        # ONE boot line names the engaged pairing - all three pairings, post-resolution.
        self.assertIn("hydragen serve hybrid: drafter pairing %s", cpp)
        for pairing in ("ngram+dflash2", "ngram+mtp", "ngram only"):
            self.assertIn(pairing, cpp)

    def test_mtp_census_forward_and_default(self) -> None:
        hpp = _DRAFTER_HPP.read_text(encoding="utf-8")
        self.assertIn("struct MtpCensusFacts", hpp)
        self.assertIn("virtual MtpCensusFacts mtp_census() const { return MtpCensusFacts{}; }", hpp)
        hybrid_hpp = _HYBRID_HPP.read_text(encoding="utf-8")
        self.assertIn("MtpCensusFacts mtp_census() const override;", hybrid_hpp)
        hybrid_cpp = _HYBRID_CPP.read_text(encoding="utf-8")
        self.assertIn("neural_->mtp_census()", hybrid_cpp)

    def test_unit_arm_grades_the_whole_table(self) -> None:
        # The no-GPU grading of the pure function lives in the engine unit suite.
        test_cpp = _CORE_TEST_CPP.read_text(encoding="utf-8")
        self.assertIn("static void test_hybrid_neural_choice()", test_cpp)
        self.assertIn("test_hybrid_neural_choice();", test_cpp)


class TestMtpAdapterUsingDeclarations(unittest.TestCase):
    """Defect 2b: no blanket using-directive; one file-scope alias + explicit using-declarations."""

    def test_no_blanket_using_directive_remains(self) -> None:
        code = _strip_cpp_comments(_MTP_CPP.read_text(encoding="utf-8"))
        self.assertNotIn("using namespace strata::kernels", code)

    def test_file_scope_alias_and_every_declaration(self) -> None:
        code = _strip_cpp_comments(_MTP_CPP.read_text(encoding="utf-8"))
        self.assertIn("namespace sk = strata::kernels;", code)
        for name in USING_DECL_NAMES:
            self.assertIn(f"using sk::{name};", code, f"missing using declaration for {name}")

    def test_mtp_census_override_declared_and_implemented(self) -> None:
        self.assertIn("MtpCensusFacts mtp_census() const override;", _MTP_HPP.read_text(encoding="utf-8"))
        cpp = _MTP_CPP.read_text(encoding="utf-8")
        self.assertIn("MtpCensusFacts MtpAdapter::mtp_census() const", cpp)
        # The facts come from the same Impl fields the boot residency banner prints.
        self.assertIn('impl_->flash_next ? "rt" : "gguf"', cpp)
        self.assertIn("MtpExpertsResidency::Vram ? \"vram\" : \"host\"", cpp)
        self.assertIn("total_vram_mib_at_decide", cpp)
        self.assertIn("free_at_decide >> 20", cpp)
        self.assertIn("expert_bytes >> 20", cpp)


class TestServeSurfaces(unittest.TestCase):
    """Defect 2a (the two-name gate) + the census / INFO protocol surfaces."""

    def test_target_shards_gate_is_the_explicit_two_name_test(self) -> None:
        code = _strip_cpp_comments(_SERVE_CPP.read_text(encoding="utf-8"))
        self.assertIn('if (draft_req == "mtp" || draft_req == "hybrid") dcfg.target_shards = mc.native_shards;', code)

    def test_info_line_reports_mtp_and_the_residency_keys(self) -> None:
        code = _strip_cpp_comments(_SERVE_CPP.read_text(encoding="utf-8"))
        # The resolved draft_mode: "mtp" whenever an MTP drafter is active, the drafter's own name otherwise.
        self.assertIn("mtp_facts.present", code)
        self.assertIn('E.drafter->mtp_census()', code)
        # The residency keys ride the INFO line (the /metrics engine block) only when MTP is active.
        self.assertIn("mtp_active=1 mtp_backend=", code)
        self.assertIn("mtp_experts=", code)
        self.assertIn("mtp_total_vram_mib=", code)
        self.assertIn("mtp_free_mib=", code)
        self.assertIn("mtp_experts_mib=", code)

    def test_end_census_line_repeats_the_resolved_values(self) -> None:
        code = _strip_cpp_comments(_SERVE_CPP.read_text(encoding="utf-8"))
        # The end-of-run census line beside the SpecPilot block, gated on present.
        self.assertIn("hydragen serve mtp: draft_mode=mtp backend=%s experts=%s ", code)
        self.assertIn("total_vram_mib=%lld free_mib=%lld experts_mib=%lld", code)


FAKE = r'''
import sys
from pathlib import Path
args = sys.argv[1:]
Path(args[args.index('--starts') + 1]).open('a').write(' '.join(args) + '\n')
if '--info-mtp-active' in args:
    print('INFO engine=0.3.3 context=4096 kv=pages batch_slots=1 expert_slots=0 expert_cache_mib=0 '
          'free_mib=8192 batch_auto=0 pingpong=1 state_io=1 basinkv=1 host_experts=arena '
          'coalesce_prefill=4 draft_mode=mtp spec_pilot=0 '
          'mtp_active=1 mtp_backend=gguf mtp_experts=host '
          'mtp_total_vram_mib=24576 mtp_free_mib=8192 mtp_experts_mib=432', flush=True)
print('READY 4096 stop', flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'):
        break
'''


class TestFakeEngineInfoMapping(unittest.TestCase):
    """The engine's INFO line for an active MTP drafter maps through the SHIPPED server.py path:
    drafting=mtp, drafting_note="Drafting: mtp", and the residency keys parse into the engine block."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        py = self.root / "v2.py"
        if os.name == "nt":
            py.write_text(FAKE)
            self.script = self.root / "v2.cmd"
            self.script.write_text(f'@"{sys.executable}" "{py}" %*\r\n')
        else:
            self.script = py
            py.write_text("#!" + sys.executable + "\n" + FAKE)
            py.chmod(0o700)
        self.starts = self.root / "starts.txt"
        self.log = str(self.root / "engine.log")

    def test_an_active_mtp_info_line_maps_to_drafting_mtp(self) -> None:
        args = ["--pack", "/d/packs/q", "--starts", str(self.starts), "--info-mtp-active"]
        engine = StrataEngine(str(self.script), args, log=self.log)
        self.addCleanup(engine.close)
        self.assertTrue(engine.alive())
        self.assertEqual(engine.info["drafting"], "mtp")
        self.assertEqual(engine.info["drafting_note"], "Drafting: mtp")
        # The residency keys parse off the same line (int-valued keys become ints, the rest stay strings).
        self.assertEqual(engine.info["mtp_active"], 1)
        self.assertEqual(engine.info["mtp_backend"], "gguf")
        self.assertEqual(engine.info["mtp_experts"], "host")
        self.assertEqual(engine.info["mtp_total_vram_mib"], 24576)
        self.assertEqual(engine.info["mtp_free_mib"], 8192)
        self.assertEqual(engine.info["mtp_experts_mib"], 432)


if __name__ == "__main__":
    unittest.main()
