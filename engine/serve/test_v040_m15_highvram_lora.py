#!/usr/bin/env python3
"""Source-text contract tests for HydraGen v0.4.0 Stage 3 (M15):
   - M15-A: Residency auto-tiering (>= 85%), M7-A fast MoE combine, and pure D3 SM-wait whole-step
            conditional CUDA graph (T <= 16, kDevHitPlanMaxEntries = 160).
   - M15-B: Fused single-launch A+B multi-target LoRA and host-transposed vec4 MoE LoRA.
"""

from __future__ import annotations

import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]

M15_FILES = [
    "engine/cmake/hydragen_v2.cmake",
    "engine/include/hydragen/hg_env.hpp",
    "engine/include/hydragen/dev_hit_plan.hpp",
    "engine/src/hydragen/dev_hit_plan.cu",
    "engine/include/hydragen/lora_adapter.hpp",
    "engine/src/hydragen/lora_adapter.cpp",
    "engine/src/hydragen/lora_kernels.cu",
    "engine/include/hydragen/composition.hpp",
    "engine/src/hydragen/composition.cpp",
    "engine/src/hydragen/bulk_prefill.cpp",
    "engine/src/hydragen/hydragen_serve.cpp",
    "engine/src/hydragen/hydragen_v2_core_test.cpp",
    "engine/serve/test_v040_m15_highvram_lora.py",
    "docs/reports/report-m15-highvram-and-lora.md",
]


def read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


class TestM15HighVramAndLora(unittest.TestCase):
    def test_wave1_env_and_auto_tiering(self) -> None:
        hg = read("engine/include/hydragen/hg_env.hpp")
        self.assertIn("v2_resolve_high_vram_fastpath", hg)
        self.assertIn("85 * total_routed_experts", hg)
        self.assertIn("HG_M7A_FAST_COMBINE", hg)
        self.assertIn("HG_WS_SM_WAIT", hg)
        self.assertIn("HG_M9D_WS_SM_WAIT", hg)
        self.assertIn("HG_LORA_FUSED", hg)
        self.assertIn("hg_m7a_fast_combine_mode", hg)
        self.assertIn("hg_ws_sm_wait_mode", hg)
        self.assertIn("hg_lora_fused_on", hg)

    def test_wave1_dev_hit_plan_and_cmake(self) -> None:
        hp = read("engine/include/hydragen/dev_hit_plan.hpp")
        cu = read("engine/src/hydragen/dev_hit_plan.cu")
        cm = read("engine/cmake/hydragen_v2.cmake")
        self.assertIn("kDevHitPlanMaxEntries = 160", hp)
        self.assertIn("build_dev_hit_plan_cuda", hp)
        self.assertIn("build_dev_hit_plan_and_signal_cuda", hp)
        self.assertIn("ws_wait_and_reset_cuda", hp)
        self.assertIn("ws_signal_done_cuda", hp)
        self.assertIn("build_host_hit_plan_ref", hp)
        self.assertIn("dev_hit_plan.cu", cm)
        self.assertIn("ws_wait_and_reset_cuda", cu)
        self.assertIn("ws_signal_done_cuda", cu)

    def test_pure_d3_no_retired_m9c_dead_code(self) -> None:
        comp_h = read("engine/include/hydragen/composition.hpp")
        comp_c = read("engine/src/hydragen/composition.cpp")
        for sym in ("ws_worker_", "add_batch_memop", "CU_STREAM_MEM_OP_WAIT_VALUE_32"):
            self.assertNotIn(sym, comp_h, f"retired M9-C symbol {sym} must not exist in composition.hpp")
            self.assertNotIn(sym, comp_c, f"retired M9-C symbol {sym} must not exist in composition.cpp")

    def test_five_preflight_invariants(self) -> None:
        comp_h = read("engine/include/hydragen/composition.hpp")
        comp_c = read("engine/src/hydragen/composition.cpp")
        serve = read("engine/src/hydragen/hydragen_serve.cpp")

        # Catch #1: n_visits_ and visit_phys_ used in whole-step graph.
        self.assertIn("const int V = (int) n_visits_;", comp_c)
        self.assertIn("visit_phys_[(size_t) l]", comp_c)
        self.assertIn("(size_t) (n_visits_ + 1) * sizeof(uint32_t)", comp_c)
        self.assertIn("(size_t) n_visits_ * (size_t) MT_ * (size_t) K * sizeof(int32_t)", comp_c)

        # Catch #2: g.n_ff_shexp vs g.n_ff.
        self.assertIn("NFF_EXP = g.n_ff, NFF_SH = g.n_ff_shexp", comp_c)
        self.assertIn("native_expert_layout(fmt.gu_type, fmt.d_type, N, NFF_EXP)", comp_c)
        self.assertIn("NFF_SH, (void*) sh_stream_", comp_c)

        # Catch #3: !g.has_hyper_connections() and g.has_indexer() && sh_.idx_block > 0.
        self.assertIn("if (!g.has_hyper_connections())", comp_c)
        self.assertIn("if (taps_on_ && (!g.has_hyper_connections() || tap_ref_mode_ != 0)) return true;", comp_c)
        self.assertIn("if (g.has_indexer() && sh_.idx_block > 0)", comp_c)

        # Catch #4: M12-B LoRA inside D3 whole-step graph.
        self.assertIn("mix((lora_ && lora_->active()) ? 1ull : 0ull);", comp_c)
        self.assertIn("has_sh_lora", comp_c)
        self.assertIn("has_moe_lora", comp_c)
        self.assertIn("sk::add_inplace(bo_, moe_lora_out_dev_, (int64_t) n * N, (void*) s);", comp_c)

        # Catch #5: allow_whole_step_graph = false on ping-pong lane B (hook_b).
        self.assertIn("bool allow_whole_step_graph = true;", comp_h)
        self.assertIn("bc.allow_whole_step_graph = false;", serve)

    def test_m7a_and_bulk_prefill_and_serve_wiring(self) -> None:
        comp_h = read("engine/include/hydragen/composition.hpp")
        comp_c = read("engine/src/hydragen/composition.cpp")
        bp = read("engine/src/hydragen/bulk_prefill.cpp")
        serve = read("engine/src/hydragen/hydragen_serve.cpp")

        self.assertIn("bool m7a_fused_hits_eligible(", comp_h)
        self.assertIn("bool m7a_all_hit_combine_eligible(", comp_h)
        self.assertIn("m7a_fast_combine_ = v2_resolve_high_vram_fastpath(", comp_c)
        self.assertIn("ws_sm_wait_ = cfg_.allow_whole_step_graph &&", comp_c)
        self.assertIn("all_hit_combine_layers", comp_h)
        self.assertIn("fused_t1_combine_layers", comp_h)
        self.assertEqual(bp.count("|| whole_step_graph_"), 6, "expected 6 res_dirty_ guards in bulk_prefill.cpp")
        self.assertEqual(serve.count("E.hook.try_run_whole_step("), 2,
                         "expected 2 solo try_run_whole_step sites in hydragen_serve.cpp")
        self.assertIn("hydragen serve whole_step:", serve)
        self.assertIn("hydragen serve m7a:", serve)

    def test_lora_multitarget_and_transposed_moe(self) -> None:
        la_h = read("engine/include/hydragen/lora_adapter.hpp")
        la_c = read("engine/src/hydragen/lora_adapter.cpp")
        lk = read("engine/src/hydragen/lora_kernels.cu")
        comp_c = read("engine/src/hydragen/composition.cpp")
        bp = read("engine/src/hydragen/bulk_prefill.cpp")

        self.assertIn("struct LoraDenseTarget", la_h)
        self.assertIn("dense_multi_add_f32", la_h)
        self.assertIn("dense_multi_add_f16in", la_h)
        self.assertIn("B_T", la_c)
        self.assertIn("k_lora_multi_a", lk)
        self.assertIn("k_lora_multi_b_add_vec4_f32", lk)
        self.assertNotIn("k_lora_fused_ab", lk)
        self.assertIn("k_lora_moe_b_vec4_f32", lk)
        self.assertIn("3 * (size_t) MT_ * (size_t) rmax", comp_c)
        self.assertIn("3 * (int64_t) sk::kVerifyMaxT", bp)
        self.assertIn("gdn_lora_batch", comp_c)
        self.assertIn("qsa_lora_batch", comp_c)
        self.assertGreaterEqual(comp_c.count("lora_k::dense_multi_add_f32("), 4)
        self.assertIn("lora_k::dense_multi_add_f32(", bp)

    def test_unit_test_registered_and_version_untouched(self) -> None:
        ut = read("engine/src/hydragen/hydragen_v2_core_test.cpp")
        self.assertIn("static void test_m15_high_vram_and_fused_lora()", ut)
        self.assertIn("test_m15_high_vram_and_fused_lora();", ut)
        self.assertIn('std::string(HYDRAGEN_VERSION) == "0.3.6"', ut)

    def test_m15_files_hygiene_scoped(self) -> None:
        import subprocess
        cjk_re = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")
        forbidden_tokens = tuple("".join(p) for p in (
            ("ms", "0" + "1"), ("model", "server"), ("baz" + "zite"), ("chung", ".", "lan"),
            ("thirteen", "th" + "d"), ("Users", "/", "thirt"), ("192", ".", "168", ".", "7", "."),
            ("/var", "/", "tmp"), ("/", "home", "/"), (":", "80" + "80"), ("C", ":", "\\"),
        ))
        host_token_re = re.compile("|".join(re.escape(t) for t in forbidden_tokens), re.IGNORECASE)
        base = "f8df32a1"
        diff = subprocess.check_output(
            ["git", "diff", "-U0", base, "--", *M15_FILES],
            cwd=REPO,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        added = [ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
        # Also include untracked new M15 files when running before commit.
        for rel in ("engine/serve/test_v040_m15_highvram_lora.py", "docs/reports/report-m15-highvram-and-lora.md"):
            p = REPO / rel
            if p.exists():
                added.extend(p.read_text(encoding="utf-8").splitlines())
        text = "\n".join(added)
        self.assertIsNone(cjk_re.search(text), "CJK character found in M15 added lines")
        hit = host_token_re.search(text)
        self.assertIsNone(hit, f"forbidden host/identity token found in M15 added lines: {hit.group(0) if hit else ''}")


if __name__ == "__main__":
    unittest.main()
