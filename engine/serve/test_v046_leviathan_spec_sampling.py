#!/usr/bin/env python3
"""Offline contract tests for HydraGen Stage C2 (T > 0 Leviathan/Chen stochastic speculative sampling).

Pure ASCII, unittest-only, zero GPU/build/network dependencies.
"""
from __future__ import annotations

import math
import random
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestV046LeviathanSpecSamplingContracts(unittest.TestCase):
    def test_g1_g5_g8_kernel_and_header_frozen(self) -> None:
        hdr = (REPO_ROOT / "engine/include/strata/kernels/dflash2.hpp").read_text(encoding="utf-8")
        cu = (REPO_ROOT / "engine/src/kernels/cuda/dflash2.cu").read_text(encoding="utf-8")
        self.assertIn(
            "void df2_select(const float* hp, const float* unary, const int32_t* tok, "
            "const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,\n"
            "                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, "
            "void* stream, bool cb_q4 = false);",
            hdr,
        )
        self.assertIn("void df2_select_sampled(", hdr)
        self.assertIn("void df2_select_sampled(", cu)
        self.assertIn("if (!(temp > 0.0f))", cu)
        self.assertIn("out_prob[i] = 1.0f / z_raw;", cu)

    def test_g6_mapped_output_widened_and_poisoned(self) -> None:
        cpp = (REPO_ROOT / "engine/src/hydragen/dflash2_drafter.cpp").read_text(encoding="utf-8")
        self.assertIn("mapped(512 * 4, &hd, &dd)", cpp)
        self.assertNotIn("mapped(64 * 4, &hd, &dd)", cpp)
        self.assertIn("out_cand_tok_ = (int32_t*) dd + 32;", cpp)
        self.assertIn("out_cand_q_ = (float*) dd + 160;", cpp)
        self.assertIn("ct[j] = -1;", cpp)
        self.assertIn("cq[j] = 0.0f;", cpp)
        self.assertIn("sk::df2_select_sampled(", cpp)

    def test_g7_kill_switch_in_hg_env_and_serve(self) -> None:
        env = (REPO_ROOT / "engine/include/hydragen/hg_env.hpp").read_text(encoding="utf-8")
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        self.assertIn('inline bool hg_spec_sampling_on() { return hg_env_bool("HG_SPEC_SAMPLING", true); }', env)
        self.assertGreaterEqual(serve.count("hg_spec_sampling_on()"), 3)

    def test_g10_g10b_step_dist_and_frozen_draft_finish(self) -> None:
        hdr = (REPO_ROOT / "engine/include/hydragen/drafter_adapter.hpp").read_text(encoding="utf-8")
        self.assertIn("struct DraftSampling {", hdr)
        self.assertIn("struct DraftStepDist {", hdr)
        self.assertIn("virtual const DraftStepDist* step_dist(int64_t stream_id, int step) const", hdr)
        self.assertIn(
            "virtual int64_t draft_finish(int64_t stream_id, int32_t* out_ids, float* out_probs, "
            "int64_t out_cap,\n                                 std::string& err) = 0;",
            hdr,
        )

    def test_g12_dflash2_adapter_snapshots_per_stream(self) -> None:
        cpp = (REPO_ROOT / "engine/src/hydragen/dflash2_adapter.cpp").read_text(encoding="utf-8")
        self.assertIn("std::unordered_map<int64_t, StreamDist> step_dists;", cpp)
        self.assertIn("impl_->step_dists.erase(stream_id);", cpp)
        self.assertIn("impl_->step_dists.clear();", cpp)
        self.assertIn("const DraftStepDist* Dflash2Adapter::step_dist(", cpp)

    def test_g13_hybrid_guard_and_zero_q_fallback(self) -> None:
        hyb = (REPO_ROOT / "engine/src/hydragen/hybrid_drafter_adapter.cpp").read_text(encoding="utf-8")
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        self.assertIn("if (st.source != RoundSource::kNeural) return nullptr;", hyb)
        self.assertIn("if (st.chained_len > 0 && step >= st.neural_prefix_len) return nullptr;", hyb)
        start = serve.index("int32_t verify_spec_step(")
        body = serve[start:serve.index("void fill_draft_sampling(", start)]
        self.assertIn("if (q_d <= 0.0) q_det = true;", body)
        self.assertIn("if (q_det) q_d = 1.0;", body)
        self.assertNotIn("1e-12", body)

    def test_g3_draft_rng_isolation_and_four_launch_sites(self) -> None:
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        self.assertIn("std::mt19937_64 draft_rng;", serve)
        self.assertEqual(serve.count("fill_draft_sampling("), 5)  # 1 def + 4 call sites
        self.assertIn("r.draft_rng.seed(", serve)
        self.assertIn("ar.draft_rng.seed(", serve)

    def test_g9_isotonic_pav_and_min_conf_split(self) -> None:
        ah = (REPO_ROOT / "engine/include/hydragen/drafter_adapter.hpp").read_text(encoding="utf-8")
        ac = (REPO_ROOT / "engine/src/hydragen/drafter_adapter.cpp").read_text(encoding="utf-8")
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        self.assertIn("float calibrate_prob(float raw) const;", ah)
        self.assertIn("void DraftConfAutotuner::rebuild_isotonic()", ac)
        self.assertIn("std::clamp((float) (blk[k].h / blk[k].w), 0.02f, 0.99f)", ac)
        self.assertIn("E.conf_tuner.calibrate_prob(p[j])", serve)
        self.assertIn("E.conf_tuner.calibrate_prob((float) prob[i][j])", serve)
        self.assertGreaterEqual(serve.count("set_min_conf(0.0f)"), 3)
        self.assertEqual(serve.count("set_min_conf(cum_nc)"), 0)

    def test_g2_python_reference_leviathan_math(self) -> None:
        p = [0.45, 0.30, 0.15, 0.10]
        q = [0.10, 0.40, 0.35, 0.15]
        expected_acc = sum(min(pi, qi) for pi, qi in zip(p, q))
        rng = random.Random(20261231)
        trials = 20000
        counts = [0] * len(p)
        acc_n = 0
        res = [max(0.0, pi - qi) for pi, qi in zip(p, q)]
        rsum = sum(res)
        for _ in range(trials):
            u = rng.random()
            cdf = 0.0
            d = len(q) - 1
            for i, qi in enumerate(q):
                cdf += qi
                if u < cdf:
                    d = i
                    break
            if rng.random() < min(1.0, p[d] / q[d]):
                counts[d] += 1
                acc_n += 1
            else:
                pick = rng.random() * rsum
                c = 0.0
                out = len(p) - 1
                for i, ri in enumerate(res):
                    c += ri
                    if c >= pick:
                        out = i
                        break
                counts[out] += 1
        tv = 0.5 * sum(abs(c / trials - pi) for c, pi in zip(counts, p))
        self.assertTrue(math.isfinite(tv) and tv < 0.02)
        self.assertLess(abs(acc_n / trials - expected_acc), 0.02)

    def test_off_limits_version_unchanged(self) -> None:
        cm = (REPO_ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('set(HYDRAGEN_VERSION "0.4.5")', cm)


if __name__ == "__main__":
    unittest.main()
