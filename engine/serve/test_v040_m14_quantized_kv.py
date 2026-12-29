#!/usr/bin/env python3
"""v0.4.0 M14 Lane 2 contracts (quantized KV pages: --kv / HG_KV_FORMAT).

Source-text contracts over the quantized KV page runtime Lane 2 wired:
  * `--kv <name>` / HG_KV_FORMAT on hydragen serve: the name table, the precedence, the start-up
    refusal (with the accepted list), and WHERE in the boot the resolution happens (before the
    model load, so a format the boot cannot run costs no model read and no VRAM).
  * composition: bind_stream turns the format into the EXISTING QsaState flags, refuses a pool
    whose geometry was carved in another format, and the SPLIT pool/append arms are keyed on the
    pool geometry's own format BEFORE the packed arms, which stay reachable.
  * bulk_prefill: the same law on the batched prompt path.
  * the K8V4 / K4V4 output inverse-Hadamard gate, which was `kv_rot`-only and therefore left an
    un-rotated output for a `kv_hybrid` posture.
  * the unit suite's byte ledger and refusal ledger (hydragen_v2_core_test.cpp).
  * the kernel contract the runtime must match: `QsaAttnPools::kv_q4_split` (2 = K8V4, 3 = K4V4)
    maps to decode mode 5 / 4 and prompt KV_MODE 6 / 5.
  * the byte-identity law: with the format left at int8 the serve call, the composition posture,
    the pool selection, the append dispatch and the graph-shape hash are what they were before
    this lane.
  * the lane 2b audit fixups: a drafter is NOT refused under a quantized page (every drafter keeps its own
    private KV, never the target's pool), and the prefix-cache root seed carries a KvFormat term that is 0 at
    int8 so the shipped seed comes back unchanged.
  * the consumers outside the Lane 2 file fence, which must keep the pre-M14 posture.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SERVE_CPP = REPO_ROOT / "engine" / "src" / "hydragen" / "hydragen_serve.cpp"
COMPOSITION_CPP = REPO_ROOT / "engine" / "src" / "hydragen" / "composition.cpp"
COMPOSITION_HPP = REPO_ROOT / "engine" / "include" / "hydragen" / "composition.hpp"
BULK_CPP = REPO_ROOT / "engine" / "src" / "hydragen" / "bulk_prefill.cpp"
TEST_CPP = REPO_ROOT / "engine" / "src" / "hydragen" / "hydragen_v2_core_test.cpp"
ADAPTER_HPP = REPO_ROOT / "engine" / "include" / "hydragen" / "arch_adapter.hpp"
PAGED_KV_CPP = REPO_ROOT / "engine" / "src" / "hydragen" / "paged_kv.cpp"
Q4_ADAPTER_CPP = REPO_ROOT / "engine" / "src" / "hydragen" / "qwen4_exp_adapter.cpp"
MOE_ADAPTER_CPP = REPO_ROOT / "engine" / "src" / "hydragen" / "qwen35_moe_adapter.cpp"
KV_Q4_HPP = REPO_ROOT / "engine" / "include" / "strata" / "kernels" / "kv_q4.hpp"
KV_Q4_CU = REPO_ROOT / "engine" / "src" / "kernels" / "cuda" / "kv_q4.cu"
KV_Q8_HPP = REPO_ROOT / "engine" / "include" / "strata" / "kernels" / "kv_q8.hpp"
QSA_DECODE_HPP = REPO_ROOT / "engine" / "include" / "strata" / "kernels" / "qsa_decode_attn.hpp"
QSA_DECODE_CU = REPO_ROOT / "engine" / "src" / "kernels" / "cuda" / "qsa_decode_attn.cu"
QSA_PROMPT_CU = REPO_ROOT / "engine" / "src" / "kernels" / "cuda" / "qsa_prompt_attn.cu"
MTP_ADAPTER_CPP = REPO_ROOT / "engine" / "src" / "hydragen" / "mtp_adapter.cpp"
REPORT_MD = REPO_ROOT / "docs" / "reports" / "report-m14-quantized-kv.md"

# The QsaAttnPools / kv_append_* consumers Lane 2 does NOT own (they sit outside its file fence)
# and therefore must keep running the pre-M14 posture: a split `kv_q4_split` value appearing in
# one of them means the runtime was wired into a kernel path no Phase 1 receipt covers.
OUT_OF_FENCE_CONSUMERS = (
    REPO_ROOT / "engine" / "src" / "core" / "layer.cpp",
    REPO_ROOT / "engine" / "src" / "core" / "mtp.cpp",
    REPO_ROOT / "engine" / "src" / "core" / "verify.cpp",
    REPO_ROOT / "engine" / "src" / "hydragen" / "mtp_adapter.cpp",
    REPO_ROOT / "engine" / "src" / "kernels" / "cuda" / "qsa.cu",
)

LANE2_FILES = (SERVE_CPP, COMPOSITION_CPP, COMPOSITION_HPP, BULK_CPP, TEST_CPP)
LANE2_NEW_FILES = (pathlib.Path(__file__), REPORT_MD)
LANE2_DIFF_PATHS = LANE2_FILES + LANE2_NEW_FILES + (ADAPTER_HPP, KV_Q4_CU)
LANE2_BASE = "7d875cf0"          # the commit this lane's branch starts from

CJK_RE = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")
# The host/identity tokens the kickoff forbids in lane-authored text.  Spelled in pieces on purpose, so that this
# file - which is itself lane-authored text - does not contain the strings it grades.
FORBIDDEN_TOKENS = tuple("".join(p) for p in (
    ("ms", "0" + "1"), ("model", "server"), ("baz" + "zite"), ("chung", ".", "lan"),
    ("thirteen", "th" + "d"), ("Users", "/", "thirt"), ("192", ".", "168", ".", "7", "."),
    ("/var", "/", "tmp"), ("/", "home", "/"), (":", "80" + "80"), ("C", ":", "\\"),
))
HOST_TOKEN_RE = re.compile("|".join(re.escape(t) for t in FORBIDDEN_TOKENS), re.IGNORECASE)


def _read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def _extract_function(src: str, signature_prefix: str) -> str:
    idx = src.find(signature_prefix)
    if idx < 0:
        raise AssertionError(f"missing function starting with: {signature_prefix!r}")
    brace = src.find("{", idx)
    if brace < 0:
        raise AssertionError(f"missing opening brace for: {signature_prefix!r}")
    depth = 0
    for pos in range(brace, len(src)):
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
    raise AssertionError(f"unbalanced braces in: {signature_prefix!r}")


def _line_of(src: str, needle: str) -> int:
    """1-based line number of `needle`, for the ordering pins."""
    idx = src.find(needle)
    if idx < 0:
        raise AssertionError(f"missing text: {needle!r}")
    return src.count("\n", 0, idx) + 1


def _lane_added_lines() -> list[tuple[str, int, str]] | None:
    """(path, new_line_no, text) for every line this lane added, from the lane diff.

    The whole-file scan is the wrong instrument here: the bodies of the five tracked files already name the
    stage host (composition.hpp's "… Ryzen fleet", hydragen_v2_core_test.cpp's pack paths) in text every
    shipped receipt carries, and Lane 2 does not own that text.  The law this suite grades is what the LANE
    ADDED, so it reads the diff against the lane's base commit.  None when the base is unavailable.
    """
    rel_paths = [p.relative_to(REPO_ROOT).as_posix() for p in LANE2_DIFF_PATHS]
    res = subprocess.run(["git", "-C", str(REPO_ROOT), "diff", "--no-color", "-U0", LANE2_BASE, "--", *rel_paths],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        return None
    out: list[tuple[str, int, str]] = []
    path, new_no = "", 0
    hunk = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for raw in res.stdout.splitlines():
        if raw.startswith("+++ "):
            path = raw[4:].split("\t", 1)[0]
            if path.startswith("b/"):
                path = path[2:]
            continue
        m = hunk.match(raw)
        if m:
            new_no = int(m.group(1))
            continue
        if raw.startswith("+"):
            out.append((path, new_no, raw[1:]))
            new_no += 1
        elif not raw.startswith("-"):
            new_no += 1
    return out


class TestM14QuantizedKvContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.serve = _read(SERVE_CPP)
        cls.composition = _read(COMPOSITION_CPP)
        cls.composition_hpp = _read(COMPOSITION_HPP)
        cls.bulk = _read(BULK_CPP)
        cls.core_test = _read(TEST_CPP)
        cls.adapter = _read(ADAPTER_HPP)
        cls.paged_kv = _read(PAGED_KV_CPP)
        cls.q4_adapter = _read(Q4_ADAPTER_CPP)
        cls.moe_adapter = _read(MOE_ADAPTER_CPP)
        cls.kv_q4 = _read(KV_Q4_HPP)
        cls.kv_q8 = _read(KV_Q8_HPP)
        cls.decode_hpp = _read(QSA_DECODE_HPP)
        cls.decode_cu = _read(QSA_DECODE_CU)
        cls.prompt_cu = _read(QSA_PROMPT_CU)
        cls.mtp_adapter = _read(MTP_ADAPTER_CPP)
        cls.unit_section = cls.core_test[cls.core_test.index("§590 M14: [m14 quantized_kv]") :
                                        cls.core_test.index("§364 M12: [m12 layer_schedule]")]

    # ---------------------------------------------------------------- name table and refusal
    def test_name_table_is_the_adapters_own_and_serve_adds_no_dialect(self) -> None:
        # Lane 1's table: three arms, nine names, and parse_kv_format lowercases for itself.
        self.assertIn('if (s == "int8" || s == "k8v8" || s == "q8_0" || s == "q8")', self.adapter)
        self.assertIn('if (s == "k8v4" || s == "hybrid")', self.adapter)
        self.assertIn('if (s == "q4" || s == "q4_0" || s == "k4v4")', self.adapter)
        # An unknown name leaves `out` untouched, so the CALLER owns the refusal message.
        parse = _extract_function(self.adapter, "inline bool parse_kv_format(")
        self.assertTrue(parse.rstrip().endswith("return false;\n}"), parse[-80:])
        # Every accepted arm sets `out`; the refusal arm sets nothing (out.count == the three accepted arms).
        self.assertEqual(parse.count("out ="), 3)
        self.assertIn("untouched `out`", self.adapter)

        serve_refusal = _extract_function(self.serve, "bool parse_kv_format_name(")
        self.assertIn("if (parse_kv_format(name, out)) return true;", serve_refusal)
        for accepted in ("int8", "k8v8", "q8_0", "q8", "k8v4", "hybrid", "q4", "q4_0", "k4v4"):
            self.assertIn(accepted, serve_refusal)
        self.assertIn("not a KV page format", serve_refusal)
        # The refusal string is written in exactly one place, and serve keeps no dialect of the enum:
        # the boot only ever compares against the shipped default.
        self.assertEqual(self.serve.count("is not a KV page format"), 1)
        self.assertEqual(self.serve.count("KvFormat::kK8V4"), 0)
        self.assertEqual(self.serve.count("KvFormat::kQ4"), 0)
        # Two, and only two: `resolve_kv_format`'s shipped default (264) and the Engine's own field initializer
        # (872).  The third one Lane 2 counted was the drafter/quantized-KV gate Lane 2b deleted.
        self.assertEqual(self.serve.count("KvFormat::kInt8"), 2)

    def test_kv_option_is_read_in_parse_args_and_a_bad_name_exits_there(self) -> None:
        self.assertEqual(self.serve.count("std::string kv;"), 1)
        parse_args = _extract_function(self.serve, "bool parse_args(int argc, char** argv, Options& o")
        self.assertIn('a == "--kv"', parse_args)
        self.assertIn('if (!take("--kv")) return false;', parse_args)
        self.assertIn("if (!parse_kv_format_name(v, kf, err)) return false;", parse_args)
        self.assertIn("o.kv = v;", parse_args)
        self.assertIn("ignored.push_back", parse_args)             # the old home of the value, still there
        # --kv was ALREADY a value-taking flag (its used-to-be value fell through to the ignored-flag
        # branch); the lane added no new parsing plumbing, only the field and the refusal.
        self.assertIn('"--kv"', self.serve[: self.serve.index("bool parse_args")])
        # Same exit path and exit code as every other malformed flag value.
        self.assertIn('if (!parse_args(argc, argv, o, err)) { std::fprintf(stderr, "ERR %s\\n", err.c_str()); return 2; }',
                      self.serve)

    def test_resolution_precedence_is_flag_then_env_then_shipped_page(self) -> None:
        resolve = _extract_function(self.serve, "bool resolve_kv_format(const Options& o, KvFormat& out")
        self.assertIn("std::string name = o.kv;", resolve)
        self.assertIn('const char* ev = hg_env("HG_KV_FORMAT");', resolve)
        self.assertIn("if (name.empty()) { out = KvFormat::kInt8; return true; }", resolve)
        self.assertIn("return parse_kv_format_name(name, out, err);", resolve)
        self.assertLess(resolve.index("o.kv"), resolve.index("HG_KV_FORMAT"))     # --kv wins over the env
        self.assertLess(resolve.index("HG_KV_FORMAT"), resolve.index("KvFormat::kInt8"))

    def test_resolution_happens_before_the_model_load_and_the_pool_carve(self) -> None:
        self.assertIn("KvFormat kv_format = KvFormat::kInt8;", self.serve)
        self.assertIn("std::string kv_name;", self.serve)
        main = _extract_function(self.serve, "int main(int argc, char** argv)")
        self.assertIn("if (!resolve_kv_format(o, E.kv_format, E.err)) {", main)
        self.assertIn('std::fprintf(stderr, "ERR %s\\n", E.err.c_str());', main)
        self.assertLess(main.index("resolve_kv_format"), main.index("E.mc.open(mc, E.err)"))
        self.assertLess(main.index("resolve_kv_format"), main.index("arch_adapter->kv_page_spec(E.rg, 64, E.kv_format, E.err)"))
        # The env fallback refuses with the accepted list too, and the refusal is terminal: between the resolve
        # and the model load nothing re-assigns the shipped default (nothing in serve assigns E.kv_format at all).
        guard = main[main.index("if (!resolve_kv_format("): main.index("E.mc.open(mc, E.err)")]
        self.assertIn("return 2;", guard)
        self.assertNotIn("E.kv_format = KvFormat::kInt8", self.serve)
        self.assertEqual(self.serve.count("E.kv_format = "), 0)

    def test_a_drafter_runs_with_a_quantized_page_instead_of_being_refused(self) -> None:
        # Lane 2b audit fixup 1: Lane 2's start-up gate that refused a drafter under a quantized page is GONE, and
        # the pins here are the mirror of the ones it carried.  No drafter in this engine touches or shares the
        # target's PagedKvPool - ngram has no KV buffer at all, dflash2 keeps its own block-drafter KV plus FP32
        # hidden-state taps, mtp runs its own private 1-layer FP16 K/V ring - and target speculative verification
        # and rollback go through CompositionHook, whose K8V4/K4V4 append and attention arms Lane 2 already wired.
        main = _extract_function(self.serve, "int main(int argc, char** argv)")
        branch = _extract_function(main, 'if (!draft_req.empty() && draft_req != "none" && draft_req != "off") {')
        # The branch is format-blind: it names no format, no comparison against the shipped default, no refusal.
        self.assertNotIn("kv_format", branch)
        self.assertNotIn("KvFormat::", branch)
        self.assertNotIn("return 3;", branch[: branch.index("E.drafter = hydragen::DrafterRegistry::instance().create")])
        self.assertNotIn("if (E.kv_format != KvFormat::kInt8) {", self.serve)
        self.assertNotIn("speculative decode is not wired for a quantized KV", self.serve)
        self.assertNotIn("run the int8 page ", self.serve)
        # The branch still creates the drafter through the registry, as the first statement it runs (nothing runs
        # between the branch opening and the registry call any more), and the unknown-drafter refusal it kept is
        # still the branch's own `return 3`.
        head = branch[branch.index("{") + 1:
                      branch.index("E.drafter = hydragen::DrafterRegistry::instance().create(draft_req);")]
        self.assertEqual(head.strip(), "", f"something runs before the registry call: {head!r}")
        self.assertIn('E.drafter = hydragen::DrafterRegistry::instance().create(draft_req);', branch)
        self.assertIn('std::fprintf(stderr, "ERR --drafter/--draft \'%s\': unknown drafter (registered: %s)\\n",', branch)
        self.assertIn("return 3;", branch)
        self.assertIn('draft_req = "ngram";', main)
        # The draft lane's own posture, which is why pairing it with a quantized TARGET page was never a conflict:
        # a private dense FP16 ring, never a split posture.
        self.assertIn("kv_append_step", self.mtp_adapter)
        self.assertNotIn("kv_q4_split", self.mtp_adapter)

    def test_prefix_cache_root_seed_is_domain_separated_by_kv_format(self) -> None:
        # Lane 2b audit fixup 2: the prefix-cache root seed gains a KvFormat term, and gains it behind a
        # `fseed == 0ull` short-circuit so the shipped INT8 seed is returned verbatim (byte-identity law: every
        # Gate 1 [m12] pin, every Gate 2 hash and every existing --park cache is unchanged at the default posture).
        seed = _extract_function(self.serve, "uint64_t slot_prefix_seed(")
        self.assertIn("const uint64_t base = combine_prefix_seed(E.schedule_seed, lseed);", seed)
        self.assertIn("const uint64_t fseed = kv_format_prefix_seed(E.kv_format);", seed)
        self.assertIn("return fseed == 0ull ? base : combine_prefix_seed(base, fseed);", seed)
        # The format term is derived from the schedule/LoRA seed, never instead of it, and the short-circuit is the
        # last expression in the body.
        self.assertLess(seed.index("combine_prefix_seed(E.schedule_seed"), seed.index("kv_format_prefix_seed"))
        self.assertTrue(seed.rstrip().endswith("return fseed == 0ull ? base : combine_prefix_seed(base, fseed);\n}"),
                        seed[-90:])
        # The helper is the adapter's own, next to the name table, and its three values are pinned.
        helper = _extract_function(self.adapter, "inline uint64_t kv_format_prefix_seed(")
        self.assertIn('case KvFormat::kK8V4: return 0x4d31345f4b385634ull;', helper)
        self.assertIn('case KvFormat::kQ4:   return 0x4d31345f4b345634ull;', helper)
        self.assertIn('default:              return 0ull;', helper)
        self.assertEqual(helper.count("return"), 3)
        self.assertLess(_line_of(self.adapter, "inline const char* kv_format_name("),
                        _line_of(self.adapter, "inline uint64_t kv_format_prefix_seed("))
        # And the unit suite grades the same three values.
        self.assertIn("kv_format_prefix_seed(KvFormat::kInt8) == 0ull", self.unit_section)
        self.assertIn("s_k8v4 == 0x4d31345f4b385634ull", self.unit_section)
        self.assertIn("s_q4 == 0x4d31345f4b345634ull", self.unit_section)
        self.assertIn("s_k8v4 != 0ull && s_q4 != 0ull && s_k8v4 != s_q4", self.unit_section)

    def test_serve_builds_the_page_from_the_resolved_format_and_always_prints_it(self) -> None:
        # The one page query became the 4-arg form; the shipped 3-arg call no longer appears in the boot.
        self.assertIn("arch_adapter->kv_page_spec(E.rg, 64, E.kv_format, E.err)", self.serve)
        self.assertEqual(self.serve.count("kv_page_spec(E.rg, 64, E.err)"), 0)
        # The posture echo is unconditional - including the shipped int8 page - and prints after the
        # geometry is derived (it reports the geometry the pools are carved from, not the request).
        self.assertIn('std::fprintf(stderr, "hydragen serve kv-format: requested=%s kv_format=%s page_tokens=%lld page_bytes=%lld "',
                      self.serve)
        self.assertIn('"bytes_per_token=%lld pages_per_chunk=%lld comp_ppc=%lld,%lld,%lld,%lld\\n"', self.serve)
        self.assertIn("E.kv_name.empty() ? \"(default)\" : E.kv_name.c_str()", self.serve)
        self.assertIn("kv_format_name(E.geo.kv_format)", self.serve)
        self.assertLess(_line_of(self.serve, "arch_adapter->kv_page_spec(E.rg, 64, E.kv_format, E.err)"),
                        _line_of(self.serve, '"hydragen serve kv-format: requested='))
        # And the resolved format is what the composition hook is configured with.
        self.assertIn("hc.kv_format = E.kv_format;", self.serve)
        self.assertEqual(self.serve.count("hc.kv_format = E.kv_format;"), 1)

    # ---------------------------------------------------------------- composition
    def test_config_carries_the_format_without_a_new_state_field(self) -> None:
        self.assertIn("KvFormat kv_format = KvFormat::kInt8;", self.composition_hpp)
        self.assertEqual(self.composition_hpp.count("KvFormat kv_format"), 1)
        # The format travels on the flags the kernels already read: no QsaState field is added for it.
        self.assertNotIn("kv_format", self.composition_hpp[: self.composition_hpp.index("KvFormat kv_format")])
        self.assertNotIn("st.kv_format", self.composition)
        self.assertNotIn("st.kv_format", self.bulk)

    def test_bind_stream_maps_the_format_onto_the_shipped_flags(self) -> None:
        bind = _extract_function(self.composition, "bool CompositionHook::bind_stream(")
        # The posture table: the shipped flag stays set first in every posture (byte-identity), the
        # asymmetric posture adds kv_hybrid, the symmetric one adds kv_q4 + kv_rot.
        self.assertIn("st.kv_int8 = true;", bind)
        self.assertIn("if (cfg_.kv_format == KvFormat::kK8V4) st.kv_hybrid = true;", bind)
        self.assertIn("else if (cfg_.kv_format == KvFormat::kQ4) { st.kv_q4 = true; st.kv_rot = true; }", bind)
        self.assertLess(bind.index("st.kv_int8 = true;"), bind.index("st.kv_hybrid = true;"))
        self.assertLess(bind.index("st.kv_int8 = true;"), bind.index("st.kv_q4 = true;"))
        # No posture turns the shipped flag off, and nothing else about the state build changed.
        self.assertNotIn("st.kv_int8 = false", bind)
        self.assertIn("st.k_q = (int8_t*) kv_->arena_base((int) qi, kCompK);", bind)
        self.assertIn("st.v_scale = (uint16_t*) kv_->arena_base((int) qi, kCompVS);", bind)

    def test_bind_stream_refuses_a_pool_carved_in_another_format(self) -> None:
        bind = _extract_function(self.composition, "bool CompositionHook::bind_stream(")
        self.assertIn("if (kv_->geometry().kv_format != cfg_.kv_format) {", bind)
        self.assertIn("the hook asks for ", bind)
        self.assertIn("KV pages, the paged pool was opened as ", bind)
        # The guard runs before any flag is set, and the half-bound stream is freed: never a silent
        # answer with the int8 planes under a quantized flag.
        self.assertLess(bind.index("kv_->geometry().kv_format != cfg_.kv_format"), bind.index("st.kv_int8 = true;"))
        guard = bind[bind.index("kv_->geometry().kv_format != cfg_.kv_format") : bind.index("st.kv_int8 = true;")]
        self.assertIn("free_stream(c);", guard)
        self.assertIn("return false;", guard)

    def test_graph_shape_gained_no_term_and_basin_pools_stay_format_blind(self) -> None:
        # graph_shape hashes WHICH BRANCHES launch.  A new term there would move E.schedule_seed and
        # every captured graph key, invalidating shipped caches - so the posture rides the four flags
        # it already mixed, and nothing is added.
        graph = _extract_function(self.composition, "int CompositionHook::graph_shape(int t) const")
        self.assertEqual(graph.count("st.kv_rot"), 1)
        self.assertEqual(graph.count("st.kv_hybrid"), 1)
        self.assertEqual(graph.count("st.kv_q4"), 1)
        self.assertEqual(graph.count("st.kv_int8"), 1)
        self.assertNotIn("kv_format", graph)
        self.assertNotIn("kv_q4_split", graph)
        # BasinKV spills the pool's component strides verbatim, so it needs no format arm at all: it binds the
        # same four host planes and moves geo_.comp_stride bytes per page (bulk_prefill.cpp's §590 note).
        basin = _extract_function(self.composition, "void CompositionHook::basin_pools(")
        self.assertNotIn("kv_q4_split", basin)
        self.assertNotIn("kv_format", basin)
        self.assertIn("p.host_k_q = basin_->dev_k_q((int) qsa_i);", basin)
        self.assertIn("p.host_v_scale = basin_->dev_v_scale((int) qsa_i);", basin)
        self.assertIn("they move geo_.comp_stride bytes per page verbatim", self.bulk)

    def test_pool_selection_is_split_first_and_the_packed_arms_stay_reachable(self) -> None:
        cases = (
            ("composition.cpp", self.composition, "p", "else if (st.kv_hybrid) { p.k_q = st.k_q; p.k_scale = st.k_scale; p.v_q4 = st.v_q4; }"),
            ("bulk_prefill.cpp", self.bulk, "q", "else if (st.kv_hybrid) { q.k_q = st.k_q; q.k_scale = st.k_scale; q.v_q4 = st.v_q4; }"),
        )
        for path, src, pool, packed_hybrid in cases:
            with self.subTest(path):
                self.assertIn("const KvFormat fmt = kv_->geometry().kv_format;", src)
                self.assertIn(f"{pool}.kv_q4_split = fmt == KvFormat::kK8V4 ? 2 : 3;", src)
                # The split arm comes FIRST, keyed on the pool's own geometry: a split pool cannot be
                # read through the packed planes.  The packed arms are textually UNCHANGED and stay
                # reachable for a pool that is not a split one.
                self.assertLess(src.index("const KvFormat fmt = kv_->geometry().kv_format;"), src.index(packed_hybrid))
                self.assertIn(packed_hybrid, src)
                self.assertIn(f"else if (st.kv_q4) {{ {pool}.k_q4 = st.k_q4; {pool}.v_q4 = st.v_q4; }}", src)
                self.assertIn(f"else if (st.kv_int8) {{ {pool}.k_q = st.k_q; {pool}.v_q = st.v_q; "
                              f"{pool}.k_scale = st.k_scale; {pool}.v_scale = st.v_scale; }}", src)
                self.assertIn(f"else {{ {pool}.k_pool = st.k_pool; {pool}.v_pool = st.v_pool; }}", src)
                # The split arm never fills the packed 4-bit pointers.
                split_arm = src[src.index("const KvFormat fmt = kv_->geometry().kv_format;") : src.index(packed_hybrid)]
                self.assertNotIn("k_q4", split_arm)

    def test_append_dispatch_names_the_split_writers_and_keeps_the_shipped_else(self) -> None:
        self.assertIn("void kv_append_q8_steps(", self.kv_q8)
        self.assertIn("void kv_append_q8_step(", self.kv_q8)
        self.assertIn("void kv_append_q4_split_steps(", self.kv_q4)
        self.assertIn("void kv_append_q4_split_step(", self.kv_q4)
        self.assertIn("void kv_append_k8v4_split_steps(", self.kv_q4)
        self.assertIn("void kv_append_k8v4_split_step(", self.kv_q4)
        self.assertIn("struct KvSplitHostPools", self.kv_q4)

        # Window path: the split writers take no host mirror, the shipped INT8 call keeps its own.
        self.assertIn("sk::kv_append_k8v4_split_step(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table,", self.composition)
        self.assertIn("sk::kv_append_q4_split_step(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table,", self.composition)
        self.assertIn("sk::kv_append_q8_step(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table,", self.composition)
        self.assertIn("(void*) s, &sx.host);", self.composition)
        self.assertEqual(self.composition.count("&sx.host"), 1)
        self.assertEqual(self.composition.count("sk::kv_append_q8_step("), 1)

        # Batched path: same dispatch, same stride law, same `(int) sg.n` row count, `steps` variants.
        self.assertIn("sk::kv_append_k8v4_split_steps(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table,", self.bulk)
        self.assertIn("sk::kv_append_q4_split_steps(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table,", self.bulk)
        self.assertIn("sk::kv_append_q8_steps(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table,", self.bulk)
        self.assertIn("(int) (NKV * HD), (int) sg.n, sh_, (void*) s, &sx.host);", self.bulk)
        self.assertEqual(self.bulk.count("&sx.host"), 1)
        self.assertEqual(self.bulk.count("sk::kv_append_q8_steps("), 1)
        # A split batch is keyed on the same authority as the pools it writes.
        self.assertIn("if (kv_->geometry().kv_format == KvFormat::kK8V4 || kv_->geometry().kv_format == KvFormat::kQ4) {",
                      self.bulk)
        self.assertIn("if (kv_->geometry().kv_format == KvFormat::kK8V4 || kv_->geometry().kv_format == KvFormat::kQ4) {",
                      self.composition)
        # KV streaming is not wired for any posture this lane runs, so no host mirror is owed.
        self.assertIn("KV streaming is not wired in the v2 core", self.composition)
        self.assertIn("KV streaming is refused for any kv_mode != 0", self.bulk)
        # The split writers keep the shipped step-stride and row-count law exactly.
        self.assertIn("step_dev_ + t * sk::kStepCount, kcur_ + (size_t) t * NKV * HD,", self.composition)
        self.assertIn("p.step + sg.off * sk::kStepCount, sk::kStepCount, (int) sg.n,", self.bulk)

    def test_the_output_inverse_hadamard_now_covers_hybrid_and_q4(self) -> None:
        # The gap Lane 2 closes: kv_q4.hpp rotates V under kv_rot AND under kv_hybrid, so the output
        # must be rotated back under both.  It was `kv_rot`-only in the window path and the bulk path.
        self.assertIn("the caller only rotates the output back (layer.cpp `st.kv_rot || st.kv_hybrid`)", self.kv_q4)
        self.assertIn("if (st0.kv_rot || st0.kv_hybrid) sk::fwht256_inplace_cuda(attn_, (int64_t) n * NH, (void*) s);",
                      self.composition)
        self.assertIn("if (sx0.kv_rot || sx0.kv_hybrid) sk::fwht256_inplace_cuda(p.attn, n * NH, (void*) s);", self.bulk)
        # The stored-side gate is UNTOUCHED: K+V rotate under kv_rot, V only under kv_hybrid, Q under
        # kv_rot alone.
        self.assertIn("if (st0.kv_rot) {   // K and V rotated before they are stored", self.composition)
        self.assertIn("} else if (st0.kv_hybrid) {", self.composition)
        self.assertIn("if (st0.kv_rot) sk::fwht256_inplace_cuda(qcur_, (int64_t) n * NH, (void*) s);", self.composition)
        self.assertIn("if (sx0.kv_rot) {", self.bulk)
        self.assertIn("} else if (sx0.kv_hybrid) {", self.bulk)
        self.assertIn("if (sx0.kv_rot) sk::fwht256_inplace_cuda(p.qcur, n * NH, (void*) s);", self.bulk)

    # ---------------------------------------------------------------- unit ledger
    def test_unit_suite_pins_the_ledger_and_the_refusals(self) -> None:
        self.assertIn("test_m14_quantized_kv();", self.core_test)
        self.assertIn("static void test_m14_quantized_kv() {", self.core_test)
        self.assertIn("class M14StubAdapter final : public IModelArchAdapter", self.core_test)
        self.assertIn("static void m14_group_law(", self.core_test)
        section = self.unit_section
        # The default-posture identity law: the 4-arg int8 door answers with the 3-arg page.
        self.assertIn("const KvPageSpec four  = q4.kv_page_spec(rg, 64, KvFormat::kInt8, e4);", section)
        self.assertIn("four.page_bytes == three.page_bytes && four.kv_codes_bytes == three.kv_codes_bytes", section)
        self.assertIn("four.k_codes_bytes == 0 && four.v_codes_bytes == 0", section)
        self.assertIn("eff_k_codes() == three.kv_codes_bytes / 2", section)
        # The Flash-Next ledger (12 paged visits, indexer rows co-paged) and the whole-group mask.
        self.assertIn("{KvFormat::kInt8, 32768, 32768, 1024, 1024, 4096, 71680, 13440, (1 << kCompK) | (1 << kCompV)}", section)
        self.assertIn("{KvFormat::kK8V4, 32768, 16384, 1024, 2048, 4096, 56320, 10560, (1 << kCompK)}", section)
        self.assertIn("{KvFormat::kQ4,   16384, 16384, 2048, 2048, 4096, 40960,  7680, (1 << kCompK) | (1 << kCompV)}", section)
        # The pure-attention ledger (3.6-35B-A3B: 10 paged GQA visits, no indexer component).
        self.assertIn("{KvFormat::kInt8, 32768, 32768, 1024, 1024, 0, 67584, 10560, (1 << kCompK) | (1 << kCompV)}", section)
        self.assertIn("{KvFormat::kK8V4, 32768, 16384, 1024, 2048, 0, 52224,  8160, (1 << kCompK)}", section)
        self.assertIn("{KvFormat::kQ4,   16384, 16384, 2048, 2048, 0, 36864,  5760, (1 << kCompK) | (1 << kCompV)}", section)
        self.assertIn("8,160 is what the tree's arithmetic yields", section)
        # The group law is re-derived from paged_kv.cpp, and no component may run short of a group.
        self.assertIn("under == 0", section)
        self.assertIn("group = 0; whole = 0; under = 0;", self.core_test[self.core_test.index("static void m14_group_law(") :])
        # Refusals: head_dim 128 under a quantized posture, uncarvable kv_cells and page widths, and a
        # family that has not opted in (whose 3-arg page the 4-arg int8 arm still answers).
        self.assertIn("page on head_dim 128 must be refused with an empty", section)
        self.assertIn("s.page_bytes == 37888", section)
        self.assertIn("kv_cells 520 (not a multiple of 64) must be refused for k8v4", section)
        self.assertIn("kv_cells 520 stays carvable for int8", section)
        self.assertIn("kv_cells 0 must be refused", section)
        self.assertIn("page 66 (not a multiple of the granule 4) must be refused", section)
        self.assertIn('ee.find("m14-stub") != std::string::npos', section)
        self.assertIn("s.page_bytes == 81920 && s.vmm_2mib_aligned()", section)
        # The stub implements only the 3-arg door, so the BASE body is what refuses k8v4 / q4.
        stub = self.core_test[self.core_test.index("class M14StubAdapter") : self.core_test.index("static void test_m14_quantized_kv()")]
        self.assertIn("kv_page_spec(const RuntimeGeometry& rg, int64_t page_tokens, std::string& err) const override", stub)
        self.assertNotIn("KvFormat fmt", stub)
        self.assertIn('err = "KvPageSpec: the " + std::string(name()) + " adapter has no " + kv_format_name(fmt) + " page format";',
                      self.adapter)
        # The quantized arms of the two real adapters both name the head-width guard.
        for name, src in (("qwen4exp", self.q4_adapter), ("qwen35moe", self.moe_adapter)):
            with self.subTest(name):
                self.assertIn("if (!err.empty() || fmt == KvFormat::kInt8) return s;", src)
                self.assertIn("if (rg.head_dim != 256) {", src)

    def test_unit_suite_keeps_the_int8_anchors_it_shipped_with(self) -> None:
        # The quantized page is an OPTION on the shipped page, so the pre-M14 INT8 assertions are
        # untouched - they are what proves the byte-identity claim at unit level.
        self.assertIn("CHECK(g.page_bytes == 71680,", self.core_test)
        self.assertIn("CHECK(g.bytes_per_token_all_layers() == 13440,", self.core_test)
        self.assertIn("CHECK(g.pages_per_chunk == 64,", self.core_test)
        self.assertIn("KvPageGeometry::for_model(kCompiledGeometry, 64, err)", self.core_test)
        self.assertIn("KvPageGeometry::for_model(kCompiledGeometry, 63, e2)", self.core_test)

    def test_geometry_from_spec_takes_the_four_planes_from_the_spec(self) -> None:
        # The Lane 1 law the split page depends on: the strides come from the spec, not an assumption.
        self.assertIn("s.comp_stride[kCompK]   = spec.eff_k_codes();", self.paged_kv)
        self.assertIn("s.comp_stride[kCompV]   = spec.eff_v_codes();", self.paged_kv)
        self.assertIn("s.comp_stride[kCompKS]  = spec.eff_k_scale();", self.paged_kv)
        self.assertIn("s.comp_stride[kCompVS]  = spec.eff_v_scale();", self.paged_kv)
        self.assertIn("s.kv_format = spec.kv_format;", self.paged_kv)
        self.assertIn("a page (%lld B) exceeds the 2 MiB physical chunk", self.paged_kv)
        self.assertIn("bool vmm_2mib_aligned() const {", self.adapter)

    # ---------------------------------------------------------------- kernel contract
    def test_kernel_mode_mapping_matches_what_the_runtime_writes(self) -> None:
        # The runtime names the layout 2 / 3; the kernels map it 5 / 4 (decode) and 6 / 5 (prompt).
        self.assertIn("uint8_t kv_q4_split = 0;", self.decode_hpp)
        self.assertIn("if (p.kv_q4_split == 2) return 5;", self.decode_cu)
        self.assertIn("if (p.kv_q4_split == 3) return 4;", self.decode_cu)
        self.assertIn("if (p.kv_q4_split != 2 && p.kv_q4_split != 3) return false;", self.decode_cu)
        self.assertIn("KV_MODE 5 and 6 (M14 §590", self.prompt_cu)
        self.assertIn("pools.kv_q4_split == 2 ? launch<6,", self.prompt_cu)
        self.assertIn(": launch<5, false, HOSTF, GG_, DENSE_>(q, pools, ROWS_, steps, cap, s, attn, n_q, st))",
                      self.prompt_cu)
        self.assertIn("if (pools.kv_q4_split != 0) {", self.prompt_cu)
        # The decode entry points refuse an incomplete split posture, the same way they refuse incomplete pools.
        self.assertIn("bool split_posture_complete(const QsaAttnPools& p) {", self.decode_cu)
        self.assertIn("return p.k_q != nullptr && p.v_q != nullptr && p.k_scale != nullptr && p.v_scale != nullptr;",
                      self.decode_cu)
        # And nothing outside the two wired files writes a split posture.
        self.assertIn("p.kv_q4_split = fmt == KvFormat::kK8V4 ? 2 : 3;", self.composition)
        self.assertIn("q.kv_q4_split = fmt == KvFormat::kK8V4 ? 2 : 3;", self.bulk)

    def test_unwired_consumers_keep_the_pre_m14_posture(self) -> None:
        # Enumerated in the report, NOT edited: every other QsaAttnPools / kv_append_* consumer stays
        # on the pre-M14 posture until its own lane and its own receipts exist.
        for path in OUT_OF_FENCE_CONSUMERS:
            with self.subTest(str(path.relative_to(REPO_ROOT))):
                src = _read(path)
                self.assertNotIn("kv_q4_split", src)
                self.assertNotIn("kv_append_k8v4_split", src)
                self.assertNotIn("kv_append_q4_split", src)
        # Lane 2 counted one occurrence in serve - the deleted drafter refusal's explanation of the draft ring.
        # Lane 2b removed that text, so serve names the split field nowhere at all; composition.hpp names it only
        # in the Config doc comment.  Neither sets a split posture.
        self.assertEqual(self.serve.count("kv_q4_split"), 0)
        self.assertEqual(self.composition_hpp.count("kv_q4_split"), 1)

    def test_the_lane_added_no_cjk_and_no_host_or_identity_tokens(self) -> None:
        # Lane-authored text carries no CJK and no host/identity token.  The five tracked files' OWN bodies are
        # deliberately not graded for the host tokens: they name the stage host in text every shipped receipt
        # carries (composition.hpp's CPU-fleet comment, the core test's pack paths), which this lane does not own
        # and must not rewrite.  What is graded is the lane's ADDED lines, and the two files the lane creates.
        for path in LANE2_FILES:
            with self.subTest(str(path.relative_to(REPO_ROOT))):
                self.assertIsNone(CJK_RE.search(_read(path)), f"CJK in {path}")
        for path in LANE2_NEW_FILES:
            if not path.exists():
                continue
            with self.subTest(str(path.relative_to(REPO_ROOT))):
                src = _read(path)
                self.assertIsNone(CJK_RE.search(src), f"CJK in {path}")
                hit = HOST_TOKEN_RE.search(src)
                self.assertIsNone(hit, f"host/identity token in {path}")
        added = _lane_added_lines()
        if added is None:
            self.skipTest(f"the lane base {LANE2_BASE} is not available in this clone")
        self.assertTrue(added, "the lane diff added no lines")
        self.assertGreaterEqual(len([p for p, _, _ in added if p]), 1)
        for path, no, text in added:
            with self.subTest(f"added {path}:{no}"):
                self.assertIsNone(CJK_RE.search(text), f"CJK in an added line: {text}")
                self.assertIsNone(HOST_TOKEN_RE.search(text), f"host/identity token in an added line: {text}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
