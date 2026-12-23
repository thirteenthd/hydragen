// engine/include/hydragen/layer_schedule.hpp - the v0.3.0 M12 layer-schedule contracts (§364/§456
// deliverable 5; doc/designs/v030-modular-architecture.md section 3).  Header-only at this scaffold stage.
//
// THE M12 DECOUPLING: a forward pass walks LOGICAL VISITS 0..n_visits-1; the weights live at PHYSICAL LAYERS
// 0..n_phys_layers-1; weight_layer(visit) is the map.  PagedKvPool/StreamStatePool index by visit (each loop
// pass keeps its own KV/recurrent state); ModelCore weights and ExpertCache/ResidencyService index by
// physical layer, prioritized by visit_count(phys) so looped physical layers are pinned once and reused
// across passes (zero duplicate VRAM).  Dispatch stays at window setup - the schedule is a lookup table the
// orchestration loop reads, never a virtual call inside a kernel or a captured graph node.
//
// LinearLayerSchedule is the zero-overhead default (visit -> visit, every layer once): a standard model runs
// the identity map, so M12-A's parity gates compare against a schedule that changes no addressing at all.
// LoopedCoreSchedule covers arbitrary repeat segments, e.g. 0..5, (6..17)x3, 18..23 for a looped-core MoE:
// 48 visits over 24 physical layers, visit_count(6..17) == 3.
#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace hydragen {

class ILayerSchedule {
public:
    virtual ~ILayerSchedule() = default;

    virtual int64_t n_visits() const = 0;        ///< logical visits per forward pass
    virtual int64_t n_phys_layers() const = 0;   ///< physical weight layers

    /// The physical layer whose weights visit `visit` runs.  Defined for 0 <= visit < n_visits() of a
    /// schedule that passed validate(); -1 otherwise (never a silent wrong layer).
    virtual int64_t weight_layer(int64_t visit) const = 0;

    /// How many visits use physical layer `phys` (the residency-prioritization weight).
    virtual int64_t visit_count(int64_t phys) const = 0;

    /// The schedule's own laws (below); false with `err` naming the first violation.
    virtual bool validate(std::string& err) const = 0;
};

/// The default: visit -> visit, n_visits == n_phys_layers, every layer visited once.
class LinearLayerSchedule final : public ILayerSchedule {
public:
    explicit LinearLayerSchedule(int64_t n_layers) : n_(n_layers) {}

    int64_t n_visits() const override { return n_; }
    int64_t n_phys_layers() const override { return n_; }

    int64_t weight_layer(int64_t visit) const override {
        if (visit < 0 || visit >= n_) return -1;
        return visit;
    }
    int64_t visit_count(int64_t phys) const override { return phys >= 0 && phys < n_ ? 1 : 0; }

    bool validate(std::string& err) const override {
        if (n_ <= 0) {
            err = "LinearLayerSchedule: the layer count must be positive (got " + std::to_string(n_) + ")";
            return false;
        }
        return true;
    }

private:
    int64_t n_;
};

/// One segment of a looped schedule: physical layers [first, last] (inclusive) run `repeats` whole passes.
struct RepeatSegment {
    int64_t first = 0;
    int64_t last = 0;
    int64_t repeats = 1;
};

/// Arbitrary repeat segments, visited in segment order; within a segment, PASS-MAJOR order (one whole sweep of
/// [first, last] per repeat) - the looped-core posture: pass p of the core runs contiguously, so the recurrent
/// state of pass p advances in one run.  Example (the §456 shape): segments {0..5 x1, 6..17 x3, 18..23 x1}
/// over 24 physical layers -> 48 visits, visit_count(6..17) == 3, visit_count(0..5, 18..23) == 1.
class LoopedCoreSchedule final : public ILayerSchedule {
public:
    LoopedCoreSchedule(int64_t n_phys_layers, std::vector<RepeatSegment> segments)
        : n_phys_(n_phys_layers), segments_(std::move(segments)) {
        rebuild();
    }

    /// Append a segment (segments run in the order added).
    void add_segment(int64_t first, int64_t last, int64_t repeats) {
        segments_.push_back({first, last, repeats});
        rebuild();
    }

    const std::vector<RepeatSegment>& segments() const { return segments_; }

    int64_t n_visits() const override { return visits_; }
    int64_t n_phys_layers() const override { return n_phys_; }

    int64_t weight_layer(int64_t visit) const override {
        if (visit < 0 || visit >= (int64_t) weight_.size()) return -1;
        return weight_[(size_t) visit];
    }
    int64_t visit_count(int64_t phys) const override {
        if (phys < 0 || phys >= (int64_t) vcount_.size()) return 0;
        return vcount_[(size_t) phys];
    }

    /// The schedule laws: a positive physical count; every segment in range, non-empty, repeated at least
    /// once; and every physical layer visited at least once (a layer no visit runs is a model the schedule
    /// silently drops, not a loop).  The visit table must match the segments exactly.
    bool validate(std::string& err) const override {
        if (n_phys_ <= 0) {
            err = "LoopedCoreSchedule: the physical layer count must be positive (got " + std::to_string(n_phys_) + ")";
            return false;
        }
        if (segments_.empty()) {
            err = "LoopedCoreSchedule: at least one segment is required";
            return false;
        }
        for (const RepeatSegment& s : segments_) {
            if (s.first < 0 || s.last >= n_phys_ || s.first > s.last) {
                err = "LoopedCoreSchedule: segment [" + std::to_string(s.first) + ".." + std::to_string(s.last) +
                      "] is not inside [0.." + std::to_string(n_phys_ - 1) + "] or is empty";
                return false;
            }
            if (s.repeats < 1) {
                err = "LoopedCoreSchedule: segment [" + std::to_string(s.first) + ".." + std::to_string(s.last) +
                      "] repeats " + std::to_string(s.repeats) + " times (must be >= 1)";
                return false;
            }
        }
        for (int64_t p = 0; p < n_phys_; ++p) {
            if (visit_count(p) == 0) {
                err = "LoopedCoreSchedule: physical layer " + std::to_string(p) + " is visited by no segment";
                return false;
            }
        }
        int64_t expect = 0;
        for (const RepeatSegment& s : segments_) expect += (s.last - s.first + 1) * s.repeats;
        if (visits_ != expect || (int64_t) weight_.size() != expect) {
            err = "LoopedCoreSchedule: the visit table (" + std::to_string(weight_.size()) + " entries, n_visits " +
                  std::to_string(visits_) + ") does not match the segments (" + std::to_string(expect) + " visits)";
            return false;
        }
        for (int64_t v = 0; v < visits_; ++v) {
            const int64_t p = weight_layer(v);
            if (p < 0 || p >= n_phys_) {
                err = "LoopedCoreSchedule: visit " + std::to_string(v) + " maps to out-of-range layer " +
                      std::to_string(p);
                return false;
            }
        }
        return true;
    }

private:
    /// Rebuild the visit table and per-layer counts from the segments (pass-major within a segment).  Built
    /// eagerly so weight_layer/visit_count answer even before validate() - an invalid schedule still reports
    /// -1/0 outside its table rather than reading past it.
    void rebuild() {
        weight_.clear();
        vcount_.assign((size_t) (n_phys_ > 0 ? n_phys_ : 0), 0);
        visits_ = 0;
        for (const RepeatSegment& s : segments_) {
            if (s.first < 0 || s.last >= n_phys_ || s.first > s.last || s.repeats < 1) continue;  // validate() reports
            for (int64_t r = 0; r < s.repeats; ++r)
                for (int64_t l = s.first; l <= s.last; ++l) {
                    weight_.push_back(l);
                    vcount_[(size_t) l] += 1;
                    ++visits_;
                }
        }
    }

    int64_t n_phys_;
    std::vector<RepeatSegment> segments_;
    std::vector<int64_t> weight_;   // visit -> physical layer
    std::vector<int64_t> vcount_;   // physical layer -> visits
    int64_t visits_ = 0;
};

/// True iff `s` is the identity schedule (n_visits == n_phys_layers and weight_layer(v) == v for all v).
inline bool schedule_is_identity(const ILayerSchedule& s) {
    const int64_t nv = s.n_visits();
    if (nv <= 0 || nv != s.n_phys_layers()) return false;
    for (int64_t v = 0; v < nv; ++v) {
        if (s.weight_layer(v) != v) return false;
    }
    return true;
}

/// Deterministic 64-bit schedule fingerprint for prefix-cache / StateIO isolation.
/// Returns 0ull for the identity schedule so shipped linear models keep bit-identical Hash64PageKeys
/// and --park disk compatibility; returns a non-zero FNV-1a digest for any non-identity schedule.
inline uint64_t schedule_fingerprint(const ILayerSchedule& s) {
    if (schedule_is_identity(s)) return 0ull;
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    mix(0x4d31325343484544ull);  // "M12SCHED"
    mix((uint64_t) s.n_phys_layers());
    mix((uint64_t) s.n_visits());
    for (int64_t v = 0; v < s.n_visits(); ++v) {
        mix((uint64_t) s.weight_layer(v));
    }
    return h == 0ull ? 1ull : h;
}

/// Combine optional schedule and LoRA prefix seeds into a root_seed for PrefixRadixIndex / StateIOService.
/// Returns 0ull when both are 0 (preserving exact shipped Hash64PageKeys), non-zero otherwise.
inline uint64_t combine_prefix_seed(uint64_t schedule_seed, uint64_t lora_seed) {
    if (schedule_seed == 0ull && lora_seed == 0ull) return 0ull;
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    mix(0x4d3132524f4f5453ull);  // "M12ROOTS"
    mix(schedule_seed);
    mix(lora_seed);
    return h == 0ull ? 1ull : h;
}

/// Count logical QSA (KV) and GDN (recurrent) visits induced by `s` given a physical-layer predicate.
template <typename IsQsaFn>
inline void schedule_kv_gdn_counts(const ILayerSchedule& s, IsQsaFn is_qsa,
                                   int64_t& n_qsa_visits, int64_t& n_gdn_visits) {
    n_qsa_visits = 0;
    n_gdn_visits = 0;
    const int64_t nv = s.n_visits();
    for (int64_t v = 0; v < nv; ++v) {
        const int64_t p = s.weight_layer(v);
        if (is_qsa(p)) ++n_qsa_visits;
        else ++n_gdn_visits;
    }
}

/// Parse a CLI `--loop-schedule` spec such as "0..5:1,6..17:3,18..23:1" (also accepts `x` instead of `:`,
/// optional `:1` omission, and single-layer `0:2`) into a validated LoopedCoreSchedule.
/// Returns nullptr with `err` populated on any syntax or schedule-law violation.
inline std::unique_ptr<LoopedCoreSchedule> parse_loop_schedule(int64_t n_phys, const std::string& spec,
                                                               std::string& err) {
    err.clear();
    if (n_phys <= 0) {
        err = "parse_loop_schedule: physical layer count must be positive";
        return nullptr;
    }
    auto trim = [](const std::string& in) -> std::string {
        size_t a = 0, b = in.size();
        while (a < b && std::isspace((unsigned char) in[a])) ++a;
        while (b > a && std::isspace((unsigned char) in[b - 1])) --b;
        return in.substr(a, b - a);
    };
    auto parse_i64 = [](const std::string& s, int64_t& out) -> bool {
        if (s.empty()) return false;
        for (char c : s) {
            if (!std::isdigit((unsigned char) c)) return false;
        }
        char* end = nullptr;
        const long long v = std::strtoll(s.c_str(), &end, 10);
        if (!end || *end != '\0' || v < 0) return false;
        out = (int64_t) v;
        return true;
    };
    const std::string trimmed = trim(spec);
    if (trimmed.empty()) {
        err = "parse_loop_schedule: empty schedule specification";
        return nullptr;
    }
    std::vector<RepeatSegment> segs;
    size_t pos = 0;
    while (pos <= trimmed.size()) {
        size_t comma = trimmed.find(',', pos);
        const std::string raw = trim(comma == std::string::npos ? trimmed.substr(pos) : trimmed.substr(pos, comma - pos));
        if (raw.empty()) {
            err = "parse_loop_schedule: empty segment in '" + spec + "'";
            return nullptr;
        }
        std::string range_str = raw;
        int64_t repeats = 1;
        size_t sep = raw.find(':');
        if (sep == std::string::npos) sep = raw.find('x');
        if (sep == std::string::npos) sep = raw.find('X');
        if (sep != std::string::npos) {
            range_str = trim(raw.substr(0, sep));
            const std::string rep_str = trim(raw.substr(sep + 1));
            if (!parse_i64(rep_str, repeats) || repeats < 1) {
                err = "parse_loop_schedule: invalid repeat count in segment '" + raw + "'";
                return nullptr;
            }
        }
        int64_t first = 0, last = 0;
        const size_t dots = range_str.find("..");
        if (dots != std::string::npos) {
            const std::string s0 = trim(range_str.substr(0, dots));
            const std::string s1 = trim(range_str.substr(dots + 2));
            if (!parse_i64(s0, first) || !parse_i64(s1, last)) {
                err = "parse_loop_schedule: invalid layer range in segment '" + raw + "'";
                return nullptr;
            }
        } else {
            if (!parse_i64(range_str, first)) {
                err = "parse_loop_schedule: invalid layer index in segment '" + raw + "'";
                return nullptr;
            }
            last = first;
        }
        segs.push_back(RepeatSegment{first, last, repeats});
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    auto sched = std::make_unique<LoopedCoreSchedule>(n_phys, std::move(segs));
    if (!sched->validate(err)) return nullptr;
    return sched;
}

}  // namespace hydragen
