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

#include <cstdint>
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

}  // namespace hydragen
