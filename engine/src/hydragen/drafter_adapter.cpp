// engine/src/hydragen/drafter_adapter.cpp - DrafterRegistry & built-in drafter registration (M11-A1).
#include "hydragen/drafter_adapter.hpp"
#include "hydragen/dflash2_adapter.hpp"
#include "hydragen/hybrid_drafter_adapter.hpp"
#include "hydragen/mtp_adapter.hpp"
#include "hydragen/ngram_suffix_adapter.hpp"

#include <cctype>
#include <mutex>

namespace hydragen {

namespace {
std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& ch : out) ch = (char) std::tolower((unsigned char) ch);
    return out;
}
}  // namespace

DrafterRegistry& DrafterRegistry::instance() {
    static DrafterRegistry reg;
    return reg;
}

void DrafterRegistry::register_drafter(const std::string& name, Factory fn) {
    const std::string key = to_lower_ascii(name);
    for (auto& e : entries_) {
        if (e.name == key) { e.fn = std::move(fn); return; }
    }
    entries_.push_back(Entry{key, std::move(fn)});
}

bool DrafterRegistry::has(const std::string& name) const {
    const std::string key = to_lower_ascii(name);
    for (const auto& e : entries_) if (e.name == key) return true;
    return false;
}

std::unique_ptr<IDrafterAdapter> DrafterRegistry::create(const std::string& name) const {
    const std::string key = to_lower_ascii(name);
    for (const auto& e : entries_) {
        if (e.name == key) return e.fn();
    }
    return nullptr;
}

std::vector<std::string> DrafterRegistry::names() const {
    std::vector<std::string> out;
    out.reserve(entries_.size());
    for (const auto& e : entries_) out.push_back(e.name);
    return out;
}

void register_builtin_drafters() {
    static std::once_flag once;
    std::call_once(once, []() {
        register_dflash2_drafter();
        register_ngram_suffix_drafter();
        register_hybrid_drafter();
        register_mtp_drafter();
    });
}

}  // namespace hydragen
