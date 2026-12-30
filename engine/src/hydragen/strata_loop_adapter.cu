// engine/src/hydragen/strata_loop_adapter.cu - Native Strata Dual-Coda Loop Adapter
// (strata_dual_coda_loop_v1) safetensors loader, host pre-fold, and CUDA kernels.
//
// Zero global mutable GPU scratch buffers: every mutable buffer is passed in per call by the
// caller so dual-stream Ping-Pong execution is race-free by construction.
// Pure ASCII, portable C++20 for MSVC and GCC, zero host sync inside kernel launchers.
#include "hydragen/strata_loop_adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hydragen {
namespace {

constexpr const char* kExpectedFormat = "strata_dual_coda_loop_v1";
constexpr uint64_t kMaxHeaderBytes = 64ull * 1024ull * 1024ull;
constexpr int kMaxJsonDepth = 64;
constexpr int kGridYChunk = 32768;

// --- Deterministic FNV-1a 64-bit hash ---

uint64_t fnv1a_bytes(const void* data, size_t len) {
    uint64_t h = 1469598103934665603ull;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return (h == 0ull) ? 1ull : h;
}

uint64_t read_le_u64(const uint8_t* b) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(b[i]) << (i * 8);
    }
    return v;
}

// --- Minimal recursive-descent JSON parser (objects, arrays, strings, numbers, bool, null) ---

struct JsonValue {
    enum class Type {
        kNull,
        kBool,
        kInt,
        kNumber,
        kString,
        kArray,
        kObject,
    };

    Type type = Type::kNull;
    bool bool_val = false;
    int64_t int_val = 0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::unordered_map<std::string, JsonValue> obj_val;

    bool is_object() const { return type == Type::kObject; }
    bool is_array() const { return type == Type::kArray; }
    bool is_string() const { return type == Type::kString; }
    bool is_int() const { return type == Type::kInt; }
    bool is_bool() const { return type == Type::kBool; }

    const JsonValue* find(const std::string& key) const {
        if (type != Type::kObject) {
            return nullptr;
        }
        auto it = obj_val.find(key);
        return (it == obj_val.end()) ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonValue& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, 0, err)) {
            return false;
        }
        skip_ws();
        if (pos_ != s_.size()) {
            err = "safetensors JSON: trailing characters after root value";
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    static bool hex_digit(char c, uint32_t& out) {
        if (c >= '0' && c <= '9') {
            out = static_cast<uint32_t>(c - '0');
            return true;
        }
        if (c >= 'a' && c <= 'f') {
            out = 10u + static_cast<uint32_t>(c - 'a');
            return true;
        }
        if (c >= 'A' && c <= 'F') {
            out = 10u + static_cast<uint32_t>(c - 'A');
            return true;
        }
        return false;
    }

    bool parse_hex4(uint32_t& out, std::string& err) {
        if (pos_ + 4 > s_.size()) {
            err = "safetensors JSON: truncated unicode escape";
            return false;
        }
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            uint32_t d = 0;
            if (!hex_digit(s_[pos_ + i], d)) {
                err = "safetensors JSON: invalid hex digit in unicode escape";
                return false;
            }
            val = (val << 4) | d;
        }
        pos_ += 4;
        out = val;
        return true;
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp <= 0x7fu) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7ffu) {
            dst.push_back(static_cast<char>(0xc0u | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        } else if (cp <= 0xffffu) {
            dst.push_back(static_cast<char>(0xe0u | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        } else {
            dst.push_back(static_cast<char>(0xf0u | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3fu)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        }
    }

    bool parse_string(std::string& out, std::string& err) {
        out.clear();
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            err = "safetensors JSON: expected string";
            return false;
        }
        ++pos_;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') {
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20u) {
                err = "safetensors JSON: unescaped control character in string";
                return false;
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= s_.size()) {
                err = "safetensors JSON: truncated escape sequence";
                return false;
            }
            const char e = s_[pos_++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp, err)) {
                        return false;
                    }
                    if (cp >= 0xd800u && cp <= 0xdbffu) {
                        if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                            err = "safetensors JSON: missing low surrogate";
                            return false;
                        }
                        pos_ += 2;
                        uint32_t low = 0;
                        if (!parse_hex4(low, err)) {
                            return false;
                        }
                        if (low < 0xdc00u || low > 0xdfffu) {
                            err = "safetensors JSON: invalid low surrogate";
                            return false;
                        }
                        cp = 0x10000u + (((cp - 0xd800u) << 10) | (low - 0xdc00u));
                    } else if (cp >= 0xdc00u && cp <= 0xdfffu) {
                        err = "safetensors JSON: unexpected low surrogate";
                        return false;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    err = "safetensors JSON: invalid escape sequence";
                    return false;
            }
        }
        err = "safetensors JSON: unterminated string";
        return false;
    }

    bool parse_number(JsonValue& out, std::string& err) {
        const size_t start = pos_;
        bool neg = false;
        if (pos_ < s_.size() && s_[pos_] == '-') {
            neg = true;
            ++pos_;
        }
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            err = "safetensors JSON: invalid number";
            return false;
        }
        if (s_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "safetensors JSON: invalid fractional number";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "safetensors JSON: invalid exponent in number";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
        const std::string tok = s_.substr(start, pos_ - start);
        if (!is_float) {
            errno = 0;
            char* endptr = nullptr;
            const long long v = std::strtoll(tok.c_str(), &endptr, 10);
            if (errno == 0 && endptr == tok.c_str() + tok.size()) {
                out.type = JsonValue::Type::kInt;
                out.int_val = static_cast<int64_t>(v);
                return true;
            }
            if (neg) {
                err = "safetensors JSON: integer out of range";
                return false;
            }
        }
        out.type = JsonValue::Type::kNumber;
        out.str_val = tok;
        return true;
    }

    bool parse_array(JsonValue& out, int depth, std::string& err) {
        out.type = JsonValue::Type::kArray;
        ++pos_;  // '['
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            JsonValue elem;
            if (!parse_value(elem, depth + 1, err)) {
                return false;
            }
            out.arr_val.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "safetensors JSON: unterminated array";
                return false;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') {
                err = "safetensors JSON: expected ',' or ']' in array";
                return false;
            }
            ++pos_;
        }
    }

    bool parse_object(JsonValue& out, int depth, std::string& err) {
        out.type = JsonValue::Type::kObject;
        ++pos_;  // '{'
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) {
                return false;
            }
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                err = "safetensors JSON: expected ':' after object key";
                return false;
            }
            ++pos_;
            skip_ws();
            JsonValue val;
            if (!parse_value(val, depth + 1, err)) {
                return false;
            }
            out.obj_val[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "safetensors JSON: unterminated object";
                return false;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') {
                err = "safetensors JSON: expected ',' or '}' in object";
                return false;
            }
            ++pos_;
        }
    }

    bool parse_value(JsonValue& out, int depth, std::string& err) {
        if (depth > kMaxJsonDepth) {
            err = "safetensors JSON: nesting depth exceeded";
            return false;
        }
        skip_ws();
        if (pos_ >= s_.size()) {
            err = "safetensors JSON: unexpected end of input";
            return false;
        }
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, depth, err);
        if (c == '[') return parse_array(out, depth, err);
        if (c == '"') {
            out.type = JsonValue::Type::kString;
            return parse_string(out.str_val, err);
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number(out, err);
        }
        if (s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out.type = JsonValue::Type::kBool;
            out.bool_val = true;
            return true;
        }
        if (s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out.type = JsonValue::Type::kBool;
            out.bool_val = false;
            return true;
        }
        if (s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out.type = JsonValue::Type::kNull;
            return true;
        }
        err = "safetensors JSON: unexpected token";
        return false;
    }
};

// --- Metadata and tensor table helpers ---

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset_begin = 0;
    uint64_t offset_end = 0;
    uint64_t elem_bytes = 0;
};

struct ParsedSafetensors {
    StrataLoopMeta meta{};
    uint64_t data_base = 0;
    uint64_t file_size = 0;
    uint64_t header_digest = 0;
    std::unordered_map<std::string, TensorEntry> tensors;
};

bool dtype_elem_bytes(const std::string& dtype, uint64_t& out) {
    if (dtype == "BF16" || dtype == "F16") {
        out = 2;
        return true;
    }
    if (dtype == "F32") {
        out = 4;
        return true;
    }
    return false;
}

bool parse_strict_int(const std::string& s, int& out) {
    if (s.empty()) {
        return false;
    }
    size_t idx = 0;
    if (s[0] == '+' || s[0] == '-') {
        if (s.size() == 1) {
            return false;
        }
        idx = 1;
    }
    for (size_t i = idx; i < s.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) {
            return false;
        }
    }
    errno = 0;
    char* endptr = nullptr;
    const long long v = std::strtoll(s.c_str(), &endptr, 10);
    if (errno != 0 || endptr != s.c_str() + s.size()) {
        return false;
    }
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool parse_meta_int(const JsonValue& obj, const std::string& key, int& out, std::string& err) {
    const JsonValue* v = obj.find(key);
    if (!v) {
        err = "strata_loop_adapter: missing __metadata__." + key;
        return false;
    }
    if (v->is_int()) {
        if (v->int_val < std::numeric_limits<int>::min() ||
            v->int_val > std::numeric_limits<int>::max()) {
            err = "strata_loop_adapter: __metadata__." + key + " out of range";
            return false;
        }
        out = static_cast<int>(v->int_val);
        return true;
    }
    if (v->is_string() && parse_strict_int(v->str_val, out)) {
        return true;
    }
    err = "strata_loop_adapter: invalid integer for __metadata__." + key;
    return false;
}

bool parse_inclusive_range(const std::string& s, int& start_out, int& end_excl_out) {
    const size_t dots = s.find("..");
    if (dots == std::string::npos || s.find("..", dots + 2) != std::string::npos) {
        return false;
    }
    int a = 0;
    int b = 0;
    if (!parse_strict_int(s.substr(0, dots), a) || !parse_strict_int(s.substr(dots + 2), b)) {
        return false;
    }
    if (a < 0 || b < a || b == std::numeric_limits<int>::max()) {
        return false;
    }
    start_out = a;
    end_excl_out = b + 1;
    return true;
}

bool parse_bool_meta(const JsonValue* v) {
    if (!v) {
        return false;
    }
    if (v->is_bool()) {
        return v->bool_val;
    }
    if (v->is_int()) {
        return v->int_val != 0;
    }
    if (v->is_string()) {
        std::string lower;
        lower.reserve(v->str_val.size());
        for (unsigned char ch : v->str_val) {
            lower.push_back(static_cast<char>(std::tolower(ch)));
        }
        return lower == "true" || lower == "1";
    }
    return false;
}

int parse_pass_index_from_name(const std::string& name) {
    static constexpr const char* kPrefix = "core_lora.pass_";
    const size_t plen = std::strlen(kPrefix);
    if (name.compare(0, plen, kPrefix) != 0) {
        return -1;
    }
    const size_t dot = name.find('.', plen);
    if (dot == std::string::npos || dot == plen) {
        return -1;
    }
    int p = -1;
    if (!parse_strict_int(name.substr(plen, dot - plen), p) || p < 0) {
        return -1;
    }
    return p;
}

bool read_safetensors_header(const std::string& path, ParsedSafetensors& out, std::string& err) {
    out = ParsedSafetensors{};
    err.clear();

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        err = "strata_loop_adapter: cannot open file: " + path;
        return false;
    }
    const std::streampos end_pos = ifs.tellg();
    if (end_pos < 8) {
        err = "strata_loop_adapter: file is too small to be safetensors: " + path;
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(end_pos);
    ifs.seekg(0, std::ios::beg);

    uint8_t len_buf[8] = {};
    if (!ifs.read(reinterpret_cast<char*>(len_buf), 8)) {
        err = "strata_loop_adapter: failed to read safetensors header length";
        return false;
    }
    const uint64_t hdr_len = read_le_u64(len_buf);
    if (hdr_len == 0 || hdr_len > kMaxHeaderBytes) {
        err = "strata_loop_adapter: invalid safetensors header length";
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    if (data_base > file_size) {
        err = "strata_loop_adapter: safetensors header exceeds file size";
        return false;
    }

    std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
    if (!ifs.read(&hdr_json[0], static_cast<std::streamsize>(hdr_len))) {
        err = "strata_loop_adapter: failed to read safetensors header JSON";
        return false;
    }

    JsonValue root;
    JsonParser parser(hdr_json);
    if (!parser.parse(root, err)) {
        return false;
    }
    if (!root.is_object()) {
        err = "strata_loop_adapter: safetensors header root must be a JSON object";
        return false;
    }

    const JsonValue* meta_obj = root.find("__metadata__");
    if (!meta_obj || !meta_obj->is_object()) {
        err = "strata_loop_adapter: missing __metadata__ object in safetensors header";
        return false;
    }

    const JsonValue* fmt = meta_obj->find("format");
    if (!fmt || !fmt->is_string() || fmt->str_val != kExpectedFormat) {
        err = "strata_loop_adapter: __metadata__.format must equal strata_dual_coda_loop_v1";
        return false;
    }
    out.meta.format = fmt->str_val;

    const JsonValue* core_v = meta_obj->find("core_layers");
    if (!core_v || !core_v->is_string() ||
        !parse_inclusive_range(core_v->str_val, out.meta.core_start, out.meta.core_end)) {
        err = "strata_loop_adapter: invalid __metadata__.core_layers range";
        return false;
    }

    const JsonValue* coda_v = meta_obj->find("coda_layers");
    if (!coda_v || !coda_v->is_string() ||
        !parse_inclusive_range(coda_v->str_val, out.meta.coda_start, out.meta.coda_end)) {
        err = "strata_loop_adapter: invalid __metadata__.coda_layers range";
        return false;
    }
    if (out.meta.coda_start != out.meta.core_end) {
        err = "strata_loop_adapter: coda_layers must start immediately at core_end";
        return false;
    }

    if (!parse_meta_int(*meta_obj, "r_lora", out.meta.r_lora, err) || out.meta.r_lora <= 0) {
        if (err.empty()) {
            err = "strata_loop_adapter: __metadata__.r_lora must be positive";
        }
        return false;
    }
    if (!parse_meta_int(*meta_obj, "r_mix", out.meta.r_mix, err) || out.meta.r_mix <= 0) {
        if (err.empty()) {
            err = "strata_loop_adapter: __metadata__.r_mix must be positive";
        }
        return false;
    }
    out.meta.bypass_effort_off = parse_bool_meta(meta_obj->find("bypass_effort_off"));
    out.meta.max_passes_in_file = 1;

    out.data_base = data_base;
    out.file_size = file_size;
    out.header_digest = fnv1a_bytes(hdr_json.data(), hdr_json.size());

    for (const auto& kv : root.obj_val) {
        const std::string& name = kv.first;
        if (name == "__metadata__") {
            continue;
        }
        const JsonValue& tv = kv.second;
        if (!tv.is_object()) {
            err = "strata_loop_adapter: tensor entry must be object: " + name;
            return false;
        }
        const JsonValue* dt_v = tv.find("dtype");
        const JsonValue* sh_v = tv.find("shape");
        const JsonValue* off_v = tv.find("data_offsets");
        if (!dt_v || !dt_v->is_string() || !sh_v || !sh_v->is_array() ||
            !off_v || !off_v->is_array()) {
            err = "strata_loop_adapter: incomplete tensor entry: " + name;
            return false;
        }

        TensorEntry te;
        te.dtype = dt_v->str_val;
        if (!dtype_elem_bytes(te.dtype, te.elem_bytes)) {
            err = "strata_loop_adapter: unsupported tensor dtype '" + te.dtype + "' for " + name;
            return false;
        }
        if (sh_v->arr_val.empty() || sh_v->arr_val.size() > 2) {
            err = "strata_loop_adapter: tensor must be 1D or 2D: " + name;
            return false;
        }
        uint64_t numel = 1;
        for (const JsonValue& dim_v : sh_v->arr_val) {
            if (!dim_v.is_int() || dim_v.int_val <= 0) {
                err = "strata_loop_adapter: invalid tensor shape dimension for " + name;
                return false;
            }
            const uint64_t d = static_cast<uint64_t>(dim_v.int_val);
            if (numel > std::numeric_limits<uint64_t>::max() / d) {
                err = "strata_loop_adapter: tensor element count overflow for " + name;
                return false;
            }
            numel *= d;
            te.shape.push_back(dim_v.int_val);
        }
        if (off_v->arr_val.size() != 2 || !off_v->arr_val[0].is_int() || !off_v->arr_val[1].is_int() ||
            off_v->arr_val[0].int_val < 0 || off_v->arr_val[1].int_val < off_v->arr_val[0].int_val) {
            err = "strata_loop_adapter: invalid data_offsets for " + name;
            return false;
        }
        te.offset_begin = static_cast<uint64_t>(off_v->arr_val[0].int_val);
        te.offset_end = static_cast<uint64_t>(off_v->arr_val[1].int_val);
        if (te.offset_end > file_size - data_base) {
            err = "strata_loop_adapter: tensor data out of file bounds: " + name;
            return false;
        }
        if (numel > std::numeric_limits<uint64_t>::max() / te.elem_bytes ||
            (te.offset_end - te.offset_begin) != numel * te.elem_bytes) {
            err = "strata_loop_adapter: tensor byte size mismatch: " + name;
            return false;
        }

        const int p = parse_pass_index_from_name(name);
        if (p >= 0 && p + 1 > out.meta.max_passes_in_file) {
            out.meta.max_passes_in_file = p + 1;
        }
        out.tensors[name] = std::move(te);
    }

    return true;
}

// --- Portable host dtype conversion helpers ---

float bf16_bits_to_f32_host(uint16_t u) {
    const uint32_t w = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &w, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_bits_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    // Preserve NaN payload cleanly
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float f16_bits_to_f32_host(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Subnormal FP16 -> normalized FP32
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03ffu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

const TensorEntry* require_tensor_1d(const ParsedSafetensors& ps, const std::string& name,
                                     int64_t expected_len, std::string& err) {
    auto it = ps.tensors.find(name);
    if (it == ps.tensors.end()) {
        err = "strata_loop_adapter: missing tensor: " + name;
        return nullptr;
    }
    const TensorEntry& te = it->second;
    if (te.shape.size() != 1 || te.shape[0] != expected_len) {
        err = "strata_loop_adapter: unexpected shape for tensor: " + name;
        return nullptr;
    }
    return &te;
}

const TensorEntry* require_tensor_hc_vec(const ParsedSafetensors& ps, const std::string& name,
                                         int64_t hc, int64_t n_embd, std::string& err) {
    auto it = ps.tensors.find(name);
    if (it == ps.tensors.end()) {
        err = "strata_loop_adapter: missing tensor: " + name;
        return nullptr;
    }
    const TensorEntry& te = it->second;
    const bool ok_1d = (te.shape.size() == 1 && te.shape[0] == hc * n_embd);
    const bool ok_2d = (te.shape.size() == 2 && te.shape[0] == hc && te.shape[1] == n_embd);
    if (!ok_1d && !ok_2d) {
        err = "strata_loop_adapter: unexpected shape for tensor: " + name;
        return nullptr;
    }
    return &te;
}

const TensorEntry* require_tensor_2d(const ParsedSafetensors& ps, const std::string& name,
                                     int64_t rows, int64_t cols, std::string& err) {
    auto it = ps.tensors.find(name);
    if (it == ps.tensors.end()) {
        err = "strata_loop_adapter: missing tensor: " + name;
        return nullptr;
    }
    const TensorEntry& te = it->second;
    if (te.shape.size() != 2 || te.shape[0] != rows || te.shape[1] != cols) {
        err = "strata_loop_adapter: unexpected shape for tensor: " + name;
        return nullptr;
    }
    return &te;
}

bool read_tensor_bytes(std::ifstream& ifs, const ParsedSafetensors& ps, const TensorEntry& te,
                       std::vector<uint8_t>& raw, std::string& err) {
    const uint64_t nbytes = te.offset_end - te.offset_begin;
    raw.resize(static_cast<size_t>(nbytes));
    ifs.seekg(static_cast<std::streamoff>(ps.data_base + te.offset_begin), std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes))) {
        err = "strata_loop_adapter: failed to read tensor payload";
        return false;
    }
    return true;
}

bool load_tensor_f32(std::ifstream& ifs, const ParsedSafetensors& ps, const TensorEntry& te,
                     std::vector<float>& out, std::string& err) {
    std::vector<uint8_t> raw;
    if (!read_tensor_bytes(ifs, ps, te, raw, err)) {
        return false;
    }
    const size_t n = static_cast<size_t>((te.offset_end - te.offset_begin) / te.elem_bytes);
    out.resize(n);
    if (te.dtype == "F32") {
        std::memcpy(out.data(), raw.data(), n * sizeof(float));
    } else if (te.dtype == "BF16") {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) {
            out[i] = bf16_bits_to_f32_host(src[i]);
        }
    } else if (te.dtype == "F16") {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) {
            out[i] = f16_bits_to_f32_host(src[i]);
        }
    } else {
        err = "strata_loop_adapter: unsupported dtype";
        return false;
    }
    return true;
}

bool load_tensor_bf16(std::ifstream& ifs, const ParsedSafetensors& ps, const TensorEntry& te,
                      std::vector<uint16_t>& out, std::string& err) {
    std::vector<uint8_t> raw;
    if (!read_tensor_bytes(ifs, ps, te, raw, err)) {
        return false;
    }
    const size_t n = static_cast<size_t>((te.offset_end - te.offset_begin) / te.elem_bytes);
    out.resize(n);
    if (te.dtype == "BF16") {
        // Exact raw copy: 0 precision loss
        std::memcpy(out.data(), raw.data(), n * sizeof(uint16_t));
    } else if (te.dtype == "F16") {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) {
            out[i] = f32_to_bf16_bits_host(f16_bits_to_f32_host(src[i]));
        }
    } else if (te.dtype == "F32") {
        const auto* src = reinterpret_cast<const float*>(raw.data());
        for (size_t i = 0; i < n; ++i) {
            out[i] = f32_to_bf16_bits_host(src[i]);
        }
    } else {
        err = "strata_loop_adapter: unsupported dtype";
        return false;
    }
    return true;
}

// Host transpose [rows, cols] -> [cols, rows] for coalesced BF16 B_T reads on GPU.
void transpose_bf16_host(const std::vector<uint16_t>& src, int64_t rows, int64_t cols,
                         std::vector<uint16_t>& dst) {
    dst.resize(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        const uint16_t* srow = src.data() + static_cast<size_t>(r * cols);
        for (int64_t c = 0; c < cols; ++c) {
            dst[static_cast<size_t>(c * rows + r)] = srow[c];
        }
    }
}

template <typename T>
bool upload_device(const std::vector<T>& host, T*& dev_out,
                   std::vector<void*>& allocs, size_t& total_bytes, std::string& err) {
    const size_t nbytes = host.size() * sizeof(T);
    void* ptr = nullptr;
    const cudaError_t e = cudaMalloc(&ptr, nbytes);
    if (e != cudaSuccess) {
        err = std::string("strata_loop_adapter: cudaMalloc failed: ") + cudaGetErrorString(e);
        return false;
    }
    const cudaError_t ec = cudaMemcpy(ptr, host.data(), nbytes, cudaMemcpyHostToDevice);
    if (ec != cudaSuccess) {
        cudaFree(ptr);
        err = std::string("strata_loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(ec);
        return false;
    }
    allocs.push_back(ptr);
    total_bytes += nbytes;
    dev_out = static_cast<T*>(ptr);
    return true;
}

// --- CUDA kernels (100% SM-agnostic, graph-capturable, FP32 register accumulation) ---

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    const uint32_t w = static_cast<uint32_t>(u) << 16;
    return __uint_as_float(w);
}

__device__ __forceinline__ float4 load_bf16_vec4(const uint16_t* ptr, int64_t idx4) {
    const uint2 u = reinterpret_cast<const uint2*>(ptr)[idx4];
    float4 f;
    f.x = bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
    f.y = bf16_to_f32(static_cast<uint16_t>(u.x >> 16));
    f.z = bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
    f.w = bf16_to_f32(static_cast<uint16_t>(u.y >> 16));
    return f;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v) {
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) {
        smem[warp] = v;
    }
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        out = warp_reduce_sum(out);
        if (lane == 0) {
            smem[0] = out;
        }
    }
    __syncthreads();
    return smem[0];
}

// Kernel 1: Whole-vector hc_dim RMSNorm of (R_mprev - R) scaled by pre-folded w1 = (1 + norm).
__global__ void k_dual_mix_norm(const float* __restrict__ R_dev,
                                const float* __restrict__ R_mprev_dev,
                                const float* __restrict__ w1_dev,
                                float* __restrict__ dn_dev,
                                int hc_dim) {
    const int t = static_cast<int>(blockIdx.x);
    const int64_t base = static_cast<int64_t>(t) * hc_dim;
    const float* r_row = R_dev + base;
    const float* mp_row = R_mprev_dev + base;
    float* dn_row = dn_dev + base;

    float sum_sq = 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < hc_dim; k += 256) {
        const float d = mp_row[k] - r_row[k];
        sum_sq = fmaf(d, d, sum_sq);
    }
    sum_sq = block_reduce_sum_256(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hc_dim) + 1e-6f);

    for (int j = static_cast<int>(threadIdx.x); j < hc_dim; j += 256) {
        const float d = mp_row[j] - r_row[j];
        dn_row[j] = d * inv_rms * w1_dev[j];
    }
}

// Kernel 2: tmp[t, r] = silu(dot(x[t, :], mix_a[r, :]))
__global__ void k_bf16_matvec_silu(const float* __restrict__ x_dev,
                                   const uint16_t* __restrict__ A_dev,
                                   float* __restrict__ tmp_dev,
                                   int K, int R_out) {
    const int r = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (r >= R_out) {
        return;
    }

    const float* xr = x_dev + static_cast<int64_t>(t) * K;
    const uint16_t* ar = A_dev + static_cast<int64_t>(r) * K;
    float sum = 0.0f;

    if ((K & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(xr) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(ar) & 7u) == 0u) {
        const int k4 = K >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        for (int i4 = static_cast<int>(threadIdx.x); i4 < k4; i4 += 256) {
            const float4 xv = xr4[i4];
            const float4 wv = load_bf16_vec4(ar, i4);
            sum = fmaf(xv.x, wv.x, sum);
            sum = fmaf(xv.y, wv.y, sum);
            sum = fmaf(xv.z, wv.z, sum);
            sum = fmaf(xv.w, wv.w, sum);
        }
    } else {
        for (int k = static_cast<int>(threadIdx.x); k < K; k += 256) {
            sum = fmaf(xr[k], bf16_to_f32(ar[k]), sum);
        }
    }

    sum = block_reduce_sum_256(sum);
    if (threadIdx.x == 0) {
        const float silu = sum / (1.0f + expf(-sum));
        tmp_dev[static_cast<int64_t>(t) * R_out + r] = silu;
    }
}

// Kernel 3: R[t, j] += g_sig[j] * dot(tmp[t, :], mix_b_T[:, j])
// mix_b_T is host-transposed [r_mix, hc_dim] for 100% coalesced reads across thread j.
__global__ void k_bf16_mixer_b_gated_add(float* __restrict__ R_dev,
                                         const float* __restrict__ tmp_dev,
                                         const uint16_t* __restrict__ B_T_dev,
                                         const float* __restrict__ g_sig_dev,
                                         int r_mix, int hc_dim) {
    const int t = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const float* tr = tmp_dev + static_cast<int64_t>(t) * r_mix;

    __shared__ float s_tmp[256];
    float acc = 0.0f;

    for (int r0 = 0; r0 < r_mix; r0 += 256) {
        const int tile = (r_mix - r0 < 256) ? (r_mix - r0) : 256;
        if (static_cast<int>(threadIdx.x) < tile) {
            s_tmp[threadIdx.x] = tr[r0 + threadIdx.x];
        }
        __syncthreads();
        if (j < hc_dim) {
            for (int ri = 0; ri < tile; ++ri) {
                const int64_t b_idx = static_cast<int64_t>(r0 + ri) * hc_dim + j;
                acc = fmaf(s_tmp[ri], bf16_to_f32(B_T_dev[b_idx]), acc);
            }
        }
        __syncthreads();
    }

    if (j < hc_dim) {
        const int64_t idx = static_cast<int64_t>(t) * hc_dim + j;
        R_dev[idx] = fmaf(g_sig_dev[j], acc, R_dev[idx]);
    }
}

// Kernel 4: tmp[t, r] = dot(mixed[t, :], A[r, :]) (no activation, bypass rows write 0).
__global__ void k_lora_proj_a(const float* __restrict__ mixed_dev,
                              const uint16_t* __restrict__ A_dev,
                              const float* __restrict__ loop_flag_dev,
                              float* __restrict__ tmp_dev,
                              int n_embd, int r_lora) {
    const int r = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (r >= r_lora) {
        return;
    }

    if (loop_flag_dev != nullptr && loop_flag_dev[t] < 0.0f) {
        if (threadIdx.x == 0) {
            tmp_dev[static_cast<int64_t>(t) * r_lora + r] = 0.0f;
        }
        return;
    }

    const float* xr = mixed_dev + static_cast<int64_t>(t) * n_embd;
    const uint16_t* ar = A_dev + static_cast<int64_t>(r) * n_embd;
    float sum = 0.0f;

    if ((n_embd & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(xr) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(ar) & 7u) == 0u) {
        const int k4 = n_embd >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        for (int i4 = static_cast<int>(threadIdx.x); i4 < k4; i4 += 256) {
            const float4 xv = xr4[i4];
            const float4 wv = load_bf16_vec4(ar, i4);
            sum = fmaf(xv.x, wv.x, sum);
            sum = fmaf(xv.y, wv.y, sum);
            sum = fmaf(xv.z, wv.z, sum);
            sum = fmaf(xv.w, wv.w, sum);
        }
    } else {
        for (int k = static_cast<int>(threadIdx.x); k < n_embd; k += 256) {
            sum = fmaf(xr[k], bf16_to_f32(ar[k]), sum);
        }
    }

    sum = block_reduce_sum_256(sum);
    if (threadIdx.x == 0) {
        tmp_dev[static_cast<int64_t>(t) * r_lora + r] = sum;
    }
}

// Kernel 5: bo[t, j] += row_scale * dot(tmp[t, :], B_T[:, j])
// B_T is host-transposed [r_lora, n_embd] for 100% coalesced reads across thread j.
__global__ void k_lora_proj_b_gated_add(float* __restrict__ bo_dev,
                                        const float* __restrict__ tmp_dev,
                                        const uint16_t* __restrict__ B_T_dev,
                                        const float* __restrict__ loop_flag_dev,
                                        int r_lora, int n_embd,
                                        int is_coda, float base_scale, float cd_omega_val) {
    const int t = static_cast<int>(blockIdx.y);
    const float flag = (loop_flag_dev != nullptr) ? loop_flag_dev[t] : 0.0f;
    if (flag < 0.0f) {
        return;  // uniform across entire block: bypass row
    }
    const float scale = (is_coda && flag > 0.5f) ? (base_scale * cd_omega_val) : base_scale;

    const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const float* tr = tmp_dev + static_cast<int64_t>(t) * r_lora;

    __shared__ float s_tmp[256];
    float acc = 0.0f;

    for (int r0 = 0; r0 < r_lora; r0 += 256) {
        const int tile = (r_lora - r0 < 256) ? (r_lora - r0) : 256;
        if (static_cast<int>(threadIdx.x) < tile) {
            s_tmp[threadIdx.x] = tr[r0 + threadIdx.x];
        }
        __syncthreads();
        if (j < n_embd) {
            for (int ri = 0; ri < tile; ++ri) {
                const int64_t b_idx = static_cast<int64_t>(r0 + ri) * n_embd + j;
                acc = fmaf(s_tmp[ri], bf16_to_f32(B_T_dev[b_idx]), acc);
            }
        }
        __syncthreads();
    }

    if (j < n_embd) {
        const int64_t idx = static_cast<int64_t>(t) * n_embd + j;
        bo_dev[idx] = fmaf(scale, acc, bo_dev[idx]);
    }
}

// Kernel 6: Restore bypass rows R[t, :] = R_m0[t, :] where loop_flag[t] < 0.
__global__ void k_restore_bypass_rows(float* __restrict__ R_dev,
                                      const float* __restrict__ R_m0_dev,
                                      const float* __restrict__ loop_flag_dev,
                                      int hc_dim) {
    const int t = static_cast<int>(blockIdx.y);
    if (loop_flag_dev[t] >= 0.0f) {
        return;
    }
    const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j < hc_dim) {
        const int64_t idx = static_cast<int64_t>(t) * hc_dim + j;
        R_dev[idx] = R_m0_dev[idx];
    }
}

struct MixerWeightsDev {
    float* w1 = nullptr;         // [hc_dim] FP32, pre-folded 1 + norm
    float* g_sig = nullptr;      // [hc_dim] FP32, pre-folded sigmoid(gate)
    uint16_t* mix_a = nullptr;   // [r_mix, hc_dim] BF16
    uint16_t* mix_b_T = nullptr; // [r_mix, hc_dim] BF16 (host-transposed from [hc_dim, r_mix])
};

struct LoraPairDev {
    uint16_t* a = nullptr;       // [r_lora, n_embd] BF16
    uint16_t* b_T = nullptr;     // [r_lora, n_embd] BF16 (host-transposed from [n_embd, r_lora])
};

struct BlockLoraDev {
    LoraPairDev attn{};
    LoraPairDev mlp{};
};

}  // namespace

struct StrataLoopAdapter::Impl {
    std::vector<MixerWeightsDev> mixers;                 // [core_end - core_start]
    std::vector<std::vector<BlockLoraDev>> core_loras;   // [num_passes][core_end - core_start] (pass >= 1)
    std::vector<BlockLoraDev> coda_loras;                // [coda_end - coda_start]
    std::vector<void*> device_allocs;

    void free_all() {
        for (void* p : device_allocs) {
            if (p != nullptr) {
                cudaFree(p);
            }
        }
        device_allocs.clear();
        mixers.clear();
        core_loras.clear();
        coda_loras.clear();
    }
};

bool parse_strata_loop_safetensors_header(const std::string& path,
                                          StrataLoopMeta& meta,
                                          std::string& err) {
    ParsedSafetensors ps;
    if (!read_safetensors_header(path, ps, err)) {
        return false;
    }
    meta = ps.meta;
    return true;
}

StrataLoopAdapter::StrataLoopAdapter() : impl_(std::make_unique<Impl>()) {}

StrataLoopAdapter::~StrataLoopAdapter() {
    close();
}

void StrataLoopAdapter::close() {
    if (impl_) {
        impl_->free_all();
    }
    active_ = false;
    meta_ = StrataLoopMeta{};
    num_passes_ = 2;
    coda_ = LoopCodaMode::kUniversal;
    think_end_id_ = 248069;
    direct_t1_ = false;
    n_embd_ = 0;
    hc_ = 0;
    hc_dim_ = 0;
    device_bytes_ = 0;
    digest_ = 0;
    cd_omega_host_.clear();
}

bool StrataLoopAdapter::load(const StrataLoopConfig& cfg,
                             int64_t n_layers, int64_t n_embd, int64_t hc,
                             std::string& err) {
    close();
    err.clear();

    if (cfg.path.empty()) {
        err = "strata_loop_adapter: empty adapter path";
        return false;
    }
    if (cfg.num_passes != 2 && cfg.num_passes != 3) {
        err = "strata_loop_adapter: num_passes must be 2 or 3";
        return false;
    }
    if (n_layers <= 0 || n_embd <= 0 || hc <= 0) {
        err = "strata_loop_adapter: model dimensions must be positive";
        return false;
    }

    ParsedSafetensors ps;
    if (!read_safetensors_header(cfg.path, ps, err)) {
        return false;
    }

    if (cfg.num_passes > ps.meta.max_passes_in_file) {
        err = "strata_loop_adapter: requested num_passes=" + std::to_string(cfg.num_passes) +
              " exceeds max_passes_in_file=" + std::to_string(ps.meta.max_passes_in_file);
        return false;
    }
    if (ps.meta.coda_end > n_layers) {
        err = "strata_loop_adapter: coda_end=" + std::to_string(ps.meta.coda_end) +
              " exceeds model n_layers=" + std::to_string(n_layers);
        return false;
    }

    const int64_t hc_dim = hc * n_embd;
    const int n_core = ps.meta.core_end - ps.meta.core_start;
    const int n_coda = ps.meta.coda_end - ps.meta.coda_start;
    const int64_t r_lora = ps.meta.r_lora;
    const int64_t r_mix = ps.meta.r_mix;

    std::ifstream ifs(cfg.path, std::ios::binary);
    if (!ifs.is_open()) {
        err = "strata_loop_adapter: cannot reopen file for payload read: " + cfg.path;
        return false;
    }

    auto fail = [&]() -> bool {
        close();
        return false;
    };

    size_t uploaded_bytes = 0;
    std::vector<float> tmp_f32;
    std::vector<uint16_t> tmp_bf16;
    std::vector<uint16_t> tmp_bf16_T;

    // 1. Cross-pass mixers for core layers
    impl_->mixers.resize(static_cast<size_t>(n_core));
    for (int step = 0; step < n_core; ++step) {
        const int il = ps.meta.core_start + step;
        const std::string pfx = "mixers." + std::to_string(il) + ".";
        MixerWeightsDev& mw = impl_->mixers[static_cast<size_t>(step)];

        const TensorEntry* t_norm = require_tensor_hc_vec(ps, pfx + "norm.weight", hc, n_embd, err);
        if (!t_norm || !load_tensor_f32(ifs, ps, *t_norm, tmp_f32, err)) {
            return fail();
        }
        // CRITICAL: host pre-fold 1.0f + norm weight
        for (float& v : tmp_f32) {
            v = 1.0f + v;
        }
        if (!upload_device(tmp_f32, mw.w1, impl_->device_allocs, uploaded_bytes, err)) {
            return fail();
        }

        const TensorEntry* t_gate = require_tensor_hc_vec(ps, pfx + "gate.weight", hc, n_embd, err);
        if (!t_gate || !load_tensor_f32(ifs, ps, *t_gate, tmp_f32, err)) {
            return fail();
        }
        // Host pre-fold sigmoid(gate)
        for (float& v : tmp_f32) {
            v = 1.0f / (1.0f + std::exp(-v));
        }
        if (!upload_device(tmp_f32, mw.g_sig, impl_->device_allocs, uploaded_bytes, err)) {
            return fail();
        }

        const TensorEntry* t_ma = require_tensor_2d(ps, pfx + "mix_a.weight", r_mix, hc_dim, err);
        if (!t_ma || !load_tensor_bf16(ifs, ps, *t_ma, tmp_bf16, err) ||
            !upload_device(tmp_bf16, mw.mix_a, impl_->device_allocs, uploaded_bytes, err)) {
            return fail();
        }

        const TensorEntry* t_mb = require_tensor_2d(ps, pfx + "mix_b.weight", hc_dim, r_mix, err);
        if (!t_mb || !load_tensor_bf16(ifs, ps, *t_mb, tmp_bf16, err)) {
            return fail();
        }
        transpose_bf16_host(tmp_bf16, hc_dim, r_mix, tmp_bf16_T);
        if (!upload_device(tmp_bf16_T, mw.mix_b_T, impl_->device_allocs, uploaded_bytes, err)) {
            return fail();
        }
    }

    auto load_pair = [&](const std::string& pfx, const std::string& kind,
                         LoraPairDev& pair) -> bool {
        const TensorEntry* ta =
            require_tensor_2d(ps, pfx + kind + "_a.weight", r_lora, n_embd, err);
        if (!ta || !load_tensor_bf16(ifs, ps, *ta, tmp_bf16, err) ||
            !upload_device(tmp_bf16, pair.a, impl_->device_allocs, uploaded_bytes, err)) {
            return false;
        }
        const TensorEntry* tb =
            require_tensor_2d(ps, pfx + kind + "_b.weight", n_embd, r_lora, err);
        if (!tb || !load_tensor_bf16(ifs, ps, *tb, tmp_bf16, err)) {
            return false;
        }
        transpose_bf16_host(tmp_bf16, n_embd, r_lora, tmp_bf16_T);
        if (!upload_device(tmp_bf16_T, pair.b_T, impl_->device_allocs, uploaded_bytes, err)) {
            return false;
        }
        return true;
    };

    // 2. Core LoRAs for pass 1 .. num_passes - 1
    impl_->core_loras.resize(static_cast<size_t>(cfg.num_passes));
    for (int p = 1; p < cfg.num_passes; ++p) {
        impl_->core_loras[static_cast<size_t>(p)].resize(static_cast<size_t>(n_core));
        for (int step = 0; step < n_core; ++step) {
            const int il = ps.meta.core_start + step;
            const std::string pfx = "core_lora.pass_" + std::to_string(p) + "." +
                                    std::to_string(il) + ".";
            BlockLoraDev& bl = impl_->core_loras[static_cast<size_t>(p)][static_cast<size_t>(step)];
            if (!load_pair(pfx, "attn", bl.attn) || !load_pair(pfx, "mlp", bl.mlp)) {
                return fail();
            }
        }
    }

    // 3. Coda LoRAs for selected mode
    const char* coda_sel = loop_coda_mode_name(cfg.coda);
    impl_->coda_loras.resize(static_cast<size_t>(n_coda));
    for (int step = 0; step < n_coda; ++step) {
        const int il = ps.meta.coda_start + step;
        const std::string pfx = std::string("coda_lora.") + coda_sel + "." +
                                std::to_string(il) + ".";
        BlockLoraDev& bl = impl_->coda_loras[static_cast<size_t>(step)];
        if (!load_pair(pfx, "attn", bl.attn) || !load_pair(pfx, "mlp", bl.mlp)) {
            return fail();
        }
    }

    // 4. Per-coda-layer omega clamp [0.0f, 1.0f] kept on host and passed by value to kernel
    const TensorEntry* t_omega = require_tensor_1d(ps, "meta.cd_omega", n_coda, err);
    if (!t_omega || !load_tensor_f32(ifs, ps, *t_omega, cd_omega_host_, err)) {
        return fail();
    }
    for (float& v : cd_omega_host_) {
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
    }

    meta_ = ps.meta;
    num_passes_ = cfg.num_passes;
    coda_ = cfg.coda;
    think_end_id_ = cfg.think_end_id;
    direct_t1_ = (cfg.direct_t1 >= 0) ? (cfg.direct_t1 != 0) : ps.meta.bypass_effort_off;
    n_embd_ = n_embd;
    hc_ = hc;
    hc_dim_ = hc_dim;
    device_bytes_ = uploaded_bytes;
    digest_ = ps.header_digest;
    active_ = true;
    return true;
}

bool StrataLoopAdapter::apply_cross_pass_mixer(int phys, float* R_dev, const float* R_mprev_dev,
                                               float* dn_scratch, float* tmp_scratch,
                                               int n_tok, void* stream,
                                               void* /*cublas_handle*/) const {
    if (!active_ || n_tok <= 0) {
        return active_;
    }
    if (phys < meta_.core_start || phys >= meta_.core_end) {
        return false;
    }
    if (!R_dev || !R_mprev_dev || !dn_scratch || !tmp_scratch) {
        return false;
    }
    const int step = phys - meta_.core_start;
    const MixerWeightsDev& mw = impl_->mixers[static_cast<size_t>(step)];
    const int hcd = static_cast<int>(hc_dim_);
    const int r_mix = meta_.r_mix;
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    for (int t0 = 0; t0 < n_tok; t0 += kGridYChunk) {
        const int nt = (n_tok - t0 < kGridYChunk) ? (n_tok - t0) : kGridYChunk;
        const int64_t r_off = static_cast<int64_t>(t0) * hcd;
        const int64_t tmp_off = static_cast<int64_t>(t0) * r_mix;

        k_dual_mix_norm<<<static_cast<unsigned>(nt), 256, 0, s>>>(
            R_dev + r_off, R_mprev_dev + r_off, mw.w1, dn_scratch + r_off, hcd);

        const dim3 grid_a(static_cast<unsigned>(r_mix), static_cast<unsigned>(nt), 1);
        k_bf16_matvec_silu<<<grid_a, 256, 0, s>>>(
            dn_scratch + r_off, mw.mix_a, tmp_scratch + tmp_off, hcd, r_mix);

        const dim3 grid_b(static_cast<unsigned>((hcd + 255) / 256),
                          static_cast<unsigned>(nt), 1);
        k_bf16_mixer_b_gated_add<<<grid_b, 256, 0, s>>>(
            R_dev + r_off, tmp_scratch + tmp_off, mw.mix_b_T, mw.g_sig, r_mix, hcd);
    }

    return cudaGetLastError() == cudaSuccess;
}

bool StrataLoopAdapter::apply_block_lora(int phys, int pass, bool is_mlp,
                                         const float* mixed_dev, float* bo_dev,
                                         const float* loop_flag_dev, float* tmp_scratch,
                                         int n_tok, void* stream,
                                         void* /*cublas_handle*/) const {
    if (!active_ || n_tok <= 0) {
        return active_;
    }
    if (!has_block_lora(phys, pass)) {
        return false;
    }
    if (!mixed_dev || !bo_dev || !tmp_scratch) {
        return false;
    }

    const bool is_coda = (pass == 0 && phys >= meta_.coda_start && phys < meta_.coda_end);
    const BlockLoraDev* bl = nullptr;
    float cd_omega_val = 1.0f;
    if (is_coda) {
        const int step = phys - meta_.coda_start;
        bl = &impl_->coda_loras[static_cast<size_t>(step)];
        cd_omega_val = cd_omega_host_[static_cast<size_t>(step)];
    } else {
        const int step = phys - meta_.core_start;
        bl = &impl_->core_loras[static_cast<size_t>(pass)][static_cast<size_t>(step)];
    }
    const LoraPairDev& pair = is_mlp ? bl->mlp : bl->attn;
    const int ne = static_cast<int>(n_embd_);
    const int r_lora = meta_.r_lora;
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    for (int t0 = 0; t0 < n_tok; t0 += kGridYChunk) {
        const int nt = (n_tok - t0 < kGridYChunk) ? (n_tok - t0) : kGridYChunk;
        const int64_t x_off = static_cast<int64_t>(t0) * ne;
        const int64_t tmp_off = static_cast<int64_t>(t0) * r_lora;
        const float* flag_ptr = (loop_flag_dev != nullptr) ? (loop_flag_dev + t0) : nullptr;

        const dim3 grid_a(static_cast<unsigned>(r_lora), static_cast<unsigned>(nt), 1);
        k_lora_proj_a<<<grid_a, 256, 0, s>>>(
            mixed_dev + x_off, pair.a, flag_ptr, tmp_scratch + tmp_off, ne, r_lora);

        const dim3 grid_b(static_cast<unsigned>((ne + 255) / 256),
                          static_cast<unsigned>(nt), 1);
        k_lora_proj_b_gated_add<<<grid_b, 256, 0, s>>>(
            bo_dev + x_off, tmp_scratch + tmp_off, pair.b_T, flag_ptr,
            r_lora, ne, is_coda ? 1 : 0, kLoraScale, cd_omega_val);
    }

    return cudaGetLastError() == cudaSuccess;
}

bool StrataLoopAdapter::restore_bypass_rows(float* R_dev, const float* R_m0_dev,
                                            const float* loop_flag_dev,
                                            int n_tok, void* stream) const {
    if (!active_ || n_tok <= 0) {
        return active_;
    }
    if (!R_dev || !R_m0_dev || !loop_flag_dev) {
        return false;
    }
    const int hcd = static_cast<int>(hc_dim_);
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    for (int t0 = 0; t0 < n_tok; t0 += kGridYChunk) {
        const int nt = (n_tok - t0 < kGridYChunk) ? (n_tok - t0) : kGridYChunk;
        const int64_t r_off = static_cast<int64_t>(t0) * hcd;
        const dim3 grid(static_cast<unsigned>((hcd + 255) / 256),
                        static_cast<unsigned>(nt), 1);
        k_restore_bypass_rows<<<grid, 256, 0, s>>>(
            R_dev + r_off, R_m0_dev + r_off, loop_flag_dev + t0, hcd);
    }

    return cudaGetLastError() == cudaSuccess;
}

}  // namespace hydragen
