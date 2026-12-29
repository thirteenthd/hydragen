// tap_recorder.cpp - async HGTD v1 INT8 tap flight recorder (v0.4.0 M18-A).
#include "hydragen/tap_recorder.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <system_error>

namespace hydragen {
namespace {

namespace fs = std::filesystem;

inline void put_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void put_i32_le(uint8_t* dst, int32_t v) {
    put_u32_le(dst, static_cast<uint32_t>(v));
}

inline void put_u64_le(uint8_t* dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

inline void put_f32_le(uint8_t* dst, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    put_u32_le(dst, bits);
}

inline uint32_t get_u32_le(const uint8_t* src) {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

inline int32_t get_i32_le(const uint8_t* src) {
    return static_cast<int32_t>(get_u32_le(src));
}

inline uint64_t get_u64_le(const uint8_t* src) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8);
    }
    return v;
}

inline float get_f32_le(const uint8_t* src) {
    const uint32_t bits = get_u32_le(src);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

void serialize_header(const HgtdHeader& hdr, uint8_t out[kHgtdHeaderBytes]) {
    std::memset(out, 0, kHgtdHeaderBytes);
    std::memcpy(out, kHgtdMagic, 4);
    put_u32_le(out + 4, hdr.version);
    put_u32_le(out + 8, hdr.n_taps);
    put_u32_le(out + 12, hdr.n_embd);
    for (int i = 0; i < kHgtdMaxTaps; ++i) {
        put_i32_le(out + 16 + i * 4, hdr.tap_layers[i]);
    }
    put_u64_le(out + 48, hdr.n_records);
    put_u32_le(out + 56, hdr.vocab_size);
    put_u32_le(out + 60, hdr.flags);
}

bool deserialize_header(const uint8_t in[kHgtdHeaderBytes], HgtdHeader& hdr, std::string& err) {
    if (std::memcmp(in, kHgtdMagic, 4) != 0) {
        err = "HGTD header magic mismatch";
        return false;
    }
    hdr = HgtdHeader{};
    hdr.version = get_u32_le(in + 4);
    if (hdr.version != kHgtdVersion) {
        err = "HGTD header version unsupported: " + std::to_string(hdr.version);
        return false;
    }
    hdr.n_taps = get_u32_le(in + 8);
    if (hdr.n_taps == 0 || hdr.n_taps > static_cast<uint32_t>(kHgtdMaxTaps)) {
        err = "HGTD header n_taps out of range: " + std::to_string(hdr.n_taps);
        return false;
    }
    hdr.n_embd = get_u32_le(in + 12);
    if (hdr.n_embd == 0) {
        err = "HGTD header n_embd must be > 0";
        return false;
    }
    for (int i = 0; i < kHgtdMaxTaps; ++i) {
        hdr.tap_layers[i] = get_i32_le(in + 16 + i * 4);
    }
    hdr.n_records = get_u64_le(in + 48);
    hdr.vocab_size = get_u32_le(in + 56);
    hdr.flags = get_u32_le(in + 60);
    return true;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

bool parse_shard_index(const std::string& filename, uint64_t& out_idx) {
    static constexpr const char* kPrefix = "tap-";
    static constexpr const char* kSuffix = ".hgtd";
    static constexpr size_t kPrefixLen = 4;
    static constexpr size_t kSuffixLen = 5;
    if (filename.size() <= kPrefixLen + kSuffixLen) return false;
    if (filename.compare(0, kPrefixLen, kPrefix) != 0) return false;
    if (!ends_with(filename, kSuffix)) return false;
    const size_t digits_start = kPrefixLen;
    const size_t digits_end = filename.size() - kSuffixLen;
    uint64_t val = 0;
    for (size_t i = digits_start; i < digits_end; ++i) {
        const unsigned char ch = static_cast<unsigned char>(filename[i]);
        if (!std::isdigit(ch)) return false;
        val = val * 10u + static_cast<uint64_t>(ch - '0');
    }
    out_idx = val;
    return true;
}

std::string format_shard_name(uint64_t idx) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "tap-%06llu.hgtd", static_cast<unsigned long long>(idx));
    return std::string(buf);
}

struct ShardEntry {
    fs::path path;
    std::string name;
    uint64_t idx = 0;
    int64_t size = 0;
};

}  // namespace

bool load_hgtd_file(const std::string& path, HgtdHeader& hdr,
                    std::vector<HgtdRecord>& out_records, std::string& err) {
    out_records.clear();
    std::error_code ec;
    const uint64_t fsize = static_cast<uint64_t>(fs::file_size(path, ec));
    if (ec) {
        err = "HGTD failed to stat file: " + path + ": " + ec.message();
        return false;
    }
    if (fsize < kHgtdHeaderBytes) {
        err = "HGTD file truncated before header: " + path;
        return false;
    }

    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        err = "HGTD failed to open file: " + path;
        return false;
    }

    uint8_t hbuf[kHgtdHeaderBytes];
    if (std::fread(hbuf, 1, kHgtdHeaderBytes, fp) != kHgtdHeaderBytes) {
        std::fclose(fp);
        err = "HGTD failed to read header: " + path;
        return false;
    }

    if (!deserialize_header(hbuf, hdr, err)) {
        std::fclose(fp);
        return false;
    }

    const size_t rec_bytes = hgtd_record_bytes(hdr.n_taps, hdr.n_embd);
    const uint64_t avail = (fsize - kHgtdHeaderBytes) / static_cast<uint64_t>(rec_bytes);
    const uint64_t count = (hdr.n_records > 0) ? std::min<uint64_t>(hdr.n_records, avail) : avail;

    std::vector<uint8_t> rbuf(rec_bytes);
    out_records.reserve(static_cast<size_t>(count));
    const size_t scales_off = 28u;
    const size_t q_off = 28u + 4u * static_cast<size_t>(hdr.n_taps);
    const size_t q_count = static_cast<size_t>(hdr.n_taps) * static_cast<size_t>(hdr.n_embd);

    for (uint64_t i = 0; i < count; ++i) {
        if (std::fread(rbuf.data(), 1, rec_bytes, fp) != rec_bytes) {
            break;
        }
        HgtdRecord rec;
        rec.meta.stream_uid = get_u64_le(rbuf.data() + 0);
        rec.meta.pos = get_i32_le(rbuf.data() + 8);
        rec.meta.token_id = get_i32_le(rbuf.data() + 12);
        rec.meta.next_token_id = get_i32_le(rbuf.data() + 16);
        rec.meta.greedy_teacher_id = get_i32_le(rbuf.data() + 20);
        rec.meta.is_assistant = rbuf[24];
        rec.scales.resize(hdr.n_taps);
        for (uint32_t t = 0; t < hdr.n_taps; ++t) {
            rec.scales[t] = get_f32_le(rbuf.data() + scales_off + static_cast<size_t>(t) * 4u);
        }
        rec.q_taps.resize(q_count);
        std::memcpy(rec.q_taps.data(), rbuf.data() + q_off, q_count);
        out_records.push_back(std::move(rec));
    }

    std::fclose(fp);
    hdr.n_records = static_cast<uint64_t>(out_records.size());
    return true;
}

bool load_hgtd_path(const std::string& path_or_dir, HgtdHeader& hdr,
                    std::vector<HgtdRecord>& out_records, std::string& err) {
    out_records.clear();
    std::error_code ec;
    const fs::path p(path_or_dir);
    if (!fs::exists(p, ec) || ec) {
        err = "HGTD path does not exist: " + path_or_dir;
        return false;
    }
    if (fs::is_regular_file(p, ec)) {
        return load_hgtd_file(path_or_dir, hdr, out_records, err);
    }
    if (!fs::is_directory(p, ec)) {
        err = "HGTD path is neither file nor directory: " + path_or_dir;
        return false;
    }

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(p, ec)) {
        if (ec) break;
        std::error_code fec;
        if (!entry.is_regular_file(fec) || fec) continue;
        const std::string fname = entry.path().filename().string();
        if (ends_with(fname, ".hgtd")) {
            files.push_back(entry.path());
        }
    }
    if (ec) {
        err = "HGTD failed to scan directory: " + path_or_dir + ": " + ec.message();
        return false;
    }
    if (files.empty()) {
        err = "HGTD directory contains no .hgtd files: " + path_or_dir;
        return false;
    }

    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
        return a.filename().string() < b.filename().string();
    });

    bool have_hdr = false;
    for (const auto& f : files) {
        HgtdHeader shdr;
        std::vector<HgtdRecord> srecs;
        if (!load_hgtd_file(f.string(), shdr, srecs, err)) {
            return false;
        }
        if (!have_hdr) {
            hdr = shdr;
            have_hdr = true;
        } else {
            if (shdr.n_taps != hdr.n_taps || shdr.n_embd != hdr.n_embd) {
                err = "HGTD shard shape mismatch in " + f.string();
                return false;
            }
            for (uint32_t t = 0; t < hdr.n_taps; ++t) {
                if (shdr.tap_layers[t] != hdr.tap_layers[t]) {
                    err = "HGTD shard tap_layers mismatch in " + f.string();
                    return false;
                }
            }
        }
        out_records.reserve(out_records.size() + srecs.size());
        for (auto& r : srecs) {
            out_records.push_back(std::move(r));
        }
    }
    hdr.n_records = static_cast<uint64_t>(out_records.size());
    return true;
}

void dequantize_hgtd_taps(const HgtdRecord& rec, uint32_t n_taps, uint32_t n_embd, float* dst) {
    if (!dst) return;
    for (uint32_t t = 0; t < n_taps; ++t) {
        const float scale = (t < rec.scales.size()) ? rec.scales[t] : 0.0f;
        const size_t off = static_cast<size_t>(t) * static_cast<size_t>(n_embd);
        const int8_t* q = rec.q_taps.data() + off;
        float* out = dst + off;
        for (uint32_t c = 0; c < n_embd; ++c) {
            out[c] = static_cast<float>(q[c]) * scale;
        }
    }
}

TapFlightRecorder::~TapFlightRecorder() {
    close();
}

bool TapFlightRecorder::open(const Config& cfg, std::string& err) {
    close();
    if (cfg.dir.empty()) {
        err = "TapFlightRecorder dir must not be empty";
        return false;
    }
    if (cfg.tap_layers.empty() || cfg.tap_layers.size() > static_cast<size_t>(kHgtdMaxTaps)) {
        err = "TapFlightRecorder tap_layers count must be in [1, 8]";
        return false;
    }
    if (cfg.n_embd == 0) {
        err = "TapFlightRecorder n_embd must be > 0";
        return false;
    }
    if (cfg.ring_slots < 8) {
        err = "TapFlightRecorder ring_slots must be >= 8";
        return false;
    }

    std::error_code ec;
    fs::create_directories(cfg.dir, ec);
    if (ec) {
        err = "TapFlightRecorder failed to create directory: " + cfg.dir + ": " + ec.message();
        return false;
    }

    uint64_t next_idx = 1;
    int64_t dir_bytes = 0;
    for (const auto& entry : fs::directory_iterator(cfg.dir, ec)) {
        if (ec) break;
        std::error_code fec;
        if (!entry.is_regular_file(fec) || fec) continue;
        const std::string fname = entry.path().filename().string();
        if (ends_with(fname, ".hgtd")) {
            dir_bytes += static_cast<int64_t>(entry.file_size(fec));
            uint64_t parsed = 0;
            if (parse_shard_index(fname, parsed) && parsed >= next_idx) {
                next_idx = parsed + 1;
            }
        }
    }

    dir_ = cfg.dir;
    tap_layers_ = cfg.tap_layers;
    n_taps_ = static_cast<uint32_t>(cfg.tap_layers.size());
    n_embd_ = cfg.n_embd;
    vocab_size_ = cfg.vocab_size;
    budget_bytes_ = std::max<int64_t>(1LL << 20, cfg.budget_bytes);
    shard_bytes_ = std::max<int64_t>(64LL << 10, cfg.shard_bytes);
    ring_slots_ = cfg.ring_slots;
    record_bytes_ = hgtd_record_bytes(n_taps_, n_embd_);
    next_shard_idx_ = next_idx;
    tracked_dir_bytes_ = dir_bytes;
    shard_fp_ = nullptr;
    active_shard_name_.clear();
    shard_records_ = 0;
    shard_bytes_cur_ = 0;

    const size_t rf = row_floats();
    ring_taps_.assign(static_cast<size_t>(ring_slots_) * rf, 0.0f);
    ring_metas_.assign(static_cast<size_t>(ring_slots_), HgtdRowMeta{});
    head_ = 0;
    tail_ = 0;
    count_ = 0;

    enqueued_rows_.store(0, std::memory_order_relaxed);
    written_rows_.store(0, std::memory_order_relaxed);
    dropped_rows_.store(0, std::memory_order_relaxed);
    shards_opened_.store(0, std::memory_order_relaxed);
    shards_evicted_.store(0, std::memory_order_relaxed);
    bytes_written_.store(0, std::memory_order_relaxed);

    stop_.store(false, std::memory_order_release);
    open_.store(true, std::memory_order_release);
    writer_ = std::thread(&TapFlightRecorder::writer_loop, this);
    return true;
}

void TapFlightRecorder::close() {
    if (writer_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_.store(true, std::memory_order_release);
            open_.store(false, std::memory_order_release);
        }
        cv_.notify_all();
        writer_.join();
    } else {
        open_.store(false, std::memory_order_release);
        stop_.store(true, std::memory_order_release);
    }
    close_active_shard();
    std::vector<float>().swap(ring_taps_);
    std::vector<HgtdRowMeta>().swap(ring_metas_);
    head_ = 0;
    tail_ = 0;
    count_ = 0;
}

int TapFlightRecorder::try_enqueue_rows(const float* host_taps, const HgtdRowMeta* metas, int n_rows) {
    if (n_rows <= 0 || !host_taps || !metas) return 0;
    if (!open_.load(std::memory_order_acquire)) return 0;

    int accepted = 0;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!open_.load(std::memory_order_relaxed) || stop_.load(std::memory_order_relaxed)) {
            return 0;
        }
        const size_t rf = row_floats();
        const int free_slots = ring_slots_ - static_cast<int>(count_);
        accepted = std::min(n_rows, std::max(0, free_slots));
        for (int i = 0; i < accepted; ++i) {
            std::memcpy(ring_taps_.data() + tail_ * rf,
                        host_taps + static_cast<size_t>(i) * rf,
                        rf * sizeof(float));
            ring_metas_[tail_] = metas[i];
            tail_ = (tail_ + 1u) % static_cast<size_t>(ring_slots_);
        }
        count_ += static_cast<size_t>(accepted);
        const int dropped = n_rows - accepted;
        enqueued_rows_.fetch_add(accepted, std::memory_order_relaxed);
        if (dropped > 0) {
            dropped_rows_.fetch_add(dropped, std::memory_order_relaxed);
        }
    }
    if (accepted > 0) {
        cv_.notify_one();
    }
    return accepted;
}

TapFlightRecorder::Stats TapFlightRecorder::stats() const {
    Stats s;
    s.enqueued_rows = enqueued_rows_.load(std::memory_order_relaxed);
    s.written_rows = written_rows_.load(std::memory_order_relaxed);
    s.dropped_rows = dropped_rows_.load(std::memory_order_relaxed);
    s.shards_opened = shards_opened_.load(std::memory_order_relaxed);
    s.shards_evicted = shards_evicted_.load(std::memory_order_relaxed);
    s.bytes_written = bytes_written_.load(std::memory_order_relaxed);
    return s;
}

void TapFlightRecorder::enforce_budget(int64_t upcoming_bytes) {
    std::error_code ec;
    int64_t total_bytes = 0;
    std::vector<ShardEntry> candidates;
    for (const auto& entry : fs::directory_iterator(dir_, ec)) {
        if (ec) break;
        std::error_code fec;
        if (!entry.is_regular_file(fec) || fec) continue;
        const std::string fname = entry.path().filename().string();
        if (!ends_with(fname, ".hgtd")) continue;
        const int64_t sz = static_cast<int64_t>(entry.file_size(fec));
        if (fec) continue;
        total_bytes += sz;
        if (fname == active_shard_name_) continue;
        uint64_t idx = 0;
        if (parse_shard_index(fname, idx)) {
            candidates.push_back(ShardEntry{entry.path(), fname, idx, sz});
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const ShardEntry& a, const ShardEntry& b) {
        if (a.idx != b.idx) return a.idx < b.idx;
        return a.name < b.name;
    });
    for (const auto& cand : candidates) {
        if (total_bytes + upcoming_bytes <= budget_bytes_) break;
        std::error_code rec;
        if (fs::remove(cand.path, rec) && !rec) {
            total_bytes -= cand.size;
            shards_evicted_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    tracked_dir_bytes_ = total_bytes;
}

bool TapFlightRecorder::open_next_shard() {
    close_active_shard();
    enforce_budget(static_cast<int64_t>(kHgtdHeaderBytes + record_bytes_));
    const std::string fname = format_shard_name(next_shard_idx_++);
    const fs::path fpath = fs::path(dir_) / fname;
    std::FILE* fp = std::fopen(fpath.string().c_str(), "wb");
    if (!fp) {
        std::fprintf(stderr, "hydragen: TapFlightRecorder failed to open shard %s\n", fpath.string().c_str());
        return false;
    }

    HgtdHeader hdr;
    hdr.version = kHgtdVersion;
    hdr.n_taps = n_taps_;
    hdr.n_embd = n_embd_;
    for (uint32_t i = 0; i < n_taps_; ++i) {
        hdr.tap_layers[i] = tap_layers_[i];
    }
    hdr.n_records = 0;
    hdr.vocab_size = vocab_size_;
    hdr.flags = 0;

    uint8_t hbuf[kHgtdHeaderBytes];
    serialize_header(hdr, hbuf);
    if (std::fwrite(hbuf, 1, kHgtdHeaderBytes, fp) != kHgtdHeaderBytes) {
        std::fclose(fp);
        std::fprintf(stderr, "hydragen: TapFlightRecorder failed to write header %s\n", fpath.string().c_str());
        return false;
    }

    shard_fp_ = fp;
    active_shard_name_ = fname;
    shard_records_ = 0;
    shard_bytes_cur_ = static_cast<int64_t>(kHgtdHeaderBytes);
    tracked_dir_bytes_ += static_cast<int64_t>(kHgtdHeaderBytes);
    shards_opened_.fetch_add(1, std::memory_order_relaxed);
    bytes_written_.fetch_add(static_cast<int64_t>(kHgtdHeaderBytes), std::memory_order_relaxed);
    return true;
}

void TapFlightRecorder::close_active_shard() {
    if (!shard_fp_) return;
    if (std::fseek(shard_fp_, 48, SEEK_SET) == 0) {
        uint8_t cnt[8];
        put_u64_le(cnt, shard_records_);
        (void) std::fwrite(cnt, 1, sizeof(cnt), shard_fp_);
    }
    std::fflush(shard_fp_);
    std::fclose(shard_fp_);
    shard_fp_ = nullptr;
    active_shard_name_.clear();
    shard_records_ = 0;
    shard_bytes_cur_ = 0;
}

bool TapFlightRecorder::write_record(const float* taps, const HgtdRowMeta& meta,
                                     std::vector<uint8_t>& rec_buf) {
    if (shard_fp_ && shard_bytes_cur_ + static_cast<int64_t>(record_bytes_) > shard_bytes_) {
        close_active_shard();
    }
    if (!shard_fp_) {
        if (!open_next_shard()) return false;
    } else if (tracked_dir_bytes_ + static_cast<int64_t>(record_bytes_) > budget_bytes_) {
        enforce_budget(static_cast<int64_t>(record_bytes_));
    }

    rec_buf.resize(record_bytes_);
    uint8_t* dst = rec_buf.data();
    put_u64_le(dst + 0, meta.stream_uid);
    put_i32_le(dst + 8, meta.pos);
    put_i32_le(dst + 12, meta.token_id);
    put_i32_le(dst + 16, meta.next_token_id);
    put_i32_le(dst + 20, meta.greedy_teacher_id);
    dst[24] = meta.is_assistant;
    dst[25] = 0;
    dst[26] = 0;
    dst[27] = 0;

    const size_t scales_off = 28u;
    const size_t q_off = 28u + 4u * static_cast<size_t>(n_taps_);
    for (uint32_t t = 0; t < n_taps_; ++t) {
        const float* src = taps + static_cast<size_t>(t) * static_cast<size_t>(n_embd_);
        float max_abs = 0.0f;
        for (uint32_t c = 0; c < n_embd_; ++c) {
            const float v = src[c];
            if (std::isfinite(v)) {
                const float av = std::fabs(v);
                if (av > max_abs) max_abs = av;
            }
        }
        const float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
        put_f32_le(dst + scales_off + static_cast<size_t>(t) * 4u, scale);

        int8_t* q = reinterpret_cast<int8_t*>(dst + q_off + static_cast<size_t>(t) * static_cast<size_t>(n_embd_));
        if (scale == 0.0f) {
            std::memset(q, 0, static_cast<size_t>(n_embd_));
        } else {
            for (uint32_t c = 0; c < n_embd_; ++c) {
                const float v = std::isfinite(src[c]) ? src[c] : 0.0f;
                const float scaled = std::clamp(v / scale, -127.0f, 127.0f);
                q[c] = static_cast<int8_t>(std::lrintf(scaled));
            }
        }
    }

    if (std::fwrite(rec_buf.data(), 1, record_bytes_, shard_fp_) != record_bytes_) {
        std::fprintf(stderr, "hydragen: TapFlightRecorder write error\n");
        return false;
    }

    ++shard_records_;
    shard_bytes_cur_ += static_cast<int64_t>(record_bytes_);
    tracked_dir_bytes_ += static_cast<int64_t>(record_bytes_);
    written_rows_.fetch_add(1, std::memory_order_relaxed);
    bytes_written_.fetch_add(static_cast<int64_t>(record_bytes_), std::memory_order_relaxed);
    return true;
}

void TapFlightRecorder::writer_loop() {
    const size_t rf = row_floats();
    std::vector<float> local_taps(rf);
    std::vector<uint8_t> rec_buf(record_bytes_);
    HgtdRowMeta local_meta{};

    for (;;) {
        bool has_row = false;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [this] {
                return count_ > 0 || stop_.load(std::memory_order_acquire);
            });
            if (count_ > 0) {
                std::memcpy(local_taps.data(), ring_taps_.data() + head_ * rf, rf * sizeof(float));
                local_meta = ring_metas_[head_];
                head_ = (head_ + 1u) % static_cast<size_t>(ring_slots_);
                --count_;
                has_row = true;
            } else if (stop_.load(std::memory_order_acquire)) {
                break;
            }
        }
        if (has_row) {
            (void) write_record(local_taps.data(), local_meta, rec_buf);
        }
    }
    close_active_shard();
}

}  // namespace hydragen
