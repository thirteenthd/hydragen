// tap_recorder.hpp - async HGTD v1 INT8 tap flight recorder (v0.4.0 M18-A).
//
// 100% CUDA-header-free and C++20 portable across MSVC and GCC.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace hydragen {

inline constexpr char kHgtdMagic[4] = {'H', 'G', 'T', 'D'};
inline constexpr uint32_t kHgtdVersion = 1;
inline constexpr int kHgtdMaxTaps = 8;
inline constexpr size_t kHgtdHeaderBytes = 64;

struct HgtdHeader {
    uint32_t version = kHgtdVersion;
    uint32_t n_taps = 0;
    uint32_t n_embd = 0;
    int32_t tap_layers[kHgtdMaxTaps] = {-1, -1, -1, -1, -1, -1, -1, -1};
    uint64_t n_records = 0;
    uint32_t vocab_size = 0;
    uint32_t flags = 0;
};

struct HgtdRowMeta {
    uint64_t stream_uid = 0;
    int32_t pos = 0;
    int32_t token_id = -1;
    int32_t next_token_id = -1;
    int32_t greedy_teacher_id = -1;
    uint8_t is_assistant = 0;
};

struct HgtdRecord {
    HgtdRowMeta meta;
    std::vector<float> scales;   // [n_taps]
    std::vector<int8_t> q_taps;  // [n_taps * n_embd]
};

inline size_t hgtd_record_bytes(uint32_t n_taps, uint32_t n_embd) {
    return 28u + 4u * (size_t) n_taps + (size_t) n_taps * (size_t) n_embd;
}

bool load_hgtd_file(const std::string& path, HgtdHeader& hdr,
                    std::vector<HgtdRecord>& out_records, std::string& err);
bool load_hgtd_path(const std::string& path_or_dir, HgtdHeader& hdr,
                    std::vector<HgtdRecord>& out_records, std::string& err);
void dequantize_hgtd_taps(const HgtdRecord& rec, uint32_t n_taps, uint32_t n_embd, float* dst);

class TapFlightRecorder {
public:
    struct Config {
        std::string dir;
        std::vector<int> tap_layers;
        uint32_t n_embd = 0;
        uint32_t vocab_size = 0;
        int64_t budget_bytes = 512LL << 20;
        int64_t shard_bytes = 32LL << 20;
        int ring_slots = 192;
    };
    struct Stats {
        int64_t enqueued_rows = 0;
        int64_t written_rows = 0;
        int64_t dropped_rows = 0;
        int64_t shards_opened = 0;
        int64_t shards_evicted = 0;
        int64_t bytes_written = 0;
    };

    TapFlightRecorder() = default;
    ~TapFlightRecorder();
    TapFlightRecorder(const TapFlightRecorder&) = delete;
    TapFlightRecorder& operator=(const TapFlightRecorder&) = delete;

    bool open(const Config& cfg, std::string& err);
    void close();
    bool is_open() const { return open_.load(std::memory_order_acquire); }
    size_t row_floats() const { return (size_t) n_taps_ * (size_t) n_embd_; }
    int try_enqueue_rows(const float* host_taps, const HgtdRowMeta* metas, int n_rows);
    bool try_enqueue_row(const float* host_taps, const HgtdRowMeta& meta) {
        return try_enqueue_rows(host_taps, &meta, 1) == 1;
    }
    Stats stats() const;

private:
    void writer_loop();
    bool open_next_shard();
    void close_active_shard();
    void enforce_budget(int64_t upcoming_bytes);
    bool write_record(const float* taps, const HgtdRowMeta& meta, std::vector<uint8_t>& rec_buf);

    std::atomic<bool> open_{false};
    std::atomic<bool> stop_{false};

    std::string dir_;
    std::vector<int> tap_layers_;
    uint32_t n_taps_ = 0;
    uint32_t n_embd_ = 0;
    uint32_t vocab_size_ = 0;
    int64_t budget_bytes_ = 512LL << 20;
    int64_t shard_bytes_ = 32LL << 20;
    int ring_slots_ = 0;
    size_t record_bytes_ = 0;

    std::vector<float> ring_taps_;
    std::vector<HgtdRowMeta> ring_metas_;
    size_t head_ = 0;
    size_t tail_ = 0;
    size_t count_ = 0;

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::thread writer_;

    std::atomic<int64_t> enqueued_rows_{0};
    std::atomic<int64_t> written_rows_{0};
    std::atomic<int64_t> dropped_rows_{0};
    std::atomic<int64_t> shards_opened_{0};
    std::atomic<int64_t> shards_evicted_{0};
    std::atomic<int64_t> bytes_written_{0};

    // Writer-thread-only shard state.
    std::FILE* shard_fp_ = nullptr;
    std::string active_shard_name_;
    uint64_t next_shard_idx_ = 1;
    uint64_t shard_records_ = 0;
    int64_t shard_bytes_cur_ = 0;
    int64_t tracked_dir_bytes_ = 0;
};

}  // namespace hydragen
