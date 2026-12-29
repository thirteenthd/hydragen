// engine/src/hydragen/hydragen_train_drafter.cpp - CLI entrypoint for M18-B DF2P micro-trainer.
#include "hydragen/drafter_trainer.hpp"
#include "hydragen/tap_recorder.hpp"

#include "strata/artifact/gguf_split.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s --base-drafter <in.df2p> --taps <dir_or_file.hgtd> --out <out.df2p> "
        "[--gguf <path>] [--ple-gguf <path>] [--pack <dir>] "
        "[--steps <int>] [--lr <float>] [--weight-decay <float>] [--rank <int>] "
        "[--max-vocab-sub <int>] [--val-frac <float>] [--seed <uint64>] [--device <int>]\n",
        argv0);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') { out += "\\n"; }
        else if (c == '\r') { out += "\\r"; }
        else if (c == '\t') { out += "\\t"; }
        else out.push_back(c);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    hydragen::DrafterTrainConfig cfg;
    std::string gguf_path;
    std::string ple_gguf_path;
    std::string pack_dir;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "hydragen_train_drafter: missing value for %s\n", opt);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--base-drafter") {
            cfg.base_drafter_path = need("--base-drafter");
        } else if (arg == "--taps") {
            cfg.taps_path = need("--taps");
        } else if (arg == "--out") {
            cfg.out_path = need("--out");
        } else if (arg == "--pack") {
            pack_dir = need("--pack");
        } else if (arg == "--gguf") {
            gguf_path = need("--gguf");
        } else if (arg == "--ple-gguf") {
            ple_gguf_path = need("--ple-gguf");
        } else if (arg == "--steps") {
            cfg.steps = std::atoi(need("--steps"));
        } else if (arg == "--lr") {
            cfg.lr = (float) std::atof(need("--lr"));
        } else if (arg == "--weight-decay") {
            cfg.weight_decay = (float) std::atof(need("--weight-decay"));
        } else if (arg == "--rank") {
            cfg.rank = std::atoi(need("--rank"));
        } else if (arg == "--max-vocab-sub") {
            cfg.max_vocab_sub = std::atoi(need("--max-vocab-sub"));
        } else if (arg == "--val-frac") {
            cfg.val_frac = (float) std::atof(need("--val-frac"));
        } else if (arg == "--seed") {
            cfg.seed = std::strtoull(need("--seed"), nullptr, 10);
        } else if (arg == "--device") {
            cfg.device = std::atoi(need("--device"));
        } else {
            std::fprintf(stderr, "hydragen_train_drafter: unknown option %s\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (cfg.base_drafter_path.empty() || cfg.taps_path.empty() || cfg.out_path.empty()) {
        std::fprintf(stderr, "hydragen_train_drafter: --base-drafter, --taps, and --out are required\n");
        print_usage(argv[0]);
        return 2;
    }

    if (!gguf_path.empty()) {
        cfg.gguf_shards = strata::gguf_split_paths(gguf_path);
        if (cfg.gguf_shards.empty()) cfg.gguf_shards.push_back(gguf_path);
    } else if (!pack_dir.empty()) {
        std::error_code ec;
        const std::filesystem::path pd(pack_dir);
        if (std::filesystem::is_directory(pd, ec)) {
            for (const auto& entry : std::filesystem::directory_iterator(pd, ec)) {
                if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
                    cfg.gguf_shards = strata::gguf_split_paths(entry.path().string());
                    break;
                }
            }
        }
        if (cfg.gguf_shards.empty()) {
            std::fprintf(stderr, "hydragen_train_drafter: --pack %s contains no GGUF files; pass --gguf <path>\n",
                         pack_dir.c_str());
            return 2;
        }
    } else {
        std::fprintf(stderr, "hydragen_train_drafter: --gguf <path> (or --pack <dir> containing GGUF shards) is required\n");
        return 2;
    }

    if (!ple_gguf_path.empty()) {
        auto norm_path = [](const std::string& p) -> std::string {
            std::error_code ec;
            auto c = std::filesystem::weakly_canonical(std::filesystem::path(p), ec);
            if (ec) c = std::filesystem::path(p).lexically_normal();
            return c.string();
        };
        const std::string ple_norm = norm_path(ple_gguf_path);
        bool dup = false;
        for (const auto& existing : cfg.gguf_shards) {
            if (norm_path(existing) == ple_norm) {
                dup = true;
                break;
            }
        }
        if (!dup) cfg.gguf_shards.push_back(ple_gguf_path);
    }

    hydragen::DrafterTrainResult res;
    if (!hydragen::train_dflash2_drafter(cfg, res)) {
        std::printf("{\"status\":\"error\",\"error\":\"%s\",\"elapsed_ms\":%.3f}\n",
                    json_escape(res.err).c_str(), res.elapsed_ms);
        return 1;
    }

    const double peak_vram_mib = (double) res.peak_vram_bytes / 1048576.0;
    std::printf("{\"status\":\"ok\",\"steps\":%d,\"n_records\":%lld,\"train_windows\":%lld,"
                "\"val_windows\":%lld,\"vocab_sub\":%lld,\"step0_parity_max_abs\":%.9g,"
                "\"train_loss_init\":%.6f,\"train_loss_final\":%.6f,"
                "\"val_loss_init\":%.6f,\"val_loss_final\":%.6f,"
                "\"val_top1_init\":%.6f,\"val_top1_final\":%.6f,"
                "\"peak_vram_mib\":%.2f,\"elapsed_ms\":%.3f}\n",
                res.steps_run,
                (long long) res.n_records,
                (long long) res.n_windows_train,
                (long long) res.n_windows_val,
                (long long) res.vocab_sub_size,
                (double) res.step0_parity_max_abs,
                res.train_loss_init,
                res.train_loss_final,
                res.val_loss_init,
                res.val_loss_final,
                res.val_top1_init,
                res.val_top1_final,
                peak_vram_mib,
                res.elapsed_ms);
    return 0;
}
