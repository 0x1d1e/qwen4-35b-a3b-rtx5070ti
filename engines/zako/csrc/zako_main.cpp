// zako — Unified Native Blackwell sm_120a Engine for Qwen4-35B-A3B (LAMQ + Cyber Q4_K_M)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include <unistd.h>

namespace fs = std::filesystem;

static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static void print_usage() {
    fprintf(stderr,
        "zako — Unified Native Blackwell sm_120a Engine (LAMQ 262K + Cyber Q4_K_M 131K)\n"
        "Usage:\n"
        "  zako --model <dir_with_manifest.json | model.q4iq> [backend options...]\n"
        "  zako --backend <lamq|cyber> [backend options...]\n"
        "\nUnified flags auto-mapped for both backends:\n"
        "  --model <path>       Auto-detects LAMQ dir (manifest.json) vs Cyber (.q4iq)\n"
        "  --prompt-ids <csv>   Token IDs (mapped to --ids on Cyber)\n"
        "  --max-tokens <N>     Max generated tokens (mapped to --max-new on Cyber)\n"
        "  --max-seq <N>        Max sequence length\n"
    );
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string backend;
    std::string model_path;
    bool has_ple_gguf = false;
    bool has_expert_profile = false;
    std::vector<std::string> raw_args;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        }
        if (a == "--backend" && i + 1 < argc) {
            backend = argv[++i];
            continue;
        }
        if ((a == "--model" || a == "--model-dir") && i + 1 < argc) {
            model_path = argv[++i];
            raw_args.push_back(a);
            raw_args.push_back(model_path);
            continue;
        }
        if (a == "--ple-gguf") has_ple_gguf = true;
        if (a == "--expert-profile") has_expert_profile = true;
        raw_args.push_back(a);
    }

    if (backend.empty()) {
        if (!model_path.empty()) {
            if (ends_with(model_path, ".q4iq") || ends_with(model_path, ".gguf")) {
                backend = "cyber";
            } else if (fs::is_directory(model_path) && fs::exists(fs::path(model_path) / "manifest.json")) {
                backend = "lamq";
            } else if (fs::is_regular_file(model_path)) {
                backend = "cyber";
            } else {
                backend = "lamq";
            }
        } else {
            backend = "lamq";
        }
    }

    fs::path self_dir = fs::canonical("/proc/self/exe").parent_path();
    fs::path bin_path = self_dir / (backend == "cyber" ? "zako-cyber" : "zako-lamq");
    if (!fs::exists(bin_path)) {
        fprintf(stderr, "[zako] Missing backend binary: %s (run `make -C engines/zako`)\n", bin_path.c_str());
        return 1;
    }

    std::vector<std::string> fwd;
    fwd.push_back(bin_path.string());

    for (size_t i = 0; i < raw_args.size(); ++i) {
        const std::string& a = raw_args[i];
        if (backend == "lamq") {
            if (a == "--model") fwd.push_back("--model-dir");
            else if (a == "--ids") fwd.push_back("--prompt-ids");
            else if (a == "--max-new") fwd.push_back("--max-tokens");
            else fwd.push_back(a);
        } else {
            if (a == "--model-dir") fwd.push_back("--model");
            else if (a == "--prompt-ids") fwd.push_back("--ids");
            else if (a == "--max-tokens") fwd.push_back("--max-new");
            else fwd.push_back(a);
        }
    }

    if (backend == "cyber" && !model_path.empty()) {
        fs::path mp(model_path);
        if (!has_ple_gguf && mp.has_parent_path() && fs::exists(mp.parent_path())) {
            for (const auto& entry : fs::directory_iterator(mp.parent_path())) {
                if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
                    fwd.push_back("--ple-gguf");
                    fwd.push_back(entry.path().string());
                    break;
                }
            }
        }
        if (!has_expert_profile) {
            fs::path prof = self_dir / "profiles" / "expert_profile_q4ep.bin";
            if (fs::exists(prof)) {
                fwd.push_back("--expert-profile");
                fwd.push_back(prof.string());
            }
        }
    }

    std::vector<char*> cargv;
    cargv.reserve(fwd.size() + 1);
    for (auto& s : fwd) cargv.push_back(const_cast<char*>(s.c_str()));
    cargv.push_back(nullptr);

    execv(bin_path.c_str(), cargv.data());
    perror("[zako] execv failed");
    return 127;
}
