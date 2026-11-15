#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

struct Args {
    int L = 1024;
    int d = 64;
    int reps = 10;
    int check_rows = 64;
    uint64_t seed = 42;
    std::string csv;
    std::string kernel = "naive";
    std::string load;
    std::string dump_probs;
    bool demo = false;
    bool causal = false;
};

inline void usage_and_exit(const char* prog) {
    fprintf(stderr,
            "usage: %s [--L N] [--d N] [--reps N] [--check-rows N] [--seed N] [--csv FILE]\n"
            "          [--kernel naive|tiled] [--demo] [--causal] [--load FILE] [--dump-probs FILE]\n",
            prog);
    exit(1);
}

inline Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        auto value = [&]() -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", flag.c_str());
                usage_and_exit(argv[0]);
            }
            return argv[++i];
        };
        if (flag == "--L") a.L = atoi(value());
        else if (flag == "--d") a.d = atoi(value());
        else if (flag == "--reps") a.reps = atoi(value());
        else if (flag == "--check-rows") a.check_rows = atoi(value());
        else if (flag == "--seed") a.seed = strtoull(value(), nullptr, 10);
        else if (flag == "--csv") a.csv = value();
        else if (flag == "--kernel") a.kernel = value();
        else if (flag == "--demo") a.demo = true;
        else if (flag == "--causal") a.causal = true;
        else if (flag == "--load") a.load = value();
        else if (flag == "--dump-probs") a.dump_probs = value();
        else {
            fprintf(stderr, "unknown option %s\n", flag.c_str());
            usage_and_exit(argv[0]);
        }
    }
    if (a.L <= 0 || a.d <= 0 || a.reps <= 0 || a.check_rows <= 0) {
        fprintf(stderr, "L, d, reps and check-rows must be positive\n");
        exit(1);
    }
    if (a.kernel != "naive" && a.kernel != "tiled") {
        fprintf(stderr, "--kernel must be naive or tiled\n");
        exit(1);
    }
    return a;
}
