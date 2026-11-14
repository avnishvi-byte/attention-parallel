#pragma once

#include <cstdio>
#include <string>

struct ResultRow {
    std::string version;
    int L = 0;
    int d = 0;
    int workers = 0;
    double time_ms = 0.0;
    double comm_ms = 0.0;
    double compute_ms = 0.0;
    double h2d_ms = 0.0;
    double gflops = 0.0;
    float max_abs_err = 0.0f;
    std::string status;
};

inline void print_result(const ResultRow& r) {
    printf("%s L=%d d=%d workers=%d time=%.3f ms (comm %.3f, compute %.3f, h2d %.3f) "
           "%.2f GFLOP/s max_abs_err=%.3e %s\n",
           r.version.c_str(), r.L, r.d, r.workers, r.time_ms, r.comm_ms, r.compute_ms, r.h2d_ms,
           r.gflops, r.max_abs_err, r.status.c_str());
}

inline void append_csv(const std::string& path, const ResultRow& r) {
    if (path.empty()) return;
    FILE* f = fopen(path.c_str(), "a");
    if (!f) {
        fprintf(stderr, "could not open %s for writing\n", path.c_str());
        return;
    }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
        fprintf(f, "version,L,d,workers,time_ms,comm_ms,compute_ms,h2d_ms,gflops,max_abs_err,status\n");
    fprintf(f, "%s,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.3f,%.3e,%s\n", r.version.c_str(), r.L, r.d,
            r.workers, r.time_ms, r.comm_ms, r.compute_ms, r.h2d_ms, r.gflops, r.max_abs_err,
            r.status.c_str());
    fclose(f);
}
