#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// QKV file (written by analysis/gpt2_heatmap.py): int32 L, int32 d, then Q, K, V as float32 L x d.
inline bool load_qkv(const std::string& path, int& L, int& d, std::vector<float>& Q,
                     std::vector<float>& K, std::vector<float>& V) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    int32_t header[2] = {0, 0};
    bool ok = fread(header, sizeof(int32_t), 2, f) == 2 && header[0] > 0 && header[1] > 0;
    if (ok) {
        L = header[0];
        d = header[1];
        const size_t n = static_cast<size_t>(L) * d;
        Q.resize(n);
        K.resize(n);
        V.resize(n);
        ok = fread(Q.data(), sizeof(float), n, f) == n && fread(K.data(), sizeof(float), n, f) == n &&
             fread(V.data(), sizeof(float), n, f) == n;
    }
    fclose(f);
    return ok;
}

// Matrix file: int32 rows, int32 cols, then float32 rows x cols.
inline bool save_matrix(const std::string& path, const float* data, int rows, int cols) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    const int32_t header[2] = {rows, cols};
    const size_t n = static_cast<size_t>(rows) * cols;
    const bool ok = fwrite(header, sizeof(int32_t), 2, f) == 2 && fwrite(data, sizeof(float), n, f) == n;
    fclose(f);
    return ok;
}
