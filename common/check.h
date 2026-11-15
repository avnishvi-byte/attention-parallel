#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

constexpr float TOLERANCE = 1e-4f;
constexpr int FULL_CHECK_MAX_L = 2048;

// Serial, double precision attention for a single query row q against the first num_keys keys.
inline void reference_row(const float* q, const float* K, const float* V, int num_keys, int d,
                          float scale, float* out) {
    std::vector<double> s(num_keys);
    double row_max = -INFINITY;
    for (int j = 0; j < num_keys; ++j) {
        double dot = 0.0;
        for (int k = 0; k < d; ++k) dot += static_cast<double>(q[k]) * K[static_cast<size_t>(j) * d + k];
        s[j] = dot * scale;
        row_max = std::max(row_max, s[j]);
    }
    double sum = 0.0;
    for (int j = 0; j < num_keys; ++j) {
        s[j] = std::exp(s[j] - row_max);
        sum += s[j];
    }
    for (int k = 0; k < d; ++k) {
        double acc = 0.0;
        for (int j = 0; j < num_keys; ++j) acc += s[j] * V[static_cast<size_t>(j) * d + k];
        out[k] = static_cast<float>(acc / sum);
    }
}

// n distinct random indices from [0, count), sorted; all of them if n >= count.
inline std::vector<int> sample_rows(int count, int n, uint64_t seed) {
    std::vector<int> rows(count);
    std::iota(rows.begin(), rows.end(), 0);
    if (n >= count) return rows;
    std::mt19937_64 rng(seed);
    std::shuffle(rows.begin(), rows.end(), rng);
    rows.resize(n);
    std::sort(rows.begin(), rows.end());
    return rows;
}

inline std::vector<int> pick_check_rows(int L, int n, uint64_t seed) {
    return L <= FULL_CHECK_MAX_L ? sample_rows(L, L, seed) : sample_rows(L, n, seed);
}

// Max |O - reference| over the given rows. Q and O hold local rows; K and V hold all L keys.
// With causal, row r only sees keys 0..r (used only where local rows are the global rows).
inline float check_output(const float* Q, const float* K, const float* V, const float* O,
                          int L, int d, float scale, const std::vector<int>& rows,
                          bool causal = false) {
    std::vector<float> ref(d);
    float max_err = 0.0f;
    for (int r : rows) {
        const int num_keys = causal ? r + 1 : L;
        reference_row(Q + static_cast<size_t>(r) * d, K, V, num_keys, d, scale, ref.data());
        for (int k = 0; k < d; ++k)
            max_err = std::max(max_err, std::fabs(O[static_cast<size_t>(r) * d + k] - ref[k]));
    }
    return max_err;
}

inline const char* status_of(float max_err) {
    return max_err < TOLERANCE ? "PASS" : "FAIL";
}
