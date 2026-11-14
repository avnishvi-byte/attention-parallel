#pragma once

#include <algorithm>
#include <vector>

inline double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// 4 * L * L * d floating point operations (softmax ignored), converted to GFLOP/s.
inline double attention_gflops(int L, int d, double ms) {
    return ms > 0.0 ? 4.0 * L * L * d / (ms * 1e6) : 0.0;
}
