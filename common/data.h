#pragma once

#include <cstddef>
#include <cstdint>

enum MatrixId : int { MAT_Q = 0, MAT_K = 1, MAT_V = 2 };

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Same (matrix, row, col, seed) always gives the same value in [-1, 1), on any rank or device.
inline float gen_value(int matrix_id, int64_t row, int64_t col, uint64_t seed) {
    uint64_t h = splitmix64(seed);
    h = splitmix64(h ^ static_cast<uint64_t>(matrix_id));
    h = splitmix64(h ^ static_cast<uint64_t>(row));
    h = splitmix64(h ^ static_cast<uint64_t>(col));
    return static_cast<float>((h >> 40) * (2.0 / 16777216.0) - 1.0);
}

// Writes rows [row_begin, row_begin + num_rows) of a matrix into out (num_rows x d, row-major).
inline void fill_rows(float* out, int matrix_id, int row_begin, int num_rows, int d, uint64_t seed) {
    for (int r = 0; r < num_rows; ++r)
        for (int c = 0; c < d; ++c)
            out[static_cast<size_t>(r) * d + c] = gen_value(matrix_id, row_begin + r, c, seed);
}
