# common/check.h

**What this file is for:** correctness. It contains a slow but trustworthy CPU computation of attention
for one row (the "reference"), a way to choose which rows to check, and a function that measures the
largest difference between a version's output and the reference.

**Used by:** every program. `cpu_omp`, `gpu_attention` and `mpi_gpu` all call `check_output`.

## The code, chunk by chunk

### Chunk 1 (lines 1 to 9)

```cpp
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

```

`#pragma once` and the standard headers: `<algorithm>` (`std::max`, `std::shuffle`, `std::sort`),
`<cmath>` (`std::exp`, `std::fabs`, `INFINITY`), `<cstdint>` (`uint64_t`), `<numeric>` (`std::iota`),
`<random>` (`std::mt19937_64`), `<vector>`.

### Chunk 2 (lines 10 to 12)

```cpp
constexpr float TOLERANCE = 1e-4f;
constexpr int FULL_CHECK_MAX_L = 2048;

```

Two constants. `TOLERANCE = 1e-4` is the PASS threshold for the max absolute error. FP32 results
usually differ from the double precision reference by about 1e-7, so 1e-4 leaves a big safety margin
while still catching any real bug (a wrong index gives errors of size 0.01 to 1). `FULL_CHECK_MAX_L =
2048` is the size up to which every row is checked. `constexpr` means the value is known at compile time.

### Chunk 3 (lines 13 to 15)

```cpp
// Serial, double precision attention for a single query row q against the first num_keys keys.
inline void reference_row(const float* q, const float* K, const float* V, int num_keys, int d,
                          float scale, float* out) {
```

The reference for one query row. `q` points to the d numbers of that query, `K` and `V` hold all keys
and values, and only the first `num_keys` keys are used (all L normally, or i + 1 with the causal mask).
The result, d numbers, is written to `out`.

### Chunk 4 (lines 16 to 17)

```cpp
    std::vector<double> s(num_keys);
    double row_max = -INFINITY;
```

`s` holds the scores of this row in `double` precision (about 16 significant digits instead of about 7
for `float`), which makes the reference much more accurate than any version being tested.
`row_max` starts at minus infinity so that any real score is larger.

### Chunk 5 (lines 18 to 23)

```cpp
    for (int j = 0; j < num_keys; ++j) {
        double dot = 0.0;
        for (int k = 0; k < d; ++k) dot += static_cast<double>(q[k]) * K[static_cast<size_t>(j) * d + k];
        s[j] = dot * scale;
        row_max = std::max(row_max, s[j]);
    }
```

For every key j: compute the dot product of q and key j (multiply matching elements and add), scale it
by 1 / sqrt(d), store it, and remember the largest score seen so far. Key j starts at position `j * d`
in the row-major array K. Each `float` is converted to `double` before multiplying.

### Chunk 6 (lines 24 to 28)

```cpp
    double sum = 0.0;
    for (int j = 0; j < num_keys; ++j) {
        s[j] = std::exp(s[j] - row_max);
        sum += s[j];
    }
```

The numerically stable softmax, part 1. Subtracting `row_max` before `exp` means the largest value
becomes exp(0) = 1 and nothing can overflow (exp of a large number like 100 would be about 10^43, and
exp(1000) is infinity). Mathematically the result is identical, because the same factor cancels in the
division later. `sum` collects the total.

### Chunk 7 (lines 29 to 34)

```cpp
    for (int k = 0; k < d; ++k) {
        double acc = 0.0;
        for (int j = 0; j < num_keys; ++j) acc += s[j] * V[static_cast<size_t>(j) * d + k];
        out[k] = static_cast<float>(acc / sum);
    }
}
```

The output: for every column k of V, add up `s[j] * V[j][k]` over all keys, then divide by `sum`.
Dividing once at the end is the same as normalizing every probability first, but cheaper. The result is
stored as `float`. Line 34 closes the function.

### Chunk 8 (lines 35 to 37)

```cpp

// n distinct random indices from [0, count), sorted; all of them if n >= count.
inline std::vector<int> sample_rows(int count, int n, uint64_t seed) {
```

`sample_rows` returns `n` different random row numbers between 0 and `count - 1`, sorted, or all rows
when `n >= count`.

### Chunk 9 (lines 38 to 40)

```cpp
    std::vector<int> rows(count);
    std::iota(rows.begin(), rows.end(), 0);
    if (n >= count) return rows;
```

`std::iota` fills the list with 0, 1, 2, ..., count - 1. If every row is wanted, return that list directly.

### Chunk 10 (lines 41 to 46)

```cpp
    std::mt19937_64 rng(seed);
    std::shuffle(rows.begin(), rows.end(), rng);
    rows.resize(n);
    std::sort(rows.begin(), rows.end());
    return rows;
}
```

Otherwise shuffle the list with a Mersenne Twister random generator seeded with `seed` (so the same rows
are chosen every time, which makes runs repeatable), keep the first `n`, and sort them so the reference
is computed in memory order.

### Chunk 11 (lines 47 to 50)

```cpp

inline std::vector<int> pick_check_rows(int L, int n, uint64_t seed) {
    return L <= FULL_CHECK_MAX_L ? sample_rows(L, L, seed) : sample_rows(L, n, seed);
}
```

`pick_check_rows` implements the rule from the project description: for L up to 2048 check all rows,
otherwise check `n` random rows (64 by default, set with `--check-rows`). Checking all 8192 rows for
L = 8192 on one CPU core would take far longer than the GPU run itself.

### Chunk 12 (lines 51 to 56)

```cpp

// Max |O - reference| over the given rows. Q and O hold local rows; K and V hold all L keys.
// With causal, row r only sees keys 0..r (used only where local rows are the global rows).
inline float check_output(const float* Q, const float* K, const float* V, const float* O,
                          int L, int d, float scale, const std::vector<int>& rows,
                          bool causal = false) {
```

`check_output` compares an output `O` with the reference for the given rows and returns the largest
absolute difference. The comments explain two details. In MPI, `Q` and `O` only hold the rank's own
rows (so `r` is a local row number) while `K` and `V` hold all L keys. The causal mask needs the global
row number, which is why causal mode is only used where local and global rows are the same
(cpu_omp and gpu_naive). `causal = false` is a default argument, so MPI does not need to pass it.

### Chunk 13 (lines 57 to 58)

```cpp
    std::vector<float> ref(d);
    float max_err = 0.0f;
```

`ref` is a buffer for one reference row, and `max_err` starts at 0.

### Chunk 14 (lines 59 to 61)

```cpp
    for (int r : rows) {
        const int num_keys = causal ? r + 1 : L;
        reference_row(Q + static_cast<size_t>(r) * d, K, V, num_keys, d, scale, ref.data());
```

For every row to check: decide how many keys it may see (r + 1 with the causal mask, otherwise L),
and compute the reference row. `Q + r * d` points to the start of row r.

### Chunk 15 (lines 62 to 66)

```cpp
        for (int k = 0; k < d; ++k)
            max_err = std::max(max_err, std::fabs(O[static_cast<size_t>(r) * d + k] - ref[k]));
    }
    return max_err;
}
```

Compare the d numbers of that row and keep the largest absolute difference. `std::fabs` is the absolute
value for floating point numbers. After all rows, return the maximum.

### Chunk 16 (lines 67 to 70)

```cpp

inline const char* status_of(float max_err) {
    return max_err < TOLERANCE ? "PASS" : "FAIL";
}
```

`status_of` turns the error into the text "PASS" (below 1e-4) or "FAIL".

## Questions the professor might ask

1. **Why is the reference computed in double precision?**
   So that the reference is clearly more accurate than the FP32 versions being tested. The measured error
   is then the error of the version, not of the reference.
2. **Why subtract the row max in the softmax?**
   exp overflows above about 88 in FP32. Subtracting the max keeps every exponent at or below 0, so the
   largest term is 1. The result is mathematically unchanged because the factor exp(-max) cancels.
3. **Is checking only 64 rows enough for large L?**
   Every row is computed by the same code with a different index. A bug in indexing, synchronization or
   masking almost always breaks many rows, so 64 random rows catch it with very high probability. For
   L up to 2048 all rows are checked.
4. **Why is 1e-4 a good tolerance?**
   Correct FP32 results differ from the reference by about 1e-7. Any real bug gives errors many orders
   of magnitude larger, so 1e-4 separates the two cases cleanly.
