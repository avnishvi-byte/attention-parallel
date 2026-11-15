# common/timer.h

**What this file is for:** two small helpers used when reporting performance: the median of a list of
timings, and the conversion from milliseconds to GFLOP/s.

**Used by:** every program (`cpu_omp`, `gpu_attention`, `mpi_gpu`).

## The code, chunk by chunk

### Chunk 1 (lines 1 to 5)

```cpp
#pragma once

#include <algorithm>
#include <vector>

```

`#pragma once` prevents double inclusion. `<algorithm>` provides `std::sort` and `<vector>` provides
`std::vector`. Blank lines separate the parts.

### Chunk 2 (lines 6 to 7)

```cpp
inline double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
```

`median` takes the timings **by value** (a copy), because sorting changes the order and the caller's
list should stay untouched. If the list is empty it returns 0 instead of crashing.

### Chunk 3 (lines 8 to 11)

```cpp
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
```

Sort the copy, then pick the middle. With an odd count (for example 5 values) the median is the middle
one, `v[2]`. With an even count (for example 10 values) it is the average of the two middle values,
`v[4]` and `v[5]`. `n % 2` is 1 (true) for odd counts. Line 11 closes the function.

### Chunk 4 (lines 12 to 14)

```cpp

// 4 * L * L * d floating point operations (softmax ignored), converted to GFLOP/s.
inline double attention_gflops(int L, int d, double ms) {
```

A blank line and a comment explaining the FLOP count: computing Q K^T costs 2 L^2 d operations (one
multiply and one add for each of the d terms of each of the L x L scores), and P V costs another
2 L^2 d. The softmax adds only about 5 L^2 operations, which is small next to L^2 d when d = 64, so it is
ignored. Line 14 is the function signature.

### Chunk 5 (lines 15 to 16)

```cpp
    return ms > 0.0 ? 4.0 * L * L * d / (ms * 1e6) : 0.0;
}
```

GFLOP/s = FLOPs / seconds / 10^9. Since the time is in milliseconds, seconds = ms / 1000, so
FLOPs / (ms / 1000) / 10^9 = FLOPs / (ms * 10^6). `4.0 * L * L * d` is computed in `double` because
`4.0` is a double; with plain `int` math, L * L * d would overflow for L = 8192. If the time is 0 the
function returns 0 instead of dividing by zero. Line 16 closes the function.

## Questions the professor might ask

1. **Why report the median and not the mean?**
   One slow run (the OS woke up, another job used the memory bus) can pull the mean up a lot. The median
   ignores a few outliers and represents a typical run.
2. **Why ignore the softmax FLOPs?**
   They are about 5 L^2, while the two matrix products are 4 L^2 d = 256 L^2 for d = 64, so softmax is
   about 2% of the total. It is stated in the README so nobody is misled.
3. **Is GFLOP/s a fair measure for attention?**
   It is the standard way to compare against the peak of the hardware. For attention the naive versions
   are limited by memory traffic, not arithmetic, so GFLOP/s also shows how far from the compute peak we are.
