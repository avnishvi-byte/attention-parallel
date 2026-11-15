# common/data.h

**What this file is for:** it creates the input matrices Q, K and V. Instead of storing random numbers
in a file or sending them between processes, every number is computed from its own "address"
(which matrix, which row, which column, which seed). The same address always gives the same number,
on the CPU, on a GPU node and on every MPI rank. That is why all versions can be compared with each
other without ever sharing their inputs.

**Used by:** `cpu/attention_omp.cpp`, `gpu/main_gpu.cu`, `mpi/main_mpi.cpp`.

## The code, chunk by chunk

### Chunk 1 (line 1)

```cpp
#pragma once
```

`#pragma once` tells the compiler to include this header only once per source file, even if several
other headers include it too. Without it, the functions below would be defined twice and the build would fail.

### Chunk 2 (lines 2 to 5)

```cpp

#include <cstddef>
#include <cstdint>

```

A blank line, then two standard headers: `<cstddef>` gives `size_t` (an unsigned type big enough to
index any array) and `<cstdint>` gives fixed width integers such as `uint64_t` (exactly 64 bits,
unsigned) and `int64_t`. The last line is blank.

### Chunk 3 (lines 6 to 7)

```cpp
enum MatrixId : int { MAT_Q = 0, MAT_K = 1, MAT_V = 2 };

```

An `enum` gives names to the three matrices: Q is 0, K is 1, V is 2. Passing `MAT_K` is easier to read
than passing the number 1, and the number is mixed into the hash so that Q, K and V get different
values even at the same row and column. `: int` fixes the underlying type to `int`. Blank line after.

### Chunk 4 (lines 8 to 9)

```cpp
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
```

`splitmix64` is a well known, tiny hash function. It takes a 64-bit number and returns a different
64-bit number that looks random. `inline` lets the function live in a header without causing
"defined twice" link errors. Line 9 adds a large odd constant (related to the golden ratio) so that
even the input 0 produces a well mixed result. The `ull` suffix means "unsigned long long" (64 bit).

### Chunk 5 (lines 10 to 12)

```cpp
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
```

Two rounds of "shift right, XOR with itself, multiply by a big odd constant". Each round spreads every
input bit over all output bits, so changing the input by 1 changes about half of the output bits.
Line 12 does one last shift and XOR and returns the mixed value. Unsigned overflow in C++ simply wraps
around, which is exactly what a hash wants.

### Chunk 6 (lines 13 to 14)

```cpp
}

```

Closing brace of `splitmix64` and a blank line.

### Chunk 7 (lines 15 to 16)

```cpp
// Same (matrix, row, col, seed) always gives the same value in [-1, 1), on any rank or device.
inline float gen_value(int matrix_id, int64_t row, int64_t col, uint64_t seed) {
```

The comment states the key promise of the file. `gen_value` takes the matrix id, the row and column
(as 64-bit integers so very large matrices still work) and a seed, and returns one `float`.

### Chunk 8 (lines 17 to 20)

```cpp
    uint64_t h = splitmix64(seed);
    h = splitmix64(h ^ static_cast<uint64_t>(matrix_id));
    h = splitmix64(h ^ static_cast<uint64_t>(row));
    h = splitmix64(h ^ static_cast<uint64_t>(col));
```

The four inputs are folded in one at a time: hash the seed, XOR in the matrix id and hash again, then
the row, then the column. Hashing after every step means that, for example, (row 1, col 2) and
(row 2, col 1) give completely different values. `static_cast<uint64_t>` converts each value to the
unsigned 64-bit type before the XOR, so negative numbers or different integer sizes cannot cause surprises.

### Chunk 9 (lines 21 to 22)

```cpp
    return static_cast<float>((h >> 40) * (2.0 / 16777216.0) - 1.0);
}
```

Turns the hash into a number in [-1, 1). `h >> 40` keeps the top 24 bits, an integer from 0 to
16777215 (2 to the power 24, minus 1). Multiplying by `2.0 / 16777216.0` gives a value in [0, 2), and
subtracting 1 gives [-1, 1). 24 bits are used because a `float` has exactly 24 bits of precision, so
every value is represented exactly. The result is converted to `float`. Line 22 closes the function.

### Chunk 10 (lines 23 to 25)

```cpp

// Writes rows [row_begin, row_begin + num_rows) of a matrix into out (num_rows x d, row-major).
inline void fill_rows(float* out, int matrix_id, int row_begin, int num_rows, int d, uint64_t seed) {
```

A blank line, a comment, and the signature of `fill_rows`. It writes `num_rows` rows of one matrix,
starting at global row `row_begin`, into the array `out`, which is laid out row-major (row 0 first,
then row 1, and so on, each row having `d` numbers).

### Chunk 11 (lines 26 to 29)

```cpp
    for (int r = 0; r < num_rows; ++r)
        for (int c = 0; c < d; ++c)
            out[static_cast<size_t>(r) * d + c] = gen_value(matrix_id, row_begin + r, c, seed);
}
```

Two nested loops visit every local row `r` and column `c`. The element goes to position `r * d + c`
in `out` (that is what row-major means). The value is generated for the **global** row
`row_begin + r`. This is what lets MPI rank 2, which owns rows 2048 to 3071 for example, generate exactly
the same numbers that a single process would have produced for those rows. `static_cast<size_t>`
makes the multiplication happen in a 64-bit type so it cannot overflow for large matrices. Line 29
closes the function.

## Questions the professor might ask

1. **Why not just use `rand()` or `std::mt19937`?**
   A normal random generator produces numbers in sequence, so to get row 5000 you must first generate
   rows 0 to 4999. A hash of the address gives any element directly, in any order, on any process,
   with no communication.
2. **Are the numbers really random enough?**
   They do not need to be cryptographically random. They only need to be spread out and different for
   every element so that a bug (for example a wrong index) changes the output and is caught by the check.
   splitmix64 is widely used for exactly this kind of job.
3. **Why [-1, 1)?**
   Values of size about 1 keep the dot products of size about sqrt(d) / 3, and after the 1 / sqrt(d)
   scaling the scores are small. The softmax is then well behaved and FP32 errors stay tiny.
4. **How do MPI ranks get the same K and V without sending them?**
   Each rank could, but in this project each rank deliberately generates only its own rows and then uses
   `MPI_Allgather`, so that the communication cost can be measured. `fill_rows` with `row_begin` makes
   sure the gathered matrix is identical to the one a single process would create.
