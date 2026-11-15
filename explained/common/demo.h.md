# common/demo.h

**What this file is for:** the 4-word example used as a unit test and as the first slide of the
presentation. Each word is a 2-number vector, and Q = K = V = X with no 1 / sqrt(d) scaling, so the
numbers are easy to check by hand. `cpu_omp --demo` and `gpu_attention --demo` both compute attention with
their real code and then call `report_demo` from this file to print and check the result.

The full hand calculation is traced step by step in `explained/README.md`.

## The code, chunk by chunk

### Chunk 1 (lines 1 to 5)

```cpp
#pragma once

#include <cmath>
#include <cstdio>

```

`#pragma once`, then `<cmath>` for `std::fabs` and `<cstdio>` for `printf`.

### Chunk 2 (lines 6 to 7)

```cpp
constexpr int DEMO_L = 4;
constexpr int DEMO_D = 2;
```

The size of the example: 4 words (`DEMO_L`), 2 numbers per word (`DEMO_D`).

### Chunk 3 (lines 8 to 10)

```cpp
inline const char* const DEMO_WORDS[DEMO_L] = {"cat", "sat", "mat", "it"};
inline const float DEMO_X[DEMO_L * DEMO_D] = {1.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f, 0.9f, 0.1f};

```

`DEMO_WORDS` holds the names used in the printout. `DEMO_X` holds the vectors, row-major:
cat = [1.0, 0.0], sat = [0.0, 1.0], mat = [0.5, 0.5], it = [0.9, 0.1]. "it" points mostly in the same
direction as "cat", so we expect it to attend to "cat" the most. `inline` on a variable (C++17) allows a
definition in a header that is included from several files.

### Chunk 4 (lines 11 to 12)

```cpp
// Prints S, P and O for the 4-word example and checks the "it" row against hand-computed values.
inline bool report_demo(const float* P, const float* O) {
```

`report_demo` receives the probability matrix `P` (4 x 4) and the output `O` (4 x 2) computed by the
version being tested, prints them, and returns `true` if the "it" row matches the hand computed values.

### Chunk 5 (lines 13 to 15)

```cpp
    printf("Scores S = X X^T (no scaling)\n%6s", "");
    for (int j = 0; j < DEMO_L; ++j) printf("%8s", DEMO_WORDS[j]);
    printf("\n");
```

Prints the title of the score table and an empty 6-character cell (the top-left corner), then the 4 words
as column headers, each 8 characters wide (`%8s`), then a newline.

### Chunk 6 (lines 16 to 20)

```cpp
    for (int i = 0; i < DEMO_L; ++i) {
        printf("%6s", DEMO_WORDS[i]);
        for (int j = 0; j < DEMO_L; ++j) {
            float s = 0.0f;
            for (int k = 0; k < DEMO_D; ++k) s += DEMO_X[i * DEMO_D + k] * DEMO_X[j * DEMO_D + k];
```

For each row word i: print its name, then for each column word j recompute the score as the dot product
of X[i] and X[j]. The scores are recomputed here only for printing; the version under test receives the
same inputs and computes its own scores internally.

### Chunk 7 (lines 21 to 25)

```cpp
            printf("%8.2f", s);
        }
        printf("\n");
    }

```

Print the score with 2 decimals, end the row, close the loops. Line 25 is blank.

### Chunk 8 (lines 26 to 28)

```cpp
    printf("\nAttention P = softmax(S), in percent\n%6s", "");
    for (int j = 0; j < DEMO_L; ++j) printf("%8s", DEMO_WORDS[j]);
    printf("\n");
```

The second table, the attention probabilities, with the same column headers. `\n` at the start leaves
an empty line between the tables.

### Chunk 9 (lines 29 to 34)

```cpp
    for (int i = 0; i < DEMO_L; ++i) {
        printf("%6s", DEMO_WORDS[i]);
        for (int j = 0; j < DEMO_L; ++j) printf("%7.1f%%", 100.0f * P[i * DEMO_L + j]);
        printf("\n");
    }

```

For each row, print the 4 probabilities from `P` as percentages with one decimal. `%%` prints a literal
percent sign. Row i of P starts at `i * DEMO_L`.

### Chunk 10 (lines 35 to 38)

```cpp
    printf("\nOutput O = P X\n");
    for (int i = 0; i < DEMO_L; ++i)
        printf("%6s  [%.3f, %.3f]\n", DEMO_WORDS[i], O[i * DEMO_D], O[i * DEMO_D + 1]);

```

The third table: the output vector of every word, `O[i][0]` and `O[i][1]`, with 3 decimals.

### Chunk 11 (lines 39 to 41)

```cpp
    const float expected_p[DEMO_L] = {0.3286f, 0.1477f, 0.2203f, 0.3034f};
    const float expected_o[DEMO_D] = {0.7118f, 0.2882f};
    bool ok = true;
```

The values computed by hand for the "it" row: probabilities 32.86%, 14.77%, 22.03%, 30.34% and output
[0.7118, 0.2882]. `ok` starts as true.

### Chunk 12 (lines 42 to 43)

```cpp
    for (int j = 0; j < DEMO_L; ++j) ok = ok && std::fabs(P[3 * DEMO_L + j] - expected_p[j]) < 1e-3f;
    for (int k = 0; k < DEMO_D; ++k) ok = ok && std::fabs(O[3 * DEMO_D + k] - expected_o[k]) < 1e-3f;
```

Row 3 ("it") of P starts at `3 * DEMO_L`. Every probability must be within 0.001 of the expected value,
and so must both outputs. `ok = ok && ...` keeps `ok` false once any check fails.

### Chunk 13 (lines 44 to 46)

```cpp
    printf("\nDemo check (row \"it\"): %s\n", ok ? "PASS" : "FAIL");
    return ok;
}
```

Print PASS or FAIL and return the result. The programs return exit code 0 for PASS and 1 for FAIL, so
`make test` stops if the demo fails.

## Questions the professor might ask

1. **Why no 1 / sqrt(d) scaling in the demo?**
   To keep the hand calculation simple: the scores are just dot products. The scaling is a constant factor
   that the real runs apply.
2. **Why does "it" attend to itself 30% but to "cat" 33%?**
   The dot product of "it" with "cat" is 0.9, larger than with itself (0.82), because "cat" has length 1
   while "it" is a little shorter. Attention compares directions and lengths, not identity.
3. **What does the output [0.71, 0.29] mean?**
   It is a weighted average of all the word vectors, with the attention percentages as weights. "it"
   becomes a mix that is mostly "cat": in a real model, this is how "it" picks up information about the cat.
4. **Is the demo a real test?**
   Yes. The demo inputs go through the same `attention_omp` function and the same CUDA kernels as the
   benchmark runs, and the program fails if the result differs from the hand computed values.
