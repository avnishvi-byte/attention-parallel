# common/args.h

**What this file is for:** reads the command line options (like `--L 4096 --reps 10`) into one struct.
All three programs share it, so the options mean the same thing everywhere.

**Used by:** every program. Each program then rejects the options that do not apply to it
(for example `--load` in `cpu_omp`).

## The code, chunk by chunk

### Chunk 1 (lines 1 to 7)

```cpp
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

```

`#pragma once` and the standard headers: `<cstdint>` for `uint64_t`, `<cstdio>` for `fprintf`,
`<cstdlib>` for `atoi`, `strtoull` and `exit`, `<string>` for `std::string`.

### Chunk 2 (lines 8 to 13)

```cpp
struct Args {
    int L = 1024;
    int d = 64;
    int reps = 10;
    int check_rows = 64;
    uint64_t seed = 42;
```

The `Args` struct holds every option with its default value. `L = 1024` tokens, `d = 64` (the head
dimension of GPT-2 and of many real models), `reps = 10` timed repetitions, `check_rows = 64` rows to
verify when L is large, and `seed = 42` for the input generator.

### Chunk 3 (lines 14 to 20)

```cpp
    std::string csv;
    std::string kernel = "naive";
    std::string load;
    std::string dump_probs;
    bool demo = false;
    bool causal = false;
};
```

`csv` is the results file (empty means "do not write"). `kernel` chooses naive or tiled in
`gpu_attention`. `load` and `dump_probs` are file names for the GPT-2 step. `demo` runs the 4-word
example, `causal` turns on the GPT-2 style mask. Line 20 ends the struct.

### Chunk 4 (lines 21 to 28)

```cpp

inline void usage_and_exit(const char* prog) {
    fprintf(stderr,
            "usage: %s [--L N] [--d N] [--reps N] [--check-rows N] [--seed N] [--csv FILE]\n"
            "          [--kernel naive|tiled] [--demo] [--causal] [--load FILE] [--dump-probs FILE]\n",
            prog);
    exit(1);
}
```

`usage_and_exit` prints a short help text listing every option and stops the program with exit code 1
(non-zero means "error" to the shell, to `make` and to Slurm). `prog` is the program name, `argv[0]`.

### Chunk 5 (lines 29 to 33)

```cpp

inline Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
```

`parse_args` starts from the defaults (`Args a;`) and walks over the words of the command line.
`argv[0]` is the program name, so the loop starts at 1. Each word is copied into a `std::string`
so it can be compared with `==`.

### Chunk 6 (lines 34 to 40)

```cpp
        auto value = [&]() -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", flag.c_str());
                usage_and_exit(argv[0]);
            }
            return argv[++i];
        };
```

A small lambda (a function defined inside a function) named `value`. Options like `--L` need the next
word as their value. `value()` checks that there is a next word, prints an error if not, and otherwise
moves `i` forward by one and returns that word. `[&]` lets the lambda read and change `i`, `argc`,
`argv` and `flag`.

### Chunk 7 (lines 41 to 46)

```cpp
        if (flag == "--L") a.L = atoi(value());
        else if (flag == "--d") a.d = atoi(value());
        else if (flag == "--reps") a.reps = atoi(value());
        else if (flag == "--check-rows") a.check_rows = atoi(value());
        else if (flag == "--seed") a.seed = strtoull(value(), nullptr, 10);
        else if (flag == "--csv") a.csv = value();
```

One `if` per option. `atoi` converts text to an `int`, `strtoull` converts text to an unsigned 64-bit
integer (base 10). The string options are copied directly.

### Chunk 8 (lines 47 to 51)

```cpp
        else if (flag == "--kernel") a.kernel = value();
        else if (flag == "--demo") a.demo = true;
        else if (flag == "--causal") a.causal = true;
        else if (flag == "--load") a.load = value();
        else if (flag == "--dump-probs") a.dump_probs = value();
```

The remaining options. `--demo` and `--causal` are switches, so they do not read a value; their presence
sets the field to `true`.

### Chunk 9 (lines 52 to 56)

```cpp
        else {
            fprintf(stderr, "unknown option %s\n", flag.c_str());
            usage_and_exit(argv[0]);
        }
    }
```

Anything else is a typo or an unsupported option. Failing loudly is better than silently ignoring it,
because an ignored `--reps` would quietly produce different results. Line 56 ends the loop.

### Chunk 10 (lines 57 to 60)

```cpp
    if (a.L <= 0 || a.d <= 0 || a.reps <= 0 || a.check_rows <= 0) {
        fprintf(stderr, "L, d, reps and check-rows must be positive\n");
        exit(1);
    }
```

Sanity check: sizes, repetitions and check rows must all be positive. `atoi` returns 0 for text that is
not a number, so this also catches `--L abc`.

### Chunk 11 (lines 61 to 66)

```cpp
    if (a.kernel != "naive" && a.kernel != "tiled") {
        fprintf(stderr, "--kernel must be naive or tiled\n");
        exit(1);
    }
    return a;
}
```

`--kernel` may only be "naive" or "tiled". If all checks pass, the filled struct is returned.

## Questions the professor might ask

1. **Why not use a library such as getopt or a C++ argument parser?**
   There are only a dozen options, and a hand written loop has no extra dependency and works the same with
   g++, nvcc and mpicxx.
2. **Why does every MPI rank parse the arguments itself?**
   `mpirun` gives the same command line to every rank, so each rank can parse it locally. No broadcast is needed.
3. **What happens with `--L 1000` in mpi_gpu?**
   `parse_args` accepts it, but `main_mpi.cpp` checks that L is divisible by the number of ranks and by 16
   and prints a clear error otherwise.
