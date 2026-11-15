# common/csv.h

**What this file is for:** every run produces one result. This file defines what a result contains,
prints it to the screen, and appends it as one line to the CSV file that `analysis/plot.py` reads.

**Used by:** every program. In `mpi_gpu` only rank 0 writes.

## The code, chunk by chunk

### Chunk 1 (lines 1 to 5)

```cpp
#pragma once

#include <cstdio>
#include <string>

```

`#pragma once`, then `<cstdio>` for `printf`, `fopen`, `fprintf`, and `<string>` for `std::string`.

### Chunk 2 (lines 6 to 10)

```cpp
struct ResultRow {
    std::string version;
    int L = 0;
    int d = 0;
    int workers = 0;
```

`ResultRow` is a plain struct, one field per CSV column. `version` is the name of the version
("cpu_omp", "gpu_naive", "gpu_tiled" or "mpi_gpu"). `L` is the number of tokens, `d` the head dimension,
`workers` the number of OpenMP threads or GPUs. Every field has a default of 0 so that fields that do not
apply (for example `comm_ms` for the CPU version) are 0 without the caller having to set them.

### Chunk 3 (lines 11 to 15)

```cpp
    double time_ms = 0.0;
    double comm_ms = 0.0;
    double compute_ms = 0.0;
    double h2d_ms = 0.0;
    double gflops = 0.0;
```

The timing fields, all in milliseconds: total time, communication time (MPI only), compute time, and
the host to device copy time (GPU only). `gflops` is the achieved throughput.

### Chunk 4 (lines 16 to 19)

```cpp
    float max_abs_err = 0.0f;
    std::string status;
};

```

`max_abs_err` is the largest difference from the CPU reference, and `status` is "PASS" or "FAIL".
Line 18 closes the struct (note the `;` that C++ requires after a struct), line 19 is blank.

### Chunk 5 (lines 20 to 25)

```cpp
inline void print_result(const ResultRow& r) {
    printf("%s L=%d d=%d workers=%d time=%.3f ms (comm %.3f, compute %.3f, h2d %.3f) "
           "%.2f GFLOP/s max_abs_err=%.3e %s\n",
           r.version.c_str(), r.L, r.d, r.workers, r.time_ms, r.comm_ms, r.compute_ms, r.h2d_ms,
           r.gflops, r.max_abs_err, r.status.c_str());
}
```

`print_result` prints one human readable line with all the fields, for example
`gpu_tiled L=4096 d=64 workers=1 time=2.690 ms (...) 1596.50 GFLOP/s max_abs_err=1.5e-08 PASS`.
`%.3f` prints 3 decimals, `%.3e` prints scientific notation (good for tiny errors), and `.c_str()`
converts a `std::string` into the C string that `printf` expects. The two string literals on lines
21 and 22 are joined by the compiler into one format string.

### Chunk 6 (lines 26 to 28)

```cpp

inline void append_csv(const std::string& path, const ResultRow& r) {
    if (path.empty()) return;
```

`append_csv` writes one row to the file at `path`. If no `--csv` option was given, `path` is empty
and the function does nothing, so test runs do not pollute the results file.

### Chunk 7 (lines 29 to 33)

```cpp
    FILE* f = fopen(path.c_str(), "a");
    if (!f) {
        fprintf(stderr, "could not open %s for writing\n", path.c_str());
        return;
    }
```

`fopen(..., "a")` opens the file in append mode: it is created if it does not exist, and new text goes
at the end. If it cannot be opened (for example the folder does not exist), an error goes to `stderr`
and the function returns without crashing.

### Chunk 8 (lines 34 to 36)

```cpp
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
        fprintf(f, "version,L,d,workers,time_ms,comm_ms,compute_ms,h2d_ms,gflops,max_abs_err,status\n");
```

`fseek` moves to the end of the file and `ftell` reports the position there, which is the file size.
A size of 0 means the file is new (or empty), so the header line with the column names is written first.

### Chunk 9 (lines 37 to 41)

```cpp
    fprintf(f, "%s,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.3f,%.3e,%s\n", r.version.c_str(), r.L, r.d,
            r.workers, r.time_ms, r.comm_ms, r.compute_ms, r.h2d_ms, r.gflops, r.max_abs_err,
            r.status.c_str());
    fclose(f);
}
```

Writes the values in the same order as the header, separated by commas, ending with a newline.
`fclose` flushes the data to disk and closes the file. Line 41 closes the function.

## Questions the professor might ask

1. **What happens if two jobs write to results.csv at the same time?**
   Each write is one short line in append mode, which on Linux is normally written in one piece, so
   lines do not get mixed. Running the three jobs one after another is still the safest.
2. **Why CSV and not a binary or JSON format?**
   CSV is readable by humans, opens in Excel, and pandas reads it in one line (`pd.read_csv`).
3. **What if I rerun a job?**
   New lines are appended. `plot.py` keeps only the last line for each (version, L, d, workers), so the
   newest numbers win.
