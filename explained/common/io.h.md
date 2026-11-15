# common/io.h

**What this file is for:** reading and writing the small binary files of the GPT-2 step. Python
(`analysis/gpt2_heatmap.py`) writes Q, K and V of one GPT-2 head into a `.qkv.bin` file, `gpu_attention
--load` reads it, and `gpu_attention --dump-probs` writes the attention probabilities back to a file
that Python reads to draw the heatmap.

**Used by:** `gpu/main_gpu.cu`.

**File formats:**
* `.qkv.bin`: two 32-bit integers L and d, then L x d floats for Q, then K, then V.
* `.kernel.bin` / `.torch.bin`: two 32-bit integers (rows, cols), then rows x cols floats.

All numbers are little endian, which is what both x86 laptops and CARC nodes use.

## The code, chunk by chunk

### Chunk 1 (lines 1 to 7)

```cpp
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

```

`#pragma once` and the headers for `int32_t`, the C file functions (`fopen`, `fread`, `fwrite`,
`fclose`), `std::string` and `std::vector`.

### Chunk 2 (lines 8 to 10)

```cpp
// QKV file (written by analysis/gpt2_heatmap.py): int32 L, int32 d, then Q, K, V as float32 L x d.
inline bool load_qkv(const std::string& path, int& L, int& d, std::vector<float>& Q,
                     std::vector<float>& K, std::vector<float>& V) {
```

The comment documents the format. `load_qkv` takes the file name and returns L, d, Q, K and V through
reference parameters (the `&`), so the function can fill the caller's variables. It returns `true` on success.

### Chunk 3 (lines 11 to 12)

```cpp
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
```

Open the file for reading in binary mode (`"rb"`). Binary mode matters on Windows, where text mode
would change some bytes. If the file does not exist, return false.

### Chunk 4 (lines 13 to 14)

```cpp
    int32_t header[2] = {0, 0};
    bool ok = fread(header, sizeof(int32_t), 2, f) == 2 && header[0] > 0 && header[1] > 0;
```

Read the two header integers. `fread` returns how many items it read, so `== 2` checks the file was long
enough. L and d must also be positive, which catches a wrong or corrupted file early.

### Chunk 5 (lines 15 to 18)

```cpp
    if (ok) {
        L = header[0];
        d = header[1];
        const size_t n = static_cast<size_t>(L) * d;
```

Store L and d, and compute the number of floats per matrix, `n = L * d`, in the 64-bit type `size_t`.

### Chunk 6 (lines 19 to 21)

```cpp
        Q.resize(n);
        K.resize(n);
        V.resize(n);
```

Make the three vectors exactly the right size.

### Chunk 7 (lines 22 to 24)

```cpp
        ok = fread(Q.data(), sizeof(float), n, f) == n && fread(K.data(), sizeof(float), n, f) == n &&
             fread(V.data(), sizeof(float), n, f) == n;
    }
```

Read Q, then K, then V, each `n` floats, directly into the vectors' memory (`.data()` is a pointer to the
first element). `&&` stops at the first short read. Line 24 closes the `if`.

### Chunk 8 (lines 25 to 28)

```cpp
    fclose(f);
    return ok;
}

```

Close the file whether or not reading succeeded, and report success. Line 28 is blank.

### Chunk 9 (lines 29 to 32)

```cpp
// Matrix file: int32 rows, int32 cols, then float32 rows x cols.
inline bool save_matrix(const std::string& path, const float* data, int rows, int cols) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
```

`save_matrix` writes a matrix with its size. Open the file for writing in binary mode (`"wb"`, which
replaces an existing file). Return false if it cannot be created.

### Chunk 10 (lines 33 to 35)

```cpp
    const int32_t header[2] = {rows, cols};
    const size_t n = static_cast<size_t>(rows) * cols;
    const bool ok = fwrite(header, sizeof(int32_t), 2, f) == 2 && fwrite(data, sizeof(float), n, f) == n;
```

Write the header (rows, cols), then all `rows * cols` floats in one call. `ok` is true only if both
writes were complete (for example, a full disk makes `fwrite` write fewer items).

### Chunk 11 (lines 36 to 38)

```cpp
    fclose(f);
    return ok;
}
```

Close the file and return the result.

## Questions the professor might ask

1. **Why binary files instead of text?**
   Binary floats are stored exactly, with no rounding when printing and parsing, so the kernel sees
   exactly the numbers PyTorch produced. They are also small and quick to read.
2. **Why put the size in the file?**
   So the C++ program does not need `--L` and `--d` for GPT-2 input; it learns them from the file and
   cannot be given a wrong size by mistake.
3. **Is reading raw floats portable?**
   It assumes 4-byte IEEE floats and little endian order on both sides. This holds on every x86 and ARM
   machine we use, including the CARC nodes.
