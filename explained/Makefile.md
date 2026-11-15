# Makefile

**What this file is for:** it tells `make` how to compile the three programs. Instead of typing long
compiler commands, you type `make cpu`, `make gpu`, `make mpi`, `make all`, `make test` or `make clean`.
`make` also only rebuilds what changed: it compares the time stamps of each output with its inputs.

**How a rule reads:**

```
target: inputs it depends on | folders that must exist
<TAB>command that builds the target from the inputs
```

`$@` means "the target", `$<` means "the first input", `$^` means "all inputs". Command lines must start
with a real tab character, not spaces.

**What gets built:**

| Command | Compiler | Output |
| --- | --- | --- |
| `make cpu` | g++ with OpenMP | `bin/cpu_omp` |
| `make gpu` | nvcc | `build/kernels.o`, `build/main_gpu.o`, `bin/gpu_attention` |
| `make mpi` | nvcc for the kernels, mpicxx for the rest | `build/main_mpi.o`, `bin/mpi_gpu` |

## The code, chunk by chunk

### Chunk 1 (lines 1 to 5)

```makefile
# GPU architecture. Find the compute capability of your GPU with
#   nvidia-smi --query-gpu=name,compute_cap --format=csv
# and drop the dot: 6.0 -> sm_60 (P100), 7.0 -> sm_70 (V100), 8.0 -> sm_80 (A100),
# 8.6 -> sm_86 (A40), 8.9 -> sm_89 (L40S). Override with: make gpu ARCH=sm_70
ARCH ?= sm_80
```

The comment explains how to choose the GPU architecture. `nvidia-smi --query-gpu=name,compute_cap
--format=csv` prints the GPU model and its compute capability (for example "8.0" for an A100); removing the
dot gives the `sm_80` name that `nvcc` expects. `ARCH ?= sm_80` sets the default **only if** ARCH was not
already given (`?=`), so `make gpu ARCH=sm_70` overrides it. The job scripts detect the right value
automatically and pass it this way.

### Chunk 2 (lines 6 to 8)

```makefile

CXX      = g++
CXXFLAGS = -O3 -std=c++17 -fopenmp -Wall -Wextra -Icommon
```

The CPU compiler and its flags. `-O3` turns on strong optimization, `-std=c++17` selects the C++ standard
(needed for `inline` variables in `demo.h`), `-fopenmp` enables the `#pragma omp` lines and links the
OpenMP library, `-Wall -Wextra` turn on warnings, and `-Icommon` lets `#include "args.h"` find files in
the `common/` folder.

### Chunk 3 (lines 9 to 11)

```makefile

NVCC      = nvcc
NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH) -Icommon -Igpu
```

The CUDA compiler `nvcc` and its flags. `-arch=$(ARCH)` generates machine code for that GPU generation.
`-Igpu` adds the `gpu/` folder so `#include "kernels.h"` is found.

### Chunk 4 (lines 12 to 14)

```makefile

# CUDA install folder, taken from the location of nvcc unless the cuda module already sets it.
CUDA_HOME ?= $(patsubst %/bin/nvcc,%,$(shell which nvcc 2>/dev/null))
```

`CUDA_HOME` is the CUDA installation folder, needed by `mpicxx`, which does not know where CUDA lives.
If the cuda module already sets `CUDA_HOME`, that value is kept (`?=`). Otherwise `which nvcc` finds
for example `/apps/cuda/12.4/bin/nvcc`, and `patsubst` removes the `/bin/nvcc` ending to give `/apps/cuda/12.4`.
`2>/dev/null` hides the error message when nvcc is not installed (for example on a laptop running `make cpu`).

### Chunk 5 (lines 15 to 18)

```makefile
MPICXX     = mpicxx
MPIFLAGS   = -O3 -std=c++17 -Wall -Icommon -Igpu -I$(CUDA_HOME)/include
CUDA_LIBS  = -L$(CUDA_HOME)/lib64 -lcudart

```

The MPI C++ compiler wrapper `mpicxx` (it calls g++ with the MPI include and library paths added).
`MPIFLAGS` adds `-I$(CUDA_HOME)/include` so `<cuda_runtime.h>` is found when compiling `main_mpi.cpp`.
`CUDA_LIBS` tells the linker where the CUDA runtime library is and links it (`-lcudart`), because
`kernels.o` and `main_mpi.cpp` call CUDA functions.

### Chunk 6 (lines 19 to 20)

```makefile
HEADERS = $(wildcard common/*.h)

```

`HEADERS` is the list of all `common/*.h` files. Programs depend on it, so editing any header rebuilds them.

### Chunk 7 (lines 21 to 22)

```makefile
.PHONY: cpu gpu mpi all test clean

```

`.PHONY` marks names that are commands, not files. Without it, a file accidentally named `test` or
`clean` would make `make` think the target is already up to date.

### Chunk 8 (lines 23 to 27)

```makefile
cpu: bin/cpu_omp
gpu: bin/gpu_attention
mpi: bin/mpi_gpu
all: cpu gpu mpi

```

The short names: `make cpu` builds `bin/cpu_omp`, and so on. `make all` builds all three. A line with a
target and inputs but no command just means "build these".

### Chunk 9 (lines 28 to 30)

```makefile
bin build:
	mkdir -p $@

```

A rule for the `bin` and `build` folders: `mkdir -p` creates the folder (`$@` is whichever one is needed)
and does not complain if it already exists.

### Chunk 10 (lines 31 to 33)

```makefile
bin/cpu_omp: cpu/attention_omp.cpp $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< -o $@

```

Build the CPU program from its single source file. `$(HEADERS)` are listed as inputs so header changes
trigger a rebuild. `| bin` is an "order-only" input: the folder must exist, but its time stamp is ignored.
The command expands to `g++ -O3 -std=c++17 -fopenmp -Wall -Wextra -Icommon cpu/attention_omp.cpp -o bin/cpu_omp`.

### Chunk 11 (lines 34 to 36)

```makefile
build/kernels.o: gpu/kernels.cu gpu/kernels.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

```

Compile the kernels into an object file. `-c` means "compile only, do not link". This object is shared by
`gpu_attention` and `mpi_gpu`.

### Chunk 12 (lines 37 to 39)

```makefile
build/main_gpu.o: gpu/main_gpu.cu gpu/kernels.h $(HEADERS) | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

```

Compile the single GPU driver program into another object file with `nvcc`.

### Chunk 13 (lines 40 to 42)

```makefile
bin/gpu_attention: build/main_gpu.o build/kernels.o | bin
	$(NVCC) $(NVCCFLAGS) $^ -o $@

```

Link the two objects into the executable `bin/gpu_attention`. `nvcc` adds the CUDA runtime library
automatically when it links.

### Chunk 14 (lines 43 to 45)

```makefile
build/main_mpi.o: mpi/main_mpi.cpp gpu/kernels.h $(HEADERS) | build
	$(MPICXX) $(MPIFLAGS) -c $< -o $@

```

Compile the MPI program with `mpicxx`. It contains no kernel code (no `<<< >>>`), so a normal C++ compiler
can build it; it only needs the CUDA headers to know the CUDA function declarations.

### Chunk 15 (lines 46 to 48)

```makefile
bin/mpi_gpu: build/main_mpi.o build/kernels.o | bin
	$(MPICXX) $^ -o $@ $(CUDA_LIBS)

```

Link the MPI program from its object and the kernel object. `$(CUDA_LIBS)` comes last because the linker
reads libraries after the objects that need them.

### Chunk 16 (lines 49 to 53)

```makefile
test: cpu
	./bin/cpu_omp --demo
	./bin/cpu_omp --L 256 --d 32 --reps 2
	./bin/cpu_omp --L 4096 --d 64 --reps 1 --check-rows 16

```

`make test` builds the CPU program and runs three quick checks: the 4-word demo, a small run where every
row is checked, and an L = 4096 run where 16 random rows are checked. If any of them prints FAIL, the
program returns 1 and `make` stops with an error. It needs no GPU and no MPI, so it works on a laptop or on
the login node.

### Chunk 17 (lines 54 to 55)

```makefile
clean:
	rm -rf bin build
```

`make clean` deletes all compiled files, so the next build starts from scratch.

## Questions the professor might ask

1. **Why compile the kernels separately into an object file?**
   The same `kernels.o` is linked into both the single GPU program and the MPI program, and `main_mpi.cpp`
   can be compiled by `mpicxx` without having to compile CUDA code.
2. **What happens if ARCH does not match the GPU?**
   Code built for a newer architecture than the GPU fails to launch ("no kernel image is available"),
   which `CUDA_CHECK` reports. The job scripts avoid this by reading the compute capability on the node.
3. **Why does the job script use `make -B`?**
   `-B` forces a full rebuild. `make` does not notice that ARCH changed (no file changed), so without `-B`
   a binary built for another GPU type could be reused.
4. **Why can `make cpu` work without CUDA?**
   The `CUDA_HOME` line hides the error when `nvcc` is missing, and the `cpu` target only uses g++.
