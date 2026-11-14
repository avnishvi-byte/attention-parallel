# GPU architecture. Find the compute capability of your GPU with
#   nvidia-smi --query-gpu=name,compute_cap --format=csv
# and drop the dot: 6.0 -> sm_60 (P100), 7.0 -> sm_70 (V100), 8.0 -> sm_80 (A100),
# 8.6 -> sm_86 (A40), 8.9 -> sm_89 (L40S). Override with: make gpu ARCH=sm_70
ARCH ?= sm_80

CXX      = g++
CXXFLAGS = -O3 -std=c++17 -fopenmp -Wall -Wextra -Icommon

NVCC      = nvcc
NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH) -Icommon -Igpu

# CUDA install folder, taken from the location of nvcc unless the cuda module already sets it.
CUDA_HOME ?= $(patsubst %/bin/nvcc,%,$(shell which nvcc 2>/dev/null))
MPICXX     = mpicxx
MPIFLAGS   = -O3 -std=c++17 -Wall -Icommon -Igpu -I$(CUDA_HOME)/include
CUDA_LIBS  = -L$(CUDA_HOME)/lib64 -lcudart

HEADERS = $(wildcard common/*.h)

.PHONY: cpu gpu mpi all test clean

cpu: bin/cpu_omp
gpu: bin/gpu_attention
mpi: bin/mpi_gpu
all: cpu gpu mpi

bin build:
	mkdir -p $@

bin/cpu_omp: cpu/attention_omp.cpp $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< -o $@

build/kernels.o: gpu/kernels.cu gpu/kernels.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/main_gpu.o: gpu/main_gpu.cu gpu/kernels.h $(HEADERS) | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

bin/gpu_attention: build/main_gpu.o build/kernels.o | bin
	$(NVCC) $(NVCCFLAGS) $^ -o $@

build/main_mpi.o: mpi/main_mpi.cpp gpu/kernels.h $(HEADERS) | build
	$(MPICXX) $(MPIFLAGS) -c $< -o $@

bin/mpi_gpu: build/main_mpi.o build/kernels.o | bin
	$(MPICXX) $^ -o $@ $(CUDA_LIBS)

test: cpu
	./bin/cpu_omp --demo
	./bin/cpu_omp --L 256 --d 32 --reps 2
	./bin/cpu_omp --L 4096 --d 64 --reps 1 --check-rows 16

clean:
	rm -rf bin build
