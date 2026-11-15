#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err_ = (call);                                                        \
        if (err_ != cudaSuccess) {                                                        \
            fprintf(stderr, "CUDA error \"%s\" at %s:%d\n", cudaGetErrorString(err_),     \
                    __FILE__, __LINE__);                                                  \
            exit(1);                                                                      \
        }                                                                                 \
    } while (0)

constexpr int TILE = 16;
constexpr int SOFTMAX_THREADS = 256;

// All pointers are device pointers. Q and O have num_q rows, K and V have L rows,
// S is num_q x L scratch space that holds the probabilities P when the call returns.
// causal (naive only) masks keys j > i, with i counted from the first row of Q.
void attention_naive(const float* Q, const float* K, const float* V, float* S, float* O,
                     int num_q, int L, int d, float scale, bool causal);
void attention_tiled(const float* Q, const float* K, const float* V, float* S, float* O,
                     int num_q, int L, int d, float scale);
