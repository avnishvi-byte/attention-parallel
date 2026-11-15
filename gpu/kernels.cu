#include <cmath>

#include "kernels.h"

// One thread per (i, j): S[i][j] = dot(Q[i], K[j]) * scale, or -inf when causal masks j > i.
__global__ void scores_naive(const float* Q, const float* K, float* S, int num_q, int L, int d,
                             float scale, bool causal) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_q || j >= L) return;
    if (causal && j > i) {
        S[(size_t)i * L + j] = -INFINITY;
        return;
    }

    float dot = 0.0f;
    for (int k = 0; k < d; ++k) dot += Q[(size_t)i * d + k] * K[(size_t)j * d + k];
    S[(size_t)i * L + j] = dot * scale;
}

// One block per row: tree reductions in shared memory for the row max and the row sum.
__global__ void softmax_rows(float* S, int L) {
    __shared__ float red[SOFTMAX_THREADS];
    float* row = S + (size_t)blockIdx.x * L;
    const int t = threadIdx.x;

    float local_max = -INFINITY;
    for (int j = t; j < L; j += blockDim.x) local_max = fmaxf(local_max, row[j]);
    red[t] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) red[t] = fmaxf(red[t], red[t + stride]);
        __syncthreads();
    }
    const float row_max = red[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int j = t; j < L; j += blockDim.x) {
        const float e = expf(row[j] - row_max);
        row[j] = e;
        local_sum += e;
    }
    red[t] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) red[t] += red[t + stride];
        __syncthreads();
    }
    const float inv_sum = 1.0f / red[0];

    for (int j = t; j < L; j += blockDim.x) row[j] *= inv_sum;
}

// One thread per (i, k): O[i][k] = sum_j P[i][j] * V[j][k].
__global__ void output_naive(const float* P, const float* V, float* O, int num_q, int L, int d) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_q || k >= d) return;

    float acc = 0.0f;
    for (int j = 0; j < L; ++j) acc += P[(size_t)i * L + j] * V[(size_t)j * d + k];
    O[(size_t)i * d + k] = acc;
}

// TILE x TILE block computes a TILE x TILE patch of S, staging Q and K tiles in shared memory.
// Ks is padded by one column so threads reading Ks[tx][kk] hit different banks.
__global__ void scores_tiled(const float* Q, const float* K, float* S, int num_q, int L, int d,
                             float scale) {
    __shared__ float Qs[TILE][TILE];
    __shared__ float Ks[TILE][TILE + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int i = blockIdx.y * TILE + ty;
    const int j = blockIdx.x * TILE + tx;
    const int key_row = blockIdx.x * TILE + ty;

    float acc = 0.0f;
    for (int k0 = 0; k0 < d; k0 += TILE) {
        const int k = k0 + tx;
        Qs[ty][tx] = (i < num_q && k < d) ? Q[(size_t)i * d + k] : 0.0f;
        Ks[ty][tx] = (key_row < L && k < d) ? K[(size_t)key_row * d + k] : 0.0f;
        __syncthreads();
        for (int kk = 0; kk < TILE; ++kk) acc += Qs[ty][kk] * Ks[tx][kk];
        __syncthreads();
    }
    if (i < num_q && j < L) S[(size_t)i * L + j] = acc * scale;
}

// TILE x TILE block computes a TILE x TILE patch of O, staging P and V tiles in shared memory.
__global__ void output_tiled(const float* P, const float* V, float* O, int num_q, int L, int d) {
    __shared__ float Ps[TILE][TILE];
    __shared__ float Vs[TILE][TILE];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int i = blockIdx.y * TILE + ty;
    const int k = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    for (int j0 = 0; j0 < L; j0 += TILE) {
        Ps[ty][tx] = (i < num_q && j0 + tx < L) ? P[(size_t)i * L + j0 + tx] : 0.0f;
        Vs[ty][tx] = (j0 + ty < L && k < d) ? V[(size_t)(j0 + ty) * d + k] : 0.0f;
        __syncthreads();
        for (int jj = 0; jj < TILE; ++jj) acc += Ps[ty][jj] * Vs[jj][tx];
        __syncthreads();
    }
    if (i < num_q && k < d) O[(size_t)i * d + k] = acc;
}

static int blocks_for(int n) { return (n + TILE - 1) / TILE; }

void attention_naive(const float* Q, const float* K, const float* V, float* S, float* O,
                     int num_q, int L, int d, float scale, bool causal) {
    const dim3 block(TILE, TILE);
    scores_naive<<<dim3(blocks_for(L), blocks_for(num_q)), block>>>(Q, K, S, num_q, L, d, scale,
                                                                     causal);
    CUDA_CHECK(cudaGetLastError());
    softmax_rows<<<num_q, SOFTMAX_THREADS>>>(S, L);
    CUDA_CHECK(cudaGetLastError());
    output_naive<<<dim3(blocks_for(d), blocks_for(num_q)), block>>>(S, V, O, num_q, L, d);
    CUDA_CHECK(cudaGetLastError());
}

void attention_tiled(const float* Q, const float* K, const float* V, float* S, float* O,
                     int num_q, int L, int d, float scale) {
    const dim3 block(TILE, TILE);
    scores_tiled<<<dim3(blocks_for(L), blocks_for(num_q)), block>>>(Q, K, S, num_q, L, d, scale);
    CUDA_CHECK(cudaGetLastError());
    softmax_rows<<<num_q, SOFTMAX_THREADS>>>(S, L);
    CUDA_CHECK(cudaGetLastError());
    output_tiled<<<dim3(blocks_for(d), blocks_for(num_q)), block>>>(S, V, O, num_q, L, d);
    CUDA_CHECK(cudaGetLastError());
}
