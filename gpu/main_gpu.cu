#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "args.h"
#include "check.h"
#include "csv.h"
#include "data.h"
#include "demo.h"
#include "io.h"
#include "kernels.h"
#include "timer.h"

static float elapsed_ms(cudaEvent_t start, cudaEvent_t stop) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
}

static int run_demo(bool causal) {
    const size_t x_bytes = DEMO_L * DEMO_D * sizeof(float);
    const size_t s_bytes = DEMO_L * DEMO_L * sizeof(float);
    float *dX, *dS, *dO;
    CUDA_CHECK(cudaMalloc(&dX, x_bytes));
    CUDA_CHECK(cudaMalloc(&dS, s_bytes));
    CUDA_CHECK(cudaMalloc(&dO, x_bytes));
    CUDA_CHECK(cudaMemcpy(dX, DEMO_X, x_bytes, cudaMemcpyHostToDevice));

    attention_naive(dX, dX, dX, dS, dO, DEMO_L, DEMO_L, DEMO_D, 1.0f, causal);

    std::vector<float> P(DEMO_L * DEMO_L), O(DEMO_L * DEMO_D);
    CUDA_CHECK(cudaMemcpy(P.data(), dS, s_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(O.data(), dO, x_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dX));
    CUDA_CHECK(cudaFree(dS));
    CUDA_CHECK(cudaFree(dO));
    return report_demo(P.data(), O.data()) ? 0 : 1;
}

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    const bool tiled = args.kernel == "tiled";
    if (tiled && (args.demo || args.causal || !args.load.empty() || !args.dump_probs.empty())) {
        fprintf(stderr, "--demo, --causal, --load and --dump-probs need --kernel naive\n");
        return 1;
    }
    if (args.demo) return run_demo(args.causal);

    int L = args.L, d = args.d;
    std::vector<float> Q, K, V;
    if (!args.load.empty()) {
        if (!load_qkv(args.load, L, d, Q, K, V)) {
            fprintf(stderr, "could not read Q, K, V from %s\n", args.load.c_str());
            return 1;
        }
        printf("Loaded %s: L=%d d=%d\n", args.load.c_str(), L, d);
    } else {
        const size_t n = static_cast<size_t>(L) * d;
        Q.resize(n);
        K.resize(n);
        V.resize(n);
        fill_rows(Q.data(), MAT_Q, 0, L, d, args.seed);
        fill_rows(K.data(), MAT_K, 0, L, d, args.seed);
        fill_rows(V.data(), MAT_V, 0, L, d, args.seed);
    }
    const size_t n = static_cast<size_t>(L) * d;
    const size_t qkv_bytes = n * sizeof(float);
    const size_t s_bytes = static_cast<size_t>(L) * L * sizeof(float);
    std::vector<float> O(n);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s\n", prop.name);

    float *dQ, *dK, *dV, *dS, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dK, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dV, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dO, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dS, s_bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(dQ, Q.data(), qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, K.data(), qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, V.data(), qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    const double h2d_ms = elapsed_ms(start, stop);

    auto attention = [&]() {
        if (tiled)
            attention_tiled(dQ, dK, dV, dS, dO, L, L, d, scale);
        else
            attention_naive(dQ, dK, dV, dS, dO, L, L, d, scale, args.causal);
    };
    for (int w = 0; w < 2; ++w) attention();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> times;
    for (int r = 0; r < args.reps; ++r) {
        CUDA_CHECK(cudaEventRecord(start));
        attention();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        times.push_back(elapsed_ms(start, stop));
    }
    const double ms = median(times);

    CUDA_CHECK(cudaMemcpy(O.data(), dO, qkv_bytes, cudaMemcpyDeviceToHost));
    if (!args.dump_probs.empty()) {
        std::vector<float> P(static_cast<size_t>(L) * L);
        CUDA_CHECK(cudaMemcpy(P.data(), dS, s_bytes, cudaMemcpyDeviceToHost));
        if (!save_matrix(args.dump_probs, P.data(), L, L)) {
            fprintf(stderr, "could not write %s\n", args.dump_probs.c_str());
            return 1;
        }
        printf("Wrote attention probabilities to %s\n", args.dump_probs.c_str());
    }

    const std::vector<int> rows = pick_check_rows(L, args.check_rows, args.seed);
    const float err =
        check_output(Q.data(), K.data(), V.data(), O.data(), L, d, scale, rows, args.causal);

    ResultRow row;
    row.version = tiled ? "gpu_tiled" : "gpu_naive";
    row.L = L;
    row.d = d;
    row.workers = 1;
    row.time_ms = ms;
    row.compute_ms = ms;
    row.h2d_ms = h2d_ms;
    row.gflops = attention_gflops(L, d, ms);
    row.max_abs_err = err;
    row.status = status_of(err);
    print_result(row);
    append_csv(args.csv, row);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dQ));
    CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dO));
    CUDA_CHECK(cudaFree(dS));
    return err < TOLERANCE ? 0 : 1;
}
