#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "args.h"
#include "check.h"
#include "csv.h"
#include "data.h"
#include "kernels.h"
#include "timer.h"

static double max_over_ranks(double value) {
    double result = 0.0;
    MPI_Allreduce(&value, &result, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return result;
}

static int local_rank() {
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    int rank = 0;
    MPI_Comm_rank(node_comm, &rank);
    MPI_Comm_free(&node_comm);
    return rank;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    const Args args = parse_args(argc, argv);
    const int L = args.L, d = args.d;
    if (args.demo || args.causal || !args.load.empty() || !args.dump_probs.empty()) {
        if (rank == 0)
            fprintf(stderr, "--demo, --causal, --load and --dump-probs are not available in mpi_gpu\n");
        MPI_Finalize();
        return 1;
    }
    if (L % P != 0 || L % TILE != 0) {
        if (rank == 0)
            fprintf(stderr, "error: L=%d must be divisible by the number of ranks (%d) and by TILE (%d)\n",
                    L, P, TILE);
        MPI_Finalize();
        return 1;
    }

    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    const int device = local_rank() % device_count;
    CUDA_CHECK(cudaSetDevice(device));

    const int rows = L / P;
    const int row0 = rank * rows;
    const size_t local_n = static_cast<size_t>(rows) * d;
    const size_t full_n = static_cast<size_t>(L) * d;

    // Each rank generates only its own rows of Q, K and V.
    std::vector<float> Q(local_n), K_local(local_n), V_local(local_n), O(local_n);
    std::vector<float> K(full_n), V(full_n);
    fill_rows(Q.data(), MAT_Q, row0, rows, d, args.seed);
    fill_rows(K_local.data(), MAT_K, row0, rows, d, args.seed);
    fill_rows(V_local.data(), MAT_V, row0, rows, d, args.seed);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    const int count = static_cast<int>(local_n);

    auto allgather_kv = [&]() {
        MPI_Allgather(K_local.data(), count, MPI_FLOAT, K.data(), count, MPI_FLOAT, MPI_COMM_WORLD);
        MPI_Allgather(V_local.data(), count, MPI_FLOAT, V.data(), count, MPI_FLOAT, MPI_COMM_WORLD);
    };

    for (int w = 0; w < 2; ++w) allgather_kv();
    std::vector<double> comm_times;
    for (int r = 0; r < args.reps; ++r) {
        MPI_Barrier(MPI_COMM_WORLD);
        const double t0 = MPI_Wtime();
        allgather_kv();
        comm_times.push_back((MPI_Wtime() - t0) * 1e3);
    }

    float *dQ, *dK, *dV, *dS, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, local_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dO, local_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dK, full_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dV, full_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dS, static_cast<size_t>(rows) * L * sizeof(float)));

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    CUDA_CHECK(cudaMemcpy(dQ, Q.data(), local_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, K.data(), full_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, V.data(), full_n * sizeof(float), cudaMemcpyHostToDevice));
    const double h2d_ms = (MPI_Wtime() - t0) * 1e3;

    for (int w = 0; w < 2; ++w) attention_tiled(dQ, dK, dV, dS, dO, rows, L, d, scale);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> compute_times;
    for (int r = 0; r < args.reps; ++r) {
        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        attention_tiled(dQ, dK, dV, dS, dO, rows, L, d, scale);
        CUDA_CHECK(cudaDeviceSynchronize());
        compute_times.push_back((MPI_Wtime() - t0) * 1e3);
    }

    CUDA_CHECK(cudaMemcpy(O.data(), dO, local_n * sizeof(float), cudaMemcpyDeviceToHost));
    const int n_check = L <= FULL_CHECK_MAX_L ? rows : std::max(1, args.check_rows / P);
    const std::vector<int> check = sample_rows(rows, n_check, args.seed + rank);
    const float local_err = check_output(Q.data(), K.data(), V.data(), O.data(), L, d, scale, check);
    float err = 0.0f;
    MPI_Allreduce(&local_err, &err, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);

    const double comm_ms = max_over_ranks(median(comm_times));
    const double compute_ms = max_over_ranks(median(compute_times));
    const double h2d_max = max_over_ranks(h2d_ms);

    if (rank == 0) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        printf("Ranks: %d, device on rank 0: %s\n", P, prop.name);

        ResultRow row;
        row.version = "mpi_gpu";
        row.L = L;
        row.d = d;
        row.workers = P;
        row.comm_ms = comm_ms;
        row.compute_ms = compute_ms;
        row.time_ms = comm_ms + compute_ms;
        row.h2d_ms = h2d_max;
        row.gflops = attention_gflops(L, d, row.time_ms);
        row.max_abs_err = err;
        row.status = status_of(err);
        print_result(row);
        append_csv(args.csv, row);
    }

    CUDA_CHECK(cudaFree(dQ));
    CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dS));
    CUDA_CHECK(cudaFree(dO));
    MPI_Finalize();
    return err < TOLERANCE ? 0 : 1;
}
