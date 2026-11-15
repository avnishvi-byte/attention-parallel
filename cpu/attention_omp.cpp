#include <omp.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "args.h"
#include "check.h"
#include "csv.h"
#include "data.h"
#include "demo.h"
#include "timer.h"

// Each thread handles whole query rows; scratch gives every thread its own row of scores.
// With causal, row i only attends to keys 0..i and the masked probabilities are zero.
static void attention_omp(const float* Q, const float* K, const float* V, float* O, float* P_out,
                          int L, int d, float scale, bool causal) {
    std::vector<float> scratch(static_cast<size_t>(omp_get_max_threads()) * L);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < L; ++i) {
        float* s = scratch.data() + static_cast<size_t>(omp_get_thread_num()) * L;
        const float* q = Q + static_cast<size_t>(i) * d;
        const int num_keys = causal ? i + 1 : L;

        float row_max = -INFINITY;
        for (int j = 0; j < num_keys; ++j) {
            const float* kj = K + static_cast<size_t>(j) * d;
            float dot = 0.0f;
            for (int k = 0; k < d; ++k) dot += q[k] * kj[k];
            s[j] = dot * scale;
            row_max = std::fmax(row_max, s[j]);
        }

        float sum = 0.0f;
        for (int j = 0; j < num_keys; ++j) {
            s[j] = std::exp(s[j] - row_max);
            sum += s[j];
        }
        const float inv_sum = 1.0f / sum;

        float* o = O + static_cast<size_t>(i) * d;
        for (int k = 0; k < d; ++k) o[k] = 0.0f;
        for (int j = 0; j < num_keys; ++j) {
            const float p = s[j] * inv_sum;
            if (P_out) P_out[static_cast<size_t>(i) * L + j] = p;
            const float* vj = V + static_cast<size_t>(j) * d;
            for (int k = 0; k < d; ++k) o[k] += p * vj[k];
        }
        if (P_out)
            for (int j = num_keys; j < L; ++j) P_out[static_cast<size_t>(i) * L + j] = 0.0f;
    }
}

static int run_demo(bool causal) {
    std::vector<float> P(DEMO_L * DEMO_L), O(DEMO_L * DEMO_D);
    attention_omp(DEMO_X, DEMO_X, DEMO_X, O.data(), P.data(), DEMO_L, DEMO_D, 1.0f, causal);
    return report_demo(P.data(), O.data()) ? 0 : 1;
}

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    if (!args.load.empty() || !args.dump_probs.empty()) {
        fprintf(stderr, "--load and --dump-probs are only available in gpu_attention --kernel naive\n");
        return 1;
    }
    if (args.demo) return run_demo(args.causal);

    const int L = args.L, d = args.d;
    const size_t n = static_cast<size_t>(L) * d;
    std::vector<float> Q(n), K(n), V(n), O(n);
    fill_rows(Q.data(), MAT_Q, 0, L, d, args.seed);
    fill_rows(K.data(), MAT_K, 0, L, d, args.seed);
    fill_rows(V.data(), MAT_V, 0, L, d, args.seed);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::vector<double> times;
    for (int r = 0; r < args.reps; ++r) {
        const double t0 = omp_get_wtime();
        attention_omp(Q.data(), K.data(), V.data(), O.data(), nullptr, L, d, scale, args.causal);
        times.push_back((omp_get_wtime() - t0) * 1e3);
    }
    const double ms = median(times);

    const std::vector<int> rows = pick_check_rows(L, args.check_rows, args.seed);
    const float err =
        check_output(Q.data(), K.data(), V.data(), O.data(), L, d, scale, rows, args.causal);

    ResultRow row;
    row.version = "cpu_omp";
    row.L = L;
    row.d = d;
    row.workers = omp_get_max_threads();
    row.time_ms = ms;
    row.compute_ms = ms;
    row.gflops = attention_gflops(L, d, ms);
    row.max_abs_err = err;
    row.status = status_of(err);
    print_result(row);
    append_csv(args.csv, row);
    return err < TOLERANCE ? 0 : 1;
}
