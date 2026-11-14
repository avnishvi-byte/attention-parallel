#pragma once

#include <cmath>
#include <cstdio>

constexpr int DEMO_L = 4;
constexpr int DEMO_D = 2;
inline const char* const DEMO_WORDS[DEMO_L] = {"cat", "sat", "mat", "it"};
inline const float DEMO_X[DEMO_L * DEMO_D] = {1.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f, 0.9f, 0.1f};

// Prints S, P and O for the 4-word example and checks the "it" row against hand-computed values.
inline bool report_demo(const float* P, const float* O) {
    printf("Scores S = X X^T (no scaling)\n%6s", "");
    for (int j = 0; j < DEMO_L; ++j) printf("%8s", DEMO_WORDS[j]);
    printf("\n");
    for (int i = 0; i < DEMO_L; ++i) {
        printf("%6s", DEMO_WORDS[i]);
        for (int j = 0; j < DEMO_L; ++j) {
            float s = 0.0f;
            for (int k = 0; k < DEMO_D; ++k) s += DEMO_X[i * DEMO_D + k] * DEMO_X[j * DEMO_D + k];
            printf("%8.2f", s);
        }
        printf("\n");
    }

    printf("\nAttention P = softmax(S), in percent\n%6s", "");
    for (int j = 0; j < DEMO_L; ++j) printf("%8s", DEMO_WORDS[j]);
    printf("\n");
    for (int i = 0; i < DEMO_L; ++i) {
        printf("%6s", DEMO_WORDS[i]);
        for (int j = 0; j < DEMO_L; ++j) printf("%7.1f%%", 100.0f * P[i * DEMO_L + j]);
        printf("\n");
    }

    printf("\nOutput O = P X\n");
    for (int i = 0; i < DEMO_L; ++i)
        printf("%6s  [%.3f, %.3f]\n", DEMO_WORDS[i], O[i * DEMO_D], O[i * DEMO_D + 1]);

    const float expected_p[DEMO_L] = {0.3286f, 0.1477f, 0.2203f, 0.3034f};
    const float expected_o[DEMO_D] = {0.7118f, 0.2882f};
    bool ok = true;
    for (int j = 0; j < DEMO_L; ++j) ok = ok && std::fabs(P[3 * DEMO_L + j] - expected_p[j]) < 1e-3f;
    for (int k = 0; k < DEMO_D; ++k) ok = ok && std::fabs(O[3 * DEMO_D + k] - expected_o[k]) < 1e-3f;
    printf("\nDemo check (row \"it\"): %s\n", ok ? "PASS" : "FAIL");
    return ok;
}
