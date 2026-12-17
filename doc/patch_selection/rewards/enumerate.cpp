// Exact center-anchored subset search for a linear -> ReLU -> linear fusion head.
// Input rows are first-layer preactivations for the global vector paired with
// each individual patch. Their mean equals the first layer on mean pooling.
#include <algorithm>
#include <cstdint>
#include <limits>

namespace {
constexpr int width = 128;
constexpr int slots = 25;
constexpr int budget = 8;

void visit(const double *patches, int n, const double *weight, const double *sum,
           int start, int count, int sign, int mask, double *best, int *choice) {
    double dot = 0;
    #pragma omp simd reduction(+:dot)
    for (int j = 0; j < width; ++j)
        dot += weight[j] * std::max(0.0, sum[j]);
    const double value = sign * dot / count;
    if (value > best[count - 1]) {
        best[count - 1] = value;
        choice[count - 1] = mask;
    }
    if (count == budget) return;
    alignas(64) double next[width];
    for (int i = start; i < n; ++i) {
        #pragma omp simd
        for (int j = 0; j < width; ++j)
            next[j] = sum[j] + patches[i * width + j];
        visit(patches, n, weight, next, i + 1, count + 1, sign,
              mask | (1 << i), best, choice);
    }
}
}

extern "C" void enumerate_sets(int size, const double *features, const double *weight,
                               const int *valid, const int *sign, int *choices) {
    #pragma omp parallel for schedule(dynamic, 4) num_threads(4)
    for (int i = 0; i < size; ++i) {
        double best[budget];
        std::fill_n(best, budget, -std::numeric_limits<double>::infinity());
        const double *x = features + i * slots * width;
        visit(x, valid[i], weight, x, 1, 1, sign[i], 1, best, choices + i * budget);
    }
}
