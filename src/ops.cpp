#include "ops.h"
#include <algorithm>
#include <cmath>
#include <cassert>

std::vector<float> matmul(const std::vector<float>& A, const std::vector<float>& B,
    int M, int N, int K) {
    assert((int)A.size() == M * N);
    assert((int)B.size() == N * K);
    std::vector<float> C(M * K, 0.0f);

    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float a = A[m * N + n];
            for (int k = 0; k < K; ++k) {
                C[m * K + k] += a * B[n * K + k];
            }
        }
    }
    return C;
}

void add_bias_inplace(std::vector<float>& Y, const std::vector<float>& bias, int M, int K) {
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k)
            Y[m * K + k] += bias[k];
}

void relu_inplace(std::vector<float>& v) {
    for (auto& x : v) if (x < 0.0f) x = 0.0f;
}

void softmax_inplace(std::vector<float>& v, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        float* row = &v[r * cols];
        float maxv = *std::max_element(row, row + cols);
        float sum = 0.0f;
        for (int c = 0; c < cols; ++c) {
            row[c] = std::exp(row[c] - maxv);
            sum += row[c];
        }
        for (int c = 0; c < cols; ++c) row[c] /= sum;
    }
}
