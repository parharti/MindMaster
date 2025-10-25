#pragma once
#include <vector>

// Basic tensor operations
std::vector<float> matmul(const std::vector<float>& A, const std::vector<float>& B,
    int M, int N, int K);

void add_bias_inplace(std::vector<float>& Y, const std::vector<float>& bias, int M, int K);
void relu_inplace(std::vector<float>& v);
void softmax_inplace(std::vector<float>& v, int rows, int cols);
