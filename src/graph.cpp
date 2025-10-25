#include "graph.h"
#include "ops.h"
#include <iostream>

std::vector<float> Graph::forward(const std::vector<float>& input) {
    // This is for a 2-layer MLP model: (input -> fc1 -> relu -> fc2 -> softmax)

    const auto& fc1_w = tensors.at("fc1.weight");
    const auto& fc1_b = tensors.at("fc1.bias");
    const auto& fc2_w = tensors.at("fc2.weight");
    const auto& fc2_b = tensors.at("fc2.bias");

    int in_dim = fc1_w.dims[1];
    int hidden_dim = fc1_w.dims[0];
    int out_dim = fc2_w.dims[0];

    int batch = input.size() / in_dim;

    // FC1: input * W1^T + b1
    auto fc1_out = matmul(input, fc1_w.data, batch, in_dim, hidden_dim);
    add_bias_inplace(fc1_out, fc1_b.data, batch, hidden_dim);
    relu_inplace(fc1_out);

    // FC2: fc1_out * W2^T + b2
    auto fc2_out = matmul(fc1_out, fc2_w.data, batch, hidden_dim, out_dim);
    add_bias_inplace(fc2_out, fc2_b.data, batch, out_dim);

    // Softmax output
    softmax_inplace(fc2_out, batch, out_dim);

    return fc2_out;
}
