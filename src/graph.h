#pragma once
#include <unordered_map>
#include <string>
#include <vector>
#include "onnx_loader.h"

struct Graph {
    std::unordered_map<std::string, TensorProtoSimple> tensors;

    Graph(const std::unordered_map<std::string, TensorProtoSimple>& loaded)
        : tensors(loaded) {
    }

    std::vector<float> forward(const std::vector<float>& input);
};
