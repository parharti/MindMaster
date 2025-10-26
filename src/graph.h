#pragma once
#include "onnx_loader.h"
#include <vector>
#include <unordered_map>

class Graph {
public:
    Graph(const ONNXModelSimple& model);
    std::vector<float> forward(const std::vector<float>& input);

private:
    std::unordered_map<std::string, TensorProtoSimple> tensors;
    std::vector<NodeProtoSimple> nodes;
};
