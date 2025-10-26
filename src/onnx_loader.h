#pragma once
#include <string>
#include <unordered_map>
#include <vector>

struct TensorProtoSimple {
    std::string name;
    std::vector<int64_t> dims;
    std::vector<float> data;
};

struct NodeProtoSimple {
    std::string op_type;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
};

struct ONNXModelSimple {
    std::unordered_map<std::string, TensorProtoSimple> tensors;
    std::vector<NodeProtoSimple> nodes;
};

ONNXModelSimple load_model_from_onnx(const std::string& path);
