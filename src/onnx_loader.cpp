#include "onnx_loader.h"
#include <onnx/onnx-ml.proto3.pb.h>
#include <fstream>
#include <iostream>
#include <cstring>

// Helper: extract tensor data
static std::vector<float> extract_tensor_data(const onnx::TensorProto& tensor) {
    std::vector<float> out;

    if (!tensor.raw_data().empty()) {
        const std::string& raw = tensor.raw_data();
        size_t num_floats = raw.size() / sizeof(float);
        out.resize(num_floats);
        memcpy(out.data(), raw.data(), raw.size());
    }
    else {
        out.assign(tensor.float_data().begin(), tensor.float_data().end());
    }

    return out;
}

// Main loader
ONNXModelSimple load_model_from_onnx(const std::string& path) {
    ONNXModelSimple model_simple;

    std::fstream input(path, std::ios::in | std::ios::binary);
    if (!input.is_open()) {

        std::cerr << "❌ Failed to open ONNX file: " << path << std::endl;
        return model_simple;

    }

    onnx::ModelProto model;
    if (!model.ParseFromIstream(&input)) {
        std::cerr << "❌ Failed to parse ONNX model!" << std::endl;
        return model_simple;

    }

    const onnx::GraphProto& graph = model.graph();

    std::cout << "📦 Found " << graph.initializer_size() << " tensors in model." << std::endl;

    // Extract tensors
    for (const auto& init : graph.initializer()) {
        TensorProtoSimple t;
        t.name = init.name();
        t.dims.assign(init.dims().begin(), init.dims().end());
        t.data = extract_tensor_data(init);

        std::cout << "   ➜ " << t.name << " [";
        for (size_t i = 0; i < t.dims.size(); ++i) {
            std::cout << t.dims[i];
            if (i + 1 < t.dims.size()) std::cout << "x";
        }
        std::cout << "]" << std::endl;

        model_simple.tensors[t.name] = std::move(t);
    }

    // Extract nodes
    std::cout << "\n🧠 Model Layers (Nodes):" << std::endl;
    for (const auto& node : graph.node()) {
        NodeProtoSimple n;
        n.op_type = node.op_type();
        n.inputs.assign(node.input().begin(), node.input().end());
        n.outputs.assign(node.output().begin(), node.output().end());
        model_simple.nodes.push_back(n);

        std::cout << "   ➜ " << n.op_type << " | Inputs: ";
        for (const auto& inp : n.inputs) std::cout << inp << " ";
        std::cout << " | Outputs: ";
        for (const auto& out : n.outputs) std::cout << out << " ";
        std::cout << std::endl;
    }

    return model_simple;
}
