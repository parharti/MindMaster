#include "graph.h"
#include "ops.h"
#include <iostream>

Graph::Graph(const ONNXModelSimple& model) {
    tensors = model.tensors;
    nodes = model.nodes;
    std::cout << "🧠 Graph constructed with " << nodes.size() << " nodes and "
        << tensors.size() << " tensors.\n";
}

std::vector<float> Graph::forward(const std::vector<float>& input_data) {
    std::vector<float> current = input_data;

    for (const auto& node : nodes) {
#ifdef DEBUG_GRAPH
        std::cout << "🚀 Executing Node: " << node.op_type << std::endl;
#endif


        if (node.op_type == "Gemm") {
            // Gemm = X * W^T + B
            const auto& W = tensors.at(node.inputs[1]);
            const auto& B = tensors.at(node.inputs[2]);

            int in_dim = W.dims[1];
            int out_dim = W.dims[0];
            int batch = current.size() / in_dim;

            auto out = matmul(current, W.data, batch, in_dim, out_dim);
            add_bias_inplace(out, B.data, batch, out_dim);
            current = out;
        }
        else if (node.op_type == "Relu") {
            relu_inplace(current);
        }
        else if (node.op_type == "Softmax") {
            int batch = 1;
            int out_dim = static_cast<int>(current.size());
            softmax_inplace(current, batch, out_dim);
        }
        else {
            std::cerr << "⚠️ Unsupported operation: " << node.op_type << std::endl;
        }
    }

    return current;
}
