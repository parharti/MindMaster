#include "onnx_loader.h"
#include "graph.h"
#include <iostream>

int main() {
    std::string model_path = "models/tiny_mlp.onnx";

    auto tensors = load_initializers_from_onnx(model_path);
    if (tensors.empty()) {
        std::cerr << "[ERROR] Failed to load model.\n";
        return 1;
    }

    Graph g(tensors);

    // Example input (e.g., 1x4)
    std::vector<float> input = { 0.5f, 0.2f, 0.1f, 0.7f };

    auto output = g.forward(input);

    std::cout << "\n[OUTPUT] Model prediction:\n";
    for (auto v : output) std::cout << v << " ";
    std::cout << "\n";

    return 0;
}
