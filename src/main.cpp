#include "onnx_loader.h"
#include "graph.h"
#include "benchmark_runner.h"

#include <iostream>

int main() {
    // Run model normally
    auto model = load_model_from_onnx("models/tiny_mlp.onnx");
    Graph graph(model);

    std::vector<float> input = { 0.5f, 0.2f, 0.1f, 0.7f };
    auto output = graph.forward(input);

    std::cout << "\n🧠 Final Output: ";
    for (auto v : output) std::cout << v << " ";
    std::cout << std::endl;

    // ✅ Add benchmark test
    std::cout << "\n⚡ Running benchmark on model...\n";
    benchmark_model("models/tiny_mlp.onnx", 50);

    return 0;
}
