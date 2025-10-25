#include <chrono>
#include <iostream>
#include <vector>
#include "../src/onnx_loader.h"
#include "../src/graph.h"

using namespace std;
using namespace std::chrono;

void benchmark_model(const string& model_path, int runs = 10) {
    cout << "⚡ Benchmarking model: " << model_path << " (" << runs << " runs)\n";

    // Load tensors from ONNX model
    auto tensors = load_initializers_from_onnx(model_path);

    // Build computation graph
    Graph graph(tensors);

    // Dummy input (same shape as your TinyMLP model input: 4 floats)
    vector<float> input = { 0.5f, 0.2f, 0.1f, 0.7f };

    // Warm-up run
    graph.forward(input);

    double total_ms = 0.0;

    // Timed benchmark
    for (int i = 0; i < runs; ++i) {
        auto start = high_resolution_clock::now();
        graph.forward(input);
        auto end = high_resolution_clock::now();
        total_ms += duration<double, milli>(end - start).count();
    }

    cout << "✅ Average inference time: " << (total_ms / runs) << " ms\n";
}

int main() {
    benchmark_model("models/tiny_mlp.onnx", 50);
    return 0;
}
