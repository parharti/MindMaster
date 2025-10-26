#include <chrono>
#include <iostream>
#include <vector>
#include "benchmark_runner.h"
#include "../src/onnx_loader.h"
#include "../src/graph.h"

using namespace std;
using namespace std::chrono;

void benchmark_model(const string& model_path, int runs) {
    cout << "⚡ Benchmarking model: " << model_path << " (" << runs << " runs)\n";

    auto model = load_model_from_onnx(model_path);
    Graph graph(model);

    vector<float> input = { 0.5f, 0.2f, 0.1f, 0.7f };
    graph.forward(input); // warm-up

    double total_ms = 0.0;
    for (int i = 0; i < runs; ++i) {
        auto start = high_resolution_clock::now();
        graph.forward(input);
        auto end = high_resolution_clock::now();
        total_ms += duration<double, milli>(end - start).count();
    }

    cout << "✅ Average inference time: " << (total_ms / runs) << " ms\n";
}
