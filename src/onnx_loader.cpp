#include "onnx_loader.h"
#include <onnx/onnx-ml.proto3.pb.h>

#include <fstream>
#include <iostream>
#include <cstring>

using namespace std;


static vector<float> extract_tensor_data(const onnx::TensorProto& tensor) {
    vector<float> out;
    
    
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

unordered_map<string, TensorProtoSimple>
load_initializers_from_onnx(const string& path) {
    unordered_map<string, TensorProtoSimple> tensors;

    // Step 1: open the ONNX file
    fstream input(path, ios::in | ios::binary);
    if (!input.is_open()) {
        cerr << "❌ Failed to open ONNX file: " << path << endl;
        return tensors;
    }


    onnx::ModelProto model;
    if (!model.ParseFromIstream(&input)) {
        cerr << "❌ Failed to parse ONNX model. Maybe file is corrupted?" << endl;
        return tensors;
    }

  
    const onnx::GraphProto& graph = model.graph();

    cout << "📦 Found " << graph.initializer_size() << " tensors in model." << endl;

    for (const auto& init : graph.initializer()) {
        TensorProtoSimple t;
        t.name = init.name();
        t.dims.assign(init.dims().begin(), init.dims().end());
        t.data = extract_tensor_data(init);

        cout << "   ➜ " << t.name << " [";
        for (size_t i = 0; i < t.dims.size(); ++i) {
            cout << t.dims[i];
            if (i + 1 < t.dims.size()) cout << "x";
        }
        cout << "]" << endl;

        tensors[t.name] = move(t);
    }

    return tensors;
}
