#pragma once 
#include <string>
#include <vector>
#include <unordered_map>

struct TensorProtoSimple {
	std::string name;
	std::vector<int>dims;
	std::vector<float>data;
};

std::unordered_map<std::string, TensorProtoSimple>
load_initializers_from_onnx(const std::string& path);
