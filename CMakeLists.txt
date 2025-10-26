cmake_minimum_required(VERSION 3.16)
project(MindMatcher VERSION 0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- Include paths
include_directories(
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/benchmark"
    "C:/Users/sharm/Desktop/vcpkg/installed/x64-windows/include"
    "C:/Users/sharm/Desktop/vcpkg/installed/x64-windows/include/onnx"
)
link_directories("C:/Users/sharm/Desktop/vcpkg/installed/x64-windows/lib")

# --- Protobuf
set(Protobuf_DIR "C:/Users/sharm/Desktop/vcpkg/installed/x64-windows/share/protobuf")
find_package(protobuf CONFIG REQUIRED)

# --- Sources for the unified app
add_executable(mindmatcher
    src/main.cpp
    src/onnx_loader.cpp
    src/ops.cpp
    src/graph.cpp
    benchmark/benchmark_runner.cpp   # ✅ include this so linker finds benchmark_model()
    C:/Users/sharm/Desktop/vcpkg/installed/x64-windows/include/onnx/onnx-ml.proto3.pb.cc
)

# --- Link libraries
target_link_libraries(mindmatcher PRIVATE
    protobuf::libprotobuf
)

# --- Output folder
set_target_properties(mindmatcher PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

message(STATUS "✅ MindMatcher build configured successfully with ONNX include path")
