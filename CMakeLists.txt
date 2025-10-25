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

# --- Sources for main engine
add_executable(mindmatcher
    src/main.cpp
    src/onnx_loader.cpp
    src/ops.cpp
    src/graph.cpp
    C:/Users/sharm/Desktop/vcpkg/installed/x64-windows/include/onnx/onnx-ml.proto3.pb.cc
)

# --- Link libraries for main app
target_link_libraries(mindmatcher PRIVATE
    protobuf::libprotobuf
)

# --- Output folder
set_target_properties(mindmatcher PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# --------------------------------------------------------
# ✅ Add Benchmark Executable
# --------------------------------------------------------
add_executable(mindmatcher_benchmark
    benchmark/benchmark_runner.cpp
    src/onnx_loader.cpp
    src/ops.cpp
    src/graph.cpp
    C:/Users/sharm/Desktop/vcpkg/installed/x64-windows/include/onnx/onnx-ml.proto3.pb.cc
)

target_link_libraries(mindmatcher_benchmark PRIVATE
    protobuf::libprotobuf
)

set_target_properties(mindmatcher_benchmark PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

message(STATUS "✅ MindMatcher build configured with ONNX include path")
