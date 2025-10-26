
# MindMatcher

MindMatcher is a small AI inference engine written in C++.

It can:
- Load ONNX models (exported from PyTorch)
- Run forward inference
- Benchmark model performance

---

## Project Structure

- `src/` → Core engine files (graph, ops, ONNX loader)
- `benchmark/` → Benchmarking code
- `models/` → ONNX model files
- `python/` → Scripts for exporting models from PyTorch
- `CMakeLists.txt` → Build configuration

---

## Build Steps

1. Clone the project:
   ```bash
   git clone https://github.com/parharti/MindMatcher.git
   cd MindMatcher
	```
	
2. Build using CMake (update the path of vcpkg ):

   ```bash
   cmake -B build -S . -DCMAKE_TOOLCHAIN_FILE=C:/Users/user/vcpkg/scripts/buildsystems/vcpkg.cmake
   cmake --build build --config Release
   ```

---

## Run Inference

Run the main executable:

```bash
build\bin\Release\mindmatcher.exe
```

Example output:

```
Found 4 tensors in model.
fc1.weight [16x4]
fc1.bias [16]
fc2.weight [3x16]
fc2.bias [3]

Final Output: 0.3749 0.3244 0.3006
```

---

## Benchmark Model

```bash
build\bin\Release\mindmatcher.exe
```

Example output:

```
Benchmarking model: models/tiny_mlp.onnx (50 runs)
Average inference time: 0.00046 ms
```

---

## Roadmap

* [x] Load ONNX model
* [x] Run inference
* [x] Benchmark model
* [ ] Add per-layer profiling
* [ ] GPU / SIMD optimization

---

## Maintainer

**Prisha Sharma**
[GitHub Profile](https://github.com/parharti)

---

> “To understand AI, sometimes you have to rebuild it from scratch.”

