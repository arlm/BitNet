# GEMINI.md - bitnet.cpp Context

This file provides context and instructions for AI agents working on the `bitnet.cpp` project.

## Project Overview

`bitnet.cpp` is the official inference framework for 1-bit Large Language Models (LLMs), specifically optimized for **BitNet b1.58**. It is built on top of the [llama.cpp](https://github.com/ggerganov/llama.cpp) framework and provides highly optimized kernels for fast and lossless inference on various hardware platforms.

### Key Technologies
- **C++**: Core inference engine, requiring Clang (>=18) or GCC.
- **Python (>=3.9)**: Used for environment setup, model conversion, and kernel code generation.
- **CMake (>=3.22)**: Build system for the C++ components.
- **CUDA**: Supported for GPU acceleration (found in the `gpu/` directory).
- **Quantization Types**:
    - `i2_s`: Standard 1.58-bit quantization.
    - `tl1`: Optimized Look-Up Table (LUT) kernels for **ARM** CPUs.
    - `tl2`: Optimized LUT kernels for **x86_64** CPUs.

## Project Structure
- `3rdparty/llama.cpp/`: The base framework included as a git submodule.
- `src/`: Custom BitNet kernels (`ggml-bitnet-lut.cpp`, `ggml-bitnet-mad.cpp`) and build logic.
- `include/`: Header files for BitNet kernels and configurations.
- `gpu/`: Independent implementation for CUDA-accelerated BitNet inference.
- `utils/`: Scripts for model conversion, benchmarking, and kernel code generation (`codegen_tl1.py`, `codegen_tl2.py`).
- `models/`: Default directory for storing GGUF and safetensors models.

## Key Workflows

### 1. Environment Setup and CPU Build
The `setup_env.py` script is the primary entry point for building the project. it performs GGUF conversion, kernel code generation, and compilation in one step.

```bash
# Example: Setup for a 2B model with i2_s quantization
python setup_env.py -md models/BitNet-b1.58-2B-4T -q i2_s
```

### 2. Running Inference (CPU)
Use `run_inference.py` to run the compiled `llama-cli` with the appropriate parameters.

```bash
python run_inference.py -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf -p "You are a helpful assistant" -cnv
```

### 3. GPU Inference
GPU support is managed separately within the `gpu/` directory.

```bash
# Build GPU kernels
cd gpu/bitnet_kernels && bash compile.sh && cd ..

# Run GPU inference
python generate.py ./checkpoints/ --interactive --chat_format
```

### 4. Benchmarking
```bash
python utils/e2e_benchmark.py -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf -n 128 -p 512 -t 4
```

## Development Conventions

- **Submodule Management**: Changes to `llama.cpp` core should generally be avoided unless specifically required for BitNet support. Always ensure the submodule is initialized (`git submodule update --init --recursive`).
- **Kernel Generation**: Many kernels in `include/bitnet-lut-kernels.h` are auto-generated based on the target model and architecture during the `setup_env.py` execution. Do not manually edit these unless you are modifying the generator scripts in `utils/`.
- **Compiler Requirements**: Clang is highly recommended and sometimes enforced via CMake (`-DCMAKE_C_COMPILER=clang`).
- **Coding Style**: Follows the `llama.cpp` convention (C-style C++ for core GGML components).

## Common Issues & Fixes
- **Build Failures**: Ensure `clang` is in your PATH. On Windows, use the "Developer Command Prompt for VS2022".
- **Missing Models**: Use `huggingface-cli` to download models if `setup_env.py` fails to fetch them automatically.
- **Architecture Mismatch**: Ensure you use the correct quantization type for your CPU (`tl1` for ARM, `tl2` for x86).
