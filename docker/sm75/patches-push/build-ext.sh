#!/usr/bin/env bash
# P1: rebuild _C_stable_libtorch.abi3.so (vLLM v0.34.0 + push LL16p csrc patch)
# inside the fork runtime image (nvcc 13.0, torch 2.14.0+cu130, sm75 only).
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git >/dev/null
python3 -m pip install --no-cache-dir "cmake>=3.26,<4" 2>&1 | tail -1
cmake --version | head -1
export TORCH_CUDA_ARCH_LIST="7.5"
export VLLM_TARGET_DEVICE=cuda
export MAX_JOBS=4
export CMAKE_BUILD_PARALLEL_LEVEL=4
export VLLM_CUTLASS_SRC_DIR=/cutlass
cmake -G Ninja -S /src -B /build \
  -DVLLM_PYTHON_EXECUTABLE="$(which python3)" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DFETCHCONTENT_BASE_DIR=/fetch \
  -DVLLM_GPU_ARCHES=75
ninja -C /build -j4 _C_stable_libtorch
mkdir -p /out
so=$(find /build -name "_C_stable_libtorch*.so" | head -1)
cp -v "$so" /out/_C_stable_libtorch.abi3.so
ls -la /out/
echo BUILD_DONE