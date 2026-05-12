#!/bin/bash
# GPU DRC Setup for RunPod (RTX 4090 / Ada Lovelace)
# GPU_ARCH=sm_89
set -euo pipefail

echo "=== GPU DRC Pod Setup ==="

# Install CUDA Toolkit 12.x
if ! command -v nvcc &>/dev/null; then
  echo "[SETUP] Installing CUDA Toolkit..."
  apt-get update -qq && apt-get install -y -qq wget
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
  dpkg -i cuda-keyring_1.1-1_all.deb
  apt-get update -qq
  apt-get install -y -qq cuda-toolkit-12-6
  echo 'export PATH=/usr/local/cuda-12/bin:$PATH' >> ~/.bashrc
  echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12/lib64:${LD_LIBRARY_PATH:-}' >> ~/.bashrc
  export PATH=/usr/local/cuda-12/bin:$PATH
  export LD_LIBRARY_PATH=/usr/local/cuda-12/lib64:${LD_LIBRARY_PATH:-}
fi

echo "[SETUP] CUDA version:"
nvcc --version | head -1

echo "[SETUP] GPU info:"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv

echo "[SETUP] Ready. Build with:"
echo "  GPU_ARCH=sm_89 ./build.sh build"
echo "  GPU_ARCH=sm_89 ./build.sh drc polygon_dump.bin results.lyrdb"
