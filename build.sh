#!/bin/bash
set -euo pipefail

# GPU DRC Build & Test Script
# Optimized for NVIDIA H100 (SM 9.0 / sm_90a) and RTX 4090 (SM 8.9 / sm_89)
# 
# Usage:
#   GPU_ARCH=sm_89 ./build.sh   - Build for RTX 4090
#   GPU_ARCH=sm_90a ./build.sh  - Build for H100 (default)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p build

GPU_ARCH="${GPU_ARCH:-sm_90a}"
echo "[BUILD] Targeting architecture: $GPU_ARCH"

case "${1:-build}" in
  clean)
    echo "[BUILD] Cleaning..."
    make clean GPU_ARCH="$GPU_ARCH"
    ;;

  build)
    echo "[BUILD] Building GPU DRC library..."
    make -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)" GPU_ARCH="$GPU_ARCH"
    echo "[BUILD] Done."
    ;;

  test)
    echo "[BUILD] Building..."
    make -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)" GPU_ARCH="$GPU_ARCH"
    echo "[BUILD] Running self-test..."
    ./gpu_drc_test
    ;;

  sm_analysis)
    echo "[BUILD] Analyzing SM resource usage..."
    make sm_analysis GPU_ARCH="$GPU_ARCH"
    ;;

  profile)
    echo "[BUILD] Building..."
    make -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)" GPU_ARCH="$GPU_ARCH"
    echo "[BUILD] Profiling with Nsight Compute..."
    make profile
    ;;

  validate)
    echo "[BUILD] Building..."
    make -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)" GPU_ARCH="$GPU_ARCH"
    echo "[VALIDATE] Running validation harness..."
    python3 scripts/validate_drc.py --self-test
    ;;

  drc)
    echo "[BUILD] Building..."
    make -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)" GPU_ARCH="$GPU_ARCH"
    POLY_DUMP="${2:-polygon_dump.bin}"
    OUTPUT="${3:-results.lyrdb}"
    echo "[DRC] Running GPU DRC on $POLY_DUMP..."
    ./gpu_drc_test "$POLY_DUMP" "$OUTPUT"
    if python3 -c "import pya" >/dev/null 2>&1; then
      python3 scripts/write_klayout_rdb.py --polygon-dump "$POLY_DUMP" --output "$OUTPUT"
    fi
    ;;

  *)
    echo "Usage: $0 [build|test|profile|validate|drc|clean|sm_analysis]"
    echo "  GPU_ARCH=sm_89 ./build.sh drc polygon_dump.bin results.lyrdb"
    exit 1
    ;;
esac
