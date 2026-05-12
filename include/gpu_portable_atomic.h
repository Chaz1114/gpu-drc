#pragma once
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ int64_t gpu_atomic_add_i64(int64_t *addr, int64_t val) {
  return (int64_t)atomicAdd((unsigned long long *)addr, (unsigned long long)val);
}
