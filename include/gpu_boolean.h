#pragma once

#include "gpu_drc_types.h"
#include <cuda_runtime.h>

namespace gpu_drc {

cudaError_t gpu_boolean_and(
  const LayerStorage *a, const LayerStorage *b,
  LayerStorage *result, cudaStream_t stream);

cudaError_t gpu_boolean_or(
  const LayerStorage *a, const LayerStorage *b,
  LayerStorage *result, cudaStream_t stream);

cudaError_t gpu_boolean_not(
  const LayerStorage *a, const LayerStorage *b,
  LayerStorage *result, cudaStream_t stream);

cudaError_t gpu_boolean_xor(
  const LayerStorage *a, const LayerStorage *b,
  LayerStorage *result, cudaStream_t stream);

cudaError_t gpu_merge(
  const LayerStorage *input,
  LayerStorage *result, cudaStream_t stream);

cudaError_t gpu_clip(
  const LayerStorage *input, BBox clip_box,
  LayerStorage *result, cudaStream_t stream);

} // namespace gpu_drc
