#pragma once

#include "gpu_drc_types.h"
#include <cuda_runtime.h>

namespace gpu_drc {

cudaError_t gpu_sizing(
  const LayerStorage *input, coord_t dx, coord_t dy,
  bool merge_result, LayerStorage *result, cudaStream_t stream);

cudaError_t gpu_sizing_square(
  const LayerStorage *input, coord_t d,
  bool merge_result, LayerStorage *result, cudaStream_t stream);

cudaError_t gpu_edge_offset(
  const Edge *edges, int64_t num_edges,
  coord_t dx, coord_t dy,
  Edge *output, cudaStream_t stream);

} // namespace gpu_drc
