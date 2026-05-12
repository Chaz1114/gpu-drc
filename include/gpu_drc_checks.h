#pragma once

#include "gpu_drc_types.h"
#include <cuda_runtime.h>

namespace gpu_drc {

cudaError_t gpu_drc_width_check(
  const LayerStorage *layer, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_space_check(
  const LayerStorage *layer, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_notch_check(
  const LayerStorage *layer, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_isolated_check(
  const LayerStorage *layer, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_enclosing_check(
  const LayerStorage *a, const LayerStorage *b, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_enclosed_check(
  const LayerStorage *a, const LayerStorage *b, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_overlap_check(
  const LayerStorage *a, const LayerStorage *b, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_separation_check(
  const LayerStorage *a, const LayerStorage *b, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_inside_check(
  const LayerStorage *a, const LayerStorage *b, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_area_check(
  const LayerStorage *layer, area_t min_area,
  DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_holes_check(
  const LayerStorage *layer, area_t min_hole_area,
  DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_angle_check(
  const LayerStorage *layer, double min_angle, double max_angle,
  bool inverse, DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_exact_width_check(
  const LayerStorage *layer, coord_t w,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_exact_height_check(
  const LayerStorage *layer, coord_t h,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream);

cudaError_t gpu_drc_interacting(
  const LayerStorage *a, const LayerStorage *b,
  bool inverse, DRCOutput *violations, cudaStream_t stream);

} // namespace gpu_drc
