#include "../include/gpu_tiling.h"

namespace gpu_drc {

cudaError_t gpu_tiling_compute_work_items(
  const BBox &global_bbox,
  coord_t tile_width, coord_t tile_height,
  coord_t halo_width, coord_t halo_height,
  TileWorkItem **d_items, int32_t *num_tiles,
  cudaStream_t stream)
{
  (void)global_bbox;
  (void)tile_width;
  (void)tile_height;
  (void)halo_width;
  (void)halo_height;
  (void)d_items;
  (void)num_tiles;
  (void)stream;
  return cudaErrorNotSupported;
}

cudaError_t gpu_tiling_execute_drc_tiles(
  const LayerStorage *layer_a, const LayerStorage *layer_b,
  const TileWorkItem *d_tiles, int32_t num_tiles,
  DRCCheckOptions opts,
  DRCOutput *violations,
  cudaStream_t stream)
{
  (void)layer_a;
  (void)layer_b;
  (void)d_tiles;
  (void)num_tiles;
  (void)opts;
  (void)violations;
  (void)stream;
  return cudaErrorNotSupported;
}

cudaError_t gpu_tiling_deduplicate_across_tiles(
  DRCOutput *tile_violations,
  int32_t num_tiles,
  DRCOutput *merged_violations,
  cudaStream_t stream)
{
  (void)tile_violations;
  (void)num_tiles;
  (void)merged_violations;
  (void)stream;
  return cudaErrorNotSupported;
}

} // namespace gpu_drc
