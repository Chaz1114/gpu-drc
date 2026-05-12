#ifndef HDR_gpu_tiling
#define HDR_gpu_tiling

#include "gpu_drc_types.h"
#include <cuda_runtime.h>

namespace gpu_drc {

struct TileWorkItem {
  int32_t tile_ix, tile_iy;
  coord_t ox, oy;
  coord_t sx, sy;
  int32_t num_edges_a;
  int32_t edge_offset_a;
  int32_t num_edges_b;
  int32_t edge_offset_b;
};

cudaError_t gpu_tiling_compute_work_items(
  const BBox &global_bbox,
  coord_t tile_width, coord_t tile_height,
  coord_t halo_width, coord_t halo_height,
  TileWorkItem **d_items, int32_t *num_tiles,
  cudaStream_t stream);

cudaError_t gpu_tiling_execute_drc_tiles(
  const LayerStorage *layer_a, const LayerStorage *layer_b,
  const TileWorkItem *d_tiles, int32_t num_tiles,
  DRCCheckOptions opts,
  DRCOutput *violations,
  cudaStream_t stream);

cudaError_t gpu_tiling_deduplicate_across_tiles(
  DRCOutput *tile_violations,
  int32_t num_tiles,
  DRCOutput *merged_violations,
  cudaStream_t stream);

struct H100TilingConfig {
  int32_t blocks_per_sm;
  int32_t threads_per_block;
  int32_t tile_width_dbu;
  int32_t tile_height_dbu;
  int32_t halo_dbu;
  int32_t num_streams;
  bool use_persistent_kernel;
  bool use_tma;

  static H100TilingConfig optimal() {
    return {
      .blocks_per_sm = 8,
      .threads_per_block = 256,
      .tile_width_dbu = 65536,
      .tile_height_dbu = 65536,
      .halo_dbu = 5000,
      .num_streams = 8,
      .use_persistent_kernel = true,
      .use_tma = true,
    };
  }

  static H100TilingConfig balanced() {
    return {
      .blocks_per_sm = 4,
      .threads_per_block = 256,
      .tile_width_dbu = 32768,
      .tile_height_dbu = 32768,
      .halo_dbu = 2500,
      .num_streams = 4,
      .use_persistent_kernel = false,
      .use_tma = true,
    };
  }
};

} // namespace gpu_drc

#endif
