#pragma once

#include "gpu_drc_types.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace gpu_drc {

enum class TransOp : int32_t {
  R0    = 0,
  R90   = 1,
  R180  = 2,
  R270  = 3,
  M0    = 4,
  M45   = 5,
  M90   = 6,
  M135  = 7,
};

struct CellInstance {
  int64_t cell_id;
  int64_t parent_cell_id;
  TransOp trans;
  coord_t tx, ty;
  double mag;
  bool is_array;
  int32_t nx, ny;
  coord_t dx, dy;
};

struct CellRef {
  int64_t cell_id;
  int64_t instance_offset;
  int32_t instance_count;
  int32_t parent_count;
};

struct GPULayout {
  Edge *d_edges;
  PolygonGlyph *d_glyphs;
  BBox *d_glyph_bboxes;
  CellRef *d_cell_refs;
  CellInstance *d_instances;

  int64_t num_edges;
  int64_t num_glyphs;
  int64_t num_cells;
  int64_t num_instances;

  int32_t layer_edge_offsets[256];
  int32_t layer_edge_counts[256];
  int32_t layer_ids[256];

  BBox global_bbox;
  coord_t dbu;
  int32_t num_layers;
  int32_t max_layers;
};

cudaError_t gpu_layout_init(GPULayout *layout, coord_t dbu,
                             int32_t max_layers, int64_t max_edges,
                             int64_t max_glyphs);

cudaError_t gpu_layout_add_polygon(
  GPULayout *layout, int32_t layer_id, int64_t cell_id,
  const Point *points, int32_t num_points,
  cudaStream_t stream);

cudaError_t gpu_layout_add_cell_instance(
  GPULayout *layout, int64_t cell_id, int64_t parent_cell_id,
  TransOp trans, coord_t tx, coord_t ty,
  cudaStream_t stream);

cudaError_t gpu_layout_finalize(GPULayout *layout, cudaStream_t stream);

cudaError_t gpu_layout_free(GPULayout *layout);

cudaError_t gpu_expand_cell(
  GPULayout *layout, int64_t cell_id, const BBox &tile_bbox,
  LayerStorage *layer, cudaStream_t stream);

} // namespace gpu_drc
