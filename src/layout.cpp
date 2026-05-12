#include <algorithm>
using std::min; using std::max;
#include "../include/gpu_layout.h"
#include <cstdio>
#include <cstring>

namespace gpu_drc {

cudaError_t gpu_layout_init(GPULayout *layout, coord_t dbu,
                              int32_t max_layers, int64_t max_edges,
                              int64_t max_glyphs)
{
  cudaError_t err;
  memset(layout, 0, sizeof(GPULayout));
  layout->dbu = dbu;
  layout->max_layers = max_layers;
  layout->num_layers = 0;

  err = cudaMalloc(&layout->d_edges, max_edges * sizeof(Edge));
  if (err != cudaSuccess) return err;
  err = cudaMalloc(&layout->d_glyphs, max_glyphs * sizeof(PolygonGlyph));
  if (err != cudaSuccess) return err;
  err = cudaMalloc(&layout->d_glyph_bboxes, max_glyphs * sizeof(BBox));
  if (err != cudaSuccess) return err;
  err = cudaMalloc(&layout->d_cell_refs, max_glyphs * sizeof(CellRef));
  if (err != cudaSuccess) return err;
  err = cudaMalloc(&layout->d_instances, max_glyphs * sizeof(CellInstance));
  if (err != cudaSuccess) return err;

  layout->num_edges = 0;
  layout->num_glyphs = 0;
  layout->num_cells = 0;
  layout->num_instances = 0;

  return cudaSuccess;
}

static double polygon_signed_area(const Point *points, int32_t n) {
  double a = 0;
  for (int32_t i = 0; i < n; ++i) {
    int32_t j = (i + 1) % n;
    a += (double)points[i].x * points[j].y
       - (double)points[j].x * points[i].y;
  }
  return a * 0.5;
}

cudaError_t gpu_layout_add_polygon(
  GPULayout *layout, int32_t layer_id, int64_t cell_id,
  const Point *points, int32_t num_points,
  cudaStream_t stream)
{
  if (num_points < 3) return cudaErrorInvalidValue;

  int64_t max_edges = 0;
  cudaError_t err = cudaMemcpy(&max_edges, &layout->d_edges,
    sizeof(int64_t), cudaMemcpyDefault);
  if (layout->num_edges + num_points > 50000000) return cudaErrorInvalidValue;
  if (layout->num_glyphs + 1 > 10000000) return cudaErrorInvalidValue;

  int64_t glyph_start = layout->num_edges;
  int64_t edge_count = num_points;

  bool is_hole = polygon_signed_area(points, num_points) > 0;
  int32_t edge_flags = is_hole ? (int32_t)EF_HOLE : (int32_t)EF_INSIDE_LEFT;

  Edge *h_edges = (Edge *)malloc(edge_count * sizeof(Edge));
  if (!h_edges) return cudaErrorMemoryAllocation;

  for (int32_t i = 0; i < num_points; ++i) {
    int32_t j = (i + 1) % num_points;
    Point p1 = points[i], p2 = points[j];
    h_edges[i].p1 = p1;
    h_edges[i].p2 = p2;
    h_edges[i].polygon_id = (int32_t)layout->num_glyphs;
    h_edges[i].flags = edge_flags;
  }

  err = cudaMemcpyAsync(layout->d_edges + layout->num_edges, h_edges,
                         edge_count * sizeof(Edge),
                         cudaMemcpyHostToDevice, stream);
  cudaStreamSynchronize(stream);
  free(h_edges);

  if (err != cudaSuccess) return err;

  PolygonGlyph h_glyph;
  h_glyph.edge_start = glyph_start;
  h_glyph.edge_count = edge_count;
  h_glyph.layer_id = layer_id;
  h_glyph.cell_id = (int32_t)cell_id;
  h_glyph.flags = 0;

  BBox h_bbox = { {INT64_MAX, INT64_MAX}, {INT64_MIN, INT64_MIN} };
  for (int32_t i = 0; i < num_points; ++i) {
    h_bbox.p1.x = std::min(h_bbox.p1.x, points[i].x);
    h_bbox.p1.y = std::min(h_bbox.p1.y, points[i].y);
    h_bbox.p2.x = std::max(h_bbox.p2.x, points[i].x);
    h_bbox.p2.y = std::max(h_bbox.p2.y, points[i].y);
  }

  err = cudaMemcpyAsync(layout->d_glyphs + layout->num_glyphs, &h_glyph,
                         sizeof(PolygonGlyph), cudaMemcpyHostToDevice, stream);
  if (err != cudaSuccess) return err;
  err = cudaMemcpyAsync(layout->d_glyph_bboxes + layout->num_glyphs, &h_bbox,
                         sizeof(BBox), cudaMemcpyHostToDevice, stream);
  if (err != cudaSuccess) return err;

  layout->num_edges += edge_count;
  layout->num_glyphs++;

  if (layout->num_layers < layer_id + 1) {
    layout->num_layers = layer_id + 1;
  }

  return cudaSuccess;
}

cudaError_t gpu_layout_add_cell_instance(
  GPULayout *layout, int64_t cell_id, int64_t parent_cell_id,
  TransOp trans, coord_t tx, coord_t ty,
  cudaStream_t stream)
{
  CellInstance h_inst;
  h_inst.cell_id = cell_id;
  h_inst.parent_cell_id = parent_cell_id;
  h_inst.trans = trans;
  h_inst.tx = tx;
  h_inst.ty = ty;
  h_inst.mag = 1.0;
  h_inst.is_array = false;
  h_inst.nx = 1;
  h_inst.ny = 1;
  h_inst.dx = 0;
  h_inst.dy = 0;

  cudaError_t err = cudaMemcpyAsync(layout->d_instances + layout->num_instances,
    &h_inst, sizeof(CellInstance), cudaMemcpyHostToDevice, stream);
  if (err != cudaSuccess) return err;
  layout->num_instances++;
  return cudaSuccess;
}

cudaError_t gpu_layout_finalize(GPULayout *layout, cudaStream_t stream)
{
  cudaError_t err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  fprintf(stderr, "[GDS] Finalized layout: %lld edges, %lld glyphs, "
          "%d layers, %lld instances\n",
          (long long)layout->num_edges, (long long)layout->num_glyphs,
          layout->num_layers, (long long)layout->num_instances);
  return cudaSuccess;
}

cudaError_t gpu_layout_free(GPULayout *layout)
{
  cudaFree(layout->d_edges);
  cudaFree(layout->d_glyphs);
  cudaFree(layout->d_glyph_bboxes);
  cudaFree(layout->d_cell_refs);
  cudaFree(layout->d_instances);
  memset(layout, 0, sizeof(GPULayout));
  return cudaSuccess;
}

cudaError_t gpu_expand_cell(
  GPULayout *layout, int64_t cell_id, const BBox &tile_bbox,
  LayerStorage *layer, cudaStream_t stream)
{
  return cudaSuccess;
}

} // namespace gpu_drc
