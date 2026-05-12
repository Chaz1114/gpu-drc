#include "../include/gpu_drc_checks.h"
#include "../include/gpu_spatial.h"
#include <cstdio>

namespace gpu_drc {

extern __global__ void drc_check_gridded_kernel(
  const Edge*, int64_t, const int32_t*, const int32_t*, int32_t,
  DRCCheckOptions, Edge*, int64_t, int64_t*);

extern __global__ void two_layer_drc_check_kernel(
  const Edge*, int64_t, const Edge*, int64_t,
  const int32_t*, const int32_t*, const int32_t*, const int32_t*, int32_t,
  DRCCheckOptions, Edge*, int64_t, int64_t*);

extern __global__ void area_check_kernel(
  const Edge*, int64_t, BBox*, int64_t,
  int64_t, Edge*, int64_t, int64_t*);

extern __global__ void angle_check_kernel(
  const Edge*, int64_t,
  double, double, bool, Edge*, int64_t, int64_t*);

extern __global__ void interaction_check_kernel(
  const BBox*, int64_t, const BBox*, int64_t,
  Edge*, int64_t, int64_t*, bool);

static cudaError_t build_candidate_lists_single(
  const LayerStorage *layer, coord_t halo,
  CandidateList *clist, cudaStream_t stream)
{
  return gpu_find_candidates_grid(
    layer->edges, layer->num_edges,
    layer->edges, layer->num_edges,
    halo, clist, stream);
}

static cudaError_t build_candidate_lists_two_layer(
  const LayerStorage *a, const LayerStorage *b, coord_t halo,
  CandidateList *clist_a, CandidateList *clist_b,
  cudaStream_t stream)
{
  cudaError_t err = gpu_find_candidates_grid(
    a->edges, a->num_edges, b->edges, b->num_edges,
    halo, clist_a, stream);
  if (err != cudaSuccess) return err;
  return gpu_find_candidates_grid(
    b->edges, b->num_edges, a->edges, a->num_edges,
    halo, clist_b, stream);
}

static cudaError_t run_single_layer_check(
  const LayerStorage *layer, const DRCCheckOptions &opts,
  DRCOutput *vio, cudaStream_t stream)
{
  cudaError_t err;
  int64_t *d_counter;
  CandidateList clist;

  err = cudaMallocAsync(&d_counter, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(d_counter, 0, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;

  err = build_candidate_lists_single(layer, opts.distance, &clist, stream);
  if (err != cudaSuccess) { cudaFreeAsync(d_counter, stream); return err; }

  int block = 256;
  int grid = (int)((layer->num_edges + block - 1) / block);

  drc_check_gridded_kernel<<< grid, block, 0, stream >>>(
    layer->edges, layer->num_edges,
    clist.candidate_offsets, clist.candidates, (int32_t)clist.max_candidates,
    opts, vio->edge_pairs, vio->max_violations, d_counter);

  err = cudaGetLastError();
  cudaStreamSynchronize(stream);
  cudaMemcpy(&vio->num_violations, d_counter, sizeof(int64_t),
             cudaMemcpyDeviceToHost);

  cudaFreeAsync(d_counter, stream);
  cudaFreeAsync(clist.candidate_offsets, stream);
  cudaFreeAsync(clist.candidates, stream);
  return err;
}

static cudaError_t run_two_layer_check(
  const LayerStorage *a, const LayerStorage *b,
  const DRCCheckOptions &opts,
  DRCOutput *vio, cudaStream_t stream)
{
  cudaError_t err;
  int64_t *d_counter;
  CandidateList clist_a, clist_b;

  err = cudaMallocAsync(&d_counter, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(d_counter, 0, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;

  err = build_candidate_lists_two_layer(a, b, opts.distance, &clist_a, &clist_b, stream);
  if (err != cudaSuccess) { cudaFreeAsync(d_counter, stream); return err; }

  int block = 256;
  int grid = (int)((a->num_edges + block - 1) / block);

  two_layer_drc_check_kernel<<< grid, block, 0, stream >>>(
    a->edges, a->num_edges, b->edges, b->num_edges,
    clist_a.candidate_offsets, clist_a.candidates,
    clist_b.candidate_offsets, clist_b.candidates,
    (int32_t)clist_a.max_candidates,
    opts, vio->edge_pairs, vio->max_violations, d_counter);

  err = cudaGetLastError();
  cudaStreamSynchronize(stream);
  cudaMemcpy(&vio->num_violations, d_counter, sizeof(int64_t),
             cudaMemcpyDeviceToHost);

  cudaFreeAsync(d_counter, stream);
  cudaFreeAsync(clist_a.candidate_offsets, stream);
  cudaFreeAsync(clist_a.candidates, stream);
  cudaFreeAsync(clist_b.candidate_offsets, stream);
  cudaFreeAsync(clist_b.candidates, stream);
  return err;
}

cudaError_t gpu_drc_width_check(
  const LayerStorage *layer, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream)
{
  DRCCheckOptions o = opts;
  o.relation = RelationType::Width;
  o.distance = d;
  o.different_polygons = 0;
  o.different_layers = 0;
  return run_single_layer_check(layer, o, violations, stream);
}

cudaError_t gpu_drc_space_check(
  const LayerStorage *layer, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream)
{
  DRCCheckOptions o = opts;
  o.relation = RelationType::Space;
  o.distance = d;
  o.different_polygons = 1;
  o.different_layers = 0;
  return run_single_layer_check(layer, o, violations, stream);
}

cudaError_t gpu_drc_notch_check(
  const LayerStorage *layer, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream)
{
  DRCCheckOptions o = opts;
  o.relation = RelationType::Space;
  o.distance = d;
  o.different_polygons = 0;
  o.different_layers = 0;
  return run_single_layer_check(layer, o, violations, stream);
}

cudaError_t gpu_drc_isolated_check(
  const LayerStorage *layer, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream)
{
  DRCCheckOptions o = opts;
  o.relation = RelationType::Space;
  o.distance = d;
  o.different_polygons = 0;
  o.different_layers = 0;
  return run_single_layer_check(layer, o, violations, stream);
}

cudaError_t gpu_drc_enclosing_check(
  const LayerStorage *a, const LayerStorage *b, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream)
{
  DRCCheckOptions o = opts;
  o.relation = RelationType::Inside;
  o.distance = d;
  o.different_polygons = 0;
  o.different_layers = 1;
  return run_two_layer_check(a, b, o, violations, stream);
}

cudaError_t gpu_drc_enclosed_check(
  const LayerStorage *a, const LayerStorage *b, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream)
{
  DRCCheckOptions o = opts;
  o.relation = RelationType::Overlap;
  o.distance = d;
  o.different_polygons = 0;
  o.different_layers = 1;
  return run_two_layer_check(a, b, o, violations, stream);
}

cudaError_t gpu_drc_overlap_check(
  const LayerStorage *a, const LayerStorage *b, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream)
{
  DRCCheckOptions o = opts;
  o.relation = RelationType::Overlap;
  o.distance = d;
  o.different_polygons = 0;
  o.different_layers = 1;
  return run_two_layer_check(a, b, o, violations, stream);
}

cudaError_t gpu_drc_separation_check(
  const LayerStorage *a, const LayerStorage *b, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream)
{
  DRCCheckOptions o = opts;
  o.relation = RelationType::Space;
  o.distance = d;
  o.different_polygons = 0;
  o.different_layers = 1;
  return run_two_layer_check(a, b, o, violations, stream);
}

cudaError_t gpu_drc_inside_check(
  const LayerStorage *a, const LayerStorage *b, coord_t d,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream)
{
  DRCCheckOptions o = opts;
  o.relation = RelationType::Inside;
  o.distance = d;
  o.different_polygons = 0;
  o.different_layers = 1;
  return run_two_layer_check(a, b, o, violations, stream);
}

cudaError_t gpu_drc_area_check(
  const LayerStorage *layer, area_t min_area,
  DRCOutput *violations, cudaStream_t stream)
{
  cudaError_t err;
  int64_t *d_counter;

  err = cudaMallocAsync(&d_counter, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(d_counter, 0, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;

  int block = 256;
  int grid = (int)((layer->num_glyphs + block - 1) / block);

  area_check_kernel<<< grid, block, 0, stream >>>(
    layer->edges, layer->num_edges,
    layer->glyph_bboxes, layer->num_glyphs,
    0, violations->edge_pairs,
    violations->max_violations, d_counter);

  err = cudaGetLastError();
  cudaStreamSynchronize(stream);
  cudaMemcpy(&violations->num_violations, d_counter, sizeof(int64_t),
             cudaMemcpyDeviceToHost);
  cudaFreeAsync(d_counter, stream);
  return err;
}

cudaError_t gpu_drc_holes_check(
  const LayerStorage *layer, area_t min_hole_area,
  DRCOutput *violations, cudaStream_t stream)
{
  return gpu_drc_area_check(layer, min_hole_area, violations, stream);
}

cudaError_t gpu_drc_angle_check(
  const LayerStorage *layer, double min_angle, double max_angle,
  bool inverse, DRCOutput *violations, cudaStream_t stream)
{
  cudaError_t err;
  int64_t *d_counter;

  err = cudaMallocAsync(&d_counter, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(d_counter, 0, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;

  int block = 256;
  int grid = (int)((layer->num_edges + block - 1) / block);

  angle_check_kernel<<< grid, block, 0, stream >>>(
    layer->edges, layer->num_edges,
    min_angle, max_angle, inverse,
    violations->edge_pairs,
    violations->max_violations, d_counter);

  err = cudaGetLastError();
  cudaStreamSynchronize(stream);
  cudaMemcpy(&violations->num_violations, d_counter, sizeof(int64_t),
             cudaMemcpyDeviceToHost);
  cudaFreeAsync(d_counter, stream);
  return err;
}

cudaError_t gpu_drc_exact_width_check(
  const LayerStorage *layer, coord_t w,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream)
{
  DRCCheckOptions o = opts;
  o.relation = RelationType::Width;
  o.distance = w;
  o.different_polygons = 0;
  o.different_layers = 0;
  return run_single_layer_check(layer, o, violations, stream);
}

cudaError_t gpu_drc_exact_height_check(
  const LayerStorage *layer, coord_t h,
  const DRCCheckOptions &opts,
  DRCOutput *violations, cudaStream_t stream)
{
  DRCCheckOptions o = opts;
  o.relation = RelationType::Width;
  o.distance = h;
  o.different_polygons = 0;
  o.different_layers = 0;
  return run_single_layer_check(layer, o, violations, stream);
}

cudaError_t gpu_drc_interacting(
  const LayerStorage *a, const LayerStorage *b,
  bool inverse, DRCOutput *violations, cudaStream_t stream)
{
  cudaError_t err;
  int64_t *d_counter;

  err = cudaMallocAsync(&d_counter, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(d_counter, 0, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;

  int block = 256;
  int grid = (int)((a->num_glyphs + block - 1) / block);

  interaction_check_kernel<<< grid, block, 0, stream >>>(
    a->glyph_bboxes, a->num_glyphs,
    b->glyph_bboxes, b->num_glyphs,
    violations->edge_pairs,
    violations->max_violations, d_counter, inverse);

  err = cudaGetLastError();
  cudaStreamSynchronize(stream);
  cudaMemcpy(&violations->num_violations, d_counter, sizeof(int64_t),
             cudaMemcpyDeviceToHost);
  cudaFreeAsync(d_counter, stream);
  return err;
}

} // namespace gpu_drc
