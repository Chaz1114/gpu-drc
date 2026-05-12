#include "../include/gpu_drc_types.h"
#include "../include/gpu_portable_atomic.h"
#include "../include/gpu_boolean.h"
#include "../include/gpu_spatial.h"
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdio>

namespace cg = cooperative_groups;

namespace gpu_drc {

__device__ __forceinline__ bool edges_intersect(
  Edge a, Edge b, coord_t *ix, coord_t *iy)
{
  coord_t s1_x = a.p2.x - a.p1.x;
  coord_t s1_y = a.p2.y - a.p1.y;
  coord_t s2_x = b.p2.x - b.p1.x;
  coord_t s2_y = b.p2.y - b.p1.y;

  double denom = (double)(-s2_x * s1_y + s1_x * s2_y);
  if (fabs(denom) < 1e-12) return false;

  double s = (double)(-s1_y * (a.p1.x - b.p1.x) + s1_x * (a.p1.y - b.p1.y)) / denom;
  double t = (double)( s2_x * (a.p1.y - b.p1.y) - s2_y * (a.p1.x - b.p1.x)) / denom;

  if (s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0) {
    *ix = (coord_t)(a.p1.x + t * s1_x);
    *iy = (coord_t)(a.p1.y + t * s1_y);
    return true;
  }
  return false;
}

__global__ void boolean_union_kernel(
  const Edge *edges_a, int64_t num_a,
  const Edge *edges_b, int64_t num_b,
  const BBox *bboxes_b,
  Edge *output, int64_t *output_count)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_a) return;

  Edge e_a = edges_a[tid];
  BBox bb_a = e_a.bbox().enlarged(1, 1);
  int32_t poly_a = e_a.polygon_id;
  bool kept = true;

  for (int64_t j = 0; j < num_b; ++j) {
    BBox bb_b = bboxes_b[j];
    if (bb_a.touches(bb_b)) {
      Edge e_b = edges_b[j];
      int32_t poly_b = e_b.polygon_id;
      if (poly_a != poly_b) {
        if (bb_a.p1.x >= bb_b.p1.x && bb_a.p1.y >= bb_b.p1.y &&
            bb_a.p2.x <= bb_b.p2.x && bb_a.p2.y <= bb_b.p2.y) {
          kept = false;
          break;
        }
      }
    }
  }

  if (kept) {
    int64_t idx = gpu_atomic_add_i64(output_count, (int64_t)1);
    output[idx] = e_a;
  }
}

__global__ void boolean_intersection_kernel(
  const Edge *edges_a, int64_t num_a,
  const Edge *edges_b, int64_t num_b,
  const BBox *bboxes_b,
  Edge *output, int64_t *output_count)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_a) return;

  Edge e_a = edges_a[tid];
  BBox bb_a = e_a.bbox().enlarged(1, 1);

  for (int64_t j = 0; j < num_b; ++j) {
    BBox bb_b = bboxes_b[j];
    if (bb_a.touches(bb_b)) {
      int64_t idx = gpu_atomic_add_i64(output_count, (int64_t)1);
      output[idx] = e_a;
      break;
    }
  }
}

__global__ void boolean_subtraction_kernel(
  const Edge *edges_a, int64_t num_a,
  const Edge *edges_b, int64_t num_b,
  const BBox *bboxes_b,
  Edge *output, int64_t *output_count)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_a) return;

  Edge e_a = edges_a[tid];
  BBox bb_a = e_a.bbox().enlarged(1, 1);

  for (int64_t j = 0; j < num_b; ++j) {
    BBox bb_b = bboxes_b[j];
    if (bb_a.touches(bb_b)) return;
  }

  int64_t idx = gpu_atomic_add_i64(output_count, (int64_t)1);
  output[idx] = e_a;
}

__global__ void boolean_xor_kernel(
  const Edge *edges_a, int64_t num_a,
  const Edge *edges_b, int64_t num_b,
  const BBox *bboxes_a, const BBox *bboxes_b,
  Edge *output, int64_t *output_count)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_a + num_b) return;

  if (tid < num_a) {
    Edge e_a = edges_a[tid];
    BBox bb_a = bboxes_a[tid].enlarged(1, 1);
    for (int64_t j = 0; j < num_b; ++j) {
      if (bb_a.touches(bboxes_b[j])) return;
    }
    int64_t idx = gpu_atomic_add_i64(output_count, (int64_t)1);
    output[idx] = e_a;
  } else {
    int64_t b_tid = tid - num_a;
    Edge e_b = edges_b[b_tid];
    BBox bb_b = bboxes_b[b_tid].enlarged(1, 1);
    for (int64_t j = 0; j < num_a; ++j) {
      if (bb_b.touches(bboxes_a[j])) return;
    }
    int64_t idx = gpu_atomic_add_i64(output_count, (int64_t)1);
    output[idx] = e_b;
  }
}

__global__ void merge_polygons_kernel(
  const Edge *edges, int64_t num_edges,
  const BBox *bboxes, Edge *output,
  int64_t *output_count)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_edges) return;

  Edge e_i = edges[tid];
  BBox bb_i = bboxes[tid];
  int32_t poly_i = e_i.polygon_id;

  bool absorbed = false;
  for (int64_t j = 0; j < num_edges; ++j) {
    if (j == tid) continue;
    Edge e_j = edges[j];
    if (e_j.polygon_id == poly_i) continue;

    BBox bb_j = bboxes[j];
    if (bb_j.p1.x <= bb_i.p1.x && bb_j.p1.y <= bb_i.p1.y &&
        bb_j.p2.x >= bb_i.p2.x && bb_j.p2.y >= bb_i.p2.y) {
      absorbed = true;
      break;
    }
  }

  if (!absorbed) {
    int64_t idx = gpu_atomic_add_i64(output_count, (int64_t)1);
    output[idx] = e_i;
  }
}

__global__ void clip_to_bbox_kernel(
  const Edge *edges, int64_t num_edges,
  BBox clip_box, Edge *output,
  int64_t max_output, int64_t *output_count)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_edges) return;

  Edge e = edges[tid];

  bool p1_inside = (e.p1.x >= clip_box.p1.x && e.p1.x <= clip_box.p2.x &&
                     e.p1.y >= clip_box.p1.y && e.p1.y <= clip_box.p2.y);
  bool p2_inside = (e.p2.x >= clip_box.p1.x && e.p2.x <= clip_box.p2.x &&
                     e.p2.y >= clip_box.p1.y && e.p2.y <= clip_box.p2.y);

  if (p1_inside && p2_inside) {
    int64_t idx = gpu_atomic_add_i64(output_count, (int64_t)1);
    if (idx < max_output) output[idx] = e;
  } else if (p1_inside || p2_inside) {
    int64_t idx = gpu_atomic_add_i64(output_count, (int64_t)1);
    if (idx < max_output) {
      Point p1 = e.p1, p2 = e.p2;

      p1.x = max(p1.x, clip_box.p1.x);
      p1.y = max(p1.y, clip_box.p1.y);
      p1.x = min(p1.x, clip_box.p2.x);
      p1.y = min(p1.y, clip_box.p2.y);

      p2.x = max(p2.x, clip_box.p1.x);
      p2.y = max(p2.y, clip_box.p1.y);
      p2.x = min(p2.x, clip_box.p2.x);
      p2.y = min(p2.y, clip_box.p2.y);

      output[idx].p1 = p1;
      output[idx].p2 = p2;
      output[idx].polygon_id = e.polygon_id;
      output[idx].flags = e.flags;
    }
  }
}

static cudaError_t alloc_result_edges(LayerStorage *result, int64_t count,
                                       cudaStream_t stream) {
  result->edge_capacity = count;
  result->num_edges = 0;
  result->num_glyphs = 1;
  result->is_merged = false;
  return cudaMallocAsync(&result->edges, count * sizeof(Edge), stream);
}

cudaError_t gpu_boolean_and(
  const LayerStorage *a, const LayerStorage *b,
  LayerStorage *result, cudaStream_t stream)
{
  int64_t max_out = a->num_edges;
  int64_t *d_count;

  cudaError_t err = alloc_result_edges(result, max_out, stream);
  if (err != cudaSuccess) return err;
  err = cudaMallocAsync(&d_count, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(d_count, 0, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;

  int block = 256;
  int grid = (int)((a->num_edges + block - 1) / block);

  boolean_intersection_kernel<<<grid, block, 0, stream>>>(
    a->edges, a->num_edges, b->edges, b->num_edges,
    b->glyph_bboxes, result->edges, d_count);

  cudaStreamSynchronize(stream);
  cudaMemcpy(&result->num_edges, d_count, sizeof(int64_t),
             cudaMemcpyDeviceToHost);
  cudaFreeAsync(d_count, stream);
  return cudaGetLastError();
}

cudaError_t gpu_boolean_or(
  const LayerStorage *a, const LayerStorage *b,
  LayerStorage *result, cudaStream_t stream)
{
  int64_t max_out = a->num_edges + b->num_edges;
  int64_t *d_count;

  cudaError_t err = alloc_result_edges(result, max_out, stream);
  if (err != cudaSuccess) return err;
  err = cudaMallocAsync(&d_count, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(d_count, 0, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;

  int block = 256;
  int grid_a = (int)((a->num_edges + block - 1) / block);

  boolean_union_kernel<<<grid_a, block, 0, stream>>>(
    a->edges, a->num_edges, b->edges, b->num_edges,
    b->glyph_bboxes, result->edges, d_count);

  int grid_b = (int)((b->num_edges + block - 1) / block);

  boolean_union_kernel<<<grid_b, block, 0, stream>>>(
    b->edges, b->num_edges, a->edges, a->num_edges,
    a->glyph_bboxes, result->edges, d_count);

  cudaStreamSynchronize(stream);
  cudaMemcpy(&result->num_edges, d_count, sizeof(int64_t),
             cudaMemcpyDeviceToHost);
  cudaFreeAsync(d_count, stream);
  return cudaGetLastError();
}

cudaError_t gpu_boolean_not(
  const LayerStorage *a, const LayerStorage *b,
  LayerStorage *result, cudaStream_t stream)
{
  int64_t max_out = a->num_edges;
  int64_t *d_count;

  cudaError_t err = alloc_result_edges(result, max_out, stream);
  if (err != cudaSuccess) return err;
  err = cudaMallocAsync(&d_count, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(d_count, 0, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;

  int block = 256;
  int grid = (int)((a->num_edges + block - 1) / block);

  boolean_subtraction_kernel<<<grid, block, 0, stream>>>(
    a->edges, a->num_edges, b->edges, b->num_edges,
    b->glyph_bboxes, result->edges, d_count);

  cudaStreamSynchronize(stream);
  cudaMemcpy(&result->num_edges, d_count, sizeof(int64_t),
             cudaMemcpyDeviceToHost);
  cudaFreeAsync(d_count, stream);
  return cudaGetLastError();
}

cudaError_t gpu_boolean_xor(
  const LayerStorage *a, const LayerStorage *b,
  LayerStorage *result, cudaStream_t stream)
{
  int64_t max_out = a->num_edges + b->num_edges;
  int64_t *d_count;

  cudaError_t err = alloc_result_edges(result, max_out, stream);
  if (err != cudaSuccess) return err;
  err = cudaMallocAsync(&d_count, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(d_count, 0, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;

  int block = 256;
  int grid = (int)((max_out + block - 1) / block);

  boolean_xor_kernel<<<grid, block, 0, stream>>>(
    a->edges, a->num_edges, b->edges, b->num_edges,
    a->glyph_bboxes, b->glyph_bboxes,
    result->edges, d_count);

  cudaStreamSynchronize(stream);
  cudaMemcpy(&result->num_edges, d_count, sizeof(int64_t),
             cudaMemcpyDeviceToHost);
  cudaFreeAsync(d_count, stream);
  return cudaGetLastError();
}

cudaError_t gpu_merge(
  const LayerStorage *input,
  LayerStorage *result, cudaStream_t stream)
{
  int64_t max_out = input->num_edges;
  int64_t *d_count;

  cudaError_t err = alloc_result_edges(result, max_out, stream);
  if (err != cudaSuccess) return err;
  err = cudaMallocAsync(&d_count, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(d_count, 0, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;

  int block = 256;
  int grid = (int)((input->num_edges + block - 1) / block);

  merge_polygons_kernel<<<grid, block, 0, stream>>>(
    input->edges, input->num_edges, input->glyph_bboxes,
    result->edges, d_count);
  result->is_merged = true;

  cudaStreamSynchronize(stream);
  cudaMemcpy(&result->num_edges, d_count, sizeof(int64_t),
             cudaMemcpyDeviceToHost);
  cudaFreeAsync(d_count, stream);
  return cudaGetLastError();
}

cudaError_t gpu_clip(
  const LayerStorage *input, BBox clip_box,
  LayerStorage *result, cudaStream_t stream)
{
  int64_t max_out = input->num_edges;
  int64_t *d_count;

  cudaError_t err = alloc_result_edges(result, max_out, stream);
  if (err != cudaSuccess) return err;
  err = cudaMallocAsync(&d_count, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(d_count, 0, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;

  int block = 256;
  int grid = (int)((input->num_edges + block - 1) / block);

  clip_to_bbox_kernel<<<grid, block, 0, stream>>>(
    input->edges, input->num_edges, clip_box,
    result->edges, max_out, d_count);

  cudaStreamSynchronize(stream);
  cudaMemcpy(&result->num_edges, d_count, sizeof(int64_t),
             cudaMemcpyDeviceToHost);
  cudaFreeAsync(d_count, stream);
  return cudaGetLastError();
}

} // namespace gpu_drc
