#include "../include/gpu_drc_types.h"
#include "../include/gpu_portable_atomic.h"
#include "../include/gpu_sizing.h"
#include "../include/gpu_boolean.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cfloat>

namespace gpu_drc {

__device__ __forceinline__ void offset_edge(
  Edge in, coord_t dx, coord_t dy, Edge *out)
{
  coord_t ex = in.p2.x - in.p1.x;
  coord_t ey = in.p2.y - in.p1.y;
  double len = sqrt((double)ex * ex + (double)ey * ey);
  if (len < 1e-12) {
    *out = in;
    return;
  }

  double nx = -ey / len;
  double ny = ex / len;

  coord_t ox = (coord_t)(nx * (double)dx);
  coord_t oy = (coord_t)(ny * (double)dy);

  out->p1 = {in.p1.x + ox, in.p1.y + oy};
  out->p2 = {in.p2.x + ox, in.p2.y + oy};
  out->polygon_id = in.polygon_id;
  out->flags = in.flags;
}

__global__ void edge_offset_kernel(
  const Edge *edges, int64_t num_edges,
  coord_t dx, coord_t dy,
  Edge *output)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_edges) return;

  offset_edge(edges[tid], dx, dy, &output[tid]);
}

__global__ void sizing_square_kernel(
  const Edge *edges, int64_t num_edges,
  coord_t d, Edge *output,
  int32_t *corner_counts)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_edges) return;

  Edge e = edges[tid];
  coord_t ex = e.p2.x - e.p1.x;
  coord_t ey = e.p2.y - e.p1.y;
  double len = sqrt((double)ex * ex + (double)ey * ey);
  if (len < 1e-12) return;

  double nx = -ey / len;
  double ny = ex / len;

  coord_t ox = (coord_t)(nx * (double)d);
  coord_t oy = (coord_t)(ny * (double)d);

  output[3 * tid].p1 = {e.p1.x + ox, e.p1.y + oy};
  output[3 * tid].p2 = {e.p2.x + ox, e.p2.y + oy};
  output[3 * tid].polygon_id = e.polygon_id;
  output[3 * tid].flags = e.flags;

  coord_t sx = (ex > 0) ? d : -d;
  coord_t sy = (ey > 0) ? d : -d;

  output[3 * tid + 1].p1 = {e.p2.x + ox, e.p2.y + oy};
  output[3 * tid + 1].p2 = {e.p2.x + ox + sx, e.p2.y + oy + sy};
  output[3 * tid + 1].polygon_id = e.polygon_id;
  output[3 * tid + 1].flags = EF_NONE;

  output[3 * tid + 2].p1 = {e.p1.x + ox + sx, e.p1.y + oy + sy};
  output[3 * tid + 2].p2 = {e.p1.x + ox, e.p1.y + oy};
  output[3 * tid + 2].polygon_id = e.polygon_id;
  output[3 * tid + 2].flags = EF_NONE;

  corner_counts[tid] = 2;
}

__global__ void grow_with_corners_kernel(
  const Edge *edges, int64_t num_edges,
  coord_t d, Edge *output,
  int64_t max_output, int64_t *output_count)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_edges) return;

  Edge e = edges[tid];
  coord_t ex = e.p2.x - e.p1.x;
  coord_t ey = e.p2.y - e.p1.y;
  double len = sqrt((double)ex * ex + (double)ey * ey);
  if (len < 1e-12) return;

  double nx = -ey / len;
  double ny = ex / len;

  coord_t ox = (coord_t)(nx * (double)d);
  coord_t oy = (coord_t)(ny * (double)d);

  int64_t base = gpu_atomic_add_i64(output_count, (int64_t)3);
  if (base + 3 <= max_output) {
    output[base].p1 = {e.p1.x + ox, e.p1.y + oy};
    output[base].p2 = {e.p2.x + ox, e.p2.y + oy};
    output[base].polygon_id = e.polygon_id;
    output[base].flags = e.flags;

    coord_t dir_x = (coord_t)((double)ex / len * d * 0.5);
    coord_t dir_y = (coord_t)((double)ey / len * d * 0.5);

    output[base + 1].p1 = {e.p2.x + ox - dir_x, e.p2.y + oy - dir_y};
    output[base + 1].p2 = {(coord_t)(e.p2.x + ox + nx * d / 2), (coord_t)(e.p2.y + oy + ny * d / 2)};
    output[base + 1].polygon_id = e.polygon_id;
    output[base + 1].flags = EF_NONE;

    output[base + 2].p1 = {(coord_t)(e.p1.x + ox + nx * d / 2), (coord_t)(e.p1.y + oy + ny * d / 2)};
    output[base + 2].p2 = {e.p1.x + ox - dir_x, e.p1.y + oy - dir_y};
    output[base + 2].polygon_id = e.polygon_id;
    output[base + 2].flags = EF_NONE;
  }
}

__global__ void shrink_with_corners_kernel(
  const Edge *edges, int64_t num_edges,
  coord_t d, Edge *output,
  int64_t max_output, int64_t *output_count)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_edges) return;

  Edge e = edges[tid];
  coord_t ex = e.p2.x - e.p1.x;
  coord_t ey = e.p2.y - e.p1.y;
  double len = sqrt((double)ex * ex + (double)ey * ey);
  if (len < 1e-12) return;

  double nx = -ey / len;
  double ny = ex / len;

  coord_t ox = (coord_t)(-nx * (double)d);
  coord_t oy = (coord_t)(-ny * (double)d);

  int64_t base = gpu_atomic_add_i64(output_count, (int64_t)1);
  if (base < max_output) {
    output[base].p1 = {e.p1.x + ox, e.p1.y + oy};
    output[base].p2 = {e.p2.x + ox, e.p2.y + oy};
    output[base].polygon_id = e.polygon_id;
    output[base].flags = e.flags;
  }
}

cudaError_t gpu_edge_offset(
  const Edge *edges, int64_t num_edges,
  coord_t dx, coord_t dy,
  Edge *output, cudaStream_t stream)
{
  int block = 256;
  int grid = (num_edges + block - 1) / block;

  edge_offset_kernel<<<grid, block, 0, stream>>>(
    edges, num_edges, dx, dy, output);

  return cudaGetLastError();
}

cudaError_t gpu_sizing(
  const LayerStorage *input, coord_t dx, coord_t dy,
  bool merge_result, LayerStorage *result, cudaStream_t stream)
{
  bool is_grow_x = (dx > 0), is_grow_y = (dy > 0);
  coord_t abs_dx = coord_abs(dx), abs_dy = coord_abs(dy);

  int64_t max_out = input->num_edges;
  if (is_grow_x || is_grow_y) max_out = input->num_edges * 3;

  int64_t *d_count;
  cudaError_t err = cudaMallocAsync(&d_count, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(d_count, 0, sizeof(int64_t), stream);
  if (err != cudaSuccess) return err;

  err = cudaMallocAsync(&result->edges, max_out * sizeof(Edge), stream);
  if (err != cudaSuccess) { cudaFreeAsync(d_count, stream); return err; }

  int block = 256;
  int grid = (int)((input->num_edges + block - 1) / block);

  if (is_grow_x && is_grow_y) {
    grow_with_corners_kernel<<<grid, block, 0, stream>>>(
      input->edges, input->num_edges,
      coord_max(abs_dx, abs_dy), result->edges, max_out, d_count);
  } else if (!is_grow_x && !is_grow_y) {
    shrink_with_corners_kernel<<<grid, block, 0, stream>>>(
      input->edges, input->num_edges,
      coord_max(abs_dx, abs_dy), result->edges, max_out, d_count);
  } else {
    edge_offset_kernel<<<grid, block, 0, stream>>>(
      input->edges, input->num_edges, dx, dy, result->edges);
    cudaMemsetAsync(d_count, input->num_edges * sizeof(int64_t), 0, stream);
  }

  cudaStreamSynchronize(stream);
  cudaMemcpy(&result->num_edges, d_count, sizeof(int64_t),
             cudaMemcpyDeviceToHost);
  cudaFreeAsync(d_count, stream);

  if (merge_result && result->num_edges > 0) {
    LayerStorage merged;
    err = gpu_merge(result, &merged, stream);
    if (err == cudaSuccess) {
      *result = merged;
    }
  }

  return cudaGetLastError();
}

cudaError_t gpu_sizing_square(
  const LayerStorage *input, coord_t d,
  bool merge_result, LayerStorage *result, cudaStream_t stream)
{
  int64_t max_out = input->num_edges * 3;

  cudaMallocAsync(&result->edges, max_out * sizeof(Edge), stream);
  result->num_edges = max_out;
  result->num_glyphs = 1;

  int block = 256;
  int grid = (input->num_edges + block - 1) / block;

  int32_t *d_corner_counts;
  cudaMallocAsync(&d_corner_counts, input->num_edges * sizeof(int32_t), stream);

  sizing_square_kernel<<<grid, block, 0, stream>>>(
    input->edges, input->num_edges, d,
    result->edges, d_corner_counts);

  cudaFreeAsync(d_corner_counts, stream);
  return cudaGetLastError();
}

} // namespace gpu_drc
