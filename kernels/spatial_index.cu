#include "../include/gpu_drc_types.h"
#include "../include/gpu_spatial.h"
#include <cooperative_groups.h>
#include <cstdio>

namespace cg = cooperative_groups;

namespace gpu_drc {

__device__ __forceinline__ void bbox_to_grid_cells(
  const BBox &bb, coord_t ox, coord_t oy, coord_t bw, coord_t bh,
  int32_t nx, int32_t ny, int32_t *min_ix, int32_t *min_iy,
  int32_t *max_ix, int32_t *max_iy)
{
  *min_ix = max(0, (int32_t)((bb.p1.x - ox) / bw));
  *min_iy = max(0, (int32_t)((bb.p1.y - oy) / bh));
  *max_ix = min(nx - 1, (int32_t)((bb.p2.x - ox - 1) / bw));
  *max_iy = min(ny - 1, (int32_t)((bb.p2.y - oy - 1) / bh));
}

__global__ void count_edges_per_bin_kernel(
  const Edge *edges, int64_t num_edges,
  int32_t *bin_counts, int32_t nx, int32_t ny,
  coord_t ox, coord_t oy, coord_t bw, coord_t bh)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_edges) return;

  Edge e = edges[tid];
  BBox bb = e.bbox();

  int32_t min_ix, min_iy, max_ix, max_iy;
  bbox_to_grid_cells(bb, ox, oy, bw, bh, nx, ny,
                      &min_ix, &min_iy, &max_ix, &max_iy);

  for (int32_t iy = min_iy; iy <= max_iy; ++iy) {
    for (int32_t ix = min_ix; ix <= max_ix; ++ix) {
      atomicAdd(&bin_counts[iy * nx + ix], 1);
    }
  }
}

__global__ void prefix_sum_bins_kernel(
  int32_t *bin_counts, int32_t *bin_starts,
  int32_t num_bins, int32_t *total_edges)
{
  extern __shared__ int32_t s_data[];

  int32_t tid = threadIdx.x;
  int32_t bid = blockIdx.x;
  int32_t block_size = blockDim.x;
  int32_t grid_size = gridDim.x;

  int32_t items_per_block = (num_bins + grid_size - 1) / grid_size;
  int32_t block_start = bid * items_per_block;
  int32_t block_end = min(block_start + items_per_block, num_bins);
  int32_t block_count = block_end - block_start;

  for (int32_t i = tid; i < block_count; i += block_size) {
    s_data[i] = bin_counts[block_start + i];
  }
  __syncthreads();

  for (int32_t stride = 1; stride < block_count; stride *= 2) {
    int32_t idx = (tid + 1) * 2 * stride - 1;
    if (idx < block_count) {
      s_data[idx] += s_data[idx - stride];
    }
    __syncthreads();
  }

  for (int32_t stride = block_count / 2; stride > 0; stride /= 2) {
    int32_t idx = (tid + 1) * 2 * stride - 1;
    if (idx + stride < block_count) {
      s_data[idx + stride] += s_data[idx];
    }
    __syncthreads();
  }

  __shared__ int32_t block_total;
  __shared__ int32_t block_prefix;

  if (tid == 0) {
    block_total = (block_count > 0) ? s_data[block_count - 1] : 0;
  }
  __syncthreads();

  if (bid == 0) {
    if (tid == 0) block_prefix = 0;
  } else {
    if (tid == 0) {
      int32_t sum = 0;
      for (int32_t b = 0; b < bid; ++b) {
        sum += total_edges[b];
      }
      block_prefix = sum;
    }
  }
  __syncthreads();

  for (int32_t i = tid; i < block_count; i += block_size) {
    bin_starts[block_start + i] = block_prefix + s_data[i] - bin_counts[block_start + i];
  }

  if (tid == 0) total_edges[bid] = block_total;
}

__global__ void scatter_edges_to_bins_kernel(
  const Edge *edges, int64_t num_edges,
  int32_t *bin_starts, int32_t *bin_offsets,
  int32_t *edge_indices, int32_t nx, int32_t ny,
  coord_t ox, coord_t oy, coord_t bw, coord_t bh)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_edges) return;

  Edge e = edges[tid];
  BBox bb = e.bbox();

  int32_t min_ix, min_iy, max_ix, max_iy;
  bbox_to_grid_cells(bb, ox, oy, bw, bh, nx, ny,
                      &min_ix, &min_iy, &max_ix, &max_iy);

  for (int32_t iy = min_iy; iy <= max_iy; ++iy) {
    for (int32_t ix = min_ix; ix <= max_ix; ++ix) {
      int32_t bin = iy * nx + ix;
      int32_t pos = atomicAdd(&bin_offsets[bin], 1);
      edge_indices[bin_starts[bin] + pos] = (int32_t)tid;
    }
  }
}

cudaError_t gpu_build_grid_bins(
  const Edge *edges, int64_t num_edges,
  GridBins *bins, cudaStream_t stream)
{
  cudaError_t err;

  int32_t nx = 256, ny = 256;
  coord_t bw = 10000, bh = 10000;
  coord_t ox = 0, oy = 0;
  int32_t num_bins = nx * ny;

  bins->nx = nx; bins->ny = ny;
  bins->ox = ox; bins->oy = oy;
  bins->bw = bw; bins->bh = bh;
  bins->num_bins = num_bins;

  err = cudaMallocAsync(&bins->bin_counts, num_bins * sizeof(int32_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMallocAsync(&bins->bin_starts, (num_bins + 1) * sizeof(int32_t), stream);
  if (err != cudaSuccess) return err;

  err = cudaMemsetAsync(bins->bin_counts, 0, num_bins * sizeof(int32_t), stream);
  if (err != cudaSuccess) return err;

  int block = 256;
  int grid = (int)((num_edges + block - 1) / block);

  count_edges_per_bin_kernel<<<grid, block, 0, stream>>>(
    edges, num_edges, bins->bin_counts, nx, ny, ox, oy, bw, bh);

  int ps_block = 512;
  int ps_grid = min(64, (num_bins + ps_block - 1) / ps_block);
  int shared_bytes = ps_block * sizeof(int32_t);

  int32_t *d_block_totals;
  err = cudaMallocAsync(&d_block_totals, ps_grid * sizeof(int32_t), stream);
  if (err != cudaSuccess) return err;

  prefix_sum_bins_kernel<<<ps_grid, ps_block, shared_bytes, stream>>>(
    bins->bin_counts, bins->bin_starts, num_bins, d_block_totals);

  err = cudaMallocAsync(&bins->edge_indices, num_edges * sizeof(int32_t), stream);
  if (err != cudaSuccess) return err;

  err = cudaMallocAsync(&bins->bin_counts, num_bins * sizeof(int32_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(bins->bin_counts, 0, num_bins * sizeof(int32_t), stream);
  if (err != cudaSuccess) return err;

  scatter_edges_to_bins_kernel<<<grid, block, 0, stream>>>(
    edges, num_edges, bins->bin_starts, bins->bin_counts,
    bins->edge_indices, nx, ny, ox, oy, bw, bh);

  cudaFreeAsync(d_block_totals, stream);

  return cudaGetLastError();
}

cudaError_t gpu_free_grid_bins(GridBins *bins)
{
  cudaFree(bins->bin_counts);
  cudaFree(bins->bin_starts);
  cudaFree(bins->edge_indices);
  return cudaSuccess;
}

__global__ void find_candidates_grid_kernel(
  const Edge *edges_a, int64_t num_a,
  const Edge *edges_b, int64_t num_b,
  coord_t halo, int32_t *cand_offsets,
  int32_t *candidates, int32_t max_cand)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_a) return;

  Edge ea = edges_a[tid];
  BBox bb_a = ea.bbox().enlarged(halo, halo);

  int32_t count = 0;
  for (int64_t j = 0; j < num_b && count < max_cand; ++j) {
    Edge eb = edges_b[j];
    BBox bb_b = eb.bbox();
    if (bb_a.touches(bb_b)) {
      candidates[tid * max_cand + count] = (int32_t)j;
      count++;
    }
  }
  cand_offsets[tid] = count;
}

cudaError_t gpu_find_candidates_grid(
  const Edge *edges_a, int64_t num_a,
  const Edge *edges_b, int64_t num_b,
  coord_t halo, CandidateList *clist,
  cudaStream_t stream)
{
  cudaError_t err;
  clist->max_candidates = 32;

  err = cudaMallocAsync(&clist->candidate_offsets,
    num_a * sizeof(int32_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMallocAsync(&clist->candidates,
    num_a * clist->max_candidates * sizeof(int32_t), stream);
  if (err != cudaSuccess) return err;

  int block = 256;
  int grid = (int)((num_a + block - 1) / block);

  find_candidates_grid_kernel<<<grid, block, 0, stream>>>(
    edges_a, num_a, edges_b, num_b, halo,
    clist->candidate_offsets, clist->candidates,
    (int32_t)clist->max_candidates);

  return cudaGetLastError();
}

} // namespace gpu_drc
