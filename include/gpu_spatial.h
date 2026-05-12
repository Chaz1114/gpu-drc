#pragma once

#include "gpu_drc_types.h"
#include <cuda_runtime.h>

namespace gpu_drc {

struct GridBins {
  int32_t *bin_starts;   // prefix sum: start index for each bin
  int32_t *bin_counts;   // edge count per bin (after counting)
  int32_t *edge_indices; // sorted edge indices by bin
  int32_t nx, ny;
  coord_t ox, oy;
  coord_t bw, bh;
  int32_t num_bins;
};

cudaError_t gpu_build_grid_bins(
  const Edge *edges, int64_t num_edges,
  GridBins *bins, cudaStream_t stream);

cudaError_t gpu_free_grid_bins(GridBins *bins);

struct CandidateList {
  int32_t *candidate_offsets;
  int32_t *candidates;       // packed candidate indices
  int64_t max_candidates;
};

cudaError_t gpu_find_candidates_grid(
  const Edge *edges_a, int64_t num_a,
  const Edge *edges_b, int64_t num_b,
  coord_t halo, CandidateList *clist,
  cudaStream_t stream);

} // namespace gpu_drc
