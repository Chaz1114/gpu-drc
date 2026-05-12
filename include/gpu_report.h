#pragma once

#include "gpu_drc_types.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <string>

namespace gpu_drc {

struct LYRDBOutput {
  struct Violation {
    int32_t category_id;
    const char *category_name;
    const char *description;
    const char *cell_name;
    int64_t cell_id;
    int32_t layer_a_id, layer_b_id;
    gpu_drc::BBox bbox;
    gpu_drc::Edge edge_pair[2];
    int64_t timestamp;
  };

  std::string filepath;
  bool compress;

  cudaError_t write_report(
    const DRCOutput *violations,
    int32_t num_checks,
    const Violation *violation_meta,
    int32_t num_metas,
    cudaStream_t stream);
};

cudaError_t gpu_deduplicate_violations(
  DRCOutput *violations, cudaStream_t stream);

} // namespace gpu_drc
