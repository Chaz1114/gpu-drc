#pragma once

#include "gpu_drc_types.h"
#include "gpu_layout.h"
#include "gpu_spatial.h"
#include "gpu_boolean.h"
#include "gpu_sizing.h"
#include "gpu_drc_checks.h"
#include "gpu_rule_engine.h"
#include "gpu_report.h"

namespace gpu_drc {

struct GPUDREngine {
  GPUContext ctx;
  ExecutionGraph graph;
  GPULayout layout;

  cudaError_t init(int device_id = 0,
                   coord_t dbu = 1000,
                   int32_t max_layers = 64,
                   int64_t max_edges = 50000000,
                   int64_t max_glyphs = 10000000);

  cudaError_t load_gds(const char *filename);

  cudaError_t add_layer(int32_t layer_id);

  cudaError_t add_rule_merge(int32_t source_id, int32_t *result_id);
  cudaError_t add_rule_boolean_and(int32_t a_id, int32_t b_id, int32_t *result_id);
  cudaError_t add_rule_boolean_or(int32_t a_id, int32_t b_id, int32_t *result_id);
  cudaError_t add_rule_boolean_not(int32_t a_id, int32_t b_id, int32_t *result_id);
  cudaError_t add_rule_sizing(int32_t source_id, coord_t d, int32_t *result_id);
  cudaError_t add_rule_sizing_xy(int32_t source_id, coord_t dx, coord_t dy, int32_t *result_id);

  cudaError_t add_rule_width_check(int32_t layer_id, coord_t d,
                                    const DRCCheckOptions &opts, int32_t *output_id);
  cudaError_t add_rule_space_check(int32_t layer_id, coord_t d,
                                    const DRCCheckOptions &opts, int32_t *output_id);
  cudaError_t add_rule_enclosing_check(int32_t a_id, int32_t b_id, coord_t d,
                                        const DRCCheckOptions &opts, int32_t *output_id);

  cudaError_t execute();

  int64_t get_violation_count(int32_t output_id) const;
  cudaError_t get_violations(int32_t output_id, Edge *buffer, int64_t max_pairs);

  cudaError_t write_lyrdb(const char *filename);
};

} // namespace gpu_drc
