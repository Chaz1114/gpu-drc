#pragma once

#include "gpu_drc_types.h"
#include <cuda_runtime.h>
#include <vector>
#include <string>

namespace gpu_drc {

enum class OpType {
  Input,
  Merge,
  BooleanAnd, BooleanOr, BooleanNot, BooleanXor,
  Sizing, SizingSquare,
  WidthCheck, SpaceCheck, NotchCheck, IsolatedCheck,
  EnclosingCheck, EnclosedCheck,
  OverlapCheck, SeparationCheck, InsideCheck,
  AreaCheck, HolesCheck, AngleCheck,
  ExactWidthCheck, ExactHeightCheck,
  Interacting, NotInteracting,
  GridCheck, SnapCheck,
  EdgeFilter, PolygonFilter,
  CornerCheck, RegionCheck,
  EdgeAngleFilter,
  Text,
  Unknown
};

struct OpNode {
  OpType type;
  int32_t id;
  int32_t input_a_id;
  int32_t input_b_id;
  DRCCheckOptions check_opts;
  coord_t param_coord;
  coord_t param_coord2;
  area_t param_area;
  double param_double;
  double param_double2;
  bool param_bool;
  int32_t layer_id;

  OpNode() : type(OpType::Unknown), id(-1), input_a_id(-1), input_b_id(-1),
             param_coord(0), param_coord2(0), param_area(0),
             param_double(0), param_double2(0), param_bool(false), layer_id(-1) {}
};

struct ExecutionGraph {
  std::vector<OpNode> nodes;
  std::vector<LayerStorage> layer_cache;

  int32_t add_node(OpType t, int32_t ia = -1, int32_t ib = -1);
};

struct GPUContext {
  int device_id;
  cudaStream_t stream;
  int32_t max_edges;
  int32_t max_violations;

  GPUContext();
  ~GPUContext();

  cudaError_t init(int device_id = 0,
                   int32_t max_edges_per_layer = 10000000,
                   int32_t max_violation_pairs = 1000000);
};

cudaError_t gpu_execute_graph(
  GPUContext &ctx, ExecutionGraph &graph,
  LayerStorage *input_layers, int32_t num_inputs,
  DRCOutput *outputs, int32_t num_outputs);

} // namespace gpu_drc
