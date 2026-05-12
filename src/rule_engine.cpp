#include "../include/gpu_rule_engine.h"
#include "../include/gpu_boolean.h"
#include "../include/gpu_sizing.h"
#include "../include/gpu_drc_checks.h"
#include "../include/gpu_spatial.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define MAX_OUTPUTS 64
#define MAX_CACHE 128

namespace gpu_drc {

GPUContext::GPUContext()
  : device_id(0), stream(nullptr), max_edges(0), max_violations(0)
{
}

GPUContext::~GPUContext()
{
  if (stream) {
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
  }
}

cudaError_t GPUContext::init(int dev_id, int32_t max_edges_per_layer, int32_t max_violation_pairs)
{
  device_id = dev_id;
  max_edges = max_edges_per_layer;
  max_violations = max_violation_pairs;

  cudaError_t err = cudaSetDevice(device_id);
  if (err != cudaSuccess) return err;

  err = cudaStreamCreate(&stream);
  if (err != cudaSuccess) return err;

  cudaDeviceProp props;
  cudaGetDeviceProperties(&props, device_id);
  fprintf(stderr, "[GPU DRC] Device: %s, SM %d.%d, %zu MB VRAM\n",
          props.name, props.major, props.minor,
          props.totalGlobalMem / (1024 * 1024));

  return cudaSuccess;
}

int32_t ExecutionGraph::add_node(OpType t, int32_t ia, int32_t ib)
{
  OpNode node;
  node.type = t;
  node.id = (int32_t)nodes.size();
  node.input_a_id = ia;
  node.input_b_id = ib;
  nodes.push_back(node);
  return node.id;
}

static bool resolve_layer_ptr(const OpNode &node, int input_slot,
                               LayerStorage *input_layers, int32_t num_inputs,
                               LayerStorage *intermediates, int32_t num_intermediates,
                               LayerStorage **out)
{
  int32_t raw_id = (input_slot == 0) ? node.input_a_id : node.input_b_id;
  if (raw_id < 0) { *out = nullptr; return true; }

  if (raw_id < 1000) {
    if (raw_id < num_inputs) { *out = &input_layers[raw_id]; return true; }
    fprintf(stderr, "[GPU DRC] Input layer %d out of range (have %d)\n", raw_id, num_inputs);
    return false;
  }

  int32_t cache_idx = raw_id - 1000;
  if (cache_idx < num_intermediates) { *out = &intermediates[cache_idx]; return true; }
  fprintf(stderr, "[GPU DRC] Cache layer %d out of range (have %d)\n", cache_idx, num_intermediates);
  return false;
}

cudaError_t gpu_execute_graph(
  GPUContext &ctx, ExecutionGraph &graph,
  LayerStorage *input_layers, int32_t num_inputs,
  DRCOutput *outputs, int32_t num_outputs)
{
  cudaError_t err = cudaSuccess;
  if (graph.nodes.empty()) return err;

  LayerStorage intermediates[MAX_CACHE];
  int32_t num_intermediates = 0;
  int32_t output_index = 0;

  for (int32_t i = 0; i < (int32_t)graph.nodes.size(); ++i) {
    OpNode &node = graph.nodes[i];
    LayerStorage *in_a = nullptr, *in_b = nullptr;

    if (!resolve_layer_ptr(node, 0, input_layers, num_inputs,
                           intermediates, num_intermediates, &in_a))
      return cudaErrorInvalidValue;

    if (!resolve_layer_ptr(node, 1, input_layers, num_inputs,
                           intermediates, num_intermediates, &in_b))
      return cudaErrorInvalidValue;

    LayerStorage *result_slot = nullptr;
    DRCOutput *output_slot = nullptr;

    switch (node.type) {
      case OpType::Input:
        continue;

      case OpType::Merge:
        if (num_intermediates >= MAX_CACHE) return cudaErrorInvalidValue;
        result_slot = &intermediates[num_intermediates++];
        err = gpu_merge(in_a, result_slot, ctx.stream);
        break;

      case OpType::BooleanAnd:
        if (num_intermediates >= MAX_CACHE) return cudaErrorInvalidValue;
        result_slot = &intermediates[num_intermediates++];
        err = gpu_boolean_and(in_a, in_b, result_slot, ctx.stream);
        break;

      case OpType::BooleanOr:
        if (num_intermediates >= MAX_CACHE) return cudaErrorInvalidValue;
        result_slot = &intermediates[num_intermediates++];
        err = gpu_boolean_or(in_a, in_b, result_slot, ctx.stream);
        break;

      case OpType::BooleanNot:
        if (num_intermediates >= MAX_CACHE) return cudaErrorInvalidValue;
        result_slot = &intermediates[num_intermediates++];
        err = gpu_boolean_not(in_a, in_b, result_slot, ctx.stream);
        break;

      case OpType::BooleanXor:
        if (num_intermediates >= MAX_CACHE) return cudaErrorInvalidValue;
        result_slot = &intermediates[num_intermediates++];
        err = gpu_boolean_xor(in_a, in_b, result_slot, ctx.stream);
        break;

      case OpType::Sizing:
        if (num_intermediates >= MAX_CACHE) return cudaErrorInvalidValue;
        result_slot = &intermediates[num_intermediates++];
        err = gpu_sizing(in_a, node.param_coord, node.param_coord2,
                          false, result_slot, ctx.stream);
        break;

      case OpType::WidthCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_width_check(in_a, node.check_opts.distance,
                                   node.check_opts, output_slot, ctx.stream);
        break;

      case OpType::SpaceCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_space_check(in_a, node.check_opts.distance,
                                   node.check_opts, output_slot, ctx.stream);
        break;

      case OpType::NotchCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_notch_check(in_a, node.check_opts.distance,
                                   node.check_opts, output_slot, ctx.stream);
        break;

      case OpType::IsolatedCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_isolated_check(in_a, node.check_opts.distance,
                                      node.check_opts, output_slot, ctx.stream);
        break;

      case OpType::EnclosingCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_enclosing_check(in_a, in_b, node.check_opts.distance,
                                       node.check_opts, output_slot, ctx.stream);
        break;

      case OpType::EnclosedCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_enclosed_check(in_a, in_b, node.check_opts.distance,
                                      node.check_opts, output_slot, ctx.stream);
        break;

      case OpType::OverlapCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_overlap_check(in_a, in_b, node.check_opts.distance,
                                     node.check_opts, output_slot, ctx.stream);
        break;

      case OpType::SeparationCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_separation_check(in_a, in_b, node.check_opts.distance,
                                        node.check_opts, output_slot, ctx.stream);
        break;

      case OpType::InsideCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_inside_check(in_a, in_b, node.check_opts.distance,
                                    node.check_opts, output_slot, ctx.stream);
        break;

      case OpType::AreaCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_area_check(in_a, node.param_area,
                                  output_slot, ctx.stream);
        break;

      case OpType::HolesCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_holes_check(in_a, node.param_area,
                                   output_slot, ctx.stream);
        break;

      case OpType::AngleCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_angle_check(in_a, node.param_double, node.param_double2,
                                   node.param_bool, output_slot, ctx.stream);
        break;

      case OpType::ExactWidthCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_exact_width_check(in_a, node.param_coord,
                                         node.check_opts, output_slot, ctx.stream);
        break;

      case OpType::ExactHeightCheck:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_exact_height_check(in_a, node.param_coord,
                                          node.check_opts, output_slot, ctx.stream);
        break;

      case OpType::Interacting:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_interacting(in_a, in_b, false, output_slot, ctx.stream);
        break;

      case OpType::NotInteracting:
        if (output_index >= num_outputs) return cudaErrorInvalidValue;
        output_slot = &outputs[output_index++];
        err = gpu_drc_interacting(in_a, in_b, true, output_slot, ctx.stream);
        break;

      default:
        fprintf(stderr, "[GPU DRC] Unknown op type %d\n", (int)node.type);
        return cudaErrorInvalidValue;
    }

    if (err != cudaSuccess) {
      fprintf(stderr, "[GPU DRC] Error executing node %d (%d): %s\n",
              node.id, (int)node.type, cudaGetErrorString(err));
      return err;
    }
  }

  err = cudaStreamSynchronize(ctx.stream);
  return err;
}

} // namespace gpu_drc
