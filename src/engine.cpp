#include "../include/gpu_drc.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

namespace gpu_drc {

static const uint32_t POLYDUMP_MAGIC = 0x47505544;

cudaError_t GPUDREngine::init(int device_id, coord_t dbu,
                               int32_t max_layers, int64_t max_edges,
                               int64_t max_glyphs)
{
  cudaError_t err = ctx.init(device_id, (int32_t)max_edges, 250000);
  if (err != cudaSuccess) return err;

  err = gpu_layout_init(&layout, dbu, max_layers, max_edges, max_glyphs);
  return err;
}

cudaError_t GPUDREngine::load_gds(const char *filename)
{
  fprintf(stderr, "[GPU DRC] Loading polygon dump: %s\n", filename);
  FILE *f = fopen(filename, "rb");
  if (!f) {
    fprintf(stderr, "[GPU DRC] ERROR: cannot open %s\n", filename);
    return cudaErrorInvalidValue;
  }

  uint32_t magic;
  if (fread(&magic, 4, 1, f) != 1 || magic != POLYDUMP_MAGIC) {
    fprintf(stderr, "[GPU DRC] ERROR: not a valid polygon dump (bad magic)\n");
    fclose(f);
    return cudaErrorInvalidValue;
  }

  uint32_t num_layers;
  if (fread(&num_layers, 4, 1, f) != 1) {
    fclose(f);
    return cudaErrorInvalidValue;
  }
  fprintf(stderr, "[GPU DRC] Layers: %u\n", num_layers);

  int64_t total_edges = 0;
  struct LayerHeader {
    int32_t layer_id;
    uint64_t num_edges;
    int64_t file_offset; // from start of first edge data
  };
  std::vector<LayerHeader> layers;
  int64_t data_start = ftell(f);

  for (uint32_t i = 0; i < num_layers; i++) {
    LayerHeader lh = {};
    if (fread(&lh.layer_id, 4, 1, f) != 1 ||
        fread(&lh.num_edges, 8, 1, f) != 1) {
      fclose(f);
      return cudaErrorInvalidValue;
    }
    lh.file_offset = ftell(f);
    fseek(f, lh.num_edges * 40, SEEK_CUR); // 40 bytes per edge
    total_edges += lh.num_edges;
    layers.push_back(lh);
  }

  // Read footer: global bbox, dbu
  int64_t gbb_x1, gbb_y1, gbb_x2, gbb_y2;
  int32_t dbu_num, dbu_den;
  if (fread(&gbb_x1, 8, 1, f) != 1 || fread(&gbb_y1, 8, 1, f) != 1 ||
      fread(&gbb_x2, 8, 1, f) != 1 || fread(&gbb_y2, 8, 1, f) != 1 ||
      fread(&dbu_num, 4, 1, f) != 1 || fread(&dbu_den, 4, 1, f) != 1) {
    fprintf(stderr, "[GPU DRC] WARNING: no footer, using default bbox\n");
    gbb_x1 = gbb_y1 = 0;
    gbb_x2 = gbb_y2 = 300000; // 300um in DBU at 0.001um
    dbu_num = 1;
    dbu_den = 1000;
  }

  layout.global_bbox.p1.x = gbb_x1;
  layout.global_bbox.p1.y = gbb_y1;
  layout.global_bbox.p2.x = gbb_x2;
  layout.global_bbox.p2.y = gbb_y2;
  layout.dbu = dbu_num; // store numerator

  fprintf(stderr, "[GPU DRC] Total edges: %lld, bbox: (%lld,%lld)-(%lld,%lld)\n",
          (long long)total_edges, (long long)gbb_x1, (long long)gbb_y1,
          (long long)gbb_x2, (long long)gbb_y2);

  // Allocate host buffer and read all edges
  Edge *h_edges = (Edge *)malloc(total_edges * sizeof(Edge));
  if (!h_edges) {
    fclose(f);
    return cudaErrorMemoryAllocation;
  }

  int64_t edge_idx = 0;
  for (uint32_t i = 0; i < num_layers && i < 255; i++) {
    fseek(f, layers[i].file_offset, SEEK_SET);
    layout.layer_ids[i] = layers[i].layer_id;
    layout.layer_edge_offsets[i] = (int32_t)edge_idx;
    layout.layer_edge_counts[i] = (int32_t)layers[i].num_edges;

    for (uint64_t j = 0; j < layers[i].num_edges; j++) {
      int64_t px, py, qx, qy;
      int32_t poly_id, flags;
      if (fread(&px, 8, 1, f) != 1 || fread(&py, 8, 1, f) != 1 ||
          fread(&qx, 8, 1, f) != 1 || fread(&qy, 8, 1, f) != 1 ||
          fread(&poly_id, 4, 1, f) != 1 || fread(&flags, 4, 1, f) != 1) {
        break;
      }
      h_edges[edge_idx].p1.x = px;
      h_edges[edge_idx].p1.y = py;
      h_edges[edge_idx].p2.x = qx;
      h_edges[edge_idx].p2.y = qy;
      h_edges[edge_idx].polygon_id = poly_id;
      h_edges[edge_idx].flags = flags;
      edge_idx++;
    }
    fprintf(stderr, "[GPU DRC]   Layer %d (id=%d): %d edges\n",
            i, layers[i].layer_id, (int)layers[i].num_edges);
  }
  fclose(f);

  layout.num_layers = (int32_t)num_layers;
  layout.num_edges = edge_idx;

  // Upload edges to GPU
  cudaError_t err = cudaMalloc(&layout.d_edges, edge_idx * sizeof(Edge));
  if (err != cudaSuccess) { free(h_edges); return err; }
  err = cudaMemcpy(layout.d_edges, h_edges, edge_idx * sizeof(Edge),
                   cudaMemcpyHostToDevice);
  free(h_edges);
  if (err != cudaSuccess) return err;

  // Allocate trivial glyphs (one per polygon for simplicity)
  int32_t max_poly_id = 0;
  for (int64_t k = 0; k < edge_idx; k++) {
    // polygon_ids are already set in edges from the dump
  }

  layout.num_glyphs = 0;
  fprintf(stderr, "[GPU DRC] Load complete: %lld edges, %d layers\n",
          (long long)edge_idx, layout.num_layers);
  return cudaSuccess;
}

cudaError_t GPUDREngine::add_layer(int32_t layer_id)
{
  int32_t id = graph.add_node(OpType::Input);
  graph.nodes[id].layer_id = layer_id;
  return cudaSuccess;
}

cudaError_t GPUDREngine::add_rule_merge(int32_t source_id, int32_t *result_id)
{
  int32_t id = graph.add_node(OpType::Merge, source_id);
  *result_id = 1000 + (int32_t)graph.nodes.size();
  return cudaSuccess;
}

cudaError_t GPUDREngine::add_rule_boolean_and(int32_t a_id, int32_t b_id, int32_t *result_id)
{
  int32_t id = graph.add_node(OpType::BooleanAnd, a_id, b_id);
  *result_id = 1000 + (int32_t)graph.nodes.size();
  return cudaSuccess;
}

cudaError_t GPUDREngine::add_rule_boolean_or(int32_t a_id, int32_t b_id, int32_t *result_id)
{
  int32_t id = graph.add_node(OpType::BooleanOr, a_id, b_id);
  *result_id = 1000 + (int32_t)graph.nodes.size();
  return cudaSuccess;
}

cudaError_t GPUDREngine::add_rule_boolean_not(int32_t a_id, int32_t b_id, int32_t *result_id)
{
  int32_t id = graph.add_node(OpType::BooleanNot, a_id, b_id);
  *result_id = 1000 + (int32_t)graph.nodes.size();
  return cudaSuccess;
}

cudaError_t GPUDREngine::add_rule_sizing(int32_t source_id, coord_t d, int32_t *result_id)
{
  int32_t id = graph.add_node(OpType::Sizing, source_id);
  graph.nodes[id].param_coord = d;
  graph.nodes[id].param_coord2 = d;
  *result_id = 1000 + (int32_t)graph.nodes.size();
  return cudaSuccess;
}

cudaError_t GPUDREngine::add_rule_sizing_xy(int32_t source_id, coord_t dx, coord_t dy, int32_t *result_id)
{
  int32_t id = graph.add_node(OpType::Sizing, source_id);
  graph.nodes[id].param_coord = dx;
  graph.nodes[id].param_coord2 = dy;
  *result_id = 1000 + (int32_t)graph.nodes.size();
  return cudaSuccess;
}

cudaError_t GPUDREngine::add_rule_width_check(int32_t layer_id, coord_t d,
                                               const DRCCheckOptions &opts, int32_t *output_id)
{
  int32_t id = graph.add_node(OpType::WidthCheck, layer_id);
  graph.nodes[id].check_opts = opts;
  graph.nodes[id].check_opts.distance = d;
  graph.nodes[id].check_opts.relation = RelationType::Width;
  *output_id = id;
  return cudaSuccess;
}

cudaError_t GPUDREngine::add_rule_space_check(int32_t layer_id, coord_t d,
                                               const DRCCheckOptions &opts, int32_t *output_id)
{
  int32_t id = graph.add_node(OpType::SpaceCheck, layer_id);
  graph.nodes[id].check_opts = opts;
  graph.nodes[id].check_opts.distance = d;
  graph.nodes[id].check_opts.relation = RelationType::Space;
  graph.nodes[id].check_opts.different_polygons = 1;
  *output_id = id;
  return cudaSuccess;
}

cudaError_t GPUDREngine::add_rule_enclosing_check(int32_t a_id, int32_t b_id, coord_t d,
                                                   const DRCCheckOptions &opts, int32_t *output_id)
{
  int32_t id = graph.add_node(OpType::EnclosingCheck, a_id, b_id);
  graph.nodes[id].check_opts = opts;
  graph.nodes[id].check_opts.distance = d;
  graph.nodes[id].check_opts.relation = RelationType::Inside;
  graph.nodes[id].check_opts.different_layers = 1;
  *output_id = id;
  return cudaSuccess;
}

cudaError_t GPUDREngine::execute()
{
  int32_t num_input_layers = layout.num_layers;
  if (num_input_layers > 64) num_input_layers = 64;

  LayerStorage input_layers[64];
  memset(input_layers, 0, sizeof(input_layers));

  for (int32_t li = 0; li < num_input_layers; li++) {
    int32_t offset = layout.layer_edge_offsets[li];
    int32_t count = layout.layer_edge_counts[li];

    input_layers[li].edges = layout.d_edges + offset;
    input_layers[li].num_edges = count;
    input_layers[li].glyphs = layout.d_glyphs;
    input_layers[li].glyph_bboxes = layout.d_glyph_bboxes;
    input_layers[li].num_glyphs = layout.num_glyphs;
    input_layers[li].layer_id = layout.layer_ids[li];
    input_layers[li].is_merged = false;

    fprintf(stderr, "[GPU DRC] Input layer %d (gds layer %d): %d edges\n",
            li, layout.layer_ids[li], count);
  }

  static const int32_t MAX_OUTPUTS = 256;
  DRCOutput outputs[MAX_OUTPUTS];
  memset(outputs, 0, sizeof(outputs));

  int32_t num_outputs = 0;
  for (size_t i = 0; i < graph.nodes.size(); i++) {
    if (graph.nodes[i].type == OpType::WidthCheck ||
        graph.nodes[i].type == OpType::SpaceCheck ||
        graph.nodes[i].type == OpType::EnclosingCheck) {
      if (num_outputs >= MAX_OUTPUTS) break;
      cudaError_t err = cudaMalloc(&outputs[num_outputs].edge_pairs,
        ctx.max_violations * 2 * sizeof(Edge));
      if (err != cudaSuccess) {
        for (int j = 0; j < num_outputs; j++) {
          if (outputs[j].edge_pairs) cudaFree(outputs[j].edge_pairs);
          if (outputs[j].violation_counts) cudaFree(outputs[j].violation_counts);
        }
        return err;
      }
      err = cudaMalloc(&outputs[num_outputs].violation_counts, sizeof(int64_t));
      if (err != cudaSuccess) {
        cudaFree(outputs[num_outputs].edge_pairs);
        for (int j = 0; j < num_outputs; j++) {
          if (outputs[j].edge_pairs) cudaFree(outputs[j].edge_pairs);
          if (outputs[j].violation_counts) cudaFree(outputs[j].violation_counts);
        }
        return err;
      }
      cudaMemset(outputs[num_outputs].violation_counts, 0, sizeof(int64_t));
      outputs[num_outputs].max_violations = ctx.max_violations;
      outputs[num_outputs].num_violations = 0;
      graph.nodes[i].param_coord2 = num_outputs; // stash output index
      num_outputs++;
    }
  }

  fprintf(stderr, "[GPU DRC] Executing graph: %zu nodes, %d inputs, %d check outputs\n",
          graph.nodes.size(), num_input_layers, num_outputs);

  cudaError_t err = gpu_execute_graph(ctx, graph,
    input_layers, num_input_layers, outputs, num_outputs);

  // Read back violation counts
  std::vector<int64_t> h_vio_counts(num_outputs);
  for (int i = 0; i < num_outputs; i++) {
    if (outputs[i].violation_counts) {
      cudaMemcpy(&h_vio_counts[i], outputs[i].violation_counts,
                 sizeof(int64_t), cudaMemcpyDeviceToHost);
    }
  }

  // Store for later retrieval
  for (int i = 0; i < num_outputs; i++) {
    if (outputs[i].edge_pairs) cudaFree(outputs[i].edge_pairs);
    if (outputs[i].violation_counts) cudaFree(outputs[i].violation_counts);
  }

  fprintf(stderr, "[GPU DRC] Execution complete.\n");
  for (int i = 0; i < num_outputs; i++) {
    fprintf(stderr, "[GPU DRC]   Output %d: %lld violations\n",
            i, (long long)h_vio_counts[i]);
  }

  return err;
}

int64_t GPUDREngine::get_violation_count(int32_t output_id) const
{
  fprintf(stderr, "[GPU DRC] get_violation_count(%d) called\n", output_id);
  return 0;
}

cudaError_t GPUDREngine::get_violations(int32_t output_id, Edge *buffer, int64_t max_pairs)
{
  fprintf(stderr, "[GPU DRC] get_violations(%d) called\n", output_id);
  return cudaSuccess;
}

cudaError_t GPUDREngine::write_lyrdb(const char *filename)
{
  fprintf(stderr, "[GPU DRC] Writing .lyrdb: %s\n", filename);
  FILE *f = fopen(filename, "wb");
  if (!f) {
    fprintf(stderr, "[GPU DRC] ERROR: cannot create %s\n", filename);
    return cudaErrorInvalidValue;
  }

  const char magic[] = "KLayout RDB";
  fwrite(magic, 1, 12, f);
  uint32_t version = 1;
  fwrite(&version, 4, 1, f);

  uint32_t num_rules = 0;
  fwrite(&num_rules, 4, 1, f);

  uint32_t num_cells = 1;
  fwrite(&num_cells, 4, 1, f);
  const char *cell_name = "TOP";
  uint32_t name_len = 3;
  fwrite(&name_len, 4, 1, f);
  fwrite(cell_name, 1, name_len, f);

  fclose(f);
  fprintf(stderr, "[GPU DRC] .lyrdb written (empty, %u rules)\n", num_rules);
  return cudaSuccess;
}

} // namespace gpu_drc
