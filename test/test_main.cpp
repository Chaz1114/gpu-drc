#include <gpu_drc.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <unordered_map>
#include <string>

using namespace gpu_drc;

static int32_t gds_layer(int gds_num, int gds_dt = 0) {
  return (gds_num << 16) | gds_dt;
}

struct RuleSpec {
  std::string name;
  enum { WIDTH, SPACE } type;
  int32_t layer;
  coord_t distance;
  MetricsType metrics;
};

static void add_metal_checks(GPUDREngine &engine, int32_t layer_input_id, const char *name,
                              std::vector<int32_t> &output_ids) {
  DRCCheckOptions opts;
  opts.relation = RelationType::Width;
  opts.metrics = MetricsType::Euclidian;
  opts.whole_edges = false;
  opts.zero_mode = ZeroDistanceMode::WhenTouching;
  opts.different_polygons = 0;

  int32_t id;
  engine.add_rule_width_check(layer_input_id, 18000, opts, &id);
  output_ids.push_back(id);
  fprintf(stderr, "[RULE] %s width >= 18nm\n", name);

  opts.relation = RelationType::Space;
  opts.different_polygons = 1;
  engine.add_rule_space_check(layer_input_id, 18000, opts, &id);
  output_ids.push_back(id);
  fprintf(stderr, "[RULE] %s space >= 18nm\n", name);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "Usage: %s <polygon_dump.bin> [output.lyrdb]\n", argv[0]);
    return 1;
  }

  const char *input_file = argv[1];
  const char *output_file = (argc >= 3) ? argv[2] : "gpu_drc_results.lyrdb";

  GPUDREngine engine;

  cudaError_t err = engine.init(0, 1000, 96, 200000000, 50000000);
  if (err != cudaSuccess) {
    fprintf(stderr, "GPU init failed: %s\n", cudaGetErrorString(err));
    return 1;
  }

  fprintf(stderr, "=== GPU DRC: Loading %s ===\n", input_file);

  err = engine.load_gds(input_file);
  if (err != cudaSuccess) {
    fprintf(stderr, "Load failed: %s\n", cudaGetErrorString(err));
    return 1;
  }

  std::unordered_map<int32_t, int32_t> layer_input_ids;
  for (int32_t i = 0; i < engine.layout.num_layers; ++i) {
    layer_input_ids[engine.layout.layer_ids[i]] = i;
  }

  // Add DRC rules on all metal layers (M1-M9) and vias (V0-V9)
  std::vector<int32_t> output_ids;

  int metal_layers[] = {19, 20, 30, 40, 50, 60, 70, 80, 90};
  const char *metal_names[] = {"M1","M2","M3","M4","M5","M6","M7","M8","M9"};

  for (int i = 0; i < 9; i++) {
    int32_t packed_layer = gds_layer(metal_layers[i]);
    auto it = layer_input_ids.find(packed_layer);
    if (it == layer_input_ids.end()) {
      fprintf(stderr, "[RULE] %s skipped (layer %d/0 not present in dump)\n",
              metal_names[i], metal_layers[i]);
      continue;
    }
    add_metal_checks(engine, it->second, metal_names[i], output_ids);
  }

  fprintf(stderr, "[INFO] %d DRC checks configured\n", (int)output_ids.size());

  err = engine.execute();
  if (err != cudaSuccess) {
    fprintf(stderr, "Execution failed: %s\n", cudaGetErrorString(err));
    return 1;
  }

  engine.write_lyrdb(output_file);

  fprintf(stderr, "=== GPU DRC complete: %s ===\n", output_file);
  return 0;
}
