#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <cmath>
#include <cuda/std/type_traits>
#include <limits>

namespace gpu_drc {

using coord_t = int64_t;
struct area_t {
  uint64_t lo, hi;
  __host__ __device__ __forceinline__ area_t() : lo(0), hi(0) {} __host__ __device__ __forceinline__ area_t(uint64_t v) : lo(v), hi(0) {}
  __host__ __device__ __forceinline__ area_t(uint64_t l, uint64_t h) : lo(l), hi(h) {}
  __device__ __forceinline__ static area_t from_i128(__int128 v) {
    return {(uint64_t)v, (uint64_t)((__int128)v >> 64)};
  }
};

__host__ __device__ __forceinline__ coord_t coord_abs(coord_t v) {
  if (v == INT64_MIN) return INT64_MAX;
  return v < 0 ? -v : v;
}
__host__ __device__ __forceinline__ coord_t coord_min(coord_t a, coord_t b) {
  return a < b ? a : b;
}
__host__ __device__ __forceinline__ coord_t coord_max(coord_t a, coord_t b) {
  return a > b ? a : b;
}

struct Point {
  coord_t x, y;
  __device__ __forceinline__ Point operator+(Point o) const { return {x + o.x, y + o.y}; }
  __device__ __forceinline__ Point operator-(Point o) const { return {x - o.x, y - o.y}; }
  __device__ __forceinline__ bool operator==(Point o) const { return x == o.x && y == o.y; }
};

struct BBox {
  Point p1, p2;

  __device__ __forceinline__ bool empty() const { return p2.x <= p1.x || p2.y <= p1.y; }
  __device__ __forceinline__ coord_t width() const { return p2.x - p1.x; }
  __device__ __forceinline__ coord_t height() const { return p2.y - p1.y; }
  __device__ __forceinline__ bool touches(const BBox &o) const {
    return !(p2.x < o.p1.x || o.p2.x < p1.x || p2.y < o.p1.y || o.p2.y < p1.y);
  }
  __device__ __forceinline__ BBox enlarged(coord_t dx, coord_t dy) const {
    return { {p1.x - dx, p1.y - dy}, {p2.x + dx, p2.y + dy} };
  }
  __device__ __forceinline__ BBox intersected(const BBox &o) const {
    return { {coord_max(p1.x, o.p1.x), coord_max(p1.y, o.p1.y)},
             {coord_min(p2.x, o.p2.x), coord_min(p2.y, o.p2.y)} };
  }
};

struct Edge {
  Point p1, p2;
  int32_t polygon_id;
  int32_t flags;

  __device__ __forceinline__ coord_t dx() const { return p2.x - p1.x; }
  __device__ __forceinline__ coord_t dy() const { return p2.y - p1.y; }
  __device__ __forceinline__ Point center() const { return { (p1.x + p2.x) >> 1, (p1.y + p2.y) >> 1 }; }
  __device__ __forceinline__ BBox bbox() const {
    BBox b = { {coord_min(p1.x, p2.x), coord_min(p1.y, p2.y)},
               {coord_max(p1.x, p2.x), coord_max(p1.y, p2.y)} };
    return b;
  }
};

struct PolygonGlyph {
  int64_t edge_start;
  int32_t edge_count;
  int32_t layer_id;
  int32_t cell_id;
  int32_t flags;
};

enum EdgeFlags : int32_t {
  EF_NONE          = 0,
  EF_INSIDE_LEFT   = 1,
  EF_INSIDE_RIGHT  = 2,
  EF_HOLE          = 4,
};

enum class RelationType : int32_t {
  Width    = 1,
  Space    = 2,
  Overlap  = 3,
  Inside   = 4,
};

enum class MetricsType : int32_t {
  Euclidian  = 1,
  Square     = 2,
  Projection = 3,
};

enum class ZeroDistanceMode : int32_t {
  Never           = 0,
  WhenTouching    = 1,
  WhenCollinear   = 2,
  WhenOverlapping = 3,
  Always          = 4,
};

struct DRCCheckOptions {
  RelationType relation;
  coord_t distance;
  MetricsType metrics;
  double ignore_angle;
  coord_t min_projection;
  coord_t max_projection;
  ZeroDistanceMode zero_mode;
  bool whole_edges;
  int32_t different_polygons;
  int32_t different_layers;
  int32_t with_shielding;

  __device__ __forceinline__ double ignore_angle_cos() const {
    return cosf(ignore_angle * 3.14159265358979323846 / 180.0);
  }
};

struct TileConfig {
  coord_t tile_width;
  coord_t tile_height;
  coord_t border_width;
  coord_t border_height;
};

struct LayerStorage {
  Edge *edges;          // device pointer
  PolygonGlyph *glyphs; // device pointer
  BBox *glyph_bboxes;
  int64_t edge_capacity;
  int64_t glyph_capacity;
  int64_t num_edges;
  int64_t num_glyphs;
  int32_t layer_id;
  bool is_merged;
};

struct DRCOutput {
  Edge *edge_pairs;
  BBox *marker_bboxes;
  int64_t *violation_counts;
  int64_t max_violations;
  int64_t num_violations;
};


} // namespace gpu_drc
