#include "../include/gpu_drc_types.h"
#include "../include/gpu_portable_atomic.h"
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdio>

namespace gpu_drc {

__device__ __forceinline__ double edge_len_sq(Point a, Point b) {
  double dx = (double)(b.x - a.x);
  double dy = (double)(b.y - a.y);
  return dx * dx + dy * dy;
}

__device__ __forceinline__ Point project_point_on_edge(Point p, Edge e) {
  double ex = (double)(e.p2.x - e.p1.x);
  double ey = (double)(e.p2.y - e.p1.y);
  double elen_sq = ex * ex + ey * ey;
  if (elen_sq < 1e-12) return e.p1;
  double t = ((double)(p.x - e.p1.x) * ex + (double)(p.y - e.p1.y) * ey) / elen_sq;
  t = fmax(0.0, fmin(1.0, t));
  return {(coord_t)(e.p1.x + t * ex), (coord_t)(e.p1.y + t * ey)};
}

__device__ double e2e_min_dist_sq(Edge a, Edge b) {
  double d = edge_len_sq(a.p1, project_point_on_edge(a.p1, b));
  d = fmin(d, edge_len_sq(a.p2, project_point_on_edge(a.p2, b)));
  d = fmin(d, edge_len_sq(b.p1, project_point_on_edge(b.p1, a)));
  d = fmin(d, edge_len_sq(b.p2, project_point_on_edge(b.p2, a)));

  Point ca = a.center();
  Point pa = project_point_on_edge(ca, b);
  d = fmin(d, edge_len_sq(ca, pa));

  return d;
}

__device__ bool check_distance(Edge a, Edge b, coord_t d,
    MetricsType metric, ZeroDistanceMode zm) {

  if (metric == MetricsType::Square) {
    coord_t cx_a = (a.p1.x + a.p2.x) >> 1;
    coord_t cy_a = (a.p1.y + a.p2.y) >> 1;
    coord_t cx_b = (b.p1.x + b.p2.x) >> 1;
    coord_t cy_b = (b.p1.y + b.p2.y) >> 1;
    coord_t dx = coord_abs(cx_a - cx_b);
    coord_t dy = coord_abs(cy_a - cy_b);
    coord_t dist = coord_max(dx, dy);
    if (dist >= d && zm == ZeroDistanceMode::Never) return false;
    if (dist > d && zm == ZeroDistanceMode::WhenTouching) return false;
    return dist < d;
  }

  if (metric == MetricsType::Projection) {
    Point proj = project_point_on_edge(a.p1, b);
    double dx = (double)(a.p1.x - proj.x);
    double dy = (double)(a.p1.y - proj.y);
    double dist = sqrt(dx * dx + dy * dy);
    if (dist >= (double)d && zm == ZeroDistanceMode::Never) return false;
    return dist < (double)d;
  }

  double dist_sq = e2e_min_dist_sq(a, b);
  double d_sq = (double)d * (double)d;

  if (dist_sq >= d_sq) {
    if (zm == ZeroDistanceMode::Never) return false;
    if (zm == ZeroDistanceMode::WhenTouching && dist_sq > d_sq + 1.0) return false;
    return true;
  }
  return true;
}

__device__ bool angle_check_pass(Edge a, Edge b, double ignore_angle_cos) {
  if (ignore_angle_cos <= -1.0) return true;
  double ax = (double)(a.p2.x - a.p1.x);
  double ay = (double)(a.p2.y - a.p1.y);
  double bx = (double)(b.p2.x - b.p1.x);
  double by = (double)(b.p2.y - b.p1.y);
  double la = sqrt(ax * ax + ay * ay);
  double lb = sqrt(bx * bx + by * by);
  if (la < 1e-12 || lb < 1e-12) return true;
  double cos_a = (ax * bx + ay * by) / (la * lb);
  return fabs(cos_a) <= ignore_angle_cos;
}

__global__ void drc_check_gridded_kernel(
  const Edge *edges, int64_t num_edges,
  const int32_t *cand_offsets, const int32_t *candidates,
  int32_t max_cand,
  DRCCheckOptions opts,
  Edge *violation_edges, int64_t max_violations,
  int64_t *violation_counter)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_edges) return;

  Edge e_i = edges[tid];
  BBox bb = e_i.bbox().enlarged(opts.distance, opts.distance);

  int32_t count = cand_offsets[tid];
  double angle_cos = opts.ignore_angle_cos();

  for (int32_t c = 0; c < count && c < max_cand; ++c) {
    int32_t j = candidates[tid * max_cand + c];

    if (opts.different_polygons && edges[tid].polygon_id == edges[j].polygon_id)
      continue;

    if (opts.different_layers && edges[tid].polygon_id == edges[j].polygon_id)
      continue;

    BBox bb_j = edges[j].bbox();
    if (!bb.touches(bb_j)) continue;

    if (!angle_check_pass(e_i, edges[j], angle_cos)) continue;

    if (check_distance(e_i, edges[j], opts.distance, opts.metrics, opts.zero_mode)) {
      int64_t idx = gpu_atomic_add_i64(violation_counter, (int64_t)1);
      if (idx < max_violations) {
        violation_edges[2 * idx] = e_i;
        violation_edges[2 * idx + 1] = edges[j];
      }
    }
  }
}

__global__ void two_layer_drc_check_kernel(
  const Edge *edges_a, int64_t num_a,
  const Edge *edges_b, int64_t num_b,
  const int32_t *cand_offsets_a, const int32_t *candidates_a,
  const int32_t *cand_offsets_b, const int32_t *candidates_b,
  int32_t max_cand,
  DRCCheckOptions opts,
  Edge *violation_edges, int64_t max_violations,
  int64_t *violation_counter)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_a) return;

  Edge e_a = edges_a[tid];
  BBox bb_a = e_a.bbox().enlarged(opts.distance, opts.distance);
  double angle_cos = opts.ignore_angle_cos();

  int32_t count = cand_offsets_a[tid];
  for (int32_t c = 0; c < count && c < max_cand; ++c) {
    int32_t j = candidates_a[tid * max_cand + c];
    Edge e_b = edges_b[j];
    BBox bb_b = e_b.bbox();

    if (!bb_a.touches(bb_b)) continue;
    if (!angle_check_pass(e_a, e_b, angle_cos)) continue;

    if (check_distance(e_a, e_b, opts.distance, opts.metrics, opts.zero_mode)) {
      int64_t idx = gpu_atomic_add_i64(violation_counter, (int64_t)1);
      if (idx < max_violations) {
        violation_edges[2 * idx] = e_a;
        violation_edges[2 * idx + 1] = e_b;
      }
    }
  }
}

__global__ void area_check_kernel(
  const Edge *edges, int64_t num_edges,
  BBox *glyph_bboxes, int64_t num_glyphs,
  int64_t min_area_scaled,
  Edge *violation_edges, int64_t max_violations,
  int64_t *violation_counter)
{
  int64_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= num_glyphs) return;

  BBox bb = glyph_bboxes[gid];
  int64_t w = bb.width();
  int64_t h = bb.height();
  int64_t area = w * h;

  if (area > 0 && area < min_area_scaled) {
    int64_t idx = gpu_atomic_add_i64(violation_counter, (int64_t)1);
    if (idx < max_violations) {
      violation_edges[2 * idx].p1 = bb.p1;
      violation_edges[2 * idx].p2 = bb.p2;
      violation_edges[2 * idx + 1].p1 = bb.p1;
      violation_edges[2 * idx + 1].p2 = bb.p2;
    }
  }
}

__global__ void angle_check_kernel(
  const Edge *edges, int64_t num_edges,
  double min_angle_deg, double max_angle_deg, bool inverse,
  Edge *violation_edges, int64_t max_violations,
  int64_t *violation_counter)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_edges - 1) return;

  Edge e0 = edges[tid];
  Edge e1 = edges[tid + 1];

  if (e0.polygon_id != e1.polygon_id) return;

  double ax = (double)(e0.p2.x - e0.p1.x);
  double ay = (double)(e0.p2.y - e0.p1.y);
  double bx = (double)(e1.p2.x - e1.p1.x);
  double by = (double)(e1.p2.y - e1.p1.y);

  double la = sqrt(ax * ax + ay * ay);
  double lb = sqrt(bx * bx + by * by);
  if (la < 1e-12 || lb < 1e-12) return;

  double cross = ax * by - ay * bx;
  double dot   = ax * bx + ay * by;
  double angle = atan2(fabs(cross), dot) * 180.0 / 3.14159265358979323846;

  bool violates = (angle >= min_angle_deg && angle <= max_angle_deg);
  if (inverse) violates = !violates;

  if (violates) {
    int64_t idx = gpu_atomic_add_i64(violation_counter, (int64_t)1);
    if (idx < max_violations) {
      violation_edges[2 * idx] = e0;
      violation_edges[2 * idx + 1] = e1;
    }
  }
}

__global__ void interaction_check_kernel(
  const BBox *bboxes_a, int64_t num_a,
  const BBox *bboxes_b, int64_t num_b,
  Edge *result, int64_t max_results,
  int64_t *result_counter, bool inverse)
{
  int64_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= num_a) return;

  BBox bb_a = bboxes_a[gid];
  bool found = false;

  for (int64_t j = 0; j < num_b; ++j) {
    if (bb_a.touches(bboxes_b[j])) { found = true; break; }
  }

  if ((!inverse && found) || (inverse && !found)) {
    int64_t idx = gpu_atomic_add_i64(result_counter, (int64_t)1);
    if (idx < max_results) {
      result[2 * idx].p1 = bb_a.p1;
      result[2 * idx].p2 = bb_a.p2;
      result[2 * idx].polygon_id = (int32_t)gid;
    }
  }
}

__global__ void dedup_violations_kernel(
  Edge *edges, int64_t num_violations,
  int64_t *output_count)
{
  int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_violations) return;

  Edge e0 = edges[2 * tid];
  Edge e1 = edges[2 * tid + 1];

  for (int64_t j = 0; j < tid; ++j) {
    Edge c0 = edges[2 * j];
    Edge c1 = edges[2 * j + 1];

    if ((e0.p1.x == c0.p1.x && e0.p1.y == c0.p1.y &&
         e0.p2.x == c0.p2.x && e0.p2.y == c0.p2.y &&
         e1.p1.x == c1.p1.x && e1.p1.y == c1.p1.y &&
         e1.p2.x == c1.p2.x && e1.p2.y == c1.p2.y) ||
        (e0.p1.x == c1.p1.x && e0.p1.y == c1.p1.y &&
         e0.p2.x == c1.p2.x && e0.p2.y == c1.p2.y &&
         e1.p1.x == c0.p1.x && e1.p1.y == c0.p1.y &&
         e1.p2.x == c0.p2.x && e1.p2.y == c0.p2.y))
      return;
  }

  gpu_atomic_add_i64(output_count, (int64_t)1);
}

} // namespace gpu_drc
