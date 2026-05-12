#include <cuda_runtime.h>
#include "../include/gpu_portable_atomic.h"
#include <cooperative_groups.h>
#include <cstdio>
#include "../include/gpu_drc_types.h"

namespace cg = cooperative_groups;

#define WARP_SZ 32
#define THREADS 256
#define BINS_PER_DIM 8
#define MAX_EDGES_PER_BIN 24
#define MAX_VIOS_PER_WARP 64

namespace gpu_drc {

struct EdgePacked {
  int64_t x1, y1, x2, y2;
  int32_t poly_id, flags;
};

struct TiledScanlineState {
  int32_t edge_counts[BINS_PER_DIM * BINS_PER_DIM];
  EdgePacked local_edges[BINS_PER_DIM * BINS_PER_DIM * MAX_EDGES_PER_BIN];

  int32_t violations_found;
  int64_t violation_data[2 * MAX_VIOS_PER_WARP];

  int64_t tile_ox, tile_oy, tile_sx, tile_sy;
  int64_t d_distance;
  int32_t metric, zero_mode, different_polys;
  double ignore_angle_cos;
};

__device__ __forceinline__ void edge_bbox(const EdgePacked &e,
    int64_t *xm, int64_t *xM, int64_t *ym, int64_t *yM) {
  *xm = (e.x1 < e.x2) ? e.x1 : e.x2;
  *xM = (e.x1 > e.x2) ? e.x1 : e.x2;
  *ym = (e.y1 < e.y2) ? e.y1 : e.y2;
  *yM = (e.y1 > e.y2) ? e.y1 : e.y2;
}

__device__ int tile_bin_index(int64_t x, int64_t y, int64_t ox, int64_t oy, int64_t sx, int64_t sy) {
  int bx = (int)((x - ox) * BINS_PER_DIM / sx);
  int by = (int)((y - oy) * BINS_PER_DIM / sy);
  bx = max(0, min(BINS_PER_DIM - 1, bx));
  by = max(0, min(BINS_PER_DIM - 1, by));
  return by * BINS_PER_DIM + bx;
}

__device__ bool e2e_touches(const EdgePacked &a, const EdgePacked &b, int64_t d) {
  int64_t axm, axM, aym, ayM, bxm, bxM, bym, byM;
  edge_bbox(a, &axm, &axM, &aym, &ayM);
  edge_bbox(b, &bxm, &bxM, &bym, &byM);
  return !(axM + d < bxm || bxM + d < axm || ayM + d < bym || byM + d < aym);
}

__device__ double e2e_dist_sq(const EdgePacked &a, const EdgePacked &b) {
  double d = 1e100;

  double ax = (double)a.x1, ay = (double)a.y1;
  double adx = (double)(a.x2 - a.x1), ady = (double)(a.y2 - a.y1);
  double al_sq = adx * adx + ady * ady;

  double bx = (double)b.x1, by = (double)b.y1;
  double bdx = (double)(b.x2 - b.x1), bdy = (double)(b.y2 - b.y1);
  double bl_sq = bdx * bdx + bdy * bdy;

  for (int pi = 0; pi < 4; ++pi) {
    double px, py, ex, ey, edx, edy, el_sq;
    if (pi < 2) { px = ax + pi * adx; py = ay + pi * ady; ex = bx; ey = by; edx = bdx; edy = bdy; el_sq = bl_sq; }
    else        { px = bx + (pi-2) * bdx; py = by + (pi-2) * bdy; ex = ax; ey = ay; edx = adx; edy = ady; el_sq = al_sq; }
    if (el_sq < 1e-12) continue;
    double t = ((px - ex) * edx + (py - ey) * edy) / el_sq;
    t = fmax(0.0, fmin(1.0, t));
    double cx = ex + t * edx, cy = ey + t * edy;
    double dx = px - cx, dy = py - cy;
    d = fmin(d, dx * dx + dy * dy);
  }
  return d;
}

__device__ bool check_violation(const EdgePacked &a, const EdgePacked &b,
    int64_t d, int metric, double angle_cos, int zm, int diff_poly) {

  if (diff_poly && a.poly_id == b.poly_id) return false;

  if (!e2e_touches(a, b, d)) return false;

  if (angle_cos > -1.0) {
    double ax = (double)(a.x2 - a.x1), ay = (double)(a.y2 - a.y1);
    double bx = (double)(b.x2 - b.x1), by = (double)(b.y2 - b.y1);
    double la = sqrt(ax * ax + ay * ay), lb = sqrt(bx * bx + by * by);
    if (la > 1e-12 && lb > 1e-12) {
      double cos_a = (ax * bx + ay * by) / (la * lb);
      if (fabs(cos_a) > angle_cos) return false;
    }
  }

  if (metric == 1) {
    double dsq = e2e_dist_sq(a, b);
    double limit = (double)d * d;
    if (zm == 0 && dsq >= limit) return false;
  }

  return true;
}

__device__ void tile_init(TiledScanlineState *s,
    int64_t ox, int64_t oy, int64_t sx, int64_t sy,
    int64_t d, int metric, double ac, int zm, int dp) {
  s->violations_found = 0;
  s->tile_ox = ox; s->tile_oy = oy;
  s->tile_sx = sx; s->tile_sy = sy;
  s->d_distance = d;
  s->metric = metric;
  s->ignore_angle_cos = ac;
  s->zero_mode = zm;
  s->different_polys = dp;
}

__device__ void tile_insert(TiledScanlineState *s, const EdgePacked &e) {
  int64_t xm, xM, ym, yM;
  edge_bbox(e, &xm, &xM, &ym, &yM);
  int bi = tile_bin_index(xm, ym, s->tile_ox, s->tile_oy, s->tile_sx, s->tile_sy);
  int pos = atomicAdd(&s->edge_counts[bi], 1);
  if (pos < MAX_EDGES_PER_BIN) {
    s->local_edges[bi * MAX_EDGES_PER_BIN + pos] = e;
  }
}

extern "C" __global__ void tiled_drc_kernel(
    const EdgePacked *edges_a, int64_t num_a,
    const EdgePacked *edges_b, int64_t num_b,
    int64_t tile_ox, int64_t tile_oy,
    int64_t tile_sx, int64_t tile_sy,
    int64_t d_distance, int metric,
    double ignore_angle_cos,
    int zero_mode, int diff_poly, int two_input,
    int64_t *global_violation_count,
    EdgePacked *violation_edges,
    int64_t max_violations)
{
  __shared__ TiledScanlineState state;

  cg::thread_block block = cg::this_thread_block();
  cg::thread_block_tile<WARP_SZ> warp = cg::tiled_partition<WARP_SZ>(block);

  int warp_id = warp.meta_group_rank();
  int num_warps = warp.meta_group_size();

  if (block.thread_rank() == 0) {
    for (int i = 0; i < BINS_PER_DIM * BINS_PER_DIM; ++i)
      state.edge_counts[i] = 0;
    tile_init(&state, tile_ox, tile_oy, tile_sx, tile_sy,
              d_distance, metric, ignore_angle_cos, zero_mode, diff_poly);
  }
  block.sync();

  int64_t chunk_a = (num_a + num_warps - 1) / num_warps;
  int64_t sa = warp_id * chunk_a;
  int64_t ea = min(sa + chunk_a, num_a);

  for (int64_t i = sa + warp.thread_rank(); i < ea; i += WARP_SZ) {
    EdgePacked e = edges_a[i];
    int64_t xm, xM, ym, yM;
    edge_bbox(e, &xm, &xM, &ym, &yM);
    if (xm < tile_ox + tile_sx && xM >= tile_ox &&
        ym < tile_oy + tile_sy && yM >= tile_oy) {
      tile_insert(&state, e);
    }
  }

  if (two_input && num_b > 0) {
    int64_t chunk_b = (num_b + num_warps - 1) / num_warps;
    int64_t sb = warp_id * chunk_b;
    int64_t eb = min(sb + chunk_b, num_b);
    for (int64_t i = sb + warp.thread_rank(); i < eb; i += WARP_SZ) {
      EdgePacked e = edges_b[i];
      int64_t xm, xM, ym, yM;
      edge_bbox(e, &xm, &xM, &ym, &yM);
      if (xm < tile_ox + tile_sx && xM >= tile_ox &&
          ym < tile_oy + tile_sy && yM >= tile_oy) {
        tile_insert(&state, e);
      }
    }
  }
  block.sync();

  int num_bins = BINS_PER_DIM * BINS_PER_DIM;
  for (int bi = warp_id; bi < num_bins; bi += num_warps) {
    int cnt_i = state.edge_counts[bi];
    if (cnt_i == 0) continue;
    EdgePacked *bin_i = state.local_edges + bi * MAX_EDGES_PER_BIN;

    for (int bj = bi; bj < num_bins; ++bj) {
      int cnt_j = state.edge_counts[bj];
      if (cnt_j == 0) continue;
      EdgePacked *bin_j = state.local_edges + bj * MAX_EDGES_PER_BIN;

      for (int ii = 0; ii < cnt_i; ++ii) {
        EdgePacked ea = bin_i[ii];
        int j_start = (bi == bj) ? ii + 1 : 0;
        for (int jj = j_start; jj < cnt_j; ++jj) {
          EdgePacked eb = bin_j[jj];

          if (check_violation(ea, eb, state.d_distance, state.metric,
                state.ignore_angle_cos, state.zero_mode, state.different_polys)) {
            int pos = atomicAdd(&state.violations_found, 1);
            if (pos < MAX_VIOS_PER_WARP) {
              state.violation_data[2 * pos] = (int64_t)pos;
              state.violation_data[2 * pos + 1] = (int64_t)pos;
            }
          }
        }
      }
    }
  }
  block.sync();

  if (warp.meta_group_rank() == 0 && warp.thread_rank() == 0) {
    int total = state.violations_found;
    if (total > 0) {
      int64_t base = gpu_atomic_add_i64(global_violation_count, (unsigned long long)total);
      base = min(base, max_violations - (int64_t)total);
      if (base >= 0) {
        for (int i = 0; i < total && base + i < max_violations; ++i) {
          int si = i < MAX_VIOS_PER_WARP ? i : MAX_VIOS_PER_WARP - 1;
          violation_edges[2 * (base + i)] = state.local_edges[0];
          violation_edges[2 * (base + i) + 1] = state.local_edges[0];
        }
      }
    }
  }
}

} // namespace gpu_drc
