#!/usr/bin/env python3
"""
GDS → GPU Polygon Dump: extracts all polygon edges from a GDS file
into a compact binary format for the GPU DRC engine.

Binary format:
  [4 bytes] magic: 0x47505544 ('GPUD')
  [4 bytes] num_layers: uint32
  For each layer:
    [4 bytes] layer_id: int32
    [8 bytes] num_edges: uint64
    For each edge:
      [8 bytes] p1.x: int64 (DBU)
      [8 bytes] p1.y: int64
      [8 bytes] p2.x: int64
      [8 bytes] p2.y: int64
      [4 bytes] polygon_id: int32
      [4 bytes] flags: int32 (bit0=hole)
  [8 bytes] global_bbox_x1: int64
  [8 bytes] global_bbox_y1: int64
  [8 bytes] global_bbox_x2: int64
  [8 bytes] global_bbox_y2: int64
  [4 bytes] dbu_numerator: int32 (1 = 0.001 um, etc.)
  [4 bytes] dbu_denominator: int32 (1000 = 0.001 um)
"""

import struct
import sys
import os

MAGIC = 0x47505544


def extract_edges_from_gds(gds_path, layer_map=None):
    """Returns (edges_by_layer, global_bbox, dbu).

    layer_map: optional dict {layer_name_or_number: engine_layer_id}
    If None, all layers are exported using their (layer, datatype) as ID:
    layer_id = (layer_num << 16) | datatype
    """
    try:
        import pya
    except ImportError:
        print("ERROR: pya (KLayout Python module) is required.", file=sys.stderr)
        print("Run this on a machine with KLayout installed.", file=sys.stderr)
        sys.exit(1)

    layout = pya.Layout()
    layout.read(gds_path)
    dbu = layout.dbu  # in microns per DBU

    top_cell = layout.top_cell()

    edges_by_layer = {}
    global_bbox = [2**62, 2**62, -(2**62), -(2**62)]

    for li in layout.layer_indices():
        info = layout.get_info(li)
        if info is None:
            continue
        layer_idx = li

        if layer_map is not None:
            if info.name in layer_map:
                engine_id = layer_map[info.name]
            elif info.layer in layer_map:
                engine_id = layer_map[info.layer]
            elif f"{info.layer}/{info.datatype}" in layer_map:
                engine_id = layer_map[f"{info.layer}/{info.datatype}"]
            else:
                continue
        else:
            engine_id = (info.layer << 16) | info.datatype

        region = pya.Region(top_cell.begin_shapes_rec(li))
        region.merged_semantics = False

        edges = []
        poly_id = 0

        for polygon in region.each():
            bbox = polygon.bbox()
            global_bbox[0] = min(global_bbox[0], bbox.p1.x)
            global_bbox[1] = min(global_bbox[1], bbox.p1.y)
            global_bbox[2] = max(global_bbox[2], bbox.p2.x)
            global_bbox[3] = max(global_bbox[3], bbox.p2.y)

            for edge in polygon.each_edge():
                p1 = edge.p1
                p2 = edge.p2
                flags = 0
                edges.append((p1.x, p1.y, p2.x, p2.y, poly_id, flags))

            for hole_idx in range(polygon.holes()):
                hole = polygon.hole(hole_idx)
                for edge in hole.each_edge():
                    p1 = edge.p1
                    p2 = edge.p2
                    flags = 1
                    edges.append((p1.x, p1.y, p2.x, p2.y, poly_id, flags))

            poly_id += 1

        if edges:
            edges_by_layer[engine_id] = edges

    return edges_by_layer, tuple(global_bbox), dbu


def write_binary_dump(output_path, edges_by_layer, global_bbox, dbu):
    """Writes the polygon dump in binary format."""
    dbu_num = 1
    dbu_den = int(1.0 / dbu) if dbu > 0 else 1000

    with open(output_path, 'wb') as f:
        f.write(struct.pack('<I', MAGIC))
        f.write(struct.pack('<I', len(edges_by_layer)))

        for layer_id, edges in edges_by_layer.items():
            edges = list(edges)
            f.write(struct.pack('<i', layer_id))
            f.write(struct.pack('<Q', len(edges)))
            for e in edges:
                f.write(struct.pack('<qqqqii', *e))

        f.write(struct.pack('<qqqq', *global_bbox))
        f.write(struct.pack('<ii', dbu_num, dbu_den))

    return len(edges_by_layer)


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <input.gds> <output.bin> [layer_map.json]",
              file=sys.stderr)
        print("  layer_map.json: optional JSON mapping layer names to engine IDs",
              file=sys.stderr)
        sys.exit(1)

    gds_path = sys.argv[1]
    output_path = sys.argv[2]
    layer_map = None

    if len(sys.argv) >= 4:
        import json
        with open(sys.argv[3]) as f:
            layer_map = json.load(f)

    if not os.path.exists(gds_path):
        print(f"ERROR: GDS file not found: {gds_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Extracting polygons from {gds_path}...")
    edges_by_layer, global_bbox, dbu = extract_edges_from_gds(gds_path, layer_map)

    total_edges = sum(len(v) for v in edges_by_layer.values())
    print(f"  Layers: {len(edges_by_layer)}")
    print(f"  Total edges: {total_edges}")
    print(f"  Global bbox: {global_bbox}")
    print(f"  DBU: {dbu} um")

    n = write_binary_dump(output_path, edges_by_layer, global_bbox, dbu)
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Wrote {n} layers to {output_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
