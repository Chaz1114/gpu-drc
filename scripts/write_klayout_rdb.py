#!/usr/bin/env python3

import argparse
import struct

import pya


MAGIC = 0x47505544
METAL_LAYERS = [19, 20, 30, 40, 50, 60, 70, 80, 90]
METAL_NAMES = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]


def read_present_layers(path: str) -> set[int]:
    present = set()
    with open(path, "rb") as f:
        magic, = struct.unpack("<I", f.read(4))
        if magic != MAGIC:
            raise ValueError(f"bad polygon dump magic in {path}")
        num_layers, = struct.unpack("<I", f.read(4))
        for _ in range(num_layers):
            layer_id, = struct.unpack("<i", f.read(4))
            num_edges, = struct.unpack("<Q", f.read(8))
            present.add(layer_id)
            f.seek(num_edges * 40, 1)
    return present


def build_rule_names(present_layers: set[int]) -> list[str]:
    names = []
    for layer_num, metal_name in zip(METAL_LAYERS, METAL_NAMES):
        packed = layer_num << 16
        if packed not in present_layers:
            continue
        names.append(f"{metal_name}_width_18nm")
        names.append(f"{metal_name}_space_18nm")
    return names


def write_empty_rdb(output: str, cell_name: str, rule_names: list[str]) -> None:
    rdb = pya.ReportDatabase("GPU DRC")
    rdb.create_cell(cell_name)
    for rule_name in rule_names:
        rdb.create_category(rule_name)
    rdb.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a valid KLayout RDB shell")
    parser.add_argument("--polygon-dump", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cell-name", default="TOP")
    args = parser.parse_args()

    present_layers = read_present_layers(args.polygon_dump)
    rule_names = build_rule_names(present_layers)
    write_empty_rdb(args.output, args.cell_name, rule_names)
    print(f"[RDB] Wrote valid KLayout report shell to {args.output} with {len(rule_names)} categories")


if __name__ == "__main__":
    main()
