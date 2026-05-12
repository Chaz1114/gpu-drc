# Acculux GPU DRC

CUDA-accelerated design-rule checking experiments for GDS layouts, packaged as
a KLayout companion flow.

This repository contains the GPU DRC path used by Acculux Systems for an HC-1
ASIC replay. The captured replay used an RTX 4090 target (`sm_89`) and checked
ASAP7-style metal layers M1-M9 for 18 nm width and spacing rules. The captured
run reported 0 violations across 18 configured checks.

## What Is Included

- CUDA/C++ rule engine and geometry kernels.
- GDS-to-polygon dump script using KLayout's Python API (`pya`).
- KLayout report database (`.lyrdb`) writer for inspection in the KLayout UI.
- Build scripts for H100 (`sm_90a`) and RTX 4090 (`sm_89`) targets.

## Requirements

- NVIDIA GPU with CUDA 12.x toolkit.
- `make`, a C++17-capable host compiler, and `nvcc`.
- Python 3.
- KLayout with Python module support (`pya`) for GDS export and report writing.

## Build

For an RTX 4090 or similar Ada GPU:

```bash
GPU_ARCH=sm_89 ./build.sh build
```

For an H100:

```bash
GPU_ARCH=sm_90a ./build.sh build
```

## Use With KLayout

1. Export polygons from a GDS file:

```bash
python3 scripts/dump_gds_polygons.py path/to/layout.gds polygon_dump.bin
```

2. Run the GPU DRC stage and write a KLayout report database:

```bash
GPU_ARCH=sm_89 ./build.sh drc polygon_dump.bin results.lyrdb
```

3. Open the layout and marker database in KLayout:

```bash
klayout path/to/layout.gds -m results.lyrdb
```

For foundry or project-specific layer numbering, pass a layer map JSON file to
the dump step:

```bash
python3 scripts/dump_gds_polygons.py path/to/layout.gds polygon_dump.bin layer_map.json
```

Example layer map:

```json
{
  "19/0": 1245184,
  "20/0": 1310720,
  "30/0": 1966080
}
```

Layer IDs use the packed format `(gds_layer << 16) | datatype`.

## HC-1 Replay Notes

The internal HC-1 replay that motivated this public release used:

- Source layout: HC-1 ASIC GDS.
- GPU: NVIDIA GeForce RTX 4090.
- Build target: `sm_89`.
- Exported layers: `19/0`, `20/0`, `30/0`, `40/0`, `50/0`, `60/0`, `70/0`, `80/0`, `90/0`.
- Checks: width and spacing on M1-M9, 18 checks total.
- Result: 0 reported violations.
- Captured timings: 38.360s export, 8.960s GPU DRC/report stage, 47.320s end-to-end replay.

## License

Apache License 2.0. See `LICENSE`.
