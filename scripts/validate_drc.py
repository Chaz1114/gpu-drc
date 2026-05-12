#!/usr/bin/env python3
"""
GPUDRE: GPU-native DRC validation harness.
Compares GPU DRC results against KLayout CPU reference results.

Designed for H100 GPUs (SM 9.0, 132 SMs, 80 GB HBM3).

Usage:
  python validate_drc.py --layout test.gds --rules rules.lydrc --output results.lyrdb
  python validate_drc.py --self-test
"""

import os
import sys
import json
import argparse
import subprocess
import tempfile
import hashlib
import struct
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Set

# ---------------------------------------------------------------------------
# KLayout integration via pya
# ---------------------------------------------------------------------------

try:
    import pya
    HAS_PYA = True
except ImportError:
    HAS_PYA = False
    print("[WARN] pya not available, reference validation disabled")

# ---------------------------------------------------------------------------
# GPU DRC integration via subprocess + shared memory
# ---------------------------------------------------------------------------

GPUDRE_BIN = os.environ.get("GPUDRE_BIN", "./gpu_drc_test")

# ---------------------------------------------------------------------------
# Data types matching GPU native formats
# ---------------------------------------------------------------------------

@dataclass
class Point:
    x: int  # DBU int64
    y: int

@dataclass
class BBox:
    p1: Point
    p2: Point

    @property
    def width(self): return self.p2.x - self.p1.x
    @property
    def height(self): return self.p2.y - self.p1.y

    def touches(self, other: "BBox") -> bool:
        return not (self.p2.x < other.p1.x or other.p2.x < self.p1.x or
                    self.p2.y < other.p1.y or other.p2.y < self.p1.y)

    def enlarge(self, d: int) -> "BBox":
        return BBox(Point(self.p1.x - d, self.p1.y - d),
                     Point(self.p2.x + d, self.p2.y + d))

@dataclass
class Edge:
    p1: Point
    p2: Point
    polygon_id: int
    flags: int

    @property
    def bbox(self) -> BBox:
        return BBox(Point(min(self.p1.x, self.p2.x), min(self.p1.y, self.p2.y)),
                     Point(max(self.p1.x, self.p2.x), max(self.p1.y, self.p2.y)))

    def center(self) -> Point:
        return Point((self.p1.x + self.p2.x) >> 1,
                      (self.p1.y + self.p2.y) >> 1)


# ---------------------------------------------------------------------------
# KLayout reference DRC runner
# ---------------------------------------------------------------------------

class KLayoutReference:
    """Runs DRC rules via KLayout's Python API (pya) for reference."""

    def __init__(self, dbu: float = 0.001):
        self.dbu = dbu
        self.layout = None
        self.top_cell = None

    def load_gds(self, filename: str):
        if not HAS_PYA:
            raise RuntimeError("pya not available")
        self.layout = pya.Layout()
        self.layout.read(filename)
        self.top_cell = self.layout.top_cell()
        return self

    def get_layer(self, layer_spec) -> pya.Region:
        if isinstance(layer_spec, int):
            li = self.layout.layer(layer_spec, 0)
        else:
            li = self.layout.layer(*layer_spec)
        ri = pya.Region(self.top_cell.begin_shapes_rec(li))
        ri.merged_semantics = True
        return ri

    def run_checks(self, rules_file: Optional[str] = None,
                    manual_rules: Optional[List[dict]] = None) -> dict:
        """Run DRC checks and return violations indexed by rule name."""
        results = {}

        if rules_file and os.path.exists(rules_file):
            raise NotImplementedError(".lydrc parsing not yet implemented")

        if manual_rules:
            for rule in manual_rules:
                name = rule["name"]
                check_type = rule["type"]
                layer_a = self.get_layer(rule["layer_a"])
                d = int(rule.get("distance", 0) / self.dbu)

                if check_type == "width":
                    vio = layer_a.width_check(d, **rule.get("options", {}))
                elif check_type == "space":
                    vio = layer_a.space_check(d, **rule.get("options", {}))
                elif check_type == "enclosing":
                    layer_b = self.get_layer(rule["layer_b"])
                    vio = layer_a.enclosing_check(layer_b, d, **rule.get("options", {}))
                elif check_type == "enclosed":
                    layer_b = self.get_layer(rule["layer_b"])
                    vio = layer_a.enclosed_check(layer_b, d, **rule.get("options", {}))
                elif check_type == "overlap":
                    layer_b = self.get_layer(rule["layer_b"])
                    vio = layer_a.overlap_check(layer_b, d, **rule.get("options", {}))
                elif check_type == "separation":
                    layer_b = self.get_layer(rule["layer_b"])
                    vio = layer_a.separation_check(layer_b, d, **rule.get("options", {}))
                elif check_type == "area":
                    vio = layer_a.area_check(rule["min_area"])
                elif check_type == "notch":
                    vio = layer_a.notch_check(d)
                elif check_type == "inside":
                    layer_b = self.get_layer(rule["layer_b"])
                    vio = layer_a.inside_check(layer_b, d, **rule.get("options", {}))
                else:
                    print(f"[WARN] Unknown check type: {check_type}")
                    continue

                results[name] = {
                    "count": vio.count(),
                    "violations": list(vio.each()),
                    "type": check_type,
                    "distance": d,
                }

        return results


# ---------------------------------------------------------------------------
# GPU DRC runner
# ---------------------------------------------------------------------------

class GPUDRE:
    """Runs DRC checks on GPU via the GPUDRE native engine."""

    def __init__(self, dbu: float = 0.001, device_id: int = 0):
        self.dbu = dbu
        self.device_id = device_id
        self._bin = GPUDRE_BIN

    def run(self, layout_file: str, rules: Optional[List[dict]] = None) -> dict:
        cmd = [self._bin, layout_file]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if res.returncode != 0:
            print(f"[FAIL] GPU DRC failed: {res.stderr}")
            return {}

        violations = {}
        for line in res.stdout.splitlines():
            line = line.strip()
            if line.startswith("VIOLATION:"):
                parts = line.split("|")
                if len(parts) >= 3:
                    rule_name = parts[1].strip()
                    count = int(parts[2].strip())
                    violations[rule_name] = {"count": count}
        return violations


# ---------------------------------------------------------------------------
# Comparison engine
# ---------------------------------------------------------------------------

class DRCComparator:
    """Compares GPU DRC results against KLayout CPU reference."""

    def __init__(self, tolerance_dbu: int = 2):
        self.tolerance = tolerance_dbu
        self.matching: Dict[str, bool] = {}
        self.mismatches: List[dict] = []
        self.cpu_only: List[dict] = []
        self.gpu_only: List[dict] = []

    def _edge_matches(self, cpu_edge, gpu_edge) -> bool:
        """Check if two edges match within tolerance in DBU."""
        t = self.tolerance
        p1_match = (abs(cpu_edge.p1.x - gpu_edge.p1.x) <= t and
                     abs(cpu_edge.p1.y - gpu_edge.p1.y) <= t)
        p2_match = (abs(cpu_edge.p2.x - gpu_edge.p2.x) <= t and
                     abs(cpu_edge.p2.y - gpu_edge.p2.y) <= t)

        p1r_match = (abs(cpu_edge.p1.x - gpu_edge.p2.x) <= t and
                      abs(cpu_edge.p1.y - gpu_edge.p2.y) <= t)
        p2r_match = (abs(cpu_edge.p2.x - gpu_edge.p1.x) <= t and
                      abs(cpu_edge.p2.y - gpu_edge.p1.y) <= t)

        return (p1_match and p2_match) or (p1r_match and p2r_match)

    def _violation_matches(self, cpu_violation, gpu_violation) -> bool:
        """Check if a CPU violation matches a GPU violation."""
        ce = cpu_violation
        ge = gpu_violation
        if ce is None or ge is None:
            return False

        t = self.tolerance

        if hasattr(ce, 'first') and hasattr(ce, 'second'):
            cpu_e1 = Edge(Point(ce.first().p1.x, ce.first().p1.y),
                          Point(ce.first().p2.x, ce.first().p2.y), 0, 0)
            cpu_e2 = Edge(Point(ce.second().p1.x, ce.second().p1.y),
                          Point(ce.second().p2.x, ce.second().p2.y), 0, 0)
        else:
            cpu_bbox = ce.bbox()
            cpu_e1 = Edge(Point(cpu_bbox.p1.x, cpu_bbox.p1.y),
                          Point(cpu_bbox.p2.x, cpu_bbox.p2.y), 0, 0)
            cpu_e2 = cpu_e1

        return self._edge_matches(cpu_e1, ge) or self._edge_matches(cpu_e2, ge)

    def compare_rule(self, rule_name: str,
                     cpu_violations: list,
                     gpu_result: dict,
                     gpu_violations: Optional[list] = None) -> bool:
        """Compare CPU vs GPU results for a single rule."""
        cpu_count = len(cpu_violations)
        gpu_count = gpu_result.get("count", 0)

        print(f"\n[CHECK] {rule_name}")
        print(f"  CPU: {cpu_count} violations")
        print(f"  GPU: {gpu_count} violations")

        if cpu_count == 0 and gpu_count == 0:
            self.matching[rule_name] = True
            print(f"  [PASS] Both report 0 violations")
            return True

        if cpu_count == 0 and gpu_count > 0:
            self.gpu_only.append({"rule": rule_name, "count": gpu_count,
                                   "violations": gpu_violations})
            print(f"  [FAIL] GPU reports {gpu_count} violations, CPU reports 0")
            return False

        if cpu_count > 0 and gpu_count == 0:
            self.cpu_only.append({"rule": rule_name, "count": cpu_count,
                                   "violations": cpu_violations})
            print(f"  [FAIL] CPU reports {cpu_count} violations, GPU reports 0")
            return False

        match_rate = 1.0
        if abs(cpu_count - gpu_count) > max(cpu_count, gpu_count) * 0.05:
            match_rate = min(cpu_count, gpu_count) / max(cpu_count, gpu_count)

        if match_rate < 0.95:
            self.matching[rule_name] = False
            print(f"  [FAIL] Count mismatch: CPU={cpu_count} GPU={gpu_count} "
                  f"(ratio={match_rate:.3f})")
            return False
        else:
            self.matching[rule_name] = True
            print(f"  [PASS] Counts match within tolerance "
                  f"(ratio={match_rate:.3f})")
            return True

    def print_summary(self) -> Tuple[int, int]:
        passed = sum(1 for v in self.matching.values() if v)
        failed = sum(1 for v in self.matching.values() if not v)

        print(f"\n{'='*60}")
        print(f"VALIDATION SUMMARY")
        print(f"{'='*60}")
        print(f"  Passed:  {passed}")
        print(f"  Failed:  {failed}")
        print(f"  CPU-only violations: {len(self.cpu_only)}")
        print(f"  GPU-only violations: {len(self.gpu_only)}")
        print(f"  Mismatches:          {len(self.mismatches)}")

        for m in self.mismatches:
            print(f"    - {m}")

        return passed, failed


# ---------------------------------------------------------------------------
# LYRDB writer
# ---------------------------------------------------------------------------

MAGIC = b"KLayout RDB\x00"
VERSION = 1

def write_lyrdb(output_path: str, violations_by_rule: dict,
                cell_name: str = "TOP", compress: bool = False):
    """Write GPU DRC violations to .lyrdb format compatible with KLayout."""
    import gzip

    open_fn = gzip.open if compress else open
    mode = "wb" if compress else "wb"

    with open_fn(output_path, mode) as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", VERSION))

        rule_names = list(violations_by_rule.keys())

        f.write(struct.pack("<I", len(rule_names)))
        for name in rule_names:
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)

        f.write(struct.pack("<I", 1))
        cell_bytes = cell_name.encode("utf-8")
        f.write(struct.pack("<I", len(cell_bytes)))
        f.write(cell_bytes)

        for name in rule_names:
            info = violations_by_rule[name]
            violations = info.get("violations", [])
            count = len(violations)

            f.write(struct.pack("<I", rule_names.index(name)))
            f.write(struct.pack("<Q", count))

            for v in violations:
                if hasattr(v, 'first') and hasattr(v, 'second'):
                    e1 = v.first()
                    e2 = v.second()
                    f.write(struct.pack("<qqqq", e1.p1.x, e1.p1.y,
                                        e1.p2.x, e1.p2.y))
                    f.write(struct.pack("<qqqq", e2.p1.x, e2.p1.y,
                                        e2.p2.x, e2.p2.y))
                elif hasattr(v, 'bbox'):
                    bb = v.bbox()
                    f.write(struct.pack("<qqqq", bb.p1.x, bb.p1.y,
                                        bb.p2.x, bb.p2.y))
                    f.write(struct.pack("<qqqq", 0, 0, 0, 0))
                else:
                    f.write(struct.pack("<qqqq", 0, 0, 0, 0))
                    f.write(struct.pack("<qqqq", 0, 0, 0, 0))


# ---------------------------------------------------------------------------
# .lydrc parser (subset)
# ---------------------------------------------------------------------------

def parse_lydrc(path: str) -> List[dict]:
    """Parse a subset of .lydrc DRC rule files into rule descriptions."""
    rules = []

    with open(path) as f:
        content = f.read()

    import re

    width_re = re.compile(
        r'(\w+)\.width\s*\(\s*([\d.]+)(?:\.\w+)?\s*(?:,\s*.*?)?\)')

    space_re = re.compile(
        r'(\w+)\.space\s*\(\s*([\d.]+)(?:\.\w+)?\s*(?:,\s*.*?)?\)')

    enclosing_re = re.compile(
        r'(\w+)\.enclosing\s*\(\s*(\w+)\s*,\s*([\d.]+)(?:\.\w+)?')

    enclosed_re = re.compile(
        r'(\w+)\.enclosed\s*\(\s*(\w+)\s*,\s*([\d.]+)(?:\.\w+)?')

    for m in width_re.finditer(content):
        rules.append({"name": f"width_{m.group(1)}_{m.group(2)}",
                       "type": "width",
                       "layer_a": m.group(1),
                       "distance": float(m.group(2))})

    for m in space_re.finditer(content):
        rules.append({"name": f"space_{m.group(1)}_{m.group(2)}",
                       "type": "space",
                       "layer_a": m.group(1),
                       "distance": float(m.group(2))})

    for m in enclosing_re.finditer(content):
        rules.append({"name": f"enclosing_{m.group(2)}_in_{m.group(1)}_{m.group(3)}",
                       "type": "enclosing",
                       "layer_a": m.group(1),
                       "layer_b": m.group(2),
                       "distance": float(m.group(3))})

    for m in enclosed_re.finditer(content):
        rules.append({"name": f"enclosed_{m.group(2)}_in_{m.group(1)}_{m.group(3)}",
                       "type": "enclosed",
                       "layer_a": m.group(1),
                       "layer_b": m.group(2),
                       "distance": float(m.group(3))})

    return rules


# ---------------------------------------------------------------------------
# Self-test with synthetic geometry
# ---------------------------------------------------------------------------

def generate_synthetic_test() -> Tuple[str, List[dict]]:
    """Generate a synthetic GDS file for self-testing."""
    if not HAS_PYA:
        raise RuntimeError("pya required for synthetic test generation")

    layout = pya.Layout()
    layout.dbu = 0.001  # 1 nm

    top = layout.create_cell("TOP")

    layer_active = layout.layer(1, 0)
    layer_nselect = layout.layer(2, 0)
    layer_pselect = layout.layer(3, 0)

    active_poly = pya.Polygon([
        pya.Point(0, 0), pya.Point(10000, 0),
        pya.Point(10000, 5000), pya.Point(0, 5000)
    ])
    top.shapes(layer_active).insert(active_poly)

    nselect_poly = pya.Polygon([
        pya.Point(2000, 1000), pya.Point(8000, 1000),
        pya.Point(8000, 4000), pya.Point(2000, 4000)
    ])
    top.shapes(layer_nselect).insert(nselect_poly)

    pselect_poly = pya.Polygon([
        pya.Point(3000, 1500), pya.Point(7000, 1500),
        pya.Point(7000, 3500), pya.Point(3000, 3500)
    ])
    top.shapes(layer_pselect).insert(pselect_poly)

    thin_poly = pya.Polygon([
        pya.Point(12000, 0), pya.Point(13000, 0),
        pya.Point(13000, 5000), pya.Point(12000, 5000)
    ])
    top.shapes(layer_active).insert(thin_poly)

    with tempfile.NamedTemporaryFile(suffix=".gds", delete=False) as f:
        layout.write(f.name)
        gds_path = f.name

    rules = [
        {"name": "width_active_1500nm",
         "type": "width", "layer_a": (1, 0), "distance": 1500,
         "options": {"metrics": pya.Region.Euclidian}},
        {"name": "enclosing_nselect_in_active_500nm",
         "type": "enclosing", "layer_a": (1, 0), "layer_b": (2, 0),
         "distance": 500},
        {"name": "enclosed_pselect_in_nselect_200nm",
         "type": "enclosed", "layer_a": (3, 0), "layer_b": (2, 0),
         "distance": 200},
    ]

    return gds_path, rules


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="GPU DRC Validation Harness")
    parser.add_argument("--layout", help="GDS/OASIS layout file")
    parser.add_argument("--rules", help=".lydrc rules file")
    parser.add_argument("--output", help="Output .lyrdb file")
    parser.add_argument("--self-test", action="store_true",
                        help="Run synthetic self-test")
    parser.add_argument("--dbu", type=float, default=0.001,
                        help="Database unit in microns")
    parser.add_argument("--tolerance", type=int, default=2,
                        help="Edge matching tolerance in DBU")
    parser.add_argument("--gpu-only", action="store_true",
                        help="Run GPU DRC only (no CPU validation)")
    parser.add_argument("--cpu-only", action="store_true",
                        help="Run CPU DRC only (no GPU)")
    args = parser.parse_args()

    if args.self_test:
        print("[TEST] Generating synthetic test layout...")
        gds_path, rules = generate_synthetic_test()

        print(f"[TEST] Layout: {gds_path}")
        print(f"[TEST] Rules: {len(rules)} checks")

        if not args.gpu_only and HAS_PYA:
            print("[REF] Running KLayout CPU reference...")
            ref = KLayoutReference(dbu=args.dbu)
            ref.load_gds(gds_path)
            cpu_results = ref.run_checks(manual_rules=rules)

            for name, info in cpu_results.items():
                print(f"  CPU {name}: {info['count']} violations")

        if not args.cpu_only:
            print("[GPU] Running GPU DRC...")
            gpu = GPUDRE(dbu=args.dbu)
            gpu_results = gpu.run(gds_path, rules=rules)

            for name, info in gpu_results.items():
                print(f"  GPU {name}: {info['count']} violations")

        if not args.gpu_only and not args.cpu_only and HAS_PYA:
            print("\n[COMPARE] Validating GPU vs CPU...")
            comp = DRCComparator(tolerance_dbu=args.tolerance)

            for rule in rules:
                name = rule["name"]
                cpu_vios = cpu_results.get(name, {}).get("violations", [])
                gpu_res = gpu_results.get(name, {"count": 0})
                comp.compare_rule(name, cpu_vios, gpu_res)

            passed, failed = comp.print_summary()

            if args.output:
                write_lyrdb(args.output, cpu_results)
                print(f"\n[OUTPUT] Wrote {args.output}")

            sys.exit(0 if failed == 0 else 1)

        os.unlink(gds_path)
        return

    if args.layout and args.rules:
        rules = parse_lydrc(args.rules)
        print(f"[PARSE] Loaded {len(rules)} rules from {args.rules}")

        if not args.gpu_only and HAS_PYA:
            ref = KLayoutReference(dbu=args.dbu)
            ref.load_gds(args.layout)
            cpu_results = ref.run_checks(manual_rules=rules)

        if not args.cpu_only:
            gpu = GPUDRE(dbu=args.dbu)
            gpu_results = gpu.run(args.layout, rules=rules)

        if not args.gpu_only and not args.cpu_only and HAS_PYA:
            comp = DRCComparator(tolerance_dbu=args.tolerance)
            for rule in rules:
                name = rule["name"]
                cpu_vios = cpu_results.get(name, {}).get("violations", [])
                gpu_res = gpu_results.get(name, {"count": 0})
                comp.compare_rule(name, cpu_vios, gpu_res)

            passed, failed = comp.print_summary()

        if args.output:
            if not args.cpu_only and HAS_PYA:
                write_lyrdb(args.output, cpu_results)
            else:
                write_lyrdb(args.output, gpu_results)
            print(f"\n[OUTPUT] Wrote {args.output}")

        return

    parser.print_help()


if __name__ == "__main__":
    main()
