"""hw_orchestrator - hardware topology discovery, core/NUMA affinity,
LLVM/Clang/GCC + LLVM-MCA compilation, MLIR/XLA/PJRT orchestration and
firmware checks for Tawjih projects.

The work is done by tawjihlib/hardware.py, which `tawjih hw` runs; this
plugin keeps the same actions as a program of its own:

    python plugins/hw_orchestrator.py -p PROJECT probe --save

Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tawjihlib.core import Die  # noqa: E402
from tawjihlib.hardware import (  # noqa: E402,F401
    ISA_INTEREST, MLIR_PIPELINES, PJRT_TARGETS, add_hw_actions, cmd_hw,
    collect_hardware_profile, cores_to_bitmask, parse_caches,
    parse_core_list, parse_cpu_flags, parse_numa_nodes, recommend_hardware,
)


def build_parser():
    p = argparse.ArgumentParser(
        prog="hw_orchestrator",
        description="Hardware topology, affinity, LLVM/MCA, MLIR/PJRT and "
        "firmware for Tawjih (the same as: tawjih hw).")
    p.add_argument("-p", "--project", default=".",
                   help="Tawjih project directory")
    add_hw_actions(p.add_subparsers(dest="hw_action", required=True),
                   fn_key="func")
    return p


def main(argv=None):
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        return args.func(args)
    except Die:
        return 1
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 1


__all__ = [
    "ISA_INTEREST", "MLIR_PIPELINES", "PJRT_TARGETS", "build_parser", "cmd_hw",
    "collect_hardware_profile", "cores_to_bitmask", "main", "parse_caches",
    "parse_core_list", "parse_cpu_flags", "parse_numa_nodes",
    "recommend_hardware",
]

if __name__ == "__main__":
    sys.exit(main())
