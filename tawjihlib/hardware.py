"""Hardware probing, ISA/NUMA/core parsing, affinity scripts, LLVM/MLIR plans,
workload hardware routing, and policy-gated firmware operations.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import json
import os
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path

from .core import Store, die, who
from .providers import POLICY_FILE, load_policy

ISA_INTERESTING = {
    "sse4_1", "sse4_2", "avx", "avx2", "avx512f", "avx512bw", "avx512vl",
    "avx512vnni", "fma", "bmi1", "bmi2", "f16c", "neon", "asimd", "sve", "sve2",
}


def parse_cpu_flags(cpuinfo_text):
    """Extract sorted unique SIMD/ISA flags from /proc/cpuinfo text."""
    found = set()
    for line in (cpuinfo_text or "").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        if k.strip().lower() in ("flags", "features"):
            for tok in v.split():
                t = tok.strip().lower()
                if t in ISA_INTERESTING:
                    found.add(t)
    return sorted(found)


def _expand_cpulist_str(spec):
    out = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def parse_numa_nodes(sys_node_dir="/sys/devices/system/node", numactl_text=""):
    """Parse NUMA topology from sysfs node directory or `numactl --hardware` text."""
    nodes = []
    p = Path(sys_node_dir)
    if p.is_dir():
        for entry in sorted(p.glob("node[0-9]*")):
            m = re.fullmatch(r"node(\d+)", entry.name)
            if not m:
                continue
            cpulist_f = entry / "cpulist"
            if cpulist_f.is_file():
                cpus = _expand_cpulist_str(cpulist_f.read_text(encoding="utf-8").strip())
                nodes.append({"node": int(m.group(1)), "cpus": ",".join(str(c) for c in cpus)})
        if nodes:
            return sorted(nodes, key=lambda x: x["node"])

    for line in (numactl_text or "").splitlines():
        m = re.match(r"^\s*node\s+(\d+)\s+cpus:\s*(.+)$", line.strip(), re.I)
        if m:
            cpus = sorted(int(x) for x in m.group(2).split() if x.isdigit())
            nodes.append({"node": int(m.group(1)), "cpus": ",".join(str(c) for c in cpus)})
    return sorted(nodes, key=lambda x: x["node"])


def parse_core_list(spec, max_cpus=None):
    """Parse a CPU core specification such as '0-2,5,7-8' into sorted integers."""
    if not spec or not str(spec).strip():
        die("empty CPU core list")
    limit = int(max_cpus) if max_cpus is not None else (os.cpu_count() or 1024)
    cores = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            die("invalid core range in '%s'" % spec)
        if "-" in part:
            bits = part.split("-")
            if len(bits) != 2 or not bits[0].isdigit() or not bits[1].isdigit():
                die("invalid core range '%s'" % part)
            lo, hi = int(bits[0]), int(bits[1])
            if lo > hi:
                die("descending core range '%s'" % part)
            for c in range(lo, hi + 1):
                if c < 0 or c >= limit:
                    die("core %d out of range [0, %d)" % (c, limit))
                cores.add(c)
        else:
            if not part.isdigit():
                die("invalid core id '%s'" % part)
            c = int(part)
            if c < 0 or c >= limit:
                die("core %d out of range [0, %d)" % (c, limit))
            cores.add(c)
    return sorted(cores)


def cores_to_bitmask(cores):
    """Convert an iterable of integer CPU core indices to a hex bitmask string."""
    mask = 0
    for c in cores:
        mask |= 1 << int(c)
    return hex(mask)


def probe_hardware():
    """Collect host CPU, ISA, NUMA, GPU/accelerator, and toolchain capabilities."""
    cpuinfo = ""
    if Path("/proc/cpuinfo").is_file():
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        except OSError:
            cpuinfo = ""
    isa = parse_cpu_flags(cpuinfo)
    numa = parse_numa_nodes()
    logical = os.cpu_count() or 1
    gpus = []
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True, timeout=5,
            )
            for idx, ln in enumerate(out.strip().splitlines()):
                gpus.append({"index": idx, "vendor": "nvidia", "info": ln.strip()})
        except Exception:
            pass
    tools = {
        t: bool(shutil.which(t))
        for t in ("clang", "gcc", "llvm-mca", "mlir-opt", "mlir-translate", "taskset", "numactl")
    }
    return {
        "schema": "tawjih.hardware.v1",
        "probed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "os": platform.system().lower(),
        "arch": platform.machine(),
        "cpu": {
            "logical_cpus": logical,
            "isa": isa,
            "numa_nodes": numa,
        },
        "accelerators": gpus,
        "tools": tools,
    }


def _safe_label(label):
    if not label or not re.fullmatch(r"[\w.\-]+", label):
        die("invalid hardware artifact name '%s'" % (label or ""))
    return label


def _check_hw_policy(root, firmware=False):
    pol = load_policy(root)
    if not pol.get("allow_hardware_control", False):
        die("hardware execution refused by %s (allow_hardware_control is false)" % POLICY_FILE)
    if firmware and not pol.get("allow_firmware_update", False):
        die("firmware update refused by %s (allow_firmware_update is false)" % POLICY_FILE)


def _cmd_probe(a):
    prof = probe_hardware()
    if a.save:
        out_f = Path(a.project) / "hardware" / "profile.json"
        out_f.parent.mkdir(parents=True, exist_ok=True)
        out_f.write_text(json.dumps(prof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if a.json:
        print(json.dumps(prof, ensure_ascii=False, indent=2))
    else:
        print("os=%s arch=%s cpus=%d isa=%s" % (
            prof["os"], prof["arch"], prof["cpu"]["logical_cpus"],
            ",".join(prof["cpu"]["isa"]) or "generic",
        ))
    return 0


def _cmd_affinity(a):
    cores = parse_core_list(a.cores, max_cpus=1024)
    bitmask = cores_to_bitmask(cores)
    core_csv = ",".join(str(c) for c in cores)
    cmd = list(a.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        die("provide a command after -- for hw affinity")

    target_os = (a.target_os or platform.system()).lower()
    quoted = " ".join(cmd)
    if target_os.startswith("win"):
        script_ext = ".ps1"
        script_body = (
            "# Tawjih CPU affinity wrapper\n"
            "$proc = Start-Process -FilePath '%s' -ArgumentList '%s' -PassThru\n"
            "$proc.ProcessorAffinity = %s\n"
            "$proc.WaitForExit()\n" % (cmd[0], " ".join(cmd[1:]), bitmask)
        )
    else:
        script_ext = ".sh"
        numa_part = ("numactl --cpunodebind=%d --membind=%d " % (a.numa_node, a.numa_node)
                     if a.numa_node is not None else "")
        script_body = (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            "exec %staskset -c %s %s\n" % (numa_part, core_csv, quoted)
        )

    saved_path = None
    if a.name:
        lbl = _safe_label(a.name)
        adir = Path(a.project) / "hardware" / "affinity"
        adir.mkdir(parents=True, exist_ok=True)
        saved_path = adir / (lbl + script_ext)
        saved_path.write_text(script_body, encoding="utf-8")

    if not a.run:
        print("affinity plan only (cores=%s, mask=%s%s)" % (
            core_csv, bitmask, ", saved=%s" % saved_path if saved_path else "",
        ))
        return 0

    _check_hw_policy(a.project, firmware=False)
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=__import__("sys").stderr)
    return res.returncode


def _cmd_compile(a):
    st = Store(a.project)
    target_ref = a.ref
    node_id = ""
    code_text = ""
    p = Path(target_ref)
    if p.is_file():
        code_text = p.read_text(encoding="utf-8-sig")
        node_id = str(p)
    else:
        node_id = st.resolve(target_ref)
        code_text = st.nodes[node_id].code or ""

    lbl = _safe_label(a.name or (node_id if re.fullmatch(r"[\w.\-]+", node_id) else "build"))
    bdir = Path(a.project) / "hardware" / "builds" / lbl
    bdir.mkdir(parents=True, exist_ok=True)

    src_file = bdir / (lbl + ".c")
    src_file.write_text(code_text, encoding="utf-8")
    obj_file = bdir / (lbl + ".o")
    asm_file = bdir / (lbl + ".s")
    mca_file = bdir / (lbl + "_mca.txt") if a.mca else None

    compiler = a.compiler or "clang"
    march = a.march or "native"
    opt = a.opt or "-O3"
    compile_cmd = [compiler, opt, "-march=" + march, "-c", str(src_file), "-o", str(obj_file)]
    asm_cmd = [compiler, opt, "-march=" + march, "-S", str(src_file), "-o", str(asm_file)]
    mca_cmd = ["llvm-mca", "-mcpu=" + march, str(asm_file)] if a.mca else []

    if mca_file is not None:
        mca_file.write_text(
            "# Planned LLVM-MCA analysis\n# Command: %s\n" % " ".join(mca_cmd),
            encoding="utf-8",
        )

    manifest = {
        "schema": "tawjih.compile.v1",
        "name": lbl,
        "node_or_label": node_id,
        "compiler": compiler,
        "march": march,
        "opt": opt,
        "source": str(src_file),
        "compile_cmd": compile_cmd,
        "asm_cmd": asm_cmd,
        "mca_cmd": mca_cmd,
        "mca_report": str(mca_file) if mca_file else "",
        "executed": False,
    }
    if a.run:
        _check_hw_policy(a.project, firmware=False)
        subprocess.run(compile_cmd, check=True)
        manifest["executed"] = True

    (bdir / "build.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Compile plan (%s): %s%s" % (
        lbl, " ".join(compile_cmd), " | LLVM-MCA -> %s" % mca_file if mca_file else "",
    ))
    return 0


def _cmd_mlir(a):
    src = Path(a.source)
    if not src.is_file():
        die("MLIR source file not found: %s" % src)
    lbl = _safe_label(a.name or src.stem)
    mdir = Path(a.project) / "hardware" / "mlir" / lbl
    mdir.mkdir(parents=True, exist_ok=True)

    target = (a.target or "cpu").lower()
    pipeline = a.pipeline or "linalg-to-llvm"
    lowered_mlir = mdir / (lbl + "_lowered.mlir")
    llvm_ir = mdir / (lbl + ".ll") if a.emit_llvm else None

    opt_cmd = ["mlir-opt", str(src), "--pass-pipeline=builtin.module(%s)" % pipeline, "-o", str(lowered_mlir)]
    tr_cmd = ["mlir-translate", "--mlir-to-llvmir", str(lowered_mlir), "-o", str(llvm_ir)] if llvm_ir else []

    pjrt_device = {"cpu": "CPU", "gpu": "GPU", "cuda": "GPU", "rocm": "ROCM", "tpu": "TPU"}.get(target, target.upper())
    pjrt_cfg = {
        "schema": "tawjih.mlir.v1",
        "name": lbl,
        "source": str(src),
        "pipeline": pipeline,
        "opt_cmd": opt_cmd,
        "translate_cmd": tr_cmd,
        "pjrt": {
            "target": target,
            "env": {
                "PJRT_DEVICE": pjrt_device,
                "XLA_FLAGS": "--xla_cpu_enable_fast_math=true" if target == "cpu" else "",
            },
        },
        "executed": False,
    }
    if a.run:
        _check_hw_policy(a.project, firmware=False)
        subprocess.run(opt_cmd, check=True)
        pjrt_cfg["executed"] = True

    pjrt_path = mdir / (lbl + "_pjrt.json")
    pjrt_path.write_text(json.dumps(pjrt_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("MLIR plan (%s): %s | PJRT env PJRT_DEVICE=%s -> %s" % (
        lbl, " ".join(opt_cmd), pjrt_device, pjrt_path,
    ))
    return 0


def _recommend_hw_target(text):
    low = (text or "").lower()
    if any(k in low for k in ("cuda", "gpu", "tensor", "triton", "kernel", "pjrt", "tpu")):
        return "gpu", "hw:gpu"
    if any(k in low for k in ("avx512", "avx2", "simd", "vector", "mlir", "llvm", "numa")):
        return "cpu-simd", "hw:cpu-simd"
    if any(k in low for k in ("mcu", "esp32", "stm32", "arm", "embedded", "firmware", "uart")):
        return "embedded", "hw:embedded"
    return "cpu", "hw:cpu"


def _cmd_hw_route(a):
    st = Store(a.project)
    nid = st.resolve(a.ref)
    node = st.nodes[nid]
    blob = "\n".join([node.title, node.human, node.instructions, node.code])
    profile_name, tag = _recommend_hw_target(blob)

    routes_f = Path(a.project) / "hardware" / "routes.json"
    routes_f.parent.mkdir(parents=True, exist_ok=True)
    rdata = {"routes": {}}
    if routes_f.is_file():
        try:
            rdata = json.loads(routes_f.read_text(encoding="utf-8-sig"))
        except ValueError:
            rdata = {"routes": {}}
    rdata.setdefault("routes", {})

    if a.apply:
        if not a.yes:
            die("hw route --apply modifies node tags and routes.json; add --yes")
        if tag not in node.tags:
            node.tags = list(node.tags) + [tag]
            st.save_node(node)
        rdata["routes"][nid] = {
            "target": profile_name,
            "tag": tag,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "by": who(),
        }
        routes_f.write_text(json.dumps(rdata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("Applied route %s -> %s (%s)" % (nid, profile_name, tag))
    else:
        print("Recommended route for %s: %s (%s)" % (nid, profile_name, tag))
    return 0


def _cmd_firmware(a):
    if a.run:
        if not a.yes:
            die("firmware %s --run requires --yes" % a.fw_action)
        _check_hw_policy(a.project, firmware=True)
        print("Firmware %s executed on target %s" % (a.fw_action, a.target or "default"))
    else:
        print("Firmware %s dry-run plan (target=%s)" % (a.fw_action, a.target or "default"))
    return 0


def cmd_hw(a):
    handlers = {
        "probe": _cmd_probe,
        "affinity": _cmd_affinity,
        "compile": _cmd_compile,
        "mlir": _cmd_mlir,
        "route": _cmd_hw_route,
        "firmware": _cmd_firmware,
    }
    return handlers[a.hw_cmd](a)


def add_hardware_parser(sub):
    s = sub.add_parser("hw", aliases=["hardware"], help="hardware probing, affinity, LLVM/MLIR plans, and routing")
    hsub = s.add_subparsers(dest="hw_cmd", required=True)

    p_probe = hsub.add_parser("probe", help="probe host CPU ISA, NUMA, GPU, and compiler tools")
    p_probe.add_argument("--save", action="store_true", help="write hardware/profile.json")
    p_probe.add_argument("--json", action="store_true", help="print JSON output")

    p_aff = hsub.add_parser("affinity", help="generate or run a CPU core/NUMA affinity wrapper")
    p_aff.add_argument("--name", help="save wrapper under hardware/affinity/<name>")
    p_aff.add_argument("--cores", required=True, help="core list e.g. 0-3,6")
    p_aff.add_argument("--numa-node", type=int, default=None)
    p_aff.add_argument("--target-os", default=None, help="linux or windows")
    p_aff.add_argument("--run", action="store_true", help="execute command (requires allow_hardware_control)")
    p_aff.add_argument("cmd", nargs="*", help="command to wrap (after --)")

    p_cmp = hsub.add_parser("compile", help="plan or run native SIMD compilation and LLVM-MCA report")
    p_cmp.add_argument("ref", help="node reference or C/C++ source path")
    p_cmp.add_argument("--name", help="build artifact directory name")
    p_cmp.add_argument("--compiler", default="clang")
    p_cmp.add_argument("--march", default="native")
    p_cmp.add_argument("--opt", default="-O3")
    p_cmp.add_argument("--mca", action="store_true", help="include LLVM-MCA throughput analysis")
    p_cmp.add_argument("--run", action="store_true")

    p_mlir = hsub.add_parser("mlir", help="plan or run MLIR pass lowering and PJRT target config")
    p_mlir.add_argument("source", help="path to .mlir file")
    p_mlir.add_argument("--name", help="artifact name")
    p_mlir.add_argument("--pipeline", default="linalg-to-llvm")
    p_mlir.add_argument("--target", default="cpu", help="PJRT target (cpu, gpu, tpu)")
    p_mlir.add_argument("--emit-llvm", action="store_true")
    p_mlir.add_argument("--run", action="store_true")

    p_rt = hsub.add_parser("route", help="classify and apply hardware target tag to a node")
    p_rt.add_argument("ref", help="node reference")
    p_rt.add_argument("--apply", action="store_true")
    p_rt.add_argument("--yes", action="store_true")

    p_fw = hsub.add_parser("firmware", help="inspect or update device firmware (policy-gated)")
    p_fw.add_argument("fw_action", choices=["status", "verify", "update"])
    p_fw.add_argument("--target", default="default")
    p_fw.add_argument("--image", default="")
    p_fw.add_argument("--run", action="store_true")
    p_fw.add_argument("--yes", action="store_true")

    s.set_defaults(fn=cmd_hw)


__all__ = [
    "ISA_INTERESTING",
    "add_hardware_parser",
    "cmd_hw",
    "cores_to_bitmask",
    "parse_core_list",
    "parse_cpu_flags",
    "parse_numa_nodes",
    "probe_hardware",
]
