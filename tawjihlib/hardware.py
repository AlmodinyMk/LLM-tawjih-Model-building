"""Hardware topology probe, CPU core bitmasks, flags and NUMA parsing.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

from .core import Store, die
from .providers import POLICY_FILE, load_policy

HW_SCHEMA = {
    "version": 1,
    "required": ["os", "arch", "cpu", "memory", "numa", "gpus"],
}


def parse_core_list(spec):
    """Parse a CPU core range string like '0-3,8,10-11' into sorted unique ints."""
    if spec is None:
        return []
    text = str(spec).strip()
    if not text:
        return []
    cores = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            try:
                lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
            except ValueError as e:
                raise ValueError("invalid core range: %s" % part) from e
            if lo < 0 or hi < lo:
                raise ValueError("invalid core range bounds: %s" % part)
            cores.update(range(lo, hi + 1))
        else:
            try:
                val = int(part)
            except ValueError as e:
                raise ValueError("invalid core id: %s" % part) from e
            if val < 0:
                raise ValueError("negative core id: %s" % part)
            cores.add(val)
    return sorted(cores)


def cores_to_bitmask(cores):
    """Convert an iterable of core indices (or range string) into a hex bitmask."""
    if isinstance(cores, str):
        cores = parse_core_list(cores)
    mask = 0
    for c in cores:
        idx = int(c)
        if idx < 0:
            raise ValueError("negative core index: %d" % idx)
        mask |= 1 << idx
    return "0x%x" % mask


def parse_cpu_flags(raw):
    """Extract normalized lowercase CPU feature flags from /proc/cpuinfo or lscpu text."""
    if not raw:
        return []
    flags = set()
    for line in str(raw).splitlines():
        low = line.strip()
        if ":" in low and re.match(r"^(flags|features)\s*:", low, re.I):
            _, rhs = low.split(":", 1)
            for tok in rhs.split():
                flags.add(tok.strip().lower())
    if not flags:
        for tok in str(raw).split():
            cleaned = tok.strip().lower()
            if re.fullmatch(r"[a-z0-9_.\-]+", cleaned):
                flags.add(cleaned)
    return sorted(flags)


def parse_numa_nodes(raw):
    """Parse NUMA node CPU mappings from lscpu or sysfs-style text."""
    nodes = {}
    if not raw:
        return nodes
    for line in str(raw).splitlines():
        m = re.search(r"NUMA\s+node(\d+)\s+CPU\(s\)\s*:\s*(.+)", line, re.I)
        if not m:
            m = re.match(r"^\s*node(\d+)\s*:\s*(.+)$", line, re.I)
        if m:
            nid = int(m.group(1))
            nodes[nid] = parse_core_list(m.group(2))
    return nodes


def _probe_memory_bytes():
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages * page_size)
        except (ValueError, OSError):
            pass
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys)
        except Exception:
            pass
    return 0


def _probe_cpu_info():
    logical = os.cpu_count() or 1
    model = platform.processor() or platform.machine() or "unknown"
    flags = []
    numa = {}

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            txt = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            for line in txt.splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    model = line.split(":", 1)[1].strip()
                    break
            flags = parse_cpu_flags(txt)
        except OSError:
            pass

    if shutil.which("lscpu"):
        try:
            res = subprocess.run(
                ["lscpu"], capture_output=True, text=True, timeout=3, check=False
            )
            if res.returncode == 0 and res.stdout:
                numa = parse_numa_nodes(res.stdout)
                if not flags:
                    flags = parse_cpu_flags(res.stdout)
                for line in res.stdout.splitlines():
                    if line.lower().startswith("model name:") and model in ("", "unknown"):
                        model = line.split(":", 1)[1].strip()
        except Exception:
            pass

    if not numa:
        numa = {0: list(range(logical))}

    return {
        "model": model,
        "logical_cores": logical,
        "bitmask": cores_to_bitmask(range(logical)),
        "flags": flags,
        "numa": numa,
    }


def _probe_gpus():
    gpus = []
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            res = subprocess.run(
                [
                    smi,
                    "--query-gpu=index,name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 4:
                        gpus.append({
                            "index": int(parts[0]),
                            "name": parts[1],
                            "memory_total_mb": int(float(parts[2])),
                            "memory_free_mb": int(float(parts[3])),
                        })
        except Exception:
            pass
    return gpus


def probe_system():
    """Return a structured hardware topology dictionary matching HW_SCHEMA."""
    cpu = _probe_cpu_info()
    total_mem = _probe_memory_bytes()
    return {
        "schema_version": HW_SCHEMA["version"],
        "os": platform.system().lower(),
        "release": platform.release(),
        "arch": platform.machine().lower() or "unknown",
        "cpu": {
            "model": cpu["model"],
            "logical_cores": cpu["logical_cores"],
            "bitmask": cpu["bitmask"],
            "flags": cpu["flags"],
        },
        "memory": {
            "total_bytes": total_mem,
            "total_mb": round(total_mem / (1024 * 1024), 1) if total_mem else 0.0,
        },
        "numa": {str(k): v for k, v in cpu["numa"].items()},
        "gpus": _probe_gpus(),
    }


def cmd_hardware(a):
    """Inspect host hardware topology, compute core bitmasks, or apply affinity."""
    st = Store(a.project)
    act = getattr(a, "action", "probe") or "probe"
    if act == "probe":
        info = probe_system()
        if getattr(a, "json", False):
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            print("OS:      %s (%s)" % (info["os"], info["arch"]))
            print("CPU:     %s (%d cores, mask %s)" % (
                info["cpu"]["model"], info["cpu"]["logical_cores"], info["cpu"]["bitmask"]
            ))
            print("Memory:  %.1f MB" % info["memory"]["total_mb"])
            print("NUMA:    %d node(s)" % len(info["numa"]))
            print("GPUs:    %d detected" % len(info["gpus"]))
        return 0

    if act == "mask":
        spec = getattr(a, "cores", "") or ""
        if not spec:
            die("give --cores RANGE (e.g. 0-3,8)")
        try:
            cores = parse_core_list(spec)
            mask = cores_to_bitmask(cores)
        except ValueError as e:
            die(str(e))
        if getattr(a, "json", False):
            print(json.dumps({"cores": cores, "bitmask": mask}))
        else:
            print("cores: %s -> %s" % (",".join(str(c) for c in cores), mask))
        return 0

    if act == "bind":
        pol = load_policy(st.root)
        if not pol.get("allow_hardware_control", False):
            die("the project's policy (%s) does not allow hardware control" % POLICY_FILE)
        spec = getattr(a, "cores", "") or ""
        try:
            cores = parse_core_list(spec)
        except ValueError as e:
            die(str(e))
        if not cores:
            die("give --cores RANGE to bind")
        if hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, set(cores))
            except OSError as e:
                die("failed to set CPU affinity: %s" % e)
        print("bound to cores: %s (mask %s)" % (
            ",".join(str(c) for c in cores), cores_to_bitmask(cores)
        ))
        return 0

    die("unknown hardware action: %s" % act)


def add_hardware_parsers(sub):
    s = sub.add_parser(
        "hardware",
        aliases=["hw"],
        help="probe CPU, NUMA, memory and GPU topology or compute core bitmasks",
    )
    s.add_argument(
        "action",
        nargs="?",
        default="probe",
        choices=["probe", "mask", "bind"],
        help="probe topology (default), compute core bitmask, or bind affinity",
    )
    s.add_argument("--cores", help="core list or range (e.g. 0-3,8)")
    s.add_argument("--json", action="store_true", help="output as JSON")
    s.set_defaults(fn=cmd_hardware)


__all__ = [
    "HW_SCHEMA",
    "add_hardware_parsers",
    "cmd_hardware",
    "cores_to_bitmask",
    "parse_core_list",
    "parse_cpu_flags",
    "parse_numa_nodes",
    "probe_system",
]
