"""tawjih hw: the computer's hardware for a project's files.

Probe the processor (instruction sets, caches, NUMA nodes), memory, GPUs and
toolchains; plan or run a command bound to cores and NUMA nodes; compile a
file's code side with Clang or GCC and analyse it with LLVM-MCA; lower MLIR
and write a PJRT configuration; match a file to the hardware; check or apply
firmware updates through fwupd; read the firmware (BIOS or UEFI, the board,
Secure Boot, the TPM, the boot entries) and explain each reading, never
writing to it; read temperatures, power and fans; estimate the GPU memory a
model needs and which GPUs it fits on; place a model on GPUs, a NUMA node
and cores by a strategy (plan); measure settings for a command against each
other and keep the one that is faster (bench); report all of it as
Markdown, CSV or JSON. AMD and Intel GPUs are read from the kernel.

Everything is a plan first, written under hardware/; --run executes. Running
needs the policy's allow_code; binding processes also allow_hardware_control,
and firmware allow_firmware_update (both off by default).

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import argparse
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .core import NAME_RE, Store, __version__, die, inside, who
from .providers import POLICY_FILE, load_policy
from .runtimes import (
    allowed as runtime_allowed,
    get as get_runtime,
    make_job,
    plan as job_plan,
    record as job_record,
    submit as submit_job,
)
from .serving import _note
from .monitor import System, fmt_bytes, gpu_model
from .arch import TAG as ARCH_TAG, count as arch_count, spec_of
from .sysinfo import (
    estimate_vram, explain_firmware, fit_gpus, gib, judge_sensors,
    parse_count, read_drm_gpus, read_firmware, read_gpus, read_hwmon,
    read_sensors,
)
from .hwplan import (
    STRATEGIES, bench_compare, bench_order, bench_summary,
    parse_candidate, plan_resources, report_csv, report_markdown,
)

ISA_INTEREST = (
    "sse4_2", "avx", "avx2", "fma", "f16c", "bmi1", "bmi2",
    "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512_bf16",
    "amx_tile", "amx_int8", "amx_bf16", "neon", "asimd", "sve", "sve2",
)

MLIR_PIPELINES = {
    "default": (
        "--canonicalize --cse --loop-invariant-code-motion "
        "--convert-scf-to-cf --convert-arith-to-llvm --convert-func-to-llvm "
        "--reconcile-unrealized-casts"
    ),
    "linalg-to-llvm": (
        "--convert-linalg-to-loops --lower-affine --convert-scf-to-cf "
        "--convert-arith-to-llvm --convert-memref-to-llvm "
        "--convert-func-to-llvm --reconcile-unrealized-casts"
    ),
    "gpu": (
        "--gpu-kernel-outlining --pass-pipeline=builtin.module("
        "gpu.module(strip-debuginfo,convert-gpu-to-nvvm),"
        "gpu-to-llvm,reconcile-unrealized-casts)"
    ),
    "xla": (
        "--xla-legalize-tf --mhlo-legalize-to-linalg "
        "--convert-linalg-to-loops --convert-scf-to-cf "
        "--convert-func-to-llvm --reconcile-unrealized-casts"
    ),
}

PJRT_TARGETS = {
    "cpu": {"PJRT_DEVICE": "CPU", "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=true"},
    "cuda": {"PJRT_DEVICE": "GPU", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=true"},
    "rocm": {"PJRT_DEVICE": "ROCM", "XLA_FLAGS": "--xla_gpu_autotune_level=2"},
    "tpu": {"PJRT_DEVICE": "TPU", "XLA_FLAGS": ""},
}


# ------------------------------------------------------------------ helpers
def _check_name(name, label="name"):
    if not isinstance(name, str) or not re.fullmatch(NAME_RE, name):
        die("%s may contain only letters, digits, '_' and '-'" % label)
    return name


def _require_code_policy(root):
    pol = load_policy(root)
    allow = pol.get("allow_code")
    if allow is False or str(allow).strip().lower() in ("false", "no", "none", "0"):
        die("the project's policy forbids running code or compilers "
            "(allow_code is disabled in tawjih.policy.json)")


def _require_policy(root, key, what):
    """Stop unless the project's policy turns KEY on (it is off by
    default): hardware control and firmware are not code steps."""
    if load_policy(root).get(key) is not True:
        die("the project's policy does not allow %s: set %s to true in %s "
            "(tawjih policy set --%s true --yes)" % (
                what, key, POLICY_FILE, key.replace("_", "-")))


def _hw_dir(root):
    return Path(root) / "hardware"


def _which(override, *candidates):
    if override:
        p = Path(override)
        if p.is_file():
            return str(p.resolve())
        found = shutil.which(override)
        if found:
            return found
        die("tool '%s' was not found" % override)
    for c in candidates:
        found = shutil.which(c)
        if found:
            return found
    return None


def _run_argv(argv, cwd=None, stdin_text=None, timeout=120):
    try:
        r = subprocess.run(
            [str(x) for x in argv],
            cwd=cwd,
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=None if stdin_text is not None else subprocess.DEVNULL,
        )
        return r.returncode, r.stdout or "", r.stderr or ""
    except OSError as e:
        return 127, "", str(e)
    except subprocess.TimeoutExpired:
        return 124, "", "command timed out after %ds" % timeout


# ----------------------------------------------------------------- topology
def parse_cpu_flags(cpuinfo_text):
    """Extract sorted relevant ISA flags from /proc/cpuinfo text."""
    found = set()
    for line in cpuinfo_text.splitlines():
        low = line.lower()
        if low.startswith("flags") or low.startswith("features"):
            _, _, rest = line.partition(":")
            tokens = {t.strip().lower() for t in rest.split()}
            for isa in ISA_INTEREST:
                if isa in tokens:
                    found.add(isa)
    return sorted(found)


def parse_numa_nodes(sys_node_dir="/sys/devices/system/node", numactl_text=""):
    """Discover NUMA nodes and their CPU lists from sysfs or numactl output."""
    nodes = {}
    base = Path(sys_node_dir)
    if base.is_dir():
        for entry in sorted(base.iterdir()):
            m = re.fullmatch(r"node(\d+)", entry.name)
            if not m:
                continue
            nid = int(m.group(1))
            cpulist_f = entry / "cpulist"
            cpus = cpulist_f.read_text(encoding="utf-8", errors="replace").strip() \
                if cpulist_f.is_file() else ""
            nodes[nid] = {"node": nid, "cpus": cpus}
    if not nodes and numactl_text:
        for line in numactl_text.splitlines():
            m = re.match(r"node\s+(\d+)\s+cpus:\s*(.*)", line.strip())
            if m:
                nid = int(m.group(1))
                cpus = ",".join(m.group(2).split())
                nodes[nid] = {"node": nid, "cpus": cpus}
    return [nodes[k] for k in sorted(nodes)]


def parse_caches(sys_cpu_dir="/sys/devices/system/cpu/cpu0/cache"):
    """Read L1/L2/L3 cache hierarchy on Linux sysfs if available."""
    base = Path(sys_cpu_dir)
    if not base.is_dir():
        return []
    caches = []
    for idx in sorted(base.glob("index*")):
        try:
            lvl = (idx / "level").read_text(encoding="utf-8").strip()
            ctype = (idx / "type").read_text(encoding="utf-8").strip()
            size = (idx / "size").read_text(encoding="utf-8").strip()
            caches.append({"level": int(lvl), "type": ctype, "size": size})
        except (OSError, ValueError):
            continue
    return caches


def parse_core_list(spec, max_cpus=None):
    """Parse '0-3,6,8-9' into a sorted unique list of integer core IDs."""
    if not spec or not str(spec).strip():
        die("empty core specification")
    cores = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, sep, b = part.partition("-")
            if not (a.isdigit() and b.isdigit()):
                die("invalid core range '%s'" % part)
            lo, hi = int(a), int(b)
            if lo > hi:
                die("invalid core range '%s' (start > end)" % part)
            cores.update(range(lo, hi + 1))
        else:
            if not part.isdigit():
                die("invalid core id '%s'" % part)
            cores.add(int(part))
    if not cores:
        die("no valid cores parsed from '%s'" % spec)
    ordered = sorted(cores)
    if max_cpus is not None and ordered[-1] >= max_cpus:
        die("core %d is out of range (system has %d logical CPUs: 0..%d)"
            % (ordered[-1], max_cpus, max_cpus - 1))
    return ordered


def cores_to_bitmask(cores):
    """Convert a list of logical core IDs into a hexadecimal bitmask."""
    mask = 0
    for c in cores:
        mask |= (1 << int(c))
    return hex(mask)


def collect_hardware_profile(root, deep=False, cpuinfo_path="/proc/cpuinfo",
                             sys_node_dir="/sys/devices/system/node"):
    """Assemble a complete hardware + compiler/runtime capability snapshot."""
    sysm = System(root)
    sample = sysm.sample()
    cpuinfo_text = ""
    p_cpu = Path(cpuinfo_path)
    if p_cpu.is_file():
        cpuinfo_text = p_cpu.read_text(encoding="utf-8", errors="replace")

    numactl_text = ""
    numactl_bin = shutil.which("numactl")
    if deep and numactl_bin:
        code, out, _ = _run_argv([numactl_bin, "--hardware"], timeout=10)
        if code == 0:
            numactl_text = out

    hwloc_summary = []
    hwloc_bin = shutil.which("hwloc-info") or shutil.which("lstopo-no-graphics")
    if deep and hwloc_bin:
        args = [hwloc_bin, "--objects"] if hwloc_bin.endswith("hwloc-info") \
            else [hwloc_bin, "--of", "console"]
        code, out, _ = _run_argv(args, timeout=10)
        if code == 0:
            hwloc_summary = [line.strip() for line in out.splitlines()
                             if line.strip()][:24]

    tools = {
        "hwloc": shutil.which("hwloc-bind") or shutil.which("hwloc-info"),
        "numactl": numactl_bin,
        "cpuid": shutil.which("cpuid"),
        "clang": shutil.which("clang"),
        "gcc": shutil.which("gcc"),
        "llvm_mca": shutil.which("llvm-mca"),
        "mlir_opt": shutil.which("mlir-opt"),
        "mlir_translate": shutil.which("mlir-translate"),
        "nvidia_smi": shutil.which("nvidia-smi"),
    }

    gpus = []
    for g in sample.get("gpu") or []:
        if g.get("vendor", "nvidia") != "nvidia":
            continue                    # AMD and Intel: read below
        gpus.append({
            "index": g["index"],
            "name": g["name"],
            "model": gpu_model(g["name"]),
            "total_bytes": int(g["total"]),
            "free_bytes": int(g["free"]),
            "free_mib": int(g["free"] // (2 ** 20)),
            "vendor": "nvidia",
        })
    if os.name != "nt":
        for g in read_drm_gpus():
            gpus.append({
                "index": g["index"], "name": g["name"], "model": g["name"],
                "total_bytes": g["total"], "free_bytes": g["free"],
                "free_mib": int(g["free"] // 2 ** 20) if g["free"] is not None
                else None, "vendor": g["vendor"]})

    mem = sample.get("mem") or {}
    return {
        "schema": "tawjih.hardware.v1",
        "tawjih_version": __version__,
        "collected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "by": who(),
        "os": platform.system(),
        "platform": platform.platform(),
        "arch": platform.machine(),
        "cpu": {
            "name": sample.get("name") or platform.processor() or platform.machine(),
            "logical_cpus": sample.get("count") or os.cpu_count() or 1,
            "isa": parse_cpu_flags(cpuinfo_text),
            "caches": parse_caches(),
        },
        "memory": {
            "total_bytes": mem.get("total"),
            "avail_bytes": mem.get("avail"),
            "swap_total_bytes": mem.get("swap_total"),
            "swap_used_bytes": mem.get("swap_used"),
        },
        "numa": parse_numa_nodes(sys_node_dir=sys_node_dir, numactl_text=numactl_text),
        "gpus": gpus,
        "tools": tools,
        "hwloc_topology": hwloc_summary,
    }


# --------------------------------------------------------------- subcommands
def _hw_probe(a):
    prof = collect_hardware_profile(a.project, deep=a.deep)
    if a.save:
        out_f = _hw_dir(a.project) / "profile.json"
        out_f.parent.mkdir(parents=True, exist_ok=True)
        out_f.write_text(json.dumps(prof, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    if a.json:
        print(json.dumps(prof, ensure_ascii=False, indent=2))
        return 0
    cpu = prof["cpu"]
    mem = prof["memory"]
    print("Hardware Profile (%s, %s)" % (prof["os"], prof["arch"]))
    print("  CPU:    %s (%d logical CPUs)" % (cpu["name"], cpu["logical_cpus"]))
    print("  ISA:    %s" % (", ".join(cpu["isa"]) if cpu["isa"] else "none detected"))
    if mem.get("total_bytes"):
        print("  Memory: %s total, %s available" % (
            fmt_bytes(mem["total_bytes"]), fmt_bytes(mem["avail_bytes"])))
        if mem.get("swap_total_bytes"):
            print("  Swap:   %s, %s in use" % (
                fmt_bytes(mem["swap_total_bytes"]),
                fmt_bytes(mem["swap_used_bytes"] or 0)))
        elif mem.get("swap_total_bytes") == 0:
            print("  Swap:   none")
    if prof["numa"]:
        print("  NUMA:   %s" % "; ".join(
            "node %d (CPUs %s)" % (n["node"], n["cpus"] or "?") for n in prof["numa"]))
    if prof["gpus"]:
        for g in prof["gpus"]:
            print("  GPU %d:  %s%s (%s MiB free)" % (
                g["index"], g["model"], "" if g.get("vendor", "nvidia") ==
                "nvidia" else " [%s]" % g["vendor"],
                g["free_mib"] if g["free_mib"] is not None else "?"))
    else:
        print("  GPUs:   none detected")
    avail_tools = [k for k, v in prof["tools"].items() if v]
    print("  Tools:  %s" % (", ".join(avail_tools) if avail_tools else "none on PATH"))
    if a.save:
        print("Saved: %s" % (_hw_dir(a.project) / "profile.json"))
    return 0


def affinity_argv(cores, numa, target, bind_mem=False, prefer_numactl=False,
                  is_win=None):
    """The command bound to cores and a NUMA node: (argv, the tool used).
    hwloc-bind, else numactl, else os.sched_setaffinity; ProcessorAffinity
    on Windows."""
    max_cpus = os.cpu_count() or 1
    is_win = (os.name == "nt") if is_win is None else is_win
    target = list(target)
    mask = cores_to_bitmask(cores) if cores else None
    core_csv = ",".join(str(c) for c in cores)

    if is_win:
        ps_mask = int(mask, 16) if mask else ((1 << max_cpus) - 1)
        wrapped_cmd = [
            "powershell", "-NoProfile", "-Command",
            "$p = Start-Process -FilePath %s -ArgumentList %s -PassThru -NoNewWindow; "
            "$p.ProcessorAffinity = %d; $p.WaitForExit(); exit $p.ExitCode"
            % (
                json.dumps(target[0]),
                ",".join(json.dumps(x) for x in target[1:]) or "@()",
                ps_mask,
            ),
        ]
        tool_used = "windows-affinity"
    else:
        hwloc_bind = shutil.which("hwloc-bind")
        numactl = shutil.which("numactl")
        if hwloc_bind and not prefer_numactl:
            loc = []
            if numa is not None:
                loc.append("node:%d" % numa)
            if cores:
                loc.extend("pu:%d" % c for c in cores)
            wrapped_cmd = [hwloc_bind]
            if bind_mem:
                wrapped_cmd.append("--membind")
            wrapped_cmd.append(" ".join(loc))
            wrapped_cmd.extend(target)
            tool_used = "hwloc-bind"
        elif numactl:
            wrapped_cmd = [numactl]
            if numa is not None:
                flag = "--membind=%d" % numa if bind_mem else "--preferred=%d" % numa
                wrapped_cmd.append(flag)
            if cores:
                wrapped_cmd.append("--physcpubind=%s" % core_csv)
            wrapped_cmd.extend(target)
            tool_used = "numactl"
        else:
            # Pure Python fallback wrapper using os.sched_setaffinity on POSIX
            py_inline = (
                "import os, subprocess, sys; "
                "hasattr(os, 'sched_setaffinity') and os.sched_setaffinity(0, %r); "
                "sys.exit(subprocess.call(sys.argv[1:]))" % (set(cores),)
            )
            wrapped_cmd = [sys.executable, "-c", py_inline] + list(target)
            tool_used = "python-sched_setaffinity"

    return wrapped_cmd, tool_used


def _hw_affinity(a):
    if not a.target:
        die("affinity requires a command to wrap (e.g. affinity --cores 0-3 -- python script.py)")
    max_cpus = os.cpu_count() or 1
    cores = parse_core_list(a.cores, max_cpus=max_cpus) if a.cores else []
    if a.numa is not None and a.numa < 0:
        die("--numa must be a non-negative integer")
    if not cores and a.numa is None:
        die("specify --cores LIST and/or --numa NODE")

    is_win = (a.target_os == "windows") if a.target_os else (os.name == "nt")
    wrapped_cmd, tool_used = affinity_argv(cores, a.numa, a.target,
                                           a.bind_mem, a.prefer_numactl,
                                           is_win)
    mask = cores_to_bitmask(cores) if cores else None
    core_csv = ",".join(str(c) for c in cores)

    name = _check_name(a.name or "bind", "affinity plan name")
    adir = _hw_dir(a.project) / "affinity"
    adir.mkdir(parents=True, exist_ok=True)
    script_path = adir / ("%s.ps1" % name if is_win else "%s.sh" % name)
    if is_win:
        script_path.write_text(" ".join(wrapped_cmd) + "\n", encoding="utf-8")
    else:
        script_path.write_text(
            "#!/bin/sh\nexec %s\n" % " ".join(shlex.quote(x) for x in wrapped_cmd),
            encoding="utf-8",
        )
        try:
            script_path.chmod(0o755)
        except OSError:
            # Ignore chmod errors on filesystems that do not support POSIX permissions.
            pass

    print("Affinity plan (%s):" % tool_used)
    if cores:
        print("  Cores:   %s (mask %s)" % (core_csv, mask))
    if a.numa is not None:
        print("  NUMA:    node %d (membind=%s)" % (a.numa, bool(a.bind_mem)))
    print("  Script:  %s" % script_path)
    print("  Command: %s" % " ".join(shlex.quote(x) for x in wrapped_cmd))

    if not a.run:
        print("plan only; add --run to execute")
        return 0

    _require_code_policy(a.project)
    _require_policy(a.project, "allow_hardware_control",
                    "binding processes to cores and NUMA nodes")
    _note(a.project, "hw affinity --run", name, cores=core_csv or None,
          numa=a.numa)
    code, out, err = _run_argv(wrapped_cmd, cwd=a.project)
    if out:
        print(out, end="")
    if err:
        print(err, end="", file=sys.stderr)
    return code


def _resolve_compile_source(root, spec, bdir):
    """Resolve either a file path or a Tawjih node ref (extracting its code side)."""
    p = Path(spec)
    if not p.is_absolute():
        cand = Path(root) / p
        if cand.is_file():
            return cand.resolve(), spec
    if p.is_file():
        return p.resolve(), p.stem
    st = Store(root)
    nid = st.resolve(spec)
    node = st.nodes[nid]
    if not node.code.strip():
        die("file %s (%s) has an empty code side" % (nid, node.title))
    extracted = bdir / ("%s_code.c" % nid)
    extracted.write_text(node.code.strip() + "\n", encoding="utf-8")
    return extracted, nid


def _hw_compile(a):
    root = Path(a.project)
    bname = _check_name(a.name or "kernel", "build name")
    bdir = inside(_hw_dir(root) / "builds", bname)
    bdir.mkdir(parents=True, exist_ok=True)

    src_path, label = _resolve_compile_source(root, a.source, bdir)
    compiler = _which(a.compiler, a.toolchain, "clang", "gcc")
    if not compiler and a.run:
        die("no C/C++ compiler found (install clang/gcc or pass --compiler)")
    compiler_cmd = compiler or a.toolchain

    opt = a.opt
    if opt not in ("O0", "O1", "O2", "O3", "Ofast", "Os", "Oz"):
        die("invalid optimization level '%s'" % opt)

    out_bin = Path(a.output) if a.output else (
        bdir / ("%s.exe" % bname if os.name == "nt" else bname)
    )
    if not out_bin.is_absolute():
        out_bin = (root / out_bin).resolve()
    out_bin.parent.mkdir(parents=True, exist_ok=True)

    extra_flags = shlex.split(a.flags) if a.flags else []
    base_flags = ["-%s" % opt, "-march=%s" % a.march, "-mtune=%s" % a.march] + extra_flags
    compile_argv = [compiler_cmd, str(src_path)] + base_flags + ["-o", str(out_bin)]

    asm_path = bdir / ("%s.s" % bname)
    mca_report = bdir / ("%s_mca.txt" % bname)
    asm_argv = [compiler_cmd, str(src_path)] + base_flags + ["-S", "-o", str(asm_path)]

    mca_bin = _which(a.llvm_mca, "llvm-mca") if a.mca else None
    if a.mca and a.run and not mca_bin:
        die("llvm-mca was not found (install LLVM or pass --llvm-mca)")
    mca_argv = None
    if a.mca:
        mca_cmd = mca_bin or "llvm-mca"
        mca_argv = [mca_cmd, "-mcpu=%s" % a.mcpu, "-timeline", "-bottleneck-analysis", str(asm_path)]

    manifest = {
        "name": bname,
        "source": str(src_path),
        "node_or_label": label,
        "compiler": compiler_cmd,
        "flags": base_flags,
        "output": str(out_bin),
        "asm": str(asm_path) if a.mca else None,
        "mca_report": str(mca_report) if a.mca else None,
        "compile_command": compile_argv,
        "mca_command": mca_argv,
    }
    (bdir / "build.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("Compile plan (%s -> %s):" % (label, out_bin.name))
    print("  Build dir: %s" % bdir)
    print("  Command:   %s" % " ".join(shlex.quote(x) for x in compile_argv))
    if mca_argv:
        print("  Assembly:  %s" % " ".join(shlex.quote(x) for x in asm_argv))
        print("  LLVM-MCA:  %s > %s" % (
            " ".join(shlex.quote(x) for x in mca_argv), mca_report.name))

    if not a.run:
        print("plan only; add --run to execute")
        return 0

    _require_code_policy(root)
    rt_name, rt_cfg = get_runtime(a.runtime)
    runtime_allowed(root, rt_name, rt_cfg, a.yes)

    steps = [" ".join(shlex.quote(x) for x in compile_argv)]
    if mca_argv:
        steps.append(" ".join(shlex.quote(x) for x in asm_argv))
        steps.append("%s > %s" % (
            " ".join(shlex.quote(x) for x in mca_argv),
            shlex.quote(str(mca_report)),
        ))
    driver_py = (
        "import subprocess, sys\n"
        "cmds = %r\n"
        "for c in cmds:\n"
        "    r = subprocess.run(c, shell=True)\n"
        "    if r.returncode != 0:\n"
        "        sys.exit(r.returncode)\n"
    ) % ([compile_argv] + ([asm_argv] if mca_argv else []),)

    if mca_argv:
        driver_py = (
            "import subprocess, sys\n"
            "for c in %r:\n"
            "    r = subprocess.run(c)\n"
            "    if r.returncode != 0:\n"
            "        sys.exit(r.returncode)\n"
            "with open(%r, 'w', encoding='utf-8') as out:\n"
            "    r = subprocess.run(%r, stdout=out, stderr=subprocess.STDOUT)\n"
            "    sys.exit(r.returncode)\n"
        ) % ([compile_argv, asm_argv], str(mca_report), mca_argv)

    jdir = make_job(
        root,
        name="compile-%s" % bname,
        runtime=rt_name,
        command=[sys.executable, "driver.py"],
        texts={"driver.py": driver_py},
        collect_to=bdir,
    )
    job_record(jdir, {"kind": "hw_compile", "build": bname})
    for line in job_plan(jdir, rt_name, rt_cfg):
        print("  Job:       %s" % line)
    rc = submit_job(root, jdir, rt_name, rt_cfg, wait=True)
    if rc != 0:
        die("compile job failed (exit %d); see %s" % (rc, jdir / "log.txt"))
    print("Compiled: %s" % out_bin)
    if mca_argv and mca_report.is_file():
        print("LLVM-MCA report: %s" % mca_report)
    return 0


def _hw_mlir(a):
    root = Path(a.project)
    mname = _check_name(a.name or "module", "mlir job name")
    mdir = inside(_hw_dir(root) / "mlir", mname)
    mdir.mkdir(parents=True, exist_ok=True)

    if a.pipeline not in MLIR_PIPELINES:
        die("unknown MLIR pipeline '%s' (choose from: %s)"
            % (a.pipeline, ", ".join(MLIR_PIPELINES)))
    if a.target not in PJRT_TARGETS:
        die("unknown PJRT target '%s' (choose from: %s)"
            % (a.target, ", ".join(PJRT_TARGETS)))

    src = Path(a.input)
    if not src.is_absolute():
        src = (root / src).resolve()
    if not src.is_file():
        die("MLIR input file '%s' does not exist" % a.input)

    mlir_opt = _which(a.mlir_opt, "mlir-opt")
    mlir_trans = _which(a.mlir_translate, "mlir-translate")
    if a.run and not mlir_opt:
        die("mlir-opt was not found (install LLVM/MLIR or pass --mlir-opt)")

    lowered_mlir = mdir / ("%s_lowered.mlir" % mname)
    llvm_ir = mdir / ("%s.ll" % mname)
    passes = shlex.split(a.passes) if a.passes else shlex.split(MLIR_PIPELINES[a.pipeline])

    opt_argv = [mlir_opt or "mlir-opt", str(src)] + passes + ["-o", str(lowered_mlir)]
    trans_argv = None
    if a.emit_llvm:
        if a.run and not mlir_trans:
            die("mlir-translate was not found (pass --mlir-translate)")
        trans_argv = [mlir_trans or "mlir-translate", "--mlir-to-llvmir",
                      str(lowered_mlir), "-o", str(llvm_ir)]

    pjrt_env = dict(PJRT_TARGETS[a.target])
    if a.pjrt_plugin:
        pjrt_env["PJRT_PLUGIN_PATH"] = str(Path(a.pjrt_plugin).resolve())

    pjrt_cfg = {
        "name": mname,
        "input": str(src),
        "pipeline": a.pipeline,
        "passes": passes,
        "lowered_mlir": str(lowered_mlir),
        "llvm_ir": str(llvm_ir) if a.emit_llvm else None,
        "pjrt": {
            "target": a.target,
            "env": pjrt_env,
        },
    }
    cfg_path = mdir / ("%s_pjrt.json" % mname)
    cfg_path.write_text(json.dumps(pjrt_cfg, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")

    print("MLIR / PJRT plan (%s -> %s):" % (src.name, a.target.upper()))
    print("  MLIR-opt:  %s" % " ".join(shlex.quote(x) for x in opt_argv))
    if trans_argv:
        print("  Translate: %s" % " ".join(shlex.quote(x) for x in trans_argv))
    print("  PJRT env:  %s" % " ".join("%s=%s" % (k, v) for k, v in pjrt_env.items() if v))
    print("  Manifest:  %s" % cfg_path)

    if not a.run:
        print("plan only; add --run to execute")
        return 0

    _require_code_policy(root)
    rc, out, err = _run_argv(opt_argv, cwd=root)
    if rc != 0:
        die("mlir-opt failed (exit %d): %s" % (rc, err.strip() or out.strip()))
    if trans_argv:
        rc2, out2, err2 = _run_argv(trans_argv, cwd=root)
        if rc2 != 0:
            die("mlir-translate failed (exit %d): %s" % (rc2, err2.strip() or out2.strip()))
    print("Lowered MLIR written to %s" % lowered_mlir)
    if trans_argv:
        print("LLVM IR written to %s" % llvm_ir)
    return 0


def recommend_hardware(node, prof):
    """Match a Tawjih node's workload characteristics to detected hardware."""
    text = " ".join([
        node.title, node.instructions, node.code, " ".join(node.tags)
    ]).lower()
    isa = set(prof.get("cpu", {}).get("isa") or [])
    gpus = prof.get("gpus") or []
    numa = prof.get("numa") or []
    ncpus = prof.get("cpu", {}).get("logical_cpus") or 1

    wants_gpu = any(k in text for k in ("cuda", "gpu", "tensor", "triton", "vram", "pjrt:gpu"))
    wants_simd = any(k in text for k in ("simd", "avx", "vector", "kernel", "llvm", "mlir", "c++", "asm"))
    wants_numa = any(k in text for k in ("numa", "bandwidth", "memory-bound", "socket", "affinity"))

    if wants_gpu and gpus:
        best_gpu = max(gpus, key=lambda g: g.get("free_mib", 0))
        return {
            "backend": "pjrt-cuda" if best_gpu.get("free_mib", 0) >= 2048 else "cpu-fallback",
            "gpu_index": best_gpu["index"],
            "gpu_model": best_gpu["model"],
            "free_mib": best_gpu.get("free_mib", 0),
            "compiler_flags": ["-O3", "-march=native"],
            "affinity": None,
            "reason": "GPU workload matched %s (%d MiB free)" % (
                best_gpu["model"], best_gpu.get("free_mib", 0)),
        }

    if "avx512f" in isa:
        isa_flag = "-march=native -mavx512f"
    elif "avx2" in isa:
        isa_flag = "-march=native -mavx2 -mfma"
    elif "neon" in isa or "asimd" in isa:
        isa_flag = "-mcpu=native"
    else:
        isa_flag = "-O3"

    pin_cores = "0-%d" % max(0, min(ncpus - 1, 7)) if (wants_simd or wants_numa) else None
    numa_node = numa[0]["node"] if (wants_numa and numa) else None

    return {
        "backend": "pjrt-cpu" if "mlir" in text else "native-cpu",
        "compiler_flags": ["-O3"] + isa_flag.split(),
        "affinity": {"cores": pin_cores, "numa": numa_node} if pin_cores else None,
        "reason": "CPU execution tuned for %s (%d logical CPUs, ISA: %s)" % (
            prof.get("arch", "host"), ncpus, ",".join(sorted(isa)) or "generic"),
    }


def _hw_route(a):
    root = Path(a.project)
    st = Store(root)
    nid = st.resolve(a.ref)
    node = st.nodes[nid]

    prof_path = Path(a.profile) if a.profile else (_hw_dir(root) / "profile.json")
    if not prof_path.is_absolute():
        prof_path = (root / prof_path).resolve()
    if prof_path.is_file():
        prof = json.loads(prof_path.read_text(encoding="utf-8-sig"))
    else:
        prof = collect_hardware_profile(root, deep=False)

    rec = recommend_hardware(node, prof)
    entry = {
        "node_id": nid,
        "number": st.number(nid),
        "title": node.title,
        "recommendation": rec,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    print("Hardware route for %s [%s] (%s):" % (st.number(nid), nid, node.title))
    print("  Backend:  %s" % rec["backend"])
    print("  Flags:    %s" % " ".join(rec["compiler_flags"]))
    if rec.get("affinity"):
        print("  Affinity: cores=%s numa=%s" % (
            rec["affinity"]["cores"], rec["affinity"]["numa"]))
    print("  Reason:   %s" % rec["reason"])

    if not a.apply:
        print("plan only; add --apply --yes to save route and tag file")
        return 0
    if not a.yes:
        die("route --apply modifies hardware/routes.json and file tags; add --yes")

    tag = "hw:%s" % rec["backend"]
    if tag not in node.tags:
        node.tags.append(tag)
        st.save(node)

    routes_f = _hw_dir(root) / "routes.json"
    routes_f.parent.mkdir(parents=True, exist_ok=True)
    routes = json.loads(routes_f.read_text(encoding="utf-8-sig")) \
        if routes_f.is_file() else {"routes": {}}
    routes.setdefault("routes", {})[nid] = entry
    routes_f.write_text(json.dumps(routes, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print("Applied route to %s and saved %s" % (nid, routes_f))
    return 0



# ---------------------------------------------------------------- firmware
FWUPD = {"list": ["get-devices"], "check": ["refresh", "get-updates"],
         "update": ["update"]}


def _hw_firmware(a):
    """fwupd's devices, available updates, or the update itself. Updating
    firmware can leave a machine unbootable, so it needs the policy's
    allow_firmware_update, --run and --yes."""
    tool = _which(None, "fwupdmgr")
    steps = [[tool or "fwupdmgr"] + [w] for w in FWUPD[a.action]]
    print("Firmware %s (fwupd):" % a.action)
    for s in steps:
        print("  $ %s" % " ".join(shlex.quote(x) for x in s))
    if not a.run:
        print("plan only; add --run to execute")
        return 0
    if a.action == "update":
        _require_policy(a.project, "allow_firmware_update",
                        "updating firmware")
        if not a.yes:
            die("a firmware update changes the machine itself; add --yes")
    if not tool:
        die("fwupdmgr is not installed (https://fwupd.org)")
    for s in steps:
        rc, out, err = _run_argv(s, timeout=1800)
        if out:
            print(out, end="")
        if rc:
            die("%s failed (exit %d): %s" % (" ".join(s), rc,
                                             err.strip()[:300]))
    if a.action == "update":
        _note(a.project, "hw firmware update", "fwupd")
    return 0


def _save_json(root, name, data):
    f = _hw_dir(root) / name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                 encoding="utf-8")
    return f


def _hw_bios(a):
    """The firmware, read only, and what each reading means. Nothing is
    written to the firmware or the board."""
    info = read_firmware()
    findings = explain_firmware(info)
    data = {"schema": "tawjih.firmware.v1", "read_at": time.strftime(
        "%Y-%m-%d %H:%M:%S"), "by": who(), "firmware": info,
        "findings": findings}
    if a.save:
        f = _save_json(a.project, "bios.json", data)
    if a.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    print("Firmware (read only, from the %s)" % info["source"])
    mark = {"info": " ", "note": "!", "warn": "X"}
    for x in findings:
        val = x["value"]
        if isinstance(val, list):
            print("%s %-14s" % (mark[x["level"]], x["topic"]))
            for line in val:
                print("    %s" % line)
        else:
            print("%s %-14s %s" % (mark[x["level"]], x["topic"],
                                   val if val is not None else "(unknown)"))
        for line in _wrap_text(x["meaning"], 72):
            print("    " + line)
        for line in _wrap_text(x["advice"], 72):
            print("    > " + line)
    if not findings:
        print("  nothing could be read on this system")
    if a.save:
        print("Saved: %s" % f)
    return 0


def _wrap_text(text, width):
    import textwrap
    return textwrap.wrap(text, width) if text else []


def _hw_sensors(a):
    reading = read_sensors()
    warn = judge_sensors(reading)
    data = {"schema": "tawjih.sensors.v1", "read_at": time.strftime(
        "%Y-%m-%d %H:%M:%S"), **reading, "warnings": warn}
    if a.save:
        f = _save_json(a.project, "sensors.json", data)
    if a.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    print("Sensors")
    for s in reading["sensors"]:
        extra = ""
        if s["kind"] == "temperature" and (s.get("high") or
                                           s.get("critical")):
            extra = "  (high %s, critical %s)" % (
                "%.0f" % s["high"] if s.get("high") else "-",
                "%.0f" % s["critical"] if s.get("critical") else "-")
        val = ("%.1f" % s["value"]) if isinstance(s["value"], float) \
            else str(s["value"])
        print("  %-12s %-14s %-22s %s %s%s" % (s["kind"], s["chip"][:14],
                                                str(s["label"])[:22], val,
                                                s["unit"], extra))
    for g in reading["gpus"]:
        def v(x, fmt):
            return fmt % x if x is not None else "-"
        print("  GPU %d %s: %s °C, %s of %s W, SM %s of %s MHz, fan %s %%, "
              "busy %s %%" % (
                  g["index"], g["name"], v(g["temperature"], "%.0f"),
                  v(g["power"], "%.0f"), v(g["power_limit"], "%.0f"),
                  v(g["clock_sm"], "%.0f"), v(g["clock_sm_max"], "%.0f"),
                  v(g["fan"], "%.0f"), v(g["utilization"], "%.0f")))
    for w in warn:
        print("  ! " + w)
    for n in reading["notes"]:
        print("  note: " + n)
    if a.save:
        print("Saved: %s" % f)
    return 0


def _estimate(a):
    """(estimate, parameters, where they came from) from --params or an
    architecture file."""
    layers, kv_heads, head_dim = a.layers, a.kv_heads, a.head_dim
    context = a.context
    if a.model:
        st = Store(a.project)
        n = st.nodes[st.resolve(a.model)]
        if ARCH_TAG not in n.tags:
            die("%s is not an architecture file (arch create makes one); "
                "give --params instead" % a.model)
        spec = spec_of(n)
        params = arch_count(spec)["total"]
        layers = layers or spec["layers"]
        kv_heads = kv_heads or spec["kv_heads"]
        head_dim = head_dim or spec["hidden"] // spec["heads"]
        context = context or spec["context"]
        source = "%s [%s] %s" % (st.number(n.id), n.id, n.title)
    elif a.params:
        try:
            params = parse_count(a.params)
        except ValueError as e:
            die(str(e))
        source = "--params %s" % a.params
    else:
        die("give an architecture file (hw vram REF, hw plan NAME --arch "
            "REF) or --params (such as --params 7B)")
    try:
        est = estimate_vram(params, a.precision, layers, kv_heads, head_dim,
                            context or 4096, a.batch, a.kv_precision,
                            a.train)
    except ValueError as e:
        die(str(e))
    return est, params, source


def _hw_vram(a):
    """How much GPU memory a model needs, by part, and which GPUs here it
    fits on now. An estimate: the assumptions are printed with it."""
    est, params, source = _estimate(a)
    gpus = [g for g in read_gpus() if g["free"] is not None]
    fit = fit_gpus(est, gpus) if gpus else None
    data = {"schema": "tawjih.vram.v1", "source": source, **est,
            "gpus": [{k: g[k] for k in ("vendor", "index", "name", "free")}
                     for g in gpus], "fit": fit}
    if a.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    print("GPU memory for %s: %.2fB parameters, %s" % (
        source, params / 1e9, a.precision))
    for k, v in est["parts"].items():
        print("  %-20s %s" % (k.replace("_", " "), gib(v)))
    print("  %-20s %s  (+ %s a GPU)" % ("total", gib(est["total"]),
                                        gib(est["per_gpu_fixed"])))
    if fit is None:
        print("  no GPUs read here; the estimate stands alone")
    else:
        for g in gpus:
            print("  GPU %d %s [%s]: %s free" % (g["index"], g["name"],
                                                 g["vendor"], gib(g["free"])))
        if fit["alone"]:
            print("  fits on one GPU: %s" % ", ".join(map(str,
                                                          fit["alone"])))
        elif fit["split_over"]:
            print("  does not fit on one GPU; split over %d (tensor "
                  "parallel, --tp %d)" % (fit["split_over"],
                                          fit["split_over"]))
        else:
            print("  does not fit on these GPUs as they are now; a smaller "
                  "precision (--precision int4) or a shorter context helps")
    print("assumptions:")
    for x in est["assumptions"]:
        print("  - " + x)
    return 0


# --------------------------------------------------------------- hw plan
def _plans_dir(root):
    return _hw_dir(root) / "plans"


def _hw_plan(a):
    """Where a model would run here: GPUs, a NUMA node and cores, by a
    strategy, with the reasons. --save keeps it (and a launcher, with a
    command); --run starts the command that way."""
    name = _check_name(a.name, "plan name")
    if a.restore:
        return _restore_plan(a.project, name)
    est, params, source = _estimate(a)
    prof = collect_hardware_profile(a.project)
    gpus = read_gpus()
    manual_gpus = [int(x) for x in a.gpus.split(",")] if a.gpus else None
    manual_cores = parse_core_list(a.cores, os.cpu_count() or 1) \
        if a.cores else None
    if (manual_gpus is not None or manual_cores) and a.strategy != "manual":
        die("--gpus and --cores go with --strategy manual")
    try:
        plan = plan_resources(est, gpus, prof["cpu"]["logical_cpus"],
                              prof["numa"], prof["memory"]["avail_bytes"],
                              a.strategy, a.preserve_cores, manual_gpus,
                              manual_cores)
    except ValueError as e:
        die(str(e))
    target = list(a.target or [])
    if target and target[0] == "--":
        target = target[1:]
    data = {"schema": "tawjih.plan.v1", "name": name, "made": time.strftime(
        "%Y-%m-%d %H:%M:%S"), "by": who(), "source": source,
        "estimate": {"total": est["total"], "parts": est["parts"],
                     "assumptions": est["assumptions"]},
        "strategy": a.strategy, **plan, "command": target or None}
    launcher = None
    if a.save:
        d = _plans_dir(a.project)
        d.mkdir(parents=True, exist_ok=True)
        f = d / ("%s.json" % name)
        if f.is_file():
            (d / ("%s.previous.json" % name)).write_text(
                f.read_text(encoding="utf-8"), encoding="utf-8")
        f.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8")
        if target and plan["feasible"]:
            launcher = _write_launcher(d, name, plan, target)
    if a.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print("Plan %s for %s (%s): %s" % (
            name, source, gib(est["total"]),
            {"gpu": "on GPUs", "cpu": "on the processor"}.get(
                plan["device"], "nowhere here now")))
        for g in plan["gpus"]:
            print("  GPU %s %d %s: %s free" % (g["vendor"], g["index"],
                                              g["name"] or "", gib(g["free"])))
        if plan["tensor_parallel"] and plan["tensor_parallel"] > 1:
            print("  tensor parallel: %d (--tp %d)" % (
                plan["tensor_parallel"], plan["tensor_parallel"]))
        if plan["device"]:
            print("  cores: %s%s" % (_ranges(plan["cores"]),
                                     "  (NUMA node %d)" % plan["numa"]
                                     if plan["numa"] is not None else ""))
            print("  env:   %s" % " ".join("%s=%s" % kv for kv in
                                           plan["env"].items()))
        for r in plan["reasons"]:
            print("  - " + r)
        for w in plan["warnings"]:
            print("  ! " + w)
        if a.save:
            print("Saved: %s" % (_plans_dir(a.project) / ("%s.json" % name)))
        if launcher:
            print("Launcher: %s" % launcher)
    if not a.run:
        if target:
            print("plan only; add --save --run to start the command this way")
        return 0
    if not target:
        die("--run needs a command: hw plan NAME ... --run -- COMMAND")
    if not plan["feasible"]:
        die("the plan does not hold here now; nothing was started")
    _require_code_policy(a.project)
    if plan["cores"] and len(plan["cores"]) < (os.cpu_count() or 1):
        _require_policy(a.project, "allow_hardware_control",
                        "binding processes to cores and NUMA nodes")
    argv, env = _bound(plan["cores"], plan["numa"], target, plan["env"])
    _note(a.project, "hw plan --run", name, env=plan["env"],
          cores=_ranges(plan["cores"]))
    try:
        return subprocess.call(argv, cwd=a.project, env=env)
    except OSError as e:
        die("could not start %s: %s" % (target[0], e))


def _restore_plan(root, name):
    """Go back to the plan before the last --save or --approve; the one
    replaced becomes the previous, so --restore again goes forward."""
    d = _plans_dir(root)
    cur, prev = d / ("%s.json" % name), d / ("%s.previous.json" % name)
    if not prev.is_file():
        die("plan %s has no earlier version (hardware/plans/%s.previous.json)"
            % (name, name))
    now = cur.read_text(encoding="utf-8") if cur.is_file() else None
    cur.write_text(prev.read_text(encoding="utf-8"), encoding="utf-8")
    if now is None:
        prev.unlink()
    else:
        prev.write_text(now, encoding="utf-8")
    _note(root, "hw plan --restore", name)
    print("plan %s: back to its earlier version; the one it replaced is now "
          "%s" % (name, prev.name if now is not None else "gone"))
    return 0


def _ranges(cores):
    out, run = [], []
    for c in sorted(cores):
        if run and c == run[-1] + 1:
            run.append(c)
            continue
        if run:
            out.append(str(run[0]) if len(run) == 1 else "%d-%d" % (
                run[0], run[-1]))
        run = [c]
    if run:
        out.append(str(run[0]) if len(run) == 1 else "%d-%d" % (run[0],
                                                                run[-1]))
    return ",".join(out) or "-"


def _bound(cores, numa, target, env_add):
    """(argv, environment) for a command on these cores and node, with
    these variables. All cores and no node: the command as it is."""
    env = dict(os.environ, **{k: str(v) for k, v in env_add.items()})
    if (cores and len(cores) < (os.cpu_count() or 1)) or numa is not None:
        argv, _ = affinity_argv(cores or [], numa, target)
        return argv, env
    return list(target), env


def _write_launcher(d, name, plan, target):
    argv, _ = _bound(plan["cores"], plan["numa"], target, {})
    if os.name == "nt":
        f = d / ("%s.ps1" % name)
        f.write_text("".join("$env:%s = %s\n" % (k, json.dumps(v))
                             for k, v in plan["env"].items()) +
                     " ".join(argv) + "\n", encoding="utf-8")
    else:
        f = d / ("%s.sh" % name)
        f.write_text("#!/bin/sh\n" + "".join(
            "export %s=%s\n" % (k, shlex.quote(v))
            for k, v in plan["env"].items()) + "exec %s\n" % " ".join(
                shlex.quote(x) for x in argv), encoding="utf-8")
        try:
            f.chmod(0o755)
        except OSError:
            pass
    return f


# -------------------------------------------------------------- hw bench
def _bench_dir(root):
    return _hw_dir(root) / "bench"


def _max_temp():
    temps = [s["value"] for s in read_hwmon() if s["kind"] == "temperature"]
    return max(temps) if temps else None


def _rapl_uj():
    total = None
    for z in sorted(Path("/sys/class/powercap").glob("intel-rapl:[0-9]")):
        try:
            v = int((z / "energy_uj").read_text().strip())
        except (OSError, ValueError):
            return None
        total = (total or 0) + v
    return total


def run_measured(argv, env, cwd, timeout):
    """One run: seconds, exit code, peak memory (POSIX), joules (RAPL, when
    readable) and the highest temperature after it."""
    e0 = _rapl_uj()
    t0 = time.perf_counter()
    rss = None
    try:
        p = subprocess.Popen(argv, cwd=cwd, env=env,
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
    except OSError:
        return {"seconds": 0.0, "exit": 127, "max_rss": None, "joules": None,
                "max_temp": None}
    code = None
    if hasattr(os, "wait4"):
        deadline = t0 + timeout
        while code is None:
            pid, status, ru = os.wait4(p.pid, os.WNOHANG)
            if pid:
                code = os.waitstatus_to_exitcode(status)
                rss = ru.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
                p.returncode = code
                break
            if time.perf_counter() > deadline:
                p.kill()
                p.wait()
                code = 124
                break
            time.sleep(0.002)
    else:
        try:
            code = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            code = 124
    secs = time.perf_counter() - t0
    e1 = _rapl_uj()
    return {"seconds": round(secs, 4), "exit": code, "max_rss": rss,
            "joules": round((e1 - e0) / 1e6, 2) if e0 is not None and
            e1 is not None and e1 >= e0 else None, "max_temp": _max_temp()}


def _hw_bench(a, runner=None):
    """Measure a command under each candidate setting, and the baseline,
    round-robin; keep the record; --approve writes the winner's settings to
    hardware/plans/NAME.json (never to the system)."""
    name = _check_name(a.name, "bench name")
    if a.approve:
        return _bench_approve(a, name)
    target = list(a.target or [])
    if target and target[0] == "--":
        target = target[1:]
    if not target:
        die("bench needs a command: hw bench NAME --try 'threads=4' -- "
            "COMMAND")
    if a.repeat < 1 or a.warmup < 0:
        die("--repeat must be at least 1 and --warmup 0 or more")
    try:
        cands = [dict(parse_candidate("label=baseline"), spec="(as is)")] + [
            parse_candidate(s) for s in a.try_ or []]
    except ValueError as e:
        die(str(e))
    labels = [c["label"] for c in cands]
    if len(set(labels)) != len(labels):
        die("two candidates share a label; add label=NAME")
    gpus = read_gpus()
    vendor_env = gpus[0]["env"] if gpus else "CUDA_VISIBLE_DEVICES"
    maxc = os.cpu_count() or 1
    prepared = []
    for c in cands:
        env = dict(c["env"])
        if c["gpus"] is not None:
            env[vendor_env] = c["gpus"]
        cores = parse_core_list(c["cores"], maxc) if c["cores"] else []
        argv, full_env = _bound(cores, c["numa"], target, env)
        prepared.append({"label": c["label"], "spec": c["spec"], "env": env,
                         "cores": cores, "numa": c["numa"], "argv": argv,
                         "full_env": full_env})
    order = bench_order(cands, a.repeat, a.warmup)
    print("Bench %s: %d candidate(s) and the baseline, %d run(s) each "
          "(+%d warm-up), round-robin" % (name, len(cands) - 1, a.repeat,
                                          a.warmup))
    for p_ in prepared:
        print("  %-14s %s" % (p_["label"], " ".join(
            shlex.quote(x) for x in p_["argv"]) + (
            "  [%s]" % " ".join("%s=%s" % kv for kv in p_["env"].items())
            if p_["env"] else "")))
    if not a.run:
        print("plan only; add --run to measure (%d runs)" % len(order))
        return 0
    _require_code_policy(a.project)
    if any(p_["cores"] or p_["numa"] is not None for p_ in prepared):
        _require_policy(a.project, "allow_hardware_control",
                        "binding processes to cores and NUMA nodes")
    runner = runner or (lambda p_: run_measured(
        p_["argv"], p_["full_env"], a.project, a.timeout))
    crit = [s.get("critical") or s.get("high") for s in read_hwmon()
            if s["kind"] == "temperature"]
    crit = min([c for c in crit if c] or [None]) if crit else None
    runs = {p_["label"]: [] for p_ in prepared}
    hot = set()
    for k, (ci, kind) in enumerate(order, 1):
        p_ = prepared[ci]
        r = runner(p_)
        if kind == "measure":
            runs[p_["label"]].append(r)
            if crit and r.get("max_temp") and r["max_temp"] >= crit - 5:
                hot.add(p_["label"])
        print("  run %d/%d %-14s %s %.3fs%s" % (
            k, len(order), p_["label"], kind, r["seconds"],
            "" if r["exit"] == 0 else "  exit %s" % r["exit"]))
    results = []
    for p_ in prepared:
        results.append({"label": p_["label"], "spec": p_["spec"],
                        "env": p_["env"], "cores": p_["cores"],
                        "numa": p_["numa"], "hot": p_["label"] in hot,
                        "runs": runs[p_["label"]],
                        "summary": bench_summary(runs[p_["label"]])})
    if not results[0]["summary"].get("median"):
        winner = None
        for r in results:
            r["speedup"], r["holds"], r["why"] = None, None, \
                "the baseline failed every run"
    else:
        winner = bench_compare(results, a.repeat)
    rid = "%s-%s" % (name, time.strftime("%Y%m%d-%H%M%S"))
    rec = {"schema": "tawjih.bench.v1", "id": rid, "name": name,
           "by": who(), "made": time.strftime("%Y-%m-%d %H:%M:%S"),
           "command": target, "repeat": a.repeat, "warmup": a.warmup,
           "order": "round-robin", "results": results, "winner": winner,
           "status": "measured"}
    d = _bench_dir(a.project)
    d.mkdir(parents=True, exist_ok=True)
    (d / ("%s.json" % rid)).write_text(json.dumps(
        rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (d / ("%s.md" % rid)).write_text(_bench_markdown(rec), encoding="utf-8")
    _note(a.project, "hw bench --run", name, run=rid)
    if a.json:
        print(json.dumps(rec, ensure_ascii=False, indent=2))
        return 0
    print("%-14s %9s %9s %8s %7s %s" % ("candidate", "median", "p95",
                                        "speedup", "fails", ""))
    for r in results:
        s = r["summary"]
        print("%-14s %9s %9s %8s %7d %s" % (
            r["label"], "%.3fs" % s["median"] if s.get("median") else "-",
            "%.3fs" % s["p95"] if s.get("p95") else "-",
            "%.2fx" % r["speedup"] if r.get("speedup") else "-",
            s["failures"], r.get("why") or ""))
    print("record: %s" % (d / ("%s.json" % rid)))
    if winner:
        print("winner: %s; keep its settings with: tawjih hw bench %s "
              "--approve %s" % (winner, name, rid))
    else:
        print("no candidate beat the baseline by a margin the runs support")
    return 0


def _bench_rows(rec):
    rows = []
    for r in rec["results"]:
        s = r["summary"]
        rows.append({"candidate": r["label"], "settings": r["spec"],
                     "median_s": s.get("median"), "p95_s": s.get("p95"),
                     "stdev_s": s.get("stdev"), "runs": s["runs"],
                     "failures": s["failures"], "speedup": r.get("speedup"),
                     "holds": r.get("holds"), "max_temp_c": s.get("max_temp"),
                     "joules_median": s.get("joules_median"),
                     "max_rss": s.get("max_rss"), "why": r.get("why")})
    return rows


def _bench_markdown(rec):
    return report_markdown("Bench %s" % rec["id"], [
        ("Command", "`%s`, %d runs each after %d warm-up, round-robin; by "
         "%s, %s" % (" ".join(rec["command"]), rec["repeat"], rec["warmup"],
                     _who(rec.get("by")), rec["made"])),
        ("Results", _bench_rows(rec)),
        ("Winner", rec["winner"] or "none: no candidate beat the baseline "
         "by a margin the runs support")])


def _who(by):
    return (by or {}).get("name") or (by or {}).get("id") or "-"


def _bench_approve(a, name):
    f = _bench_dir(a.project) / ("%s.json" % a.approve)
    if not f.is_file():
        die("no bench run %s (hardware/bench/)" % a.approve)
    rec = json.loads(f.read_text(encoding="utf-8"))
    label = a.candidate or rec.get("winner")
    if not label:
        die("run %s has no winner; name one with --candidate" % a.approve)
    r = next((r for r in rec["results"] if r["label"] == label), None)
    if r is None or label == "baseline":
        die("no candidate %s in %s" % (label, a.approve))
    d = _plans_dir(a.project)
    d.mkdir(parents=True, exist_ok=True)
    pf = d / ("%s.json" % name)
    if pf.is_file():
        (d / ("%s.previous.json" % name)).write_text(
            pf.read_text(encoding="utf-8"), encoding="utf-8")
    plan = {"schema": "tawjih.plan.v1", "name": name, "source": "bench %s"
            % a.approve, "candidate": label, "env": r["env"],
            "cores": r["cores"], "numa": r["numa"], "command": rec["command"],
            "speedup": r.get("speedup"), "approved_by": who(),
            "approved": time.strftime("%Y-%m-%d %H:%M:%S"),
            "feasible": True, "device": "cpu"}
    pf.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                  encoding="utf-8")
    rec["status"], rec["approved"] = "approved", {
        "candidate": label, "by": who(), "at": plan["approved"]}
    f.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n",
                 encoding="utf-8")
    _note(a.project, "hw bench --approve", name, run=a.approve,
          candidate=label)
    print("kept %s's settings in %s (the earlier ones, if any, in %s); "
          "nothing on the system changed" % (label, pf, pf.with_name(
              "%s.previous.json" % name)))
    return 0


# ------------------------------------------------------------- hw report
def _audit_rows(root):
    rows = []
    for f in sorted((Path(root) / "history").glob("servers-*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if str(e.get("action", "")).startswith("hw "):
                extra = {k: v for k, v in e.items()
                         if k not in ("time", "action", "server", "by")}
                rows.append({"time": e.get("time"), "action": e["action"],
                             "name": e.get("server"), "by": _who(e.get("by")),
                             "details": extra or None})
    return rows


def _hw_report(a):
    root = a.project
    kind = a.kind
    if kind == "inventory":
        prof = collect_hardware_profile(root)
        fw = read_firmware()
        rows = [{"part": "cpu", "item": prof["cpu"]["name"], "detail":
                 "%d logical CPUs; %s" % (prof["cpu"]["logical_cpus"],
                                          ", ".join(prof["cpu"]["isa"]))},
                {"part": "memory", "item": gib(prof["memory"]["total_bytes"]),
                 "detail": "%s available; swap %s" % (
                     gib(prof["memory"]["avail_bytes"]),
                     gib(prof["memory"].get("swap_total_bytes")))}]
        rows += [{"part": "numa", "item": "node %d" % n["node"],
                  "detail": "CPUs %s" % n.get("cpus")} for n in prof["numa"]]
        rows += [{"part": "gpu", "item": "%s %d" % (g.get("vendor", "nvidia"),
                                                    g["index"]),
                  "detail": "%s, %s free" % (g["model"], gib(
                      g["free_bytes"]))} for g in prof["gpus"]]
        rows += [{"part": "firmware", "item": x["topic"], "detail":
                  x["value"] if not isinstance(x["value"], list) else
                  "; ".join(x["value"])} for x in explain_firmware(fw)]
        rows += [{"part": "tool", "item": k, "detail": v}
                 for k, v in prof["tools"].items() if v]
        data, title = rows, "Hardware inventory"
    elif kind == "sensors":
        r = read_sensors()
        rows = [dict(s) for s in r["sensors"]] + [
            dict(g, kind="gpu") for g in r["gpus"]]
        data, title = rows, "Sensors"
    elif kind == "bench":
        d = _bench_dir(root)
        runs = sorted(d.glob("*.json")) if d.is_dir() else []
        if a.run_id:
            runs = [d / ("%s.json" % a.run_id)]
            if not runs[0].is_file():
                die("no bench run %s" % a.run_id)
        if not runs:
            die("no bench runs yet (tawjih hw bench NAME --run -- COMMAND)")
        rec = json.loads(runs[-1].read_text(encoding="utf-8"))
        data, title = _bench_rows(rec), "Bench %s" % rec["id"]
    elif kind == "plans":
        d = _plans_dir(root)
        rows = []
        for f in sorted(d.glob("*.json")) if d.is_dir() else []:
            if f.name.endswith(".previous.json"):
                continue
            p_ = json.loads(f.read_text(encoding="utf-8"))
            rows.append({"plan": p_.get("name"), "source": p_.get("source"),
                         "device": p_.get("device"), "gpus": ",".join(
                             "%s:%s" % (g["vendor"], g["index"])
                             for g in p_.get("gpus") or []) or None,
                         "cores": _ranges(p_.get("cores") or []),
                         "numa": p_.get("numa"), "env": p_.get("env"),
                         "by": _who(p_.get("by") or p_.get("approved_by"))})
        data, title = rows, "Plans"
    else:
        data, title = _audit_rows(root), "Hardware audit"
    if a.format == "json":
        text = json.dumps({"report": kind, "made": time.strftime(
            "%Y-%m-%d %H:%M:%S"), "rows": data}, ensure_ascii=False,
            indent=2) + "\n"
    elif a.format == "csv":
        text = report_csv(data)
    else:
        text = report_markdown(title, [("", data)]) + "\n"
    if a.output:
        out = Path(a.output)
        if not out.is_absolute():
            out = Path(root) / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print("Wrote %s (%d rows)" % (out, len(data)))
    else:
        print(text, end="")
    return 0


# ---------------------------------------------------------------------- CLI
HW_ACTIONS = {"probe": _hw_probe, "affinity": _hw_affinity,
              "compile": _hw_compile, "mlir": _hw_mlir, "route": _hw_route,
              "firmware": _hw_firmware, "bios": _hw_bios,
              "sensors": _hw_sensors, "vram": _hw_vram, "plan": _hw_plan,
              "bench": _hw_bench, "report": _hw_report}


def cmd_hw(a):
    a.project = str(Store(a.project).root)
    if getattr(a, "target", None) and a.target[0] == "--":
        a.target = a.target[1:]
    return HW_ACTIONS[a.hw_action](a) or 0


def add_hw_actions(sub, fn_key="fn", fn=cmd_hw):
    """The actions of hw; shared by tawjih hw and plugins/hw_orchestrator.py."""
    def add(name, help_):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(**{fn_key: fn, "hw_action": name})
        return s
    sp = add("probe", "the processor, instruction sets, NUMA, GPUs, toolchains")
    sp.add_argument("--deep", action="store_true", help="ask numactl and "
                    "hwloc too, if installed")
    sp.add_argument("--save", action="store_true",
                    help="write hardware/profile.json")
    sp.add_argument("--json", action="store_true")
    sa = add("affinity", "plan or run a command bound to cores and NUMA nodes")
    sa.add_argument("--name", default="bind", help="the launcher's name")
    sa.add_argument("--cores", help="logical CPUs, such as 0-3,8")
    sa.add_argument("--numa", type=int, help="a NUMA node")
    sa.add_argument("--bind-mem", action="store_true",
                    help="keep memory on that node too")
    sa.add_argument("--prefer-numactl", action="store_true")
    sa.add_argument("--target-os", choices=("linux", "windows"))
    sa.add_argument("--run", action="store_true", help="run it (needs the "
                    "policy's allow_hardware_control)")
    sa.add_argument("target", nargs=argparse.REMAINDER,
                    help="-- COMMAND ...")
    sc = add("compile", "compile a file's code side (or a source file), "
             "optionally with LLVM-MCA")
    sc.add_argument("source", help="a file REF or a source file")
    sc.add_argument("--name")
    sc.add_argument("-o", "--output")
    sc.add_argument("--toolchain", choices=("clang", "gcc"), default="clang")
    sc.add_argument("--compiler")
    sc.add_argument("--march", default="native")
    sc.add_argument("--opt", default="O3")
    sc.add_argument("--flags", default="")
    sc.add_argument("--mca", action="store_true")
    sc.add_argument("--llvm-mca", dest="llvm_mca")
    sc.add_argument("--mcpu", default="native")
    sc.add_argument("--runtime")
    sc.add_argument("--run", action="store_true")
    sc.add_argument("--yes", action="store_true")
    sm = add("mlir", "lower MLIR and write a PJRT configuration")
    sm.add_argument("input")
    sm.add_argument("--name")
    sm.add_argument("--pipeline", default="default",
                    choices=tuple(MLIR_PIPELINES))
    sm.add_argument("--passes")
    sm.add_argument("--target", default="cpu", choices=tuple(PJRT_TARGETS))
    sm.add_argument("--pjrt-plugin")
    sm.add_argument("--emit-llvm", action="store_true")
    sm.add_argument("--mlir-opt", dest="mlir_opt")
    sm.add_argument("--mlir-translate", dest="mlir_translate")
    sm.add_argument("--run", action="store_true")
    sr = add("route", "match a file to this hardware (flags, cores, GPU)")
    sr.add_argument("ref")
    sr.add_argument("--profile")
    sr.add_argument("--apply", action="store_true",
                    help="save it to hardware/routes.json and tag the file")
    sr.add_argument("--yes", action="store_true")
    sf = add("firmware", "fwupd: list devices, check or apply updates")
    sf.add_argument("action", choices=tuple(FWUPD))
    sf.add_argument("--run", action="store_true")
    sf.add_argument("--yes", action="store_true")
    sb = add("bios", "read the firmware (BIOS or UEFI, board, Secure Boot, "
             "TPM, boot entries) and explain it; never writes")
    sb.add_argument("--save", action="store_true",
                    help="write hardware/bios.json")
    sb.add_argument("--json", action="store_true")
    ss = add("sensors", "temperatures, power and fans; GPUs through "
             "nvidia-smi")
    ss.add_argument("--save", action="store_true",
                    help="write hardware/sensors.json")
    ss.add_argument("--json", action="store_true")
    sv = add("vram", "GPU memory a model needs, and which GPUs here it fits "
             "on")
    _model_args(sv)
    sv.add_argument("--json", action="store_true")
    sp2 = add("plan", "place a model on GPUs, a NUMA node and cores by a "
              "strategy; --save keeps it, --run starts a command that way")
    sp2.add_argument("name")
    _model_args(sp2, positional=False)
    sp2.add_argument("--strategy", default="balanced",
                     choices=tuple(STRATEGIES))
    sp2.add_argument("--preserve-cores", type=int, default=1,
                     help="cores left to the system (1)")
    sp2.add_argument("--gpus", help="manual: GPU indexes, such as 0,1")
    sp2.add_argument("--cores", help="manual: cores, such as 0-7")
    sp2.add_argument("--save", action="store_true",
                     help="write hardware/plans/NAME.json (and a launcher)")
    sp2.add_argument("--restore", action="store_true",
                     help="go back to the plan before the last --save or "
                     "bench --approve")
    sp2.add_argument("--run", action="store_true")
    sp2.add_argument("--json", action="store_true")
    _split_at_dashes(sp2)
    sbn = add("bench", "measure a command under settings against the "
              "baseline; --approve keeps the winner's settings")
    sbn.add_argument("name")
    sbn.add_argument("--try", dest="try_", action="append", metavar="SPEC",
                     help="settings: cores=0-3 numa=0 gpus=0,1 threads=4 "
                     "VAR=VALUE label=NAME (repeatable)")
    sbn.add_argument("--repeat", type=int, default=5)
    sbn.add_argument("--warmup", type=int, default=1)
    sbn.add_argument("--timeout", type=float, default=600)
    sbn.add_argument("--run", action="store_true")
    sbn.add_argument("--approve", metavar="RUN",
                     help="keep RUN's winner in hardware/plans/NAME.json")
    sbn.add_argument("--candidate", help="with --approve: this one instead")
    sbn.add_argument("--json", action="store_true")
    _split_at_dashes(sbn)
    srp = add("report", "inventory, sensors, bench, plans or audit, as "
              "Markdown, CSV or JSON")
    srp.add_argument("kind", choices=("inventory", "sensors", "bench",
                                      "plans", "audit"))
    srp.add_argument("--format", default="md", choices=("md", "csv", "json"))
    srp.add_argument("-o", "--output", help="a file (else the screen)")
    srp.add_argument("--run-id", help="bench: this run (else the latest)")


class _DashSplit(argparse.ArgumentParser):
    """Everything after the first -- is the command (a.target), however
    Python's argparse treats -- after a positional."""

    def parse_known_args(self, args=None, namespace=None):
        args = list(sys.argv[1:] if args is None else args)
        after = []
        if "--" in args:
            i = args.index("--")
            args, after = args[:i], args[i + 1:]
        ns, extra = super().parse_known_args(args, namespace)
        ns.target = after
        return ns, extra


def _split_at_dashes(parser):
    parser.__class__ = _DashSplit
    parser.set_defaults(target=[])
    parser.epilog = "-- COMMAND ...: the command, after two dashes"


def _model_args(sv, positional=True):
    if positional:
        sv.add_argument("model", nargs="?", help="an architecture file "
                        "(arch)")
    else:
        sv.add_argument("--arch", dest="model", help="an architecture file")
    sv.add_argument("--params", help="or a parameter count, such as 7B")
    sv.add_argument("--precision", default="bf16",
                    choices=("fp32", "bf16", "fp16", "fp8", "int8", "int4"))
    sv.add_argument("--kv-precision", choices=("fp32", "bf16", "fp16",
                                               "fp8", "int8"))
    sv.add_argument("--context", type=int, help="tokens (4096, or the "
                    "architecture's)")
    sv.add_argument("--batch", type=int, default=1)
    sv.add_argument("--layers", type=int)
    sv.add_argument("--kv-heads", type=int)
    sv.add_argument("--head-dim", type=int)
    sv.add_argument("--train", action="store_true",
                    help="training with Adam (activations not included)")


def add_hardware_parser(sub):
    s = sub.add_parser("hw", aliases=["عتاد"], help="this computer's "
                       "hardware: probe, affinity, compile, mlir, route, "
                       "firmware, bios, sensors, vram, plan, bench, report "
                       "(plans first; --run executes)")
    add_hw_actions(s.add_subparsers(dest="hw_action", required=True))
    return s


__all__ = [
    "FWUPD", "HW_ACTIONS", "ISA_INTEREST", "MLIR_PIPELINES", "PJRT_TARGETS",
    "add_hardware_parser", "add_hw_actions", "affinity_argv", "cmd_hw",
    "run_measured",
    "collect_hardware_profile", "cores_to_bitmask", "parse_caches",
    "parse_core_list", "parse_cpu_flags", "parse_numa_nodes",
    "recommend_hardware",
]
