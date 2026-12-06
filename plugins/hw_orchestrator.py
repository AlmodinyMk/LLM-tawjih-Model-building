"""hw_orchestrator - hardware topology discovery, core/NUMA affinity,
LLVM/Clang/GCC + LLVM-MCA compilation, and MLIR/XLA/PJRT orchestration
for Tawjih projects.

Standard-library Python 3.11+ only. Plans everything first; executes
compilers, hardware probes, or runtime jobs only with --run.

Copyright (c) 2026 Mohammed Khalid Almodiny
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tawjihlib.core import (  # noqa: E402
    Die,
    NAME_RE,
    Store,
    __version__,
    die,
    inside,
    who,
)
from tawjihlib.monitor import System, fmt_bytes, gpu_model  # noqa: E402
from tawjihlib.providers import load_policy  # noqa: E402
from tawjihlib.runtimes import (  # noqa: E402
    allowed as runtime_allowed,
    get as get_runtime,
    make_job,
    plan as job_plan,
    record as job_record,
    submit as submit_job,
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
        gpus.append({
            "index": g["index"],
            "name": g["name"],
            "model": gpu_model(g["name"]),
            "total_bytes": int(g["total"]),
            "free_bytes": int(g["free"]),
            "free_mib": int(g["free"] // (2 ** 20)),
        })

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
        },
        "numa": parse_numa_nodes(sys_node_dir=sys_node_dir, numactl_text=numactl_text),
        "gpus": gpus,
        "tools": tools,
        "hwloc_topology": hwloc_summary,
    }


# --------------------------------------------------------------- subcommands
def cmd_probe(a):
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
    if prof["numa"]:
        print("  NUMA:   %s" % "; ".join(
            "node %d (CPUs %s)" % (n["node"], n["cpus"] or "?") for n in prof["numa"]))
    if prof["gpus"]:
        for g in prof["gpus"]:
            print("  GPU %d:  %s (%d MiB free)" % (
                g["index"], g["model"], g["free_mib"]))
    else:
        print("  GPUs:   none detected")
    avail_tools = [k for k, v in prof["tools"].items() if v]
    print("  Tools:  %s" % (", ".join(avail_tools) if avail_tools else "none on PATH"))
    if a.save:
        print("Saved: %s" % (_hw_dir(a.project) / "profile.json"))
    return 0


def cmd_affinity(a):
    if not a.target:
        die("affinity requires a command to wrap (e.g. affinity --cores 0-3 -- python script.py)")
    max_cpus = os.cpu_count() or 1
    cores = parse_core_list(a.cores, max_cpus=max_cpus) if a.cores else []
    if a.numa is not None and a.numa < 0:
        die("--numa must be a non-negative integer")
    if not cores and a.numa is None:
        die("specify --cores LIST and/or --numa NODE")

    mask = cores_to_bitmask(cores) if cores else None
    core_csv = ",".join(str(c) for c in cores)
    is_win = (a.target_os == "windows") if a.target_os else (os.name == "nt")

    if is_win:
        ps_mask = int(mask, 16) if mask else ((1 << max_cpus) - 1)
        wrapped_cmd = [
            "powershell", "-NoProfile", "-Command",
            "$p = Start-Process -FilePath %s -ArgumentList %s -PassThru -NoNewWindow; "
            "$p.ProcessorAffinity = %d; $p.WaitForExit(); exit $p.ExitCode"
            % (
                json.dumps(a.target[0]),
                ",".join(json.dumps(x) for x in a.target[1:]) or "@()",
                ps_mask,
            ),
        ]
        tool_used = "windows-affinity"
    else:
        hwloc_bind = shutil.which("hwloc-bind")
        numactl = shutil.which("numactl")
        if hwloc_bind and not a.prefer_numactl:
            loc = []
            if a.numa is not None:
                loc.append("node:%d" % a.numa)
            if cores:
                loc.extend("pu:%d" % c for c in cores)
            wrapped_cmd = [hwloc_bind]
            if a.bind_mem:
                wrapped_cmd.append("--membind")
            wrapped_cmd.append(" ".join(loc))
            wrapped_cmd.extend(a.target)
            tool_used = "hwloc-bind"
        elif numactl:
            wrapped_cmd = [numactl]
            if a.numa is not None:
                flag = "--membind=%d" % a.numa if a.bind_mem else "--preferred=%d" % a.numa
                wrapped_cmd.append(flag)
            if cores:
                wrapped_cmd.append("--physcpubind=%s" % core_csv)
            wrapped_cmd.extend(a.target)
            tool_used = "numactl"
        else:
            # Pure Python fallback wrapper using os.sched_setaffinity on POSIX
            py_inline = (
                "import os, subprocess, sys; "
                "hasattr(os, 'sched_setaffinity') and os.sched_setaffinity(0, %r); "
                "sys.exit(subprocess.call(sys.argv[1:]))" % (set(cores),)
            )
            wrapped_cmd = [sys.executable, "-c", py_inline] + list(a.target)
            tool_used = "python-sched_setaffinity"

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


def cmd_compile(a):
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


def cmd_mlir(a):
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


def _recommend_for_node(node, prof):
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


def cmd_route(a):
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

    rec = _recommend_for_node(node, prof)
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


# ---------------------------------------------------------------------- CLI
def build_parser():
    p = argparse.ArgumentParser(
        prog="hw_orchestrator",
        description="Hardware topology, affinity, LLVM/MCA, and MLIR/PJRT orchestrator for Tawjih.",
    )
    p.add_argument("-p", "--project", default=".", help="Tawjih project directory")
    sub = p.add_subparsers(dest="cmd", required=True)

    # probe
    sp = sub.add_parser("probe", help="Inspect CPU, ISA, NUMA, GPUs, and toolchains")
    sp.add_argument("--deep", action="store_true", help="Query numactl/hwloc if installed")
    sp.add_argument("--save", action="store_true", help="Write hardware/profile.json")
    sp.add_argument("--json", action="store_true", help="Output profile as JSON")
    sp.set_defaults(func=cmd_probe)

    # affinity
    sa = sub.add_parser("affinity", help="Plan or execute CPU core and NUMA binding")
    sa.add_argument("--name", default="bind", help="Affinity launcher name")
    sa.add_argument("--cores", help="Logical CPU list/ranges (e.g. 0-3,8)")
    sa.add_argument("--numa", type=int, help="NUMA node index")
    sa.add_argument("--bind-mem", action="store_true", help="Strict NUMA memory binding")
    sa.add_argument("--prefer-numactl", action="store_true", help="Prefer numactl over hwloc-bind")
    sa.add_argument("--target-os", choices=("linux", "windows"), help="Override target OS script format")
    sa.add_argument("--run", action="store_true", help="Execute the bound command")
    sa.add_argument("target", nargs=argparse.REMAINDER, help="Command to execute")
    sa.set_defaults(func=cmd_affinity)

    # compile
    sc = sub.add_parser("compile", help="Compile C/C++ or node code with LLVM/GCC and optional LLVM-MCA")
    sc.add_argument("source", help="Source file path or Tawjih file ref/ID")
    sc.add_argument("--name", help="Build artifact name")
    sc.add_argument("-o", "--output", help="Output binary path")
    sc.add_argument("--toolchain", choices=("clang", "gcc"), default="clang")
    sc.add_argument("--compiler", help="Explicit compiler executable path")
    sc.add_argument("--march", default="native", help="Target architecture (-march)")
    sc.add_argument("--opt", default="O3", help="Optimization level (O0..O3, Ofast)")
    sc.add_argument("--flags", default="", help="Extra compiler flags")
    sc.add_argument("--mca", action="store_true", help="Generate assembly and run llvm-mca analysis")
    sc.add_argument("--llvm-mca", dest="llvm_mca", help="Explicit llvm-mca executable path")
    sc.add_argument("--mcpu", default="native", help="Target CPU for llvm-mca")
    sc.add_argument("--runtime", help="Tawjih runtime name (default: local)")
    sc.add_argument("--run", action="store_true", help="Execute compilation job")
    sc.add_argument("--yes", action="store_true", help="Confirm remote runtime submission")
    sc.set_defaults(func=cmd_compile)

    # mlir
    sm = sub.add_parser("mlir", help="Plan or run MLIR lowering passes and PJRT target configuration")
    sm.add_argument("input", help="Input .mlir file")
    sm.add_argument("--name", help="MLIR module build name")
    sm.add_argument("--pipeline", default="default", choices=tuple(MLIR_PIPELINES))
    sm.add_argument("--passes", help="Custom mlir-opt pass flags")
    sm.add_argument("--target", default="cpu", choices=tuple(PJRT_TARGETS))
    sm.add_argument("--pjrt-plugin", help="Path to custom PJRT plugin shared library")
    sm.add_argument("--emit-llvm", action="store_true", help="Translate lowered MLIR to LLVM IR")
    sm.add_argument("--mlir-opt", dest="mlir_opt", help="Explicit mlir-opt executable path")
    sm.add_argument("--mlir-translate", dest="mlir_translate", help="Explicit mlir-translate path")
    sm.add_argument("--run", action="store_true", help="Execute MLIR lowering")
    sm.set_defaults(func=cmd_mlir)

    # route
    sr = sub.add_parser("route", help="Match a Tawjih file to optimal hardware/compiler settings")
    sr.add_argument("ref", help="Tawjih file ID, number (e.g. 1.1.1), or alias")
    sr.add_argument("--profile", help="Path to hardware/profile.json")
    sr.add_argument("--apply", action="store_true", help="Save route to hardware/routes.json and tag node")
    sr.add_argument("--yes", action="store_true", help="Confirm modifying project files")
    sr.set_defaults(func=cmd_route)

    return p


def main(argv=None):
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        if args.cmd == "affinity" and args.target and args.target[0] == "--":
            args.target = args.target[1:]
        return args.func(args)
    except Die:
        return 1
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 1


if __name__ == "__main__":
    sys.exit(main())
