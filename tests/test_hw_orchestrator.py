"""Tests for plugins/hw_orchestrator.py: hardware topology parsing,
core/NUMA affinity scripts, LLVM/Clang + LLVM-MCA compilation jobs,
MLIR/PJRT manifests, policy enforcement, and Tawjih node routing."""
import contextlib
import io
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plugins"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import hw_orchestrator as hw  # noqa: E402
from test_tawjih import Base  # noqa: E402


class HwOrchestratorTests(Base):
    def setUp(self):
        super().setUp()
        self.tree()
        self.fill(
            "1.1.1",
            instructions="Vectorize matrix dot product with AVX2.",
            code="int dot_kernel(int n) { return n * 2; }\n",
        )

    def hw(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = hw.main(["-p", self.dir] + list(args))
        return code, out.getvalue(), err.getvalue()

    # ----------------------------------------------------- probe & topology
    def test_parse_cpu_flags_and_numa(self):
        sample_cpuinfo = (
            "processor\t: 0\n"
            "model name\t: AMD EPYC 9654 96-Core Processor\n"
            "flags\t\t: fpu vme de pse avx avx2 fma avx512f avx512_vnni\n"
        )
        isa = hw.parse_cpu_flags(sample_cpuinfo)
        self.assertEqual(isa, ["avx", "avx2", "avx512_vnni", "avx512f", "fma"])

        numactl_out = (
            "available: 2 nodes (0-1)\n"
            "node 0 cpus: 0 1 2 3\n"
            "node 1 cpus: 4 5 6 7\n"
        )
        nodes = hw.parse_numa_nodes(sys_node_dir="/nonexistent", numactl_text=numactl_out)
        self.assertEqual(nodes, [
            {"node": 0, "cpus": "0,1,2,3"},
            {"node": 1, "cpus": "4,5,6,7"},
        ])

    def test_probe_json_and_save(self):
        code, out, err = self.hw("probe", "--json", "--save")
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        self.assertEqual(data["schema"], "tawjih.hardware.v1")
        self.assertGreaterEqual(data["cpu"]["logical_cpus"], 1)
        prof_file = self.root / "hardware" / "profile.json"
        self.assertTrue(prof_file.is_file())
        saved = json.loads(prof_file.read_text(encoding="utf-8"))
        self.assertEqual(saved["arch"], data["arch"])

    # ------------------------------------------------------------- affinity
    def test_core_list_and_bitmask(self):
        cores = hw.parse_core_list("0-2,4", max_cpus=8)
        self.assertEqual(cores, [0, 1, 2, 4])
        self.assertEqual(hw.cores_to_bitmask(cores), "0x17")

        code, _, err = self.hw("affinity", "--cores", "9999", "--", "echo", "hi")
        self.assertEqual(code, 1)
        self.assertIn("out of range", err)

    def test_affinity_plan_and_policy_guard(self):
        code, out, err = self.hw(
            "affinity", "--name", "winbind", "--cores", "0",
            "--target-os", "windows", "--", "python", "-V"
        )
        self.assertEqual(code, 0, err)
        self.assertIn("plan only", out)
        ps1 = self.root / "hardware" / "affinity" / "winbind.ps1"
        self.assertTrue(ps1.is_file())
        self.assertIn("ProcessorAffinity = 1", ps1.read_text(encoding="utf-8"))

        # Policy blocks execution when allow_code is false
        (self.root / "tawjih.policy.json").write_text('{"allow_code": false}')
        code, _, err = self.hw(
            "affinity", "--cores", "0", "--run", "--", sys.executable, "-c", "print(1)"
        )
        self.assertEqual(code, 1)
        self.assertIn("allow_code", err)

    # ---------------------------------------------------- compile & llvm-mca
    def test_compile_node_plan_and_run_with_fake_toolchain(self):
        # Plan mode first: extracts 1.1.1 code side and writes build.json without compiling
        code, out, err = self.hw("compile", "1.1.1", "--name", "dotk", "--mca")
        self.assertEqual(code, 0, err)
        self.assertIn("plan only", out)
        bdir = self.root / "hardware" / "builds" / "dotk"
        self.assertTrue((bdir / "build.json").is_file())
        self.assertFalse((bdir / "dotk").exists())

        # Create cross-platform Python stand-ins for clang and llvm-mca
        fake_cc = self.root / "fake_clang.py"
        fake_cc.write_text(
            "import sys\n"
            "out = sys.argv[sys.argv.index('-o') + 1]\n"
            "open(out, 'w').write('compiled_or_asm')\n",
            encoding="utf-8",
        )
        fake_mca = self.root / "fake_mca.py"
        fake_mca.write_text(
            "import sys\n"
            "print('IPC: 3.45 | Block RThroughput: 0.5')\n",
            encoding="utf-8",
        )
        cc_wrap = self.root / ("fake_cc.bat" if os.name == "nt" else "fake_cc.sh")
        mca_wrap = self.root / ("fake_mca.bat" if os.name == "nt" else "fake_mca.sh")
        if os.name == "nt":
            cc_wrap.write_text('@"%s" "%s" %%*\n' % (sys.executable, fake_cc))
            mca_wrap.write_text('@"%s" "%s" %%*\n' % (sys.executable, fake_mca))
        else:
            cc_wrap.write_text('#!/bin/sh\nexec "%s" "%s" "$@"\n' % (sys.executable, fake_cc))
            mca_wrap.write_text('#!/bin/sh\nexec "%s" "%s" "$@"\n' % (sys.executable, fake_mca))
            cc_wrap.chmod(0o755)
            mca_wrap.chmod(0o755)

        code, out, err = self.hw(
            "compile", "1.1.1", "--name", "dotk",
            "--compiler", str(cc_wrap),
            "--mca", "--llvm-mca", str(mca_wrap),
            "--run",
        )
        self.assertEqual(code, 0, err)
        self.assertIn("LLVM-MCA report:", out)
        self.assertIn("IPC: 3.45", (bdir / "dotk_mca.txt").read_text(encoding="utf-8"))
        # Verify job record was registered in models/jobs/
        jobs = list((self.root / "models" / "jobs").iterdir())
        self.assertEqual(len(jobs), 1)

    # ---------------------------------------------------------- MLIR / PJRT
    def test_mlir_plan_and_run(self):
        src = self.root / "matmul.mlir"
        src.write_text("module { func.func @main() { return } }\n", encoding="utf-8")

        code, out, err = self.hw(
            "mlir", str(src), "--name", "mm", "--pipeline", "linalg-to-llvm",
            "--target", "cuda", "--emit-llvm"
        )
        self.assertEqual(code, 0, err)
        self.assertIn("plan only", out)
        manifest = json.loads(
            (self.root / "hardware" / "mlir" / "mm" / "mm_pjrt.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["pjrt"]["env"]["PJRT_DEVICE"], "GPU")

        fake_opt = self.root / ("fake_opt.bat" if os.name == "nt" else "fake_opt.sh")
        fake_py = self.root / "fake_mlir_tool.py"
        fake_py.write_text(
            "import sys\n"
            "out = sys.argv[sys.argv.index('-o') + 1]\n"
            "open(out, 'w').write('lowered_ir')\n",
            encoding="utf-8",
        )
        if os.name == "nt":
            fake_opt.write_text('@"%s" "%s" %%*\n' % (sys.executable, fake_py))
        else:
            fake_opt.write_text('#!/bin/sh\nexec "%s" "%s" "$@"\n' % (sys.executable, fake_py))
            fake_opt.chmod(0o755)

        code, out, err = self.hw(
            "mlir", str(src), "--name", "mm",
            "--mlir-opt", str(fake_opt),
            "--mlir-translate", str(fake_opt),
            "--emit-llvm", "--run",
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(
            (self.root / "hardware" / "mlir" / "mm" / "mm.ll").read_text(encoding="utf-8"),
            "lowered_ir",
        )

    # --------------------------------------------------------------- route
    def test_route_matches_hardware_and_respects_locks(self):
        prof = {
            "arch": "x86_64",
            "cpu": {"logical_cpus": 16, "isa": ["avx2", "avx512f"]},
            "numa": [{"node": 0, "cpus": "0-7"}],
            "gpus": [],
        }
        prof_path = self.root / "hardware" / "profile.json"
        prof_path.parent.mkdir(parents=True, exist_ok=True)
        prof_path.write_text(json.dumps(prof), encoding="utf-8")

        code, out, err = self.hw("route", "1.1.1", "--apply", "--yes")
        self.assertEqual(code, 0, err)
        self.assertIn("-mavx512f", out)
        nid = self.store().resolve("1.1.1")
        self.assertIn("hw:native-cpu", self.store().nodes[nid].tags)

        # Locked files cannot be mutated by route --apply
        self.cli("new", "LockedKernel", "--parent", "1.1")
        self.fill("1.1.2", instructions="CUDA kernel", code="__global__ void k(){}")
        self.cli("lock", "1.1.2")
        code, _, err = self.hw("route", "1.1.2", "--apply", "--yes")
        self.assertEqual(code, 1)
        self.assertIn("locked", err)


if __name__ == "__main__":
    unittest.main()
