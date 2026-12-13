"""Tests for hardware orchestration (hw), bounded autonomous agents (agent),
and hybrid local/cloud model routing with circuit breakers (route).

Standard-library unittest only, inheriting Base from test_tawjih.
Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_tawjih import Base, tawjih  # noqa: E402


class TestHardwareOrchestration(Base):
    def setUp(self):
        super().setUp()
        self.tree()
        self.nid = self.store().resolve("1.1.1")

    def test_cpu_flags_numa_and_core_parsing(self):
        sample_cpuinfo = (
            "processor\t: 0\n"
            "flags\t\t: fpu vme sse4_2 avx avx2 fma avx512f bmi2\n"
        )
        isa = tawjih.parse_cpu_flags(sample_cpuinfo)
        self.assertEqual(isa, ["avx", "avx2", "avx512f", "bmi2", "fma", "sse4_2"])

        numa_txt = (
            "available: 2 nodes (0-1)\n"
            "node 0 cpus: 0 1 2 3\n"
            "node 1 cpus: 4 5 6 7\n"
        )
        nodes = tawjih.parse_numa_nodes(sys_node_dir="/nonexistent", numactl_text=numa_txt)
        self.assertEqual(nodes, [
            {"node": 0, "cpus": "0,1,2,3"},
            {"node": 1, "cpus": "4,5,6,7"},
        ])

        cores = tawjih.parse_core_list("0-2,5,7-8", max_cpus=16)
        self.assertEqual(cores, [0, 1, 2, 5, 7, 8])
        # bits 0,1,2 -> 7; bit 5 -> 32; bits 7,8 -> 128+256=384 => total 423 = 0x1a7
        self.assertEqual(tawjih.cores_to_bitmask(cores), "0x1a7")

        with self.assertRaises(tawjih.Die):
            tawjih.parse_core_list("0-99", max_cpus=8)

    def test_hw_probe_saves_profile_json(self):
        code, out, err = self.cli("hw", "probe", "--save", "--json")
        self.assertEqual(code, 0, err)
        prof = json.loads(out)
        self.assertEqual(prof["schema"], "tawjih.hardware.v1")
        self.assertGreaterEqual(prof["cpu"]["logical_cpus"], 1)
        self.assertTrue((self.root / "hardware" / "profile.json").is_file())

    def test_hw_affinity_plans_and_policy_gates_execution(self):
        code, out, err = self.cli(
            "hw", "affinity", "--name", "fast", "--cores", "0",
            "--target-os", "linux", "--", "python3", "-V",
        )
        self.assertEqual(code, 0, err)
        self.assertIn("plan only", out)
        self.assertTrue((self.root / "hardware" / "affinity" / "fast.sh").is_file())

        # Execution must fail while allow_hardware_control is false (default)
        code_run, _, err_run = self.cli(
            "hw", "affinity", "--cores", "0", "--run", "--",
            sys.executable, "-c", "print('ok')",
        )
        self.assertNotEqual(code_run, 0)
        self.assertIn("allow_hardware_control", err_run)

    def test_hw_compile_and_mlir_plans(self):
        self.fill("1.1.1", code="int add(int a, int b) { return a + b; }")
        code, out, err = self.cli(
            "hw", "compile", "1.1.1", "--name", "vecadd", "--mca",
        )
        self.assertEqual(code, 0, err)
        self.assertIn("LLVM-MCA", out)
        manifest = json.loads(
            (self.root / "hardware" / "builds" / "vecadd" / "build.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["node_or_label"], self.nid)
        self.assertTrue(manifest["mca_report"].endswith("vecadd_mca.txt"))

        mlir_src = self.root / "sample.mlir"
        mlir_src.write_text("module {}\n", encoding="utf-8")
        code_m, out_m, err_m = self.cli(
            "hw", "mlir", str(mlir_src), "--name", "kern",
            "--pipeline", "linalg-to-llvm", "--target", "cpu", "--emit-llvm",
        )
        self.assertEqual(code_m, 0, err_m)
        self.assertIn("PJRT env", out_m)
        pjrt_cfg = json.loads(
            (self.root / "hardware" / "mlir" / "kern" / "kern_pjrt.json").read_text(encoding="utf-8")
        )
        self.assertEqual(pjrt_cfg["pjrt"]["target"], "cpu")
        self.assertEqual(pjrt_cfg["pjrt"]["env"]["PJRT_DEVICE"], "CPU")

    def test_hw_route_and_firmware_policy_gate(self):
        self.fill("1.1.1", instructions="Optimize AVX2 SIMD vector loop")
        code, out, err = self.cli("hw", "route", "1.1.1", "--apply", "--yes")
        self.assertEqual(code, 0, err)
        self.assertIn("Applied route", out)
        node = self.store().nodes[self.nid]
        self.assertTrue(any(t.startswith("hw:") for t in node.tags))
        routes = json.loads(
            (self.root / "hardware" / "routes.json").read_text(encoding="utf-8")
        )
        self.assertIn(self.nid, routes["routes"])

        # Firmware update blocked by default policy
        code_fw, _, err_fw = self.cli("hw", "firmware", "update", "--run", "--yes")
        self.assertNotEqual(code_fw, 0)
        self.assertIn("allow_firmware_update", err_fw)


class TestAutonomousAgents(Base):
    def setUp(self):
        super().setUp()
        self.tree()
        self.nid = self.store().resolve("1.1.1")
        self.fill("1.1.1", human="Compute square", instructions="Return x*x")

    def test_agent_dry_run_and_policy_turn_cap(self):
        # Set policy max_agent_turns to 4
        pol_path = self.root / "tawjih.policy.json"
        pol_path.write_text(
            json.dumps({"max_agent_turns": 4, "sandbox_isolation": "strict"}),
            encoding="utf-8",
        )
        code, out, err = self.cli(
            "agent", "run", "Refactor node 1.1.1", "--max-turns", "20", "--json",
        )
        self.assertEqual(code, 0, err)
        trace = json.loads(out)
        self.assertEqual(trace["status"], "planned")
        # Clamped to policy max_agent_turns = 4
        self.assertEqual(trace["policy"]["max_agent_turns"], 4)
        self.assertEqual(trace["policy"]["sandbox_isolation"], "strict")

    def test_agent_loop_stages_proposal_and_verifies(self):
        mock_queue = [
            # 1. Planner response
            {
                "summary": "Read 1.1.1 and stage a clean Python implementation",
                "target_nodes": [self.nid],
                "steps": [{"step": 1, "action": "propose", "target": self.nid, "detail": "Add square(x)"}],
            },
            # 2. Executor turn 1: read_node
            {
                "thought": "Inspect current node contents",
                "tool": "read_node",
                "args": {"ref": "1.1.1"},
            },
            # 3. Executor turn 2: invalid Python syntax (should be rejected by static verifier)
            {
                "thought": "Try staging code",
                "tool": "propose_stage",
                "args": {"ref": "1.1.1", "code": "def broken(:\n    pass"},
            },
            # 4. Executor turn 3: valid Python code
            {
                "thought": "Stage valid Python function",
                "tool": "propose_stage",
                "args": {
                    "ref": "1.1.1",
                    "instructions": "Compute x squared deterministically",
                    "code": "def square(x):\n    return x * x\n",
                },
            },
            # 5. Executor turn 4: finish
            {
                "thought": "Proposal staged cleanly",
                "tool": "finish",
                "args": {"summary": "Staged square(x) for node 1.1.1"},
            },
            # 6. Verifier response
            {
                "approved": True,
                "issues": [],
                "notes": "Code parses cleanly and meets the goal.",
            },
        ]

        trace, trace_f = tawjih.run_agent_loop(
            root=self.root,
            goal="Implement square(x) in 1.1.1",
            max_turns=6,
            dry_run=False,
            verify=True,
            mock_responses=mock_queue,
        )
        self.assertTrue(trace_f.is_file())
        self.assertEqual(trace["status"], "completed")
        self.assertEqual(len(trace["staged_files"]), 1)
        # Turn 2 failed syntax check; Turn 3 succeeded
        self.assertIn("error", trace["turns"][1]["observation"])
        self.assertEqual(trace["turns"][2]["observation"]["status"], "staged")
        # Canonical node must NOT be overwritten directly
        self.assertEqual(self.store().nodes[self.nid].code, "")
        # Staged proposal file must exist inside stage/
        staged_file = self.root / trace["staged_files"][0]["stage_path"]
        self.assertTrue(staged_file.is_file())

    def test_agent_loop_detection_and_strict_privacy(self):
        self.cli("tag", "1.1.1", "private")
        pol_path = self.root / "tawjih.policy.json"
        pol_path.write_text(
            json.dumps({"sandbox_isolation": "strict", "max_agent_turns": 5}),
            encoding="utf-8",
        )
        mock_queue = [
            {"summary": "Inspect 1.1.1", "target_nodes": [self.nid], "steps": []},
            {"thought": "Read private node", "tool": "read_node", "args": {"ref": "1.1.1"}},
            {"thought": "Retry same read", "tool": "read_node", "args": {"ref": "1.1.1"}},
        ]
        trace, _ = tawjih.run_agent_loop(
            root=self.root,
            goal="Read private node",
            dry_run=False,
            verify=False,
            mock_responses=mock_queue,
        )
        self.assertIn("blocked under strict sandbox_isolation", trace["turns"][0]["observation"]["error"])
        self.assertEqual(trace["status"], "aborted_loop")

        code, out, err = self.cli("agent", "list")
        self.assertEqual(code, 0, err)
        self.assertIn("aborted_loop", out)


class TestHybridRouter(Base):
    def setUp(self):
        super().setUp()
        self.tree()
        self.nid = self.store().resolve("1.1.1")
        providers_cfg = {
            "default": "local_ollama",
            "providers": {
                "local_ollama": {
                    "kind": "ollama",
                    "url": "http://127.0.0.1:11434",
                    "model": "qwen2.5-coder:7b",
                },
                "cloud_openai": {
                    "kind": "openai",
                    "url": "https://api.openai.com/v1",
                    "model": "gpt-4o",
                    "api_key_env": "OPENAI_API_KEY",
                },
            },
            "fallback": {"local_ollama": ["cloud_openai"]},
        }
        (self.root / "providers.json").write_text(
            json.dumps(providers_cfg, indent=2), encoding="utf-8",
        )

    def test_workload_estimation_and_local_preference(self):
        self.assertEqual(tawjih.estimate_tokens(""), 0)
        self.assertGreater(tawjih.estimate_tokens("توجيه أوامر الآلة في بايثون"), 5)

        self.fill("1.1.1", human="Simple formatting helper", code="x = 1")
        code, out, err = self.cli("route", "explain", "1.1.1", "--json")
        self.assertEqual(code, 0, err)
        dec = json.loads(out)
        self.assertEqual(dec["selected"]["provider"], "local_ollama")
        self.assertEqual(dec["selected"]["tier"], "local")

    def test_policy_and_private_tag_block_cloud_providers(self):
        self.cli("tag", "1.1.1", "private", "complex")
        dec = tawjih.select_route(self.root, node=self.store().nodes[self.nid], prefer_local=False)
        self.assertEqual(dec["selected"]["provider"], "local_ollama")
        rej = {r["provider"]: r["reason"] for r in dec["rejected"]}
        self.assertIn("cloud_openai", rej)
        self.assertIn("local-only/private", rej["cloud_openai"])

        # Enforce allow_network = "local"
        (self.root / "tawjih.policy.json").write_text(
            json.dumps({"allow_network": "local"}), encoding="utf-8",
        )
        self.cli("untag", "1.1.1", "private")
        dec2 = tawjih.select_route(self.root, node=self.store().nodes[self.nid], prefer_local=False)
        self.assertEqual(dec2["selected"]["provider"], "local_ollama")
        rej2 = {r["provider"]: r["reason"] for r in dec2["rejected"]}
        self.assertIn("allow_network=local", rej2["cloud_openai"])

    def test_circuit_breaker_lifecycle_and_cli(self):
        cb = tawjih.CircuitBreakerStore(self.root, failure_threshold=2, cooldown_seconds=60)
        self.assertEqual(cb.state("local_ollama"), "closed")
        cb.record_failure("local_ollama", "timeout 1")
        self.assertEqual(cb.state("local_ollama"), "closed")
        cb.record_failure("local_ollama", "timeout 2")
        self.assertEqual(cb.state("local_ollama"), "open")

        # When local_ollama circuit is open, router fails over to cloud_openai
        dec = tawjih.select_route(self.root, node=self.store().nodes[self.nid])
        self.assertEqual(dec["selected"]["provider"], "cloud_openai")

        # After cooldown elapses, circuit transitions to half-open
        opened_ts = cb.data["providers"]["local_ollama"]["opened_at"]
        self.assertEqual(cb.state("local_ollama", now=opened_ts + 65), "half-open")

        # CLI trip / status / reset / apply
        self.cli("route", "reset")
        code_s, out_s, err_s = self.cli("route", "status", "--json")
        self.assertEqual(code_s, 0, err_s)
        rows = json.loads(out_s)
        self.assertEqual(len(rows), 2)

        self.cli("route", "trip", "cloud_openai")
        code_a, out_a, err_a = self.cli("route", "explain", "1.1.1", "--apply", "--yes")
        self.assertEqual(code_a, 0, err_a)
        self.assertIn("Applied provider 'local_ollama'", out_a)
        self.assertEqual(self.store().nodes[self.nid].model, "local_ollama")


if __name__ == "__main__":
    unittest.main()
