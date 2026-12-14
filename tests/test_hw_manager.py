"""Tests for AMD and Intel GPUs from the kernel, hw plan, hw bench and
hw report (tawjihlib/sysinfo.py, hwplan.py and hardware.py)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from test_tawjih import Base, tawjih

G = 2 ** 30


def gpu(index, free, vendor="nvidia", busy=0, power=100, numa=None):
    return {"index": index, "vendor": vendor, "name": "GPU%d" % index,
            "free": free * G, "busy": busy, "power": power,
            "numa_node": numa, "env": tawjih.VISIBLE_ENV[vendor]}


def est(total_gib, weights_gib=None):
    return {"total": total_gib * G, "per_gpu_fixed": G // 2,
            "parts": {"weights": (weights_gib or total_gib) * G}}


class TestDrmGpus(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "a Linux /sys tree (symlinks, colons)")
    def test_amd_and_intel_from_sysfs(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            ids = root / "pci.ids"
            ids.write_text("1002  Advanced Micro Devices, Inc. [AMD/ATI]\n"
                           "\t744c  Navi 31 [Radeon RX 7900 XT/7900 XTX]\n"
                           "8086  Intel Corporation\n"
                           "\t56a0  DG2 [Arc A770]\n", encoding="utf-8")
            drm = root / "drm"
            for card, pci, vendor, device in (
                    ("card0", "0000:03:00.0", "0x1002", "0x744c"),
                    ("card1", "0000:07:00.0", "0x8086", "0x56a0"),
                    ("card2", "0000:01:00.0", "0x10de", "0x2684")):
                dev = root / "devices" / pci
                dev.mkdir(parents=True)
                (dev / "vendor").write_text(vendor + "\n")
                (dev / "device").write_text(device + "\n")
                (drm / card).mkdir(parents=True)
                (drm / card / "device").symlink_to(dev)
            amd = root / "devices" / "0000:03:00.0"
            (amd / "mem_info_vram_total").write_text(str(24 * G))
            (amd / "mem_info_vram_used").write_text(str(4 * G))
            (amd / "gpu_busy_percent").write_text("37\n")
            (amd / "numa_node").write_text("1\n")
            h = amd / "hwmon" / "hwmon3"
            h.mkdir(parents=True)
            (h / "temp1_input").write_text("61000\n")
            (h / "power1_average").write_text("212000000\n")
            (drm / "card0-DP-1").mkdir()        # a connector, not a card
            got = tawjih.read_drm_gpus(str(drm), (str(ids),))
        self.assertEqual([g["vendor"] for g in got], ["amd", "intel"])
        a, i = got
        self.assertEqual(a["name"], "Navi 31 [Radeon RX 7900 XT/7900 XTX]")
        self.assertEqual((a["total"], a["used"], a["free"]),
                         (24 * G, 4 * G, 20 * G))
        self.assertEqual((a["busy"], a["temperature"], a["power"]),
                         (37, 61.0, 212.0))
        self.assertEqual(a["numa_node"], 1)
        self.assertEqual(a["env"], "HIP_VISIBLE_DEVICES")
        self.assertEqual(i["name"], "DG2 [Arc A770]")
        self.assertIsNone(i["free"])                # i915 shows no VRAM use
        self.assertEqual(i["env"], "ZE_AFFINITY_MASK")

    def test_nvidia_rows(self):
        rows = tawjih.parse_nvidia(
            "0, NVIDIA A100-SXM4-80GB, 81920, 1024, 80896, 3, 34, 61.2, "
            "400.00, 00000000:07:00.0\n")
        self.assertEqual(rows[0]["free"], 80896 * 2 ** 20)
        self.assertEqual(rows[0]["pci"], "0000:07:00.0")
        self.assertEqual(rows[0]["power_limit"], 400.0)


class TestPlan(unittest.TestCase):
    NUMA = [{"node": 0, "cpus": "0-7"}, {"node": 1, "cpus": "8-15"}]

    def plan(self, e, gpus, strategy="balanced", ram=64 * G, **kw):
        return tawjih.plan_resources(e, gpus, 16, self.NUMA, ram, strategy,
                                     **kw)

    def test_balanced_takes_fewest_with_most_free(self):
        gpus = [gpu(0, 20), gpu(1, 80), gpu(2, 40), gpu(3, 80)]
        p = self.plan(est(100), gpus)
        self.assertTrue(p["feasible"])
        self.assertEqual([g["index"] for g in p["gpus"]], [1, 3])
        self.assertEqual(p["env"]["CUDA_VISIBLE_DEVICES"], "1,3")
        self.assertEqual(p["tensor_parallel"], 2)

    def test_performance_powers_of_two_and_idle_first(self):
        gpus = [gpu(0, 40, busy=90), gpu(1, 40), gpu(2, 40), gpu(3, 40),
                gpu(4, 40)]
        p = self.plan(est(100), gpus, "performance-priority")
        # three would hold it; four is the next power of two
        self.assertEqual(p["tensor_parallel"], 4)
        self.assertNotIn(0, [g["index"] for g in p["gpus"]])

    def test_energy_prefers_low_power(self):
        gpus = [gpu(0, 80, power=300), gpu(1, 80, power=60)]
        p = self.plan(est(30), gpus, "energy-efficient")
        self.assertEqual([g["index"] for g in p["gpus"]], [1])

    def test_memory_priority_adds_one_when_tight(self):
        gpus = [gpu(0, 40), gpu(1, 40), gpu(2, 40)]
        p = self.plan(est(78), gpus, "memory-priority")
        self.assertEqual(p["tensor_parallel"], 3)
        p = self.plan(est(78), gpus, "balanced")
        self.assertEqual(p["tensor_parallel"], 2)

    def test_vendors_are_not_mixed_and_numa_follows_gpus(self):
        gpus = [gpu(0, 30, numa=1), gpu(0, 30, "amd", numa=0),
                gpu(1, 30, "amd", numa=0)]
        p = self.plan(est(50), gpus)
        self.assertEqual({g["vendor"] for g in p["gpus"]}, {"amd"})
        self.assertEqual(p["env"]["HIP_VISIBLE_DEVICES"], "0,1")
        self.assertEqual(p["numa"], 0)
        self.assertEqual(p["cores"], list(range(1, 8)))   # core 0 kept

    def test_cpu_fallback_and_nothing_fits(self):
        p = self.plan(est(30), [gpu(0, 8)])
        self.assertEqual(p["device"], "cpu")
        self.assertTrue(p["feasible"])
        p = self.plan(est(300), [gpu(0, 8)], ram=64 * G)
        self.assertFalse(p["feasible"])
        self.assertIsNone(p["device"])
        p = self.plan(est(5), [gpu(0, 80)], "cpu-priority")
        self.assertEqual(p["device"], "cpu")

    def test_manual(self):
        p = self.plan(est(10), [gpu(0, 80), gpu(1, 80)], "manual",
                      manual_gpus=[1], manual_cores=[2, 3])
        self.assertEqual(p["env"]["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(p["cores"], [2, 3])
        with self.assertRaises(ValueError):
            self.plan(est(10), [gpu(0, 80)], "manual", manual_gpus=[7])
        with self.assertRaises(ValueError):
            self.plan(est(10), [], "fastest")


class TestBenchLogic(unittest.TestCase):
    def test_candidates(self):
        c = tawjih.parse_candidate("cores=0-3 threads=4 OMP_PROC_BIND=close "
                                   "label=four")
        self.assertEqual(c["label"], "four")
        self.assertEqual(c["cores"], "0-3")
        self.assertEqual(c["env"], {"OMP_NUM_THREADS": "4",
                                    "MKL_NUM_THREADS": "4",
                                    "OMP_PROC_BIND": "close"})
        for bad in ("cores", "speed=fast"):
            with self.assertRaises(ValueError):
                tawjih.parse_candidate(bad)

    def test_round_robin(self):
        self.assertEqual(tawjih.bench_order([1, 2], 2, 1), [
            (0, "warmup"), (1, "warmup"), (0, "measure"), (1, "measure"),
            (0, "measure"), (1, "measure")])

    def res(self, label, secs, fail=0, hot=False):
        runs = [{"seconds": s, "exit": 0} for s in secs] + \
            [{"seconds": 1, "exit": 1}] * fail
        return {"label": label, "hot": hot, "runs": runs,
                "summary": tawjih.bench_summary(runs)}

    def test_compare(self):
        rs = [self.res("baseline", [1.0, 1.02, 0.98, 1.01, 0.99]),
              self.res("fast", [0.8, 0.81, 0.79, 0.8, 0.82]),
              self.res("faster-but-noisy", [0.7, 0.72, 1.3, 0.71, 1.4]),
              self.res("tiny", [0.99, 0.98, 0.99, 0.985, 0.99]),
              self.res("broken", [0.5, 0.5, 0.5, 0.5], fail=1),
              self.res("hot", [0.6, 0.6, 0.6, 0.6, 0.6], hot=True)]
        self.assertEqual(tawjih.bench_compare(rs, 5), "fast")
        why = {r["label"]: r["why"] for r in rs}
        self.assertIn("overlap", why["faster-but-noisy"])
        self.assertIn("less than 3%", why["tiny"])
        self.assertIn("failed", why["broken"])
        self.assertIn("temperature", why["hot"])
        rs = [self.res("baseline", [1.0]), self.res("fast", [0.5])]
        self.assertIsNone(tawjih.bench_compare(rs, 1))   # too few runs

    def test_report_formats(self):
        rows = [{"a": 1, "b": [1, 2]}, {"a": None, "c": "x|y"}]
        md = tawjih.report_markdown("T", [("S", rows), ("Note", "text")])
        self.assertIn("| a | b | c |", md)
        self.assertIn("x\\|y", md)
        csv_ = tawjih.report_csv(rows)
        self.assertEqual(csv_.splitlines()[0], "a,b,c")
        self.assertIn('"1, 2"', csv_)


SLEEP = [sys.executable, "-c",
         "import os, time; time.sleep(float(os.environ.get('S', '0.25')))"]


class TestHwCommands(Base):
    def allow(self, **kv):
        (self.root / "tawjih.policy.json").write_text(json.dumps(kv),
                                                      encoding="utf-8")

    def test_bench_measures_approves_and_reports(self):
        args = ["hw", "bench", "nap", "--try", "S=0.02 label=short",
                "--repeat", "3", "--warmup", "0"]
        code, out, _ = self.cli(*args, "--", *SLEEP)
        self.assertEqual(code, 0)
        self.assertIn("plan only", out)
        self.allow(allow_code=False)
        code, _, err = self.cli(*args, "--run", "--", *SLEEP)
        self.assertNotEqual(code, 0)                 # the policy says no
        self.allow(allow_code=True)
        code, out, err = self.cli(*args, "--run", "--json", "--", *SLEEP)
        self.assertEqual(code, 0, err)
        rec = json.loads(out[out.index("{"):])
        self.assertEqual(rec["winner"], "short")
        self.assertEqual(len(rec["results"][1]["runs"]), 3)
        rid = rec["id"]
        self.assertTrue((self.root / "hardware" / "bench" /
                         ("%s.md" % rid)).is_file())
        code, out, err = self.cli("hw", "bench", "nap", "--approve", rid)
        self.assertEqual(code, 0, err)
        plan = json.loads((self.root / "hardware" / "plans" /
                           "nap.json").read_text("utf-8"))
        self.assertEqual(plan["env"], {"S": "0.02"})
        self.assertEqual(plan["candidate"], "short")
        self.cli("hw", "bench", "nap", "--approve", rid)
        self.assertTrue((self.root / "hardware" / "plans" /
                         "nap.previous.json").is_file())
        code, out, _ = self.cli("hw", "report", "bench", "--format", "csv")
        self.assertIn("short", out)
        self.assertEqual(out.splitlines()[0].split(",")[0], "candidate")
        code, out, _ = self.cli("hw", "report", "audit", "--format", "json")
        actions = [r["action"] for r in json.loads(out)["rows"]]
        self.assertIn("hw bench --run", actions)
        self.assertIn("hw bench --approve", actions)
        code, out, _ = self.cli("hw", "report", "plans", "-o", "p.md")
        self.assertTrue((self.root / "p.md").is_file())

    def test_plan_saves_and_runs_on_the_processor(self):
        target = [sys.executable, "-c", "import os; open('threads.txt', 'w')"
                  ".write(os.environ['OMP_NUM_THREADS'])"]
        code, out, err = self.cli("hw", "plan", "small", "--params", "10M",
                                  "--strategy", "cpu-priority",
                                  "--preserve-cores", "0", "--save", "--",
                                  *target)
        self.assertEqual(code, 0, err)
        self.assertIn("on the processor", out)
        saved = json.loads((self.root / "hardware" / "plans" /
                            "small.json").read_text("utf-8"))
        self.assertEqual(saved["device"], "cpu")
        self.allow(allow_code=False)
        code, _, err = self.cli("hw", "plan", "small", "--params", "10M",
                                "--strategy", "cpu-priority",
                                "--preserve-cores", "0", "--run", "--",
                                *target)
        self.assertNotEqual(code, 0)
        self.assertIn("allow_code", err)
        self.allow(allow_code=True)
        code, _, err = self.cli("hw", "plan", "small", "--params", "10M",
                                "--strategy", "cpu-priority",
                                "--preserve-cores", "0", "--run", "--",
                                *target)
        self.assertEqual(code, 0, err)
        self.assertEqual((self.root / "threads.txt").read_text(),
                         str(os.cpu_count()))

    def test_plan_too_big_and_manual_checks(self):
        code, out, err = self.cli("hw", "plan", "huge", "--params", "5T",
                                  "--json")
        self.assertEqual(code, 0, err)
        self.assertFalse(json.loads(out)["feasible"])
        code, _, err = self.cli("hw", "plan", "x", "--params", "1B",
                                "--gpus", "0")
        self.assertNotEqual(code, 0)
        self.assertIn("--strategy manual", err)

    def test_report_inventory_and_sensors(self):
        for kind in ("inventory", "sensors"):
            for fmt in ("md", "csv", "json"):
                code, out, err = self.cli("hw", "report", kind, "--format",
                                          fmt)
                self.assertEqual(code, 0, err)
        code, _, err = self.cli("hw", "report", "bench")
        self.assertNotEqual(code, 0)
        self.assertIn("no bench runs", err)


if __name__ == "__main__":
    unittest.main()


MIB = 2 ** 20
MIXED = [
    {"index": 0, "name": "NVIDIA H100", "util": 40.0, "used": 1000 * MIB,
     "total": 81920 * MIB, "free": 80920 * MIB, "vendor": "nvidia",
     "tag": "0"},
    {"index": 0, "name": "Navi 31 [Radeon RX 7900 XTX]", "util": 37.0,
     "used": 4096 * MIB, "total": 24576 * MIB, "free": 20480 * MIB,
     "vendor": "amd", "tag": "A0"},
    {"index": 0, "name": "DG2 [Arc A770]", "util": None, "used": None,
     "total": None, "free": None, "vendor": "intel", "tag": "I0"}]


class TestEveryMakerOnTheBoards(Base):
    def test_top_shows_amd_and_intel(self):
        from tawjihlib.home import Paint
        from tawjihlib.monitor import Project, System, render
        from tawjihlib.commands import display_width
        proj = Project(self.root)
        s = System(self.root).sample()
        s["gpu"] = [dict(g) for g in MIXED]
        lines, _ = render(s, proj.snapshot(), proj.tree(), 130, 36, 0, None,
                          2.0, Paint(None), True, "", min_free=8000)
        for line in lines:
            self.assertEqual(display_width(line), 130, line)
        text = "\n".join(lines)
        for tag in ("GPU0", "GPUA0", "GPUI0", "VRAM0", "VRAMA0", "VRAMI0"):
            self.assertIn(tag, text)
        self.assertIn("not shown by intel", text)
        self.assertIn("free for auto: 0 ", text)       # NVIDIA's only

    def test_dashboard_state(self):
        from unittest import mock
        from tawjihlib.dashboard import Board
        with mock.patch("tawjihlib.monitor.System._gpus",
                        lambda self, now: [dict(g) for g in MIXED]):
            s = Board(self.root, min_free=8000).snapshot()["system"]
        self.assertEqual([g["tag"] for g in s["gpus"]], ["0", "A0", "I0"])
        self.assertEqual(s["gpus"][1]["free_mib"], 20480)
        self.assertIsNone(s["gpus"][2]["total_mib"])
        self.assertEqual(s["free_gpus"], [0])       # AMD's 0 is not CUDA's

    @unittest.skipIf(os.name == "nt", "Windows has no /sys/class/drm")
    def test_health_lists_them(self):
        from unittest import mock
        import tawjihlib.health as health
        amd = {"index": 0, "vendor": "amd", "name": "Navi 31", "total":
               24 * G, "free": 20 * G, "used": 4 * G, "busy": 37}
        intel = {"index": 0, "vendor": "intel", "name": "Arc A770",
                 "total": None, "free": None, "used": None, "busy": None}
        with mock.patch.object(health, "read_drm_gpus",
                               lambda: [amd, intel]), \
                mock.patch.object(health, "gpu_list", lambda: None):
            rep = health.report(self.dir, local_only=True)
        rows = {r[0]: r[2] for r in rep["computer"]}
        self.assertIn("20480 of 24576 MiB free, 37% busy", rows["GPU A0"])
        self.assertIn("no memory use", rows["GPU I0"])
        self.assertNotIn("GPU", [r[0] for r in rep["computer"]])

    @unittest.skipIf(os.name == "nt", "a Linux /sys tree")
    def test_other_gpus_tags(self):
        from tawjihlib.monitor import other_gpus
        with tempfile.TemporaryDirectory() as t:
            dev = Path(t) / "dev"
            dev.mkdir()
            (dev / "vendor").write_text("0x1002\n")
            (dev / "device").write_text("0x744c\n")
            (dev / "mem_info_vram_total").write_text(str(8 * G))
            (dev / "mem_info_vram_used").write_text(str(2 * G))
            drm = Path(t) / "drm"
            (drm / "card1").mkdir(parents=True)
            (drm / "card1" / "device").symlink_to(dev)
            got = other_gpus(str(drm))
        self.assertEqual(got[0]["tag"], "A0")
        self.assertEqual(got[0]["free"], 6 * G)
        self.assertIsNone(got[0]["util"])
