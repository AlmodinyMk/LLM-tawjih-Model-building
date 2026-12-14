"""Tests for run control (tawjihlib/control.py and the engine): pause,
resume, stop, cancel and skip a run while it runs in another process;
--skip, --from and --input-from; ps; hw plan --restore; and the control
statements of do."""

import json
import subprocess
import sys
import time
import unittest

from test_tawjih import Base, tawjih

SLOW = "import time\ntime.sleep(%s)\noutput = input + '%s'"


class Runs(Base):
    def slow_path(self, nap="0.8", n=4):
        for i in range(1, n + 1):
            self.cli("new", "S%d" % i)
            self.fill(str(i), human="h", code=SLOW % (nap, i))
        self.cli("path", "slow", *" TO ".join(str(i) for i in range(1, n + 1))
                 .split())

    def start(self, *extra):
        return subprocess.Popen(
            [sys.executable, tawjih.__file__, "-p", self.dir, "run", "slow",
             "--input", "go", "--allow-code"] + list(extra),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def live(self, timeout=10):
        t0, runs = time.time(), []
        while not runs and time.time() - t0 < timeout:
            runs = [r for r in tawjih.live_runs(self.root) if r[2]]
            if not runs:
                time.sleep(0.05)
        self.assertTrue(runs, "the run did not start")
        return runs[0]

    def record(self, rid):
        st = self.store()
        return tawjih.find_run_record(st, rid)

    def finish(self, proc):
        out, err = proc.communicate(timeout=60)
        return proc.returncode, out, err


class TestLiveControl(Runs):
    def setUp(self):
        super().setUp()
        self.slow_path()

    def test_stop_then_resume_carries_finished_steps(self):
        proc = self.start()
        rid = self.live()[0]
        code, out, err = self.cli("ctl", "stop", rid, "--wait", "20")
        self.assertEqual(code, 0, err)
        rc, _, perr = self.finish(proc)
        self.assertEqual(rc, 3, perr)
        self.assertIn("--resume --input-from %s" % rid, perr)
        rec = self.record(rid)
        self.assertEqual(rec["status"], "stopped")
        done = rec["steps_done"]
        self.assertTrue(1 <= len(done) < 4, done)
        self.assertEqual(rec["control"][0]["action"], "stop")
        code, out, _ = self.cli("ps", "--json")
        rows = [r for r in json.loads(out) if r["kind"] == "run"]
        self.assertEqual(rows[0]["state"], "stopped")
        # resume: the finished steps are carried, the rest run
        code, out, err = self.cli("ctl", "resume", rid)
        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip().splitlines()[-1], "go1234")
        new = self.record("last")
        self.assertEqual(new["resumed_from"], rid)
        self.assertEqual(len(new["carried"]["steps"]), len(done))
        carried = [p for p in new["steps"] if p.get("carried")]
        self.assertEqual(len(carried), len(done))
        code, out, _ = self.cli("ps", "--json")
        self.assertEqual([r for r in json.loads(out) if r["kind"] == "run"],
                         [])                      # resumed: no longer listed

    def test_pause_holds_then_resume_finishes(self):
        proc = self.start()
        rid = self.live()[0]
        code, out, err = self.cli("ctl", "pause", "slow", "--wait", "20")
        self.assertEqual(code, 0, err)
        self.assertIn("now: paused", out)
        before = tawjih.live_runs(self.root)[0][1]
        n0 = sum(p["status"] == "done" for p in before["steps"])
        time.sleep(1.5)
        after = tawjih.live_runs(self.root)[0][1]
        self.assertEqual(after["status"], "paused")
        self.assertEqual(sum(p["status"] == "done" for p in after["steps"]),
                         n0)                      # nothing ran while paused
        code, out, _ = self.cli("ps")
        self.assertIn("paused", out)
        code, out, err = self.cli("ctl", "resume", rid)
        self.assertEqual(code, 0, err)
        rc, pout, perr = self.finish(proc)
        self.assertEqual(rc, 0, perr)
        self.assertEqual(pout.strip(), "go1234")
        acts = [c["action"] for c in self.record("last")["control"]]
        self.assertEqual(acts, ["pause", "resume"])

    def test_cancel_needs_yes_and_is_not_resumed(self):
        proc = self.start()
        rid = self.live()[0]
        code, _, err = self.cli("ctl", "cancel", rid)
        self.assertNotEqual(code, 0)
        self.assertIn("--yes", err)
        code, _, err = self.cli("ctl", "cancel", rid, "--yes", "--wait",
                                "20")
        self.assertEqual(code, 0, err)
        rc, _, _ = self.finish(proc)
        self.assertEqual(rc, 3)
        self.assertEqual(self.record(rid)["status"], "cancelled")
        code, _, err = self.cli("ctl", "resume", rid)
        self.assertNotEqual(code, 0)
        self.assertIn("only a stopped run is resumed", err)

    def test_skip_a_step_that_has_not_started(self):
        proc = self.start()
        rid = self.live()[0]
        code, out, err = self.cli("ctl", "skip", rid, "3", "--with", "Z")
        self.assertEqual(code, 0, err)
        rc, pout, perr = self.finish(proc)
        self.assertEqual(rc, 0, perr)
        self.assertEqual(pout.strip(), "Z4")
        rec = self.record("last")
        sid = self.store().resolve("3")
        self.assertEqual(rec["skip"], {sid: "given"})
        step3 = [p for p in rec["steps"] if p["id"] == sid][0]
        self.assertEqual((step3["status"], step3["skip"]),
                         ("skipped", "given"))
        code, _, err = self.cli("ctl", "skip", "last", "1")
        self.assertNotEqual(code, 0)         # nothing running now

    def test_controls_need_a_running_run(self):
        code, _, err = self.cli("ctl", "pause", "slow")
        self.assertNotEqual(code, 0)
        self.assertIn("no run", err)


class TestRunOptions(Runs):
    def setUp(self):
        super().setUp()
        self.slow_path(nap="0", n=4)

    def test_skip_given_and_left_out(self):
        code, out, err = self.cli("run", "slow", "--input", "go",
                                  "--allow-code", "--skip", "2=Q")
        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip(), "Q34")
        code, out, err = self.cli("run", "slow", "--input", "go",
                                  "--allow-code", "--skip", "2")
        self.assertEqual(code, 0, err)
        rec = self.record("last")
        self.assertEqual([p["status"] for p in rec["steps"]],
                         ["done", "skipped", "skipped", "skipped"])
        code, _, err = self.cli("run", "slow", "--input", "go",
                                "--allow-code", "--skip", "9")
        self.assertNotEqual(code, 0)

    def test_input_from_and_conflicts(self):
        self.cli("run", "slow", "--input", "first", "--allow-code")
        code, out, err = self.cli("run", "slow", "--allow-code",
                                  "--input-from", "last")
        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip(), "first1234")
        code, _, err = self.cli("run", "slow", "--allow-code", "--input",
                                "x", "--input-from", "last")
        self.assertNotEqual(code, 0)
        self.assertIn("not both", err)


class TestFrom(Base):
    def test_from_asks_that_step_and_after_again(self):
        for i in (1, 2, 3):
            self.cli("new", "M%d" % i)
            self.fill(str(i), human="h", instructions="Step %d." % i)
        self.cli("path", "m", "1", "TO", "2", "TO", "3")
        code, out, err = self.cli("run", "m", "--input", "go", "--backend",
                                  "fake")
        self.assertEqual(code, 0, err)
        self.assertEqual(len(self.prompts), 3)
        code, out, err = self.cli("run", "m", "--from", "2", "--input-from",
                                  "last", "--backend", "fake")
        self.assertEqual(code, 0, err)
        self.assertEqual(len(self.prompts), 5)     # 2 and 3 again, not 1
        self.assertIn("Step 2.", self.prompts[3])
        self.assertIn("Step 3.", self.prompts[4])
        rec = tawjih.find_run_record(self.store(), "last")
        self.assertEqual(rec["redo"], [self.store().resolve(x)
                                       for x in ("2", "3")])

    def test_changed_step_is_not_carried_nor_what_follows(self):
        for i in (1, 2, 3):
            self.cli("new", "M%d" % i)
            self.fill(str(i), human="h", instructions="Step %d." % i)
        self.cli("path", "m", "1", "TO", "2", "TO", "3")
        self.cli("run", "m", "--input", "go", "--backend", "fake")
        st = self.store()
        rec = tawjih.find_run_record(st, "last")
        flow = st.load_flow("m")
        self.assertEqual(len(tawjih.carried_outputs(st, flow, rec)), 3)
        self.fill("2", instructions="Something else.")
        st = self.store()
        carried = tawjih.carried_outputs(st, flow, rec)
        self.assertEqual(list(carried), [st.resolve("1")])


class TestPsAndStatements(Base):
    def test_ps_lists_jobs_servers_schedules(self):
        (self.root / "schedules.json").write_text(json.dumps(
            {"nightly": {"kind": "every", "seconds": 60, "path": "p",
                         "paused": True}}), encoding="utf-8")
        jobs = self.root / "models" / "jobs" / "j1"
        jobs.mkdir(parents=True)
        (jobs / "job.json").write_text(json.dumps(
            {"id": "j1", "name": "train", "runtime": "local",
             "status": "running"}), encoding="utf-8")
        self.cli("server", "add", "big", "--engine", "vllm", "--model", "m",
                 "--port", "1")
        code, out, err = self.cli("ps", "--json")
        self.assertEqual(code, 0, err)
        rows = {(r["kind"], r["name"]): r["state"] for r in json.loads(out)}
        self.assertEqual(rows[("schedule", "nightly")], "paused")
        self.assertEqual(rows[("job", "train")], "running")
        self.assertEqual(rows[("server", "big")], "stopped")

    def test_plan_restore(self):
        for strategy in ("cpu-priority", "balanced"):
            self.cli("hw", "plan", "p", "--params", "10M", "--strategy",
                     strategy, "--save")
        f = self.root / "hardware" / "plans" / "p.json"
        self.assertEqual(json.loads(f.read_text("utf-8"))["strategy"],
                         "balanced")
        code, out, err = self.cli("hw", "plan", "p", "--restore")
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(f.read_text("utf-8"))["strategy"],
                         "cpu-priority")
        self.cli("hw", "plan", "p", "--restore")     # and forward again
        self.assertEqual(json.loads(f.read_text("utf-8"))["strategy"],
                         "balanced")
        code, _, err = self.cli("hw", "plan", "none", "--restore")
        self.assertNotEqual(code, 0)

    def test_statements(self):
        code, out, err = self.cli(
            "do", "PAUSE RUN last / علق تشغيل slow / RESUME SCHEDULE n / "
            "CANCEL JOB j1 / STOP SERVER big / أوقف slow / "
            "SKIP 1.2 IN last WITH fixed / تجاوز 3 في آخر / "
            "ROLLBACK FILE 1.2 TO 2 / استرجع إصدار r1 / ROLLBACK PLAN p / "
            "RESTART slow FROM 3 / أعد slow من 2 مدخل من r-1 / STATUS / حالة")
        self.assertEqual(code, 0, err)
        for line in ("ctl pause last", "ctl pause slow", "resume n",
                     "runtime cancel j1", "server stop big", "ctl stop slow",
                     "ctl skip last 1.2 --with fixed", "ctl skip last 3",
                     "revert 1.2 --version 2", "release rollback r1",
                     "hw plan p --restore",
                     "run slow --from 3 --input-from last",
                     "run slow --from 2 --input-from r-1", "-> tawjih.py ps"):
            self.assertIn(line, out)
        for bad in ("STOP SCHEDULE n", "SKIP 1.2 last", "ROLLBACK 1.2",
                    "RESTART slow 3", "STATUS now"):
            code, _, err = self.cli("do", bad)
            self.assertNotEqual(code, 0, bad)

    def test_destructive_statements_wait_for_yes(self):
        self.cli("new", "A")
        self.fill("1", human="first")
        self.fill("1", human="second")       # a saved earlier version
        code, out, err = self.cli("do", "ROLLBACK FILE 1", "--run")
        self.assertEqual(code, 0, err)
        self.assertIn("skipped (ROLLBACK cannot be undone", out)
        self.assertEqual(self.store().nodes[self.store().resolve("1")].human
                         .strip(), "second")


if __name__ == "__main__":
    unittest.main()
