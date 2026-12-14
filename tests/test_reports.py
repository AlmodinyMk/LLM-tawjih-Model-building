"""Tests for tawjih report (tawjihlib/reports.py): every kind of record
Tawjih keeps read into one list of events, the reports built from it, the
formats, REPORT in do, and that a report never changes the project."""

import hashlib
import json
import os
import unittest

from test_tawjih import Base, tawjih


def tree_digest(root, skip=()):
    out = {}
    for dirpath, _, names in os.walk(root):
        for n in names:
            p = os.path.join(dirpath, n)
            if any(s in p for s in skip):
                continue
            with open(p, "rb") as h:
                out[os.path.relpath(p, root)] = hashlib.sha256(
                    h.read()).hexdigest()
    return out


class TestReports(Base):
    def setUp(self):
        super().setUp()
        self.cli("new", "Extract")
        self.cli("new", "Summarize", "--parent", "1")
        self.cli("new", "Other")
        self.cli("new", "Unused", "--parent", "2")
        self.ids = {r: self.fill(r, instructions="Do %s." % r, human="h")
                    for r in ("1", "1.1", "2", "2.1")}
        self.cli("path", "p1", "1", "TO", "1.1")
        self.cli("path", "cross", "1", "TO", "2")
        self.cli("run", "p1", "--input", "abc")
        self.cli("run", "cross", "--input", "abc")
        (self.root / "paths" / "p1.cases.jsonl").write_text(
            '{"input": "a", "expect": "nowhere in a dry answer"}\n',
            encoding="utf-8")
        self.cli("eval", "p1")
        h = self.root / "history"
        (h / ("%s-20261201-120000.md" % self.ids["1"])).write_text(
            "old", encoding="utf-8")
        (h / "servers-20261201.jsonl").write_text(
            '{"time": "2026-12-01 12:00:01", "action": "start", "server": '
            '"big", "by": {"name": "M"}}\n{"time": "2026-12-01 12:00:02", '
            '"action": "hw bench --run", "server": "gen", "by": {"name": '
            '"M"}}\nnot json\n', encoding="utf-8")
        (h / "mcp-20261201.jsonl").write_text(
            '{"time": "2026-12-01 12:00:03", "tool": "run_path", "args": {},'
            ' "status": "error"}\n', encoding="utf-8")
        (h / "agents").mkdir()
        (h / "agents" / "agent-1.json").write_text(json.dumps({
            "id": "agent-1", "goal": "tidy", "started": "2026-12-01 12:00:04",
            "status": "completed", "backend": "dry", "turns": [{}, {}],
            "staged_files": []}), encoding="utf-8")
        (h / "agents" / "broken.json").write_text("{", encoding="utf-8")
        jobs = self.root / "models" / "jobs" / "j1"
        jobs.mkdir(parents=True)
        (jobs / "job.json").write_text(json.dumps({
            "id": "j1", "name": "train", "runtime": "local", "created":
            "2026-12-01 12:00:05", "status": "failed", "exit": 3}),
            encoding="utf-8")
        (self.root / "runs" / "provider-tests.jsonl").write_text(
            '{"time": "2026-12-01 12:00:06", "provider": "far", "model": "m",'
            ' "ok": false, "error": "HTTP 401", "seconds": 0.2, '
            '"attempts": 1}\n', encoding="utf-8")
        self.cli("release", "create", "r1", "--yes")

    def test_every_record_becomes_an_event(self):
        ev = tawjih.load_events(self.root)
        kinds = {e["kind"] for e in ev}
        for k in ("run", "step", "eval", "version", "server", "hardware",
                  "mcp", "agent", "job", "provider-test", "release"):
            self.assertIn(k, kinds)
        for e in ev:
            self.assertEqual(set(e), set(tawjih.EVENT_KEYS))
        times = [e["time"] for e in ev]
        self.assertEqual(times, sorted(times))
        run = [e for e in ev if e["kind"] == "run" and e["name"] == "p1"][0]
        self.assertEqual(run["files"], [self.ids["1"], self.ids["1.1"]])
        step = [e for e in ev if e["kind"] == "step" and
                e["ref"] == run["ref"]][1]
        self.assertEqual(step["details"]["from"], [self.ids["1"]])
        self.assertTrue(step["source"].startswith("history/production-") or
                        step["source"].startswith("history\\production-"))

    def test_events_as_json_lines(self):
        code, out, err = self.cli("report", "events", "--only", "run,eval")
        self.assertEqual(code, 0, err)
        rows = [json.loads(x) for x in out.splitlines()]
        self.assertEqual({r["kind"] for r in rows}, {"run", "eval"})
        self.assertEqual(rows[0]["schema"], "tawjih.event.v1")

    def test_flow(self):
        code, out, err = self.cli("report", "flow", "--run", "p1",
                                  "--format", "json")
        self.assertEqual(code, 0, err)
        d = json.loads(out)
        steps = d["sections"][1]["rows"]
        self.assertEqual([s["file"] for s in steps], ["1", "1.1"])
        self.assertEqual(steps[1]["from"], "1")
        code, out, _ = self.cli("report", "flow", "--format", "json")
        moves = json.loads(out)["sections"][1]["rows"]
        self.assertIn({"from": "1", "to": "2", "times": 1, "failed": 0},
                      moves)

    def test_deps(self):
        code, out, err = self.cli("report", "deps", "--format", "json")
        self.assertEqual(code, 0, err)
        s = {x["title"]: x.get("rows") for x in json.loads(out)["sections"]}
        unused = s["Files with a machine side that no path uses"]
        self.assertEqual([r["file"] for r in unused], ["2.1"])
        ends = s["Ends of paths (outputs with no further destination)"]
        self.assertIn(("p1", "1.1"), [(r["path"], r["file"]) for r in ends])

    def test_errors_ai_build(self):
        code, out, err = self.cli("report", "errors", "--format", "json")
        self.assertEqual(code, 0, err)
        rows = json.loads(out)["sections"][0]["rows"]
        kinds = {r["kind"] for r in rows}
        self.assertEqual(kinds, {"eval", "job", "mcp", "provider-test"})
        code, out, _ = self.cli("report", "ai", "--format", "json")
        calls = json.loads(out)["sections"][0]["rows"]
        self.assertEqual(calls[0]["provider"], "dry")
        self.assertEqual(calls[0]["where"], "local")
        code, out, _ = self.cli("report", "build")
        self.assertIn("| r1 |", out)
        self.assertIn("| train |", out)
        code, _, err = self.cli("report", "build", "--run", "last")
        self.assertNotEqual(code, 0)

    def test_compare(self):
        self.fill("1.1", instructions="Do it differently.")
        self.cli("run", "p1", "--input", "xyz")
        code, out, err = self.cli("report", "compare", "p1", "last",
                                  "--format", "json")
        self.assertNotEqual(code, 0)        # p1's last run is the last run
        runs = [e["ref"] for e in tawjih.load_events(self.root)
                if e["kind"] == "run" and e["name"] == "p1"]
        code, out, err = self.cli("report", "compare", runs[0], runs[-1],
                                  "--format", "json")
        self.assertEqual(code, 0, err)
        d = json.loads(out)
        conds = {r[""]: r["same"] for r in d["sections"][0]["rows"]}
        self.assertFalse(conds["input (sha)"])
        self.assertTrue(conds["provider"])
        steps = {r["file"]: r["machine side"]
                 for r in d["sections"][1]["rows"]}
        self.assertEqual(steps, {"1": "same", "1.1": "changed"})
        self.assertIn("changed between the runs", d["sections"][2]["text"])

    def test_formats_and_nothing_written(self):
        before = tree_digest(self.root, ("out" + os.sep,))
        for fmt in ("md", "json", "csv", "html"):
            code, out, err = self.cli("report", "full", "--format", fmt, "-o",
                                      str(self.root / "out" / ("r." + fmt)))
            self.assertEqual(code, 0, err)
        html = (self.root / "out" / "r.html").read_text("utf-8")
        self.assertTrue(html.startswith("<!DOCTYPE html>"))
        self.assertIn("<table>", html)
        csv_ = (self.root / "out" / "r.csv").read_text("utf-8")
        self.assertTrue(csv_.startswith("section,"))
        self.assertEqual(before, tree_digest(self.root, ("out" + os.sep,)))

    def test_since(self):
        code, out, _ = self.cli("report", "history", "--since", "2099-01-01")
        self.assertIn("(none)", out)

    def test_report_in_do(self):
        code, out, err = self.cli(
            "do", "REPORT FULL FOR project FORMAT HTML TO r.html / "
            "تقرير أخطاء من آخر / REPORT ROUTES FOR p1 FORMAT JSON TO x.json"
            " / REPORT COMPARE a last")
        self.assertEqual(code, 0, err)
        self.assertIn("report full --format html -o r.html", out)
        self.assertIn("report errors --run last", out)
        self.assertIn("report flow --path p1 --format json -o x.json", out)
        self.assertIn("report compare a last", out)
        code, _, err = self.cli("do", "REPORT FULL FORMAT PDF TO x.pdf")
        self.assertNotEqual(code, 0)
        self.assertIn("print it to PDF", err)


if __name__ == "__main__":
    unittest.main()
