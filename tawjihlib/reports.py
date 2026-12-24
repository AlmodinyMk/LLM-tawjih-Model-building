"""tawjih report: one view of everything Tawjih has recorded about its own
files, paths and events.

Tawjih already writes its records in several places, each in its own
shape:
- history/production-*.json: path runs and each step;
- runs/eval-*.json: evaluations;
- history/ID-STAMP.md: earlier versions of files;
- history/servers-*.jsonl: servers and hardware actions;
- history/mcp-*.jsonl: assistant calls;
- history/agents/, history/optimize/, history/bench-*.json;
- hardware/bench/, hardware/plans/, hardware/builds/;
- releases/*.zip;
- models/jobs/*/job.json;
- stage/;
- runs/provider-tests.jsonl.

load_events reads them all, as they are, into one list of events of a
single shape. The reports are built from that list and from the project's
files and paths. Nothing is collected a second time, and nothing in the
project is written: a report goes to the screen or to the file -o names.

Reports: project, flow, deps, build, hardware, ai, errors, history, full,
and compare RUN RUN. Formats: md, json, csv (one table), html.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import html as _html
import json
import re
import time
import zipfile
from pathlib import Path

from .core import Store, __version__, die
from .providers import load_providers
from .router import provider_tier
from .hwplan import report_csv, report_markdown
from .tasks import TASKS_FILE, task_events
from .research import research_events

EVENT_SCHEMA = "tawjih.event.v1"
EVENT_KEYS = ("time", "epoch", "kind", "name", "status", "by", "ref", "files",
              "seconds", "calls", "tokens_in", "tokens_out", "provider",
              "model", "error", "source", "details")
REPORT_KINDS = ("project", "flow", "deps", "build", "hardware", "ai",
                "errors", "history", "full", "compare")
_STAMP = re.compile(r"(\d{8})-(\d{6})")


def _stamp_time(text):
    m = _STAMP.search(text or "")
    if not m:
        return None
    d, t = m.groups()
    return "%s-%s-%s %s:%s:%s" % (d[:4], d[4:6], d[6:], t[:2], t[2:4], t[4:])


def _mtime(f):
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S",
                             time.localtime(Path(f).stat().st_mtime))
    except OSError:
        return None


def _json(f):
    try:
        return json.loads(Path(f).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _jsonl(f):
    out = []
    try:
        lines = Path(f).read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            v = json.loads(line)
        except ValueError:
            continue
        if isinstance(v, dict):
            out.append(v)
    return out


def who_text(by):
    if isinstance(by, dict):
        return by.get("name") or by.get("id") or None
    return by or None


def _event(root, f, **kv):
    e = {k: None for k in EVENT_KEYS}
    e.update(kv)
    e["files"] = list(e["files"] or [])
    e["details"] = e["details"] or {}
    e["by"] = who_text(e["by"])
    try:
        e["source"] = str(Path(f).relative_to(root))
    except ValueError:
        e["source"] = str(f)
    e["time"] = e["time"] or _mtime(f)
    return e


def _epoch(t):
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(t)))
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ readers
def _runs(root):
    out = []
    for f in sorted((root / "history").glob("production-*.json")):
        rec = _json(f)
        if not isinstance(rec, dict):
            continue
        rid = f.stem[len("production-"):]
        u = rec.get("usage") or {}
        steps = rec.get("steps") or []
        out.append(_event(
            root, f, time=rec.get("started"), epoch=rec.get("t0"),
            kind="run",
            name=rec.get("name"), status=rec.get("status"), by=rec.get("by"),
            ref=rid, files=[s.get("id") for s in steps if s.get("id")],
            seconds=rec.get("seconds"), calls=u.get("calls"),
            tokens_in=u.get("in"), tokens_out=u.get("out"),
            provider=rec.get("backend"), model=rec.get("model") or None,
            error=rec.get("error"),
            details={"trees": rec.get("trees"),
                     "cross_tree": rec.get("cross_tree"),
                     "handoffs": rec.get("handoffs"),
                     "from_cache": rec.get("from_cache"),
                     "retries": u.get("retries"),
                     "fallbacks": u.get("fallbacks"),
                     "input_sha": rec.get("input_sha"),
                     "log": Path(rec.get("log") or "").stem or None,
                     "run": rec.get("run"),
                     "resumed_from": rec.get("resumed_from"),
                     "control": rec.get("control") or None,
                     "failed_step": rec.get("failed_step"),
                     "tawjih": rec.get("tawjih"),
                     "resume": rec.get("resume")}))
        for s in steps:
            su = s.get("usage") or {}
            out.append(_event(
                root, f, time=_epoch(s.get("started_at")) or
                rec.get("started"), epoch=s.get("started_at") or
                rec.get("t0"), kind="step", name=rec.get("name"),
                status=s.get("status"), by=rec.get("by"), ref=rid,
                files=[s.get("id")] if s.get("id") else [],
                seconds=s.get("seconds"), calls=su.get("calls"),
                tokens_in=su.get("in"), tokens_out=su.get("out"),
                provider=s.get("provider") or rec.get("backend"),
                model=s.get("model") or rec.get("model") or None,
                error=s.get("error"),
                details={"step": s.get("step"), "number": s.get("number"),
                         "title": s.get("title"),
                         "tree": s.get("tree_title"),
                         "from": s.get("received_from") or [],
                         "cached": s.get("cached"), "stale": s.get("stale"),
                         "carried": s.get("carried"), "skip": s.get("skip"),
                         "machine_sha": s.get("machine_sha"),
                         "code": s.get("code"),
                         "output_chars": s.get("output_chars")}))
    return out


def _evals(root):
    out = []
    for f in sorted((root / "runs").glob("eval-*.json")):
        r = _json(f)
        if not isinstance(r, dict):
            continue
        cases = r.get("cases") or []
        passed, total = r.get("passed"), r.get("total")
        out.append(_event(
            root, f, time=_stamp_time(f.name), kind="eval",
            name=r.get("path"), by=r.get("by"), ref=f.stem,
            status="passed" if total and passed == total else "failed"
            if total else "empty", provider=r.get("backend"),
            model=r.get("model") or None,
            seconds=round(sum(c.get("seconds") or 0 for c in cases), 3),
            details={"passed": passed, "total": total,
                     "mode": r.get("mode", "path"), "judge": r.get("judge"),
                     "served": r.get("served"),
                     "failed_cases": [c.get("name") for c in cases
                                      if c.get("pass") is False]}))
    return out


def _versions(root, st):
    out = []
    for f in sorted((root / "history").glob("*.md")):
        m = re.fullmatch(r"([0-9a-f]{6})-(\d{8}-\d{6})(?:-\d+)?\.md", f.name)
        if not m:
            continue
        n = st.nodes.get(m.group(1)) if st else None
        out.append(_event(root, f, time=_stamp_time(m.group(2)),
                          kind="version", name=n.title if n else m.group(1),
                          status="kept", files=[m.group(1)],
                          details={"number": st.number(n.id) if n else None,
                                   "exists": n is not None}))
    return out


def _jsonl_events(root):
    out = []
    for f in sorted((root / "history").glob("servers-*.jsonl")):
        for e in _jsonl(f):
            act = str(e.get("action", ""))
            extra = {k: v for k, v in e.items()
                     if k not in ("time", "action", "server", "by")}
            out.append(_event(root, f, time=e.get("time"),
                              kind="hardware" if act.startswith("hw ")
                              else "server", name=e.get("server"),
                              status=act, by=e.get("by"), details=extra))
    for f in sorted((root / "history").glob("mcp-*.jsonl")):
        for e in _jsonl(f):
            out.append(_event(root, f, time=e.get("time"), kind="mcp",
                              name=e.get("tool"), status=str(e.get(
                                  "status")), details={"args": e.get(
                                      "args")}))
    for e in _jsonl(root / "runs" / "provider-tests.jsonl"):
        out.append(_event(root, root / "runs" / "provider-tests.jsonl",
                          time=e.get("time"), kind="provider-test",
                          name=e.get("provider"), status="ok" if e.get("ok")
                          else "failed", provider=e.get("provider"),
                          model=e.get("model") or None,
                          seconds=e.get("seconds"), error=e.get("error")
                          or None, details={"attempts": e.get("attempts")}))
    return out


def _traces(root):
    out = []
    for f in sorted((root / "history" / "agents").glob("*.json")):
        t = _json(f)
        if not isinstance(t, dict):
            continue
        out.append(_event(
            root, f, time=t.get("started"), kind="agent",
            name=(t.get("goal") or "")[:80], status=t.get("status"),
            by=t.get("by"), ref=t.get("id"), provider=t.get("backend"),
            model=t.get("model") or None,
            files=[s.get("id") for s in t.get("staged_files") or []
                   if s.get("id")],
            details={"turns": len(t.get("turns") or []),
                     "staged": len(t.get("staged_files") or []),
                     "tier": t.get("provider_tier")}))
    for f in sorted((root / "history" / "optimize").glob("opt-*.json")):
        r = _json(f)
        if not isinstance(r, dict):
            continue
        fl = r.get("file") or {}
        dec = r.get("decision") or {}
        out.append(_event(
            root, f, time=r.get("created"), kind="optimize",
            name="%s %s" % (fl.get("number", "?"), fl.get("title", "")),
            status=r.get("status"), by=r.get("by"), ref=r.get("id"),
            files=[fl["id"]] if fl.get("id") else [],
            provider=r.get("provider"), model=r.get("model") or None,
            calls=r.get("calls_made"),
            details={"recommended": r.get("recommended"),
                     "candidates": len(r.get("candidates") or []),
                     "decided_by": who_text(dec.get("by"))}))
    for f in sorted((root / "history").glob("bench-*.json")):
        r = _json(f)
        if isinstance(r, dict):
            out.append(_event(root, f, time=r.get("time"),
                              kind="server-bench", name=r.get("server"),
                              status="measured", by=r.get("by"),
                              ref=f.stem, details={"summary": r.get(
                                  "summary")}))
    return out


def _hardware(root):
    out, hw = [], root / "hardware"
    for f in sorted((hw / "bench").glob("*.json")):
        r = _json(f)
        if isinstance(r, dict):
            out.append(_event(root, f, time=r.get("made"), kind="bench",
                              name=r.get("name"), status=r.get("status"),
                              by=r.get("by"), ref=r.get("id"),
                              details={"winner": r.get("winner"),
                                       "repeat": r.get("repeat"),
                                       "command": r.get("command")}))
    for f in sorted((hw / "plans").glob("*.json")):
        if f.name.endswith(".previous.json"):
            continue
        r = _json(f)
        if isinstance(r, dict):
            out.append(_event(
                root, f, time=r.get("made") or r.get("approved"),
                kind="plan", name=r.get("name"),
                status="feasible" if r.get("feasible") else "not feasible",
                by=r.get("by") or r.get("approved_by"),
                details={"device": r.get("device"), "env": r.get("env"),
                         "source": r.get("source"),
                         "estimate": "an estimate" if r.get("estimate")
                         else None}))
    for f in sorted((hw / "builds").glob("*/build.json")):
        r = _json(f)
        if isinstance(r, dict):
            out.append(_event(root, f, kind="build",
                              name=r.get("name") or f.parent.name,
                              status="planned", details={
                                  "source": r.get("source"),
                                  "compiler": r.get("compiler"),
                                  "flags": r.get("flags"),
                                  "output": r.get("output"),
                                  "node": r.get("node_or_label"),
                                  "mca_report": r.get("mca_report")}))
    return out


def _releases(root):
    out = []
    for f in sorted((root / "releases").glob("*.zip")):
        try:
            with zipfile.ZipFile(f) as z:
                man = json.loads(z.read("release.json").decode("utf-8"))
        except (OSError, KeyError, ValueError, zipfile.BadZipFile):
            continue
        out.append(_event(root, f, time=man.get("created"), kind="release",
                          name=man.get("name"), status="sealed" if (
                              f.with_suffix(".zip.asc")).is_file() or
                          (f.parent / (f.name + ".asc")).is_file()
                          else "made", by=man.get("by"),
                          details={"files": len(man.get("files") or {}),
                                   "digest": man.get("digest"),
                                   "note": man.get("note"),
                                   "tawjih": man.get("tawjih"),
                                   "bytes": f.stat().st_size}))
    return out


def _jobs(root):
    out = []
    for f in sorted((root / "models" / "jobs").glob("*/job.json")):
        r = _json(f)
        if isinstance(r, dict):
            out.append(_event(root, f, time=r.get("created"), kind="job",
                              name=r.get("name") or f.parent.name,
                              status=r.get("status"), by=r.get("by"),
                              ref=r.get("id"), details={
                                  "runtime": r.get("runtime"),
                                  "exit": r.get("exit"),
                                  "command": r.get("command")}))
    return out


def _staged(root):
    out = []
    for f in sorted((root / "stage").glob("*.json")):
        r = _json(f)
        if isinstance(r, dict):
            out.append(_event(root, f, time=r.get("staged"), kind="staged",
                              name=r.get("side"), status="waiting",
                              files=[r["id"]] if r.get("id") else [],
                              details={"why": r.get("why")}))
    return out


READERS = (("runs", lambda root, st: _runs(root)),
           ("evals", lambda root, st: _evals(root)),
           ("versions", _versions),
           ("logs", lambda root, st: _jsonl_events(root)),
           ("traces", lambda root, st: _traces(root)),
           ("hardware", lambda root, st: _hardware(root)),
           ("releases", lambda root, st: _releases(root)),
           ("jobs", lambda root, st: _jobs(root)),
           ("staged", lambda root, st: _staged(root)),
           ("tasks", lambda root, st: _plain(root, task_events(root),
                                             TASKS_FILE)),
           ("research", lambda root, st: _plain(root, research_events(root),
                                                "history/research")))


def _plain(root, events, source):
    return [_event(root, root / source, **e) for e in events]


def load_events(root, since=None, kinds=None):
    """Every recorded event of the project, oldest first, in one shape."""
    root = Path(root)
    try:
        st = Store(str(root))
    except SystemExit:
        st = None
    events = []
    for _, read in READERS:
        events += read(root, st)
    if since:
        events = [e for e in events if (e["time"] or "") >= since]
    if kinds:
        events = [e for e in events if e["kind"] in kinds]
    events.sort(key=lambda e: (e["time"] or "", e["epoch"] or 0,
                               e["kind"]))
    return events


def source_counts(events):
    out = {}
    for e in events:
        out[e["kind"]] = out.get(e["kind"], 0) + 1
    return out


# ------------------------------------------------------------------ reports
def _runs_of(events, path=None):
    return [e for e in events if e["kind"] == "run" and
            (not path or e["name"] == path)]


def resolve_run(events, ref):
    """A run by its id (as in history/production-ID.json), 'last', or a
    path's name (its last run)."""
    runs = _runs_of(events)
    if not runs:
        die("no runs recorded yet")
    if ref in ("last", "latest", "آخر", "اخر"):
        return runs[-1]
    for e in runs:
        if e["ref"] in (ref, ref.replace("production-", "")) or \
                ref in (e["details"].get("log"), e["details"].get("run")):
            return e
    named = _runs_of(events, ref)
    if named:
        return named[-1]
    die("no run '%s' (history/production-*.json; or a path's name, or "
        "last)" % ref)
    return None  # die() has exited


def _steps(events, rid):
    return sorted((e for e in events if e["kind"] == "step" and
                   e["ref"] == rid), key=lambda e: e["details"].get("step")
                  or 0)


def _num(st, nid):
    try:
        return st.number(nid) if st and nid in st.nodes else nid
    except Exception:
        return nid


def report_project(st, events):
    nodes = st.nodes.values()
    trees = [n for n in nodes if not n.parent]
    paths = sorted(f.stem for f in st.pdir.glob("*.path")) \
        if st.pdir.is_dir() else []
    runs = _runs_of(events)
    counts = source_counts(events)
    rows = [{"item": "files", "value": len(st.nodes)},
            {"item": "trees", "value": len(trees)},
            {"item": "files with a machine side", "value": sum(
                1 for n in nodes if n.instructions.strip() or
                n.code.strip())},
            {"item": "paths", "value": len(paths)},
            {"item": "runs", "value": len(runs)},
            {"item": "runs that failed", "value": sum(
                1 for e in runs if e["status"] == "failed")},
            {"item": "first event", "value": events[0]["time"]
             if events else None},
            {"item": "last event", "value": events[-1]["time"]
             if events else None}]
    return [("Project", rows),
            ("Events by kind", [{"kind": k, "events": v}
                                for k, v in sorted(counts.items())])]


def report_flow(st, events, run=None, path=None):
    """One run step by step (--run), or each path's runs and the handoffs
    seen between files across all of them."""
    if run:
        e = resolve_run(events, run)
        steps = _steps(events, e["ref"])
        by_id = {s["files"][0]: s["details"].get("number") for s in steps
                 if s["files"]}
        rows = [{"step": s["details"].get("step"),
                 "file": s["details"].get("number") or _num(st, s["files"][0]
                                                           if s["files"]
                                                           else None),
                 "title": s["details"].get("title"),
                 "tree": s["details"].get("tree"),
                 "from": ", ".join(str(by_id.get(x, _num(st, x)))
                                   for x in s["details"].get("from") or [])
                 or ("(input)" if s["status"] in ("done", "skipped",
                                                  "failed") else "-"),
                 "status": s["status"],
                 "seconds": s["seconds"], "provider": s["provider"],
                 "model": s["model"], "tokens": (s["tokens_in"] or 0) +
                 (s["tokens_out"] or 0), "cached": s["details"].get("cached"),
                 "note": ("carried from %s" % s["details"]["carried"])
                 if s["details"].get("carried") else (
                     "skipped: %s" % s["details"]["skip"])
                 if s["details"].get("skip") else None,
                 "error": s["error"]} for s in steps]
        head = [{"run": e["ref"], "path": e["name"], "status": e["status"],
                 "started": e["time"], "by": e["by"], "seconds": e["seconds"],
                 "provider": e["provider"], "trees": len(
                     e["details"].get("trees") or []),
                 "handoffs between trees": e["details"].get("handoffs"),
                 "from cache": e["details"].get("from_cache"),
                 "error": e["error"]}]
        return [("Run", head), ("Steps", rows)]
    runs = _runs_of(events, path)
    per = {}
    for e in runs:
        p = per.setdefault(e["name"], {"path": e["name"], "runs": 0,
                                       "done": 0, "failed": 0,
                                       "last": None, "last status": None})
        p["runs"] += 1
        p["done"] += e["status"] == "done"
        p["failed"] += e["status"] == "failed"
        p["last"], p["last status"] = e["ref"], e["status"]
    moves = {}
    rids = {e["ref"] for e in runs}
    for s in events:
        if s["kind"] != "step" or s["ref"] not in rids or not s["files"]:
            continue
        for src in s["details"].get("from") or []:
            k = (src, s["files"][0])
            m = moves.setdefault(k, {"from": _num(st, src),
                                     "to": _num(st, s["files"][0]),
                                     "times": 0, "failed": 0})
            m["times"] += 1
            m["failed"] += s["status"] == "failed"
    return [("Paths and their runs", list(per.values())),
            ("Outputs passed between files", sorted(
                moves.values(), key=lambda m: -m["times"]))]


def _path_files(st):
    """{path: (files in it, problem)}"""
    out = {}
    for f in sorted(st.pdir.glob("*.path")) if st.pdir.is_dir() else []:
        try:
            flow = st.load_flow(f.stem)
            ids = []
            for e in flow.edges:
                for x in (e["src"], e["dst"]):
                    if x not in ids:
                        ids.append(x)
            for x in getattr(flow, "nodes", []) or []:
                if x not in ids:
                    ids.append(x)
            out[f.stem] = (ids, None)
        except Exception as e:          # a path that does not read
            out[f.stem] = ([], str(e))
    return out


def report_deps(st, events):
    paths = _path_files(st)
    used = {}
    for p, (ids, _) in paths.items():
        for x in ids:
            used.setdefault(x, []).append(p)
    machine = {i for i, n in st.nodes.items()
               if n.instructions.strip() or n.code.strip()}
    rows_paths = [{"path": p, "files": ", ".join(_num(st, x) for x in ids),
                   "trees": len({_tree(st, x) for x in ids}),
                   "problem": prob} for p, (ids, prob) in paths.items()]
    unused = [{"file": _num(st, i), "id": i, "title": st.nodes[i].title}
              for i in sorted(machine, key=lambda x: _num(st, x))
              if i not in used]
    empty = [{"file": _num(st, i), "id": i, "title": st.nodes[i].title,
              "paths": ", ".join(used[i])} for i in used
             if i in st.nodes and i not in machine]
    ends = []
    for p, (ids, _) in paths.items():
        try:
            flow = st.load_flow(p)
        except Exception:
            continue
        srcs = {e["src"] for e in flow.edges}
        for x in ids:
            if x not in srcs and flow.edges:
                ends.append({"path": p, "file": _num(st, x),
                             "title": st.nodes[x].title if x in st.nodes
                             else "?", "note": "the path's result comes "
                             "from here"})
    errors, warns = st.check()
    links = []
    for i, n in st.nodes.items():
        for tgt, kind in n.links:
            links.append({"file": _num(st, i), "links to": _num(st, tgt)
                          if tgt in st.nodes else tgt, "type": kind or None})
    return [("Paths and the files they join", rows_paths),
            ("Files with a machine side that no path uses", unused),
            ("Files in a path with no machine side", empty),
            ("Ends of paths (outputs with no further destination)", ends),
            ("Links between files", links),
            ("Problems (tawjih check)", [{"level": "error", "problem": x}
                                        for x in errors] +
             [{"level": "warning", "problem": x} for x in warns])]


def _tree(st, nid):
    n = st.nodes.get(nid)
    while n is not None and n.parent:
        n = st.nodes.get(n.parent)
    return n.id if n is not None else None


def report_build(st, events):
    pick = {"build": [], "release": [], "job": [], "bench": []}
    for e in events:
        if e["kind"] in pick:
            pick[e["kind"]].append(e)
    return [
        ("Builds (hw compile)", [{"name": e["name"], "source":
                                  e["details"].get("source"), "compiler":
                                  e["details"].get("compiler"), "flags":
                                  e["details"].get("flags"), "output":
                                  e["details"].get("output"), "time": e["time"]}
                                 for e in pick["build"]]),
        ("Releases", [{"name": e["name"], "time": e["time"], "by": e["by"],
                       "status": e["status"], "files": e["details"]["files"],
                       "bytes": e["details"]["bytes"], "digest":
                       (e["details"]["digest"] or "")[:16], "tawjih":
                       e["details"]["tawjih"]} for e in pick["release"]]),
        ("Jobs on runtimes", [{"name": e["name"], "runtime":
                               e["details"].get("runtime"), "status":
                               e["status"], "exit": e["details"].get("exit"),
                               "time": e["time"], "by": e["by"]}
                              for e in pick["job"]])]


def report_hardware(st, events):
    rows = [e for e in events if e["kind"] in ("bench", "plan", "hardware",
                                               "server-bench")]
    return [("Hardware events", [{"time": e["time"], "kind": e["kind"],
                                  "name": e["name"], "status": e["status"],
                                  "by": e["by"], "details": e["details"]}
                                 for e in rows]),
            ("Step times by file (measured in runs)", _step_times(st,
                                                                  events))]


def _step_times(st, events):
    per = {}
    for s in events:
        if s["kind"] != "step" or not s["files"] or s["seconds"] is None:
            continue
        p = per.setdefault(s["files"][0], [])
        p.append(s["seconds"])
    out = []
    for nid, v in per.items():
        v = sorted(v)
        out.append({"file": _num(st, nid), "title": st.nodes[nid].title
                    if nid in st.nodes else "?", "runs": len(v),
                    "median s": v[len(v) // 2], "max s": v[-1]})
    return sorted(out, key=lambda r: -(r["median s"] or 0))


def report_ai(st, events, prices=None):
    provs = load_providers(st.root)["providers"]
    per = {}
    for s in events:
        if s["kind"] != "step" or not s["calls"]:
            continue
        k = (s["provider"] or "?", s["model"] or "")
        p = per.setdefault(k, {"provider": k[0], "model": k[1] or None,
                               "where": provider_tier(
                                   k[0], provs.get(k[0]) or {"kind": k[0]}),
                               "calls": 0, "tokens in": 0, "tokens out": 0,
                               "seconds": 0.0, "cached": 0, "cost": None})
        p["calls"] += s["calls"] or 0
        p["tokens in"] += s["tokens_in"] or 0
        p["tokens out"] += s["tokens_out"] or 0
        p["seconds"] = round(p["seconds"] + (s["seconds"] or 0), 3)
        p["cached"] += bool(s["details"].get("cached"))
    for p in per.values():
        pr = (prices or {}).get(p["model"] or "") or (prices or {}).get(
            p["provider"])
        if pr:
            p["cost"] = round(p["tokens in"] / 1e6 * pr.get("input", 0) +
                              p["tokens out"] / 1e6 * pr.get("output", 0), 4)
    evals = {}
    for e in events:
        if e["kind"] == "eval":
            evals[e["name"]] = e
    other = [e for e in events if e["kind"] in ("agent", "optimize",
                                                "provider-test", "mcp")]
    return [("Model calls by provider and model", list(per.values())),
            ("Latest evaluation of each path", [
                {"path": e["name"], "time": e["time"], "passed":
                 e["details"]["passed"], "total": e["details"]["total"],
                 "mode": e["details"]["mode"], "provider": e["provider"],
                 "model": e["model"], "served": e["details"].get("served"),
                 "by": e["by"]} for e in evals.values()]),
            ("Agents, optimizing, provider tests and assistants", [
                {"time": e["time"], "kind": e["kind"], "name": e["name"],
                 "status": e["status"], "provider": e["provider"],
                 "by": e["by"]} for e in other])]


def report_errors(st, events):
    bad = []
    for e in events:
        failed = (e["kind"] in ("run", "step", "job", "provider-test")
                  and e["status"] in ("failed", "failed to start")) or \
            (e["kind"] == "eval" and e["status"] == "failed") or \
            (e["kind"] == "mcp" and e["status"] not in ("ok", "0", "None"))
        if failed:
            d = e["details"]
            bad.append({"time": e["time"], "kind": e["kind"],
                        "name": e["name"], "ref": e["ref"],
                        "file": d.get("number") or ", ".join(
                            _num(st, x) for x in e["files"][:3]),
                        "error": e["error"] or (
                            "failed cases: " + ", ".join(
                                d.get("failed_cases") or [])
                            if e["kind"] == "eval" else e["status"])})
    errors, warns = st.check()
    return [("Failures recorded", bad),
            ("Problems in the project now (tawjih check)",
             [{"level": "error", "problem": x} for x in errors] +
             [{"level": "warning", "problem": x} for x in warns])]


def report_history(st, events, kinds=None):
    rows = []
    for e in events:
        if kinds and e["kind"] not in kinds:
            continue
        if e["kind"] == "step":
            continue                     # the runs stand for their steps
        rows.append({"time": e["time"], "kind": e["kind"], "name": e["name"],
                     "status": e["status"], "by": e["by"],
                     "files": ", ".join(_num(st, x) for x in e["files"][:4])
                     + (" …" if len(e["files"]) > 4 else ""),
                     "seconds": e["seconds"], "source": e["source"]})
    return [("Events", rows)]


def compare_runs(st, events, a, b):
    """Two runs side by side: what was the same (input, versions of each
    file, provider), and how each step differed."""
    ra, rb = resolve_run(events, a), resolve_run(events, b)
    if ra["ref"] == rb["ref"]:
        die("%s and %s are the same run (%s)" % (a, b, ra["ref"]))
    sa, sb = _steps(events, ra["ref"]), _steps(events, rb["ref"])
    conds = []
    for label, f in (("path", lambda e: e["name"]),
                     ("input (sha)", lambda e: e["details"].get("input_sha")),
                     ("provider", lambda e: e["provider"]),
                     ("model", lambda e: e["model"]),
                     ("tawjih", lambda e: e["details"].get("tawjih")),
                     ("resumed", lambda e: e["details"].get("resume")),
                     ("status", lambda e: e["status"]),
                     ("seconds", lambda e: e["seconds"]),
                     ("model calls", lambda e: e["calls"]),
                     ("tokens", lambda e: (e["tokens_in"] or 0) +
                      (e["tokens_out"] or 0)),
                     ("from cache", lambda e: e["details"].get("from_cache"))):
        va, vb = f(ra), f(rb)
        conds.append({"": label, ra["ref"]: va, rb["ref"]: vb,
                      "same": va == vb})
    by_b = {s["files"][0]: s for s in sb if s["files"]}
    rows = []
    for s in sa:
        if not s["files"]:
            continue
        t = by_b.pop(s["files"][0], None)
        rows.append(_step_pair(st, s, t))
    for t in by_b.values():
        rows.append(_step_pair(st, None, t))
    notes = []
    changed = [r["file"] for r in rows if r["machine side"] == "changed"]
    if changed:
        notes.append("the machine side of %s changed between the runs, so "
                     "their steps are not the same work" % ", ".join(changed))
    if ra["details"].get("input_sha") != rb["details"].get("input_sha"):
        notes.append("the inputs differ")
    if ra["provider"] != rb["provider"] or ra["model"] != rb["model"]:
        notes.append("the provider or model differs")
    return [("Conditions", conds), ("Steps", rows),
            ("Notes", "; ".join(notes) + "." if notes else
             "Same path, input, provider and file versions: the runs "
             "compare like for like. One run each still decides little.")]


def _step_pair(st, s, t):
    one = s or t
    sec = (s["seconds"] if s else None, t["seconds"] if t else None)
    shas = (s["details"].get("machine_sha") if s else None,
            t["details"].get("machine_sha") if t else None)
    return {"file": one["details"].get("number") or _num(st, one["files"][0]),
            "title": one["details"].get("title"),
            "status": "%s / %s" % (s["status"] if s else "-",
                                   t["status"] if t else "-"),
            "seconds": "%s / %s" % sec,
            "change s": round(sec[1] - sec[0], 3) if None not in sec
            else None,
            "provider": "%s / %s" % (s["provider"] if s else "-",
                                     t["provider"] if t else "-"),
            "machine side": "same" if shas[0] == shas[1] else
            "changed" if None not in shas else "-"}


def build_report(root, kind, run=None, path=None, since=None, kinds=None,
                 other=None, prices=None):
    """(title, sections, events read) for a report kind."""
    st = Store(str(root))
    events = load_events(st.root, since)
    if run and kind in ("errors", "history", "ai"):
        rid = resolve_run(events, run)["ref"]
        events = [e for e in events if e["ref"] == rid]
    elif run and kind not in ("flow", "compare"):
        die("--run goes with flow, errors, history, ai and compare")
    if kind == "compare":
        if not run or not other:
            die("compare needs two runs: report compare RUN RUN")
        return ("Runs compared: %s and %s" % (run, other),
                compare_runs(st, events, run, other), events)
    makers = {
        "project": lambda: report_project(st, events),
        "flow": lambda: report_flow(st, events, run, path),
        "deps": lambda: report_deps(st, events),
        "build": lambda: report_build(st, events),
        "hardware": lambda: report_hardware(st, events),
        "ai": lambda: report_ai(st, events, prices),
        "errors": lambda: report_errors(st, events),
        "history": lambda: report_history(st, events, kinds)}
    titles = {"project": "Project", "flow": "Outputs and their paths",
              "deps": "Files, paths and their dependencies",
              "build": "Builds, releases and jobs",
              "hardware": "Hardware and performance",
              "ai": "Models and AI work", "errors": "Errors and problems",
              "history": "History of events"}
    if kind == "full":
        sections = []
        for k in ("project", "flow", "deps", "build", "hardware", "ai",
                  "errors", "history"):
            for head, body in makers[k]():
                sections.append(("%s: %s" % (titles[k], head), body))
        return "Full report", sections, events
    return titles[kind], makers[kind](), events


def about(root, events):
    return {"project": str(root), "made": time.strftime(
        "%Y-%m-%d %H:%M:%S"), "tawjih": __version__,
        "sources": source_counts(events),
        "note": "built from the records Tawjih keeps (history/, runs/, "
                "hardware/, releases/, models/jobs/, stage/); times and "
                "tokens are as recorded; hardware plans are estimates"}


def render(title, sections, meta, fmt):
    if fmt == "json":
        return json.dumps({"report": title, "about": meta, "sections": [
            {"title": h, "rows" if isinstance(b, list) else "text": b}
            for h, b in sections]}, ensure_ascii=False, indent=2,
            default=str) + "\n"
    if fmt == "csv":
        tables = [b for _, b in sections if isinstance(b, list)]
        if len(tables) != 1:
            rows = []
            for h, b in sections:
                if isinstance(b, list):
                    rows += [dict({"section": h}, **r) for r in b]
            return report_csv(rows)
        return report_csv(tables[0])
    head = ("Made %s from %s by Tawjih %s. Sources: %s. %s." % (
        meta["made"], meta["project"], meta["tawjih"], ", ".join(
            "%s %d" % kv for kv in sorted(meta["sources"].items())) or
        "none", meta["note"][0].upper() + meta["note"][1:]))
    md = report_markdown(title, [("", head)] + list(sections))
    if fmt == "md":
        return md + "\n"
    return to_html(title, [("", head)] + list(sections))


def to_html(title, sections):
    out = ["<!DOCTYPE html>", '<html lang="en"><head><meta charset="utf-8">',
           "<title>%s</title>" % _html.escape(title),
           "<style>body{font:14px/1.5 system-ui,sans-serif;margin:24px;"
           "color:#1d2433}table{border-collapse:collapse;margin:8px 0 20px}"
           "th,td{border:1px solid #d6dbe4;padding:4px 8px;text-align:start;"
           "vertical-align:top;unicode-bidi:plaintext}th{background:#eef1f5}"
           "h2{margin-top:28px}@media print{body{margin:0}}</style>",
           "</head><body>", "<h1>%s</h1>" % _html.escape(title)]
    for head, body in sections:
        if head:
            out.append("<h2>%s</h2>" % _html.escape(head))
        if isinstance(body, str):
            out.append("<p>%s</p>" % _html.escape(body))
            continue
        if not body:
            out.append("<p>(none)</p>")
            continue
        cols = []
        for r in body:
            cols += [k for k in r if k not in cols]
        out.append("<table><tr>%s</tr>" % "".join(
            "<th>%s</th>" % _html.escape(str(c)) for c in cols))
        for r in body:
            out.append("<tr>%s</tr>" % "".join(
                "<td>%s</td>" % _html.escape(_cell(r.get(c))) for c in cols))
        out.append("</table>")
    out.append("</body></html>")
    return "\n".join(out) + "\n"


def _cell(v):
    if v is None:
        return "-"
    if isinstance(v, (list, tuple)):
        return ", ".join(map(str, v))
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def cmd_report(a):
    st = Store(a.project)
    since = a.since
    if a.days:
        since = time.strftime("%Y-%m-%d", time.localtime(
            time.time() - a.days * 86400))
    if a.kind == "events":
        events = load_events(st.root, since, set(a.only.split(","))
                             if a.only else None)
        text = "".join(json.dumps(dict(e, schema=EVENT_SCHEMA),
                                  ensure_ascii=False) + "\n"
                       for e in events)
    else:
        prices = {}
        pf = st.root / "prices.json"
        if pf.is_file():
            prices = _json(pf) or {}
        run = a.run
        other = None
        if a.kind == "compare":
            if len(a.refs) != 2:
                die("report compare RUN RUN (two run ids, a path's name for "
                    "its last run, or last)")
            run, other = a.refs
        elif a.refs:
            die("only compare takes run ids; use --run RUN")
        title, sections, events = build_report(
            st.root, a.kind, run, a.path, since, set(a.only.split(","))
            if a.only else None, other, prices)
        text = render(title, sections, about(st.root, events), a.format)
    if a.output:
        out = Path(a.output)
        if not out.is_absolute():
            out = Path.cwd() / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print("wrote %s" % out)
    else:
        print(text, end="")
    return 0


def add_report_parser(sub):
    s = sub.add_parser(
        "report", aliases=["تقرير"],
        help="reports from everything Tawjih has recorded: project, flow, "
        "deps, build, hardware, ai, errors, history, full, compare RUN RUN; "
        "events gives the unified records as JSON lines")
    s.add_argument("kind", choices=REPORT_KINDS + ("events",))
    s.add_argument("refs", nargs="*", help="compare: two runs")
    s.add_argument("--run", help="flow, errors, history, ai: one run (its "
                   "id, a path's name for its last run, or last)")
    s.add_argument("--path", help="flow: only this path's runs")
    s.add_argument("--since", help="only events from this date "
                   "(YYYY-MM-DD)")
    s.add_argument("--days", type=int, help="only the last DAYS days")
    s.add_argument("--only", help="history, events: these kinds, such as "
                   "run,eval,version")
    s.add_argument("--format", default="md",
                   choices=("md", "json", "csv", "html"))
    s.add_argument("-o", "--output", help="a file (else the screen)")
    s.set_defaults(fn=cmd_report)
    return s


__all__ = [
    "EVENT_KEYS", "EVENT_SCHEMA", "REPORT_KINDS", "add_report_parser",
    "build_report", "cmd_report", "compare_runs", "load_events",
    "resolve_run", "to_html",
]
