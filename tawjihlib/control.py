"""tawjih ctl and tawjih ps: control runs while they run, and see the state
of every operation in one place.

    tawjih ctl pause RUN | resume RUN | stop RUN | cancel RUN --yes
    tawjih ctl skip RUN STEP [--with OUTPUT]
    tawjih ps [--json]

A running path run reads history/live/control-RUN.json before each step.
ctl writes that file; the run pauses there, goes on, stops (its kept
answers and record stay, and `ctl resume` or `run NAME --resume
--input-from RUN` goes on from where it stopped), is cancelled (not to be
resumed), or skips a step that has not started (with an output to pass on,
or left out with the steps that need it). A step already running finishes
first: a model call or a code step is never cut off in the middle.

RUN is the run's id (as `ps` and runs/ show it), a path's name (its run),
or `last`. `ctl resume` on a run that stopped (its process has ended)
starts it again with --resume and the same input, provider and options.

`ps` lists the runs (running, paused, stopped and those whose process is
gone), the runtime jobs not finished, the model servers and the schedules.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import json
import os
import sys
import time
from pathlib import Path

from .core import Store, alive, die, who, who_label
from .engine import control_file, read_control
from .commands import find_run_record
from .serving import load_servers, read_pid

CONTROL_ACTIONS = ("pause", "resume", "stop", "cancel", "skip")
FINAL = ("done", "failed", "collected", "cancelled", "failed to start")


def _json(f):
    try:
        v = json.loads(Path(f).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return v if isinstance(v, dict) else None


def live_runs(root):
    """The runs that have a live file: [(run id, record, process alive)],
    newest first."""
    d = Path(root) / "history" / "live"
    out = []
    for f in d.glob("*.json") if d.is_dir() else []:
        if f.name.startswith("control-"):
            continue
        rec = _json(f)
        if not rec:
            continue
        rid = rec.get("run") or f.stem.split("-", 1)[-1]
        out.append((rid, rec, alive(rec.get("pid"))))
    return sorted(out, key=lambda x: -(x[1].get("t0") or 0))


def find_live(root, ref):
    runs = [r for r in live_runs(root) if r[2]]
    if ref in ("last", "latest", "آخر", "اخر"):
        return runs[0] if runs else None
    for r in runs:
        if r[0] == ref:
            return r
    named = [r for r in runs if r[1].get("name") == ref]
    if len(named) > 1:
        die("path %s has %d runs going: name one (%s)" % (
            ref, len(named), ", ".join(r[0] for r in named)))
    if named:
        return named[0]
    return None


def request(root, rid, action=None, skip=None):
    """Write or update the control request for a running run."""
    f = control_file(root, rid)
    c = read_control(f) or {}
    if action:
        c["action"] = action
    if skip:
        c.setdefault("skip", {}).update(skip)
    c["by"], c["at"] = who(), time.strftime("%Y-%m-%d %H:%M:%S")
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, f)
    return f


def _progress(rec):
    steps = rec.get("steps") or []
    done = sum(1 for p in steps if p.get("status") in ("done", "skipped",
                                                       "failed"))
    cur = [p for p in steps if p.get("status") == "running"]
    return done, len(steps), cur


def _wait(root, rid, want, timeout):
    """Wait until the run shows one of the statuses in want, or ends (then
    its record's status)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        for r, rec, up in live_runs(root):
            if r == rid:
                if rec.get("status") in want:
                    return rec.get("status")
                if not up:
                    return "ended"
                break
        else:
            return "ended"
        time.sleep(0.2)
    return None


def cmd_ctl(a):
    st = Store(a.project)
    root = st.root
    act = a.action
    if act == "skip" and not a.step:
        die("ctl skip RUN STEP [--with OUTPUT]")
    if act == "cancel" and not a.yes:
        die("a cancelled run is not resumed; add --yes to cancel it (or "
            "stop it, which can be resumed)")
    found = find_live(root, a.run)
    if found is None:
        return _not_running(a, st)
    rid, rec, _ = found
    done, total, cur = _progress(rec)
    if act == "skip":
        sid = st.resolve(a.step)
        step = next((p for p in rec.get("steps") or [] if p.get("id") == sid),
                    None)
        if step is None:
            die("%s is not a step of run %s" % (a.step, rid))
        if step.get("status") not in ("waiting", None):
            die("step %s has already %s; only steps that have not started "
                "can be skipped" % (st.number(sid), step.get("status")))
        request(root, rid, skip={sid: a.with_ if a.with_ is not None
                                 else None})
        print("%s: step %s will be skipped%s" % (
            rid, st.number(sid), " and %r passed on" % a.with_
            if a.with_ is not None else "; the steps that need it too"))
        return 0
    state = rec.get("status")
    if act == "resume" and state != "paused":
        c = read_control(control_file(root, rid)) or {}
        if c.get("action") != "pause":
            die("run %s is %s, not paused" % (rid, state))
    if act == "pause" and state == "paused":
        print("%s is already paused" % rid)
        return 0
    request(root, rid, action=act)
    where = "at step %d of %d (%s)" % (
        done + 1, total, ", ".join(p.get("title", "?") for p in cur)) \
        if cur else "between steps"
    word = {"pause": "pauses", "resume": "goes on", "stop": "stops",
            "cancel": "is cancelled"}[act]
    print("%s %s before its next step; it is %s now" % (rid, word, where))
    if a.wait:
        want = {"pause": ("paused",), "resume": ("running",),
                "stop": ("stopped",), "cancel": ("cancelled",)}[act]
        got = _wait(root, rid, want, a.wait)
        if got == "ended":
            try:
                got = find_run_record(st, rid).get("status") or got
            except SystemExit:      # no record yet: "ended" says enough
                got = "ended"
        print("now: %s" % (got or "no change yet (still in a step?)"))
    return 0


def _not_running(a, st):
    """ctl on a run that is not running now: resume a stopped run, cancel
    it; anything else is an error."""
    rec = find_run_record(st, a.run)
    rid = rec.get("run") or rec["_id"]
    state = rec.get("status")
    if a.action == "resume":
        if state != "stopped":
            die("run %s is %s; only a stopped run is resumed (run it again "
                "with: tawjih run %s --input-from %s)" % (
                    rid, state, rec.get("name"), rid))
        argv = ["-p", str(st.root), "run", rec["name"], "--resume",
                "--input-from", rid]
        if rec.get("backend"):
            argv += ["--backend", rec["backend"]]
        if rec.get("allow_code"):
            argv.append("--allow-code")
        if (rec.get("max_workers") or 1) > 1:
            argv += ["--max-workers", str(rec["max_workers"])]
        if rec.get("on_failure") == "continue":
            argv += ["--on-failure", "continue"]
        for sid, how in (rec.get("skip") or {}).items():
            if how == "left out":
                argv += ["--skip", sid]
        print("resuming %s: tawjih %s" % (rid, " ".join(argv[2:])))
        if not getattr(a, "rerun", None):
            die("cannot start a run from here; run: tawjih %s"
                % " ".join(argv[2:]))
        return a.rerun(argv) or 0
    if a.action == "cancel" and state == "stopped":
        f = Path(st.root) / "history" / ("production-%s.json" % rec["_id"])
        data = _json(f) or {}
        data["status"] = "cancelled"
        data.setdefault("control", []).append(
            {"action": "cancel", "by": who(),
             "at": time.strftime("%Y-%m-%d %H:%M:%S"), "before_step": None})
        f.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        print("%s: cancelled; it will not be resumed" % rid)
        return 0
    print("error: run %s is not running (it is %s)" % (rid, state),
          file=sys.stderr)
    return 1


# ----------------------------------------------------------------------- ps
def status_rows(root, days=1):
    root = Path(root)
    rows = []
    seen = set()
    for rid, rec, up in live_runs(root):
        done, total, cur = _progress(rec)
        state = rec.get("status") if up else "gone (its process ended)"
        c = read_control(control_file(root, rid)) or {}
        if up and c.get("action") in ("stop", "cancel", "pause") and \
                state == "running":
            state = "running (%s asked)" % c["action"]
        seen.add(rid)
        rows.append({"kind": "run", "name": rec.get("name"), "id": rid,
                     "state": state, "progress": "%d/%d" % (done, total),
                     "now": ", ".join(p.get("number", "?") for p in cur)
                     or None, "started": rec.get("started"),
                     "by": who_label(rec.get("by")) or None,
                     "pid": rec.get("pid")})
    since = time.time() - days * 86400
    hdir = root / "history"
    recs = []
    for f in sorted(hdir.glob("production-*.json")) if hdir.is_dir() else []:
        if f.stat().st_mtime >= since:
            recs.append((f, _json(f) or {}))
    resumed = {r.get("resumed_from") for _, r in recs} - {None}
    for f, rec in recs:
        rid = rec.get("run") or f.stem[len("production-"):]
        if rid in seen or rid in resumed or rec.get("status") not in (
                "stopped", "cancelled", "failed", "partial"):
            continue
        done = len(rec.get("steps_done") or [p for p in rec.get("steps", [])
                                             if p.get("status") == "done"])
        rows.append({"kind": "run", "name": rec.get("name"), "id": rid,
                     "state": rec.get("status"),
                     "progress": "%d/%d" % (done, len(rec.get("steps") or [])),
                     "now": "tawjih ctl resume %s" % rid
                     if rec.get("status") == "stopped" else None, "started": rec.get("started"),
                     "by": who_label(rec.get("by")) or None, "pid": None})
    jdir = root / "models" / "jobs"
    for f in sorted(jdir.glob("*/job.json")) if jdir.is_dir() else []:
        j = _json(f) or {}
        if j.get("status") in FINAL:
            continue
        rows.append({"kind": "job", "name": j.get("name"), "id": j.get("id"),
                     "state": j.get("status"), "progress": None,
                     "now": j.get("runtime"), "started": j.get("started") or
                     j.get("created"), "by": who_label(j.get("by")) or None,
                     "pid": None})
    try:
        servers = load_servers(root)["servers"]
    except SystemExit:
        servers = {}
    for name in sorted(servers):
        pid = read_pid(root, name)
        rows.append({"kind": "server", "name": name, "id": None,
                     "state": "running" if pid else "stopped",
                     "progress": None, "now": servers[name].get("engine"),
                     "started": None, "by": None, "pid": pid})
    sched = _json(root / "schedules.json") or {}
    for name, job in sorted(sched.items()):
        if not isinstance(job, dict):
            continue
        rows.append({"kind": "schedule", "name": name, "id": None,
                     "state": "paused" if job.get("paused") else "active",
                     "progress": None, "now": job.get("path"),
                     "started": job.get("last_run"), "by": None, "pid": None})
    return rows


def cmd_ps(a):
    st = Store(a.project)
    rows = status_rows(st.root, a.days)
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    if not rows:
        print("nothing is running, stopped, scheduled or served")
        return 0
    print("%-9s %-14s %-26s %-30s %-7s %s" % ("KIND", "NAME", "ID", "STATE",
                                              "STEPS", "NOW"))
    for r in rows:
        print("%-9s %-14s %-26s %-30s %-7s %s" % (
            r["kind"], (r["name"] or "-")[:14], (r["id"] or "-")[:26],
            (r["state"] or "-")[:30], r["progress"] or "-", r["now"] or ""))
    return 0


def add_control_parsers(sub, rerun=None):
    """rerun(argv): runs a tawjih command line (the CLI gives it, so that a
    stopped run can be started again without this module importing it)."""
    s = sub.add_parser(
        "ctl", aliases=["تحكم"],
        help="control a running run between its steps: pause, resume, "
        "stop (resumable), cancel, skip a step; resume also starts a "
        "stopped run again")
    s.add_argument("action", choices=CONTROL_ACTIONS)
    s.add_argument("run", help="the run's id (tawjih ps), a path's name, "
                   "or last")
    s.add_argument("step", nargs="?", help="skip: the step (a file)")
    s.add_argument("--with", dest="with_", metavar="OUTPUT",
                   help="skip: pass this on as the step's output")
    s.add_argument("--wait", type=float, nargs="?", const=60.0,
                   metavar="SECONDS", help="wait until the run shows it "
                   "(default 60 s)")
    s.add_argument("--yes", action="store_true", help="cancel: yes")
    s.set_defaults(fn=cmd_ctl, rerun=rerun)
    p = sub.add_parser("ps", aliases=["حالة"], help="every operation's "
                       "state: runs (running, paused, stopped), jobs, "
                       "servers, schedules")
    p.add_argument("--days", type=float, default=1,
                   help="stopped and failed runs of the last DAYS (1)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ps)
    return s


__all__ = [
    "CONTROL_ACTIONS", "add_control_parsers", "cmd_ctl", "cmd_ps",
    "find_live", "live_runs", "request", "status_rows",
]
