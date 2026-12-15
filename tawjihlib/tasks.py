"""tawjih task: the project's tasks, for a person and for the assistant.

A task has a title, a status (todo, doing, blocked, done, dropped), a
priority, an optional due date, the files it concerns, tags and notes. They
are kept in tasks.json at the project's root; each change is a line in its
history, which `tawjih report history` reads.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import json
import os
import re
import time

from .core import Store, die, who

TASKS_FILE = "tasks.json"
TASKS_SCHEMA = "tawjih.tasks.v1"
STATUSES = ("todo", "doing", "blocked", "done", "dropped")
OPEN = ("todo", "doing", "blocked")
PRIORITIES = ("low", "normal", "high")
MOVES = {"start": "doing", "block": "blocked", "done": "done",
         "drop": "dropped", "reopen": "todo"}
STATUS_AR = {"todo": "للعمل", "doing": "جارية", "blocked": "معلّقة",
             "done": "منجزة", "dropped": "متروكة"}


def actor():
    """Who changes a task: the person, or the assistant working for them."""
    by = who() or {}
    if os.environ.get("TAWJIH_ASSISTANT"):
        by = dict(by, via="assistant (%s)" % os.environ["TAWJIH_ASSISTANT"])
    return by or None


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load_tasks(root):
    f = root / TASKS_FILE
    if not f.is_file():
        return {"schema": TASKS_SCHEMA, "next": 1, "tasks": []}
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except ValueError as e:
        die("%s is not readable JSON (%s)" % (TASKS_FILE, e))
    data.setdefault("next", 1 + len(data.get("tasks", [])))
    data.setdefault("tasks", [])
    return data


def save_tasks(root, data):
    f = root / TASKS_FILE
    tmp = f.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, f)


def find_task(data, ref):
    ref = str(ref).upper().lstrip("#")
    if not ref.startswith("T"):
        ref = "T" + ref
    for t in data["tasks"]:
        if t["id"] == ref:
            return t
    die("no task %s (tawjih task list --all)" % ref)


def _due(text):
    if text in (None, ""):
        return None
    if text in ("none", "-"):
        return ""
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return text
    m = re.fullmatch(r"\+(\d+)d", text)
    if m:
        return time.strftime("%Y-%m-%d", time.localtime(
            time.time() + 86400 * int(m.group(1))))
    die("--due is YYYY-MM-DD, +Nd (in N days) or none")


def _refs(st, refs):
    out = []
    for r in refs or []:
        nid = st.resolve(r)
        if nid not in out:
            out.append(nid)
    return out


def _log(t, action, **kv):
    entry = {"at": now(), "by": actor(), "action": action}
    entry.update({k: v for k, v in kv.items() if v not in (None, "", [])})
    t.setdefault("history", []).append(entry)
    t["updated"] = entry["at"]


def _line(st, t):
    files = ", ".join(st.number(n) if n in st.nodes else n + "?"
                      for n in t.get("files", []))
    bits = [t["id"], "%-7s" % t["status"], {"high": "!", "low": "·"}.get(
        t.get("priority"), " "), t["title"]]
    if t.get("due"):
        late = t["status"] in OPEN and t["due"] < time.strftime("%Y-%m-%d")
        bits.append("(due %s%s)" % (t["due"], ", late" if late else ""))
    if files:
        bits.append("[%s]" % files)
    if t.get("tags"):
        bits.append(" ".join("#" + x for x in t["tags"]))
    return "  ".join(bits)


def _sorted(tasks):
    pr = {"high": 0, "normal": 1, "low": 2}
    return sorted(tasks, key=lambda t: (
        STATUSES.index(t["status"]), pr.get(t.get("priority"), 1),
        t.get("due") or "9999", int(t["id"][1:])))


def task_report(st, data):
    """A markdown summary of the tasks."""
    tasks = data["tasks"]
    today = time.strftime("%Y-%m-%d")
    lines = ["# Tasks", "", "| status | count |", "|---|---|"]
    for s in STATUSES:
        lines.append("| %s | %d |" % (s, sum(t["status"] == s
                                           for t in tasks)))
    late = [t for t in tasks if t["status"] in OPEN and t.get("due") and
            t["due"] < today]
    for title, group in (("Late", late),
                         ("Open", [t for t in tasks if t["status"] in OPEN]),
                         ("Done", [t for t in tasks
                                   if t["status"] == "done"][-20:])):
        if group:
            lines += ["", "## " + title, ""]
            lines += ["- " + _line(st, t) for t in _sorted(group)]
    return "\n".join(lines) + "\n"


def cmd_task(a):
    st = Store(a.project)
    root = st.root
    data = load_tasks(root)
    act = a.action
    if act == "add":
        title = " ".join(a.words).strip()
        if not title:
            die("task add TITLE")
        t = {"id": "T%d" % data["next"], "title": title, "status": "todo",
             "priority": a.priority or "normal", "due": _due(a.due) or None,
             "files": _refs(st, a.ref), "tags": list(a.tag or []),
             "created": now(), "by": actor(), "notes": []}
        if a.note:
            t["notes"].append({"at": now(), "by": actor(), "text": a.note})
        _log(t, "add")
        data["next"] += 1
        data["tasks"].append(t)
        save_tasks(root, data)
        print("added " + _line(st, t))
        return 0
    if act == "list":
        tasks = data["tasks"]
        if a.status:
            tasks = [t for t in tasks if t["status"] == a.status]
        elif not a.all:
            tasks = [t for t in tasks if t["status"] in OPEN]
        if a.ref:
            want = set(_refs(st, a.ref))
            tasks = [t for t in tasks if want & set(t.get("files", []))]
        for x in a.tag or []:
            tasks = [t for t in tasks if x in t.get("tags", [])]
        if a.json:
            print(json.dumps(_sorted(tasks), ensure_ascii=False, indent=2))
            return 0
        if not tasks:
            print("no tasks" + ("" if a.all else " open (--all for every "
                                "one)"))
        for t in _sorted(tasks):
            print(_line(st, t))
        return 0
    if act == "report":
        text = task_report(st, data)
        if a.out:
            (root / a.out).write_text(text, encoding="utf-8")
            print("wrote " + a.out)
        else:
            print(text, end="")
        return 0
    if not a.words:
        die("task %s ID" % act)
    t = find_task(data, a.words[0])
    rest = " ".join(a.words[1:]).strip()
    if act == "show":
        print(_line(st, t))
        print("created %s by %s" % (t.get("created"), _by(t.get("by"))))
        for n in t.get("notes", []):
            print("  note %s (%s): %s" % (n["at"], _by(n.get("by")),
                                          n["text"]))
        for h in t.get("history", []):
            extra = {k: v for k, v in h.items()
                     if k not in ("at", "by", "action")}
            print("  %s %s %s %s" % (h["at"], h["action"], _by(h.get("by")),
                                     json.dumps(extra, ensure_ascii=False)
                                     if extra else ""))
        return 0
    if act in MOVES:
        new = MOVES[act]
        if t["status"] == new:
            print("%s is already %s" % (t["id"], new))
            return 0
        old, t["status"] = t["status"], new
        note = a.note or rest
        if note:
            t.setdefault("notes", []).append({"at": now(), "by": actor(),
                                              "text": note})
        if new in ("done", "dropped"):
            t["closed"] = now()
        _log(t, act, **{"from": old, "to": new, "note": note})
    elif act == "note":
        if not (rest or a.note):
            die("task note ID TEXT")
        t.setdefault("notes", []).append({"at": now(), "by": actor(),
                                          "text": rest or a.note})
        _log(t, "note")
    elif act == "set":
        changed = {}
        if rest:
            changed["title"] = t["title"] = rest
        if a.priority:
            changed["priority"] = t["priority"] = a.priority
        if a.due is not None:
            changed["due"] = t["due"] = _due(a.due) or None
        if a.ref:
            changed["files"] = t["files"] = _refs(st, a.ref)
        if a.tag:
            changed["tags"] = t["tags"] = list(a.tag)
        if not changed:
            die("task set ID [NEW TITLE] [--priority] [--due] [--ref] [--tag]")
        _log(t, "set", **{"changed": sorted(changed)})
    elif act == "rm":
        if not a.yes:
            die("task rm removes the task and its history; add --yes "
                "(or task drop ID keeps it)")
        data["tasks"].remove(t)
        save_tasks(root, data)
        print("removed %s" % t["id"])
        return 0
    save_tasks(root, data)
    print(_line(st, t))
    return 0


def _by(by):
    if not by:
        return "-"
    name = by.get("name") or by.get("id") or "-"
    return name + (" via " + by["via"] if by.get("via") else "")


def task_events(root):
    """Each change of a task, for tawjih report (one shape: tawjih.event.v1
    fields, filled by reports)."""
    f = root / TASKS_FILE
    if not f.is_file():
        return []
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return []
    out = []
    for t in data.get("tasks", []):
        for h in t.get("history", []):
            out.append({"time": h.get("at"), "kind": "task",
                        "name": "%s %s" % (t["id"], h.get("action")),
                        "status": h.get("to") or ("todo" if h.get("action") == "add"
                                                   else t["status"]),
                        "by": h.get("by"), "ref": t["id"],
                        "files": list(t.get("files", [])),
                        "details": {"title": t["title"]}})
    return out


def add_task_parser(sub):
    s = sub.add_parser("task", aliases=["tasks", "مهمة", "مهام"],
                       help="the project's tasks: add, list, start, block, "
                       "done, drop, reopen, note, set, show, report, rm")
    s.add_argument("action", choices=["add", "list", "show", "start",
                                      "block", "done", "drop", "reopen",
                                      "note", "set", "report", "rm"])
    s.add_argument("words", nargs="*", metavar="ID|TITLE",
                   help="add: the title; others: the task (T3 or 3), then "
                   "a note or (set) a new title")
    s.add_argument("--ref", action="append", metavar="REF",
                   help="a file the task concerns (repeat)")
    s.add_argument("--due", help="YYYY-MM-DD, +Nd, or none")
    s.add_argument("--priority", choices=PRIORITIES)
    s.add_argument("--tag", action="append")
    s.add_argument("--note", help="a note with the change")
    s.add_argument("--status", choices=STATUSES, help="list: only these")
    s.add_argument("--all", action="store_true", help="list: closed too")
    s.add_argument("--json", action="store_true")
    s.add_argument("-o", "--out", help="report: a file in the project")
    s.add_argument("--yes", action="store_true", help="rm: yes, remove it")
    s.set_defaults(fn=cmd_task)


__all__ = ["MOVES", "STATUSES", "TASKS_FILE", "add_task_parser", "cmd_task",
           "find_task", "load_tasks", "task_events", "task_report"]
