"""tawjih agent: a bounded agent that proposes changes and never makes them.

A goal goes to a planner, then to an executor that works in turns with a
few tools (list, read and search files, stage a change, finish), then to a
verifier. The agent cannot write a file: what it proposes is staged, as
`edit --stage` does, and a person applies it with `tawjih stage --apply`.

Limits come from the project's policy:
- max_agent_turns: the most executor turns (12 by default);
- sandbox_isolation: what the agent may read of files tagged private.
  strict: nothing; process: only with a provider on this computer;
  none: as any file.

The same call twice in a row stops the agent (aborted_loop). Every run is
kept in history/agents/ with each turn, its observation and who ran it.
Without --execute, `agent run` only shows the plan of the run (planned).

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import json
import secrets
import time
from pathlib import Path

from .core import Store, die, who
from .providers import call_model, default_backend, load_policy, load_providers
from .commands import stage_change
from .router import PRIVATE_TAGS, provider_tier

AGENT_SIDES = ("human", "instructions", "code")
AGENT_TOOLS = {
    "list_nodes": "{} -> the files: number, id, title, tags",
    "read_node": '{"ref": "1.2"} -> its human side, instructions, code',
    "search": '{"text": "words"} -> files whose title or sides have them',
    "propose_stage": '{"ref": "1.2", "instructions"?, "code"?, "human"?, '
                     '"why"?} -> staged for a person to review; code must '
                     'parse as Python',
    "finish": '{"summary": "what was staged and why"}',
}
PLANNER = """You plan work on a Tawjih project: a tree of small files, each
with a human side, instructions for a model, and optional Python code.

Goal: %s

Files:
%s

Answer with one JSON object only:
{"summary": "...", "target_nodes": ["<id>", ...],
 "steps": [{"step": 1, "action": "...", "target": "<id>", "detail": "..."}]}"""
EXECUTOR = """You carry out a plan on a Tawjih project, one tool call a
turn. You cannot change files: propose_stage stages a change for a person.

Goal: %s
Plan: %s
Tools:
%s

Turns so far:
%s

Answer with one JSON object only: {"thought": "...", "tool": "<name>",
"args": {...}}. Call finish when the goal is staged."""
VERIFIER = """Check changes staged for a Tawjih project against the goal.

Goal: %s

Staged changes:
%s

Answer with one JSON object only:
{"approved": true or false, "issues": ["..."], "notes": "..."}"""


def agents_dir(root):
    return Path(root) / "history" / "agents"


def _json_answer(text):
    """The first JSON object in a model's answer, or None."""
    if isinstance(text, dict):
        return text
    text = str(text or "")
    dec = json.JSONDecoder()
    i = text.find("{")
    while i >= 0:
        try:
            obj, _ = dec.raw_decode(text, i)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        i = text.find("{", i + 1)
    return None


class _Ask:
    """Model answers: from the provider, or from a list given by a test."""
    def __init__(self, root, backend, model, mock):
        self.root, self.backend, self.model = root, backend, model
        self.mock = list(mock) if mock is not None else None
        self.calls = 0

    def __call__(self, prompt):
        self.calls += 1
        if self.mock is not None:
            return self.mock.pop(0) if self.mock else None
        answer, _ = call_model(self.root, self.backend, prompt, self.model)
        return answer


def _private(n):
    return bool({t.lower() for t in n.tags} & PRIVATE_TAGS)


class _Tools:
    def __init__(self, st, isolation, local, trace):
        self.st, self.isolation, self.local, self.trace = st, isolation, \
            local, trace

    def _node(self, ref):
        try:
            nid = self.st.resolve(str(ref))
        except SystemExit as e:                 # Die: no such file
            return None, {"error": str(getattr(e, "msg", "") or
                                       "no file %s" % ref)}
        return self.st.nodes[nid], None

    def _readable(self, n):
        if not _private(n):
            return None
        if self.isolation == "strict":
            return ("file %s is private: blocked under strict "
                    "sandbox_isolation" % self.st.number(n.id))
        if self.isolation == "process" and not self.local:
            return ("file %s is private and the agent's provider is not on "
                    "this computer (sandbox_isolation process)"
                    % self.st.number(n.id))
        return None

    def list_nodes(self, args):
        return {"files": [{"number": self.st.number(i), "id": i,
                           "title": n.title, "tags": n.tags}
                          for i, n in self.st.nodes.items()]}

    def read_node(self, args):
        n, err = self._node(args.get("ref"))
        if err:
            return err
        why = self._readable(n)
        if why:
            return {"error": why}
        return {"id": n.id, "number": self.st.number(n.id),
                "title": n.title, "human": n.human,
                "instructions": n.instructions, "code": n.code,
                "expects": n.expects, "produces": n.produces}

    def search(self, args):
        words = str(args.get("text") or "").casefold()
        if not words:
            return {"error": "search needs text"}
        hits = []
        for i, n in self.st.nodes.items():
            seen = n.title if self._readable(n) else "\n".join(
                (n.title, n.human, n.instructions))
            if words in seen.casefold():
                hits.append({"number": self.st.number(i), "id": i,
                             "title": n.title})
        return {"files": hits[:30]}

    def propose_stage(self, args):
        n, err = self._node(args.get("ref"))
        if err:
            return err
        why = self._readable(n)
        if why:
            return {"error": why}
        if n.locked == "yes":
            return {"error": "file %s is locked" % self.st.number(n.id)}
        sides = {s: args[s] for s in AGENT_SIDES
                 if isinstance(args.get(s), str)}
        if not sides:
            return {"error": "propose_stage needs instructions, code or human"}
        if "code" in sides and sides["code"].strip():
            try:
                compile(sides["code"], n.id + ".code", "exec")
            except SyntaxError as e:
                return {"error": "the code does not parse: %s (line %s)" % (
                    e.msg, e.lineno)}
        note = "agent %s: %s" % (self.trace["id"],
                                 str(args.get("why") or self.trace["goal"]))
        files = [stage_change(self.st, n, s, v, note[:300])
                 for s, v in sides.items()]
        rel = [str(f.relative_to(self.st.root)).replace("\\", "/")
               for f in files]
        self.trace["staged_files"].append({
            "id": n.id, "number": self.st.number(n.id), "sides": list(sides),
            "stage_path": rel[0], "stage_paths": rel})
        return {"status": "staged", "sides": list(sides), "stage_paths": rel}


def _save(root, trace):
    d = agents_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    f = d / ("%s.json" % trace["id"])
    trace["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    f.write_text(json.dumps(trace, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    return f


def run_agent_loop(root, goal, max_turns=None, dry_run=True, verify=True,
                   backend=None, model="", mock_responses=None):
    """Plan, act in turns, verify; returns (trace, its file). With dry_run
    nothing is asked of a model: the trace shows what the run would be."""
    st = Store(str(root))
    root = st.root
    pol = load_policy(root)
    cap = pol["max_agent_turns"]
    turns = min(int(max_turns), cap) if max_turns else cap
    if turns < 1:
        die("--max-turns must be at least 1")
    backend = backend or default_backend(root)
    provs = load_providers(root)["providers"]
    local = provider_tier(backend, provs.get(backend) or
                          {"kind": backend}) == "local"
    trace = {"id": "agent-%s-%s" % (time.strftime("%Y%m%d-%H%M%S"),
                                    secrets.token_hex(3)),
             "goal": goal, "by": who(),
             "started": time.strftime("%Y-%m-%d %H:%M:%S"),
             "backend": backend, "model": model, "provider_tier":
             "local" if local else "cloud",
             "policy": {"max_agent_turns": cap, "turns_allowed": turns,
                        "sandbox_isolation": pol["sandbox_isolation"]},
             "tools": sorted(AGENT_TOOLS), "verify": bool(verify),
             "plan": None, "turns": [], "staged_files": [],
             "verification": None, "status": "planned"}
    if dry_run:
        return trace, _save(root, trace)
    ask = _Ask(root, backend, model, mock_responses)
    tools = _Tools(st, pol["sandbox_isolation"], local, trace)
    outline = "\n".join("%s [%s] %s%s" % (st.number(i), i, n.title,
                                          " (private)" if _private(n) else "")
                        for i, n in st.nodes.items()) or "(none)"
    plan = _json_answer(ask(PLANNER % (goal, outline)))
    if not plan:
        trace["status"] = "no_plan"
        return trace, _save(root, trace)
    trace["plan"] = plan
    tool_lines = "\n".join("- %s %s" % kv for kv in AGENT_TOOLS.items())
    last = None
    status = "turn_limit"
    for i in range(turns):
        done = "\n".join(
            "%d. %s %s -> %s" % (t["turn"], t["tool"], json.dumps(
                t["args"], ensure_ascii=False)[:300], json.dumps(
                t["observation"], ensure_ascii=False)[:1500])
            for t in trace["turns"]) or "(none)"
        raw = ask(EXECUTOR % (goal, json.dumps(plan, ensure_ascii=False),
                              tool_lines, done))
        if raw is None:
            status = "no_answer"
            break
        call = _json_answer(raw) or {}
        name, args = call.get("tool"), call.get("args") or {}
        turn = {"turn": i + 1, "thought": str(call.get("thought") or ""),
                "tool": name, "args": args}
        key = json.dumps([name, args], sort_keys=True, ensure_ascii=False)
        if key == last:
            turn["observation"] = {"error": "the same call as the turn "
                                   "before: the agent is stopped"}
            trace["turns"].append(turn)
            status = "aborted_loop"
            break
        last = key
        if name == "finish":
            turn["observation"] = {"status": "finished"}
            trace["turns"].append(turn)
            trace["summary"] = str(args.get("summary") or "")
            status = "finished"
            break
        fn = getattr(tools, name, None) if name in AGENT_TOOLS else None
        turn["observation"] = fn(args if isinstance(args, dict) else {}) \
            if fn else {"error": "no tool %r; the tools are %s" % (
                name, ", ".join(sorted(AGENT_TOOLS)))}
        trace["turns"].append(turn)
    if status == "finished":
        status = "completed"
        if verify and trace["staged_files"]:
            staged = []
            for s in trace["staged_files"]:
                for p in s["stage_paths"]:
                    d = json.loads((root / p).read_text(encoding="utf-8"))
                    staged.append("%s %s:\n%s" % (s["number"], d["side"],
                                                  d["text"][:3000]))
            v = _json_answer(ask(VERIFIER % (goal, "\n\n".join(staged))))
            trace["verification"] = v
            if not v or v.get("approved") is not True:
                status = "needs_review"
    trace["status"] = status
    trace["model_calls"] = ask.calls
    return trace, _save(root, trace)


def _traces(root):
    d = agents_dir(root)
    out = []
    for f in sorted(d.glob("agent-*.json")) if d.is_dir() else []:
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except ValueError:
            continue
    return out


def cmd_agent(a):
    st = Store(a.project)
    if a.action == "list":
        rows = _traces(st.root)
        if not rows:
            print("no agent runs yet (tawjih agent run GOAL)")
        for t in rows:
            print("%-30s %-13s %2d turns %d staged  %s" % (
                t["id"], t["status"], len(t.get("turns", [])),
                len(t.get("staged_files", [])), t["goal"][:60]))
        return 0
    if a.action == "show":
        if not a.goal:
            die("agent show needs a run id (agent list)")
        f = agents_dir(st.root) / ("%s.json" % a.goal)
        if not f.is_file():
            die("no agent run %s" % a.goal)
        print(f.read_text(encoding="utf-8"))
        return 0
    if not a.goal:
        die("agent run needs a GOAL")
    trace, f = run_agent_loop(st.root, a.goal, a.max_turns,
                              dry_run=not a.execute, verify=not a.no_verify,
                              backend=a.agent_backend, model=a.agent_model)
    if a.json:
        print(json.dumps(trace, ensure_ascii=False))
        return 0
    p = trace["policy"]
    print("agent %s: %s" % (trace["id"], trace["status"]))
    print("  goal:      %s" % trace["goal"])
    print("  provider:  %s (%s)" % (trace["backend"], trace["provider_tier"]))
    print("  turns:     %d of %d allowed (policy max_agent_turns %d)" % (
        len(trace["turns"]), p["turns_allowed"], p["max_agent_turns"]))
    print("  isolation: %s" % p["sandbox_isolation"])
    for t in trace["turns"]:
        obs = t["observation"]
        print("  %2d %-14s %s" % (t["turn"], t["tool"], obs.get("error") or
                                 obs.get("status") or "ok"))
    for s in trace["staged_files"]:
        print("  staged:    %s %s  (tawjih stage --show %s)" % (
            s["number"], ", ".join(s["sides"]), s["number"]))
    if trace["status"] == "planned":
        print("nothing asked of a model; add --execute to run it")
    print("record: %s" % f)
    return 0


def add_agent_parser(sub):
    s = sub.add_parser("agent", aliases=["وكيل"],
                       help="a bounded agent that "
                       "plans, reads files and stages changes for review "
                       "(never writes a file); run, list, show")
    s.add_argument("action", choices=["run", "list", "show"])
    s.add_argument("goal", nargs="?", help="run: the goal; show: a run id")
    s.add_argument("--max-turns", type=int, help="at most this many turns "
                   "(never more than the policy's max_agent_turns)")
    s.add_argument("--execute", action="store_true", help="ask the model "
                   "(without it the run is only planned)")
    s.add_argument("--no-verify", action="store_true",
                   help="skip the verifier's check of what was staged")
    s.add_argument("--provider", dest="agent_backend",
                   help="the provider (by default the project's)")
    s.add_argument("--agent-model", dest="agent_model", default="",
                   help="the model, if not the provider's")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_agent)
    return s


__all__ = [
    "AGENT_SIDES", "AGENT_TOOLS", "add_agent_parser", "agents_dir",
    "cmd_agent",
    "run_agent_loop",
]
