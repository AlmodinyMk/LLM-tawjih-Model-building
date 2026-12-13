"""Autonomous multi-turn agent loop (Planner / Executor / Verifier) with
policy-bounded execution, loop detection, and stage/ sandboxing for Tawjih.

Standard-library Python 3.11+ only. All generated edits are written strictly
to `stage/` (never directly overwriting canonical project nodes without human
`tawjih accept`), and turn counts are bounded by `max_agent_turns` in
`tawjih.policy.json`.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""
import ast
import hashlib
import json
import re
import time
from pathlib import Path

from .core import (
    NAME_RE,
    Store,
    __version__,
    die,
    inside,
    who,
)
from .providers import (
    POLICY_DEFAULT,
    call_provider,
    load_policy,
    load_providers,
    policy_check_network,
)

AGENT_ROLES = ("planner", "executor", "verifier")

PLANNER_SYSTEM = """You are the Tawjih Planner Agent.
Break the user's goal into a clear, minimal sequence of concrete steps operating on Tawjih project nodes.
Respond ONLY with a valid JSON object matching this exact schema:
{
  "summary": "one-sentence plan summary",
  "target_nodes": ["node_id_or_number"],
  "steps": [
    {"step": 1, "action": "inspect|propose|verify", "target": "node_ref", "detail": "what to do"}
  ]
}"""

EXECUTOR_SYSTEM = """You are the Tawjih Executor Agent.
You inspect Tawjih nodes (which separate human-readable 'instructions' from machine-executable 'code') and propose safe updates into stage/.
You MUST respond ONLY with a valid JSON object matching this exact schema:
{
  "thought": "brief reasoning for this turn",
  "tool": "list_nodes|read_node|propose_stage|finish",
  "args": {
    "ref": "node id, number (e.g. 1.1.1), or alias (for read_node / propose_stage)",
    "title": "optional updated title (for propose_stage)",
    "instructions": "updated human-readable instructions (for propose_stage)",
    "code": "updated executable code (for propose_stage)",
    "summary": "final completion summary (for finish)"
  }
}
Never combine prose outside the JSON object."""

VERIFIER_SYSTEM = """You are the Tawjih Verifier Agent.
Review the proposed changes staged for a Tawjih project against the user's goal and code safety rules.
Respond ONLY with a valid JSON object matching this exact schema:
{
  "approved": true,
  "issues": ["list of concrete defects, empty if approved"],
  "notes": "concise verification report"
}"""


# ------------------------------------------------------------------ helpers
def _check_name(name, label="name"):
    if not isinstance(name, str) or not re.fullmatch(NAME_RE, name):
        die("%s may contain only letters, digits, '_' and '-'" % label)
    return name


def _agents_dir(root):
    return Path(root) / "agents"


def _stage_dir(root, run_id):
    return inside(Path(root) / "stage", run_id)


def _extract_json(text):
    """Parse a JSON object from model output, tolerating markdown code fences."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("empty model response")
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if m:
        raw = m.group(1).strip()
    else:
        first = raw.find("{")
        last = raw.rfind("}")
        if first != -1 and last != -1 and last > first:
            raw = raw[first:last + 1]
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("expected JSON object, got %s" % type(obj).__name__)
    return obj


def _syntax_verify_code(code_text, title=""):
    """Perform deterministic static checks on proposed code before staging."""
    issues = []
    code = (code_text or "").strip()
    if not code:
        return issues
    looks_python = (
        title.endswith(".py")
        or any(kw in code for kw in ("def ", "import ", "from ", "class "))
    )
    if looks_python:
        try:
            ast.parse(code)
        except SyntaxError as e:
            issues.append("Python SyntaxError at line %s: %s" % (e.lineno, e.msg))
    return issues


def _effective_limits(root, requested_turns=None):
    pol = load_policy(root)
    policy_max = int(pol.get("max_agent_turns") or POLICY_DEFAULT["max_agent_turns"])
    isolation = str(pol.get("sandbox_isolation") or POLICY_DEFAULT["sandbox_isolation"])
    if requested_turns is not None:
        if requested_turns < 1:
            die("--max-turns must be >= 1")
        turns = min(int(requested_turns), policy_max)
    else:
        turns = policy_max
    return pol, turns, isolation


# ----------------------------------------------------------- sandboxed tools
class AgentSandbox:
    """Policy-enforced tool surface exposed to the Executor agent."""

    def __init__(self, root, run_id, isolation="process"):
        self.root = Path(root).resolve()
        self.run_id = run_id
        self.isolation = isolation
        self.store = Store(self.root)
        self.staged_files = []

    def list_nodes(self):
        items = []
        for nid in self.store.order():
            n = self.store.nodes[nid]
            items.append({
                "id": nid,
                "number": self.store.number(nid),
                "title": n.title,
                "aliases": list(n.aliases),
                "tags": list(n.tags),
                "has_code": bool(n.code.strip()),
            })
        return {"count": len(items), "nodes": items}

    def read_node(self, ref):
        if not ref:
            return {"error": "missing 'ref' argument"}
        try:
            nid = self.store.resolve(str(ref))
        except SystemExit:
            return {"error": "unknown node reference '%s'" % ref}
        n = self.store.nodes[nid]
        if self.isolation == "strict" and "private" in n.tags:
            return {
                "error": "node %s is tagged 'private' and blocked under strict sandbox_isolation" % nid
            }
        return {
            "id": nid,
            "number": self.store.number(nid),
            "title": n.title,
            "aliases": list(n.aliases),
            "tags": list(n.tags),
            "instructions": n.instructions,
            "code": n.code,
        }

    def propose_stage(self, ref, title=None, instructions=None, code=None):
        if not ref:
            return {"error": "missing 'ref' argument"}
        try:
            nid = self.store.resolve(str(ref))
        except SystemExit:
            return {"error": "unknown node reference '%s'" % ref}
        orig = self.store.nodes[nid]
        new_title = str(title).strip() if title else orig.title
        new_inst = str(instructions) if instructions is not None else orig.instructions
        new_code = str(code) if code is not None else orig.code

        lint_issues = _syntax_verify_code(new_code, new_title)
        if lint_issues:
            return {
                "error": "staged code failed static verification",
                "issues": lint_issues,
            }

        sdir = _stage_dir(self.root, self.run_id) / nid
        sdir.mkdir(parents=True, exist_ok=True)
        payload = {
            "node_id": nid,
            "number": self.store.number(nid),
            "original_title": orig.title,
            "proposed_title": new_title,
            "instructions": new_inst,
            "code": new_code,
            "staged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "run_id": self.run_id,
        }
        out_json = sdir / "proposal.json"
        out_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if new_code.strip():
            (sdir / "code.txt").write_text(new_code.strip() + "\n", encoding="utf-8")
        if new_inst.strip():
            (sdir / "instructions.md").write_text(new_inst.strip() + "\n", encoding="utf-8")

        record = {
            "node_id": nid,
            "number": self.store.number(nid),
            "title": new_title,
            "stage_path": str(out_json.relative_to(self.root)),
        }
        self.staged_files = [x for x in self.staged_files if x["node_id"] != nid]
        self.staged_files.append(record)
        return {"status": "staged", "proposal": record}


# --------------------------------------------------------------- agent engine
def _invoke_role(root, provider_name, system_prompt, user_prompt,
                 mock_responses=None):
    """Invoke a configured LLM provider (or deterministic test double)."""
    if mock_responses is not None:
        if not mock_responses:
            raise RuntimeError("mock_responses queue exhausted")
        item = mock_responses.pop(0)
        return item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)

    cfg = load_providers(root)
    pname = provider_name or cfg.get("default")
    if not pname:
        die("no provider specified and no default provider configured in providers.json")
    provs = cfg.get("providers") or {}
    if pname not in provs:
        die("unknown provider '%s' in providers.json" % pname)
    pinfo = provs[pname]
    policy_check_network(root, pinfo.get("url", ""))
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    res = call_provider(pname, pinfo, messages)
    if isinstance(res, dict):
        return res.get("text") or res.get("content") or json.dumps(res)
    return str(res)


def run_agent_loop(root, goal, provider=None, max_turns=None,
                   dry_run=False, verify=True, mock_responses=None):
    """Execute a bounded Planner -> Executor -> Verifier loop."""
    root = Path(root).resolve()
    pol, turn_limit, isolation = _effective_limits(root, max_turns)
    run_id = "agent-%s" % time.strftime("%Y%m%d-%H%M%S")
    adir = inside(_agents_dir(root), run_id)
    adir.mkdir(parents=True, exist_ok=True)

    sandbox = AgentSandbox(root, run_id=run_id, isolation=isolation)
    nodes_overview = sandbox.list_nodes()

    trace = {
        "schema": "tawjih.agent.run.v1",
        "tawjih_version": __version__,
        "run_id": run_id,
        "by": who(),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "goal": goal,
        "provider": provider or "(default)",
        "policy": {
            "max_agent_turns": turn_limit,
            "sandbox_isolation": isolation,
            "human_approval": pol.get("human_approval", "never"),
        },
        "plan": None,
        "turns": [],
        "verification": None,
        "staged_files": [],
        "status": "planned" if dry_run else "running",
    }

    if dry_run:
        trace["plan"] = {
            "summary": "Dry-run plan for goal: %s" % goal,
            "target_nodes": [n["id"] for n in nodes_overview["nodes"][:5]],
            "steps": [
                {
                    "step": 1,
                    "action": "inspect",
                    "target": "project",
                    "detail": "Read %d project nodes under %s isolation" % (
                        nodes_overview["count"], isolation
                    ),
                },
                {
                    "step": 2,
                    "action": "propose",
                    "target": "stage/%s" % run_id,
                    "detail": "Write candidate changes strictly inside stage/ (up to %d turns)" % turn_limit,
                },
                {
                    "step": 3,
                    "action": "verify",
                    "target": "stage/%s" % run_id,
                    "detail": "Run static syntax checks and Verifier review",
                },
            ],
        }
        trace_f = adir / "trace.json"
        trace_f.write_text(
            json.dumps(trace, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return trace, trace_f

    # Step 1: Planner
    planner_prompt = (
        "Goal: %s\n\nProject nodes:\n%s"
        % (goal, json.dumps(nodes_overview, ensure_ascii=False, indent=2))
    )
    raw_plan = _invoke_role(root, provider, PLANNER_SYSTEM, planner_prompt,
                            mock_responses=mock_responses)
    plan_obj = _extract_json(raw_plan)
    trace["plan"] = plan_obj

    # Step 2: Bounded Executor Loop
    history = []
    seen_calls = set()
    finish_summary = ""
    status = "max_turns_reached"

    for turn in range(1, turn_limit + 1):
        exec_prompt = (
            "Goal: %s\n\nPlan:\n%s\n\nTurn %d of %d.\n"
            "Prior observations:\n%s\n\nChoose the next JSON action."
            % (
                goal,
                json.dumps(plan_obj, ensure_ascii=False),
                turn,
                turn_limit,
                json.dumps(history[-6:], ensure_ascii=False, indent=2) if history else "[]",
            )
        )
        raw_step = _invoke_role(root, provider, EXECUTOR_SYSTEM, exec_prompt,
                                mock_responses=mock_responses)
        try:
            action = _extract_json(raw_step)
        except Exception as e:
            obs = {"error": "invalid JSON from executor: %s" % e}
            trace["turns"].append({"turn": turn, "raw": raw_step, "observation": obs})
            history.append({"turn": turn, "observation": obs})
            continue

        tool = str(action.get("tool") or "").strip()
        args = action.get("args") if isinstance(action.get("args"), dict) else {}

        # Loop detection guard
        sig_raw = json.dumps({"tool": tool, "args": args}, sort_keys=True, ensure_ascii=False)
        sig = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:16]
        if sig in seen_calls and tool != "finish":
            obs = {"error": "loop detected: repeated identical call to '%s'" % tool}
            trace["turns"].append({
                "turn": turn,
                "thought": action.get("thought", ""),
                "tool": tool,
                "args": args,
                "observation": obs,
            })
            status = "aborted_loop"
            break
        seen_calls.add(sig)

        if tool == "list_nodes":
            obs = sandbox.list_nodes()
        elif tool == "read_node":
            obs = sandbox.read_node(args.get("ref"))
        elif tool == "propose_stage":
            obs = sandbox.propose_stage(
                ref=args.get("ref"),
                title=args.get("title"),
                instructions=args.get("instructions"),
                code=args.get("code"),
            )
        elif tool == "finish":
            finish_summary = str(args.get("summary") or "Completed.")
            obs = {"status": "finished", "summary": finish_summary}
            trace["turns"].append({
                "turn": turn,
                "thought": action.get("thought", ""),
                "tool": tool,
                "args": args,
                "observation": obs,
            })
            status = "completed"
            break
        else:
            obs = {"error": "unknown tool '%s'" % tool}

        step_rec = {
            "turn": turn,
            "thought": action.get("thought", ""),
            "tool": tool,
            "args": args,
            "observation": obs,
        }
        trace["turns"].append(step_rec)
        history.append(step_rec)

    trace["staged_files"] = sandbox.staged_files

    # Step 3: Verifier
    if verify and sandbox.staged_files and status in ("completed", "max_turns_reached"):
        staged_contents = []
        for item in sandbox.staged_files:
            p = root / item["stage_path"]
            if p.is_file():
                staged_contents.append(json.loads(p.read_text(encoding="utf-8")))
        ver_prompt = (
            "Goal: %s\n\nStaged proposals:\n%s\n\nVerify correctness and safety."
            % (goal, json.dumps(staged_contents, ensure_ascii=False, indent=2))
        )
        raw_ver = _invoke_role(root, provider, VERIFIER_SYSTEM, ver_prompt,
                               mock_responses=mock_responses)
        ver_obj = _extract_json(raw_ver)
        trace["verification"] = ver_obj
        if not ver_obj.get("approved", False):
            status = "verification_failed"

    trace["status"] = status
    trace["summary"] = finish_summary
    trace["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    trace_f = adir / "trace.json"
    trace_f.write_text(
        json.dumps(trace, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return trace, trace_f


# ------------------------------------------------------------ CLI subcommands
def cmd_agent_run(a):
    root = Path(a.project)
    goal = " ".join(a.goal).strip()
    if not goal:
        die("agent run requires a goal description")
    dry_run = not bool(getattr(a, "run", False))
    trace, trace_f = run_agent_loop(
        root=root,
        goal=goal,
        provider=getattr(a, "provider", None),
        max_turns=getattr(a, "max_turns", None),
        dry_run=dry_run,
        verify=not bool(getattr(a, "no_verify", False)),
    )
    if getattr(a, "json", False):
        print(json.dumps(trace, ensure_ascii=False, indent=2))
        return 0 if trace["status"] in ("planned", "completed") else 1

    print("Agent Run [%s] — status: %s" % (trace["run_id"], trace["status"]))
    print("  Goal:      %s" % trace["goal"])
    print("  Isolation: %s (max turns: %d)" % (
        trace["policy"]["sandbox_isolation"], trace["policy"]["max_agent_turns"]))
    if trace.get("plan"):
        print("  Plan:      %s" % trace["plan"].get("summary", ""))
    print("  Turns:     %d" % len(trace["turns"]))
    if trace["staged_files"]:
        print("  Staged proposals (review with `tawjih diff` / `tawjih accept`):")
        for s in trace["staged_files"]:
            print("    - %s [%s]: %s" % (s["number"], s["node_id"], s["stage_path"]))
    if trace.get("verification"):
        v = trace["verification"]
        print("  Verifier:  approved=%s (%s)" % (v.get("approved"), v.get("notes", "")))
    print("  Trace:     %s" % trace_f)
    if dry_run:
        print("plan only; add --run to execute the bounded agent loop")
    return 0 if trace["status"] in ("planned", "completed") else 1


def cmd_agent_list(a):
    adir = _agents_dir(a.project)
    if not adir.is_dir():
        print("No agent runs recorded yet.")
        return 0
    runs = sorted(adir.glob("agent-*/trace.json"), reverse=True)
    if not runs:
        print("No agent runs recorded yet.")
        return 0
    for tf in runs[:20]:
        try:
            d = json.loads(tf.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        print("%s  %-18s  turns=%d  staged=%d  goal=%s" % (
            d.get("run_id", tf.parent.name),
            d.get("status", "?"),
            len(d.get("turns") or []),
            len(d.get("staged_files") or []),
            (d.get("goal") or "")[:60],
        ))
    return 0


def cmd_agent_inspect(a):
    run_id = _check_name(a.run_id, "run_id")
    tf = inside(_agents_dir(a.project), run_id) / "trace.json"
    if not tf.is_file():
        die("agent trace not found: %s" % tf)
    data = json.loads(tf.read_text(encoding="utf-8-sig"))
    if getattr(a, "json", False):
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    print("Agent Trace: %s (%s)" % (data.get("run_id"), data.get("status")))
    print("Goal: %s" % data.get("goal"))
    for t in data.get("turns") or []:
        print("  Turn %s [%s]: %s" % (t.get("turn"), t.get("tool"), t.get("thought", "")))
    if data.get("verification"):
        print("Verification: %s" % json.dumps(data["verification"], ensure_ascii=False))
    return 0


def add_agent_parsers(sub):
    """Register `tawjih agent ...` subcommands onto the main CLI parser."""
    p = sub.add_parser("agent", help="Policy-bounded autonomous Planner/Executor/Verifier agents")
    ag_sub = p.add_subparsers(dest="agent_cmd", required=True)

    sr = ag_sub.add_parser("run", help="Plan or execute a bounded autonomous agent loop into stage/")
    sr.add_argument("goal", nargs="+", help="Goal description for the agent")
    sr.add_argument("--provider", help="Named provider from providers.json")
    sr.add_argument("--max-turns", type=int, help="Turn cap (clamped to policy max_agent_turns)")
    sr.add_argument("--no-verify", action="store_true", help="Skip the Verifier agent pass")
    sr.add_argument("--run", action="store_true", help="Execute against the configured provider (default: dry-run plan)")
    sr.add_argument("--json", action="store_true", help="Output full trace as JSON")
    sr.set_defaults(fn=cmd_agent_run)

    sl = ag_sub.add_parser("list", help="List recorded agent runs")
    sl.set_defaults(fn=cmd_agent_list)

    si = ag_sub.add_parser("inspect", help="Inspect a recorded agent trace")
    si.add_argument("run_id", help="Agent run ID (e.g. agent-20261214-013000)")
    si.add_argument("--json", action="store_true", help="Output raw trace JSON")
    si.set_defaults(fn=cmd_agent_inspect)


__all__ = [
    "AGENT_ROLES",
    "AgentSandbox",
    "EXECUTOR_SYSTEM",
    "PLANNER_SYSTEM",
    "VERIFIER_SYSTEM",
    "add_agent_parsers",
    "cmd_agent_inspect",
    "cmd_agent_list",
    "cmd_agent_run",
    "run_agent_loop",
]
