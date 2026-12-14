"""Autonomous multi-turn agent loop bounded by project governance policy.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import json
import time
from pathlib import Path

from .core import Store, die, who
from .providers import POLICY_FILE, call_model, load_policy


def _parse_agent_reply(raw):
    """Extract structured JSON step from model text, falling back to final answer."""
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    return {"action": "finish", "output": raw}


def run_agent_loop(
    root,
    goal,
    backend=None,
    model="",
    tools=None,
    max_turns=None,
    allow_code=False,
    allow_hardware=False,
):
    """Execute a bounded tool-using agent loop enforcing tawjih.policy.json."""
    root = Path(root)
    pol = load_policy(root)

    if allow_code and not pol.get("allow_code", False):
        raise PermissionError(
            "project policy (%s) forbids code execution in agent loop" % POLICY_FILE
        )
    if allow_hardware and not pol.get("allow_hardware_control", False):
        raise PermissionError(
            "project policy (%s) forbids hardware control in agent loop" % POLICY_FILE
        )

    policy_cap = int(pol.get("max_agent_turns", 10))
    limit = policy_cap if max_turns is None else min(int(max_turns), policy_cap)
    if limit < 1:
        limit = 1

    tools = dict(tools or {})
    history = []
    final_output = ""
    status = "max_turns_reached"

    for turn in range(1, limit + 1):
        prompt_parts = [
            "Goal: %s" % goal,
            "Available tools: %s" % (", ".join(sorted(tools)) if tools else "none"),
            'Respond in JSON: {"action": "tool", "name": "...", "args": {...}} '
            'or {"action": "finish", "output": "..."}.',
        ]
        if history:
            prompt_parts.append("History:\n" + json.dumps(history, ensure_ascii=False))
        prompt = "\n\n".join(prompt_parts)

        raw, usage = call_model(root, backend, prompt, model or "")
        step = _parse_agent_reply(raw)
        action = str(step.get("action", "finish")).lower()

        if action == "finish":
            final_output = str(step.get("output", raw))
            history.append({
                "turn": turn,
                "action": "finish",
                "output": final_output,
                "usage": usage,
            })
            status = "completed"
            break

        if action == "tool":
            tname = str(step.get("name", ""))
            targs = step.get("args") if isinstance(step.get("args"), dict) else {}
            if tname not in tools:
                obs = "error: unknown or disallowed tool '%s'" % tname
            else:
                try:
                    obs = str(tools[tname](**targs))
                except Exception as e:
                    obs = "error: %s: %s" % (type(e).__name__, e)
            history.append({
                "turn": turn,
                "action": "tool",
                "tool": tname,
                "args": targs,
                "observation": obs,
                "usage": usage,
            })
        else:
            final_output = str(step.get("output", raw))
            history.append({"turn": turn, "action": action, "output": final_output})
            status = "completed"
            break

    return {
        "goal": goal,
        "status": status,
        "turns": len(history),
        "max_turns": limit,
        "output": final_output,
        "history": history,
        "by": who(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def cmd_agent(a):
    """Run an autonomous goal-directed loop within project policy limits."""
    st = Store(a.project)
    goal = " ".join(getattr(a, "goal", []) or []).strip()
    if getattr(a, "goal_file", None):
        goal = (
            Path(a.goal_file).read_text(encoding="utf-8-sig").strip()
            + ("\n" + goal if goal else "")
        ).strip()
    if not goal:
        die("give a goal or --goal-file")

    tools = {
        "list_trees": lambda: "\n".join(
            "%s [%s] %s" % (st.number(nid), nid, n.title)
            for nid, n in sorted(st.nodes.items())
        ) or "(empty project)",
        "read_node": lambda ref: st.nodes[st.resolve(ref)].human,
    }

    try:
        res = run_agent_loop(
            st.root,
            goal,
            backend=getattr(a, "backend", None),
            model=getattr(a, "model", "") or "",
            tools=tools,
            max_turns=getattr(a, "max_turns", None),
            allow_code=getattr(a, "allow_code", False),
            allow_hardware=getattr(a, "allow_hardware", False),
        )
    except PermissionError as e:
        die(str(e))

    if getattr(a, "json", False):
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print("status: %s (%d/%d turns)" % (res["status"], res["turns"], res["max_turns"]))
        print(res["output"])
    return 0 if res["status"] == "completed" else 1


def add_agent_parsers(sub):
    s = sub.add_parser(
        "agent",
        help="run a bounded autonomous agent loop governed by tawjih.policy.json",
    )
    s.add_argument("goal", nargs="*", help="the objective for the agent")
    s.add_argument("--goal-file", help="read the goal from a text file")
    s.add_argument("--backend", default=None, metavar="PROVIDER")
    s.add_argument("--model", help="model override")
    s.add_argument("--max-turns", type=int, help="maximum reasoning turns")
    s.add_argument("--allow-code", action="store_true", help="allow code tools if policy permits")
    s.add_argument("--allow-hardware", action="store_true", help="allow hardware control if policy permits")
    s.add_argument("--json", action="store_true", help="output full trace as JSON")
    s.set_defaults(fn=cmd_agent)


__all__ = [
    "add_agent_parsers",
    "cmd_agent",
    "run_agent_loop",
]
