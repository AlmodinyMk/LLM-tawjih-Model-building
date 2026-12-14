"""Bounded autonomous agent loop with planner/executor/verifier stages,
syntax verification, stage-only proposals, loop detection, and strict privacy.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import ast
import json
import re
import time
from pathlib import Path

from .core import Store, die, who
from .providers import call_model, load_policy


def _parse_json_reply(raw):
    if isinstance(raw, dict):
        return dict(raw)
    txt = str(raw or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, re.S)
    if fence:
        txt = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", txt, re.S)
        if brace:
            txt = brace.group(1)
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    return {"tool": "finish", "args": {"summary": str(raw).strip()}}


def _next_model_json(root, backend, prompt, model, mock_iter):
    if mock_iter is not None:
        try:
            item = next(mock_iter)
            return _parse_json_reply(item), {"provider": "mock", "in": 0, "out": 0}
        except StopIteration:
            return {"tool": "finish", "args": {"summary": "mock responses exhausted"}}, {"provider": "mock"}
    raw, usage = call_model(root, backend, prompt, model=model)
    return _parse_json_reply(raw), usage


def _is_private_node(node):
    tags = {t.lower() for t in (node.tags or [])}
    return bool(tags & {"private", "secret", "confidential", "local-only"})


def _execute_agent_tool(st, pol, call, staged_files):
    tool = call.get("tool", "")
    args = call.get("args") or {}
    isolation = pol.get("sandbox_isolation", "process")

    if tool == "list_nodes":
        rows = []
        for nid, n in sorted(st.nodes.items()):
            if isolation == "strict" and _is_private_node(n):
                continue
            rows.append({"id": nid, "number": st.number(nid), "title": n.title})
        return {"nodes": rows[:50]}

    if tool == "read_node":
        ref = str(args.get("ref", ""))
        if not ref:
            return {"error": "missing ref"}
        try:
            nid = st.resolve(ref)
            node = st.nodes[nid]
        except Exception as e:
            return {"error": str(e)}
        if isolation == "strict" and _is_private_node(node):
            return {"error": "access to private node '%s' blocked under strict sandbox_isolation" % nid}
        return {
            "id": nid,
            "title": node.title,
            "human": node.human,
            "instructions": node.instructions,
            "code": node.code,
            "tags": list(node.tags or []),
        }

    if tool == "propose_stage":
        ref = str(args.get("ref", ""))
        if not ref:
            return {"error": "missing ref"}
        try:
            nid = st.resolve(ref)
            node = st.nodes[nid]
        except Exception as e:
            return {"error": str(e)}
        if isolation == "strict" and _is_private_node(node):
            return {"error": "staging on private node '%s' blocked under strict sandbox_isolation" % nid}

        new_code = args.get("code")
        if new_code is not None and str(new_code).strip():
            try:
                ast.parse(str(new_code))
            except SyntaxError as e:
                return {"error": "Python syntax check failed: %s" % e}

        sdir = Path(st.root) / "stage"
        sdir.mkdir(parents=True, exist_ok=True)
        proposal = {
            "node_id": nid,
            "staged_by": "agent:" + who(),
            "staged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "human": args.get("human", node.human),
            "instructions": args.get("instructions", node.instructions),
            "code": new_code if new_code is not None else node.code,
        }
        rel_path = Path("stage") / ("%s_agent_%d.json" % (nid, len(staged_files) + 1))
        (Path(st.root) / rel_path).write_text(
            json.dumps(proposal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        rec = {"node_id": nid, "stage_path": rel_path.as_posix()}
        staged_files.append(rec)
        return {"status": "staged", "node_id": nid, "stage_path": rec["stage_path"]}

    return {"error": "unknown tool '%s'" % tool}


def run_agent_loop(
    root,
    goal,
    backend=None,
    model="",
    max_turns=None,
    dry_run=True,
    verify=True,
    mock_responses=None,
):
    """Run a bounded Planner -> Executor -> Verifier agent loop and persist its trace."""
    st = Store(root)
    pol = load_policy(st.root)
    policy_cap = int(pol.get("max_agent_turns", 12))
    effective_turns = min(int(max_turns), policy_cap) if max_turns is not None else policy_cap
    if effective_turns < 1:
        die("max_agent_turns must be >= 1")

    agent_id = "ag-" + time.strftime("%Y%m%d-%H%M%S") + ("-%03d" % int((time.time() % 1) * 1000))
    traces_dir = Path(st.root) / "runs" / "agents"
    traces_dir.mkdir(parents=True, exist_ok=True)
    trace_file = traces_dir / (agent_id + ".json")

    effective_policy = {
        "max_agent_turns": effective_turns,
        "sandbox_isolation": pol.get("sandbox_isolation", "process"),
        "allow_code": pol.get("allow_code", True),
        "allow_network": pol.get("allow_network", True),
        "allow_hardware_control": pol.get("allow_hardware_control", False),
    }

    if dry_run:
        trace = {
            "id": agent_id,
            "by": who(),
            "goal": goal,
            "status": "planned",
            "policy": effective_policy,
            "plan": {"summary": "Dry-run plan for: " + goal, "steps": []},
            "turns": [],
            "staged_files": [],
            "verification": None,
        }
        trace_file.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return trace, trace_file

    mock_iter = iter(mock_responses) if mock_responses is not None else None

    # 1. Planner stage
    plan_obj, _ = _next_model_json(
        st.root, backend, "Create a JSON execution plan for goal: %s" % goal, model, mock_iter
    )

    # 2. Bounded Executor loop with loop detection
    turns = []
    staged_files = []
    seen_calls = set()
    status = "max_turns_reached"
    final_summary = ""

    for turn_idx in range(1, effective_turns + 1):
        hist = json.dumps(turns[-4:], ensure_ascii=False)
        action, usage = _next_model_json(
            st.root, backend,
            "Goal: %s\nPlan: %s\nRecent turns: %s" % (goal, json.dumps(plan_obj), hist),
            model, mock_iter,
        )
        tool = action.get("tool", "finish")
        args = action.get("args") or {}

        if tool == "finish":
            final_summary = str(args.get("summary") or action.get("answer") or "completed")
            turns.append({
                "turn": turn_idx,
                "thought": action.get("thought", ""),
                "tool": "finish",
                "args": args,
                "observation": {"status": "finished", "summary": final_summary},
                "usage": usage,
            })
            status = "completed"
            break

        sig = (tool, json.dumps(args, sort_keys=True, ensure_ascii=False))
        if sig in seen_calls:
            turns.append({
                "turn": turn_idx,
                "thought": action.get("thought", ""),
                "tool": tool,
                "args": args,
                "observation": {"error": "repeated identical tool call detected; aborting loop"},
                "usage": usage,
            })
            status = "aborted_loop"
            break
        seen_calls.add(sig)

        obs = _execute_agent_tool(st, pol, action, staged_files)
        turns.append({
            "turn": turn_idx,
            "thought": action.get("thought", ""),
            "tool": tool,
            "args": args,
            "observation": obs,
            "usage": usage,
        })

    # 3. Verifier stage
    verification = None
    if verify and status == "completed":
        ver_obj, _ = _next_model_json(
            st.root, backend,
            "Verify staged proposals for goal '%s': %s" % (goal, json.dumps(staged_files)),
            model, mock_iter,
        )
        verification = ver_obj
        if ver_obj.get("approved") is False:
            status = "verification_failed"

    trace = {
        "id": agent_id,
        "by": who(),
        "goal": goal,
        "status": status,
        "summary": final_summary,
        "policy": effective_policy,
        "plan": plan_obj,
        "turns": turns,
        "staged_files": staged_files,
        "verification": verification,
    }
    trace_file.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return trace, trace_file


def cmd_agent(a):
    traces_dir = Path(a.project) / "runs" / "agents"
    if a.agent_cmd == "list":
        if not traces_dir.is_dir():
            print("no agent runs recorded")
            return 0
        files = sorted(traces_dir.glob("ag-*.json"))
        if not files:
            print("no agent runs recorded")
            return 0
        for f in files:
            try:
                rec = json.loads(f.read_text(encoding="utf-8-sig"))
                print("%-24s status=%-16s turns=%d goal=%s" % (
                    rec.get("id", f.stem), rec.get("status", "?"),
                    len(rec.get("turns", [])), rec.get("goal", ""),
                ))
            except Exception:
                print(f.name)
        return 0

    goal = " ".join(a.goal).strip()
    if not goal:
        die("provide a goal for agent run")
    dry = not bool(a.execute)
    trace, _ = run_agent_loop(
        root=a.project,
        goal=goal,
        backend=a.backend,
        model=a.model or "",
        max_turns=a.max_turns,
        dry_run=dry,
        verify=not a.no_verify,
    )
    if a.json:
        print(json.dumps(trace, ensure_ascii=False, indent=2))
    else:
        print("[%s] status=%s turns=%d/%d" % (
            trace["id"], trace["status"], len(trace["turns"]),
            trace["policy"]["max_agent_turns"],
        ))
    return 0 if trace["status"] in ("planned", "completed") else 1


def add_agent_parser(sub):
    s = sub.add_parser("agent", help="bounded autonomous agent planner/executor/verifier")
    asub = s.add_subparsers(dest="agent_cmd", required=True)

    p_run = asub.add_parser("run", help="plan or execute a bounded agent loop")
    p_run.add_argument("goal", nargs="+", help="objective for the agent")
    p_run.add_argument("--backend", default=None)
    p_run.add_argument("--model", default="")
    p_run.add_argument("--max-turns", type=int, default=None)
    p_run.add_argument("--execute", action="store_true", help="execute live loop instead of dry-run plan")
    p_run.add_argument("--no-verify", action="store_true", help="skip verifier stage")
    p_run.add_argument("--json", action="store_true")

    asub.add_parser("list", help="list saved agent traces")
    s.set_defaults(fn=cmd_agent)


__all__ = [
    "add_agent_parser",
    "cmd_agent",
    "run_agent_loop",
]
