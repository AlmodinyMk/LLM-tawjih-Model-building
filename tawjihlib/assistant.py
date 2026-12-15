"""tawjih assist: an assistant that comes with Tawjih, for managing the
project's files, editing books and writing in human language: never the
machine side, never code, never a run.

Its one tool is `tawjih`, and that tool accepts only the commands in ALLOW,
checked here, in Tawjih, whichever assistant calls it:

- on Linux and macOS, Agent Zero Lite (`pip install a0lite`, upgraded by
  its own authors) with the plugin `tawjih assist install` writes: the
  plugin takes A0 Lite's terminal away and gives it this tool instead;
- on Windows, or anywhere with --builtin, a small assistant built into
  Tawjih: the same tool, the same rules, the project's own providers and
  policy.

What it writes to a file's human or reading side is staged (stage/), and a
person applies it with `tawjih stage --apply`. It cannot give --yes, apply,
drop, run, or reach the machine side, code, policy, providers or hardware.
A file tagged private is not shown to it unless the policy's
sandbox_isolation is none (or, for the built-in assistant, its provider is
on this computer and the isolation is process).

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import argparse
import json
import os
import re
import secrets
import shlex
import shutil
import sys
import time
from pathlib import Path

from .core import Store, __version__, die, who
from .providers import (
    call_model, default_backend, load_policy, load_providers,
)
from .commands import stage_change
from .router import PRIVATE_TAGS, provider_tier

ASSIST_SCHEMA = "tawjih.assist.v1"
HUMAN_SIDES = {"human": "human", "reading": "reading", "science": "reading",
               "بشري": "human", "علمي": "reading"}
# command -> what it may carry. "ref" commands name a file first.
ALLOW = {
    # reading
    "tree": {"opts": {"--branch": 1}},
    "show": {"opts": {"--type": 1}, "ref": True, "types": True},
    "read": {"opts": {}, "ref": True},
    "search": {"opts": {"--branch": 1, "--tag": 1, "--rank": 0,
                       "--semantic": 0, "--top": 1}},
    "glossary": {"opts": {}},
    "status": {"opts": {}},
    "log": {"opts": {}, "ref": True},
    "check": {"opts": {}},
    "library": {"opts": {}},
    "stage": {"opts": {"--show": 0}},
    "report": {"opts": {"--format": 1, "--since": 1, "--days": 1,
                        "--only": 1}, "kinds": ("project", "deps", "history",
                                                "flow", "errors")},
    "ps": {"opts": {}},
    # managing files
    "new": {"opts": {"--parent": 1, "--level": 1}},
    "rename": {"opts": {}, "ref": True},
    "move": {"opts": {"--to": 1, "--root": 0, "--position": 1}, "ref": True},
    "copy": {"opts": {"--to": 1, "--root": 0, "--branch": 0, "--title": 1},
             "ref": True},
    "import": {"opts": {"--parent": 1}},
    # books
    "deposit": {"opts": {"--part": 1}},
    "ingest": {"opts": {"--deposit": 0, "--with": 1}},
    "filter": {"opts": {"--parent": 1, "--ask": 1, "--size": 1}},
    # writing the human and reading sides, staged for review
    "edit": {"opts": {"--side": 1, "--ask": 1, "--stage": 0}, "ref": True},
    "propose": {"opts": {"--side": 1, "--text": 1, "--why": 1}, "ref": True},
    # tasks (rm stays a person's: it needs --yes)
    "task": {"opts": {"--ref": 1, "--due": 1, "--priority": 1, "--tag": 1,
                      "--note": 1, "--status": 1, "--all": 0, "--json": 0},
             "actions": ("add", "list", "show", "start", "block", "done",
                         "drop", "reopen", "note", "set", "report")},
    # reviews: which files a person has not reviewed (marking is theirs)
    "review": {"opts": {"--branch": 0}},
    "refs": {"opts": {}, "ref": True},
    "trace": {"opts": {"--impact": 1, "--cost": 0, "--path": 1}},
    # outside this computer: the policy's allow_web / allow_mcp decide
    "research": {"opts": {"--engine": 1, "--lang": 1, "--source": 1,
                          "--top": 1, "--max": 1, "--save": 1},
                 "actions": ("web", "papers", "fetch", "cite", "list",
                             "show")},
    "mcpc": {"opts": {"--args": 1, "--max": 1},
             "actions": ("list", "tools", "call")},
    # setting up and checking the project
    "init": {"opts": {}},
    "doctor": {"opts": {"--fix": 0}},
    "health": {"opts": {"--local": 0, "--json": 0}},
    "provider": {"opts": {"--kind": 1, "--base-url": 1, "--model": 1,
                          "--api-key-env": 1, "--timeout": 1, "--retries": 1,
                          "--num-ctx": 1, "--json": 0},
                 "actions": ("list", "add", "set", "default", "test",
                             "fallback")},
    "schedule": {"opts": {}, "nopos": True},
    "runtime": {"opts": {}, "actions": ("list", "jobs", "status")},
    # management statements, each one checked as the command it becomes
    "do": {"opts": {"--run": 0}},
}
NEVER = {"--yes", "--run", "--execute", "--apply", "--drop", "--allow-code",
         "--backend", "--provider", "--model", "--source", "--out", "-o",
         "-p", "--project", "--open", "--editor", "--raw"}
RULES = """You are the assistant that comes with Tawjih (توجيه), working in
the project in the current folder. You help with: managing its files
(trees of small files), editing books (the library, deposited books,
filtered passages), writing in human language (a file's human side and its
reading side), managing tasks, making reports, searching, reviews and
references, setting the project up and checking it, and research advice,
on this computer and, when the project's policy allows it, outside it. You
never touch a file's machine side or code, never run a path, and never
change the policy or hardware.

Your one tool is `tawjih`: its argument `args` is a tawjih command line as
a list, such as ["tree"], ["show", "1.2", "--type", "human"], ["search",
"words"], ["new", "Title", "--parent", "1"], ["move", "1.3", "--to", "2"],
["deposit", "book.md"], ["filter", "book"], ["task", "add", "Edit 1.2",
"--ref", "1.2", "--due", "+3d"], ["task", "list"], ["task", "done", "T3"],
["report", "project"], ["review"], ["doctor"], ["research", "papers",
"query"], ["research", "web", "query"], ["research", "fetch", "https://..."],
["research", "cite", "10.1000/xyz"], ["mcpc", "list"], ["mcpc", "call",
"server", "tool", "key=value"], ["do", "CREATE \"Notes\" IN 1"] (add "--run"
to run statements; without it they are only shown). To write a human or
reading side, give the whole new text: ["propose", "1.2", "--side", "human",
"--text", "...", "--why", "..."]; research results go to a reading side
with "--save", "1.2". Both are staged; the person applies them with
`tawjih stage --apply`, which you cannot do. Allowed commands: %s.
Anything else is refused: do not retry it, tell the person what they can
run themselves.

Research outside this computer needs the policy's allow_web (MCP servers:
allow_mcp); if it is refused, say so and tell the person the command that
allows it. Never put text of a file tagged private in a query: it is
refused. Give every fact you found with its source (title and address),
as research printed it; say plainly what you could not find or check.

Answer in the person's language (Arabic or English). Read before you
write. Say what you staged, changed or recorded, and why."""


class Refused(ValueError):
    pass


def _ref_node(st, ref):
    try:
        nid = st.resolve(ref)
    except SystemExit:
        raise Refused("no file %s" % ref)
    return st.nodes[nid]


def private_hidden(st, tier):
    """Whether files tagged private are kept from this assistant."""
    iso = load_policy(st.root)["sandbox_isolation"]
    return iso == "strict" or (iso == "process" and tier != "local")


def check_args(st, args, tier="cloud"):
    """The command line, checked: (args to run, or None for propose) or
    Refused with why. tier: where the assistant's model is ("local" or
    "cloud"; an outside assistant counts as cloud)."""
    if not args or not isinstance(args, list) or not all(
            isinstance(a, str) for a in args):
        raise Refused("args must be a list of strings, such as [\"tree\"]")
    cmd, rest = args[0], args[1:]
    spec = ALLOW.get(cmd)
    if spec is None:
        raise Refused("'%s' is not for the assistant; allowed: %s" % (
            cmd, ", ".join(ALLOW)))
    for a in rest:
        flag = a.split("=", 1)[0]
        if flag in NEVER and flag not in spec["opts"]:
            raise Refused("%s is not for the assistant" % flag)
        if flag.startswith("-") and flag not in spec["opts"] and \
                not re.fullmatch(r"-\d+(\.\d+)*", a):
            raise Refused("%s %s is not allowed (allowed: %s)" % (
                cmd, flag, ", ".join(spec["opts"]) or "no options"))
    opts, pos, i = {}, [], 0
    while i < len(rest):
        a = rest[i]
        flag, eq, val = a.partition("=")
        if flag in spec["opts"]:
            if spec["opts"][flag]:
                if eq:
                    opts.setdefault(flag, []).append(val)
                elif i + 1 < len(rest):
                    opts.setdefault(flag, []).append(rest[i + 1])
                    i += 1
                else:
                    raise Refused("%s needs a value" % flag)
            else:
                opts.setdefault(flag, []).append(True)
        else:
            pos.append(a)
        i += 1
    if spec.get("nopos") and pos:
        raise Refused("%s takes nothing more here: it only lists" % cmd)
    if spec.get("actions") and (not pos or pos[0] not in spec["actions"]):
        raise Refused("%s %s is not for the assistant (allowed: %s)" % (
            cmd, pos[0] if pos else "", ", ".join(spec["actions"])))
    if spec.get("actions"):
        pos = pos[1:]
    if spec.get("ref"):
        if not pos:
            raise Refused("%s needs a file" % cmd)
        n = _ref_node(st, pos[0])
        if {t.lower() for t in n.tags} & PRIVATE_TAGS and \
                private_hidden(st, tier):
            raise Refused("%s is private: the policy keeps it from the "
                          "assistant" % pos[0])
    if spec.get("types"):
        for t in opts.get("--type", []):
            if HUMAN_SIDES.get(t) is None:
                raise Refused("show --type is human or science (reading) "
                              "here, not %s" % t)
        if "--type" not in opts:
            args = args + ["--type", "human", "--type", "science"]
    if cmd == "report" and (not pos or pos[0] not in spec["kinds"]):
        raise Refused("report %s is not for the assistant (allowed: %s)" % (
            pos[0] if pos else "", ", ".join(spec["kinds"])))
    if cmd == "edit":
        side = (opts.get("--side") or [""])[-1]
        if side not in ("human", "reading"):
            raise Refused("edit --side is human or reading here")
        if "--stage" not in opts:
            args = args + ["--stage"]
    if cmd == "do":
        return None
    if cmd == "propose":
        side = HUMAN_SIDES.get((opts.get("--side") or [""])[-1])
        if side is None:
            raise Refused("propose --side is human or reading")
        if "--text" not in opts:
            raise Refused("propose needs --text: the whole new side")
        return None
    return args


def propose(st, args):
    """Stage a new human or reading side the assistant wrote."""
    rest = args[1:]
    ref = next(a for a in rest if not a.startswith("--"))
    vals = {}
    i = 0
    while i < len(rest):
        if rest[i] in ("--side", "--text", "--why") and i + 1 < len(rest):
            vals[rest[i]] = rest[i + 1]
            i += 2
            continue
        flag, eq, val = rest[i].partition("=")
        if eq and flag in ("--side", "--text", "--why"):
            vals[flag] = val
        i += 1
    n = _ref_node(st, ref)
    side = HUMAN_SIDES[vals["--side"]]
    f = stage_change(st, n, side, vals["--text"].rstrip() + "\n",
                     "assistant: " + (vals.get("--why") or "proposed"))
    return 0, ("staged the %s side of %s (%s) in %s; the person applies it "
               "with: tawjih stage --apply %s" % (
                   side, st.number(n.id), n.title, f.name, st.number(n.id)))


def run_do(st, args, runner, tier):
    """Management statements: each is translated into its command and
    checked like any other call. Without --run they are only shown."""
    from .script import translate_script
    run = "--run" in args
    text = " ".join(a for a in args[1:] if a != "--run")
    if not text.strip():
        return 2, "refused: do needs statements, such as: do CREATE \"Notes\""
    todo, problems = translate_script(text, "dry", False, tuple(
        load_providers(st.root)["providers"]))
    if problems:
        return 2, "not understood: " + "; ".join(problems)
    lines, checked = [], []
    for k, (stmt, argv, destructive) in enumerate(todo, 1):
        try:
            if destructive:
                raise Refused("it cannot be undone from here: a person runs "
                              "it")
            c = check_args(st, list(argv), tier)
        except Refused as e:
            return 2, "refused: statement %d (%s): %s" % (k, stmt, e)
        checked.append((stmt, c if c is not None else list(argv)))
        lines.append("%d. %s\n   -> tawjih %s" % (k, stmt, " ".join(
            shlex.quote(x) for x in argv)))
    if not run:
        return 0, "\n".join(lines + ["nothing was run; do ... --run runs "
                                     "these in order"])
    out = []
    for k, (stmt, c) in enumerate(checked, 1):
        if c[0] == "propose":
            code, text_ = propose(st, c)
        else:
            code, text_ = runner(["-p", str(st.root)] + c)
        out.append("== %d. %s\n%s" % (k, stmt, (text_ or "").strip()))
        if code:
            out.append("stopped at statement %d (exit %s)" % (k, code))
            return code, "\n".join(out)
    return 0, "\n".join(out)


def run_tool(root, args, runner, tier="cloud"):
    """Check and run one tool call: (exit code, text for the model)."""
    st = Store(str(root))
    try:
        checked = check_args(st, args, tier)
    except Refused as e:
        return 2, "refused: %s" % e
    if checked is None:
        if args[0] == "do":
            return run_do(st, args, runner, tier)
        return propose(st, args)
    code, out = runner(["-p", str(st.root)] + checked)
    return code, (out or "").strip()[-12000:] or "(no output)"


# ----------------------------------------------------- the built-in loop
REPLY = """
Reply with one JSON object and nothing else:
{"tawjih": ["command", "arg", ...]}  to call the tool, or
{"answer": "..."}                     to answer the person.
"""


def _parse(reply):
    text = (reply or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and ("tawjih" in obj or "answer" in obj):
                return obj
        except ValueError:
            pass                        # not JSON: the text is the answer
    return {"answer": text}


def _prompt(history):
    parts = [RULES % ", ".join(ALLOW), REPLY, "\n# The conversation\n"]
    for role, text in history:
        parts.append("%s: %s\n" % (role, text))
    parts.append("\nassistant (one JSON object):")
    return "\n".join(parts)


class Assistant:
    """The built-in assistant: one conversation, the project's provider,
    the tool above. ask() answers one message in at most max_turns calls."""

    def __init__(self, root, runner, backend=None, model="", ask=None):
        self.st = Store(str(root))
        self.root = self.st.root
        self.runner = runner
        self.backend = backend or default_backend(self.root)
        provs = load_providers(self.root)["providers"]
        self.tier = provider_tier(self.backend, provs.get(self.backend) or
                                  {"kind": self.backend})
        self.model = model
        self.ask_model = ask or (lambda p: call_model(
            self.root, self.backend, p, self.model)[0])
        self.turns = load_policy(self.root)["max_agent_turns"]
        self.history = []
        self.record = {"schema": ASSIST_SCHEMA, "by": who(),
                       "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "provider": self.backend, "tier": self.tier,
                       "tawjih": __version__, "assistant": "built-in",
                       "messages": []}
        self.file = self.root / "history" / "assistant" / (
            "assist-%s-%s.json" % (time.strftime("%Y%m%d-%H%M%S"),
                                   secrets.token_hex(3)))

    def ask(self, message, show=None):
        show = show or (lambda s: None)
        self.history.append(("person", message))
        entry = {"person": message, "calls": [], "answer": None}
        last = None
        for _ in range(self.turns):
            obj = _parse(self.ask_model(_prompt(self.history)))
            if "tawjih" in obj:
                args = obj["tawjih"]
                if args == last:
                    entry["answer"] = ("(stopped: the same call twice in a "
                                       "row)")
                    break
                last = args
                show("tawjih %s" % " ".join(shlex.quote(str(a))
                                            for a in args))
                code, out = run_tool(self.root, args, self.runner, self.tier)
                entry["calls"].append({"args": args, "code": code,
                                       "output": out[:2000]})
                self.history.append(("assistant", json.dumps(
                    obj, ensure_ascii=False)))
                self.history.append(("tool", "exit %d\n%s" % (code, out)))
                continue
            entry["answer"] = str(obj.get("answer", ""))
            self.history.append(("assistant", entry["answer"]))
            break
        else:
            entry["answer"] = "(stopped after %d calls: max_agent_turns)" % \
                self.turns
        self.record["messages"].append(entry)
        self.save()
        return entry["answer"]

    def save(self):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps(self.record, ensure_ascii=False,
                                        indent=2), encoding="utf-8")


# ------------------------------------------------- the A0 Lite plugin
A0_PLUGIN = "tawjih/assistant"
A0_RANGE = ">=0.11.3"
PLUGIN_CODE = '''"""Tawjih's assistant in Agent Zero Lite, written by `tawjih assist
install` (Tawjih %(version)s) for one project (PROJECT below).

It acts only when `tawjih assist` started A0 Lite (TAWJIH_ASSIST=1); then
its only tool is `tawjih`, which Tawjih itself checks and runs
(`tawjih assist tool`), so the rules live in Tawjih, not here. A0 Lite's
terminal and its other tools are taken away.
"""

import asyncio
import os
import shlex

from core import commands, config, ui
from core.extensions import Call, after
from extensions.tools import Result, tool

PYTHON = %(python)r
PROJECT = %(project)r
LIB = %(lib)r
RULES = %(rules)r
COMMANDS = %(commands)r   # Tawjih's commands, for the person to type
ON = os.environ.get("TAWJIH_ASSIST") == "1"
START = ["-c", "import sys; sys.path.insert(0, %%r); "
         "from tawjihlib.cli import main; main()" %% LIB, "-p", PROJECT]


async def as_person(argv):
    """A Tawjih command the person typed (/tree, /task list ...): run as
    them, not checked like the assistant's calls."""
    proc = await asyncio.create_subprocess_exec(
        PYTHON, *START, *argv, stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await proc.communicate()
    ui.write(out.decode("utf-8", "replace").rstrip())
    return proc.returncode


def typed(name):
    async def run(args):
        return await as_person([name] + shlex.split(args))
    return run


async def tawjih(args):
    proc = await asyncio.create_subprocess_exec(
        PYTHON, "-c", "import sys; sys.path.insert(0, %%r); "
        "from tawjihlib.cli import main; main()" %% LIB,
        "-p", PROJECT, "assist", "tool", "--", *[str(a) for a in args],
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=dict(os.environ, TAWJIH_ASSISTANT="a0lite"))
    out, _ = await proc.communicate()
    return Result(out.decode("utf-8", "replace"), ok=proc.returncode == 0)


if ON:
    tool("tawjih", RULES, {
        "type": "object",
        "properties": {"args": {
            "type": "array", "items": {"type": "string"},
            "description": "a tawjih command line as a list"}},
        "required": ["args"]})(tawjih)

    @after("extensions.tools.list_tools", order=1000)
    def only_tawjih(call: Call) -> None:
        for name in list(call.result):
            if name != "tawjih":
                del call.result[name]

    # Tawjih's commands as /commands. A name A0 Lite already has stays A0
    # Lite's; Tawjih's is /t-NAME (never merged). /tawjih (/t) runs any.
    taken = set()
    for c in commands.list_commands().values():
        taken |= {c.name, *c.aliases}
    commands.command("tawjih", "Tawjih: run a tawjih command as you: "
                     "tawjih <command> [args]", "t", "توجيه")(
        lambda args: as_person(shlex.split(args)))
    for name, about in COMMANDS:
        commands.command(name if name not in taken else "t-" + name,
                         "Tawjih: " + about)(typed(name))

    @after("extensions.agent.system_prompt", order=1000)
    def tawjih_prompt(call: Call) -> None:
        base = config.prompt("system")
        if isinstance(call.result, str) and call.result.startswith(base):
            call.result = RULES + call.result[len(base):]
'''


# not as /commands in A0 Lite: they hold the screen, serve, or start an
# assistant themselves
NOT_TYPED = {"top", "monitor", "dashboard", "open", "mcp", "serve", "assist",
             "a0", "observe", "langfuse", "edit", "server"}


def tawjih_commands():
    """(name, one line) of each Tawjih command, as A0 Lite /commands."""
    sub = _SUB[0]
    out = []
    for act in sub._choices_actions:
        if act.dest in NOT_TYPED:
            continue
        out.append((act.dest, " ".join((act.help or "").split())[:120]))
    return out


def a0_home():
    return Path(os.environ.get("A0LITE_HOME") or Path.home() / ".a0lite")


def a0_plugin_dir(project):
    """A0 Lite's own config root for this one folder (its `personal`
    root), so the plugin is there only when A0 Lite runs in the project."""
    project = Path(project).resolve()
    return (a0_home() / "config" / project.relative_to(project.anchor) /
            ".a0lite" / "plugins" / A0_PLUGIN)


def install_a0_plugin(project):
    d = a0_plugin_dir(project)
    (d / "extensions").mkdir(parents=True, exist_ok=True)
    (d / "plugin.json").write_text(json.dumps({
        "name": A0_PLUGIN, "title": "Tawjih",
        "description": "Tawjih's assistant: files, books and human "
        "language; its only tool is tawjih, checked by Tawjih",
        "version": __version__, "a0lite": A0_RANGE}, indent=2) + "\n",
        encoding="utf-8")
    (d / "extensions" / "tawjih.py").write_text(PLUGIN_CODE % {
        "version": __version__, "python": sys.executable,
        "project": str(Path(project).resolve()),
        "lib": str(Path(__file__).resolve().parent.parent),
        "rules": RULES % ", ".join(ALLOW),
        "commands": tawjih_commands()}, encoding="utf-8")
    return d


def uninstall_a0_plugin(project):
    d = a0_plugin_dir(project)
    if d.is_dir():
        shutil.rmtree(d)
        return d
    return None


def a0_command():
    """How to start A0 Lite here, as a command list, or None (not
    installed, or Windows, where it does not run). TAWJIH_A0LITE names a
    copy of its folder (as Tawjih AI ships it), run with this Python, which
    must then be 3.12 or newer."""
    if os.name == "nt":
        return None
    copy = os.environ.get("TAWJIH_A0LITE")
    if copy:
        main = Path(copy) / "__main__.py"
        if main.is_file() and sys.version_info >= (3, 12):
            return [sys.executable, str(main)]
        return None
    for name in ("a0lite", "a0"):
        path = shutil.which(name)
        if path:
            return [path]
    return None


__all__ = [
    "A0_PLUGIN", "ALLOW", "ASSIST_SCHEMA", "Assistant", "Refused",
    "a0_command", "a0_plugin_dir", "check_args", "install_a0_plugin",
    "run_tool",
]


# ------------------------------------------------------------- the CLI
def captured(rerun):
    """A runner for run_tool: a tawjih command line in this process, its
    output caught, no input, and a die() turned into an exit code."""
    import contextlib
    import io

    def run(argv):
        buf = io.StringIO()
        old_in = sys.stdin
        sys.stdin = io.StringIO("")
        marked = "TAWJIH_ASSISTANT" not in os.environ
        if marked:                      # records note the assistant
            os.environ["TAWJIH_ASSISTANT"] = "built-in"
        code = 0
        try:
            with contextlib.redirect_stdout(buf), \
                    contextlib.redirect_stderr(buf):
                try:
                    r = rerun(argv)
                    code = r if isinstance(r, int) else 0
                except SystemExit as e:
                    code = e.code if isinstance(e.code, int) else (
                        0 if e.code is None else 1)
                    if isinstance(e.code, str):
                        buf.write(e.code + "\n")
        finally:
            sys.stdin = old_in
            if marked:
                os.environ.pop("TAWJIH_ASSISTANT", None)
        return code, buf.getvalue()
    return run


def _chat(a, runner):
    bot = Assistant(a.project, runner, backend=a.backend or None,
                    model=a.model or "")
    print("Tawjih assistant (%s, %s): files, books and human language. "
          "An empty line or 'exit' ends." % (bot.backend, bot.tier))
    print("مساعد توجيه: الملفات والكتب واللغة البشرية. سطر فارغ أو exit "
          "للخروج.")
    if a.message:
        print(bot.ask(" ".join(a.message), show=lambda s: print("  · " + s)))
        print("(%s)" % bot.file.relative_to(bot.root))
        return 0
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line or line in ("exit", "quit", "خروج"):
            break
        print(bot.ask(line, show=lambda s: print("  · " + s)))
    if bot.record["messages"]:
        print("(%s)" % bot.file.relative_to(bot.root))
    return 0


def _a0(a):
    exe = a0_command()
    if exe is None:
        die("Agent Zero Lite is not here: it runs on Linux and macOS with "
            "Python 3.12+ (pip install a0lite); on Windows, or without it, "
            "run tawjih assist (the built-in assistant)")
    root = Store(a.project).root
    install_a0_plugin(root)
    env = dict(os.environ, TAWJIH_ASSIST="1")
    import subprocess
    if a.message:                       # one message, piped in
        return subprocess.run(exe, cwd=str(root), env=env,
                              input=" ".join(a.message) + "\n",
                              text=True).returncode
    return subprocess.call(exe, cwd=str(root), env=env)


ACTIONS = ("chat", "tool", "rules", "install", "uninstall", "history")


def a0_commands(exe, root, env):
    """A0 Lite's command names, from its own help."""
    import subprocess
    r = subprocess.run(exe + ["help"], cwd=str(root), env=env,
                       capture_output=True, text=True, timeout=60)
    names = []
    for line in r.stdout.splitlines():
        m = re.match(r"\s+(/\S.*?)\s{2,}(.*)", line)
        if m and not m.group(2).startswith("Tawjih:"):  # A0 Lite's own
            names += [n.strip().lstrip("/") for n in m.group(1).split(",")]
    return r.stdout, names


def cmd_a0(a):
    """tawjih a0 [COMMAND ARGS]: A0 Lite's own commands, in the project,
    with Tawjih's plugin on. A name both have stays separate: tawjih init is
    Tawjih's, tawjih a0 init is A0 Lite's."""
    exe = a0_command()
    if exe is None:
        die("Agent Zero Lite is not here: it runs on Linux and macOS with "
            "Python 3.12+ (pip install a0lite)")
    root = Store(a.project).root
    install_a0_plugin(root)
    env = dict(os.environ, TAWJIH_ASSIST="1")
    import subprocess
    if a.words:
        return subprocess.call(exe + list(a.words), cwd=str(root), env=env)
    text, names = a0_commands(exe, root, env)
    print(text.rstrip())
    sub = _SUB[0]
    both = sorted(set(names) & set(sub.choices))
    if both:
        print("\nIn both, kept apart (not merged): %s" % ", ".join(both))
        print("  tawjih NAME is Tawjih's; tawjih a0 NAME is A0 Lite's; in "
              "A0 Lite, /NAME is its own and /t-NAME is Tawjih's.")
    return 0


def cmd_assist(a, rerun):
    words = list(a.words or [])
    a.action = words.pop(0) if words and words[0] in ACTIONS else "chat"
    a.message = words
    runner = captured(rerun)
    if a.action == "tool":
        # an outside assistant's model may be anywhere: counted as cloud
        code, out = run_tool(a.project, list(a.message or []), runner)
        print(out)
        sys.exit(code)
    if a.action == "rules":
        print(RULES % ", ".join(ALLOW))
        return 0
    if a.action == "install":
        print("wrote %s" % install_a0_plugin(Store(a.project).root))
        print("it acts only when tawjih assist --a0lite starts A0 Lite")
        return 0
    if a.action == "uninstall":
        d = uninstall_a0_plugin(Store(a.project).root)
        print("removed %s" % d if d else "the plugin was not installed")
        return 0
    if a.action == "history":
        d = Store(a.project).root / "history" / "assistant"
        for f in sorted(d.glob("assist-*.json")) if d.is_dir() else []:
            r = json.loads(f.read_text(encoding="utf-8"))
            calls = sum(len(m["calls"]) for m in r["messages"])
            print("%s  %s  %d messages, %d calls" % (
                f.name, r.get("provider", ""), len(r["messages"]), calls))
        return 0
    if a.a0lite:
        return _a0(a)
    return _chat(a, runner)


_SUB = [None]          # the CLI's subcommands, once it has built them


def add_assist_parser(sub, rerun):
    _SUB[0] = sub
    s = sub.add_parser(
        "assist", aliases=["مساعد"],
        help="the assistant that comes with Tawjih: files, books and human "
        "language only; what it writes is staged")
    s.add_argument("words", nargs="*", metavar="[ACTION] MESSAGE",
                   help="ACTION is chat (default), tool -- ARGS (one "
                   "checked call: what A0 Lite's plugin runs), rules, "
                   "install / uninstall (the A0 Lite plugin for this "
                   "project) or history; words after chat, or without an "
                   "action, are one message instead of a conversation")
    s.add_argument("--a0lite", action="store_true",
                   help="talk through Agent Zero Lite (Linux and macOS, "
                   "pip install a0lite) instead of the built-in assistant")
    s.add_argument("--backend", default=None, help="provider for the built-in "
                   "assistant (default: the project's)")
    s.add_argument("--model", default="")
    s.set_defaults(fn=lambda a: cmd_assist(a, rerun))
    s = sub.add_parser(
        "a0", aliases=["a0lite"],
        help="Agent Zero Lite's own commands in this project (Linux, macOS): "
        "a0 lists them; a0 goal ..., a0 model ...; names Tawjih also has "
        "stay apart")
    s.add_argument("words", nargs=argparse.REMAINDER, metavar="COMMAND ARGS")
    s.set_defaults(fn=cmd_a0)


__all__ += ["NOT_TYPED", "a0_commands", "cmd_a0", "tawjih_commands",
            "add_assist_parser", "captured", "cmd_assist",
            "uninstall_a0_plugin"]
