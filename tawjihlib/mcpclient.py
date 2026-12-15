"""tawjih mcpc: Tawjih as a client of MCP servers, for a person and for the
assistant (which reaches them only through Tawjih's name: its tool
`tawjih mcpc call ...`).

A person lists the servers in tawjih.mcp.json:

    {"servers": {"fetch": {"command": "uvx", "args": ["mcp-server-fetch"],
                           "tools": ["fetch"]}}}

or with `tawjih mcpc add NAME -- COMMAND ARGS`. Then `mcpc tools NAME` and
`mcpc call NAME TOOL key=value ...` talk to it over stdio (JSON-RPC, one
message a line), one process a call.

The same three rules as tawjih research:
- the policy must say allow_mcp: true (default false), set by a person;
- each call is recorded in history/research/ (server, tool, arguments, the
  addresses in the answer, who, when);
- arguments carrying text of a private file are refused before the server
  is started.
A server's "tools" list, when given, is all of its tools that may be called.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import json
import os
import queue
import re
import shutil
import subprocess
import threading

from .core import Store, __version__, die
from .providers import POLICY_FILE, load_policy
from .research import guard, record
from .hardware import _split_at_dashes

MCP_FILE = "tawjih.mcp.json"
PROTOCOL = "2025-06-18"
CALL_TIMEOUT = 120


def load_mcp_servers(root):
    f = root / MCP_FILE
    if not f.is_file():
        return {}
    try:
        data = json.loads(f.read_text(encoding="utf-8-sig"))
    except ValueError as e:
        die("%s is not readable JSON (%s)" % (MCP_FILE, e))
    servers = data.get("servers", data.get("mcpServers", {}))
    if not isinstance(servers, dict):
        die("%s: servers must be an object of NAME: {command, args}"
            % MCP_FILE)
    return servers


def require_mcp(root):
    if load_policy(root).get("allow_mcp") is not True:
        die("the project's policy (%s) does not allow MCP servers; a person "
            "allows them with: tawjih policy set --allow-mcp true --yes"
            % POLICY_FILE)


class Session:
    """One MCP server process, spoken to over stdio."""

    def __init__(self, cfg, root):
        cmd = cfg.get("command")
        if not cmd:
            die("the server has no command")
        argv = ([cmd] if isinstance(cmd, str) else list(cmd)) + \
            [str(x) for x in cfg.get("args", [])]
        exe = shutil.which(argv[0]) or argv[0]
        env = dict(os.environ)
        env.update({k: str(v) for k, v in (cfg.get("env") or {}).items()})
        try:
            self.p = subprocess.Popen(
                [exe] + argv[1:], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                cwd=str(root), env=env)
        except OSError as e:
            die("could not start %s (%s)" % (argv[0], e))
        self.q = queue.Queue()
        self.n = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            line = line.strip()
            if line:
                try:
                    self.q.put(json.loads(line.decode("utf-8")))
                except ValueError:
                    pass                # a line that is not a message
        self.q.put(None)

    def send(self, method, params=None, notify=False):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            self.n += 1
            msg["id"] = self.n
        self.p.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
        self.p.stdin.flush()
        if notify:
            return None
        while True:
            try:
                m = self.q.get(timeout=CALL_TIMEOUT)
            except queue.Empty:
                die("the server did not answer %s in %ds" % (method,
                                                             CALL_TIMEOUT))
            if m is None:
                die("the server ended before answering %s" % method)
            if m.get("id") == self.n and ("result" in m or "error" in m):
                if "error" in m:
                    die("the server: %s" % m["error"].get("message",
                                                          m["error"]))
                return m["result"]

    def __enter__(self):
        self.send("initialize", {
            "protocolVersion": PROTOCOL, "capabilities": {},
            "clientInfo": {"name": "tawjih", "version": __version__}})
        self.send("notifications/initialized", notify=True)
        return self

    def __exit__(self, *exc):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()


def _server(root, name):
    servers = load_mcp_servers(root)
    if name not in servers:
        die("no MCP server %s in %s (mcpc list)" % (name, MCP_FILE))
    return servers[name]


def _args(words, raw):
    if raw:
        try:
            v = json.loads(raw)
        except ValueError as e:
            die("--args is not JSON (%s)" % e)
        if not isinstance(v, dict):
            die("--args is a JSON object")
        return v
    out = {}
    for w in words:
        k, eq, v = w.partition("=")
        if not eq:
            die("arguments are key=value (or --args JSON): %s" % w)
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def _text(result):
    parts = []
    for c in result.get("content", []):
        if c.get("type") == "text":
            parts.append(c.get("text", ""))
        elif c.get("type") == "resource":
            r = c.get("resource", {})
            parts.append(r.get("text") or r.get("uri", ""))
        else:
            parts.append("[%s]" % c.get("type"))
    if result.get("structuredContent") and not parts:
        parts.append(json.dumps(result["structuredContent"],
                                ensure_ascii=False, indent=2))
    return "\n".join(parts)


def cmd_mcpc(a):
    st = Store(a.project)
    root = st.root
    if a.action == "list":
        servers = load_mcp_servers(root)
        if not servers:
            print("no MCP servers (%s); a person adds one with: tawjih mcpc "
                  "add NAME -- COMMAND ARGS" % MCP_FILE)
        allowed = load_policy(root).get("allow_mcp") is True
        for k, v in servers.items():
            cmd = v.get("command")
            cmd = cmd if isinstance(cmd, str) else " ".join(cmd or [])
            print("%-16s %s %s%s" % (k, cmd, " ".join(map(str, v.get(
                "args", []))), "   tools: " + ", ".join(v["tools"])
                if v.get("tools") else ""))
        print("policy allow_mcp: %s" % ("true" if allowed else "false"))
        return 0
    if a.action == "add":
        words = list(a.words) + list(a.target)
        if len(words) < 2:
            die("mcpc add NAME -- COMMAND ARGS")
        a.words = words
        f = root / MCP_FILE
        data = json.loads(f.read_text(encoding="utf-8-sig")) \
            if f.is_file() else {}
        data.setdefault("servers", {})[a.words[0]] = {
            "command": a.words[1], "args": a.words[2:],
            **({"tools": a.tool} if a.tool else {})}
        f.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print("added %s to %s" % (a.words[0], MCP_FILE))
        return 0
    if a.action == "rm":
        f = root / MCP_FILE
        data = json.loads(f.read_text(encoding="utf-8-sig")) \
            if f.is_file() else {}
        if not a.words or a.words[0] not in data.get("servers", {}):
            die("no such server")
        del data["servers"][a.words[0]]
        f.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print("removed %s" % a.words[0])
        return 0
    require_mcp(root)
    if not a.words:
        die("mcpc %s NAME" % a.action)
    name = a.words[0]
    cfg = _server(root, name)
    if a.action == "tools":
        with Session(cfg, root) as s:
            tools = s.send("tools/list", {}).get("tools", [])
        allow = cfg.get("tools")
        for t in tools:
            if allow and t["name"] not in allow:
                continue
            props = (t.get("inputSchema") or {}).get("properties", {})
            print("%s(%s)\n    %s" % (t["name"], ", ".join(props),
                                      (t.get("description") or "").strip()
                                      .split("\n")[0][:200]))
        return 0
    if a.action == "call":
        if len(a.words) < 2:
            die("mcpc call NAME TOOL key=value ...")
        tool = a.words[1]
        if cfg.get("tools") and tool not in cfg["tools"]:
            die("%s may call only: %s" % (name, ", ".join(cfg["tools"])))
        args = _args(a.words[2:], a.args)
        guard(st, json.dumps(args, ensure_ascii=False))
        with Session(cfg, root) as s:
            result = s.send("tools/call", {"name": tool, "arguments": args})
        text = _text(result)
        urls = sorted(set(re.findall(r"https?://[^\s)\]>\"']+", text)))[:50]
        rid = record(root, "mcp", "%s.%s %s" % (name, tool, json.dumps(
            args, ensure_ascii=False)), [{"url": u} for u in urls],
            status="error" if result.get("isError") else "ok")
        print(text[:a.max] + ("\n[... %d more characters]" % (
            len(text) - a.max) if len(text) > a.max else ""))
        print("\n(recorded as %s)" % rid)
        return 1 if result.get("isError") else 0
    return 2


def add_mcpc_parser(sub):
    s = sub.add_parser(
        "mcpc", aliases=["موصل"],
        help="Tawjih as a client of MCP servers (tawjih.mcp.json): list, "
        "tools, call; add and rm for a person; needs the policy's allow_mcp")
    s.add_argument("action", choices=["list", "tools", "call", "add", "rm"])
    s.add_argument("words", nargs="*", metavar="NAME [TOOL] [key=value]",
                   help="add: NAME -- COMMAND ARGS")
    s.add_argument("--args", help="call: the arguments as one JSON object")
    s.add_argument("--tool", action="append",
                   help="add: a tool that may be called (repeat; default "
                   "all)")
    s.add_argument("--max", type=int, default=12000,
                   help="call: characters shown")
    s.set_defaults(fn=cmd_mcpc)
    _split_at_dashes(s)


__all__ = ["MCP_FILE", "Session", "add_mcpc_parser", "cmd_mcpc",
           "load_mcp_servers", "require_mcp"]
