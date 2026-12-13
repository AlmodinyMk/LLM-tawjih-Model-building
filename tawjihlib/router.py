"""Hybrid intelligent model router with workload scoring, policy enforcement,
and persistent circuit breakers for Tawjih projects.

Standard-library Python 3.11+ only. Evaluates context size, complexity,
privacy/network policy (`allow_network`), node model pins, and circuit-breaker
health across local inference engines (Ollama, vLLM, SGLang, LMDeploy,
llama.cpp) and cloud providers configured in `providers.json`.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""
import json
import math
import re
import time
from pathlib import Path
from urllib.parse import urlparse

from .core import (
    NAME_RE,
    Store,
    __version__,
    die,
    who,
)
from .providers import (
    load_policy,
    load_providers,
)

LOCAL_KINDS = frozenset({
    "ollama", "vllm", "sglang", "lmdeploy", "trtllm", "llamacpp", "local", "openai-local",
})
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})

DEFAULT_CAPABILITIES = {
    "ollama": {"context": 32768, "tier": "local", "cost_weight": 0.05, "capability": 0.68},
    "llamacpp": {"context": 32768, "tier": "local", "cost_weight": 0.05, "capability": 0.65},
    "vllm": {"context": 65536, "tier": "local", "cost_weight": 0.08, "capability": 0.78},
    "sglang": {"context": 65536, "tier": "local", "cost_weight": 0.08, "capability": 0.78},
    "lmdeploy": {"context": 65536, "tier": "local", "cost_weight": 0.08, "capability": 0.76},
    "trtllm": {"context": 65536, "tier": "local", "cost_weight": 0.08, "capability": 0.80},
    "openai": {"context": 128000, "tier": "cloud", "cost_weight": 0.75, "capability": 0.92},
    "anthropic": {"context": 200000, "tier": "cloud", "cost_weight": 0.80, "capability": 0.94},
    "gemini": {"context": 1000000, "tier": "cloud", "cost_weight": 0.60, "capability": 0.93},
    "openrouter": {"context": 128000, "tier": "cloud", "cost_weight": 0.70, "capability": 0.90},
}


# ------------------------------------------------------------------ helpers
def _check_name(name, label="name"):
    if not isinstance(name, str) or not re.fullmatch(NAME_RE, name):
        die("%s may contain only letters, digits, '_' and '-'" % label)
    return name


def _router_dir(root):
    return Path(root) / "router"


def _circuits_file(root):
    return _router_dir(root) / "circuits.json"


def is_local_provider(pinfo):
    """Return True if a provider entry runs locally / loopback."""
    kind = str(pinfo.get("kind") or "").strip().lower()
    if kind in LOCAL_KINDS:
        return True
    url = str(pinfo.get("url") or "").strip()
    if url:
        host = (urlparse(url).hostname or "").lower()
        if host in LOCAL_HOSTS or host.endswith(".local"):
            return True
    return False


# --------------------------------------------------------- circuit breakers
class CircuitBreakerStore:
    """Persistent per-provider circuit breaker state (closed / open / half-open)."""

    def __init__(self, root, failure_threshold=3, cooldown_seconds=120):
        self.root = Path(root)
        self.path = _circuits_file(self.root)
        self.failure_threshold = int(failure_threshold)
        self.cooldown_seconds = int(cooldown_seconds)
        self.data = self._load()

    def _load(self):
        if self.path.is_file():
            try:
                d = json.loads(self.path.read_text(encoding="utf-8-sig"))
                if isinstance(d, dict):
                    d.setdefault("providers", {})
                    return d
            except ValueError:
                pass
        return {"schema": "tawjih.router.circuits.v1", "providers": {}}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def state(self, name, now=None):
        now = time.time() if now is None else float(now)
        rec = self.data["providers"].get(name) or {}
        st = rec.get("state", "closed")
        opened_at = float(rec.get("opened_at") or 0.0)
        if st == "open" and (now - opened_at) >= self.cooldown_seconds:
            return "half-open"
        return st

    def record_success(self, name):
        self.data["providers"][name] = {
            "state": "closed",
            "failures": 0,
            "opened_at": 0.0,
            "last_ok": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.save()

    def record_failure(self, name, reason=""):
        rec = self.data["providers"].setdefault(name, {"state": "closed", "failures": 0})
        rec["failures"] = int(rec.get("failures", 0)) + 1
        rec["last_error"] = str(reason)[:200]
        rec["last_fail"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if rec["failures"] >= self.failure_threshold:
            rec["state"] = "open"
            rec["opened_at"] = time.time()
        self.save()

    def trip(self, name, reason="manual trip"):
        self.data["providers"][name] = {
            "state": "open",
            "failures": self.failure_threshold,
            "opened_at": time.time(),
            "last_error": reason,
        }
        self.save()

    def reset(self, name=None):
        if name:
            self.data["providers"].pop(name, None)
        else:
            self.data["providers"] = {}
        self.save()


# ------------------------------------------------------- workload estimation
def estimate_tokens(text):
    """Fast deterministic token count estimator (handles Latin + Arabic scripts)."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 3.6)))


def analyze_node_workload(node):
    """Inspect a Tawjih node's sides, tags, and explicit model pin."""
    combined = "\n".join([
        node.title or "",
        node.human or "",
        node.instructions or "",
        node.code or "",
        node.reading or "",
    ])
    tokens = estimate_tokens(combined)
    tags = {t.lower() for t in (node.tags or [])}

    score = 0.25
    if node.code and node.code.strip():
        score += 0.20
    if len(node.code or "") > 2500:
        score += 0.15
    if tokens > 8000:
        score += 0.15
    if any(t in tags for t in ("complex", "reasoning", "architecture", "proof", "synthesis")):
        score += 0.25
    if any(t in tags for t in ("simple", "draft", "fast", "format")):
        score -= 0.15
    score = round(min(1.0, max(0.05, score)), 3)

    local_only = bool(tags & {"local", "local-only", "private", "offline", "sensitive"})
    return {
        "estimated_tokens": tokens,
        "complexity": score,
        "local_only": local_only,
        "pinned_model": (node.model or "").strip(),
        "tags": sorted(tags),
    }


# ---------------------------------------------------------- routing decision
def select_route(root, node=None, workload=None, prefer_local=True, now=None):
    """Score all configured providers and select the best available route."""
    root = Path(root)
    pol = load_policy(root)
    cfg = load_providers(root)
    provs = cfg.get("providers") or {}
    default_name = cfg.get("default") or ""
    cb = CircuitBreakerStore(root)

    if workload is None:
        if node is not None:
            workload = analyze_node_workload(node)
        else:
            workload = {
                "estimated_tokens": 512,
                "complexity": 0.4,
                "local_only": False,
                "pinned_model": "",
                "tags": [],
            }

    net_pol = pol.get("allow_network", True)
    pinned = workload.get("pinned_model", "")
    req_tokens = int(workload.get("estimated_tokens", 512))
    complexity = float(workload.get("complexity", 0.4))
    local_only = bool(workload.get("local_only", False))

    candidates = []
    rejected = []

    for pname, pinfo in provs.items():
        local = is_local_provider(pinfo)
        cstate = cb.state(pname, now=now)

        # 1. Hard policy & privacy gates
        if net_pol is False and not local:
            rejected.append({"provider": pname, "reason": "blocked by policy allow_network=false"})
            continue
        if str(net_pol).lower() == "local" and not local:
            rejected.append({"provider": pname, "reason": "blocked by policy allow_network=local"})
            continue
        if local_only and not local:
            rejected.append({"provider": pname, "reason": "node tagged local-only/private"})
            continue
        if cstate == "open":
            rejected.append({"provider": pname, "reason": "circuit breaker is OPEN"})
            continue

        kind = str(pinfo.get("kind") or "openai").lower()
        defaults = DEFAULT_CAPABILITIES.get(
            kind,
            {
                "context": 32768 if local else 128000,
                "tier": "local" if local else "cloud",
                "cost_weight": 0.1 if local else 0.7,
                "capability": 0.72 if local else 0.88,
            },
        )
        ctx_limit = int(pinfo.get("context_window") or defaults["context"])
        if req_tokens > ctx_limit:
            rejected.append({
                "provider": pname,
                "reason": "context %d exceeds window %d" % (req_tokens, ctx_limit),
            })
            continue

        # 2. Multi-factor score
        cap = float(pinfo.get("capability") or defaults["capability"])
        cost = float(pinfo.get("cost_weight") or defaults["cost_weight"])
        model_name = str(pinfo.get("model") or "")

        cap_fit = 1.0 - abs(cap - max(0.55, complexity))
        score = 50.0 * cap_fit

        if local and (prefer_local or complexity < 0.75):
            score += 22.0 * (1.0 - cost)
        elif not local and complexity >= 0.75:
            score += 18.0 * cap

        if cstate == "half-open":
            score -= 15.0

        if pname == default_name:
            score += 5.0

        if pinned and (pinned == pname or pinned in model_name):
            score += 40.0

        candidates.append({
            "provider": pname,
            "kind": kind,
            "model": model_name,
            "tier": "local" if local else "cloud",
            "circuit": cstate,
            "context_window": ctx_limit,
            "score": round(score, 2),
        })

    candidates.sort(key=lambda x: (-x["score"], x["provider"]))
    chosen = candidates[0] if candidates else None
    fallbacks = [c["provider"] for c in candidates[1:4]]

    return {
        "schema": "tawjih.route.decision.v1",
        "tawjih_version": __version__,
        "decided_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "by": who(),
        "workload": workload,
        "selected": chosen,
        "fallbacks": fallbacks,
        "candidates": candidates,
        "rejected": rejected,
    }


# ------------------------------------------------------------ CLI subcommands
def cmd_route_explain(a):
    root = Path(a.project)
    st = Store(root)
    nid = st.resolve(a.ref)
    node = st.nodes[nid]

    decision = select_route(
        root,
        node=node,
        prefer_local=not bool(getattr(a, "prefer_cloud", False)),
    )
    decision["node_id"] = nid
    decision["number"] = st.number(nid)
    decision["title"] = node.title

    if getattr(a, "json", False):
        print(json.dumps(decision, ensure_ascii=False, indent=2))
        return 0 if decision["selected"] else 1

    sel = decision["selected"]
    wl = decision["workload"]
    print("Model Route for %s [%s] (%s):" % (st.number(nid), nid, node.title))
    print("  Workload:  ~%d tokens, complexity=%.2f, local_only=%s" % (
        wl["estimated_tokens"], wl["complexity"], wl["local_only"]))
    if sel:
        print("  Selected:  %s (%s / %s) [tier=%s, score=%.2f, circuit=%s]" % (
            sel["provider"], sel["kind"], sel["model"] or "default",
            sel["tier"], sel["score"], sel["circuit"]))
        if decision["fallbacks"]:
            print("  Fallbacks: %s" % ", ".join(decision["fallbacks"]))
    else:
        print("  Selected:  NONE (no configured provider satisfied policy/context constraints)")
    for r in decision["rejected"]:
        print("  Rejected:  %s — %s" % (r["provider"], r["reason"]))

    if getattr(a, "apply", False):
        if not sel:
            die("cannot apply route: no provider was selected")
        if not getattr(a, "yes", False):
            die("route explain --apply modifies node model/tags; add --yes")
        node.model = sel["provider"]
        tier_tag = "route:%s" % sel["tier"]
        node.tags = [t for t in node.tags if not t.startswith("route:")] + [tier_tag]
        st.save(node)
        print("Applied provider '%s' (%s) to %s" % (sel["provider"], tier_tag, nid))
    return 0 if sel else 1


def cmd_route_status(a):
    root = Path(a.project)
    cfg = load_providers(root)
    provs = cfg.get("providers") or {}
    cb = CircuitBreakerStore(root)
    if not provs:
        print("No providers configured in providers.json.")
        return 0
    rows = []
    for pname, pinfo in sorted(provs.items()):
        rec = cb.data["providers"].get(pname) or {}
        rows.append({
            "provider": pname,
            "kind": pinfo.get("kind", ""),
            "model": pinfo.get("model", ""),
            "tier": "local" if is_local_provider(pinfo) else "cloud",
            "circuit": cb.state(pname),
            "failures": rec.get("failures", 0),
            "default": pname == cfg.get("default"),
        })
    if getattr(a, "json", False):
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    for r in rows:
        mark = "*" if r["default"] else " "
        print("%s %-16s %-10s %-6s circuit=%-9s failures=%d model=%s" % (
            mark, r["provider"], r["kind"], r["tier"],
            r["circuit"], r["failures"], r["model"] or "-",
        ))
    return 0


def cmd_route_trip(a):
    pname = _check_name(a.provider, "provider")
    cb = CircuitBreakerStore(a.project)
    cb.trip(pname, reason=getattr(a, "reason", None) or "manual trip")
    print("Circuit breaker OPENED for provider '%s'" % pname)
    return 0


def cmd_route_reset(a):
    cb = CircuitBreakerStore(a.project)
    pname = getattr(a, "provider", None)
    if pname:
        _check_name(pname, "provider")
        cb.reset(pname)
        print("Circuit breaker reset for provider '%s'" % pname)
    else:
        cb.reset()
        print("All circuit breakers reset")
    return 0


def add_router_parsers(sub):
    """Register `tawjih route ...` subcommands onto the main CLI parser."""
    p = sub.add_parser("route", help="Hybrid local/cloud model routing and circuit breakers")
    rt_sub = p.add_subparsers(dest="route_cmd", required=True)

    se = rt_sub.add_parser("explain", help="Score providers and explain routing for a file")
    se.add_argument("ref", help="File ID, number (e.g. 1.1.1), or alias")
    se.add_argument("--prefer-cloud", action="store_true", help="Do not bias toward local models")
    se.add_argument("--apply", action="store_true", help="Write chosen provider onto the file")
    se.add_argument("--yes", action="store_true", help="Confirm modifying the file")
    se.add_argument("--json", action="store_true", help="Output routing decision as JSON")
    se.set_defaults(fn=cmd_route_explain)

    ss = rt_sub.add_parser("status", help="Show provider tiers and circuit-breaker states")
    ss.add_argument("--json", action="store_true", help="Output status as JSON")
    ss.set_defaults(fn=cmd_route_status)

    st = rt_sub.add_parser("trip", help="Manually open a provider's circuit breaker")
    st.add_argument("provider", help="Provider name in providers.json")
    st.add_argument("--reason", help="Optional trip reason")
    st.set_defaults(fn=cmd_route_trip)

    sr = rt_sub.add_parser("reset", help="Reset one or all circuit breakers")
    sr.add_argument("provider", nargs="?", help="Optional provider name (default: all)")
    sr.set_defaults(fn=cmd_route_reset)


__all__ = [
    "CircuitBreakerStore",
    "DEFAULT_CAPABILITIES",
    "LOCAL_HOSTS",
    "LOCAL_KINDS",
    "add_router_parsers",
    "analyze_node_workload",
    "cmd_route_explain",
    "cmd_route_reset",
    "cmd_route_status",
    "cmd_route_trip",
    "estimate_tokens",
    "is_local_provider",
    "select_route",
]
