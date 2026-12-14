"""Hybrid local/cloud model router with workload estimation, privacy/policy
enforcement, and persistent circuit-breaker state machine.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import json
import re
import time
from pathlib import Path

from .core import Store, die
from .providers import (
    NETWORK_KINDS,
    _is_local,
    load_policy,
    load_providers,
)


def estimate_tokens(text):
    """Estimate token count for Latin and Arabic/multilingual text."""
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    return max(1, int(ascii_chars / 4.0 + non_ascii / 2.2))


def _provider_endpoint(cfg):
    return cfg.get("url") or cfg.get("base_url") or ""


def is_local_provider(cfg):
    kind = cfg.get("kind", "")
    if kind not in NETWORK_KINDS:
        return True
    url = _provider_endpoint(cfg)
    if not url:
        return kind == "ollama"
    return _is_local(url)


class CircuitBreakerStore:
    """Persistent closed -> open -> half-open circuit breaker state store."""

    def __init__(self, root, failure_threshold=3, cooldown_seconds=60):
        self.root = Path(root)
        self.failure_threshold = int(failure_threshold)
        self.cooldown_seconds = float(cooldown_seconds)
        self.path = self.root / "history" / "circuit_breakers.json"
        self.data = self._load()

    def _load(self):
        if self.path.is_file():
            try:
                d = json.loads(self.path.read_text(encoding="utf-8-sig"))
                if isinstance(d, dict):
                    d.setdefault("providers", {})
                    return d
          except (OSError, ValueError):
            # Corrupt or unreadable circuit-breaker state falls back to a clean map.
            return {"providers": {}}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def state(self, provider, now=None):
        now = float(now) if now is not None else time.time()
        entry = self.data["providers"].get(provider)
        if not entry:
            return "closed"
        if entry.get("forced_open"):
            return "open"
        opened_at = entry.get("opened_at")
        if opened_at is None:
            return "closed"
        if now - float(opened_at) >= self.cooldown_seconds:
            return "half-open"
        return "open"

    def record_failure(self, provider, reason="", now=None):
        now = float(now) if now is not None else time.time()
        entry = self.data["providers"].setdefault(provider, {"failures": 0})
        entry["failures"] = int(entry.get("failures", 0)) + 1
        entry["last_error"] = str(reason)[:240]
        entry["last_failure_at"] = now
        if entry["failures"] >= self.failure_threshold:
            entry["opened_at"] = now
        self.save()
        return self.state(provider, now=now)

    def record_success(self, provider):
        if provider in self.data["providers"]:
            self.data["providers"].pop(provider, None)
            self.save()

    def trip(self, provider, now=None):
        now = float(now) if now is not None else time.time()
        self.data["providers"][provider] = {
            "failures": self.failure_threshold,
            "opened_at": now,
            "forced_open": True,
            "last_error": "manually tripped",
        }
        self.save()

    def reset(self, provider=None):
        if provider:
            self.data["providers"].pop(provider, None)
        else:
            self.data["providers"] = {}
        self.save()


def select_route(root, node=None, prompt="", prefer_local=True):
    """Select an eligible provider with explanation of accepted and rejected candidates."""
    pdata = load_providers(root)
    provs = pdata.get("providers", {})
    pol = load_policy(root)
    allow_net = pol.get("allow_network", True)
    cb = CircuitBreakerStore(root)

    tags = {t.lower() for t in (getattr(node, "tags", None) or [])}
    node_blob = "\n".join([
        getattr(node, "title", "") or "",
        getattr(node, "human", "") or "",
        getattr(node, "instructions", "") or "",
        getattr(node, "code", "") or "",
        prompt or "",
    ])
    tokens = estimate_tokens(node_blob)
    is_private = bool(tags & {"private", "secret", "confidential", "local-only"})
    is_complex = "complex" in tags or tokens > 2500 or bool(
        re.search(r"\b(architect|prove|derive|multi-step|optimize)\b", node_blob, re.I)
    )

    ordered_names = []
    default_name = pdata.get("default", "")
    if default_name and default_name in provs:
        ordered_names.append(default_name)
        for fb in pdata.get("fallback", {}).get(default_name, []):
            if fb in provs and fb not in ordered_names:
                ordered_names.append(fb)
    for n in provs:
        if n not in ordered_names:
            ordered_names.append(n)

    eligible = []
    rejected = []
    for name in ordered_names:
        cfg = provs[name]
        local = is_local_provider(cfg)
        st_cb = cb.state(name)
        if st_cb == "open":
            rejected.append({"provider": name, "reason": "circuit-breaker open"})
            continue
        if not local:
            if is_private:
                rejected.append({"provider": name, "reason": "blocked: local-only/private workload"})
                continue
            if allow_net is False:
                rejected.append({"provider": name, "reason": "blocked by policy allow_network=false"})
                continue
            if allow_net == "local":
                rejected.append({"provider": name, "reason": "blocked by policy allow_network=local"})
                continue
        eligible.append((name, cfg, "local" if local else "cloud"))

    if not eligible:
        die("no eligible providers available after policy and circuit-breaker filtering")

    if prefer_local:
        locals_first = [e for e in eligible if e[2] == "local"]
        pick = locals_first[0] if locals_first else eligible[0]
    elif is_complex:
        clouds_first = [e for e in eligible if e[2] == "cloud"]
        pick = clouds_first[0] if clouds_first else eligible[0]
    else:
        pick = eligible[0]

    return {
        "selected": {
            "provider": pick[0],
            "tier": pick[2],
            "model": pick[1].get("model", ""),
        },
        "workload": {
            "estimated_tokens": tokens,
            "private": is_private,
            "complex": is_complex,
        },
        "rejected": rejected,
    }


def cmd_route(a):
    root = a.project
    cb = CircuitBreakerStore(root)

    if a.route_cmd == "status":
        provs = load_providers(root).get("providers", {})
        rows = [
            {
                "provider": name,
                "tier": "local" if is_local_provider(cfg) else "cloud",
                "breaker": cb.state(name),
            }
            for name, cfg in provs.items()
        ]
        if a.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
        else:
            for r in rows:
                print("%-18s tier=%-6s breaker=%s" % (r["provider"], r["tier"], r["breaker"]))
        return 0

    if a.route_cmd == "trip":
        cb.trip(a.provider)
        print("Tripped circuit breaker for '%s'" % a.provider)
        return 0

    if a.route_cmd == "reset":
        cb.reset(a.provider)
        print("Reset circuit breaker%s" % (" for '%s'" % a.provider if a.provider else "s"))
        return 0

    if a.route_cmd == "explain":
        st = Store(root)
        nid = st.resolve(a.ref)
        node = st.nodes[nid]
        dec = select_route(root, node=node, prefer_local=not a.prefer_cloud)
        if a.apply:
            if not a.yes:
                die("route explain --apply modifies the node header; add --yes")
            chosen = dec["selected"]["provider"]
            node.model = chosen
            st.save_node(node)
            print("Applied provider '%s' to %s" % (chosen, nid))
            return 0
        if a.json:
            print(json.dumps(dec, ensure_ascii=False, indent=2))
        else:
            print("Selected: %s (%s) | tokens=%d" % (
                dec["selected"]["provider"], dec["selected"]["tier"],
                dec["workload"]["estimated_tokens"],
            ))
        return 0

    die("unknown route subcommand")


def add_router_parser(sub):
    s = sub.add_parser("route", help="hybrid local/cloud model router and circuit breakers")
    rsub = s.add_subparsers(dest="route_cmd", required=True)

    p_exp = rsub.add_parser("explain", help="explain or apply provider routing for a node")
    p_exp.add_argument("ref", help="node reference")
    p_exp.add_argument("--prefer-cloud", action="store_true")
    p_exp.add_argument("--apply", action="store_true")
    p_exp.add_argument("--yes", action="store_true")
    p_exp.add_argument("--json", action="store_true")

    p_st = rsub.add_parser("status", help="show provider tiers and circuit-breaker states")
    p_st.add_argument("--json", action="store_true")

    p_tr = rsub.add_parser("trip", help="force open a provider's circuit breaker")
    p_tr.add_argument("provider", help="provider name")

    p_rs = rsub.add_parser("reset", help="reset one or all circuit breakers")
    p_rs.add_argument("provider", nargs="?", default=None)

    s.set_defaults(fn=cmd_route)


__all__ = [
    "CircuitBreakerStore",
    "add_router_parser",
    "cmd_route",
    "estimate_tokens",
    "is_local_provider",
    "select_route",
]
