"""Hybrid router with workload estimation, privacy/policy gating, and
persistent circuit-breaker state machine.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import json
import time
from pathlib import Path

from .core import Die, die
from .providers import (
    _load_config,
    _to_root,
    load_policy,
    load_providers,
)

LOCAL_KINDS = {"dry", "manual", "ollama"}
CLOUD_KINDS = {"openai", "anthropic", "gemini"}


def estimate_tokens(text):
    """Estimate token count from text (handles Arabic, CJK, and ASCII)."""
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    return max(1, int(non_ascii * 0.75 + ascii_chars / 4.0))


def _provider_base_url(cfg):
    return str(cfg.get("base_url") or cfg.get("base") or "").strip()


def _is_local_provider(cfg):
    kind = str(cfg.get("kind") or "").strip().lower()
    if kind in LOCAL_KINDS:
        return True
    url = _provider_base_url(cfg).lower()
    if not url:
        return False
    return ("localhost" in url) or ("127.0.0.1" in url) or ("[::1]" in url)


class CircuitBreakerStore:
    """File-backed per-provider circuit breaker state store."""

    def __init__(self, root, failure_threshold=3, cooldown_seconds=60):
        self.root = Path(root)
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(1.0, float(cooldown_seconds))
        self.path = self.root / "history" / "circuit_breaker.json"
        self.data = self._load()

    def _load(self):
        if not self.path.is_file():
            return {"providers": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            # Corrupt or unreadable circuit-breaker state falls back to a clean map.
            return {"providers": {}}
        if not isinstance(data, dict):
            return {"providers": {}}
        providers = data.get("providers")
        if not isinstance(providers, dict):
            data["providers"] = {}
        return data

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "providers": self.data.get("providers", {}),
            "updated_at": time.time(),
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _entry(self, provider):
        providers = self.data.setdefault("providers", {})
        entry = providers.get(provider)
        if not isinstance(entry, dict):
            entry = {
                "state": "closed",
                "failures": 0,
                "opened_at": None,
                "half_open_in_flight": False,
                "last_error": "",
            }
            providers[provider] = entry
        return entry

    def record_failure(self, provider, error=""):
        entry = self._entry(provider)
        now = time.time()
        entry["failures"] = int(entry.get("failures", 0)) + 1
        entry["last_error"] = str(error or "")
        if entry["failures"] >= self.failure_threshold or entry.get("state") == "half_open":
            entry["state"] = "open"
            entry["opened_at"] = now
            entry["half_open_in_flight"] = False
        self.save()
        return dict(entry)

    def record_success(self, provider):
        entry = self._entry(provider)
        entry["state"] = "closed"
        entry["failures"] = 0
        entry["opened_at"] = None
        entry["half_open_in_flight"] = False
        entry["last_error"] = ""
        self.save()
        return dict(entry)

    def allow_call(self, provider, now=None):
        entry = self._entry(provider)
        state = entry.get("state", "closed")
        if state == "closed":
            return True
        current = time.time() if now is None else float(now)
        opened_at = entry.get("opened_at")
        if opened_at is None:
            entry["state"] = "closed"
            entry["failures"] = 0
            self.save()
            return True
        elapsed = current - float(opened_at)
        if elapsed < self.cooldown_seconds:
            return False
        if entry.get("state") == "open":
            entry["state"] = "half_open"
            entry["half_open_in_flight"] = True
            self.save()
            return True
        if entry.get("state") == "half_open":
            if not entry.get("half_open_in_flight"):
                entry["half_open_in_flight"] = True
                self.save()
                return True
            return False
        return True

    def status(self, provider=None):
        providers = self.data.get("providers", {})
        if provider is not None:
            return dict(self._entry(provider))
        return {k: dict(v) for k, v in providers.items() if isinstance(v, dict)}

    def reset(self, provider=None):
        if provider is None:
            self.data["providers"] = {}
        else:
            self.data.setdefault("providers", {}).pop(provider, None)
        self.save()


def _node_tags(node):
    if node is None:
        return set()
    if isinstance(node, dict):
        raw = node.get("tags") or []
    else:
        raw = getattr(node, "tags", None) or []
    if isinstance(raw, str):
        return {t.strip().lower() for t in raw.split(",") if t.strip()}
    return {str(t).strip().lower() for t in raw if str(t).strip()}


def _node_text(node):
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, dict):
        parts = []
        for key in ("title", "human", "instructions", "code", "reading", "text", "body"):
            val = node.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        return "\n".join(parts)
    parts = []
    for attr in ("title", "human", "instructions", "code", "reading", "text", "body"):
        val = getattr(node, attr, None)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return "\n".join(parts)


def select_route(
    root,
    node=None,
    text="",
    prefer_local=True,
    breaker=None,
    now=None,
):
    """Select a provider route respecting policy, privacy tags, and circuit breakers."""
    r = _to_root(root)
    policy = load_policy(r)
    allow_network = policy.get("allow_network", True)
    tags = _node_tags(node)
    strict_private = bool({"private", "strict_private", "local_only", "no_cloud"} & tags)

    combined_text = text if text else _node_text(node)
    tokens = estimate_tokens(combined_text)

    cfg = _load_config(r)
    providers_cfg = load_providers(r).get("providers") or {}
    if not providers_cfg:
        providers_cfg = {
            "dry": {"kind": "dry", "model": "dry"},
        }

    cb = breaker if breaker is not None else CircuitBreakerStore(r)
    local_candidates = []
    cloud_candidates = []

    default_name = cfg.get("default")
    ordered_names = []
    if isinstance(default_name, str) and default_name in providers_cfg:
        ordered_names.append(default_name)
    for name in providers_cfg:
        if name not in ordered_names:
            ordered_names.append(name)

    for name in ordered_names:
        pcfg = providers_cfg.get(name) or {}
        is_local = _is_local_provider(pcfg)
        if strict_private and not is_local:
            continue
        if allow_network is False and not is_local:
            continue
        if allow_network == "local" and not is_local:
            continue
        if not cb.allow_call(name, now=now):
            continue
        item = {
            "provider": name,
            "kind": pcfg.get("kind", "dry"),
            "model": pcfg.get("model", ""),
            "local": is_local,
            "estimated_tokens": tokens,
        }
        if is_local:
            local_candidates.append(item)
        else:
            cloud_candidates.append(item)

    if prefer_local:
        candidates = local_candidates + cloud_candidates
    else:
        candidates = cloud_candidates + local_candidates

    if not candidates:
        die("no available provider route after applying policy, privacy, and circuit-breaker rules")

    chosen = candidates[0]
    chosen["candidates"] = candidates
    chosen["strict_private"] = strict_private
    chosen["policy_allow_network"] = allow_network
    return chosen


def cmd_route(a):
    """Inspect or test hybrid routing and circuit breaker state."""
    root = getattr(a, "project", ".")
    action = getattr(a, "action", "select")
    cb = CircuitBreakerStore(root)

    if action == "breaker":
        sub = getattr(a, "subaction", None) or "status"
        target = getattr(a, "provider", None)
        if sub == "reset":
            cb.reset(target)
            print(json.dumps({"reset": target or "all"}, ensure_ascii=False))
            return 0
        if sub == "trip":
            if not target:
                die("provider name is required for breaker trip")
            for _ in range(cb.failure_threshold):
                st = cb.record_failure(target, error="manual trip")
            print(json.dumps({"provider": target, "state": st}, ensure_ascii=False))
            return 0
        print(json.dumps(cb.status(target), ensure_ascii=False, indent=2))
        return 0

    text = getattr(a, "text", "") or ""
    prefer_local = not getattr(a, "prefer_cloud", False)
    decision = select_route(
        root,
        text=text,
        prefer_local=prefer_local,
        breaker=cb,
    )
    if getattr(a, "json", False):
        print(json.dumps(decision, ensure_ascii=False, indent=2))
    else:
        print(
            "provider=%s kind=%s model=%s local=%s tokens=%d"
            % (
                decision["provider"],
                decision["kind"],
                decision["model"],
                decision["local"],
                decision["estimated_tokens"],
            )
        )
    return 0


def add_router_parser(sub):
    """Register the `route` subcommand on an argparse subparsers action."""
    p = sub.add_parser(
        "route",
        help="select a provider route or inspect/manage circuit breakers",
    )
    p.add_argument("-p", "--project", default=".", help="project folder")
    p.add_argument(
        "action",
        nargs="?",
        default="select",
        choices=["select", "breaker"],
        help="route action: select or breaker",
    )
    p.add_argument(
        "subaction",
        nargs="?",
        choices=["status", "reset", "trip"],
        help="breaker subaction: status, reset, or trip",
    )
    p.add_argument("provider", nargs="?", help="provider name for breaker")
    p.add_argument("--text", default="", help="sample text for token estimation")
    p.add_argument(
        "--prefer-cloud",
        action="store_true",
        help="prefer non-local providers when allowed",
    )
    p.add_argument("--json", action="store_true", help="output JSON")
    p.set_defaults(fn=cmd_route)


__all__ = [
    "CircuitBreakerStore",
    "add_router_parser",
    "cmd_route",
    "estimate_tokens",
    "select_route",
]
