"""Hybrid local/cloud model router with token estimation and circuit breaker.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import json
import math
import time
from pathlib import Path

from .core import Store, die
from .providers import POLICY_FILE, load_policy, load_providers


def estimate_tokens(text):
    """Fast, deterministic token count estimator (works for Arabic and Latin text)."""
    if not text:
        return 0
    s = str(text)
    # Arabic/non-ASCII scripts average ~2.2 chars/token; ASCII averages ~4 chars/token
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    ascii_chars = len(s) - non_ascii
    est = (ascii_chars / 4.0) + (non_ascii / 2.2)
    return max(1, int(math.ceil(est)))


class CircuitBreakerStore:
    """Persistent per-provider circuit breaker state stored in router-breakers.json."""

    def __init__(self, root, threshold=3, cooldown=60.0):
        self.root = Path(root)
        self.path = self.root / "router-breakers.json"
        self.threshold = max(1, int(threshold))
        self.cooldown = float(cooldown)

    def _load(self):
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"))
            return data if isinstance(data, dict) else {}
        except ValueError:
            return {}

    def _save(self, data):
        self.root.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def is_open(self, provider, now=None):
        now = time.time() if now is None else float(now)
        rec = self._load().get(provider)
        if not rec:
            return False
        opened_at = rec.get("opened_at")
        if opened_at is None:
            return False
        if (now - float(opened_at)) >= self.cooldown:
            return False
        return True

    def record_failure(self, provider, now=None):
        now = time.time() if now is None else float(now)
        data = self._load()
        rec = data.get(provider) or {"failures": 0, "opened_at": None}
        rec["failures"] = int(rec.get("failures", 0)) + 1
        rec["last_failure"] = now
        if rec["failures"] >= self.threshold and rec.get("opened_at") is None:
            rec["opened_at"] = now
        data[provider] = rec
        self._save(data)
        return dict(rec)

    def record_success(self, provider):
        data = self._load()
        if provider in data:
            del data[provider]
            self._save(data)

    def reset(self, provider=None):
        if provider is None:
            if self.path.is_file():
                self.path.unlink()
            return
        data = self._load()
        if provider in data:
            del data[provider]
            self._save(data)

    def status(self, now=None):
        now = time.time() if now is None else float(now)
        data = self._load()
        out = {}
        for name, rec in sorted(data.items()):
            open_now = self.is_open(name, now=now)
            out[name] = {
                "state": "open" if open_now else "half-open",
                "failures": int(rec.get("failures", 0)),
                "opened_at": rec.get("opened_at"),
            }
        return out


LOCAL_KINDS = {"dry", "manual", "ollama"}


def select_route(
    root,
    prompt,
    prefer="auto",
    token_threshold=2000,
    breakers=None,
):
    """Choose the best available provider respecting network policy and breakers."""
    root = Path(root)
    pol = load_policy(root)
    net_policy = pol.get("allow_network", True)
    pdata = load_providers(root)
    provs = pdata.get("providers") or {}
    default_name = pdata.get("default") or "dry"
    cb = breakers or CircuitBreakerStore(root)

    tokens = estimate_tokens(prompt)
    candidates = []
    if default_name:
        candidates.append(default_name)
    for name in sorted(provs):
        if name not in candidates:
            candidates.append(name)
    if "dry" not in candidates:
        candidates.append("dry")

    def _kind_of(name):
        if name in provs:
            return provs[name].get("kind", name)
        return name

    def _allowed(name):
        kind = _kind_of(name)
        is_local = kind in LOCAL_KINDS
        if net_policy is False and not is_local:
            return False
        if net_policy == "local" and not is_local:
            return False
        if cb.is_open(name):
            return False
        return True

    viable = [c for c in candidates if _allowed(c)]
    if not viable:
        viable = ["dry"]

    local_viable = [c for c in viable if _kind_of(c) in LOCAL_KINDS]
    cloud_viable = [c for c in viable if _kind_of(c) not in LOCAL_KINDS]

    chosen = viable[0]
    reason = "default_available"

    if prefer == "local":
        if local_viable:
            chosen = local_viable[0]
            reason = "prefer_local"
        else:
            chosen = viable[0]
            reason = "fallback_no_local"
    elif prefer == "cloud":
        if cloud_viable:
            chosen = cloud_viable[0]
            reason = "prefer_cloud"
        else:
            chosen = viable[0]
            reason = "policy_blocked_cloud" if net_policy in (False, "local") else "fallback_no_cloud"
    else:
        if tokens > int(token_threshold) and cloud_viable:
            chosen = cloud_viable[0]
            reason = "large_prompt_cloud"
        elif local_viable:
            chosen = local_viable[0]
            reason = "local_first"
        else:
            chosen = viable[0]
            reason = "first_viable"

    return {
        "provider": chosen,
        "kind": _kind_of(chosen),
        "tokens": tokens,
        "reason": reason,
        "network_policy": net_policy,
    }


def cmd_router(a):
    """Test hybrid routing decisions or inspect/reset router circuit breakers."""
    st = Store(a.project)
    act = getattr(a, "action", "route") or "route"
    cb = CircuitBreakerStore(st.root)

    if act == "breakers":
        if getattr(a, "reset", False):
            cb.reset(getattr(a, "provider", None))
            print("router circuit breakers cleared")
            return 0
        stat = cb.status()
        if getattr(a, "json", False):
            print(json.dumps(stat, indent=2))
        elif not stat:
            print("no open router circuit breakers")
        else:
            for k, v in stat.items():
                print("%-16s %-10s failures=%d" % (k, v["state"], v["failures"]))
        return 0

    prompt = " ".join(getattr(a, "prompt", []) or []).strip()
    if getattr(a, "prompt_file", None):
        prompt = Path(a.prompt_file).read_text(encoding="utf-8-sig")
    if not prompt:
        die("give prompt text or --prompt-file")

    decision = select_route(
        st.root,
        prompt,
        prefer=getattr(a, "prefer", "auto"),
        token_threshold=getattr(a, "threshold", 2000),
        breakers=cb,
    )
    if getattr(a, "json", False):
        print(json.dumps(decision, ensure_ascii=False, indent=2))
    else:
        print(
            "provider: %s (kind=%s, tokens=%d, reason=%s)"
            % (
                decision["provider"],
                decision["kind"],
                decision["tokens"],
                decision["reason"],
            )
        )
    return 0


def add_router_parsers(sub):
    s = sub.add_parser(
        "router",
        help="hybrid local/cloud model routing and circuit breaker inspection",
    )
    s.add_argument(
        "action",
        nargs="?",
        default="route",
        choices=["route", "breakers"],
        help="evaluate a route (default) or inspect/reset circuit breakers",
    )
    s.add_argument("prompt", nargs="*", help="prompt text to evaluate")
    s.add_argument("--prompt-file", help="read prompt from file")
    s.add_argument(
        "--prefer",
        choices=["auto", "local", "cloud"],
        default="auto",
        help="routing preference",
    )
    s.add_argument(
        "--threshold",
        type=int,
        default=2000,
        help="token threshold for routing large prompts to cloud (default 2000)",
    )
    s.add_argument("--provider", help="provider name for breakers --reset")
    s.add_argument("--reset", action="store_true", help="reset circuit breakers")
    s.add_argument("--json", action="store_true", help="output as JSON")
    s.set_defaults(fn=cmd_router)


__all__ = [
    "CircuitBreakerStore",
    "add_router_parsers",
    "cmd_router",
    "estimate_tokens",
    "select_route",
]
