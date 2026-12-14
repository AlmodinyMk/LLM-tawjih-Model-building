"""tawjih route: choose the provider for a file, here or in the cloud.

A file's work is estimated (the tokens of what would be sent, and the tags
`complex` or `heavy`), then each provider in providers.json is kept or
rejected with its reason:

- a file tagged private (`private`, `local-only`, `no-cloud`) goes only to a
  provider on this computer;
- the project's policy (`allow_network` false or local) is obeyed;
- a provider whose circuit breaker is open is skipped.

Light work prefers a provider on this computer, heavy work one in the cloud.
The breakers are the same as `provider set --breaker` keeps, in
history/breakers.json, so `route trip` and `route reset` act on real runs.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import json
import time

from .core import Store, die
from .providers import (
    NETWORK_KINDS, _is_local, _save_breakers, breaker_settings, load_breakers,
    load_policy, load_providers, provider_url,
)

PRIVATE_TAGS = {"private", "local-only", "local_only", "no-cloud", "no_cloud",
                "strict_private"}
HEAVY_TAGS = {"complex", "heavy"}
HEAVY_TOKENS = 6000            # beyond this, work counts as heavy


def estimate_tokens(text):
    """About how many tokens a text is: four Latin characters a token, and
    about three of four Arabic or other non-Latin characters."""
    if not text:
        return 0
    wide = sum(1 for ch in text if ord(ch) > 127)
    return max(1, int(wide * 0.75 + (len(text) - wide) / 4.0))


class CircuitBreakerStore:
    """The providers' breakers in history/breakers.json: closed, open (no
    call until the cooldown ends) or half-open (the next call decides)."""

    def __init__(self, root, failure_threshold=3, cooldown_seconds=60):
        self.root = root
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(1.0, float(cooldown_seconds))

    @property
    def data(self):
        return {"providers": load_breakers(self.root)}

    def state(self, provider, now=None):
        st = load_breakers(self.root).get(provider) or {}
        if not st.get("open_until"):
            return "closed"
        now = time.time() if now is None else float(now)
        return "open" if now < float(st["open_until"]) else "half-open"

    def _write(self, provider, st):
        data = load_breakers(self.root)
        if st is None:
            data.pop(provider, None)
        else:
            data[provider] = st
        _save_breakers(self.root, data)

    def record_failure(self, provider, error=""):
        st = load_breakers(self.root).get(provider) or {}
        st["failures"] = int(st.get("failures", 0)) + 1
        st["last"] = time.strftime("%Y-%m-%d %H:%M:%S")
        st["last_error"] = str(error or "")[:300]
        if st["failures"] >= self.failure_threshold:
            st["opened_at"] = time.time()
            st["open_until"] = st["opened_at"] + self.cooldown_seconds
            st["opened"] = st["last"]
        self._write(provider, st)
        return st

    def record_success(self, provider):
        self._write(provider, None)

    def trip(self, provider, error="tripped by hand"):
        st = load_breakers(self.root).get(provider) or {}
        st.update(failures=max(int(st.get("failures", 0)),
                               self.failure_threshold),
                  last=time.strftime("%Y-%m-%d %H:%M:%S"), last_error=error,
                  opened_at=time.time())
        st["open_until"] = st["opened_at"] + self.cooldown_seconds
        st["opened"] = st["last"]
        self._write(provider, st)
        return st

    def reset(self, provider=None):
        data = load_breakers(self.root)
        gone = [provider] if provider else sorted(data)
        for n in gone:
            data.pop(n, None)
        _save_breakers(self.root, data)
        return gone


def node_text(node):
    """What a run would send of a file, and what describes it."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    return "\n".join(x for x in (getattr(node, "title", ""),
                                 getattr(node, "human", ""),
                                 getattr(node, "instructions", ""),
                                 getattr(node, "code", "")) if x)


def provider_tier(name, cfg):
    """'local' for a provider on this computer, else 'cloud'."""
    kind = cfg.get("kind", name)
    if kind not in NETWORK_KINDS:
        return "local"                    # dry, manual: nothing leaves
    url = cfg.get("base_url") or cfg.get("url") or provider_url(cfg)
    return "local" if _is_local(url) else "cloud"


def select_route(root, node=None, text="", prefer_local=None, breaker=None,
                 now=None):
    """{'selected': {...} or None, 'rejected': [{provider, reason}],
    'candidates': [...], 'workload': {...}} for a file or a text."""
    pol = load_policy(root)
    data = load_providers(root)
    provs = data["providers"] or {data["default"] or "dry":
                                  {"kind": data["default"] or "dry"}}
    tags = {str(t).lower() for t in getattr(node, "tags", []) or []}
    private = sorted(tags & PRIVATE_TAGS)
    tokens = estimate_tokens(text or node_text(node))
    heavy = bool(tags & HEAVY_TAGS) or tokens > HEAVY_TOKENS
    if prefer_local is None:
        prefer_local = not heavy
    cb = breaker or CircuitBreakerStore(root)
    names = sorted(provs, key=lambda n: n != data["default"])
    kept, rejected = [], []
    for n in names:
        cfg = provs[n]
        tier = provider_tier(n, cfg)
        why = ""
        if tier == "cloud" and private:
            why = "local-only/private file (tag %s)" % private[0]
        elif tier == "cloud" and pol["allow_network"] is not True:
            why = "the policy's allow_network=%s" % (
                "local" if pol["allow_network"] == "local" else "false")
        elif cb.state(n, now) == "open":
            why = "circuit open (%s)" % (
                (load_breakers(root).get(n) or {}).get("last_error") or
                "failures in a row")
        if why:
            rejected.append({"provider": n, "tier": tier, "reason": why})
            continue
        kept.append({"provider": n, "tier": tier,
                     "kind": cfg.get("kind", n), "model": cfg.get("model", ""),
                     "breaker": cb.state(n, now),
                     "breaker_set": bool(breaker_settings(cfg))})
    want = "local" if prefer_local else "cloud"
    kept.sort(key=lambda c: c["tier"] != want)       # stable: default first
    sel = dict(kept[0]) if kept else None
    if sel:
        sel["reason"] = "%s work (%d tokens%s): a %s provider is " \
            "preferred%s" % (
            "heavy" if heavy else "light", tokens,
            ", tagged " + ", ".join(sorted(tags & HEAVY_TAGS))
            if tags & HEAVY_TAGS else "", want,
            "" if sel["tier"] == want else ", and none is available")
    return {"selected": sel, "rejected": rejected, "candidates": kept,
            "workload": {"tokens": tokens, "heavy": heavy,
                         "private": bool(private),
                         "prefer": want}}


def _rows(root):
    data = load_providers(root)
    state = load_breakers(root)
    names = list(data["providers"]) + [n for n in state
                                       if n not in data["providers"]]
    cb = CircuitBreakerStore(root)
    out = []
    for n in names:
        cfg = data["providers"].get(n) or {}
        st = state.get(n) or {}
        out.append({"provider": n, "tier": provider_tier(n, cfg) if cfg
                    else "?", "state": cb.state(n),
                    "failures": st.get("failures", 0),
                    "open_until": st.get("open_until"),
                    "last_error": st.get("last_error", "")})
    return out


def cmd_route(a):
    st = Store(a.project)
    root = st.root
    if a.action == "status":
        rows = _rows(root)
        if a.json:
            print(json.dumps(rows, ensure_ascii=False))
            return 0
        for r in rows or [{"provider": "(no providers)", "tier": "",
                           "state": "", "failures": 0, "last_error": ""}]:
            print("%-18s %-6s %-9s %s%s" % (
                r["provider"], r["tier"], r["state"],
                "%d failures" % r["failures"] if r["failures"] else "",
                "  " + r["last_error"] if r["last_error"] else ""))
        return 0
    if a.action == "reset":
        gone = CircuitBreakerStore(root).reset(a.ref)
        print("closed: %s" % (", ".join(gone) if gone else "nothing"))
        return 0
    if a.action == "trip":
        if not a.ref:
            die("route trip needs a provider NAME")
        if a.ref not in load_providers(root)["providers"]:
            die("no provider %s in providers.json" % a.ref)
        CircuitBreakerStore(root, cooldown_seconds=a.cooldown).trip(a.ref)
        print("%s: breaker open for %d s" % (a.ref, a.cooldown))
        return 0
    if not a.ref:
        die("route explain needs a file REF")
    nid = st.resolve(a.ref)
    n = st.nodes[nid]
    dec = select_route(root, node=n, prefer_local=None if a.prefer is None
                       else a.prefer == "local")
    dec["file"] = {"id": nid, "number": st.number(nid), "title": n.title}
    if a.json and not a.apply:
        print(json.dumps(dec, ensure_ascii=False))
        return 0
    sel = dec["selected"]
    print("%s [%s] %s" % (st.number(nid), nid, n.title))
    print("  work:     %d tokens, %s" % (dec["workload"]["tokens"],
                                         "heavy" if dec["workload"]["heavy"]
                                         else "light"))
    for c in dec["candidates"]:
        print("  %s %-16s %-6s %s" % ("*" if sel and c["provider"] ==
                                      sel["provider"] else " ",
                                      c["provider"], c["tier"], c["model"]))
    for r in dec["rejected"]:
        print("  - %-16s %-6s %s" % (r["provider"], r["tier"], r["reason"]))
    if not sel:
        die("no provider is left for %s" % n.title)
    print("  chosen:   %s (%s)" % (sel["provider"], sel["reason"]))
    if not a.apply:
        print("explain only; --apply --yes writes it as the file's model")
        return 0
    if not a.yes:
        die("route --apply changes the file's model:; add --yes")
    if n.locked == "yes":
        die("%s is locked" % n.title)
    n.model = sel["provider"]
    st.save(n)
    print("Applied provider '%s' to %s (its model: names the provider, so "
          "runs use it)" % (sel["provider"], nid))
    return 0


def add_router_parser(sub):
    s = sub.add_parser("route", aliases=["موجه"], help="choose a "
                       "file's provider (here or cloud) by its work, its "
                       "privacy, the policy and the breakers; status, trip "
                       "and reset the breakers")
    s.add_argument("action", choices=["explain", "status", "trip", "reset"])
    s.add_argument("ref", nargs="?", help="explain: a file; trip, reset: a "
                   "provider (reset without one: all)")
    s.add_argument("--prefer", choices=["local", "cloud"],
                   help="explain: prefer this tier (by default: local for "
                   "light work, cloud for heavy)")
    s.add_argument("--cooldown", type=int, default=60,
                   help="trip: seconds the breaker stays open (60)")
    s.add_argument("--apply", action="store_true", help="explain: write the "
                   "chosen provider as the file's model:")
    s.add_argument("--yes", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_route)
    return s


__all__ = [
    "CircuitBreakerStore", "HEAVY_TAGS", "HEAVY_TOKENS", "PRIVATE_TAGS",
    "add_router_parser", "cmd_route", "estimate_tokens", "node_text",
    "provider_tier", "select_route",
]
