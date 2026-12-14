"""tawjih optimize: try other wordings of one file's instructions on cases
with known answers, and stage the one that does better for a person.

    tawjih optimize run REF --cases FILE.jsonl [--execute]
    tawjih optimize list | show RUN | approve RUN [--candidate ID] | reject RUN

The cases are those of `eval` (one JSON object a line: input, expect and
match, which is contains, not-contains, equals, regex, json or judge).
They are split once, by a fixed hash, into the cases candidates are chosen
on (train) and the cases they are checked on (holdout); --holdout sets the
share, 0.3 by default. With fewer than four cases nothing can be held out,
and the run says that its result was measured on the cases it chose on.

Candidates:
- constraints: the instructions with a short section asking for the answer
  alone, in the instructions' language (Arabic or English);
- examples: the instructions with up to three train cases as examples
  (only when there is a holdout, where they cannot leak);
- model-1 ... model-N (--propose N): rewrites a model writes after seeing
  the instructions and the train cases they failed, never the holdout;
- file:NAME (--candidate-file FILE): wordings a person wrote.

Each candidate, and the current instructions (baseline), runs every case
through the provider, as the file would in a path, through call_model, so
the project's policy, redaction, fallbacks and breakers apply. A candidate
is recommended when it passes more train cases than the baseline and no
fewer holdout cases; among those the most holdout, then train, passes win.

Nothing changes a file. `approve` stages the chosen wording, as
`edit --stage` does, and a person applies it with `tawjih stage --apply`;
it refuses when the file is locked or its instructions changed since the
run. Without --execute, `run` only shows what it would ask and how many
calls that is. Every run is kept in history/optimize/ (JSON, with who ran
and who decided) and summarised in history/optimize/log.md.

The code side is not run here: a file with code is measured on its
instructions alone, and the record says so.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import difflib
import hashlib
import json
import math
import re
import secrets
import time
from pathlib import Path
from types import SimpleNamespace

from .core import Store, die, who
from .providers import (
    call_model, default_backend, load_policy, load_providers,
)
from .engine import build_prompt
from .commands import stage_change
from .evaluate import _case_passes, _read_cases
from .router import PRIVATE_TAGS, provider_tier

OPTIMIZE_SCHEMA = "tawjih.optimize.v1"
DEFAULT_MAX_CALLS = 200
_ARABIC = re.compile(r"[؀-ۿ]")
_LATIN = re.compile(r"[A-Za-z]")

CONSTRAINTS = {
    "en": "## Output\n"
          "- Answer with what is asked and nothing else: no preamble, no "
          "explanation, no closing remarks.\n"
          "- Keep to the form the answer is expected in (a number, a word, "
          "a JSON object).",
    "ar": "## الإخراج\n"
          "- أجب بما طُلب فقط: بلا مقدمة ولا شرح ولا خاتمة.\n"
          "- التزم بالشكل المتوقع للجواب (عدد، أو كلمة، أو كائن JSON).",
}
EXAMPLES_HEAD = {"en": ("## Examples", "Input", "Answer"),
                 "ar": ("## أمثلة", "المدخل", "الجواب")}
PROPOSER = """You improve the instructions a language model is given for one
step of a task. Below are the current instructions and cases where the
model, given them, did not answer as expected.

# Current instructions
%s

# Cases it failed
%s
%s
Write new instructions that would make the model answer these cases, and
cases like them, as expected. Keep the language of the current instructions
(%s). Do not copy the cases' answers into the instructions. Answer with the
new instructions only, nothing before or after them."""


def optimize_dir(root):
    return Path(root) / "history" / "optimize"


def _lang(text):
    return "ar" if len(_ARABIC.findall(text)) > len(_LATIN.findall(text)) \
        else "en"


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _as_text(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def split_cases(cases, holdout=0.3, seed="tawjih"):
    """(train, holdout): a fixed split by each case's hash, so the same cases
    split the same way every run. Under four cases, or with holdout 0,
    nothing is held out."""
    if not 0 <= holdout <= 0.5:
        die("--holdout must be between 0 and 0.5")
    n = len(cases)
    if n < 4 or holdout == 0:
        return list(cases), []
    k = min(max(1, int(round(n * holdout))), n - 2)
    order = sorted(range(n), key=lambda i: _sha(seed + json.dumps(
        cases[i], ensure_ascii=False, sort_keys=True)))
    held = set(order[:k])
    return ([c for i, c in enumerate(cases) if i not in held],
            [c for i, c in enumerate(cases) if i in held])


def mechanical_candidates(base, train, has_holdout):
    """The candidates written without a model: [(id, label, text)]."""
    lang = _lang(base)
    out = []
    head = CONSTRAINTS[lang].split("\n", 1)[0]
    if head not in base:
        out.append(("constraints", "constraints",
                    base.rstrip() + "\n\n" + CONSTRAINTS[lang] + "\n"))
    if has_holdout:
        title, i_word, a_word = EXAMPLES_HEAD[lang]
        shown = [c for c in train if c.get("match", "") != "judge"][:3]
        if shown and title not in base:
            lines = [title]
            for c in shown:
                exp = c["expect"]
                exp = exp[0] if isinstance(exp, list) and exp else exp
                lines.append("%s: %s\n%s: %s" % (i_word, _as_text(c["input"]),
                                                 a_word, _as_text(exp)))
            out.append(("examples", "examples",
                        base.rstrip() + "\n\n" + "\n\n".join(lines) + "\n"))
    return out


def _clean_proposal(text):
    t = text.strip()
    m = re.fullmatch(r"```[a-zA-Z]*\n(.*?)\n```", t, re.S)
    return (m.group(1) if m else t).strip() + "\n"


def _p95(values):
    if not values:
        return 0.0
    v = sorted(values)
    return round(v[min(len(v) - 1, int(math.ceil(0.95 * len(v))) - 1)], 3)


class _Asker:
    """Asks the provider; in tests `answer` replaces the call."""

    def __init__(self, root, backend, model, answer=None):
        self.root, self.backend, self.model, self.answer = \
            root, backend, model, answer
        self.calls = 0

    def __call__(self, prompt):
        self.calls += 1
        t0 = time.monotonic()
        if self.answer is not None:
            out = self.answer(prompt)
            return out, {"seconds": round(time.monotonic() - t0, 3)}
        return call_model(self.root, self.backend, prompt, self.model)


def _score(st, text, cases, split, ask, judge):
    """Run every case with these instructions; a list of results."""
    node = SimpleNamespace(instructions=text)
    rows = []
    for c in cases:
        prompt = build_prompt(st, node, _as_text(c["input"]), None)
        try:
            out, usage = ask(prompt)
            ok, why = _case_passes(c, out, judge)
            err = None
        except Exception as e:              # a provider that failed
            out, usage, ok, why, err = "", {}, False, str(e)[:200], True
        rows.append({"case": c["name"], "split": split[c["name"]],
                     "passed": bool(ok), "why": why or "",
                     "error": bool(err), "output": (out or "")[:500],
                     "seconds": usage.get("seconds", 0.0),
                     "tokens_in": int(usage.get("in", 0) or 0),
                     "tokens_out": int(usage.get("out", 0) or 0)})
    return rows


def _tally(rows, part):
    got = [r for r in rows if r["split"] == part]
    passed = sum(r["passed"] for r in got)
    return {"passed": passed, "total": len(got),
            "rate": round(passed / len(got), 4) if got else None}


def _summarise(cand, rows, base=None):
    cand["results"] = rows
    cand["train"] = _tally(rows, "train")
    cand["holdout"] = _tally(rows, "holdout")
    cand["tokens_in"] = sum(r["tokens_in"] for r in rows)
    cand["tokens_out"] = sum(r["tokens_out"] for r in rows)
    cand["seconds_p95"] = _p95([r["seconds"] for r in rows])
    if base is not None:
        cand["delta_train"] = cand["train"]["passed"] - base["train"]["passed"]
        cand["delta_holdout"] = (cand["holdout"]["passed"] -
                                 base["holdout"]["passed"])


def _diff(a, b):
    return "\n".join(difflib.unified_diff(
        a.splitlines(), b.splitlines(), "instructions (now)",
        "instructions (candidate)", lineterm=""))


def _failures_text(rows, cases_by_name, limit=6):
    out = []
    for r in [r for r in rows if not r["passed"] and r["split"] == "train"][
            :limit]:
        c = cases_by_name[r["case"]]
        out.append("- Input: %s\n  Expected (%s): %s\n  Got: %s\n  Why: %s" % (
            _as_text(c["input"]), c.get("match", "contains"),
            _as_text(c["expect"]), r["output"][:300], r["why"]))
    return "\n".join(out)


def _check_privacy(st, n, backend):
    if not {t.lower() for t in n.tags} & PRIVATE_TAGS:
        return
    iso = load_policy(st.root)["sandbox_isolation"]
    provs = load_providers(st.root)["providers"]
    local = provider_tier(backend, provs.get(backend) or
                          {"kind": backend}) == "local"
    if iso == "strict":
        die("%s is private and the policy's sandbox_isolation is strict: "
            "its instructions are not sent to any provider" % st.number(n.id))
    if iso == "process" and not local:
        die("%s is private and provider '%s' is not on this computer "
            "(sandbox_isolation process); use a local provider"
            % (st.number(n.id), backend))


def run_prompt_optimization(root, ref, cases_file, backend=None, model="",
                            propose=2, holdout=0.3, seed="tawjih",
                            candidate_files=(), execute=False, judge=None,
                            max_calls=DEFAULT_MAX_CALLS, answer=None):
    """Measure the file's instructions and the candidates on the cases;
    returns (record, its file or None). Without execute nothing is asked
    of a model and nothing is written: the record shows the plan."""
    st = Store(str(root))
    nid = st.resolve(str(ref))
    n = st.nodes[nid]
    base = n.instructions
    if not base.strip():
        die("%s has no instructions to optimize (edit its machine side "
            "first)" % st.number(nid))
    cfile = Path(cases_file)
    if not cfile.is_file():
        die("no cases file %s" % cfile)
    cases = _read_cases(cfile)
    if not cases:
        die("%s has no cases" % cfile)
    names = [c["name"] for c in cases]
    if len(set(names)) != len(names):
        die("%s: two cases share a name; names must differ" % cfile)
    if propose < 0:
        die("--propose must be 0 or more")
    backend = backend or default_backend(st.root)
    _check_privacy(st, n, backend)
    if any(c.get("match") == "judge" for c in cases) and judge is None:
        die("some cases use match judge: give --judge MODEL")

    train, held = split_cases(cases, holdout, seed)
    split = {c["name"]: "train" for c in train}
    split.update({c["name"]: "holdout" for c in held})
    mech = mechanical_candidates(base, train, bool(held))
    files = []
    for f in candidate_files:
        p = Path(f)
        if not p.is_file():
            die("no candidate file %s" % p)
        files.append(("file:" + p.name, "file", p.read_text(
            encoding="utf-8-sig")))
    n_cands = 1 + len(mech) + len(files) + propose
    judged = sum(1 for c in cases if c.get("match") == "judge")
    calls = n_cands * (len(cases) + judged) + propose
    if calls > max_calls:
        die("this run would make about %d model calls, more than --max-calls "
            "%d; use fewer cases or candidates, or raise --max-calls"
            % (calls, max_calls))

    rec = {"schema": OPTIMIZE_SCHEMA,
           "id": "opt-%s-%s" % (time.strftime("%Y%m%d-%H%M%S"),
                                secrets.token_hex(3)),
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "by": who(),
           "file": {"id": nid, "number": st.number(nid), "title": n.title,
                    "has_code": bool(n.code.strip())},
           "provider": backend, "model": model,
           "cases_file": str(cfile), "cases_sha256": _sha(
               cfile.read_text(encoding="utf-8-sig")),
           "split": {"holdout": holdout, "seed": seed,
                     "train": [c["name"] for c in train],
                     "holdout_cases": [c["name"] for c in held]},
           "baseline_sha256": _sha(base), "calls_planned": calls,
           "candidates": [], "recommended": None, "status": "planned",
           "notes": []}
    if not held:
        rec["notes"].append(
            "no cases held out (%d cases; four or more are needed): the "
            "result is measured on the cases it was chosen on" % len(cases))
    if rec["file"]["has_code"]:
        rec["notes"].append("the file has a code side; it was not run, and "
                            "only the instructions were measured")
    plan = [("baseline", "baseline", base)] + mech + files + [
        ("model-%d" % (k + 1), "model", None) for k in range(propose)]
    if not execute:
        rec["candidates"] = [{"id": i, "label": lab} for i, lab, _ in plan]
        return rec, None

    ask = _Asker(st.root, backend, model, answer)
    jdg = (judge[0] or backend, judge[1], st.root) if judge else None
    by_name = {c["name"]: c for c in cases}
    seen = {_sha(base)}
    b = {"id": "baseline", "label": "baseline", "text": base,
         "sha256": _sha(base), "diff": ""}
    _summarise(b, _score(st, base, cases, split, ask, jdg))
    rec["candidates"].append(b)

    pending = list(mech) + list(files)
    lang = _lang(base)
    for k in range(propose):
        fails = _failures_text(b["results"], by_name)
        if not fails:
            rec["notes"].append("the baseline passed every train case: no "
                                "rewrite was asked of the model")
            break
        earlier = [t for i, lab, t in pending if lab == "model"]
        also = ("\n# Earlier proposals (write a different one)\n" +
                "\n---\n".join(earlier) + "\n") if earlier else ""
        try:
            text, _ = ask(PROPOSER % (base, fails, also,
                                      "Arabic" if lang == "ar" else "English"))
        except Exception as e:
            rec["notes"].append("model-%d: the provider failed (%s)"
                                % (k + 1, str(e)[:120]))
            continue
        pending.append(("model-%d" % (k + 1), "model", _clean_proposal(text)))

    for cid, lab, text in pending:
        if not text.strip() or _sha(text) in seen:
            rec["notes"].append("%s: empty or the same as another candidate; "
                                "skipped" % cid)
            continue
        seen.add(_sha(text))
        c = {"id": cid, "label": lab, "text": text, "sha256": _sha(text),
             "diff": _diff(base, text)}
        _summarise(c, _score(st, text, cases, split, ask, jdg), b)
        rec["candidates"].append(c)

    better = [c for c in rec["candidates"][1:]
              if c["delta_train"] > 0 and c["delta_holdout"] >= 0]
    better.sort(key=lambda c: (c["holdout"]["passed"], c["train"]["passed"],
                               -(c["tokens_in"] + c["tokens_out"])),
                reverse=True)
    rec["recommended"] = better[0]["id"] if better else None
    rec["calls_made"] = ask.calls
    rec["status"] = "pending"
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return rec, _save(st.root, rec, log=True)


def _save(root, rec, log=False):
    d = optimize_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    f = d / ("%s.json" % rec["id"])
    f.write_text(json.dumps(rec, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    if log:
        with (d / "log.md").open("a", encoding="utf-8") as h:
            h.write(_log_entry(rec))
    return f


def _who_text(by):
    if not by:
        return "(not recorded)"
    return by.get("name") or by.get("id") or "(not recorded)"


def _log_entry(rec):
    lines = ["", "## %s — %s %s" % (rec["id"], rec["file"]["number"],
                                    rec["file"]["title"]),
             "", "- run by %s, %s, provider %s%s" % (
                 _who_text(rec["by"]), rec["created"], rec["provider"],
                 " (%s)" % rec["model"] if rec["model"] else ""),
             "- cases: %s (%d train, %d held out)" % (
                 rec["cases_file"], len(rec["split"]["train"]),
                 len(rec["split"]["holdout_cases"])),
             "", "| candidate | train | holdout |", "|---|---|---|"]
    for c in rec["candidates"]:
        lines.append("| %s | %s | %s |" % (c["id"], _frac(c["train"]),
                                           _frac(c["holdout"])))
    lines.append("")
    lines.append("- recommended: %s" % (rec["recommended"] or "none"))
    for note in rec["notes"]:
        lines.append("- note: %s" % note)
    return "\n".join(lines) + "\n"


def _frac(t):
    return "%d/%d" % (t["passed"], t["total"]) if t["total"] else "-"


def _load(root, run_id):
    f = optimize_dir(root) / ("%s.json" % run_id)
    if not run_id or not f.is_file():
        die("no optimize run %s (tawjih optimize list)" % run_id)
    return json.loads(f.read_text(encoding="utf-8")), f


def _print_run(rec, f):
    print("optimize %s: %s" % (rec["id"], rec["status"]))
    print("  file:      %s [%s] %s" % (rec["file"]["number"],
                                       rec["file"]["id"], rec["file"]["title"]))
    print("  provider:  %s%s" % (rec["provider"], " (%s)" % rec["model"]
                                 if rec["model"] else ""))
    print("  cases:     %s: %d train, %d held out" % (
        rec["cases_file"], len(rec["split"]["train"]),
        len(rec["split"]["holdout_cases"])))
    if rec["status"] == "planned":
        print("  candidates: " + ", ".join(c["id"] for c in rec["candidates"]))
        print("  about %d model calls" % rec["calls_planned"])
    else:
        print("  %-14s %-9s %-9s %s" % ("candidate", "train", "holdout",
                                        "tokens"))
        for c in rec["candidates"]:
            mark = " *" if c["id"] == rec["recommended"] else ""
            print("  %-14s %-9s %-9s %d%s" % (
                c["id"], _frac(c["train"]), _frac(c["holdout"]),
                c["tokens_in"] + c["tokens_out"], mark))
    for note in rec["notes"]:
        print("  note: %s" % note)
    if rec["status"] == "planned":
        print("nothing asked of a model; add --execute to run it")
    elif rec["status"] == "pending":
        if rec["recommended"]:
            c = next(c for c in rec["candidates"]
                     if c["id"] == rec["recommended"])
            print("recommended: %s" % rec["recommended"])
            print(c["diff"])
            print("stage it for review: tawjih optimize approve %s"
                  % rec["id"])
        else:
            print("no candidate passed more train cases than the current "
                  "instructions without losing a held-out one; nothing is "
                  "recommended (tawjih optimize approve %s --candidate ID "
                  "stages one anyway)" % rec["id"])
    elif rec.get("decision"):
        d = rec["decision"]
        print("  decided:   %s by %s, %s" % (rec["status"], _who_text(
            d.get("by")), d.get("at")))
    if f:
        print("record: %s" % f)


def _decide(st, rec, f, approve, candidate=None):
    if rec["status"] != "pending":
        die("run %s is %s, not pending" % (rec["id"], rec["status"]))
    if not approve:
        rec["status"] = "rejected"
        rec["decision"] = {"by": who(), "at": time.strftime(
            "%Y-%m-%d %H:%M:%S")}
        _save(st.root, rec)
        _append_log(st.root, "- %s: rejected by %s" % (
            rec["id"], _who_text(rec["decision"]["by"])))
        print("rejected %s; nothing was staged" % rec["id"])
        return
    cid = candidate or rec["recommended"]
    if not cid:
        die("no candidate is recommended in %s; name one with --candidate"
            % rec["id"])
    c = next((c for c in rec["candidates"] if c["id"] == cid), None)
    if c is None or cid == "baseline":
        die("no candidate %s in %s" % (cid, rec["id"]))
    nid = rec["file"]["id"]
    n = st.nodes.get(nid)
    if n is None:
        die("file %s is gone" % nid)
    if n.locked == "yes":
        die("%s is locked (tawjih unlock %s)" % (st.number(nid),
                                                 st.number(nid)))
    if _sha(n.instructions) != rec["baseline_sha256"]:
        die("the instructions of %s changed since run %s; run optimize "
            "again" % (st.number(nid), rec["id"]))
    why = "optimize %s: %s (train %s, holdout %s; now %s, %s)" % (
        rec["id"], cid, _frac(c["train"]), _frac(c["holdout"]),
        _frac(rec["candidates"][0]["train"]),
        _frac(rec["candidates"][0]["holdout"]))
    sf = stage_change(st, n, "instructions", c["text"], why)
    rec["status"] = "staged"
    rec["decision"] = {"by": who(), "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "candidate": cid, "staged_file": str(sf)}
    _save(st.root, rec)
    _append_log(st.root, "- %s: %s staged by %s" % (
        rec["id"], cid, _who_text(rec["decision"]["by"])))
    num = st.number(nid)
    print("staged %s for %s; see it with tawjih stage --show %s, apply it "
          "with tawjih stage --apply %s" % (cid, num, num, num))


def _append_log(root, line):
    d = optimize_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    with (d / "log.md").open("a", encoding="utf-8") as h:
        h.write(line + "\n")


ACTIONS = {"run": "run", "list": "list", "show": "show",
           "approve": "approve", "اعتمد": "approve",
           "reject": "reject", "ارفض": "reject"}


def cmd_optimize(a):
    st = Store(a.project)
    action = ACTIONS[a.action]
    if action == "list":
        d = optimize_dir(st.root)
        rows = sorted(d.glob("opt-*.json")) if d.is_dir() else []
        if not rows:
            print("no optimize runs yet (tawjih optimize run REF --cases "
                  "FILE)")
        for f in rows:
            r = json.loads(f.read_text(encoding="utf-8"))
            print("%-28s %-9s %-8s %s" % (r["id"], r["status"],
                                          r["file"]["number"],
                                          r.get("recommended") or "-"))
        return 0
    if action in ("show", "approve", "reject"):
        rec, f = _load(st.root, a.target)
        if action == "show":
            if a.json:
                print(json.dumps(rec, ensure_ascii=False))
            else:
                _print_run(rec, f)
            return 0
        _decide(st, rec, f, action == "approve", a.candidate)
        return 0
    if not a.target:
        die("optimize run needs a file (REF)")
    if not a.cases:
        die("optimize run needs --cases FILE.jsonl (the format of eval's "
            "cases)")
    judge = (a.judge_backend, a.judge) if a.judge else None
    rec, f = run_prompt_optimization(
        st.root, a.target, a.cases, backend=a.opt_backend,
        model=a.opt_model, propose=a.propose, holdout=a.holdout,
        seed=a.seed, candidate_files=a.candidate_file or (),
        execute=a.execute, judge=judge, max_calls=a.max_calls)
    if a.json:
        print(json.dumps(rec, ensure_ascii=False))
    else:
        _print_run(rec, f)
    return 0


def add_optimize_parser(sub):
    s = sub.add_parser(
        "optimize", aliases=["تحسين"],
        help="try other wordings of a file's instructions on cases with "
        "known answers and stage the better one for review; run, list, "
        "show, approve (اعتمد), reject (ارفض)")
    s.add_argument("action", choices=list(ACTIONS))
    s.add_argument("target", nargs="?",
                   help="run: a file; show, approve, reject: a run id")
    s.add_argument("--cases", help="run: the cases, one JSON object a line "
                   "(input, expect, match), as eval's")
    s.add_argument("--execute", action="store_true",
                   help="run: ask the model (without it only the plan)")
    s.add_argument("--propose", type=int, default=2,
                   help="run: rewrites to ask the model for (2)")
    s.add_argument("--candidate-file", action="append",
                   help="run: a wording you wrote, to measure too "
                   "(repeatable)")
    s.add_argument("--holdout", type=float, default=0.3,
                   help="run: the share of cases held out to check the "
                   "winner (0 to 0.5; 0.3)")
    s.add_argument("--seed", default="tawjih",
                   help="run: changes which cases are held out")
    s.add_argument("--provider", dest="opt_backend",
                   help="run: the provider (by default the project's)")
    s.add_argument("--opt-model", dest="opt_model", default="",
                   help="run: the model, if not the provider's")
    s.add_argument("--judge", help="run: the model that grades cases with "
                   "match judge")
    s.add_argument("--judge-backend", help="run: the judge's provider")
    s.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS,
                   help="run: stop before starting if it would make more "
                   "model calls than this (%d)" % DEFAULT_MAX_CALLS)
    s.add_argument("--candidate", help="approve: this candidate, not the "
                   "recommended one")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_optimize)
    return s


__all__ = [
    "OPTIMIZE_SCHEMA", "add_optimize_parser", "cmd_optimize",
    "mechanical_candidates", "optimize_dir", "run_prompt_optimization",
    "split_cases",
]
