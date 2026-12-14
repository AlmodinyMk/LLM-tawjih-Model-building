"""Placing work on this machine's hardware, measuring settings against each
other, and reporting: the logic behind `tawjih hw plan`, `hw bench` and
`hw report`.

- plan_resources chooses GPUs (by maker, free memory, use and power), a
  NUMA node and cores for a model of a given size, by a named strategy, and
  says why; or falls back to the processor when no GPU set holds it.
- Bench candidates are settings (cores, NUMA node, GPUs, threads,
  environment) for one command. Runs go round-robin across candidates so
  that drift (heat, other load) falls on all of them alike; a candidate
  wins only when it is faster by a margin the spread of the runs supports.
- Reports render inventory, sensors, bench runs, plans and the audit trail
  as Markdown, CSV or JSON.

Nothing here changes a system setting: a plan and an approved bench result
are settings for launching a command, kept under hardware/.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import csv
import io
import json
import re
import statistics

STRATEGIES = {
    "balanced": "the GPUs with the most free memory, as few as hold it",
    "memory-priority": "the GPUs with the most free memory, and room to "
                       "spare: one more GPU when the fit is tight (<10% left)",
    "gpu-priority": "a GPU plan whenever any GPU set holds it; the idlest "
                    "GPUs first",
    "performance-priority": "the idlest GPUs, a power-of-two count for "
                            "tensor parallel engines",
    "energy-efficient": "as few GPUs as hold it, the ones drawing least "
                        "power now; the processor if it fits in memory",
    "cpu-priority": "the processor, with its NUMA node's cores",
    "manual": "the GPUs and cores given with --gpus and --cores",
}
TIGHT = 0.10


def _fits(gpus, need, fixed):
    k = len(gpus)
    return k > 0 and all(g["free"] is not None and
                         g["free"] >= need / k + fixed for g in gpus)


def _smallest_set(order, need, fixed, power_of_two=False):
    for k in range(1, len(order) + 1):
        if power_of_two and k & (k - 1):
            continue
        if _fits(order[:k], need, fixed):
            return order[:k]
    return None


def numa_cpus(numa):
    return {n["node"]: n.get("cpus") or "" for n in numa or []}


def expand_cpus(spec):
    out = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out += range(int(a), int(b) + 1)
        else:
            out.append(int(part))
    return out


def plan_resources(est, gpus, cpu_count, numa=None, ram_avail=None,
                   strategy="balanced", preserve_cores=1, manual_gpus=None,
                   manual_cores=None):
    """A placement: {feasible, device, gpus, tensor_parallel, cores, numa,
    env, reasons, warnings}. est is estimate_vram's result."""
    if strategy not in STRATEGIES:
        raise ValueError("strategy is one of " + ", ".join(STRATEGIES))
    need, fixed = est["total"], est["per_gpu_fixed"]
    reasons = ["strategy %s: %s" % (strategy, STRATEGIES[strategy])]
    warnings = []
    usable = [g for g in gpus if g.get("free") is not None]
    if len(usable) < len(gpus):
        warnings.append("%d GPU(s) do not show their free memory and were "
                        "left out" % (len(gpus) - len(usable)))
    chosen = None
    if strategy == "manual":
        if manual_gpus is not None:
            by = {(g["vendor"], g["index"]): g for g in usable}
            vendor = usable[0]["vendor"] if usable else None
            chosen = [by.get((vendor, i)) for i in manual_gpus]
            if None in chosen:
                raise ValueError("--gpus names a GPU this machine does not "
                                 "show")
            if not _fits(chosen, need, fixed):
                warnings.append("the GPUs given do not hold the estimate "
                                "(%s each with %s MiB fixed)" % (
                                    _gib(need / max(1, len(chosen))),
                                    fixed // 2 ** 20))
    elif strategy != "cpu-priority" and usable:
        best = None
        for vendor in sorted({g["vendor"] for g in usable}):
            mine = [g for g in usable if g["vendor"] == vendor]
            if strategy in ("gpu-priority", "performance-priority"):
                order = sorted(mine, key=lambda g: (g.get("busy") or 0,
                                                    -g["free"]))
            elif strategy == "energy-efficient":
                order = sorted(mine, key=lambda g: (g.get("power") or 0,
                                                    -g["free"]))
            else:
                order = sorted(mine, key=lambda g: -g["free"])
            got = _smallest_set(order, need, fixed,
                                strategy == "performance-priority")
            if got and strategy == "memory-priority":
                spare = min(g["free"] - need / len(got) - fixed for g in got)
                if spare < TIGHT * got[0]["free"] and len(order) > len(got):
                    got = order[:len(got) + 1]
                    reasons.append("one more GPU: less than 10% would be "
                                   "left on each")
            if got and (best is None or len(got) < len(best)):
                best = got
        chosen = best
        if not chosen:
            reasons.append("no set of GPUs holds %s now" % _gib(need + fixed))
    plan = {"feasible": False, "device": None, "gpus": [],
            "tensor_parallel": None, "cores": [], "numa": None, "env": {},
            "reasons": reasons, "warnings": warnings}
    want_numa = None
    if chosen:
        plan.update(device="gpu", feasible=_fits(chosen, need, fixed),
                    gpus=[{"vendor": g["vendor"], "index": g["index"],
                           "name": g.get("name"), "free": g["free"]}
                          for g in chosen],
                    tensor_parallel=len(chosen))
        env = chosen[0].get("env") or "CUDA_VISIBLE_DEVICES"
        plan["env"][env] = ",".join(str(g["index"]) for g in chosen)
        reasons.append("%d %s GPU(s): %s, %s each of %s needed" % (
            len(chosen), chosen[0]["vendor"],
            ", ".join(str(g["index"]) for g in chosen),
            _gib(need / len(chosen) + fixed), _gib(need + fixed)))
        nodes = {g.get("numa_node") for g in chosen} - {None}
        if len(nodes) == 1:
            want_numa = nodes.pop()
            reasons.append("NUMA node %d: the one the GPUs sit on" % want_numa)
        elif len(nodes) > 1:
            warnings.append("the GPUs sit on different NUMA nodes (%s)"
                            % ", ".join(map(str, sorted(nodes))))
    elif ram_avail is not None and ram_avail >= need and \
            strategy in ("cpu-priority", "energy-efficient", "balanced",
                         "memory-priority", "manual"):
        plan.update(device="cpu", feasible=True)
        reasons.append("the processor: %s fits in %s of available memory"
                       % (_gib(need), _gib(ram_avail)))
    else:
        reasons.append("nothing here holds it now (%s needed; %s RAM "
                       "available)" % (_gib(need), _gib(ram_avail)))
    cpus = numa_cpus(numa)
    if manual_cores:
        cores = list(manual_cores)
    else:
        if want_numa is None and len(cpus) > 1:
            want_numa = sorted(cpus)[0]
            reasons.append("NUMA node %d of %d" % (want_numa, len(cpus)))
        cores = expand_cpus(cpus.get(want_numa)) if want_numa is not None \
            else list(range(cpu_count))
        keep = sorted(cores)[:preserve_cores]
        if len(cores) > preserve_cores:
            cores = [c for c in cores if c not in keep]
            reasons.append("cores %s left to the system" %
                           ",".join(map(str, keep)))
    plan["cores"] = sorted(cores)
    plan["numa"] = want_numa
    if plan["device"]:
        plan["env"]["OMP_NUM_THREADS"] = str(len(plan["cores"]))
    if plan["device"] == "gpu" and ram_avail is not None and \
            ram_avail < est["parts"]["weights"]:
        warnings.append("less RAM is available (%s) than the weights (%s): "
                        "loading may swap" % (_gib(ram_avail),
                                              _gib(est["parts"]["weights"])))
    return plan


def _gib(b):
    if b is None:
        return "?"
    return "%.1f GiB" % (b / 2 ** 30) if b >= 2 ** 30 else \
        "%.0f MiB" % (b / 2 ** 20)


# --------------------------------------------------------------- benchmark
_KEY = re.compile(r"[A-Z_][A-Z0-9_]*\Z")


def parse_candidate(spec):
    """'cores=0-3 threads=4 OMP_PROC_BIND=close label=four' -> a dict of
    label, cores, numa, gpus, env."""
    c = {"label": None, "cores": None, "numa": None, "gpus": None, "env": {},
         "spec": spec}
    for tok in spec.split():
        if "=" not in tok:
            raise ValueError("'%s' is not KEY=VALUE (cores=, numa=, gpus=, "
                             "threads=, label= or an environment variable)"
                             % tok)
        k, v = tok.split("=", 1)
        if k == "label":
            c["label"] = v
        elif k == "cores":
            c["cores"] = v
        elif k == "numa":
            c["numa"] = int(v)
        elif k == "gpus":
            c["gpus"] = v
        elif k == "threads":
            c["env"]["OMP_NUM_THREADS"] = v
            c["env"]["MKL_NUM_THREADS"] = v
        elif _KEY.match(k):
            c["env"][k] = v
        else:
            raise ValueError("unknown setting '%s'" % k)
    if not c["label"]:
        c["label"] = spec.replace(" ", ",") or "baseline"
    return c


def bench_order(candidates, repeat, warmup):
    """The order of runs: warm-ups first, then round-robin."""
    order = [(c, "warmup") for c in range(len(candidates))
             for _ in range(warmup)]
    for _ in range(repeat):
        order += [(c, "measure") for c in range(len(candidates))]
    return order


def bench_p95(values):
    v = sorted(values)
    if not v:
        return None
    return v[min(len(v) - 1, max(0, -(-95 * len(v) // 100) - 1))]


def bench_summary(runs):
    ok = [r["seconds"] for r in runs if r["exit"] == 0]
    s = {"runs": len(runs), "failures": len(runs) - len(ok)}
    if ok:
        s.update(median=round(statistics.median(ok), 4),
                 p95=round(bench_p95(ok), 4), mean=round(statistics.mean(ok), 4),
                 stdev=round(statistics.stdev(ok), 4) if len(ok) > 1 else 0.0,
                 min=round(min(ok), 4), max=round(max(ok), 4))
    temps = [r["max_temp"] for r in runs if r.get("max_temp") is not None]
    s["max_temp"] = max(temps) if temps else None
    joules = [r["joules"] for r in runs if r.get("joules") is not None]
    s["joules_median"] = round(statistics.median(joules), 2) if joules \
        else None
    rss = [r["max_rss"] for r in runs if r.get("max_rss")]
    s["max_rss"] = max(rss) if rss else None
    return s


MIN_GAIN = 0.03


def bench_compare(results, repeat):
    """Each candidate against the baseline (the first): speedup, whether
    the gain holds, and the winner (or None). A gain holds when every run
    passed, there are at least 3, the median is at least 3% lower, and the
    candidate's slowest run (p95) is under the baseline's median."""
    base = results[0]["summary"]
    winner, best = None, 1.0
    for r in results:
        s = r["summary"]
        r["speedup"] = round(base["median"] / s["median"], 4) \
            if s.get("median") and base.get("median") else None
        why = []
        if r is results[0]:
            r["holds"], r["why"] = None, "the baseline"
            continue
        if s["failures"]:
            why.append("%d run(s) failed" % s["failures"])
        if repeat < 3:
            why.append("fewer than 3 runs")
        if r["speedup"] is None or r["speedup"] < 1 + MIN_GAIN:
            why.append("less than %d%% faster" % (MIN_GAIN * 100))
        elif s["p95"] >= base["median"]:
            why.append("its slow runs overlap the baseline's")
        if r.get("hot"):
            why.append("ran near a temperature limit")
        r["holds"] = not why
        r["why"] = "; ".join(why) or "faster on every measure used"
        if r["holds"] and r["speedup"] > best:
            winner, best = r["label"], r["speedup"]
    return winner


# ------------------------------------------------------------------ reports
def report_markdown(title, sections):
    """sections: [(heading, rows as list of dicts, or text)]."""
    out = ["# %s" % title, ""]
    for head, body in sections:
        if head:
            out += ["## %s" % head, ""]
        if isinstance(body, str):
            out += [body, ""]
            continue
        if not body:
            out += ["(none)", ""]
            continue
        cols = []
        for row in body:
            cols += [k for k in row if k not in cols]
        out.append("| " + " | ".join(cols) + " |")
        out.append("|" + "---|" * len(cols))
        for row in body:
            out.append("| " + " | ".join(
                _cell(row.get(c)) for c in cols) + " |")
        out.append("")
    return "\n".join(out)


def _cell(v):
    if v is None:
        return "-"
    if isinstance(v, (list, tuple)):
        v = ", ".join(map(str, v))
    if isinstance(v, dict):
        v = json.dumps(v, ensure_ascii=False)
    return str(v).replace("|", "\\|").replace("\n", " ")


def report_csv(rows):
    if not rows:
        return ""
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: _cell(r.get(k)) if isinstance(r.get(k), (
            list, dict)) else r.get(k) for k in cols})
    return buf.getvalue()


__all__ = [
    "STRATEGIES", "bench_compare", "bench_order", "bench_p95",
    "bench_summary", "expand_cpus", "numa_cpus", "parse_candidate",
    "plan_resources", "report_csv", "report_markdown",
]
