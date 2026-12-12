# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""
tawjihlib.optimize — Zero-dependency evaluation and candidate optimization engine.

Adheres to Tawjih core architectural principles:
- Standard library only (no external runtime dependencies).
- Protects machine.md behind an explicit human approval gate (APPROVE / اعتمد).
- Bilingual symmetry (English / Arabic status & decision tokens).
- Multi-surface output: canonical JSON, rich CLI tables/diffs, append-only
  Markdown logs, and Linux local GUI (GTK with automatic tkinter fallback).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import difflib
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
import time
from typing import Any, Callable, Sequence
import uuid


APPROVE_TOKENS = {"APPROVE", "APPROVED", "اعتمد", "موافق"}
REJECT_TOKENS = {"REJECT", "REJECTED", "ارفض", "مرفوض"}
__all__ = [
    "APPROVE_TOKENS",
    "REJECT_TOKENS",
    "EvalCase",
    "CaseExecution",
    "CandidateMetrics",
    "OptimizationRun",
    "RunnerFn",
    "load_jsonl_dataset",
    "compute_sha256",
    "validate_contract",
    "compute_similarity",
    "percentile_p95",
    "make_unified_diff",
    "bootstrap_examples_from_history",
    "generate_candidate_prompts",
    "evaluate_candidate",
    "run_optimization",
    "save_run_artifacts",
    "apply_approval_decision",
    "render_markdown_log_entry",
    "render_cli_report",
    "detect_linux_gui_backend",
    "launch_offline_viewer",
]


def _normalize_decision_token(value: str) -> str:
    return value.strip().upper()


@dataclass
class EvalCase:
    case_id: str
    input_data: Any
    expected: Any = None
    contract: dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any], index: int) -> "EvalCase":
        return cls(
            case_id=str(raw.get("id") or f"case-{index + 1:03d}"),
            input_data=raw.get("input", ""),
            expected=raw.get("expected"),
            contract=dict(raw.get("contract") or {}),
            weight=float(raw.get("weight", 1.0)),
        )


@dataclass
class CaseExecution:
    case_id: str
    output: Any
    passed_contract: bool
    contract_error: str | None
    similarity: float
    score: float
    latency_ms: float
    tokens: int
    cost: float
    execution_error: str | None = None


@dataclass
class CandidateMetrics:
    candidate_id: str
    label: str
    is_baseline: bool
    machine_text: str
    score: float
    contract_pass_rate: float
    similarity_score: float
    latency_p95_ms: float
    tokens_total: int
    estimated_cost: float
    delta_vs_baseline: float
    unified_diff: str
    case_results: list[CaseExecution] = field(default_factory=list)


@dataclass
class OptimizationRun:
    run_id: str
    timestamp: str
    target: str
    machine_path: str
    dataset_path: str
    dataset_size: int
    approval_status: str
    recommended_candidate_id: str | None
    candidates: list[CandidateMetrics]
    failures: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_jsonl_dataset(dataset_path: str | Path) -> list[EvalCase]:
    """Load evaluation cases from a JSONL file using only the Python stdlib."""
    path = Path(dataset_path)
    cases: list[EvalCase] = []
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            raw = json.loads(stripped)
            if not isinstance(raw, dict):
                raise ValueError(f"Invalid JSONL object at line {idx + 1} in {path}")
            cases.append(EvalCase.from_dict(raw, len(cases)))
    if not cases:
        raise ValueError(f"Dataset is empty: {path}")
    return cases


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_contract(output: Any, contract: dict[str, Any]) -> tuple[bool, str | None]:
    """
    Validate model output against Tawjih lightweight JSON/text contracts:
    - required_keys: list[str]
    - regex: str
    - exact: Any
    - type: 'json' | 'object' | 'text'
    """
    if not contract:
        return True, None

    parsed: Any = output
    if isinstance(output, str):
        try:
            parsed = json.loads(output)
        except json.JSONDecodeError:
            parsed = output

    expected_type = contract.get("type")
    if expected_type in {"json", "object"} and not isinstance(parsed, dict):
        return False, "Expected JSON object output"
    if expected_type == "text" and not isinstance(output, str):
        return False, "Expected text output"

    required_keys = contract.get("required_keys")
    if required_keys:
        if not isinstance(parsed, dict):
            return False, f"Missing required keys {required_keys}: output is not a JSON object"
        missing = [str(k) for k in required_keys if k not in parsed]
        if missing:
            return False, f"Missing required keys: {', '.join(missing)}"

    pattern = contract.get("regex")
    if pattern:
        text_repr = json.dumps(parsed, ensure_ascii=False) if not isinstance(parsed, str) else parsed
        if re.search(pattern, text_repr) is None:
            return False, f"Output did not match regex: {pattern}"

    if "exact" in contract and parsed != contract["exact"]:
        return False, f"Output {parsed!r} != expected exact {contract['exact']!r}"

    return True, None


def compute_similarity(output: Any, expected: Any) -> float:
    """Deterministic similarity score in [0.0, 1.0] using stdlib difflib/json."""
    if expected is None:
        return 1.0

    norm_out = output
    if isinstance(output, str) and not isinstance(expected, str):
        try:
            norm_out = json.loads(output)
        except json.JSONDecodeError:
            pass

    if norm_out == expected:
        return 1.0

    out_str = (
        json.dumps(norm_out, sort_keys=True, ensure_ascii=False)
        if not isinstance(norm_out, str)
        else norm_out
    )
    exp_str = (
        json.dumps(expected, sort_keys=True, ensure_ascii=False)
        if not isinstance(expected, str)
        else expected
    )
    if not out_str and not exp_str:
        return 1.0
    return round(difflib.SequenceMatcher(None, out_str.strip(), exp_str.strip()).ratio(), 4)


def percentile_p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(float(ordered[idx]), 2)


def make_unified_diff(baseline_text: str, candidate_text: str, label: str = "machine.md") -> str:
    diff_lines = difflib.unified_diff(
        baseline_text.splitlines(),
        candidate_text.splitlines(),
        fromfile=f"a/{label} (baseline)",
        tofile=f"b/{label} (candidate)",
        lineterm="",
    )
    return "\n".join(diff_lines)


def bootstrap_examples_from_history(history_dir: str | Path, max_examples: int = 3) -> list[dict[str, Any]]:
    """
    Extract verified, human-approved input/output examples from Tawjih history
    records to enrich candidate prompts with provenance-backed few-shot examples.
    """
    base = Path(history_dir)
    if not base.exists() or max_examples <= 0:
        return []

    collected: list[dict[str, Any]] = []
    for record_file in sorted(base.glob("*.json")):
        try:
            data = json.loads(record_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        status_token = _normalize_decision_token(str(data.get("approval_status", "")))
        approved = status_token in APPROVE_TOKENS or bool(data.get("reviewed"))
        if approved and "input" in data and "output" in data:
            collected.append({"input": data["input"], "output": data["output"], "source": record_file.name})
        if len(collected) >= max_examples:
            break
    return collected


def generate_candidate_prompts(
    baseline_text: str,
    bootstrapped_examples: Sequence[dict[str, Any]] = (),
    extra_candidates: Sequence[tuple[str, str]] = (),
) -> list[tuple[str, str]]:
    """
    Produce deterministic candidate revisions without mutating machine.md.
    Returns a list of (label, candidate_machine_text).
    """
    candidates: list[tuple[str, str]] = []

    strict_suffix = (
        "\n\n## Output Constraints\n"
        "- Follow the output contract strictly.\n"
        "- Return valid structured output with no extraneous commentary.\n"
    )
    has_strict_base = "## Output Constraints" in baseline_text
    strict_text = baseline_text if has_strict_base else (baseline_text.rstrip() + strict_suffix)
    if not has_strict_base:
        candidates.append(("strict-contract", strict_text))

    few_shot_text: str | None = None
    if bootstrapped_examples:
        examples_block = ["\n\n## Verified Examples"]
        for ex in bootstrapped_examples:
            examples_block.append(f"- Input: {json.dumps(ex['input'], ensure_ascii=False)}")
            examples_block.append(f"  Output: {json.dumps(ex['output'], ensure_ascii=False)}")
        few_shot_text = baseline_text.rstrip() + "\n".join(examples_block) + "\n"
        candidates.append(("bootstrapped-few-shot", few_shot_text))

    if bootstrapped_examples and not has_strict_base:
        combined_text = strict_text.rstrip() + "\n" + "\n".join(examples_block) + "\n"
        if combined_text not in {baseline_text, strict_text, few_shot_text}:
            candidates.append(("strict-and-few-shot", combined_text))

    for label, text in extra_candidates:
        if text != baseline_text:
            candidates.append((label, text))

    return candidates


RunnerFn = Callable[[str, Any], dict[str, Any] | Any]


def evaluate_candidate(
    candidate_id: str,
    label: str,
    machine_text: str,
    baseline_text: str,
    cases: Sequence[EvalCase],
    runner: RunnerFn,
    is_baseline: bool = False,
    max_workers: int = 4,
) -> CandidateMetrics:
    """Evaluate a single candidate machine.md text across all dataset cases."""
    if not cases:
        raise ValueError("cases must not be empty")

    def _run_one(case: EvalCase) -> CaseExecution:
        t0 = time.perf_counter()
        try:
            raw_res = runner(machine_text, case.input_data)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = f"Runner error: {exc}"
            return CaseExecution(
                case_id=case.case_id,
                output=None,
                passed_contract=False,
                contract_error=err_msg,
                similarity=0.0,
                score=0.0,
                latency_ms=round(elapsed_ms, 2),
                tokens=0,
                cost=0.0,
                execution_error=err_msg,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if isinstance(raw_res, dict) and "output" in raw_res:
            output = raw_res["output"]
            tokens = int(raw_res.get("tokens", 0))
            cost = float(raw_res.get("cost", 0.0))
            latency_ms = float(raw_res.get("latency_ms", elapsed_ms))
        else:
            output = raw_res
            tokens = len(str(output).split())
            cost = 0.0
            latency_ms = elapsed_ms

        passed, err = validate_contract(output, case.contract)
        sim = compute_similarity(output, case.expected)
        case_score = (0.6 * (1.0 if passed else 0.0)) + (0.4 * sim)
        return CaseExecution(
            case_id=case.case_id,
            output=output,
            passed_contract=passed,
            contract_error=err,
            similarity=sim,
            score=round(case_score, 4),
            latency_ms=round(latency_ms, 2),
            tokens=tokens,
            cost=round(cost, 6),
            execution_error=None,
        )

    workers = max(1, min(max_workers, len(cases)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run_one, cases))

    total_weight = sum(c.weight for c in cases) or 1.0
    weighted_score = sum(r.score * c.weight for r, c in zip(results, cases)) / total_weight
    contract_pass_rate = sum(1 for r in results if r.passed_contract) / len(results)
    similarity_avg = statistics.mean(r.similarity for r in results)
    p95 = percentile_p95([r.latency_ms for r in results])
    tokens_total = sum(r.tokens for r in results)
    cost_total = round(sum(r.cost for r in results), 6)
    diff_text = "" if is_baseline else make_unified_diff(baseline_text, machine_text)

    return CandidateMetrics(
        candidate_id=candidate_id,
        label=label,
        is_baseline=is_baseline,
        machine_text=machine_text,
        score=round(weighted_score, 4),
        contract_pass_rate=round(contract_pass_rate, 4),
        similarity_score=round(similarity_avg, 4),
        latency_p95_ms=p95,
        tokens_total=tokens_total,
        estimated_cost=cost_total,
        delta_vs_baseline=0.0,
        unified_diff=diff_text,
        case_results=results,
    )


def run_optimization(
    target: str,
    machine_path: str | Path,
    dataset_path: str | Path,
    runner: RunnerFn,
    history_dir: str | Path | None = None,
    extra_candidates: Sequence[tuple[str, str]] = (),
    max_workers: int = 4,
) -> OptimizationRun:
    """
    Execute a governed evaluation & optimization run.
    Never modifies machine_path directly; stores proposed revisions as PENDING.
    """
    m_path = Path(machine_path)
    baseline_text = m_path.read_text(encoding="utf-8")
    cases = load_jsonl_dataset(dataset_path)

    baseline_metrics = evaluate_candidate(
        candidate_id="baseline",
        label="baseline",
        machine_text=baseline_text,
        baseline_text=baseline_text,
        cases=cases,
        runner=runner,
        is_baseline=True,
        max_workers=max_workers,
    )

    bootstrapped = bootstrap_examples_from_history(history_dir) if history_dir else []
    raw_candidates = generate_candidate_prompts(
        baseline_text=baseline_text,
        bootstrapped_examples=bootstrapped,
        extra_candidates=extra_candidates,
    )

    evaluated: list[CandidateMetrics] = [baseline_metrics]
    for idx, (label, cand_text) in enumerate(raw_candidates, start=1):
        cand_id = f"cand-{idx:02d}-{compute_sha256(cand_text)[:6]}"
        metrics = evaluate_candidate(
            candidate_id=cand_id,
            label=label,
            machine_text=cand_text,
            baseline_text=baseline_text,
            cases=cases,
            runner=runner,
            is_baseline=False,
            max_workers=max_workers,
        )
        metrics.delta_vs_baseline = round(metrics.score - baseline_metrics.score, 4)
        evaluated.append(metrics)

    evaluated.sort(key=lambda item: (item.score, item.contract_pass_rate, -item.latency_p95_ms), reverse=True)

    top_non_baseline = next((c for c in evaluated if not c.is_baseline and c.delta_vs_baseline > 0), None)
    recommended_id = top_non_baseline.candidate_id if top_non_baseline else None

    failures: list[dict[str, Any]] = []
    baseline_by_case = {r.case_id: r for r in baseline_metrics.case_results}
    focus_candidate = top_non_baseline or baseline_metrics
    for case_res in focus_candidate.case_results:
        base_res = baseline_by_case[case_res.case_id]
        regressed = (not focus_candidate.is_baseline) and (case_res.score < base_res.score)
        if not case_res.passed_contract or regressed:
            failures.append(
                {
                    "candidate_id": focus_candidate.candidate_id,
                    "case_id": case_res.case_id,
                    "passed_contract": case_res.passed_contract,
                    "reason": case_res.contract_error or f"Score regressed ({case_res.score} < {base_res.score})",
                }
            )

    run_id = f"opt-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    return OptimizationRun(
        run_id=run_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        target=target,
        machine_path=str(m_path),
        dataset_path=str(dataset_path),
        dataset_size=len(cases),
        approval_status="PENDING",
        recommended_candidate_id=recommended_id,
        candidates=evaluated,
        failures=failures,
    )


def save_run_artifacts(
    run: OptimizationRun,
    runs_dir: str | Path,
    markdown_log_path: str | Path,
) -> tuple[Path, Path]:
    """Persist canonical JSON artifact and append a Git-reviewable Markdown log entry."""
    r_dir = Path(runs_dir)
    r_dir.mkdir(parents=True, exist_ok=True)
    json_path = r_dir / f"{run.run_id}.json"
    json_path.write_text(json.dumps(run.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    md_path = Path(markdown_log_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_entry = render_markdown_log_entry(run)
    with md_path.open("a", encoding="utf-8") as handle:
        handle.write(md_entry)

    return json_path, md_path


def apply_approval_decision(
    run_json_path: str | Path,
    decision: str,
    candidate_id: str | None = None,
    reviewer: str = "human",
    markdown_log_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Enforce the human approval gate:
    - Only modifies machine.md when decision is in APPROVE_TOKENS.
    - Records decision and provenance back to the run JSON and optional Markdown log.
    """
    norm_decision = _normalize_decision_token(decision)
    if norm_decision not in APPROVE_TOKENS | REJECT_TOKENS:
        raise ValueError(f"Unsupported decision: {decision}")

    r_path = Path(run_json_path)
    payload = json.loads(r_path.read_text(encoding="utf-8"))

    if norm_decision in REJECT_TOKENS:
        payload["approval_status"] = "REJECTED"
        payload["reviewed_by"] = reviewer
        payload["reviewed_at"] = datetime.now(timezone.utc).isoformat()
        r_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if markdown_log_path:
            with Path(markdown_log_path).open("a", encoding="utf-8") as handle:
                handle.write(
                    f"\n### Decision Update: `{payload['run_id']}` -> **REJECTED** by `{reviewer}`\n"
                )
        return payload

    chosen_id = candidate_id or payload.get("recommended_candidate_id")
    if not chosen_id:
        raise ValueError("No candidate_id specified and no recommended candidate available.")

    chosen = next((c for c in payload.get("candidates", []) if c["candidate_id"] == chosen_id), None)
    if chosen is None:
        raise ValueError(f"Candidate not found in run: {chosen_id}")

    m_path = Path(payload["machine_path"])
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(chosen["machine_text"], encoding="utf-8")

    payload["approval_status"] = "APPROVED"
    payload["approved_candidate_id"] = chosen_id
    payload["reviewed_by"] = reviewer
    payload["reviewed_at"] = datetime.now(timezone.utc).isoformat()
    payload["approved_machine_sha256"] = compute_sha256(chosen["machine_text"])
    r_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if markdown_log_path:
        with Path(markdown_log_path).open("a", encoding="utf-8") as handle:
            handle.write(
                f"\n### Decision Update: `{payload['run_id']}` -> **APPROVED** (`{chosen_id}`) by `{reviewer}`\n"
            )
    return payload


def render_markdown_log_entry(run: OptimizationRun) -> str:
    """Format a structured, Git-reviewable Markdown log section for eval_log.md."""
    lines = [
        f"\n## Run `{run.run_id}` ({run.timestamp})",
        f"- **Target:** `{run.target}` (`{run.machine_path}`)",
        f"- **Dataset:** `{run.dataset_path}` ({run.dataset_size} cases)",
        f"- **Approval Status:** `{run.approval_status}`",
        "",
        "| Rank | Candidate | Score | Contract Pass | Similarity | p95 (ms) | Tokens | Delta |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rank, cand in enumerate(run.candidates, start=1):
        delta_str = f"{cand.delta_vs_baseline:+.4f}" if not cand.is_baseline else "0.0000"
        lines.append(
            f"| {rank} | `{cand.candidate_id}` ({cand.label}) | {cand.score:.4f} | "
            f"{cand.contract_pass_rate * 100:.1f}% | {cand.similarity_score:.4f} | "
            f"{cand.latency_p95_ms:.1f} | {cand.tokens_total} | {delta_str} |"
        )

    if run.failures:
        lines.extend(["", "### Failed / Regressed Cases"])
        for fail in run.failures:
            lines.append(f"- `{fail['case_id']}` ({fail['candidate_id']}): {fail['reason']}")

    top_cand = next((c for c in run.candidates if c.candidate_id == run.recommended_candidate_id), None)
    if top_cand and top_cand.unified_diff:
        lines.extend(["", "### Proposed Diff (`machine.md`)", "```diff", top_cand.unified_diff, "```"])

    lines.append("\n---\n")
    return "\n".join(lines)


def _should_use_color(use_color: bool | None) -> bool:
    if use_color is not None:
        return use_color
    if os.environ.get("NO_COLOR") is not None:
        return False
    return True


def render_cli_report(
    run: OptimizationRun,
    markdown_log_path: str | Path | None = None,
    use_color: bool | None = None,
    as_json: bool = False,
    terminal_width: int | None = None,
) -> str:
    """
    Render evaluation/optimization results directly for CLI output (primary UI on Windows,
    available on all platforms). Adapts to terminal width using Python stdlib only.
    """
    if as_json:
        return json.dumps(run.to_dict(), indent=2, ensure_ascii=False)

    color_enabled = _should_use_color(use_color)
    width = terminal_width or shutil.get_terminal_size((100, 24)).columns
    sep = "=" * min(max(width, 60), 110)
    sub_sep = "-" * min(max(width, 60), 110)

    def _c(text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if color_enabled else text

    out: list[str] = [
        sep,
        _c(f"TAWJIḤ EVALUATION & OPTIMIZATION  |  Run: {run.run_id}", "1;36"),
        f"Target: {run.target}  |  Dataset: {run.dataset_path} ({run.dataset_size} cases)  |  Gate: {_c(run.approval_status, '1;33')}",
        sub_sep,
        f"{'Rank':<5} {'Candidate':<24} {'Score':>8} {'Contract':>9} {'p95(ms)':>9} {'Tokens':>8} {'Delta':>9}",
        sub_sep,
    ]

    for idx, cand in enumerate(run.candidates, start=1):
        delta = f"{cand.delta_vs_baseline:+.4f}" if not cand.is_baseline else "0.0000"
        if not cand.is_baseline and cand.delta_vs_baseline > 0:
            delta = _c(delta, "32")
        elif not cand.is_baseline and cand.delta_vs_baseline < 0:
            delta = _c(delta, "31")
        name = f"{cand.candidate_id[:14]}({cand.label[:7]})"
        out.append(
            f"{idx:<5} {name:<24} {cand.score:>8.4f} {cand.contract_pass_rate * 100:>8.1f}% "
            f"{cand.latency_p95_ms:>9.1f} {cand.tokens_total:>8} {delta:>9}"
        )

    if run.failures:
        out.extend([sub_sep, _c("Failed / Regressed Cases:", "1;31")])
        for fail in run.failures[:10]:
            out.append(f"  - [{fail['case_id']}] {fail['reason']}")

    top_cand = next((c for c in run.candidates if c.candidate_id == run.recommended_candidate_id), None)
    if top_cand and top_cand.unified_diff:
        out.extend([sub_sep, _c(f"Proposed Diff ({top_cand.candidate_id}):", "1;34")])
        for d_line in top_cand.unified_diff.splitlines():
            if d_line.startswith("+") and not d_line.startswith("+++"):
                out.append(_c(d_line, "32"))
            elif d_line.startswith("-") and not d_line.startswith("---"):
                out.append(_c(d_line, "31"))
            else:
                out.append(d_line)

    out.append(sub_sep)
    if run.recommended_candidate_id:
        out.append(f"Approve: tawjih approve {run.run_id} --candidate {run.recommended_candidate_id}")
        out.append(f"Reject : tawjih reject {run.run_id}")
    else:
        out.append("No candidate outperformed baseline; review candidates before approval.")
    out.append(f"Linux UI: tawjih dashboard --run {run.run_id}")
    if markdown_log_path:
        out.append(f"MD Log  : {markdown_log_path}")
    out.append(sep)
    return "\n".join(out)


def detect_linux_gui_backend(
    platform_name: str | None = None,
    importer: Callable[[str], Any] | None = None,
) -> str:
    """
    Select local offline GUI backend:
    - On Linux: prefer 'gtk' (PyGObject / gi) when available, otherwise fallback to 'tkinter'.
    - On non-Linux (e.g. Windows): return 'cli'.
    """
    plat = platform_name if platform_name is not None else sys.platform
    imp = importer or importlib.import_module

    if not plat.startswith("linux"):
        return "cli"

    try:
        gi = imp("gi")
        if hasattr(gi, "require_version"):
            gi.require_version("Gtk", "3.0")
        imp("gi.repository.Gtk")
        return "gtk"
    except Exception:
        pass

    try:
        imp("tkinter")
        return "tkinter"
    except Exception:
        return "cli"


def launch_offline_viewer(
    run_json_path: str | Path,
    markdown_log_path: str | Path | None = None,
    preferred_backend: str | None = None,
) -> str:
    """
    Launch local offline result viewer on Linux using GTK or tkinter (no browser).
    Returns the backend identifier that was launched ('gtk' or 'tkinter').
    """
    backend = preferred_backend or detect_linux_gui_backend()
    if backend not in {"gtk", "tkinter"}:
        raise RuntimeError("No GUI backend available; use CLI output instead.")

    r_path = Path(run_json_path)
    payload = json.loads(r_path.read_text(encoding="utf-8"))
    chosen_candidate_id = payload.get("recommended_candidate_id")

    summary_text = render_cli_report(
        OptimizationRun(
            run_id=payload["run_id"],
            timestamp=payload["timestamp"],
            target=payload["target"],
            machine_path=payload["machine_path"],
            dataset_path=payload["dataset_path"],
            dataset_size=payload["dataset_size"],
            approval_status=payload["approval_status"],
            recommended_candidate_id=chosen_candidate_id,
            candidates=[
                CandidateMetrics(**{k: v for k, v in c.items() if k != "case_results"})
                for c in payload.get("candidates", [])
            ],
            failures=payload.get("failures", []),
        ),
        markdown_log_path=markdown_log_path,
        use_color=False,
    )

    if backend == "gtk":
        gi_mod = importlib.import_module("gi")
        if hasattr(gi_mod, "require_version"):
            gi_mod.require_version("Gtk", "3.0")
        gtk_mod = importlib.import_module("gi.repository.Gtk")

        win = gtk_mod.Window(title=f"Tawjih Evaluation — {payload['run_id']}")
        win.set_default_size(860, 560)
        box = gtk_mod.Box(orientation=gtk_mod.Orientation.VERTICAL, spacing=8)
        win.add(box)

        scroller = gtk_mod.ScrolledWindow()
        text_view = gtk_mod.TextView()
        text_view.set_editable(False)
        text_view.set_monospace(True)
        text_view.get_buffer().set_text(summary_text)
        scroller.add(text_view)
        box.pack_start(scroller, True, True, 0)

        status_label = gtk_mod.Label(label="Status: PENDING")
        box.pack_start(status_label, False, False, 2)

        btn_box = gtk_mod.Box(orientation=gtk_mod.Orientation.HORIZONTAL, spacing=8)
        approve_btn = gtk_mod.Button(label="Approve / اعتمد")
        reject_btn = gtk_mod.Button(label="Reject / ارفض")

        def _on_approve(_btn: Any) -> None:
            if not chosen_candidate_id:
                status_label.set_text("No recommended candidate to approve.")
                return
            try:
                apply_approval_decision(
                    r_path,
                    "APPROVE",
                    candidate_id=chosen_candidate_id,
                    markdown_log_path=markdown_log_path,
                )
                gtk_mod.main_quit()
            except ValueError as exc:
                status_label.set_text(str(exc))

        def _on_reject(_btn: Any) -> None:
            try:
                apply_approval_decision(r_path, "REJECT", markdown_log_path=markdown_log_path)
                gtk_mod.main_quit()
            except ValueError as exc:
                status_label.set_text(str(exc))

        approve_btn.connect("clicked", _on_approve)
        reject_btn.connect("clicked", _on_reject)
        btn_box.pack_start(approve_btn, True, True, 0)
        btn_box.pack_start(reject_btn, True, True, 0)
        box.pack_start(btn_box, False, False, 4)

        win.connect("destroy", gtk_mod.main_quit)
        win.show_all()
        gtk_mod.main()
        return "gtk"

    import tkinter as tk
    from tkinter import scrolledtext

    root = tk.Tk()
    root.title(f"Tawjih Evaluation — {payload['run_id']}")
    root.geometry("860x560")

    txt = scrolledtext.ScrolledText(root, wrap=tk.NONE, font=("Courier", 10))
    txt.insert("1.0", summary_text)
    txt.configure(state="disabled")
    txt.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    status_var = tk.StringVar(value="Status: PENDING")
    tk.Label(root, textvariable=status_var).pack(fill=tk.X, padx=8)

    bar = tk.Frame(root)
    bar.pack(fill=tk.X, padx=8, pady=6)

    def _tk_approve() -> None:
        if not chosen_candidate_id:
            status_var.set("No recommended candidate to approve.")
            return
        try:
            apply_approval_decision(
                r_path,
                "APPROVE",
                candidate_id=chosen_candidate_id,
                markdown_log_path=markdown_log_path,
            )
            root.destroy()
        except ValueError as exc:
            status_var.set(str(exc))

    def _tk_reject() -> None:
        try:
            apply_approval_decision(r_path, "REJECT", markdown_log_path=markdown_log_path)
            root.destroy()
        except ValueError as exc:
            status_var.set(str(exc))

    tk.Button(bar, text="Approve / اعتمد", command=_tk_approve).pack(side=tk.LEFT, padx=4)
    tk.Button(bar, text="Reject / ارفض", command=_tk_reject).pack(side=tk.LEFT, padx=4)

    root.mainloop()
    return "tkinter"
  
        def _on_approve(_btn: Any) -> None:
            if not chosen_candidate_id:
                status_label.set_text("No recommended candidate to approve.")
                return
            try:
                apply_approval_decision(
                    r_path,
                    "APPROVE",
                    candidate_id=chosen_candidate_id,
                    markdown_log_path=markdown_log_path,
                )
                Gtk.main_quit()
            except ValueError as exc:
                status_label.set_text(str(exc))

        def _on_reject(_btn: Any) -> None:
            try:
                apply_approval_decision(r_path, "REJECT", markdown_log_path=markdown_log_path)
                Gtk.main_quit()
            except ValueError as exc:
                status_label.set_text(str(exc))

        approve_btn.connect("clicked", _on_approve)
        reject_btn.connect("clicked", _on_reject)
        btn_box.pack_start(approve_btn, True, True, 0)
        btn_box.pack_start(reject_btn, True, True, 0)
        box.pack_start(btn_box, False, False, 4)

        win.connect("destroy", Gtk.main_quit)
        win.show_all()
        Gtk.main()
        return "gtk"

    import tkinter as tk
    from tkinter import scrolledtext

    root = tk.Tk()
    root.title(f"Tawjih Evaluation — {payload['run_id']}")
    root.geometry("860x560")

    txt = scrolledtext.ScrolledText(root, wrap=tk.NONE, font=("Courier", 10))
    txt.insert("1.0", summary_text)
    txt.configure(state="disabled")
    txt.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    status_var = tk.StringVar(value="Status: PENDING")
    tk.Label(root, textvariable=status_var).pack(fill=tk.X, padx=8)

    bar = tk.Frame(root)
    bar.pack(fill=tk.X, padx=8, pady=6)

    def _tk_approve() -> None:
        if not chosen_candidate_id:
            status_var.set("No recommended candidate to approve.")
            return
        try:
            apply_approval_decision(
                r_path,
                "APPROVE",
                candidate_id=chosen_candidate_id,
                markdown_log_path=markdown_log_path,
            )
            root.destroy()
        except ValueError as exc:
            status_var.set(str(exc))

    def _tk_reject() -> None:
        try:
            apply_approval_decision(r_path, "REJECT", markdown_log_path=markdown_log_path)
            root.destroy()
        except ValueError as exc:
            status_var.set(str(exc))

    tk.Button(bar, text="Approve / اعتمد", command=_tk_approve).pack(side=tk.LEFT, padx=4)
    tk.Button(bar, text="Reject / ارفض", command=_tk_reject).pack(side=tk.LEFT, padx=4)
    root.mainloop()
    return "tkinter"
