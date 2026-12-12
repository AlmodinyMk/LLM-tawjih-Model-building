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
    
