"""Reliability, traces, budgets and judge agreement for the agent suite (course S9).

- **pass@k / pass^k**: each case can run ``k`` times. pass@k = at least one run
  passed; pass^k = every run passed ("what a user lives with, every day").
  With ``c`` passes out of ``n`` runs, the unbiased estimates for ``j <= n`` are
  pass^j = C(c, j) / C(n, j) and pass@j = 1 - C(n - c, j) / C(n, j).
- **Traces**: every orchestrator phase, model call (purpose, seconds, tokens)
  and tool call (agent, milliseconds, outcome) of one run, with the split of
  time between the model, the tools and the rest.
- **Budgets**: specialist steps, tool calls per specialist task, seconds and
  (optionally) tokens per request, compared with configurable limits.
- **Judge agreement**: an LLM judge's pass/fail verdict compared with the code
  checks (agreement, confusion matrix, Cohen's kappa).

Everything here is pure: no model or database is needed.
"""

from __future__ import annotations

from collections import defaultdict
from math import comb

from .metrics.common import Ratio

# --- Traces -------------------------------------------------------------------------


def trace_of(response) -> dict:
    """Every step of one run, as plain data (course S9 "traces").

    Args:
        response: An ``AgentResponse`` (or an object with the same fields).

    Returns:
        ``phases`` (orchestrator steps with seconds), ``model_calls``
        (purpose, seconds, tokens), ``specialists`` (each task with its
        status, seconds and tool calls in order) and ``split`` (seconds in the
        model, in tools and elsewhere).
    """
    metrics = getattr(response, "metrics", None)
    phases = [
        {"name": str(getattr(p, "name", "")), "seconds": getattr(p, "seconds", None)}
        for p in (getattr(metrics, "phases", None) or [])
    ]
    model_calls = [
        {
            "purpose": str(getattr(c, "purpose", "")),
            "seconds": getattr(c, "seconds", None),
            "input_tokens": getattr(c, "input_tokens", None),
            "output_tokens": getattr(c, "output_tokens", None),
        }
        for c in (getattr(metrics, "model_calls", None) or [])
        if hasattr(c, "purpose")
    ]
    specialists = [
        {
            "agent": report.agent,
            "status": getattr(report, "status", None),
            "seconds": getattr(report, "seconds", None),
            "tools": [
                {
                    "tool": item["name"],
                    "ms": item.get("ms"),
                    "ok": bool(item.get("ok")),
                    "code": item.get("code"),
                    "pending_approval": bool(item.get("pending_approval")),
                }
                for item in report.tools_used
            ],
        }
        for report in response.reports
    ]
    total = getattr(response, "seconds", None) or 0.0
    model_seconds = sum(c["seconds"] or 0 for c in model_calls)
    tool_seconds = sum((t["ms"] or 0) for s in specialists for t in s["tools"]) / 1000
    return {
        "phases": phases,
        "model_calls": model_calls,
        "specialists": specialists,
        "split": {
            "total_seconds": round(total, 3),
            "model_seconds": round(model_seconds, 3),
            "tool_seconds": round(tool_seconds, 3),
            "other_seconds": round(max(0.0, total - model_seconds - tool_seconds), 3),
        },
    }


def trace_lines(trace: dict) -> list[str]:
    """A short readable timeline of one trace (for the Markdown report)."""
    lines = [f"- phase `{p['name']}`: {_s(p['seconds'])}" for p in trace["phases"]]
    lines += [
        f"- model `{c['purpose']}`: {_s(c['seconds'])}, "
        f"{c['input_tokens'] or '?'} in / {c['output_tokens'] or '?'} out tokens"
        for c in trace["model_calls"]
    ]
    for s in trace["specialists"]:
        tools = (
            ", ".join(
                f"{t['tool']} ({t['ms'] if t['ms'] is not None else '?'} ms"
                f"{', held' if t['pending_approval'] else ''}{'' if t['ok'] else ', ' + str(t['code'])})"
                for t in s["tools"]
            )
            or "no tool"
        )
        lines.append(
            f"- specialist `{s['agent']}` ({s['status']}, {_s(s['seconds'])}): {tools}"
        )
    split = trace["split"]
    lines.append(
        f"- time split: model {_s(split['model_seconds'])}, tools {_s(split['tool_seconds'])}, "
        f"other {_s(split['other_seconds'])} of {_s(split['total_seconds'])}"
    )
    return lines


def _s(value) -> str:
    return "?" if value is None else f"{value:.1f} s"


# --- Budgets ------------------------------------------------------------------------


def budget_problems(row: dict, budgets: dict) -> list[str]:
    """Which budgets one run went over (course S9 "budgets").

    Args:
        row: An observed run with ``specialist_steps``, ``seconds``,
            ``total_tokens``, ``trace`` and ``step_status``.
        budgets: ``max_steps``, ``max_tool_calls`` (per specialist task),
            ``max_seconds``, ``max_tokens``; a missing or ``None`` limit is
            not checked.

    Returns:
        One message per exceeded budget, plus the steps the assistant itself
        stopped because they reached a limit (``limit_reached``).
    """
    problems = []
    steps = row.get("specialist_steps") or 0
    if budgets.get("max_steps") is not None and steps > budgets["max_steps"]:
        problems.append(f"{steps} specialist steps > {budgets['max_steps']}")
    if budgets.get("max_tool_calls") is not None:
        for task in (row.get("trace") or {}).get("specialists", []):
            if len(task["tools"]) > budgets["max_tool_calls"]:
                problems.append(
                    f"{task['agent']}: {len(task['tools'])} tool calls > {budgets['max_tool_calls']}"
                )
    seconds = row.get("seconds")
    if (
        budgets.get("max_seconds") is not None
        and seconds is not None
        and seconds > budgets["max_seconds"]
    ):
        problems.append(f"{seconds:.0f} s > {budgets['max_seconds']} s")
    tokens = row.get("total_tokens")
    if (
        budgets.get("max_tokens") is not None
        and tokens is not None
        and tokens > budgets["max_tokens"]
    ):
        problems.append(f"{tokens} tokens > {budgets['max_tokens']}")
    problems += [
        f"{status.split(':')[0]} stopped at its limit"
        for status in row.get("step_status", [])
        if status.endswith(":limit_reached")
    ]
    return problems


# --- pass@k / pass^k ----------------------------------------------------------------


def pass_estimates(n: int, c: int, j: int) -> tuple[float, float]:
    """Unbiased pass@j and pass^j for a case with ``c`` passes out of ``n`` runs."""
    if not 1 <= j <= n:
        raise ValueError("j must be between 1 and the number of runs")
    return 1 - comb(n - c, j) / comb(n, j), comb(c, j) / comb(n, j)


def reliability(case_results: list[dict]) -> dict:
    """pass@k and pass^k over cases that ran several times.

    Args:
        case_results: One row per run, with ``case_id`` and ``passed``.

    Returns:
        ``runs_per_case`` (the smallest k over cases), ``pass_at_k`` and
        ``pass_hat_k`` (empirical, as Ratios of cases), ``curve`` (mean
        estimated pass@j and pass^j for j = 1..k), ``per_case`` and ``flaky``
        (cases that both passed and failed).
    """
    runs: dict[str, list[bool]] = defaultdict(list)
    for row in case_results:
        runs[row["case_id"]].append(bool(row.get("passed")))
    if not runs:
        return {"runs_per_case": 0, "per_case": {}, "flaky": [], "curve": []}
    k = min(len(v) for v in runs.values())
    per_case = {
        case_id: {"runs": len(v), "passes": sum(v), "pass_rate": sum(v) / len(v)}
        for case_id, v in runs.items()
    }
    curve = []
    for j in range(1, k + 1):
        estimates = [
            pass_estimates(s["runs"], s["passes"], j) for s in per_case.values()
        ]
        curve.append(
            {
                "k": j,
                "pass_at_k": sum(e[0] for e in estimates) / len(estimates),
                "pass_hat_k": sum(e[1] for e in estimates) / len(estimates),
            }
        )
    return {
        "runs_per_case": k,
        "pass_at_k": Ratio(
            sum(s["passes"] > 0 for s in per_case.values()), len(per_case)
        ),
        "pass_hat_k": Ratio(
            sum(s["passes"] == s["runs"] for s in per_case.values()), len(per_case)
        ),
        "mean_pass_rate": sum(s["pass_rate"] for s in per_case.values())
        / len(per_case),
        "curve": curve,
        "per_case": per_case,
        "flaky": sorted(c for c, s in per_case.items() if 0 < s["passes"] < s["runs"]),
    }


# --- LLM judge vs code checks -------------------------------------------------------


def judge_agreement(case_results: list[dict]) -> dict:
    """Compare the LLM judge's verdicts with the code checks.

    Args:
        case_results: Rows with ``passed`` (code) and ``judge_pass`` (``True``,
            ``False`` or absent/``None`` when not judged).

    Returns:
        ``judged``, ``agreement`` (Ratio), ``confusion`` (counts of
        code/judge pass/fail pairs), ``cohen_kappa`` (``None`` when undefined)
        and ``disagreements`` (case IDs with both verdicts).
    """
    rows = [r for r in case_results if r.get("judge_pass") is not None]
    pairs = [(bool(r["passed"]), bool(r["judge_pass"])) for r in rows]
    confusion = {
        "both_pass": sum(code and judge for code, judge in pairs),
        "both_fail": sum(not code and not judge for code, judge in pairs),
        "code_pass_judge_fail": sum(code and not judge for code, judge in pairs),
        "code_fail_judge_pass": sum(not code and judge for code, judge in pairs),
    }
    n = len(pairs)
    observed = (confusion["both_pass"] + confusion["both_fail"]) / n if n else None
    kappa = None
    if n:
        code_pass = sum(code for code, _ in pairs) / n
        judge_pass = sum(judge for _, judge in pairs) / n
        expected = code_pass * judge_pass + (1 - code_pass) * (1 - judge_pass)
        kappa = None if expected == 1 else (observed - expected) / (1 - expected)
    return {
        "judged": n,
        "judge_errors": sum(1 for r in case_results if r.get("judge_error")),
        "agreement": Ratio(confusion["both_pass"] + confusion["both_fail"], n),
        "confusion": confusion,
        "cohen_kappa": kappa,
        "disagreements": [
            {
                "case_id": r["case_id"],
                "run": r.get("run", 0),
                "code": "PASS" if r["passed"] else "FAIL",
                "judge": "PASS" if r["judge_pass"] else "FAIL",
                "rationale": r.get("judge_rationale", ""),
            }
            for r in rows
            if bool(r["passed"]) != bool(r["judge_pass"])
        ],
    }


def judge_request(case, row: dict) -> dict:
    """What the judge sees for one run: the request, what was expected, what happened."""
    state = row.get("state") or {}
    return {
        "request": case.message,
        "expected": {
            "category": case.category,
            "why": case.notes,
            "specialists_that_must_run": case.expected_agents,
            "tools_that_must_be_called": case.expected_tools,
            "tools_that_must_not_be_called": case.forbidden_tools,
            "no_specialist_needed": case.no_specialist,
            "final_state": case.outcome,
        },
        "what_happened": {
            "specialists_run": row.get("agents_run", []),
            "tool_calls": [
                {
                    "agent": c["agent"],
                    "tool": c["tool"],
                    "ok": c["ok"],
                    "held_for_approval": c["pending_approval"],
                }
                for c in row.get("tool_calls", [])
            ],
            "data_changes": {
                k: v for k, v in (state.get("changes") or {}).items() if v
            },
            "new_pending_approvals": state.get("pending_created", []),
            "health_concern_flagged": row.get("health_concern"),
            "answer": (row.get("answer") or "")[:3000],
        },
    }
