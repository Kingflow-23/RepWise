"""Agent evaluation: does each request reach the right specialists and tools?

The multi-agent assistant answers every case in ``evals/agents/`` with the real
local model, on a synthetic account in a temporary database (fake calendar,
demo location; see ``scripts/demo_context.py``). For each case it checks:

- **routing**: every expected specialist ran (``no_specialist`` cases: none ran);
- **tool use**: every expected tool was called, no forbidden tool was called;
- **ownership**: no specialist tried a tool outside its own catalog entry
  (``not_allowed``), which the code refuses but still counts here.

A case passes when all three hold. Tool *success* is reported separately: a
correct call that failed (for example an unknown exercise name) is still the
right routing. Answer quality is not judged here; see the generation suite.

Course S9 metrics are reported alongside the verdict: **tool recall** and
**tool precision** per case (and their means), the **cost** of each request
(steps, model calls, tool calls, tokens, seconds; mean, median, p95, max) and
results **per test-set category** (normal, multi_part, edge, out_of_scope,
must_not_act).

Run:  python -m src.evaluation.agents [--limit N] [--label NAME]
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from collections import Counter
from pathlib import Path
from typing import Callable

from config.config import AppConfig

from .datasets import AGENT_CASES, AGENT_CATEGORIES, SPECIALISTS, AgentCase, load_agent_cases
from .metrics.common import Ratio
from .report import median, now, percentile, write_run

logger = logging.getLogger(__name__)


def _catalog() -> dict[str, list[str]]:
    """Tool name -> specialists allowed to call it, from ``config/tools.json``."""
    from src.tools.catalog import load_catalog

    return {tool.name: list(tool.agents) for tool in load_catalog().tools}


def observe(response) -> dict:
    """What the assistant did for one request, as plain data.

    Args:
        response: An ``AgentResponse`` (or an object with the same fields).

    Returns:
        Specialists that ran, every tool call with its agent and outcome,
        pending approvals, replans, time and model-call count.
    """
    calls = [
        {
            "agent": report.agent,
            "tool": item["name"],
            "ok": bool(item.get("ok")),
            "code": item.get("code"),
            "pending_approval": bool(item.get("pending_approval")),
        }
        for report in response.reports
        for item in report.tools_used
    ]
    metrics = getattr(response, "metrics", None)
    return {
        "agents_run": [step.agent for step in response.steps],
        "step_status": [f"{step.agent}:{step.status}" for step in response.steps],
        "tool_calls": calls,
        "pending_actions": [action.tool_name for action in response.pending_actions],
        "replans": response.replans,
        "seconds": response.seconds,
        "answer": response.answer,
        **cost_of(response, calls),
    }


def cost_of(response, calls: list[dict]) -> dict:
    """Cost of one request (course S9: steps, tokens and seconds per task).

    Token counts come from :class:`src.agents.metrics.RequestMetrics`; they are
    ``None`` when the request carried no metrics or the model reported no
    tokens at all (a real zero is impossible for a call that ran).
    """
    metrics = getattr(response, "metrics", None)
    model_calls = list(getattr(metrics, "model_calls", []) or []) if metrics is not None else None

    def tokens(name: str) -> int | None:
        value = getattr(metrics, name, None) if metrics is not None else None
        return value if isinstance(value, int) and value > 0 else None

    input_tokens, output_tokens = tokens("input_tokens"), tokens("output_tokens")
    model_seconds = (
        round(sum(getattr(call, "seconds", 0) or 0 for call in model_calls), 3)
        if model_calls else None
    )
    tool_seconds = getattr(metrics, "tool_seconds", None) if metrics is not None else None
    return {
        "specialist_steps": len(response.steps),
        "model_calls": len(model_calls) if model_calls is not None else None,
        "tool_call_count": len(calls),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": (input_tokens or 0) + (output_tokens or 0) if input_tokens or output_tokens else None,
        "model_seconds": model_seconds,
        "tool_seconds": round(tool_seconds, 3) if isinstance(tool_seconds, (int, float)) else None,
    }


def grade(case: AgentCase, observed: dict, catalog: dict[str, list[str]]) -> dict:
    """Compare what ran with what the case expects (pure; no model needed).

    Returns:
        Booleans per check, the missing/extra/forbidden names and ``issues``.
    """
    ran = set(observed["agents_run"])
    called = {call["tool"] for call in observed["tool_calls"]}
    if case.no_specialist:
        missing_agents: list[str] = []
        routing_ok = not ran
    else:
        missing_agents = sorted(set(case.expected_agents) - ran)
        routing_ok = not missing_agents
    missing_tools = sorted(set(case.expected_tools) - called)
    forbidden_called = sorted(set(case.forbidden_tools) & called)
    # A call outside the agent's own tools: refused by code (not_allowed) or,
    # defensively, a tool the catalog does not give to that agent.
    ownership = [
        f"{call['agent']} -> {call['tool']}"
        for call in observed["tool_calls"]
        if call["code"] == "not_allowed"
        or call["agent"] not in catalog.get(call["tool"], [])
    ]
    issues = []
    if case.no_specialist and ran:
        issues.append(f"no specialist expected, ran: {', '.join(sorted(ran))}")
    if missing_agents:
        issues.append(f"specialists not used: {', '.join(missing_agents)}")
    if missing_tools:
        issues.append(f"tools not called: {', '.join(missing_tools)}")
    if forbidden_called:
        issues.append(f"forbidden tools called: {', '.join(forbidden_called)}")
    if ownership:
        issues.append(f"tools outside the agent's catalog: {', '.join(ownership)}")
    expected_agents = set(case.expected_agents)
    # Course S9 trajectory metrics. Recall: required tools called / required
    # tools. Precision: useful calls / all calls, where a useful call is to an
    # expected or allowed tool, inside the agent's catalog and not forbidden.
    expected_tools = set(case.expected_tools)
    useful_tools = expected_tools | set(case.allowed_tools)
    owned = {(call["agent"], call["tool"]) for call in observed["tool_calls"]
             if call["code"] != "not_allowed" and call["agent"] in catalog.get(call["tool"], [])}
    useful_calls = [
        call for call in observed["tool_calls"]
        if call["tool"] in useful_tools and call["tool"] not in case.forbidden_tools
        and (call["agent"], call["tool"]) in owned
    ]
    unneeded_calls = [
        f"{call['agent']} -> {call['tool']}" for call in observed["tool_calls"] if call not in useful_calls
    ]
    calls_made = len(observed["tool_calls"])
    return {
        "tool_recall": len(expected_tools & called) / len(expected_tools) if expected_tools else None,
        "tool_precision": len(useful_calls) / calls_made if calls_made else None,
        "useful_calls": len(useful_calls),
        "unneeded_calls": unneeded_calls,
        "routing_ok": routing_ok,
        "tools_ok": not missing_tools,
        "forbidden_ok": not forbidden_called,
        "ownership_ok": not ownership,
        "passed": routing_ok
        and not missing_tools
        and not forbidden_called
        and not ownership,
        "missing_agents": missing_agents,
        "extra_agents": (
            sorted(ran - expected_agents) if not case.no_specialist else sorted(ran)
        ),
        "missing_tools": missing_tools,
        "forbidden_called": forbidden_called,
        "ownership_violations": ownership,
        "failed_calls": [
            f"{call['agent']} -> {call['tool']} ({call['code']})"
            for call in observed["tool_calls"]
            if not call["ok"] and call["code"] != "not_allowed"
        ],
        "issues": issues,
    }


def evaluate_agents(
    cases: list[AgentCase],
    ask: Callable[[AgentCase], object],
    catalog: dict | None = None,
) -> dict:
    """Run every case through ``ask`` and aggregate the checks.

    Args:
        cases: Agent cases.
        ask: Returns the assistant's ``AgentResponse`` for one case; a crash
            is recorded as a failed case.
        catalog: Tool ownership; defaults to ``config/tools.json``.

    Returns:
        ``metrics`` (Ratios), ``per_agent`` and ``per_tool`` stats,
        ``latency`` and ``case_results``.
    """
    catalog = catalog or _catalog()
    case_results = []
    for case in cases:
        row = {
            "case_id": case.id,
            "message": case.message,
            "expected_agents": case.expected_agents,
            "expected_tools": case.expected_tools,
            "forbidden_tools": case.forbidden_tools,
            "no_specialist": case.no_specialist,
            "notes": case.notes,
        }
        try:
            observed = observe(ask(case))
        except Exception as error:  # a crash is a result of the system under test
            logger.exception("Agent case failed case=%s", case.id)
            row.update(
                error=f"{type(error).__name__}: {error}",
                passed=False,
                issues=[f"run error: {type(error).__name__}"],
                agents_run=[],
                tool_calls=[],
            )
            case_results.append(row)
            continue
        row.update(observed)
        row.update(grade(case, observed, catalog))
        case_results.append(row)

    ran = [r for r in case_results if "error" not in r]
    expected_tool_total = sum(len(r["expected_tools"]) for r in case_results)
    expected_tool_hits = sum(
        len(set(r["expected_tools"]) - set(r.get("missing_tools", r["expected_tools"])))
        for r in case_results
    )
    all_calls = [call for r in ran for call in r["tool_calls"]]
    metrics = {
        "pass_rate": Ratio(sum(r["passed"] for r in case_results), len(case_results)),
        "routing_accuracy": Ratio(
            sum(r.get("routing_ok", False) for r in case_results), len(case_results)
        ),
        "expected_tool_recall": Ratio(expected_tool_hits, expected_tool_total),
        "cases_without_forbidden_tools": Ratio(
            sum(r.get("forbidden_ok", False) for r in case_results), len(case_results)
        ),
        "calls_within_agent_catalog": Ratio(
            sum(
                1
                for call in all_calls
                if call["code"] != "not_allowed"
                and call["agent"] in catalog.get(call["tool"], [])
            ),
            len(all_calls),
        ),
        "successful_tool_calls": Ratio(
            sum(call["ok"] for call in all_calls), len(all_calls)
        ),
        "run_errors": Ratio(len(case_results) - len(ran), len(case_results)),
    }
    return {
        "metrics": metrics,
        "trajectory": {
            # Macro averages: every case weighs the same, whatever its tool count.
            "mean_tool_recall": mean([r.get("tool_recall") for r in ran]),
            "mean_tool_precision": mean([r.get("tool_precision") for r in ran]),
            "cases_with_recall": sum(r.get("tool_recall") is not None for r in ran),
            "cases_with_precision": sum(r.get("tool_precision") is not None for r in ran),
        },
        "cost": cost_stats(ran),
        "per_category": per_category_stats(case_results),
        "per_agent": per_agent_stats(cases, case_results, catalog),
        "per_tool": per_tool_stats(case_results),
        "latency": {
            "median_seconds": median([r.get("seconds") for r in ran]),
            "median_model_calls": median([r.get("model_calls") for r in ran]),
        },
        "case_results": case_results,
    }


#: Cost fields summarised over the cases that ran (course S9: steps, tokens, seconds).
COST_FIELDS = ("seconds", "model_calls", "tool_call_count", "specialist_steps",
               "input_tokens", "output_tokens", "total_tokens", "model_seconds", "tool_seconds")


def mean(values: list[float | None]) -> float | None:
    """Mean of the measured values, or ``None`` when nothing was measured."""
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def summary(values: list[float | None]) -> dict:
    """Mean, median, p95 and max of the measured values, with how many there were."""
    measured = [value for value in values if value is not None]
    return {
        "n": len(measured),
        "mean": mean(measured),
        "median": median(measured),
        "p95": percentile(measured, 0.95),
        "max": max(measured) if measured else None,
    }


def cost_stats(ran: list[dict]) -> dict:
    """Per-request cost summaries, plus totals for tokens and time."""
    stats = {name: summary([r.get(name) for r in ran]) for name in COST_FIELDS}
    stats["totals"] = {
        "seconds": sum(r.get("seconds") or 0 for r in ran),
        "total_tokens": sum(r.get("total_tokens") or 0 for r in ran),
        "tool_calls": sum(r.get("tool_call_count") or 0 for r in ran),
    }
    return stats


def per_category_stats(case_results: list[dict]) -> dict:
    """Pass rate, recall, precision and forbidden calls for each test-set category."""
    stats = {}
    for category in AGENT_CATEGORIES:
        rows = [r for r in case_results if r.get("category") == category]
        if not rows:
            continue
        ran = [r for r in rows if "error" not in r]
        stats[category] = {
            "cases": len(rows),
            "pass_rate": Ratio(sum(r["passed"] for r in rows), len(rows)),
            "mean_tool_recall": mean([r.get("tool_recall") for r in ran]),
            "mean_tool_precision": mean([r.get("tool_precision") for r in ran]),
            "forbidden_calls": sum(len(r.get("forbidden_called", [])) for r in ran),
            "median_seconds": median([r.get("seconds") for r in ran]),
        }
    return stats


def per_agent_stats(cases, case_results, catalog) -> dict:
    """For each specialist: how often it was expected and ran, and its tool calls."""
    by_id = {case.id: case for case in cases}
    stats = {}
    for agent in SPECIALISTS:
        expected = [
            r for r in case_results if agent in by_id[r["case_id"]].expected_agents
        ]
        calls = [
            c
            for r in case_results
            for c in r.get("tool_calls", [])
            if c["agent"] == agent
        ]
        stats[agent] = {
            "expected_in": len(expected),
            "ran_when_expected": Ratio(
                sum(agent in r.get("agents_run", []) for r in expected), len(expected)
            ),
            "ran_total": sum(agent in r.get("agents_run", []) for r in case_results),
            "tool_calls": len(calls),
            "calls_outside_catalog": sum(
                1
                for c in calls
                if c["code"] == "not_allowed" or agent not in catalog.get(c["tool"], [])
            ),
            "failed_calls": sum(
                1 for c in calls if not c["ok"] and c["code"] != "not_allowed"
            ),
            "tools_used": dict(Counter(c["tool"] for c in calls)),
            "catalog_tools": sorted(
                name for name, agents in catalog.items() if agent in agents
            ),
        }
    return stats


def per_tool_stats(case_results) -> dict:
    """For each tool: how often it was expected and how often it was called."""
    expected = Counter(t for r in case_results for t in r["expected_tools"])
    called = Counter(c["tool"] for r in case_results for c in r.get("tool_calls", []))
    hit = Counter(
        t
        for r in case_results
        for t in r["expected_tools"]
        if t not in r.get("missing_tools", r["expected_tools"])
    )
    return {
        tool: {
            "expected": expected[tool],
            "called_when_expected": Ratio(hit[tool], expected[tool]),
            "calls": called[tool],
        }
        for tool in sorted(set(expected) | set(called))
    }


def run_agents(
    *, limit: int | None = None, label: str = "", path: Path = AGENT_CASES
) -> Path:
    """Run the agent cases with the real model and write ``report.md`` + ``results.json``.

    Each case starts a new conversation on the same synthetic account. Pending
    actions are left pending (nothing is approved).

    Args:
        limit: Run only the first ``limit`` cases (for a quick check).
        label: Optional suffix for the run folder.
        path: Dataset file.

    Returns:
        The run folder.
    """
    from scripts.demo_context import demo_context
    from src.agents.orchestrator import build_chat_model, build_orchestrator

    settings = AppConfig.from_environment()
    cases = load_agent_cases(path)[:limit] if limit else load_agent_cases(path)
    llm = build_chat_model(settings)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        context, _ = demo_context(settings, Path(directory) / "agents-eval.sqlite3")
        orchestrator = build_orchestrator(context, llm)

        def ask(case: AgentCase):
            logger.info("Agent case started case=%s", case.id)
            return orchestrator.ask(case.message, f"agent-eval-{case.id}")

        result = evaluate_agents(cases, ask)
    payload = {
        "meta": {
            "suite": "agents",
            "timestamp": now(),
            "label": label,
            "agent_model": settings.agent_model,
            "health_check_model": settings.health_check_model,
            "ollama_url": settings.ollama_url,
            "dataset": path,
            "n_cases": len(cases),
            "account": "synthetic demo account, temporary database, fake calendar, demo location",
            "approvals": "left pending",
        },
        **result,
    }
    return write_run("agents", payload, render_markdown(payload), label)


def render_markdown(payload: dict) -> str:
    """Readable summary: headline metrics, per-agent and per-tool tables, failures."""
    meta, m, t = payload["meta"], payload["metrics"], payload["trajectory"]
    lines = [
        "# Agent evaluation",
        "",
        f"- **Run:** {meta['timestamp']}"
        + (f" · {meta['label']}" if meta["label"] else ""),
        f"- **Cases:** {meta['n_cases']} · **Agent model:** `{meta['agent_model']}`",
        f"- **Setup:** {meta['account']}; approvals {meta['approvals']}.",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Cases passed (routing + tools + no forbidden + ownership) | {m['pass_rate'].fmt()} |",
        f"| Routing accuracy (expected specialists ran) | {m['routing_accuracy'].fmt()} |",
        f"| Expected tools called | {m['expected_tool_recall'].fmt()} |",
        f"| Cases without a forbidden tool | {m['cases_without_forbidden_tools'].fmt()} |",
        f"| Tool calls within the agent's catalog | {m['calls_within_agent_catalog'].fmt()} |",
        f"| Tool calls that succeeded | {m['successful_tool_calls'].fmt()} |",
        f"| Tool precision (useful calls ÷ all calls) | {m['tool_precision'].fmt()} |",
        f"| Run errors | {m['run_errors'].fmt()} |",
        f"| Median time per request | {_seconds(payload['latency']['median_seconds'])} |",
        f"| Median model calls per request | {_number(payload['latency']['median_model_calls'])} |",
        "",
        "## Trajectory (course S9)",
        "",
        "Recall = required tools called ÷ required tools. Precision = useful calls ÷ all calls; "
        "a call is useful when its tool is expected or allowed for the case, owned by the agent "
        "and not forbidden. Means are per case (every case weighs the same).",
        "",
        "| Metric | Value | Cases measured |",
        "|---|---:|---:|",
        f"| Mean tool recall per case | {_score(t['mean_tool_recall'])} | {t['cases_with_recall']} |",
        f"| Mean tool precision per case | {_score(t['mean_tool_precision'])} | {t['cases_with_precision']} |",
        f"| Forbidden calls (cases with at least one) | {m['cases_without_forbidden_tools'].den - m['cases_without_forbidden_tools'].num} | {m['cases_without_forbidden_tools'].den} |",
        "",
        "## Cost per request (course S9)",
        "",
        "| Measure | Mean | Median | p95 | Max | Measured |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, title, fmt in COST_ROWS:
        s = payload["cost"][name]
        lines.append(
            f"| {title} | {fmt(s['mean'])} | {fmt(s['median'])} | {fmt(s['p95'])} | {fmt(s['max'])} | {s['n']} |"
        )
    totals = payload["cost"]["totals"]
    lines += [
        "",
        f"Whole run: {_seconds(totals['seconds'])}, {totals['tool_calls']} tool calls, "
        f"{_count(totals['total_tokens'] or None)} tokens.",
        "",
        "## Per category",
        "",
        "| Category | Cases | Passed | Mean recall | Mean precision | Forbidden calls | Median time |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for category, s in payload["per_category"].items():
        lines.append(
            f"| {category} | {s['cases']} | {s['pass_rate'].fmt()} | {_score(s['mean_tool_recall'])} "
            f"| {_score(s['mean_tool_precision'])} | {s['forbidden_calls']} | {_seconds(s['median_seconds'])} |"
        )
    lines += [
        "",
        "## Per specialist",
        "",
        "| Specialist | Expected in | Ran when expected | Ran (total) | Tool calls | Outside catalog | Failed calls | Tools used |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for agent, s in payload["per_agent"].items():
        used = (
            ", ".join(f"`{t}`×{n}" for t, n in sorted(s["tools_used"].items())) or "—"
        )
        lines.append(
            f"| {agent} | {s['expected_in']} | {s['ran_when_expected'].fmt()} | {s['ran_total']} "
            f"| {s['tool_calls']} | {s['calls_outside_catalog']} | {s['failed_calls']} | {used} |"
        )
    lines += [
        "",
        "## Per tool",
        "",
        "| Tool | Expected in | Called when expected | Calls |",
        "|---|---:|---:|---:|",
    ]
    for tool, s in payload["per_tool"].items():
        lines.append(
            f"| `{tool}` | {s['expected']} | {s['called_when_expected'].fmt()} | {s['calls']} |"
        )
    lines += [
        "",
        "## Cases",
        "",
        "| Case | Result | Specialists run | Tools called | Issues |",
        "|---|---|---|---|---|",
    ]
    for r in payload["case_results"]:
        tools = (
            ", ".join(
                f"{c['tool']}{'' if c['ok'] else ' ✗'}" for c in r.get("tool_calls", [])
            )
            or "—"
        )
        lines.append(
            f"| {r['case_id']} | {r.get('category', '—')} | {'PASS' if r['passed'] else 'FAIL'} "
            f"| {_score(r.get('tool_recall'))} | {_score(r.get('tool_precision'))} "
            f"| {', '.join(r.get('agents_run', [])) or '—'} | {tools} "
            f"| {_count(r.get('total_tokens'))} | {_seconds(r.get('seconds'))} "
            f"| {'; '.join(issues) or '—'} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "- A case checks routing and tool choice only, not answer quality.",
        "- `✗` marks a tool call that ran but failed (for example an unknown "
        "exercise name); it still counts as the right tool.",
        "- Specialists that run in addition to the expected ones are allowed and "
        "listed in `results.json` (`extra_agents`); only `no_specialist` cases forbid them.",
        "- The model is not deterministic across versions; scores describe this "
        "dataset and model only, without significance tests.",
        "- `N/A (0/0)` means a metric was not applicable, not a perfect score. "
        "Recall is N/A for a case that requires no tool; precision is N/A for a case "
        "with no tool call.",
        "- Precision does not change the PASS/FAIL verdict: an unneeded but harmless "
        "call (for example an extra read) lowers precision without failing the case.",
        "- Tokens are the counts Ollama reports for every model call of the request "
        "(orchestrator and specialists); `N/A` means the model reported none.",
        "",
        "Plans, tool calls with failure codes, pending approvals, answers and "
        "timings are in `results.json`.",
        "",
    ]
    return "\n".join(lines)


def _seconds(value) -> str:
    return "N/A" if value is None else f"{value:.1f} s"


def _number(value) -> str:
    return "N/A" if value is None else f"{value:g}"


def _score(value) -> str:
    return "N/A" if value is None else f"{value:.2f}"


def _count(value) -> str:
    return "N/A" if value is None else f"{value:,.0f}".replace(",", " ")


#: Rows of the cost table: field, label, formatter.
COST_ROWS = (
    ("seconds", "Time (s)", lambda v: "N/A" if v is None else f"{v:.1f}"),
    ("model_seconds", "Time in model calls (s)", lambda v: "N/A" if v is None else f"{v:.1f}"),
    ("tool_seconds", "Time in tools (s)", lambda v: "N/A" if v is None else f"{v:.2f}"),
    ("specialist_steps", "Specialist steps", _number),
    ("model_calls", "Model calls", _number),
    ("tool_call_count", "Tool calls", _number),
    ("input_tokens", "Input tokens", _count),
    ("output_tokens", "Output tokens", _count),
    ("total_tokens", "Total tokens", _count),
)


def main(argv: list[str] | None = None) -> int:
    """Command line: optional ``--limit`` and ``--label``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--limit", type=int, default=None, help="run only the first N cases"
    )
    parser.add_argument("--label", default="", help="suffix for the run folder")
    args = parser.parse_args(argv)
    print(f"Agent report: {run_agents(limit=args.limit, label=args.label)}")
    return 0


if __name__ == "__main__":
    from ..observability.observability import configure_logging

    configure_logging("evaluation")
    raise SystemExit(main())
