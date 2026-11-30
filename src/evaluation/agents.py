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

from .datasets import AGENT_CASES, SPECIALISTS, AgentCase, load_agent_cases
from .metrics.common import Ratio
from .report import median, now, write_run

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
        "model_calls": len(metrics.model_calls) if metrics is not None else None,
        "answer": response.answer,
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
    return {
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
        "per_agent": per_agent_stats(cases, case_results, catalog),
        "per_tool": per_tool_stats(case_results),
        "latency": {
            "median_seconds": median([r.get("seconds") for r in ran]),
            "median_model_calls": median([r.get("model_calls") for r in ran]),
        },
        "case_results": case_results,
    }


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
    meta, m = payload["meta"], payload["metrics"]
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
        f"| Run errors | {m['run_errors'].fmt()} |",
        f"| Median time per request | {_seconds(payload['latency']['median_seconds'])} |",
        f"| Median model calls per request | {_number(payload['latency']['median_model_calls'])} |",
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
            f"| {r['case_id']} | {'PASS' if r['passed'] else 'FAIL'} "
            f"| {', '.join(r.get('agents_run', [])) or '—'} | {tools} "
            f"| {'; '.join(r.get('issues', [])) or '—'} |"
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
        "- `N/A (0/0)` means a metric was not applicable, not a perfect score.",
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
