"""Agent suite: routing and tool-use checks, without Ollama."""

from types import SimpleNamespace

import pytest

from src.evaluation.agents import evaluate_agents, grade, observe, render_markdown
from src.evaluation.datasets import DatasetError, AgentCase, load_agent_cases

CATALOG = {
    "search_nearby_places": ["location"],
    "generate_workout_plan": ["planning"],
    "save_workout_feedback": ["performance"],
    "organize_schedule": ["schedule"],
    "get_workout_history": ["planning", "performance"],
}


def response(steps, calls, pending=()):
    """A minimal AgentResponse: steps, per-agent tool calls, pending actions."""
    reports = {}
    for agent, tool, ok, code in calls:
        reports.setdefault(agent, []).append({"name": tool, "ok": ok, "code": code})
    return SimpleNamespace(
        steps=[SimpleNamespace(agent=a, status="completed") for a in steps],
        reports=[
            SimpleNamespace(agent=a, tools_used=items) for a, items in reports.items()
        ],
        pending_actions=[SimpleNamespace(tool_name=t) for t in pending],
        replans=0,
        seconds=12.5,
        answer="ok",
        metrics=SimpleNamespace(model_calls=[1, 2, 3]),
    )


def case(**fields):
    base = dict(
        id="C1",
        message="m",
        expected_agents=[],
        expected_tools=[],
        forbidden_tools=[],
        notes="n",
        no_specialist=False,
    )
    return AgentCase(**{**base, **fields})


def test_the_right_specialist_and_tool_pass():
    c = case(
        expected_agents=["location"],
        expected_tools=["search_nearby_places"],
        forbidden_tools=["generate_workout_plan"],
    )
    graded = grade(
        c,
        observe(
            response(["location"], [("location", "search_nearby_places", True, None)])
        ),
        CATALOG,
    )

    assert graded["passed"] and graded["issues"] == []


def test_missing_specialist_missing_tool_and_forbidden_tool_are_reported():
    c = case(
        expected_agents=["location", "planning"],
        expected_tools=["search_nearby_places", "generate_workout_plan"],
        forbidden_tools=["organize_schedule"],
    )
    observed = observe(
        response(
            ["location", "schedule"],
            [
                ("location", "search_nearby_places", True, None),
                ("schedule", "organize_schedule", True, None),
            ],
        )
    )
    graded = grade(c, observed, CATALOG)

    assert not graded["passed"]
    assert graded["missing_agents"] == ["planning"]
    assert graded["missing_tools"] == ["generate_workout_plan"]
    assert graded["forbidden_called"] == ["organize_schedule"]
    assert graded["extra_agents"] == ["schedule"]


def test_a_tool_outside_the_agent_catalog_fails_even_if_refused_by_code():
    c = case(expected_agents=["location"])
    observed = observe(
        response(
            ["location"], [("location", "generate_workout_plan", False, "not_allowed")]
        )
    )
    graded = grade(c, observed, CATALOG)

    assert graded["ownership_violations"] == ["location -> generate_workout_plan"]
    assert not graded["passed"]


def test_a_failed_but_correct_call_still_passes_and_is_listed():
    c = case(expected_agents=["performance"], expected_tools=["save_workout_feedback"])
    observed = observe(
        response(
            ["performance"],
            [("performance", "save_workout_feedback", False, "workout_not_found")],
        )
    )
    graded = grade(c, observed, CATALOG)

    assert graded["passed"]
    assert graded["failed_calls"] == [
        "performance -> save_workout_feedback (workout_not_found)"
    ]


def test_no_specialist_cases_fail_when_one_runs():
    c = case(no_specialist=True)
    assert grade(c, observe(response([], [])), CATALOG)["passed"]
    assert not grade(c, observe(response(["knowledge"], [])), CATALOG)["passed"]


def test_shared_tool_counts_for_either_owner():
    c = case(expected_tools=["get_workout_history"])
    observed = observe(
        response(["performance"], [("performance", "get_workout_history", True, None)])
    )
    assert grade(c, observed, CATALOG)["passed"]


def test_aggregate_metrics_per_agent_and_report():
    cases = [
        case(
            id="A",
            expected_agents=["location"],
            expected_tools=["search_nearby_places"],
        ),
        case(
            id="B",
            expected_agents=["planning"],
            expected_tools=["generate_workout_plan"],
        ),
        case(id="C", no_specialist=True),
    ]
    answers = {
        "A": response(["location"], [("location", "search_nearby_places", True, None)]),
        "B": response(["location"], [("location", "search_nearby_places", True, None)]),
    }

    def ask(c):
        if c.id == "C":
            raise RuntimeError("model unreachable")
        return answers[c.id]

    result = evaluate_agents(cases, ask, CATALOG)
    m = result["metrics"]

    assert (m["pass_rate"].num, m["pass_rate"].den) == (1, 3)
    assert (m["expected_tool_recall"].num, m["expected_tool_recall"].den) == (1, 2)
    assert (m["run_errors"].num, m["run_errors"].den) == (1, 3)
    assert result["per_agent"]["planning"]["expected_in"] == 1
    assert result["per_agent"]["planning"]["ran_when_expected"].num == 0
    assert result["per_agent"]["location"]["tools_used"] == {"search_nearby_places": 2}
    assert result["per_tool"]["generate_workout_plan"]["calls"] == 0
    assert result["latency"]["median_seconds"] == 12.5

    payload = {
        "meta": {
            "timestamp": "t",
            "label": "",
            "n_cases": 3,
            "agent_model": "m",
            "account": "synthetic",
            "approvals": "left pending",
        },
        **result,
    }
    report = render_markdown(payload)
    assert "| B | FAIL |" in report and "run error: RuntimeError" in report


def test_the_dataset_loads_and_matches_the_catalog():
    cases = load_agent_cases()
    assert len(cases) >= 15
    assert any(c.no_specialist for c in cases)


def test_bad_dataset_rows_are_refused(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(
        '{"id": "X", "message": "m", "expected_agents": ["wizard"], "expected_tools": [], "notes": "n"}\n',
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="unknown specialist"):
        load_agent_cases(path)
    path.write_text(
        '{"id": "X", "message": "m", "expected_agents": [], "expected_tools": ["teleport"], "notes": "n"}\n',
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="unknown tool"):
        load_agent_cases(path)
