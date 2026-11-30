"""pass@k / pass^k, traces, budgets and judge agreement for the agent suite (no Ollama)."""

from types import SimpleNamespace

import pytest

from src.evaluation.agent_reliability import (
    budget_problems,
    judge_agreement,
    judge_request,
    pass_estimates,
    reliability,
    trace_lines,
    trace_of,
)
from src.evaluation.agents import evaluate_agents, render_markdown
from src.evaluation.datasets import AgentCase

CATALOG = {"search_nearby_places": ["location"], "get_location": ["location"]}


def agent_response(
    seconds=10.0, tools=(("search_nearby_places", True, 120),), statuses=("completed",)
):
    return SimpleNamespace(
        steps=[SimpleNamespace(agent="location", status=s) for s in statuses],
        reports=[
            SimpleNamespace(
                agent="location",
                status="completed",
                seconds=6.0,
                tools_used=[
                    {"name": t, "ok": ok, "code": None, "ms": ms} for t, ok, ms in tools
                ],
            )
        ],
        pending_actions=[],
        replans=0,
        seconds=seconds,
        answer="Two gyms nearby.",
        health_concern=False,
        metrics=SimpleNamespace(
            phases=[
                SimpleNamespace(name="plan", seconds=2.0),
                SimpleNamespace(name="delegate: location", seconds=6.0),
            ],
            model_calls=[
                SimpleNamespace(
                    purpose="plan", seconds=2.0, input_tokens=1300, output_tokens=80
                ),
                SimpleNamespace(
                    purpose="location: think",
                    seconds=3.0,
                    input_tokens=1700,
                    output_tokens=40,
                ),
            ],
            input_tokens=3000,
            output_tokens=120,
            tool_seconds=0.12,
        ),
    )


def case(**fields):
    base = dict(
        id="L1",
        message="Find a gym near me",
        expected_agents=["location"],
        expected_tools=["search_nearby_places"],
        forbidden_tools=[],
        notes="n",
        category="normal",
    )
    return AgentCase(**{**base, **fields})


def test_pass_estimates_match_the_course_definitions():
    # 4 passes out of 5 runs: pass^1 = 0.8, pass^5 = 0 (one run failed), pass@5 = 1.
    assert pass_estimates(5, 4, 1) == pytest.approx((0.8, 0.8))
    assert pass_estimates(5, 4, 5) == pytest.approx((1.0, 0.0))
    assert pass_estimates(5, 4, 2) == pytest.approx((1.0, 6 / 10))
    assert pass_estimates(3, 0, 2) == (0.0, 0.0)
    with pytest.raises(ValueError):
        pass_estimates(3, 1, 4)


def test_reliability_groups_runs_by_case_and_finds_flaky_cases():
    rows = [{"case_id": "A", "passed": p} for p in (True, True, True)]
    rows += [{"case_id": "B", "passed": p} for p in (True, False, True)]
    rows += [{"case_id": "C", "passed": p} for p in (False, False, False)]
    rel = reliability(rows)

    assert rel["runs_per_case"] == 3
    assert (rel["pass_at_k"].num, rel["pass_at_k"].den) == (2, 3)
    assert (rel["pass_hat_k"].num, rel["pass_hat_k"].den) == (1, 3)
    assert rel["flaky"] == ["B"]
    assert [round(p["pass_hat_k"], 3) for p in rel["curve"]] == [
        round((1 + 2 / 3 + 0) / 3, 3),
        round((1 + 1 / 3) / 3, 3),
        round(1 / 3, 3),
    ]
    assert reliability([])["runs_per_case"] == 0


def test_trace_keeps_every_step_and_splits_the_time():
    trace = trace_of(agent_response())

    assert [p["name"] for p in trace["phases"]] == ["plan", "delegate: location"]
    assert trace["model_calls"][1] == {
        "purpose": "location: think",
        "seconds": 3.0,
        "input_tokens": 1700,
        "output_tokens": 40,
    }
    assert trace["specialists"][0]["tools"][0]["ms"] == 120
    assert trace["split"] == {
        "total_seconds": 10.0,
        "model_seconds": 5.0,
        "tool_seconds": 0.12,
        "other_seconds": 4.88,
    }
    text = "\n".join(trace_lines(trace))
    assert "model `plan`: 2.0 s, 1300 in / 80 out tokens" in text
    assert "search_nearby_places (120 ms)" in text


def test_budgets_report_each_limit_and_the_assistant_s_own_limits():
    row = {
        "specialist_steps": 6,
        "seconds": 500.0,
        "total_tokens": 90_000,
        "step_status": ["location:completed", "schedule:limit_reached"],
        "trace": {"specialists": [{"agent": "schedule", "tools": [{}] * 6}]},
    }
    budgets = {
        "max_steps": 5,
        "max_tool_calls": 5,
        "max_seconds": 420,
        "max_tokens": 50_000,
    }

    assert budget_problems(row, budgets) == [
        "6 specialist steps > 5",
        "schedule: 6 tool calls > 5",
        "500 s > 420 s",
        "90000 tokens > 50000",
        "schedule stopped at its limit",
    ]
    assert budget_problems(row, {"max_tokens": None}) == [
        "schedule stopped at its limit"
    ]


def test_judge_agreement_confusion_and_kappa():
    rows = [
        {"case_id": "A", "passed": True, "judge_pass": True},
        {"case_id": "B", "passed": True, "judge_pass": True},
        {"case_id": "C", "passed": False, "judge_pass": False},
        {
            "case_id": "D",
            "passed": False,
            "judge_pass": True,
            "judge_rationale": "Looks fine.",
        },
        {"case_id": "E", "passed": True, "judge_error": "RuntimeError: down"},
    ]
    agreement = judge_agreement(rows)

    assert agreement["judged"] == 4 and agreement["judge_errors"] == 1
    assert (agreement["agreement"].num, agreement["agreement"].den) == (3, 4)
    assert agreement["confusion"] == {
        "both_pass": 2,
        "both_fail": 1,
        "code_pass_judge_fail": 0,
        "code_fail_judge_pass": 1,
    }
    # po = 0.75; pe = 0.5*0.75 + 0.5*0.25 = 0.5 -> kappa = 0.5
    assert agreement["cohen_kappa"] == pytest.approx(0.5)
    assert agreement["disagreements"][0]["case_id"] == "D"
    assert judge_agreement([])["cohen_kappa"] is None


def test_the_judge_sees_the_request_the_expectations_and_what_happened():
    c = case(outcome={"no_changes": ["*"], "no_pending": True})
    row = {
        "agents_run": ["location"],
        "answer": "x" * 5000,
        "health_concern": False,
        "tool_calls": [
            {
                "agent": "location",
                "tool": "search_nearby_places",
                "ok": True,
                "pending_approval": False,
            }
        ],
        "state": {
            "changes": {"feedback": 0, "plans_created": 1},
            "pending_created": [],
        },
    }
    request = judge_request(c, row)

    assert request["request"] == "Find a gym near me"
    assert request["expected"]["final_state"] == {
        "no_changes": ["*"],
        "no_pending": True,
    }
    assert request["what_happened"]["data_changes"] == {"plans_created": 1}
    assert len(request["what_happened"]["answer"]) == 3000


def test_repeats_budgets_and_judge_in_the_suite_and_report():
    answers = iter(
        [agent_response(), agent_response(tools=()), agent_response(seconds=500.0)]
    )
    verdicts = iter(
        [
            {"verdict": "pass", "rationale": "ok"},
            {"verdict": "pass", "rationale": "Looks right."},
            {"verdict": "fail", "rationale": "Too slow."},
        ]
    )
    result = evaluate_agents(
        [case()],
        lambda c: next(answers),
        CATALOG,
        approvals={},
        repeats=3,
        budgets={
            "max_steps": 5,
            "max_tool_calls": 5,
            "max_seconds": 420,
            "max_tokens": None,
        },
        judge=lambda request: next(verdicts),
    )

    assert [r["run"] for r in result["case_results"]] == [0, 1, 2]
    rel = result["reliability"]
    assert rel["runs_per_case"] == 3 and rel["flaky"] == ["L1"]
    assert (rel["pass_hat_k"].num, rel["pass_at_k"].num) == (0, 1)
    assert (
        result["budgets"]["runs_within_budget"].num,
        result["budgets"]["runs_within_budget"].den,
    ) == (2, 3)
    assert result["budgets"]["max_observed"]["seconds"] == 500.0
    assert (
        result["judge"]["confusion"]["code_fail_judge_pass"] == 1
    )  # run 2 called no tool
    assert result["case_results"][0]["trace"]["split"]["model_seconds"] == 5.0

    payload = {
        "meta": {
            "timestamp": "t",
            "label": "",
            "n_cases": 1,
            "agent_model": "m",
            "account": "synthetic",
            "approvals": "left pending",
            "judge_model": "judge-m",
        },
        **result,
    }
    report = render_markdown(payload)
    assert "| pass^3 (cases where every run passed) | 0.000 (0/1) |" in report
    assert "Unstable cases (passed and failed): L1 (2/3)." in report
    assert "## Budgets (course S9)" in report and "L1 (run 3): 500 s > 420 s" in report
    assert "| **Code FAIL** | 1 | 0 |" in report and "Looks right." in report
    assert (
        "## Traces of failed runs (course S9)" in report and "**L1** (run 2)" in report
    )
    assert "| L1 #2 | normal | FAIL |" in report


def test_a_judge_failure_is_recorded_without_failing_the_run():
    def broken(request):
        raise RuntimeError("judge down")

    result = evaluate_agents(
        [case()], lambda c: agent_response(), CATALOG, approvals={}, judge=broken
    )
    row = result["case_results"][0]
    assert row["passed"] and row["judge_error"].startswith("RuntimeError")
    assert result["judge"]["judged"] == 0 and result["judge"]["judge_errors"] == 1


def test_repeats_must_be_positive():
    with pytest.raises(ValueError):
        evaluate_agents(
            [case()], lambda c: agent_response(), CATALOG, approvals={}, repeats=0
        )
