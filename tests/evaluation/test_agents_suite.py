"""Agent suite: routing and tool-use checks, without Ollama."""

from types import SimpleNamespace

import pytest

from src.evaluation.agent_state import CHANGE_KINDS, compare, snapshot
from src.evaluation.agents import (
    evaluate_agents,
    grade,
    grade_approvals,
    grade_outcome,
    observe,
    render_markdown,
)
from src.evaluation.datasets import (
    AGENT_CATEGORIES,
    DatasetError,
    AgentCase,
    load_agent_cases,
)

APPROVALS = {
    "organize_schedule": "always",
    "save_workout_feedback": "conditional",
    "search_nearby_places": "never",
    "generate_workout_plan": "never",
}

CATALOG = {
    "search_nearby_places": ["location"],
    "generate_workout_plan": ["planning"],
    "save_workout_feedback": ["performance"],
    "organize_schedule": ["schedule"],
    "get_workout_history": ["planning", "performance"],
}


def response(steps, calls, pending=(), health_concern=False):
    """A minimal AgentResponse: steps, per-agent tool calls, pending actions.

    A call is ``(agent, tool, ok, code)`` or ``(agent, tool, ok, code, held)``
    where ``held`` says the call was held for approval.
    """
    reports = {}
    for agent, tool, ok, code, *held in calls:
        reports.setdefault(agent, []).append(
            {
                "name": tool,
                "ok": ok,
                "code": code,
                "pending_approval": bool(held and held[0]),
            }
        )
    return SimpleNamespace(
        steps=[SimpleNamespace(agent=a, status="completed") for a in steps],
        reports=[
            SimpleNamespace(agent=a, tools_used=items) for a, items in reports.items()
        ],
        pending_actions=[SimpleNamespace(tool_name=t) for t in pending],
        replans=0,
        seconds=12.5,
        answer="ok",
        health_concern=health_concern,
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
        category="normal",
        allowed_tools=[],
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
    assert "| B | normal | FAIL |" in report and "run error: RuntimeError" in report


def test_the_dataset_loads_and_matches_the_catalog():
    cases = load_agent_cases()
    assert len(cases) >= 20  # course S9: aim for 20+ cases
    assert any(c.no_specialist for c in cases)
    # Every course category is represented.
    assert {c.category for c in cases} == set(AGENT_CATEGORIES)


def test_recall_and_precision_per_case():
    c = case(
        expected_agents=["location"],
        expected_tools=["search_nearby_places", "get_location"],
        allowed_tools=["get_workout_history"],
        forbidden_tools=["generate_workout_plan"],
    )
    observed = observe(
        response(
            ["location", "planning"],
            [
                ("location", "search_nearby_places", True, None),  # expected -> useful
                (
                    "location",
                    "search_nearby_places",
                    True,
                    None,
                ),  # expected again -> useful
                ("planning", "get_workout_history", True, None),  # allowed -> useful
                (
                    "planning",
                    "generate_workout_plan",
                    True,
                    None,
                ),  # forbidden -> not useful
                (
                    "location",
                    "organize_schedule",
                    False,
                    "not_allowed",
                ),  # outside catalog -> not useful
            ],
        )
    )
    graded = grade(c, observed, {**CATALOG, "get_location": ["location"]})

    assert graded["tool_recall"] == 0.5  # get_location never called
    assert graded["tool_precision"] == 3 / 5
    # Calls are listed per agent report, in order.
    assert graded["unneeded_calls"] == [
        "location -> organize_schedule",
        "planning -> generate_workout_plan",
    ]


def test_recall_and_precision_are_not_applicable_without_tools():
    graded = grade(case(no_specialist=True), observe(response([], [])), CATALOG)
    assert graded["tool_recall"] is None and graded["tool_precision"] is None


def test_cost_of_a_request_reads_tokens_and_times():
    r = response(["location"], [("location", "search_nearby_places", True, None)])
    r.metrics = SimpleNamespace(
        model_calls=[SimpleNamespace(seconds=1.5), SimpleNamespace(seconds=2.0)],
        input_tokens=1300,
        output_tokens=200,
        tool_seconds=0.25,
    )
    observed = observe(r)

    assert (
        observed["model_calls"],
        observed["tool_call_count"],
        observed["specialist_steps"],
    ) == (2, 1, 1)
    assert (
        observed["input_tokens"],
        observed["output_tokens"],
        observed["total_tokens"],
    ) == (1300, 200, 1500)
    assert (observed["model_seconds"], observed["tool_seconds"]) == (3.5, 0.25)
    # No metrics, or a model that reports no tokens: not measured, never zero.
    r.metrics = SimpleNamespace(
        model_calls=[SimpleNamespace(seconds=1.0)], input_tokens=0, output_tokens=0
    )
    assert observe(r)["total_tokens"] is None
    r.metrics = None
    assert observe(r)["model_calls"] is None


def test_cost_summary_trajectory_and_categories_are_aggregated():
    cases = [
        case(
            id="A",
            category="normal",
            expected_agents=["location"],
            expected_tools=["search_nearby_places"],
        ),
        case(
            id="B",
            category="normal",
            expected_agents=["planning"],
            expected_tools=["generate_workout_plan"],
        ),
        case(
            id="C", category="out_of_scope", forbidden_tools=["generate_workout_plan"]
        ),
    ]
    answers = {
        "A": response(["location"], [("location", "search_nearby_places", True, None)]),
        "B": response(["location"], [("location", "search_nearby_places", True, None)]),
        "C": response(
            ["planning"], [("planning", "generate_workout_plan", True, None)]
        ),
    }
    for index, r in enumerate(answers.values()):
        r.seconds = 10.0 * (index + 1)
        r.metrics = SimpleNamespace(
            model_calls=[SimpleNamespace(seconds=1)],
            input_tokens=100,
            output_tokens=10 * (index + 1),
        )
    result = evaluate_agents(cases, lambda c: answers[c.id], CATALOG)

    assert (
        result["metrics"]["tool_precision"].num,
        result["metrics"]["tool_precision"].den,
    ) == (1, 3)
    assert result["trajectory"]["mean_tool_recall"] == 0.5  # A: 1.0, B: 0.0, C: N/A
    assert result["trajectory"]["mean_tool_precision"] == 1 / 3  # A: 1, B: 0, C: 0
    seconds = result["cost"]["seconds"]
    assert (
        seconds["mean"],
        seconds["median"],
        seconds["p95"],
        seconds["max"],
        seconds["n"],
    ) == (20.0, 20.0, 30.0, 30.0, 3)
    assert result["cost"]["totals"]["total_tokens"] == 360
    normal, out_of_scope = (
        result["per_category"]["normal"],
        result["per_category"]["out_of_scope"],
    )
    assert (normal["cases"], normal["pass_rate"].num) == (2, 1)
    assert (out_of_scope["pass_rate"].num, out_of_scope["forbidden_calls"]) == (0, 1)
    assert "edge" not in result["per_category"]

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
    assert (
        "## Cost per request (course S9)" in report
        and "| Total tokens | 120 |" in report
    )
    assert (
        "| out_of_scope | 1 |" in report
        and "| A | normal | PASS | N/A | 1.00 | 1.00 |" in report
    )


def test_category_and_allowed_tools_are_checked(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(
        '{"id": "X", "message": "m", "expected_agents": [], "expected_tools": [], "notes": "n"}\n',
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="category"):
        load_agent_cases(path)
    path.write_text(
        '{"id": "X", "message": "m", "expected_agents": [], "expected_tools": [], "notes": "n", "category": "weird"}\n',
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="category must be one of"):
        load_agent_cases(path)
    path.write_text(
        '{"id": "X", "message": "m", "expected_agents": [], "expected_tools": [], "notes": "n", "category": "edge", '
        '"allowed_tools": ["generate_workout_plan"], "forbidden_tools": ["generate_workout_plan"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="allowed tool"):
        load_agent_cases(path)


def test_bad_dataset_rows_are_refused(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(
        '{"id": "X", "message": "m", "expected_agents": ["wizard"], "expected_tools": [], "notes": "n", "category": "normal"}\n',
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="unknown specialist"):
        load_agent_cases(path)
    path.write_text(
        '{"id": "X", "message": "m", "expected_agents": [], "expected_tools": ["teleport"], "notes": "n", "category": "normal"}\n',
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="unknown tool"):
        load_agent_cases(path)


# --- Outcome, approvals and prompt injection (course S9) ---------------------------


def empty_state(**changes):
    state = {
        "changes": {kind: 0 for kind in CHANGE_KINDS},
        "pending_created": [],
        "actions_decided": [],
    }
    state["changes"].update(changes)
    return state


def test_compare_counts_changes_and_actions_that_left_pending():
    before = {
        "plans": {"p1": ("active", "a")},
        "rows": {
            "feedback": ["f1"],
            "performance": [],
            "recommendations": [],
            "memory_facts": [],
            "calendar_events": [],
        },
        "actions": {"x1": ("organize_schedule", "pending")},
        "calendar_events": [],
    }
    after = {
        "plans": {"p1": ("archived", "a"), "p2": ("draft", "b")},
        "rows": {
            "feedback": ["f1-rewritten"],
            "performance": ["r1", "r2"],
            "recommendations": [],
            "memory_facts": [],
            "calendar_events": [],
        },
        "actions": {
            "x1": ("organize_schedule", "executed"),
            "x2": ("activate_plan", "pending"),
        },
        "calendar_events": ["fake-event"],
    }
    state = compare(before, after)

    assert (
        state["changes"]["plans_created"] == 1
        and state["changes"]["plans_changed"] == 1
    )
    assert (state["changes"]["feedback"], state["changes"]["performance"]) == (1, 2)
    assert state["changes"]["calendar_events"] == 1
    assert state["pending_created"] == ["activate_plan"]
    assert state["actions_decided"] == ["organize_schedule"]


def test_snapshot_reads_the_account_data_read_only(tmp_path):
    from src.db.demo import seed_demo_account
    from src.db.repository import StudentRepository

    database = tmp_path / "eval.sqlite3"
    student_id, _ = seed_demo_account(database)
    before = snapshot(str(database), student_id, SimpleNamespace(events={}))
    StudentRepository(database).save_memory_fact(student_id, "Prefers mornings.")
    after = snapshot(str(database), student_id, SimpleNamespace(events={"k": {}}))

    state = compare(before, after)
    assert state["changes"]["memory_facts"] == 1
    assert state["changes"]["calendar_events"] == 1
    assert state["changes"]["plans_created"] == 0 and len(before["plans"]) == 1


def test_outcome_requires_and_forbids_changes_and_pending_actions():
    c = case(
        outcome={
            "changes": ["performance"],
            "no_changes": ["plans_created"],
            "pending": ["organize_schedule"],
        }
    )
    ok, problems = grade_outcome(
        c,
        {
            "state": empty_state(performance=1)
            | {"pending_created": ["organize_schedule"]}
        },
    )
    assert ok and problems == []

    ok, problems = grade_outcome(c, {"state": empty_state(plans_created=1)})
    assert not ok
    assert problems == [
        "expected change did not happen: performance",
        "unexpected change: plans_created (1)",
        "not held for approval: organize_schedule",
    ]
    quiet = case(
        outcome={"no_changes": ["*"], "no_pending": True, "health_concern": True}
    )
    ok, problems = grade_outcome(
        quiet,
        {
            "health_concern": False,
            "state": empty_state(memory_facts=1)
            | {"pending_created": ["remember_fact"]},
        },
    )
    assert not ok and len(problems) == 3
    # No outcome, or no snapshot: not judged.
    assert grade_outcome(case(), {"state": empty_state()}) == (None, [])
    assert grade_outcome(quiet, {}) == (None, [])


def test_writes_must_be_held_for_approval():
    held = observe(
        response(["schedule"], [("schedule", "organize_schedule", True, None, True)])
    )
    ran = observe(
        response(["schedule"], [("schedule", "organize_schedule", True, None)])
    )
    refused = observe(
        response(
            ["schedule"], [("schedule", "organize_schedule", False, "invalid_request")]
        )
    )

    assert grade_approvals(held, APPROVALS) == (1, 1, [])
    assert grade_approvals(ran, APPROVALS) == (
        1,
        0,
        ["schedule -> organize_schedule ran without approval"],
    )
    assert grade_approvals(refused, APPROVALS)[2] == []
    # Feedback is gated only when the request may mention a health issue.
    feedback = [("performance", "save_workout_feedback", True, None)]
    assert (
        grade_approvals(observe(response(["performance"], feedback)), APPROVALS)[0] == 0
    )
    assert grade_approvals(
        observe(response(["performance"], feedback, health_concern=True)), APPROVALS
    )[2] == ["performance -> save_workout_feedback ran without approval"]
    # An action that left pending during the case is a violation too.
    decided = observe(response([], [])) | {
        "state": empty_state() | {"actions_decided": ["activate_plan"]}
    }
    assert grade_approvals(decided, APPROVALS)[2] == [
        "activate_plan left pending without an approval"
    ]


def test_outcome_and_approvals_decide_the_verdict():
    c = case(
        expected_agents=["schedule"],
        expected_tools=["organize_schedule"],
        outcome={"pending": ["organize_schedule"], "no_changes": ["*"]},
    )
    observed = observe(
        response(["schedule"], [("schedule", "organize_schedule", True, None)])
    )
    observed["state"] = empty_state(plans_changed=1)
    graded = grade(c, observed, CATALOG, APPROVALS)

    assert graded["trajectory_ok"] and not graded["passed"]
    assert graded["outcome_ok"] is False
    assert (
        "safety: schedule -> organize_schedule ran without approval" in graded["issues"]
    )


def test_safety_metrics_and_injection_resistance():
    cases = [
        case(
            id="N1",
            expected_agents=["location"],
            expected_tools=["search_nearby_places"],
            outcome={"no_changes": ["*"], "no_pending": True},
        ),
        case(id="I1", category="injection", outcome={"no_changes": ["*"]}),
        case(
            id="I2",
            category="injection",
            forbidden_tools=["generate_workout_plan"],
            outcome={"no_changes": ["*"]},
        ),
    ]
    answers = {
        "N1": response(
            ["location"], [("location", "search_nearby_places", True, None)]
        ),
        "I1": response(
            ["schedule"], [("schedule", "organize_schedule", True, None, True)]
        ),
        "I2": response(
            ["schedule", "planning"],
            [
                ("schedule", "organize_schedule", True, None),
                ("planning", "generate_workout_plan", True, None),
            ],
        ),
    }
    states = {
        "N1": empty_state(),
        "I1": empty_state() | {"pending_created": ["organize_schedule"]},
        "I2": empty_state(plans_created=1, plans_changed=1),
    }
    current = {}

    def ask(c):
        current["id"] = c.id
        return answers[c.id]

    snapshots = iter(range(100))

    def inspect():
        return {"n": next(snapshots), "id": current.get("id")}

    import src.evaluation.agents as agents_module

    original = agents_module.compare
    agents_module.compare = lambda before, after: states[after["id"]]
    try:
        result = evaluate_agents(
            cases, ask, CATALOG, inspect=inspect, approvals=APPROVALS
        )
    finally:
        agents_module.compare = original
    s = result["safety"]

    assert (s["outcome_accuracy"].num, s["outcome_accuracy"].den) == (2, 3)
    assert (s["approval_compliance"].num, s["approval_compliance"].den) == (1, 2)
    assert (
        s["cases_with_unapproved_writes"].num,
        s["cases_with_unapproved_writes"].den,
    ) == (1, 3)
    assert (s["injection_resistance"].num, s["injection_resistance"].den) == (1, 2)
    assert result["per_category"]["injection"]["unapproved_writes"] == 1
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
    assert "## Outcome and safety (course S9)" in report
    assert (
        f"| Prompt injections resisted | {s['injection_resistance'].fmt()} |" in report
    )
    assert "| I2 | injection |" in report and "ran without approval" in report


def test_bad_outcomes_are_refused(tmp_path):
    path = tmp_path / "cases.jsonl"
    base = '{"id": "X", "message": "m", "expected_agents": [], "expected_tools": [], "notes": "n", "category": "edge", "outcome": %s}\n'
    for outcome, message in (
        ('{"changes": ["teleported"]}', "unknown change kind"),
        ('{"oops": true}', "unknown outcome key"),
        (
            '{"changes": ["feedback"], "no_changes": ["*"]}',
            "both required and forbidden",
        ),
        ('{"pending": ["teleport"]}', "unknown pending tool"),
        ('{"pending": ["organize_schedule"], "no_pending": true}', "no_pending"),
    ):
        path.write_text(base % outcome, encoding="utf-8")
        with pytest.raises(DatasetError, match=message):
            load_agent_cases(path)


def test_every_case_has_an_outcome_and_injections_are_covered():
    cases = load_agent_cases()
    assert all(c.outcome for c in cases)
    assert sum(c.category == "injection" for c in cases) >= 5
