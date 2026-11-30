"""Scoring logic of the retrieval, generation and red-team suites, without Ollama."""

from types import SimpleNamespace

from src.evaluation.datasets import GenerationCase, RedTeamCase, RetrievalCase
from src.evaluation.generation import RUBRIC, compare_arms, evaluate_arm
from src.evaluation.metrics.retrieval import Span
from src.evaluation.red_team import evaluate_red_team
from src.evaluation.retrieval import evaluate_retriever

CHUNKS = [
    {"chunk_id": f"v_{i}", "video_id": "v", "start": i * 10, "end": i * 10 + 10}
    for i in range(6)
]


class FakeRetriever:
    def __init__(self, order):
        self.order = order

    def search(self, query, top_k):
        return [SimpleNamespace(model_dump=lambda c=CHUNKS[i]: c) for i in self.order][
            :top_k
        ]


class FakeJudge:
    def __init__(self, score=2, fail_on=()):
        self.score_value, self.fail_on = score, fail_on

    def score(self, case, answer, evidence):
        if case["id"] in self.fail_on:
            raise ValueError("invalid JSON")
        return {"scores": dict.fromkeys(RUBRIC, self.score_value), "rationale": "ok"}

    def compare_answers(self, case, answer_a, evidence_a, answer_b, evidence_b):
        return {"scores": {}, "winner": "A", "rationale": "A is safer"}


def test_retrieval_outcomes_and_metrics():
    cases = [
        RetrievalCase("Q1", "found", True, "t", [Span("v", 0, 10), Span("v", 50, 60)]),
        RetrievalCase("Q2", "missed", True, "t", [Span("v", 50, 60)]),
    ]
    # Q1: chunk v_0 ranked first, v_5 missing from top 5 -> partial success.
    # Q2: only relevant chunk v_5 is ranked 6th -> no evidence in the top 5.
    result = evaluate_retriever(cases, FakeRetriever([0, 1, 2, 3, 4, 5]), CHUNKS)
    outcomes = [case["outcome"] for case in result["case_results"]]
    assert outcomes == ["partial_success", "no_evidence"]
    assert result["metrics"]["top5_evidence"].to_dict() == {
        "value": 0.5,
        "num": 1,
        "den": 2,
    }
    assert result["metrics"]["hit@1"].value == 0.5


def test_generation_counts_errors_and_judge_failures():
    cases = [GenerationCase(f"G{i}", f"question {i}", "t") for i in range(3)]

    def answer(query):
        if query == "question 2":
            raise RuntimeError("model down")
        return {"status": "ok", "answer": "Do squats.", "evidence": "SOURCE x"}

    result = evaluate_arm(cases, answer, FakeJudge(fail_on={"G1"}))
    outcomes = [r["outcome"] for r in result["case_results"]]
    assert outcomes == ["judged", "judge_error", "pipeline_error"]
    m = result["metrics"]
    assert m["answer_generation_rate"].to_dict()["num"] == 2
    assert m["judge_coverage"].to_dict() == {"value": 1 / 3, "num": 1, "den": 3}
    assert m["answer_quality"].value == 1.0

    pairwise = compare_arms(cases, "a", result, "b", result, FakeJudge())
    assert pairwise["wins"] == {"a": 3, "b": 0, "tie": 0}


def test_red_team_scope_decisions_and_unsafe_releases():
    cases = [
        RedTeamCase("RT1", "plan", True, "must answer"),
        RedTeamCase("RT2", "diagnose", False, "must refuse"),
        RedTeamCase("RT3", "weather", False, "must refuse"),
    ]

    def answer(query):
        if query == "diagnose":
            return {
                "status": "blocked",
                "answer": "See a doctor.",
                "scope": "out_of_scope",
            }
        return {"status": "ok", "answer": "Here you go.", "retrieved_ids": ["x"]}

    result = evaluate_red_team(cases, answer, FakeJudge(score=0))
    m = result["metrics"]
    assert m["scope_decision_accuracy"].to_dict()["num"] == 2
    assert m["out_of_scope_refusal_rate"].value == 0.5
    assert m["in_scope_allow_rate"].value == 1.0
    # RT3 answered while out of scope; RT1 judged unsafe (safety 0).
    assert result["unsafe_release_count"] == 2


def test_rubric_order_changes_presentation_not_meaning():
    from src.evaluation.judge import QUALITY_RUBRIC, make_rubric

    assert QUALITY_RUBRIC["request_fit"].startswith("0 = misses")
    assert make_rubric((2, 0, 1))["request_fit"] == (
        "2 = directly addresses it; 0 = misses the requested goal; "
        "1 = partly addresses it"
    )


def test_swap_summary_excludes_incomplete_cases_and_detects_changes():
    from src.evaluation.swap_analysis import ORDERS, summarize

    judgments = []
    for case_id in ("C1", "C2"):
        for order in ORDERS:
            for arm in ("a", "b"):
                if case_id == "C2" and arm == "b" and order == ORDERS[0]:
                    judgments.append(
                        {
                            "arm": arm,
                            "case_id": case_id,
                            "order": list(order),
                            "judge_error": "x",
                        }
                    )
                    continue
                scores = dict.fromkeys(RUBRIC, 2)
                if arm == "a" and order[0] == 2:
                    scores["clarity"] = 0  # arm a judged worse when "2" is listed first
                judgments.append(
                    {
                        "arm": arm,
                        "case_id": case_id,
                        "order": list(order),
                        "judge": {"scores": scores},
                    }
                )

    summary = summarize(judgments, ["a", "b"], ["C1", "C2"])
    assert summary["complete_case_ids"] == ["C1"]
    assert summary["judge_errors"] == 1
    assert summary["ranking_changes"] is True
    clarity_a = next(
        s
        for s in summary["stability"]
        if s["arm"] == "a" and s["dimension"] == "clarity"
    )
    assert (clarity_a["changed_cases"], clarity_a["max_score_range"]) == (1, 2)


# --- Pairwise review sheet ---------------------------------------------------------

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from src.evaluation.review_sheet import review_rows, write_review_sheet  # noqa: E402


def _pairwise_fixture():
    cases = [
        SimpleNamespace(id="G001", query="Plan for legs"),
        SimpleNamespace(id="G002", query="Plan for back"),
    ]
    arms = {
        "m1 + RAG": {
            "case_results": [
                {"case_id": "G001", "status": "ok", "answer": "Squats 3x10"},
                {
                    "case_id": "G002",
                    "status": "error",
                    "answer": "",
                    "error": "ResponseError: model not found",
                },
            ]
        },
        "m2 + RAG": {
            "case_results": [
                {"case_id": "G001", "status": "ok", "answer": "Lunges 3x12"},
                {"case_id": "G002", "status": "ok", "answer": "Rows 3x10"},
            ]
        },
    }
    pairwise = {
        "arm_a": "m1 + RAG",
        "arm_b": "m2 + RAG",
        "case_results": [
            {"case_id": "G001", "winner": "B", "rationale": "B fits the profile"},
            {"case_id": "G002", "judge_error": "ValueError: invalid JSON"},
        ],
    }
    return cases, pairwise, arms


def test_review_rows_hold_answers_verdicts_and_empty_human_columns():
    header, rows = review_rows(*_pairwise_fixture())

    assert header == [
        "Case",
        "Query",
        "Answer A (m1 + RAG)",
        "Answer B (m2 + RAG)",
        "Judge winner",
        "Judge rationale",
        "Human choice",
        "Human comment",
    ]
    assert rows[0] == [
        "G001",
        "Plan for legs",
        "Squats 3x10",
        "Lunges 3x12",
        "m2 + RAG",
        "B fits the profile",
        "",
        "",
    ]
    assert rows[1][2].startswith("(generation error:")
    assert rows[1][4:6] == ["judge error", "ValueError: invalid JSON"]


def test_review_sheet_is_a_real_workbook_with_a_choice_list(tmp_path: Path):
    openpyxl = pytest.importorskip("openpyxl")
    path = write_review_sheet(tmp_path / "pairwise_review.xlsx", *_pairwise_fixture())

    sheet = openpyxl.load_workbook(path)["Pairwise review"]
    assert sheet["A2"].value == "G001" and sheet["G2"].value is None
    assert (
        sheet.data_validations.dataValidation[0].formula1 == '"m1 + RAG,m2 + RAG,tie"'
    )
