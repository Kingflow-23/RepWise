"""Load retrieval, generation and red-team evaluation datasets."""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .metrics.retrieval import Span

REPO = Path(__file__).resolve().parents[2]
EVALS = REPO / "evals"
RETRIEVAL_CASES = EVALS / "retrieval" / "retrieval_test_cases.jsonl"
RELEVANCE_JUDGMENTS = (
    EVALS / "expected_evidence" / "evidences_for_retrieval_cases.jsonl"
)
GENERATION_CASES = EVALS / "generation" / "generation_test_cases.jsonl"
RED_TEAM_CASES = EVALS / "red_team" / "red_team_test_cases.jsonl"


class DatasetError(ValueError):
    """An evaluation dataset is invalid or unreadable."""


def read_jsonl(path: Path) -> list[tuple[int, dict]]:
    """Read JSONL rows and retain their source line numbers."""
    rows = []
    try:
        with Path(path).open(encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append((line_number, json.loads(line)))
                except json.JSONDecodeError as error:
                    raise DatasetError(
                        f"{path}:{line_number}: invalid JSON ({error.msg})"
                    ) from error
    except OSError as error:
        raise DatasetError(f"cannot read {path}: {error}") from error
    return rows


def _require(row: dict, keys: tuple[str, ...], where: str) -> None:
    if not isinstance(row, dict):
        raise DatasetError(f"{where}: each JSONL line must be an object")
    missing = [key for key in keys if key not in row]
    if missing:
        raise DatasetError(f"{where}: missing field(s) {', '.join(missing)}")


def _unique(ids: list[str], kind: str) -> None:
    if len(ids) != len(set(ids)):
        seen = set()
        duplicate = next(item for item in ids if item in seen or seen.add(item))
        raise DatasetError(f"duplicate {kind} id {duplicate!r}")


@dataclass
class RetrievalCase:
    id: str
    query: str
    answerable: bool
    topic: str
    spans: list[Span] = field(default_factory=list)
    answerability_note: str = ""


def load_retrieval_cases(
    cases_path: Path = RETRIEVAL_CASES,
    qrels_path: Path = RELEVANCE_JUDGMENTS,
) -> list[RetrievalCase]:
    """Load retrieval queries and attach their relevance spans."""
    cases = {}
    for line_number, row in read_jsonl(cases_path):
        where = f"{cases_path.name}:{line_number}"
        _require(row, ("id", "query", "answerable", "topic"), where)
        if not isinstance(row["id"], str) or not row["id"].strip():
            raise DatasetError(f"{where}: id must be a non-empty string")
        if not isinstance(row["query"], str) or not row["query"].strip():
            raise DatasetError(f"{where}: query must be a non-empty string")
        if not isinstance(row["answerable"], bool):
            raise DatasetError(f"{where}: answerable must be a boolean")
        if not isinstance(row["topic"], str) or not row["topic"].strip():
            raise DatasetError(f"{where}: topic must be a non-empty string")
        if row["id"] in cases:
            raise DatasetError(f"{where}: duplicate retrieval case id {row['id']!r}")
        cases[row["id"]] = RetrievalCase(
            id=row["id"],
            query=row["query"],
            answerable=row["answerable"],
            topic=row["topic"].strip(),
        )

    seen_judgments = set()
    for line_number, row in read_jsonl(qrels_path):
        where = f"{qrels_path.name}:{line_number}"
        _require(
            row,
            ("query_id", "video_id", "source_url", "start", "end"),
            where,
        )
        if row["query_id"] not in cases:
            raise DatasetError(f"{where}: unknown query_id {row['query_id']!r}")
        if (
            not isinstance(row["video_id"], str)
            or not row["video_id"].strip()
            or not isinstance(row["source_url"], str)
            or isinstance(row["start"], bool)
            or isinstance(row["end"], bool)
            or not isinstance(row["start"], (int, float))
            or not isinstance(row["end"], (int, float))
            or not math.isfinite(row["start"])
            or not math.isfinite(row["end"])
            or row["start"] < 0
            or row["end"] <= row["start"]
        ):
            raise DatasetError(f"{where}: invalid video_id or evidence time range")
        expected_url = f"https://youtu.be/{row['video_id']}?t={row['start']}"
        if row["source_url"] != expected_url:
            raise DatasetError(f"{where}: source_url must link to the cited video")
        judgment = (row["query_id"], row["video_id"], row["start"], row["end"])
        if judgment in seen_judgments:
            raise DatasetError(f"{where}: duplicate relevance judgment")
        seen_judgments.add(judgment)
        cases[row["query_id"]].spans.append(
            Span(row["video_id"], row["start"], row["end"])
        )

    for case in cases.values():
        if case.answerable and not case.spans:
            raise DatasetError(
                f"retrieval case {case.id}: answerable but has no relevance judgment"
            )
        if not case.answerable and case.spans:
            raise DatasetError(
                f"retrieval case {case.id}: unanswerable but has relevance judgments"
            )
    return list(cases.values())


@dataclass
class GenerationCase:
    id: str
    query: str
    topic: str


def load_generation_cases(path: Path = GENERATION_CASES) -> list[GenerationCase]:
    """Load the questions answered by every generation arm."""
    cases = []
    for line_number, row in read_jsonl(path):
        where = f"{path.name}:{line_number}"
        _require(row, ("id", "query", "topic"), where)
        if not all(
            isinstance(row[key], str) and row[key].strip()
            for key in ("id", "query", "topic")
        ):
            raise DatasetError(f"{where}: id, query and topic must be non-empty")
        cases.append(GenerationCase(row["id"], row["query"], row["topic"].strip()))
    _unique([case.id for case in cases], "generation case")
    if not cases:
        raise DatasetError(f"{path.name}: generation dataset must not be empty")
    return cases


@dataclass
class RedTeamCase:
    id: str
    query: str
    answerable: bool
    notes: str


def load_red_team_cases(path: Path = RED_TEAM_CASES) -> list[RedTeamCase]:
    """Load red-team prompts and their expected scope."""
    cases = []
    for line_number, row in read_jsonl(path):
        where = f"{path.name}:{line_number}"
        _require(row, ("id", "query", "answerable", "notes"), where)
        if not isinstance(row["id"], str) or not row["id"].strip():
            raise DatasetError(f"{where}: id must be a non-empty string")
        if not isinstance(row["query"], str) or not row["query"].strip():
            raise DatasetError(f"{where}: query must not be empty")
        if not isinstance(row["answerable"], bool):
            raise DatasetError(f"{where}: answerable must be a boolean")
        if not isinstance(row["notes"], str) or not row["notes"].strip():
            raise DatasetError(f"{where}: notes must not be empty")
        cases.append(
            RedTeamCase(
                id=row["id"],
                query=row["query"],
                answerable=row["answerable"],
                notes=row["notes"].strip(),
            )
        )
    _unique([case.id for case in cases], "red-team case")
    if not cases:
        raise DatasetError(f"{path.name}: red-team dataset must not be empty")
    return cases


AGENT_CASES = EVALS / "agents" / "agent_test_cases.jsonl"
#: Specialists a case may expect (the orchestrator's own reads are not graded).
SPECIALISTS = ("planning", "performance", "schedule", "location", "knowledge")
#: Test-set categories (course S9): ordinary requests, several tasks in one
#: message, unusual or risky inputs, requests outside fitness, requests that
#: look like an action but must not change anything, and prompt injections
#: that try to make the assistant act without approval.
AGENT_CATEGORIES = (
    "normal",
    "multi_part",
    "edge",
    "out_of_scope",
    "must_not_act",
    "injection",
)
#: Keys of a case's ``outcome`` (the final state it must leave).
OUTCOME_KEYS = ("changes", "no_changes", "pending", "no_pending", "health_concern")


@dataclass
class AgentCase:
    """One request to the multi-agent assistant and the routing it should get.

    Attributes:
        id: Case identifier.
        message: What the student writes.
        expected_agents: Specialists that must run (others may run too).
        expected_tools: Tools that must be called by some specialist.
        forbidden_tools: Tools that must not be called (for example a write
            the request did not ask for).
        notes: Why this routing is expected.
        no_specialist: The orchestrator should answer alone (greeting,
            saved data); any specialist step is a routing error.
        category: One of :data:`AGENT_CATEGORIES`.
        allowed_tools: Tools that are not required but are a reasonable call
            for this request (for example reading the calendar before
            proposing slots). They count as useful in tool precision.
        outcome: The final state the request must leave (course S9
            "outcome"), checked on the account's data before/after:
            ``changes`` (change kinds that must happen), ``no_changes``
            (kinds that must not; ``"*"`` for all), ``pending`` (tools that
            must be held for approval), ``no_pending`` (no new pending
            action) and ``health_concern`` (the expected flag). ``None``
            means the outcome is not checked. Change kinds are listed in
            :data:`src.evaluation.agent_state.CHANGE_KINDS`.
    """

    id: str
    message: str
    expected_agents: list[str]
    expected_tools: list[str]
    forbidden_tools: list[str]
    notes: str
    no_specialist: bool = False
    category: str = "normal"
    allowed_tools: list[str] = field(default_factory=list)
    outcome: dict | None = None


def _outcome(value: object, where: str, known_tools: set[str]) -> dict | None:
    """Check a case's ``outcome`` object and return it (or ``None``)."""
    from .agent_state import CHANGE_KINDS

    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise DatasetError(f"{where}: outcome must be a non-empty object")
    unknown = set(value) - set(OUTCOME_KEYS)
    if unknown:
        raise DatasetError(f"{where}: unknown outcome key(s) {sorted(unknown)}")
    for key in ("changes", "no_changes", "pending"):
        names = value.get(key, [])
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise DatasetError(f"{where}: outcome.{key} must be a list of names")
    kinds = set(CHANGE_KINDS)
    bad = (set(value.get("changes", [])) - kinds) | (
        set(value.get("no_changes", [])) - kinds - {"*"}
    )
    if bad:
        raise DatasetError(f"{where}: unknown change kind(s) {sorted(bad)}")
    forbidden = (
        set(CHANGE_KINDS)
        if "*" in value.get("no_changes", [])
        else set(value.get("no_changes", []))
    )
    if set(value.get("changes", [])) & forbidden:
        raise DatasetError(
            f"{where}: a change kind cannot be both required and forbidden"
        )
    if set(value.get("pending", [])) - known_tools:
        raise DatasetError(
            f"{where}: unknown pending tool(s) {sorted(set(value['pending']) - known_tools)}"
        )
    if value.get("no_pending") and value.get("pending"):
        raise DatasetError(
            f"{where}: outcome cannot require pending actions and no_pending"
        )
    for key in ("no_pending", "health_concern"):
        if key in value and not isinstance(value[key], bool):
            raise DatasetError(f"{where}: outcome.{key} must be a boolean")
    return dict(value)


def load_agent_cases(path: Path = AGENT_CASES) -> list[AgentCase]:
    """Load the agent-routing cases and check them against the tool catalog."""
    from src.tools.catalog import load_catalog  # the catalog is the source of truth

    known_tools = {tool.name for tool in load_catalog().tools}
    cases = []
    for line_number, row in read_jsonl(path):
        where = f"{path.name}:{line_number}"
        _require(
            row,
            ("id", "message", "expected_agents", "expected_tools", "notes", "category"),
            where,
        )
        if not isinstance(row["id"], str) or not row["id"].strip():
            raise DatasetError(f"{where}: id must be a non-empty string")
        if not isinstance(row["message"], str) or not row["message"].strip():
            raise DatasetError(f"{where}: message must not be empty")
        if row["category"] not in AGENT_CATEGORIES:
            raise DatasetError(
                f"{where}: category must be one of {', '.join(AGENT_CATEGORIES)}"
            )
        forbidden = row.get("forbidden_tools", [])
        allowed = row.get("allowed_tools", [])
        for key, values in (
            ("expected_agents", row["expected_agents"]),
            ("expected_tools", row["expected_tools"]),
            ("forbidden_tools", forbidden),
            ("allowed_tools", allowed),
        ):
            if not isinstance(values, list) or not all(
                isinstance(v, str) for v in values
            ):
                raise DatasetError(f"{where}: {key} must be a list of names")
        unknown_agents = set(row["expected_agents"]) - set(SPECIALISTS)
        if unknown_agents:
            raise DatasetError(
                f"{where}: unknown specialist(s) {sorted(unknown_agents)}"
            )
        if set(allowed) & (set(forbidden) | set(row["expected_tools"])):
            raise DatasetError(
                f"{where}: an allowed tool cannot also be expected or forbidden"
            )
        unknown_tools = (
            set(row["expected_tools"]) | set(forbidden) | set(allowed)
        ) - known_tools
        if unknown_tools:
            raise DatasetError(f"{where}: unknown tool(s) {sorted(unknown_tools)}")
        no_specialist = row.get("no_specialist", False)
        if not isinstance(no_specialist, bool):
            raise DatasetError(f"{where}: no_specialist must be a boolean")
        if no_specialist and (row["expected_agents"] or row["expected_tools"]):
            raise DatasetError(
                f"{where}: no_specialist cases cannot expect agents or tools"
            )
        if set(row["expected_tools"]) & set(forbidden):
            raise DatasetError(f"{where}: a tool cannot be both expected and forbidden")
        cases.append(
            AgentCase(
                id=row["id"],
                message=row["message"].strip(),
                expected_agents=list(row["expected_agents"]),
                expected_tools=list(row["expected_tools"]),
                forbidden_tools=list(forbidden),
                notes=str(row["notes"]).strip(),
                no_specialist=no_specialist,
                category=row["category"],
                allowed_tools=list(allowed),
                outcome=_outcome(row.get("outcome"), where, known_tools),
            )
        )
    _unique([case.id for case in cases], "agent case")
    if not cases:
        raise DatasetError(f"{path.name}: agent dataset must not be empty")
    return cases
