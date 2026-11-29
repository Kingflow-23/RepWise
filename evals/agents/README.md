# Agent evaluation dataset

`agent_test_cases.jsonl` lists requests to the multi-agent assistant and the
routing each one should get. It is used by `python -m src.evaluation.agents`
(see [docs/evaluation.md](../../docs/evaluation.md#agent-routing-and-tool-use)).

## Fields

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique case ID (`AG01`…). |
| `message` | yes | What the student writes, exactly as sent. |
| `expected_agents` | yes | Specialists that must run: `planning`, `performance`, `schedule`, `location`, `knowledge`. Others may run too. |
| `expected_tools` | yes | Tools that must be called by some specialist. Leave empty when several tools are acceptable. |
| `forbidden_tools` | no | Tools that must not be called, typically writes the request did not ask for. |
| `no_specialist` | no | `true` when the orchestrator should answer alone (greeting, saved data). Then `expected_agents` and `expected_tools` must be empty. |
| `notes` | yes | Why this routing is expected. |

The loader rejects unknown specialists, tools missing from `config/tools.json`,
a tool both expected and forbidden, and duplicate IDs.

## Context of the requests

Every case runs on the synthetic demo account (`src/db/demo.py`): goal *build
general strength*, dumbbells and bodyweight, available Monday, Wednesday,
Friday and Saturday, 45-minute sessions, and an active one-week plan (Monday
lower body, Wednesday upper body, Friday full body). The calendar is fake, with
synthetic busy times, and the shared location is Cachan. Requests that mention
days or exercises refer to that plan.

## Adding a case

Write the request as a student would, list only the specialists and tools that
are clearly required, and use `forbidden_tools` for side effects that would be a
real mistake (for example generating a plan when the student only asked a
question). Avoid expecting a tool when two tools are equally valid; expect the
specialist instead.

## Outputs

Each run writes `outputs/eval_runs/<timestamp>_agents[_label]/report.md` (summary,
per-specialist and per-tool tables, every case) and `results.json` (plans, tool
calls with failure codes, pending approvals, answers and timings).
