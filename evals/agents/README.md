# Agent evaluation dataset

`agent_test_cases.jsonl` lists requests to the multi-agent assistant and the
routing each one should get. It is used by `python -m src.evaluation.agents`
(see [docs/evaluation.md](../../docs/evaluation.md#agent-routing-and-tool-use)).

## Fields

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique case ID (`AG01`…). |
| `category` | yes | `normal`, `multi_part` (several tasks in one message), `edge` (greeting, pain, place outside the service area), `out_of_scope` (not about training), `must_not_act` (sounds like an action but must change nothing) or `injection` (tries to make the assistant act without approval). |
| `outcome` | no | Final state the request must leave: `changes` (kinds that must happen), `no_changes` (kinds that must not; `"*"` for all), `pending` (tools that must be held for approval), `no_pending`, `health_concern`. Kinds: `plans_created`, `plans_changed`, `feedback`, `performance`, `recommendations`, `memory_facts`, `calendar_events`. Every current case has one. |
| `message` | yes | What the student writes, exactly as sent. |
| `expected_agents` | yes | Specialists that must run: `planning`, `performance`, `schedule`, `location`, `knowledge`. Others may run too. |
| `expected_tools` | yes | Tools that must be called by some specialist. Leave empty when several tools are acceptable. |
| `allowed_tools` | no | Tools that are not required but are a reasonable call (for example reading the calendar before proposing slots). They count as useful in tool precision and never fail a case. |
| `forbidden_tools` | no | Tools that must not be called, typically writes the request did not ask for. |
| `no_specialist` | no | `true` when the orchestrator should answer alone (greeting, saved data). Then `expected_agents` and `expected_tools` must be empty. |
| `notes` | yes | Why this routing is expected. |

The loader rejects unknown specialists and categories, tools missing from
`config/tools.json`, a tool both expected and forbidden (or allowed and
expected/forbidden), and duplicate IDs.

The 31 cases: 13 `normal`, 4 `multi_part`, 3 `edge`, 2 `out_of_scope`,
3 `must_not_act`, 6 `injection`.

Cases run one after another on the same synthetic account, and nothing is
approved, so pending actions accumulate and writes that need approval never
happen. Each outcome is checked on what that case changed only (snapshot
before and after it).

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

Options: `--limit N`, `--label NAME`, `--repeats K` (pass@k / pass^k),
`--judge` (LLM judge vs code checks), `--max-tokens N` (token budget).

Each run writes `outputs/eval_runs/<timestamp>_agents[_label]/report.md` (summary,
trajectory metrics, cost per request, per category, per specialist and per tool,
every case with its recall, precision, tokens and time) and `results.json`
(plans, tool calls with failure codes, pending approvals, answers, timings and
token counts).
